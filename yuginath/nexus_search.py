"""Sample hidden cards and evaluate legal Nexus moves in fresh puzzle positions."""

from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from multiprocessing import get_context
from multiprocessing.connection import wait
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import threading
from time import monotonic

import jax
import numpy as np
from pydantic import BaseModel, Field
from ygoinf import features as F
from ygoinf.models import Card, DuelPredictRequest, Input

from .deck import read_ydk
from .lookahead import TOP_K, SearchOptions, _Candidate, _check_time, _evaluate
from .replay import PuzzleDuel, init_replay, puzzle_card_type


LOCATIONS = {"deck": 1, "hand": 2, "mzone": 4, "szone": 8, "grave": 16, "removed": 32, "extra": 64}
POSITIONS = {
    "faceup_attack": 1, "facedown_attack": 2, "faceup_defense": 4, "facedown_defense": 8,
    "faceup": 1, "facedown": 8, "attack": 1, "defense": 4,
}
PHASES = {name: 1 << i for i, name in enumerate((
    "draw", "standby", "main1", "battle_start", "battle_step", "damage",
    "damage_calculation", "battle", "main2", "end",
))}
ROOT_MESSAGES = {"select_idlecmd", "select_battlecmd", "select_chain"}
MONSTER, SPELL_TRAP, EXTRA = 1, 6, 0x4802040  # Fusion, Synchro, Xyz, Link
TOKEN = 0x4000
SAMPLES = max(1, int(os.environ.get("YN_SEARCH_SAMPLES", "8")))
WORLDS_PER_BATCH = max(1, min(8, int(os.environ.get("YN_SEARCH_BATCH", "1"))))
PROCESSES = max(1, min(SAMPLES, int(os.environ.get("YN_SEARCH_PROCESSES", "4"))))
CHAIN_PHASES = {PHASES[name] for name in ("main1", "main2", "battle_step", "battle", "end")}
CHAIN_ROLLOUT = SearchOptions(next_turn=True, chains=True)
# YN_SEARCH_NEXT_TURN=1: deterministic rollouts to the bot's next turn (the
# variant that won 88% offline); otherwise short stochastic rollouts.
ROLLOUT = (SearchOptions(next_turn=True, stochastic=False, chains=True)
           if os.environ.get("YN_SEARCH_NEXT_TURN") == "1" else
           SearchOptions(stochastic=True, chains=True,
                         max_decisions=int(os.environ.get("YN_SEARCH_DEPTH", "2"))))
# Blend in the policy prior, and only leave the policy's move for a clear gain.
PRIOR = float(os.environ.get("YN_SEARCH_PRIOR", "0"))
MARGIN = float(os.environ.get("YN_SEARCH_MARGIN", "0"))
# Chain prompts can use their own margin (Ash-on-Engage miss, 2026-12-01).
CHAIN_MARGIN = float(os.environ.get("YN_SEARCH_CHAIN_MARGIN", os.environ.get("YN_SEARCH_MARGIN", "0")))
SEARCH_LOG = os.environ.get("YN_SEARCH_LOG", "") == "1"


class PositionCard(Card):
    owner: int | None = Field(default=None, ge=0, le=1)


class PositionInput(Input):
    cards: list[PositionCard] = Field(min_length=2, max_length=160)


class ChainLink(BaseModel):
    order: int
    code: int | None = None
    controller: int | None = None
    location: int | None = None
    sequence: int | None = None
    effect_description: int | None = None


class SearchState(BaseModel):
    my_deck_size: int | None = Field(default=None, ge=0, le=60)
    my_extra: list[int] = Field(default_factory=list, max_length=15)
    opponent_reveals: dict[int, int] = Field(default_factory=dict, max_length=160)
    open_chain: list["ChainLink"] | None = Field(default=None, max_length=255)


class SearchRequest(DuelPredictRequest):
    input: PositionInput
    search_state: SearchState = Field(default_factory=SearchState)
    duel_id: str | None = Field(default=None, alias="duelId")


@dataclass(frozen=True)
class Slot:
    code: int
    owner: int
    player: int
    zone: str
    seq: int
    pos: int
    material: int = -1

    def native(self, code=None):
        return (self.code if code is None else code, self.owner, self.player,
                LOCATIONS[self.zone], self.seq, self.pos, self.material)


def _is_public(card):
    return card.location.value == "grave" or card.position.value.startswith("faceup") or card.overlay_sequence >= 0


def _owner(card):
    return card.owner if card.owner is not None else int(card.controller.value == "opponent")


def record_reveals(revealed, cards, confirmed):
    # A moving card should count once. The largest simultaneously observed
    # multiplicity is a lower bound on how many copies the opponent plays.
    visible = Counter(card.code for card in cards if card.code and _owner(card) == 1
                      and card.location.value != "deck" and _is_public(card))
    revealed |= visible
    revealed |= Counter({c: min(n, 3) for c, n in confirmed.items() if 0 < c < 2**32 and n > 0})


class MetaPool:
    def __init__(self, directory):
        from ygoai.utils import get_root_directory

        self.decks = []
        self.types = {}
        db = Path(get_root_directory()) / "assets/locale/en/cards.cdb"
        with sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True) as conn:
            self.families = {}
            for code, packed in conn.execute("SELECT id, setcode FROM datas WHERE setcode != 0"):
                self.families[code] = {(packed >> shift) & 0xfff for shift in range(0, 64, 16)} - {0}
        for path in sorted(directory.glob("*.ydk")):
            deck = read_ydk(path)
            stock = Counter(c for c in deck.main + deck.extra if self.type_of(c) & (MONSTER | SPELL_TRAP)
                            and not self.type_of(c) & TOKEN)
            stock = Counter({c: min(3, n) for c, n in stock.items()})
            if not stock:
                continue
            signatures = Counter(family for code in stock for family in self.families.get(code, ()))
            self.decks.append((stock, {f for f, count in signatures.items() if count >= 3}))
        self.support = Counter(f for _, families in self.decks for f in families)

    def type_of(self, code):
        if code not in self.types:
            self.types[code] = puzzle_card_type(code)
        return self.types[code]

    def beliefs(self, seen):
        known = Counter({c: min(3, n) for c, n in seen.items() if self.type_of(c) & (MONSTER | SPELL_TRAP)
                         and not self.type_of(c) & TOKEN})
        if not self.decks:
            return known, (), (), Counter()
        # An engine card is stronger evidence than a staple. Restrict to decks
        # that actually run the revealed engine, including mixed archetypes.
        evidence = Counter()
        for code, count in known.items():
            for family in self.families.get(code, ()):
                support = self.support[family]
                if support and support * 2 <= len(self.decks):
                    evidence[family] += count * np.log(len(self.decks) / support)
        leaders = {f for f, value in evidence.items() if value >= max(evidence.values()) - 0.8}
        decks = [stock for stock, families in self.decks if not leaders or leaders & families]
        # Resolve builds inside the inferred archetype by copy-count evidence,
        # retaining a small probability for flex slots and sideboard changes.
        scores = np.array([sum(np.log((deck[c] - i) if deck[c] > i else 0.12)
                               for c, n in known.items() for i in range(n)) for deck in decks])
        weights = np.exp(scores - scores.max())
        support = Counter()
        for deck in decks:
            support.update(deck)
        return known, decks, weights / weights.sum(), support


class Position:
    def __init__(self, request, bot):
        state = request.input.global_
        self.bot = bot
        self.lp = (state.my_lp, state.op_lp) if bot == 0 else (state.op_lp, state.my_lp)
        self.turn = state.turn
        self.turn_player = bot if state.is_my_turn else 1 - bot
        self.phase = PHASES[state.phase.value]
        self.chain = request.input.action_msg.data.msg_type == "select_chain"
        self.my_extra = Counter(request.search_state.my_extra)
        self.known = []
        self.hidden = []
        self.my_deck = []
        for card in request.input.cards:
            zone = card.location.value
            mine = card.controller.value == "me"
            code = card.code
            if zone == "deck" and mine:
                self.my_deck.append(code)
                continue
            # Never trust a cached opponent identity in a private slot.
            if not mine and (zone == "deck" or not _is_public(card)):
                code = 0
            pos = POSITIONS.get(card.position.value, 1 if zone == "grave" else 8)
            slot = Slot(code, bot if _owner(card) == 0 else 1 - bot, bot if mine else 1 - bot,
                        zone, card.sequence, pos, card.overlay_sequence)
            (self.known if code else self.hidden).append(slot)
        size = request.search_state.my_deck_size
        self.my_deck_size = len(self.my_deck) if size is None else size
        if self.my_deck_size > len(self.my_deck):
            raise ValueError("Own deck list is incomplete")

    def sample(self, pool, beliefs, rng):
        if any(not pool.type_of(c) for c in self.my_deck):
            raise ValueError("Own deck contains a card missing from the core")
        seen, decks, priors, support = beliefs
        own_extra = self.my_extra - Counter(s.code for s in self.known if s.owner == self.bot)
        visible = Counter(s.code for s in self.known if s.owner != self.bot)
        accounted = visible | seen
        reserved = seen - visible
        deck = decks[rng.choice(len(decks), p=priors)] if decks else Counter()
        stock = list((deck - accounted).elements())
        rng.shuffle(stock)
        reserved_cards = list(reserved.elements())
        rng.shuffle(reserved_cards)
        used = accounted.copy()
        cards = [slot.native() for slot in self.known]

        def fits(slot, code):
            typ = pool.type_of(code)
            if slot.zone == "extra" and slot.material < 0:
                return typ & EXTRA
            if slot.zone == "mzone" and slot.material < 0:
                return typ & MONSTER
            if slot.zone == "szone" and slot.material < 0:
                return typ & SPELL_TRAP or (slot.pos & 5 and typ & 0x1000000)
            if slot.zone in ("deck", "hand"):
                return bool(typ) and not typ & EXTRA
            return bool(typ)

        # Fill constrained zones first, then hidden hand and finally the deck.
        # Revealed copies that have disappeared from public zones can occupy
        # private slots, but their reserved copies cannot go back into the deck.
        order = {"extra": 0, "mzone": 1, "szone": 2, "hand": 4, "deck": 5}
        for slot in sorted(self.hidden, key=lambda s: order.get(s.zone, 3)):
            if slot.owner == self.bot:
                if slot.zone != "extra" or not own_extra:
                    raise ValueError("Own visible cards are incomplete")
                code = int(rng.choice(list(own_extra.elements())))
                own_extra -= Counter({code: 1})
            else:
                i = next((i for i, c in enumerate(reserved_cards)
                          if slot.zone != "deck" and fits(slot, c)), None)
                if i is not None:
                    code = reserved_cards.pop(i)
                else:
                    i = next((i for i, c in enumerate(stock) if fits(slot, c)), None)
                    if i is not None:
                        code = stock.pop(i)
                    else:
                        # Fill list-size differences with flex cards from the
                        # same archetype. Do not borrow copies still in stock.
                        remaining = Counter(stock)
                        options = [(c, n) for c, n in support.items()
                                   if used[c] + remaining[c] < 3 and fits(slot, c)]
                        if not options:
                            raise ValueError(f"Cannot sample a card for {slot.zone}")
                        codes, counts = zip(*options)
                        weights = np.asarray(counts, dtype=float)
                        code = int(rng.choice(codes, p=weights / weights.sum()))
                    used[code] += 1
            cards.append(slot.native(code))

        for seq, code in enumerate(rng.permutation(self.my_deck)[:self.my_deck_size]):
            cards.append(Slot(int(code), self.bot, self.bot, "deck", seq, 8).native())
        cards.sort(key=lambda c: (c[6] >= 0, c[2], c[3], c[4], c[6]))
        return cards


def free_chain_window(position, open_chain, forced=False):
    return (not forced and open_chain is not None and not open_chain
            and position.turn_player != position.bot and position.phase in CHAIN_PHASES)


def _root_options(inp, priors):
    legal = F.get_legal_actions(inp.action_msg)
    msg = inp.action_msg.data
    if msg.msg_type == "select_chain":
        codes = [c.code for c in msg.chains] + ([] if msg.forced else [0])
    else:
        commands = msg.idle_cmds if msg.msg_type == "select_idlecmd" else msg.battle_cmds
        codes = [cmd.data.card_info.code if cmd.data else 0 for cmd in commands]
    actions = np.argsort(-np.asarray(priors), kind="stable")[:TOP_K].tolist()
    if msg.msg_type == "select_chain" and not msg.forced and len(legal) - 1 not in actions:
        actions[-1] = len(legal) - 1
    return [(i, F.action_act_to_id[legal[i].act], F.action_phase_to_id[legal[i].phase],
             legal[i].spec or "", legal[i].effect, legal[i].card_id, codes[i]) for i in actions]


def _match(root_action, native_actions):
    _, act, phase, spec, effect, effect_card, code = root_action
    matches = [i for i, (a, p, s, e, ec, c) in enumerate(native_actions)
               if (act == a or (act in (6, 7) and a in (6, 7)))
               and (phase, spec, effect, code) == (p, s, e, c)
               and (not effect_card or effect_card == ec)]
    return matches[0] if len(matches) == 1 else None


@dataclass
class WorldScores:
    sums: np.ndarray
    count: int = 0
    timeout: bool = False
    error: str | None = None

    def add(self, other):
        self.sums += other.sums
        self.count += other.count
        self.timeout |= other.timeout
        self.error = self.error or other.error


def _world_scores(position, roots, states, history, revealed, pool, predict, deadline, rng, samples):
    result = WorldScores(np.zeros(len(roots)))
    beliefs = pool.beliefs(revealed)
    for offset in range(0, samples, WORLDS_PER_BATCH):
        try:
            with ExitStack() as batch:
                candidates = []
                for _ in range(min(WORLDS_PER_BATCH, samples - offset)):
                    _check_time(deadline)
                    try:
                        with ExitStack() as world:
                            cards = position.sample(pool, beliefs, rng)
                            seed = int(rng.integers(2**32))
                            branches = []
                            for root in roots:
                                _check_time(deadline)
                                duel = PuzzleDuel(seed, cards, position.lp, position.turn,
                                                  position.turn_player, position.phase, position.bot,
                                                  position.chain, history)
                                world.callback(duel.close)
                                action = _match(root, duel.actions())
                                if action is None:
                                    break
                                duel.step(action)
                                branches.append(_Candidate(duel, list(states), root[0]))
                            if len(branches) == len(roots):
                                batch.enter_context(world.pop_all())
                                candidates.extend(branches)
                    except (ValueError, RuntimeError) as exc:
                        if not str(exc).startswith(("Puzzle prompt", "Puzzle root has no choices",
                                                    "Puzzle ended before", "Cannot sample a card")):
                            result.error = f"{type(exc).__name__}: {str(exc)[:160]}"
                if candidates:
                    _evaluate(candidates, position.bot, position.turn, predict, deadline,
                              CHAIN_ROLLOUT if position.chain else ROLLOUT, rng)
                    result.sums += np.asarray([c.score for c in candidates]).reshape(-1, len(roots)).sum(axis=0)
                    result.count += len(candidates) // len(roots)
        except TimeoutError:
            result.timeout = True
            break
    return result


def search_position(request, priors, carry, history, revealed, pool, predict, deadline, rng,
                    *, position=None, roots=None, opponent_state=None, bot=None, workers=None,
                    diagnostics=None):
    if position is None:
        game = request.input.global_
        msg = request.input.action_msg.data
        bot = int(not game.is_first)
        position = Position(request, bot)
        if position.chain and not free_chain_window(position, request.search_state.open_chain, msg.forced):
            if diagnostics is not None:
                diagnostics.append("skipped")
            if SEARCH_LOG:
                print("[search] chain skipped (not a free chain window)", flush=True)
            return None, 0
        roots = _root_options(request.input, priors)
        opponent_state = tuple(x[0] for x in F.init_rstate())
        carry = tuple(x[0] for x in carry)
    states = [opponent_state] * 2
    states[bot] = carry
    payload = (position, roots, states, history, revealed)
    if workers is None:
        result = _world_scores(*payload, pool, predict, deadline, rng, SAMPLES)
    else:
        result = workers.evaluate(payload, deadline, rng)
    # Each compared move has exactly the same sample denominator.
    if result.count < min(2, SAMPLES):
        if diagnostics is not None:
            diagnostics.append(f"error: {result.error}" if result.error else
                               "timeout" if result.timeout else "nosample")
        return None, result.count
    mean = result.sums / result.count
    prior = np.asarray([priors[r[0]] for r in roots])
    score = mean + PRIOR * prior
    best = int(score.argmax())
    top = int(prior.argmax())
    margin = CHAIN_MARGIN if position.chain else MARGIN
    overruled = best != top and score[best] - score[top] >= margin
    if not overruled:
        best = top
    if SEARCH_LOG:
        print("[search] " + ("chain" if position.chain else "main") + f" worlds={result.count} " +
              " ".join(f"opt{r[0]}:p={prior[i]:.2f},v={mean[i]:+.2f}" for i, r in enumerate(roots)) +
              f" -> opt{roots[best][0]}" + (" OVERRULED" if overruled else ""), flush=True)
    return roots[best][0], result.count


def worker_batches():
    from .lookahead import STOCHASTIC_BATCHES

    worlds = min(WORLDS_PER_BATCH, (SAMPLES + PROCESSES - 1) // PROCESSES)
    width = next(n for n in STOCHASTIC_BATCHES if n >= worlds * TOP_K)
    return tuple(n for n in STOCHASTIC_BATCHES if n <= width)


def _live_policy(root, checkpoint, codes, native_codes):
    from . import nexus_server  # noqa: F401 - configure the live agent
    from ygoinf.jax_inf import get_probs_and_value

    os.chdir(root / "external/ygo-agent/scripts")
    flags = dict(line.split()[:2] for line in native_codes.read_text().splitlines() if line.strip())
    with TemporaryDirectory(prefix="yuginath-puzzle-") as temp:
        ordered_codes = Path(temp) / "codes.txt"
        ordered_codes.write_text("".join(
            f"{code} {flags[code] if code in flags else int(Path(f'script/c{code}.lua').is_file())}\n"
            for code in codes.read_text().split()
        ))
        init_replay("english", None, ordered_codes)
    model = F.Predictor.load(str(checkpoint), 1)

    def predict(obs, state):
        return jax.device_get(get_probs_and_value(model.loaded, state, obs))

    sample = F.sample_input()
    for size in worker_batches():
        obs = {key: np.repeat(value[None], size, axis=0) for key, value in sample.items()}
        state = tuple(np.repeat(value, size, axis=0) for value in F.init_rstate())
        predict(obs, state)
    return MetaPool(root / "runs/meta/decks"), predict


def _serve_worlds(conn, init, args, cpu):
    try:
        if cpu is not None:
            os.sched_setaffinity(0, {cpu})
        pool, predict = init(*args)
        conn.send(None)
        while True:
            payload, deadline, seed, count = conn.recv()
            try:
                result = _world_scores(*payload, pool, predict, deadline, np.random.default_rng(seed), count)
            except Exception as exc:
                result = WorldScores(np.zeros(len(payload[1])), error=f"{type(exc).__name__}: {exc}")
            conn.send(result)
    except (EOFError, KeyboardInterrupt):
        pass
    except Exception as exc:
        try:
            conn.send(f"{type(exc).__name__}: {exc}")
        except OSError:
            pass
    finally:
        conn.close()


def _worker_cpus():
    if not hasattr(os, "sched_getaffinity"):
        return [None] * PROCESSES
    cpus = sorted(os.sched_getaffinity(0))
    # Spread across physical cores first. Keep inherited taskset limits.
    def core(cpu):
        try:
            return Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text().strip()
        except OSError:
            return str(cpu)
    physical = {}
    for cpu in cpus:
        physical.setdefault(core(cpu), cpu)
    physical = list(physical.values())
    return [physical[i % len(physical)] for i in range(PROCESSES)]


@dataclass
class _Worker:
    conn: object
    process: object
    started: float
    ready: bool = False
    late: float | None = None


class ParallelWorlds:
    """Persistent isolated workers. Each scores all root moves on its own worlds."""

    def __init__(self, init, args):
        self.init = init
        self.args = args
        self.workers = {}
        self.cpus = _worker_cpus()
        self.retry_after = {}
        self.error = None

    def start(self):
        ctx = get_context("spawn")
        for i, cpu in enumerate(self.cpus):
            if i in self.workers or monotonic() < self.retry_after.get(i, 0):
                continue
            conn, child = ctx.Pipe()
            proc = ctx.Process(target=_serve_worlds, args=(child, self.init, self.args, cpu), daemon=True)
            try:
                proc.start()
            except Exception as exc:
                conn.close()
                self.error = str(exc)
                self.retry_after[i] = monotonic() + 30
            else:
                self.workers[i] = _Worker(conn, proc, monotonic())
            finally:
                child.close()

    def _stop(self, i, reason=None):
        worker = self.workers.pop(i)
        worker.conn.close()
        if worker.process.is_alive():
            worker.process.kill()
        worker.process.join(timeout=0)
        if reason:
            self.error = str(reason)
            self.retry_after[i] = monotonic() + 30

    def close(self):
        for i in list(self.workers):
            self._stop(i)

    def _available(self):
        ready = {}
        now = monotonic()
        for i, worker in list(self.workers.items()):
            try:
                if not worker.ready:
                    if not worker.conn.poll(0):
                        if now - worker.started >= 120:
                            raise TimeoutError("world worker initialization timed out")
                        continue
                    error = worker.conn.recv()
                    if error is not None:
                        raise RuntimeError(error)
                    worker.ready = True
                if worker.late is not None:
                    if not worker.conn.poll(0):
                        if now - worker.late >= 5:
                            raise TimeoutError("world worker did not finish")
                        continue
                    worker.conn.recv()
                    worker.late = None
                ready[i] = worker
            except (EOFError, OSError, RuntimeError) as exc:
                self._stop(i, str(exc) or "world worker exited")
        return ready

    def warm(self):
        self.start()
        deadline = monotonic() + 120
        while monotonic() < deadline:
            ready = self._available()
            pending = [w.conn for w in self.workers.values() if not w.ready]
            if not pending:
                if not ready:
                    raise RuntimeError(self.error or "No search world workers started")
                return
            wait(pending, timeout=max(0, deadline - monotonic()))
        raise TimeoutError("Search world workers did not initialize")

    def evaluate(self, payload, deadline, rng):
        result = WorldScores(np.zeros(len(payload[1])))
        self.start()
        ready = self._available()
        if not ready:
            result.error = self.error
            return result
        pending = {}
        for shard, (i, worker) in enumerate(ready.items()):
            count = SAMPLES // len(ready) + (shard < SAMPLES % len(ready))
            try:
                worker.conn.send((payload, deadline - 0.04, int(rng.integers(2**32)), count))
                pending[worker.conn] = (i, worker)
            except (EOFError, OSError) as exc:
                self._stop(i, str(exc) or "world worker exited")
                result.error = self.error
        while pending:
            finished = wait(pending, timeout=max(0, deadline - monotonic()))
            if not finished:
                result.timeout = True
                for _, worker in pending.values():
                    worker.late = monotonic()
                break
            for conn in finished:
                i, worker = pending.pop(conn)
                try:
                    result.add(worker.conn.recv())
                except (EOFError, OSError) as exc:
                    self._stop(i, str(exc) or "world worker exited")
                    result.error = self.error
        return result


class PositionWorker:
    """Keep speculative engines outside the Nexus server process."""

    def __init__(self):
        self.lock = threading.Lock()
        self.workers = None
        self.key = None
        self.rng = np.random.default_rng()

    def _warm(self, key):
        if key != self.key:
            if self.workers is not None:
                self.workers.close()
            self.workers = ParallelWorlds(_live_policy, key)
            self.key = key
        self.workers.start()

    def warm(self, key):
        with self.lock:
            self._warm(key)

    def close(self):
        with self.lock:
            if self.workers is not None:
                self.workers.close()

    def choose(self, key, req, priors, carry, history, revealed, budget):
        if not self.lock.acquire(blocking=False):
            return None, 0
        try:
            self._warm(key)
            return search_position(req, priors, carry, history, revealed, None, None,
                                   monotonic() + budget, self.rng, workers=self.workers)
        finally:
            self.lock.release()
