"""Sample hidden cards and evaluate legal Nexus moves in fresh puzzle positions."""

from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from multiprocessing import get_context
import os
from pathlib import Path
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
SAMPLES = int(os.environ.get("YN_SEARCH_SAMPLES", "8"))
WORLDS_PER_BATCH = int(os.environ.get("YN_SEARCH_BATCH", str(SAMPLES)))  # all worlds in one model pass
# YN_SEARCH_NEXT_TURN=1: deterministic rollouts to the bot's next turn (the
# variant that won 88% offline); otherwise short stochastic rollouts.
ROLLOUT = (SearchOptions(next_turn=True, stochastic=False, chains=True)
           if os.environ.get("YN_SEARCH_NEXT_TURN") == "1" else
           SearchOptions(stochastic=True, chains=True,
                         max_decisions=int(os.environ.get("YN_SEARCH_DEPTH", "2"))))
# Blend in the policy prior, and only leave the policy's move for a clear gain.
PRIOR = float(os.environ.get("YN_SEARCH_PRIOR", "0"))
MARGIN = float(os.environ.get("YN_SEARCH_MARGIN", "0"))


class PositionCard(Card):
    owner: int | None = Field(default=None, ge=0, le=1)


class PositionInput(Input):
    cards: list[PositionCard] = Field(min_length=2, max_length=160)


class SearchState(BaseModel):
    my_deck_size: int | None = Field(default=None, ge=0, le=60)
    my_extra: list[int] = Field(default_factory=list, max_length=15)
    opponent_reveals: dict[int, int] = Field(default_factory=dict, max_length=160)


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
        self.decks = []
        self.types = {}
        self.main = Counter()
        self.extra = Counter()
        for path in sorted(directory.glob("*.ydk")):
            deck = read_ydk(path)
            main = Counter(c for c in deck.main if self.type_of(c) and not self.type_of(c) & EXTRA)
            extra = Counter(c for c in deck.extra if self.type_of(c) & EXTRA)
            if main:
                self.decks.append((main, extra))
                self.main.update(main)
                self.extra.update(extra)

    def type_of(self, code):
        if code not in self.types:
            self.types[code] = puzzle_card_type(code)
        return self.types[code]

    def beliefs(self, seen):
        # Weight whole decks by their agreement with revealed cards, with
        # smoothing for off-list techs and sideboarding.
        known = Counter({c: n for c, n in seen.items() if self.type_of(c) & (MONSTER | SPELL_TRAP)
                         and not self.type_of(c) & TOKEN})
        errors = np.array([sum((known - (m + x)).values()) for m, x in self.decks])
        weights = np.exp(-1.6 * (errors - errors.min())) if len(errors) else errors
        priors = weights / weights.sum() if len(weights) else None
        return known, priors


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

    def sample(self, pool, seen, priors, rng):
        if any(not pool.type_of(c) for c in self.my_deck):
            raise ValueError("Own deck contains a card missing from the core")
        extra = self.my_extra - Counter(s.code for s in self.known if s.owner == self.bot)
        opponent_visible = Counter(s.code for s in self.known if s.owner != self.bot)
        main, opponent_extra = pool.decks[rng.choice(len(pool.decks), p=priors)] if pool.decks else (Counter(), Counter())
        stock = ((main + opponent_extra) | seen) - opponent_visible
        used = opponent_visible.copy()
        meta = pool.main + pool.extra
        # Use the sampled archetype first, then the revealed cards and meta
        # frequencies when that deck cannot fill a particular type of slot.
        cards = [(s, s.code) for s in self.known]
        order = {"extra": 0, "mzone": 1, "szone": 2}
        for slot in sorted(self.hidden, key=lambda s: order.get(s.zone, 3)):
            if slot.player == self.bot:
                if slot.zone != "extra" or not extra:
                    raise ValueError("Own visible cards are incomplete")
                choices = extra
            else:
                def fits(code):
                    typ = pool.type_of(code)
                    if slot.zone == "extra" and slot.material < 0:
                        return typ & EXTRA
                    if slot.zone == "mzone" and slot.material < 0:
                        return typ & MONSTER
                    if slot.zone == "szone":
                        return typ & SPELL_TRAP or (slot.pos & 5 and typ & 0x1000000)
                    if slot.zone in ("deck", "hand"):
                        return not typ & EXTRA and typ & (MONSTER | SPELL_TRAP)
                    return typ & (MONSTER | SPELL_TRAP)

                choices = {c: n for c, n in stock.items() if n > 0 and fits(c)}
                if not choices:
                    choices = {c: n + 6 * seen[c] for c, n in (meta + seen).items()
                               if used[c] < max(3, seen[c]) and fits(c)}
            if not choices:
                raise ValueError(f"Cannot sample a card for {slot.zone}")
            codes, counts = zip(*choices.items())
            weights = np.asarray(counts, dtype=float)
            code = int(rng.choice(codes, p=weights / weights.sum()))
            if slot.player == self.bot:
                extra -= Counter({code: 1})
            else:
                stock[code] -= 1
                used[code] += 1
            cards.append((slot, code))

        for seq, code in enumerate(rng.permutation(self.my_deck)[:self.my_deck_size]):
            cards.append((Slot(int(code), self.bot, self.bot, "deck", seq, 8), int(code)))
        # A shuffled opponent deck is sampled into its existing slots.
        cards.sort(key=lambda x: (x[0].material >= 0, x[0].player, LOCATIONS[x[0].zone],
                                  x[0].seq, x[0].material))
        return [slot.native(code) for slot, code in cards]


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


def search_position(request, priors, carry, history, revealed, pool, predict, deadline, rng,
                    *, position=None, roots=None, opponent_state=None, bot=None):
    # position/roots/opponent_state/bot: precomputed by the offline no-peek
    # test (yuginath/nopeek.py); live requests leave them unset.
    if position is None:
        game = request.input.global_
        msg = request.input.action_msg.data
        bot = int(not game.is_first)
        position = Position(request, bot)
        if msg.msg_type == "select_chain" and (msg.forced or game.phase.value.startswith("damage")):
            return None, 0
        roots = _root_options(request.input, priors)
        states = [tuple(x[0] for x in F.init_rstate())] * 2
        states[bot] = tuple(x[0] for x in carry)
    else:
        states = [opponent_state] * 2
        states[bot] = carry
    seen, beliefs = pool.beliefs(revealed)
    total = np.zeros(len(roots))
    complete = 0
    for _ in range(0, SAMPLES, WORLDS_PER_BATCH):
        try:
            with ExitStack() as batch:
                candidates = []
                for _ in range(WORLDS_PER_BATCH):
                    _check_time(deadline)
                    try:
                        with ExitStack() as world:
                            cards = position.sample(pool, seen, beliefs, rng)
                            seed = int(rng.integers(2**32))
                            branches = []
                            for root in roots:
                                _check_time(deadline)
                                duel = PuzzleDuel(seed, cards, position.lp, position.turn,
                                                  position.turn_player, position.phase, bot, position.chain,
                                                  history)
                                world.callback(duel.close)
                                action = _match(root, duel.actions())
                                if action is None:
                                    raise ValueError("Live action absent or ambiguous in puzzle")
                                duel.step(action)
                                branches.append(_Candidate(duel, list(states), root[0]))
                            batch.enter_context(world.pop_all())
                            candidates.extend(branches)
                    except (ValueError, RuntimeError):
                        continue
                if candidates:
                    _evaluate(candidates, bot, position.turn, predict, deadline, ROLLOUT, rng)
                    total += np.asarray([c.score for c in candidates]).reshape(-1, len(roots)).sum(axis=0)
                    complete += len(candidates) // len(roots)
        except TimeoutError:
            break
    # Each compared move has exactly the same sample denominator.
    if complete < WORLDS_PER_BATCH:
        return None, complete
    mean = total / complete
    prior = np.asarray([priors[r[0]] for r in roots])
    score = mean + PRIOR * prior
    best = int(score.argmax())
    top = int(prior.argmax())
    if best != top and score[best] - score[top] < MARGIN:
        best = top
    return roots[best][0], complete


def _serve(conn, root, checkpoint, codes, native_codes):
    try:
        # Bind the same agent configuration and use the same card-id ordering
        # as the real predictor, in a process dedicated to speculative work.
        from . import nexus_server  # noqa: F401
        from ygoinf.jax_inf import get_probs_and_value

        os.chdir(root / "external/ygo-agent/scripts")
        F.init_code_list(str(codes))
        flags = dict(line.split()[:2] for line in native_codes.read_text().splitlines() if line.strip())
        with TemporaryDirectory(prefix="yuginath-puzzle-") as temp:
            ordered_codes = Path(temp) / "codes.txt"
            ordered_codes.write_text("".join(
                f"{code} {flags[code] if code in flags else int(Path(f'script/c{code}.lua').is_file())}\n"
                for code in codes.read_text().split()
            ))
            init_replay("english", None, ordered_codes)
        pool = MetaPool(root / "runs/meta/decks")
        model = F.Predictor.load(str(checkpoint), 1)

        def predict(obs, state):
            return jax.device_get(get_probs_and_value(model.loaded, state, obs))

        sample = F.sample_input()
        for size in (TOP_K, 8):
            obs = {key: np.repeat(value[None], size, axis=0) for key, value in sample.items()}
            state = tuple(np.repeat(value, size, axis=0) for value in F.init_rstate())
            predict(obs, state)
        conn.send(None)
        rng = np.random.default_rng()
        while True:
            request, priors, carry, history, revealed, deadline = conn.recv()
            try:
                result = search_position(request, priors, carry, history, revealed, pool, predict,
                                         deadline, rng)
            except Exception as exc:
                print(f"[nexus search] {type(exc).__name__}: {exc}", flush=True)
                result = (None, 0)
            conn.send(result)
    except EOFError:
        pass
    except Exception as exc:
        try:
            conn.send(f"{type(exc).__name__}: {exc}")
        except OSError:
            pass
    finally:
        conn.close()


class PositionWorker:
    """Keep a stuck or crashed native speculative duel out of the API process."""

    def __init__(self):
        self.lock = threading.Lock()
        self.process = self.conn = self.key = None
        self.ready = False
        self.late = None
        self.retry_at = 0.0
        self.started = 0.0

    def _stop(self):
        if self.conn is not None:
            self.conn.close()
        if self.process is not None and self.process.pid is not None and self.process.is_alive():
            self.process.kill()
        self.process = self.conn = None
        self.ready = False
        self.late = None

    def close(self):
        with self.lock:
            self._stop()

    def _start(self, key):
        self._stop()
        self.key = key
        ctx = get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.process = ctx.Process(target=_serve, args=(child, *key), daemon=True)
        try:
            self.process.start()
            self.started = monotonic()
        finally:
            child.close()

    def warm(self, key):
        if self.lock.acquire(blocking=False):
            try:
                if key != self.key or (self.process is None and monotonic() >= self.retry_at):
                    self._start(key)
            except Exception as exc:
                self._failed(exc)
            finally:
                self.lock.release()

    def _failed(self, exc):
        print(f"[nexus search] worker unavailable: {exc}", flush=True)
        self._stop()
        self.retry_at = monotonic() + 30

    def choose(self, key, req, priors, carry, history, revealed, budget):
        self.warm(key)
        if not self.lock.acquire(blocking=False):
            return None, 0
        try:
            if self.process is None or self.key != key:
                return None, 0
            if not self.ready:
                if not self.conn.poll(0):
                    if monotonic() - self.started > 120:
                        raise TimeoutError("worker initialization did not finish")
                    return None, 0
                error = self.conn.recv()
                if error is not None:
                    raise RuntimeError(error)
                self.ready = True
            if self.late is not None:
                if not self.conn.poll(0):
                    if monotonic() - self.late > 5:
                        raise TimeoutError("worker did not return")
                    return None, 0
                self.conn.recv()
                self.late = None
            deadline = monotonic() + budget
            self.conn.send((req, priors, carry, history, revealed, deadline - 0.06))
            if self.conn.poll(max(0.0, deadline - monotonic())):
                return self.conn.recv()
            self.late = monotonic()
        except Exception as exc:
            self._failed(exc)
        finally:
            self.lock.release()
        return None, 0
