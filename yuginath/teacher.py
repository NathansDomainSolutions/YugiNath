"""Batched look-ahead teacher: many self-play games searched at once, network on the GPU.

AlphaZero's engineering trick. Every game (and every search rollout inside it) is a Python
generator that pauses whenever it needs the network; the scheduler stacks the waiting
positions of all games into one batch, runs it on the GPU, and hands each game its row.
The engine work (playing moves, replaying branches) stays on the CPU.

Search at each idle / battle / chain decision (as yuginath/lookahead.py, next-turn mode):
  * candidates: the network's top K-1 moves, plus one more drawn from the policy with
    Dirichlet noise (exploration: tries moves the network wouldn't)
  * each candidate is played on a branch of the real duel and rolled out greedily to the
    root player's next turn (max 60 decisions); its score is the end value (or the result)
  * the game plays the best candidate (score + PRIOR_WEIGHT * prior)

Saved per game (game-NNNNN.npz, written atomically), one row per searched decision:
  observation + the LSTM state the network had there (carry_0/1), `targets` (one-hot of the
  move played), `q` (score of each searched option, NaN for the rest), `prior` (the network's
  policy) and `root_value` (its value estimate). distill.py builds soft policy targets and
  value targets from them.

--worlds 0 (default): the search sees the true engine state (opponent's hand, deck order).
--worlds N: no peeking. Each candidate is scored over N sampled worlds built from what the actor
could see (yuginath/nopeek.py + nexus_search.py): the opponent's hidden cards are guessed from
revealed cards and the meta pool, both decks are reshuffled, and the opponent's network memory is
reset (the real one encodes its hand). Fair targets, and it averages over the luck of draws;
about N times the network work per search. The student never sees hidden cards either way, and
every gate is played without them.

    cd external/ygo-agent/scripts && python -m yuginath.teacher CKPT OUT --deck D --opponents DIR
"""

from __future__ import annotations

import argparse
from collections import Counter
import os
import random
import signal
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
# No GPU autotuning: it took ~30 s per batch shape and crashed ptxas (2026-12-03); the gain at
# these batch sizes is negligible.
os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_gpu_autotune_level=0").strip()

import numpy as np  # noqa: E402

TOP_K = 4
PRIOR_WEIGHT = 0.2
DIRICHLET = 0.3
BUCKETS = (32, 128, 512)  # each shape costs ~30 s of GPU compile (cached on disk after the first run)
NUM_OPTIONS = 24


def _load(checkpoint: str, sample: dict, num_embeddings: int):
    import flax
    import jax
    from jax.experimental.compilation_cache import compilation_cache

    compilation_cache.set_cache_dir(os.path.expanduser("~/.cache/jax"))
    from ygoai.rl.jax.agent import ModelArgs, RNNAgent
    from dataclasses import asdict

    agent = RNNAgent(**asdict(ModelArgs()), embedding_shape=num_embeddings)
    state = agent.init_rnn_state(1)
    params = jax.jit(agent.init)(jax.random.PRNGKey(0), sample, state)
    params = jax.device_put(flax.serialization.from_bytes(params, Path(checkpoint).read_bytes()))

    @jax.jit
    def forward(params, obs, state):
        next_state, logits, value = agent.apply(params, obs, state)[:3]
        return next_state, jax.nn.softmax(logits), value

    def predict(obs, state):
        ns, probs, value = jax.device_get(forward(params, obs, state))
        return ns, np.asarray(probs), np.asarray(value).reshape(-1)

    init_row = tuple(np.asarray(x[0]) for x in agent.init_rnn_state(1))
    t0 = time.time()
    for n in BUCKETS:  # compile every batch shape before the games start
        obs = {k: (np.repeat(v, n, axis=0) if v is not None else None) for k, v in sample.items()}
        predict(obs, tuple(np.stack([x] * n) for x in init_row))
    print(f"[teacher] network compiled in {time.time() - t0:.0f} s", flush=True)
    return predict, init_row


def _stack_obs(rows):
    keys = rows[0].keys()
    return {k: (np.concatenate([r[k] for r in rows]) if rows[0][k] is not None else None) for k in keys}


class MemoryRecycle(Exception):
    pass


class Teacher:
    def __init__(self, a):
        from yuginath.lookahead import SearchOptions
        from yuginath.replay import init_replay, new_from_history

        self.a = a
        self.new_from_history = new_from_history
        self.options = SearchOptions(next_turn=True, chains=True)
        # One engine deck table: the champion plus the opponent pool, under unique names.
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        os.symlink(Path(a.deck).resolve(), d / "zz_champion.ydk")
        self.opponents = []
        if a.opponents:
            for i, ydk in enumerate(sorted(Path(a.opponents).glob("*.ydk"))):
                name = f"opp{i:03d}"
                os.symlink(ydk.resolve(), d / f"{name}.ydk")
                self.opponents.append(name)
        if not self.opponents:
            self.opponents = ["zz_champion"]
        init_replay(a.lang, d, a.code_list_file)
        self.rng = np.random.default_rng(a.seed)
        sample_duel = new_from_history(1, ("zz_champion", "zz_champion"), ())
        sample = sample_duel.obs
        sample_duel.close()
        self.predict, self.init_row = _load(a.checkpoint, sample, a.num_embeddings)
        self.worlds = a.worlds
        if self.worlds:
            from yuginath.nexus_search import MetaPool
            self.pool = MetaPool(Path(a.opponents) if a.opponents else Path(a.deck).parent)
        self.out = Path(a.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.saved = self.decisions = self.rows = 0
        self.tag = f"{os.getpid()}-{a.seed % 100000:05d}"  # unique across in-place restarts
        self.t0 = time.time()

    # ------------------------------------------------------------------ one game
    def game(self, seed: int, ex: list):
        """Play one game; searched decisions are appended to ex as they happen, so an
        unfinished game's decisions can still be saved when the teacher is stopped."""
        from yuginath.lookahead import _Candidate, _is_leaf, is_search_decision

        rng = np.random.default_rng(seed)
        opp = self.opponents[int(rng.integers(len(self.opponents)))]
        decks = ("zz_champion", opp) if rng.random() < 0.5 else (opp, "zz_champion")
        duel = self.new_from_history(seed, decks, ())
        states = [self.init_row, self.init_row]
        revealed = [Counter(), Counter()]
        try:
            while not duel.done:
                actor = duel.to_play
                prev = states[actor]
                [(ns, probs, value)] = yield [(duel.obs, prev)]
                states[actor] = ns
                n = duel.num_options
                priors = probs[:n]
                action = int(priors.argmax())
                if is_search_decision(duel, self.options):
                    root_turn = duel.turn
                    order = np.argsort(-priors, kind="stable")
                    cands = list(order[:min(n, TOP_K - 1)])
                    rest = [int(x) for x in order if x not in cands]
                    if rest:  # one exploratory candidate: policy + Dirichlet noise
                        noise = rng.dirichlet([DIRICHLET] * n)
                        mix = 0.75 * priors + 0.25 * noise
                        w = mix[rest] / mix[rest].sum()
                        cands.append(int(rng.choice(rest, p=w)))
                    branches = []
                    if self.worlds:
                        branches, cands = self._worlds(duel, actor, cands, priors, states, revealed, rng)
                        if not branches:
                            duel.step(action)
                            continue
                    else:
                        for c in cands:
                            b = self.new_from_history(seed, decks, duel._responses)
                            b.step(int(c))
                            branches.append(_Candidate(b, list(states), int(c)))
                    try:
                        while True:
                            pending = []
                            for c in branches:
                                if c.score is not None:
                                    continue
                                if c.duel.done:
                                    w_ = c.duel.winner
                                    c.score = 0.0 if w_ is None else (1.0 if w_ == actor else -1.0)
                                else:
                                    pending.append(c)
                            if not pending:
                                break
                            res = yield [(c.duel.obs, c.states[c.duel.to_play]) for c in pending]
                            for c, (cns, cp, cv) in zip(pending, res):
                                ca = c.duel.to_play
                                if _is_leaf(c, actor, root_turn, self.options):
                                    leaf = float(np.clip(cv, -1.0, 1.0))
                                    c.score = leaf if ca == actor else -leaf
                                else:
                                    c.states[ca] = cns
                                    c.duel.step(int(cp[:c.duel.num_options].argmax()))
                                    c.decisions += 1
                                    c.own_decisions += int(ca == actor)
                    finally:
                        for c in branches:
                            c.duel.close()
                    q = np.full(NUM_OPTIONS, np.nan, np.float32)
                    sums, counts = {}, {}
                    for c in branches:  # mean over worlds (one world when peeking)
                        sums[c.action] = sums.get(c.action, 0.0) + c.score
                        counts[c.action] = counts.get(c.action, 0) + 1
                    acts = np.array(sorted(sums))
                    mean = np.array([sums[x] / counts[x] for x in acts])
                    q[acts] = mean
                    scores = mean + PRIOR_WEIGHT * priors[acts]
                    action = int(acts[int(np.argmax(scores))])
                    onehot = np.zeros(NUM_OPTIONS, np.float32)
                    onehot[action] = 1.0
                    # A non-finite network output on one position poisoned a whole distill
                    # (round 30, 2026-12-03): never save one.
                    if np.isfinite(probs).all() and np.isfinite(value) and np.isfinite(q[~np.isnan(q)]).all() \
                            and all(np.isfinite(x).all() for x in prev):
                        ex.append((duel.obs, prev, onehot, q, probs.astype(np.float32), float(value)))
                duel.step(action)
        finally:
            duel.close()

    def _worlds(self, duel, actor, cands, priors, states, revealed, rng):
        """Candidates rolled out in self.worlds sampled worlds (no peeking). Only worlds where every
        candidate could be rebuilt count, so all candidates share one denominator."""
        from yuginath.lookahead import CHAIN, _Candidate, _message
        from yuginath.nexus_search import _match, free_chain_window
        from yuginath.nopeek import visible_position
        from yuginath.replay import PuzzleDuel

        chain = _message(duel) == CHAIN
        position, opp_public = visible_position(duel._duel.dump_position(), actor, chain)
        revealed[actor] |= opp_public
        native = duel._duel.position_actions()
        cands = list(cands)
        if chain:
            if not free_chain_window(position, None if duel._duel.has_open_chain() else ()):
                return [], cands
            skip = next((i for i, x in enumerate(native) if x[0] == 9), None)
            if skip is None:
                return [], cands
            if skip not in cands:
                cands[-1] = skip
        roots = [(int(i), *native[i]) for i in cands]
        beliefs = self.pool.beliefs(revealed[actor])
        wstates = [self.init_row, self.init_row]  # the opponent's real memory would leak its hand
        wstates[actor] = states[actor]
        branches = []
        for _ in range(self.worlds):
            made = []
            try:
                cards = position.sample(self.pool, beliefs, rng)
                wseed = int(rng.integers(2**32))
                for root in roots:
                    d = PuzzleDuel(wseed, cards, position.lp, position.turn, position.turn_player,
                                   position.phase, actor, position.chain, None)
                    made.append(d)
                    act = _match(root, d.actions())
                    if act is None:
                        raise ValueError("no match")
                    d.step(act)
            except (ValueError, RuntimeError):
                for d in made:
                    d.close()
                continue
            branches += [_Candidate(d, list(wstates), root[0]) for d, root in zip(made, roots)]
        return branches, cands

    def save(self, ex):
        if not ex:
            return
        obs, states, targets, q, prior, value = zip(*ex)
        arrays = {k: np.concatenate([o[k] for o in obs]) for k in obs[0] if obs[0][k] is not None}
        arrays.update({f"carry_{i}": np.stack([s[i] for s in states]) for i in range(len(states[0]))})
        arrays.update(targets=np.stack(targets), q=np.stack(q), prior=np.stack(prior),
                      root_value=np.array(value, np.float32))
        path = self.out / f"game-{self.tag}-{self.saved:05d}.npz"
        tmp = self.out / f".tmp-{self.tag}-{self.saved:05d}.npz"
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, path)
        self.saved += 1
        self.decisions += len(ex)

    # ------------------------------------------------------------------ scheduler
    def _new(self, seeds):
        ex = []
        g = self.game(seeds.randrange(2**31 - 1), ex)
        return g, ex, next(g)

    def run(self):
        a = self.a
        seeds = random.Random(a.seed)
        games, waiting, self.live = [], [], []
        for _ in range(a.games):
            g, ex, req = self._new(seeds)
            games.append(g)
            self.live.append(ex)
            waiting.append(req)
        last = time.time()
        while games and (a.max_games == 0 or self.saved < a.max_games):
            rows = [r for req in waiting for r in req]
            results = []
            for s in range(0, len(rows), BUCKETS[-1]):
                chunk = rows[s:s + BUCKETS[-1]]
                width = next(b for b in BUCKETS if b >= len(chunk))
                chunk = chunk + [chunk[-1]] * (width - len(chunk))
                obs = _stack_obs([r[0] for r in chunk])
                st = tuple(np.stack([r[1][i] for r in chunk]) for i in range(len(chunk[0][1])))
                ns, probs, values = self.predict(obs, st)
                for i in range(min(BUCKETS[-1], len(rows) - s)):
                    # Copy the row: a view (x[i]) keeps the whole batch array (up to 512 rows,
                    # ~2 MB) alive for as long as the game holds the state; that was the
                    # "leak" (~0.4 GB/min per teacher, 2026-12-03).
                    results.append((tuple(np.array(x[i]) for x in ns), probs[i].copy(), float(values[i])))
            self.rows += len(rows)
            k = 0
            for gi in range(len(games)):
                req = waiting[gi]
                out = results[k:k + len(req)]
                k += len(req)
                try:
                    waiting[gi] = games[gi].send(out)
                except StopIteration:
                    self.save(self.live[gi])
                    games[gi], self.live[gi], waiting[gi] = self._new(seeds)
                except Exception as e:  # one broken game must not stop the teacher
                    print(f"[teacher] game error: {type(e).__name__}: {e}", flush=True)
                    self.save(self.live[gi])  # its earlier decisions are still good
                    games[gi], self.live[gi], waiting[gi] = self._new(seeds)
            if time.time() - last > 60:
                last = time.time()
                rss_gb = int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30
                if rss_gb > a.max_rss_gb:  # leaks ~0.4 GB/min (2026-12-03): recycle before the OOM killer does
                    raise MemoryRecycle(rss_gb)
                dt = time.time() - self.t0
                print(f"[teacher] {self.saved} games, {self.decisions} searched decisions, "
                      f"{self.decisions / dt * 60:.0f}/min, {self.rows / dt:.0f} positions/s", flush=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("out")
    p.add_argument("--deck", required=True)
    p.add_argument("--opponents", default="", help="directory of opponent .ydk files (default: mirror)")
    p.add_argument("--code-list-file", default="")
    p.add_argument("--num-embeddings", type=int, default=16384)
    p.add_argument("--lang", default="english")
    p.add_argument("--games", type=int, default=64, help="games played at once")
    p.add_argument("--max-games", type=int, default=0, help="stop after this many (0: until killed)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-rss-gb", type=float, default=4.5, help="save and restart in place above this RAM use")
    p.add_argument("--worlds", type=int, default=0, help="0: search sees hidden cards; N: N sampled worlds, no peeking")
    a = p.parse_args(argv)
    if not Path("script").is_dir():
        raise SystemExit("run from external/ygo-agent/scripts (card scripts)")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    t = Teacher(a)
    print(f"[teacher] ready: {a.games} games at once, {len(t.opponents)} opponent decks", flush=True)
    recycle = None
    try:
        t.run()
    except SystemExit:
        pass
    except MemoryRecycle as e:
        recycle = e
    finally:  # stopped (end of round): keep the searched decisions of unfinished games
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        for ex in getattr(t, "live", []):
            t.save(ex)
    if recycle is not None:
        print(f"[teacher] {recycle.args[0]:.1f} GB RAM: saved {t.saved} games, restarting in place", flush=True)
        args = list(argv if argv is not None else sys.argv[1:])
        if "--seed" in args:
            i = args.index("--seed")
            args[i + 1] = str(int(args[i + 1]) + 1)
        else:
            args += ["--seed", str(a.seed + 1)]
        os.execv(sys.executable, [sys.executable, "-u", "-m", "yuginath.teacher", *args])
    print(f"[teacher] done: {t.saved} games, {t.decisions} searched decisions", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
