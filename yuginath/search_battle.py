"""Evaluate one frozen checkpoint in alternating seats with and without look-ahead."""

from collections import Counter
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
import random
from time import monotonic

import flax
import jax
import numpy as np

from .lookahead import STOCHASTIC_BATCHES, TOP_K, SearchOptions
from .search_worker import SearchWorker
from .replay import init_replay, new_from_history
from .stats import wilson_interval


def _load_policy(agent, checkpoint, sample, seed, batches):
    state = agent.init_rnn_state(1)
    params = jax.jit(agent.init)(jax.random.PRNGKey(seed), sample, state)
    params = jax.device_put(flax.serialization.from_bytes(params, Path(checkpoint).read_bytes()))

    @jax.jit
    def forward(params, obs, state):
        next_state, logits, value = agent.apply(params, obs, state)[:3]
        return next_state, jax.nn.softmax(logits), value

    def predict(obs, state):
        return jax.device_get(forward(params, obs, state))

    # Compilation can exceed the decision budget. Compile all rollout batch
    # shapes and synchronize outputs before starting the first game clock.
    for n in batches:
        batch = jax.tree.map(lambda x: np.repeat(x, n, axis=0), sample)
        predict(batch, agent.init_rnn_state(n))
    return predict


def init_worker(lang, deck, codes, model_args, embeddings, checkpoint, sample, seed, batches):
    """Initialize the private engine and compile the rollout policy in the worker."""
    from ygoai.rl.jax.agent import RNNAgent

    init_replay(lang, deck, codes)
    agent = RNNAgent(**model_args, embedding_shape=embeddings)
    return _load_policy(agent, checkpoint, sample, seed, batches)


def init_nopeek_worker(root, lang, codes, model_args, embeddings, checkpoint, sample, seed):
    from ygoai.rl.jax.agent import RNNAgent
    from .nexus_search import MetaPool, worker_batches
    from jax.experimental.compilation_cache import compilation_cache

    compilation_cache.set_cache_dir(os.path.expanduser("~/.cache/jax"))
    init_replay(lang, None, codes)
    agent = RNNAgent(**model_args, embedding_shape=embeddings)
    predict = _load_policy(agent, checkpoint, sample, seed, worker_batches())
    return MetaPool(root / "runs/meta/decks"), predict


def _validate(args):
    if args.env_id != "YGOPro-v1" or args.oppo_info or args.m1.oppo_info:
        raise ValueError("search requires YGOPro-v1 and ordinary player observations")
    if not Path(args.checkpoint1).samefile(args.checkpoint2) or args.m1 != args.m2:
        raise ValueError("search evaluation requires the same checkpoint and model for both seats")
    if args.num_episodes <= 0 or args.truncate or not args.accurate:
        raise ValueError("search evaluation runs a positive number of complete games")
    if args.record:
        raise ValueError("search evaluation does not support --record")


def run_search_battle(args, create_agent):
    _validate(args)
    options = SearchOptions(
        getattr(args, "search_next_turn", False),
        getattr(args, "search_stochastic", False),
        getattr(args, "search_chains", False),
    )
    budget = getattr(args, "search_budget", 1.5)
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("search budget must be positive and finite")
    os.environ.setdefault("JAX_PLATFORMS", args.xla_device or "cpu")
    os.environ.pop("YGOENV_LP_SHAPING", None)
    from jax.experimental.compilation_cache import compilation_cache
    compilation_cache.set_cache_dir(os.path.expanduser("~/.cache/jax"))

    if not Path("script").is_dir():
        raise ValueError("run battle.py from the ygo-agent/scripts directory so the engine can load card effects")
    deck = init_replay(args.lang, args.deck, args.code_list_file)
    decks = args.deck1 or deck, args.deck2 or deck
    engine_options = dict(max_options=args.max_options, n_history_actions=args.n_history_actions)
    agent = create_agent(args)
    seeds = random.Random(args.seed).sample(range(2**31 - 1), args.num_episodes)
    sample_duel = new_from_history(seeds[0], decks, (), **engine_options)
    try:
        sample = sample_duel.obs
    finally:
        sample_duel.close()
    predict = _load_policy(agent, args.checkpoint1, sample, seeds[0], (1,))
    factory_args = (
        args.lang, args.deck, args.code_list_file, asdict(args.m1),
        args.num_embeddings, args.checkpoint1, sample, seeds[0],
        STOCHASTIC_BATCHES if options.stochastic else (1, TOP_K),
    )
    if os.environ.get("YN_BIAS_ONLY") == "1":
        from contextlib import nullcontext
        from .bias import BiasChooser
        worker = BiasChooser()
        worker.options = options
        with nullcontext(worker):
            return _play_games(args, seeds, decks, engine_options, agent, predict, worker, budget)
    if getattr(args, "search_nopeek", False):
        from .nexus_search import CHAIN_ROLLOUT, ROLLOUT, ParallelWorlds
        from .nopeek import NoPeekSearcher
        root = Path(__file__).resolve().parents[1]
        bare = {k: v for k, v in sample.items() if k != "mask_"}
        worlds = ParallelWorlds(init_nopeek_worker, (
            root, args.lang, args.code_list_file, asdict(args.m1), args.num_embeddings,
            args.checkpoint1, bare, seeds[0],
        ))
        try:
            worlds.warm()
            worker = NoPeekSearcher(jax.tree.map(lambda x: x[0], agent.init_rnn_state(1)), worlds,
                                    chains=options.chains, seed=args.seed)
            worker.options = replace(CHAIN_ROLLOUT if worker.chains and not worker.main else ROLLOUT,
                                     chains=worker.chains)
            return _play_games(args, seeds, decks, engine_options, agent, predict, worker, budget)
        finally:
            worlds.close()
    with SearchWorker(init_worker, factory_args, options) as worker:
        return _play_games(args, seeds, decks, engine_options, agent, predict, worker, budget)


def _save_targets(directory, index, examples):
    if not examples:
        return
    obs, states, targets = zip(*examples)
    arrays = {key: np.concatenate([row[key] for row in obs]) for key in obs[0] if obs[0][key] is not None}
    arrays.update({f"carry_{i}": np.stack([state[i] for state in states]) for i in range(len(states[0]))})
    np.savez_compressed(directory / f"game-{index:04d}.npz", targets=np.stack(targets), **arrays)


def _play_games(args, seeds, decks, engine_options, agent, predict, worker, budget):
    seats = [{"games": 0, "wins": 0, "draws": 0} for _ in range(2)]
    # Index 0 is plain greedy, 1 is the seat assigned search.
    decision_count = [0, 0]
    decision_seconds = [0.0, 0.0]
    attempt_seconds = 0.0
    outcomes = Counter()
    errors = Counter()
    changed = 0
    output = getattr(args, "search_targets", "")
    target_dir = Path(output) if output else None
    if target_dir is not None:
        target_dir.mkdir(parents=True)
    target_count = 0

    for game_index, seed in enumerate(seeds):
        examples = []
        search_seat = (game_index + int(args.reverse)) % 2
        duel = new_from_history(seed, decks, (), **engine_options)
        try:
            states = [jax.tree.map(lambda x: x[0], agent.init_rnn_state(1)) for _ in range(2)]
            while not duel.done:
                actor = duel.to_play
                searching = target_dir is not None or actor == search_seat
                start = monotonic()
                previous_state = states[actor]
                state = jax.tree.map(lambda x: x[None], previous_state)
                state, probs, _ = predict(duel.obs, state)
                states[actor] = jax.tree.map(lambda x: x[0], state)
                priors = probs[0, :duel.num_options]
                if len(priors) == 0 or not np.isfinite(priors).all():
                    raise ValueError(f"invalid real policy distribution, game {game_index}, seed {seed}")
                greedy = int(priors.argmax())
                action = greedy
                status = "skipped"
                if searching:
                    action, status = worker.choose(
                        duel, priors, states, budget_s=max(0.0, budget - (monotonic() - start))
                    )
                elapsed = monotonic() - start
                if target_dir is not None and status == "searched":
                    target = np.zeros_like(probs[0])
                    target[action] = 1.0
                    examples.append((duel.obs, previous_state, target))
                decision_seconds[searching] += elapsed
                decision_count[searching] += 1
                if searching and status != "skipped":
                    attempt_seconds += elapsed
                    if status.startswith("error:"):
                        errors[status] += 1
                        status = "error"
                    outcomes[status] += 1
                    changed += int(action != greedy)
                duel.step(action)
            result = seats[search_seat]
            result["games"] += 1
            result["wins"] += int(duel.winner == search_seat)
            result["draws"] += int(duel.winner is None)
        finally:
            duel.close()
        if target_dir is not None:
            _save_targets(target_dir, game_index, examples)
            target_count += len(examples)
        if args.verbose or game_index == 0 or (game_index + 1) % 8 == 0:
            print(f"Completed {game_index + 1}/{args.num_episodes} games, wins={[s['wins'] for s in seats]}, "
                  f"search attempts={dict(outcomes)}", flush=True)

    if target_dir is not None:
        print(f"Collected {target_count} teacher decisions over {args.num_episodes} self-play games", flush=True)
        return {"games": args.num_episodes, "targets": target_count}

    wins = sum(s["wins"] for s in seats)
    draws = sum(s["draws"] for s in seats)
    games = args.num_episodes
    attempts = outcomes.total()
    result = dict(
        search_options=asdict(worker.options), budget_s=budget,
        games=games, wins=wins, draws=draws, losses=games-wins-draws,
        win_rate=wins / games, ci95=wilson_interval(wins, games),
        search_by_seat=seats, search_attempts=attempts, search_outcomes=dict(outcomes),
        search_errors=dict(errors), changed_actions=changed,
        search_seat_decisions=decision_count[1], greedy_seat_decisions=decision_count[0],
        mean_ms_per_decision=1000 * sum(decision_seconds) / sum(decision_count),
        mean_ms_search_seat=1000 * decision_seconds[1] / max(1, decision_count[1]),
        mean_ms_greedy_seat=1000 * decision_seconds[0] / max(1, decision_count[0]),
        mean_ms_per_search=1000 * attempt_seconds / attempts if attempts else None,
    )
    print("SEARCH_RESULT " + json.dumps(result), flush=True)
    return result
