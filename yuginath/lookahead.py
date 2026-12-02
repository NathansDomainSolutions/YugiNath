"""Perfect-information look-ahead for replayable offline battles."""

from contextlib import ExitStack
from dataclasses import dataclass
from time import monotonic

import jax
import numpy as np


# ygopro.h's msg2id table, as stored in actions_[action, 3].
IDLE_COMMAND = 1
CHAIN = 2
EFFECT_YES_NO = 6
YES_NO = 7
BATTLE_COMMAND = 8
TOP_K = 3
OWN_DECISIONS = 3
PRIOR_WEIGHT = 0.2
NEXT_TURN_MAX_DECISIONS = 60
STOCHASTIC_BATCHES = (1, TOP_K, 8, 16, 24)


@dataclass(frozen=True)
class SearchOptions:
    next_turn: bool = False
    stochastic: bool = False
    chains: bool = False
    max_decisions: int | None = None

    @property
    def candidates(self):
        return 6 if self.stochastic else TOP_K

    @property
    def samples(self):
        return 4 if self.stochastic else 1



def _message(duel):
    return duel.obs["actions_"][0, 0, 3]


def is_search_decision(duel, options=SearchOptions()):
    msg = _message(duel)
    return duel.num_options > 1 and (
        msg in (IDLE_COMMAND, BATTLE_COMMAND) or (options.chains and msg == CHAIN)
    )


def _is_leaf(candidate, root_player, root_turn, options):
    duel = candidate.duel
    if options.max_decisions is not None and candidate.decisions >= options.max_decisions:
        return True
    if not options.next_turn:
        return candidate.own_decisions >= OWN_DECISIONS or duel.turn != root_turn
    acting_on_own_turn = bool(duel.obs["global_"][0, 7])
    turn_owner = duel.to_play if acting_on_own_turn else 1 - duel.to_play
    return candidate.decisions >= NEXT_TURN_MAX_DECISIONS or (duel.turn > root_turn and turn_owner == root_player)


def _rollout_action(duel, probs, rng):
    # Sample commands and effect responses. Keep card and target selections greedy.
    if rng is None or _message(duel) not in (IDLE_COMMAND, BATTLE_COMMAND, CHAIN, EFFECT_YES_NO, YES_NO):
        return int(probs.argmax())
    weights = probs.astype(np.float64) ** 2  # softmax at temperature 0.5
    total = weights.sum()
    return int(rng.choice(len(weights), p=weights / total)) if total else int(probs.argmax())


def _check_time(deadline):
    if monotonic() >= deadline:
        raise TimeoutError("decision budget exhausted")


@dataclass
class _Candidate:
    duel: object
    states: list
    action: int
    own_decisions: int = 0
    decisions: int = 1
    score: float | None = None


def _evaluate(candidates, root_player, root_turn, predict, deadline, options, rng):
    while True:
        _check_time(deadline)
        pending = []
        for candidate in candidates:
            if candidate.score is not None:
                continue
            if candidate.duel.done:
                winner = candidate.duel.winner
                candidate.score = 0.0 if winner is None else (1.0 if winner == root_player else -1.0)
            else:
                pending.append(candidate)

        if not pending:
            return

        # A single live row uses the same shape as plain-policy inference.
        # Otherwise pad to TOP_K to avoid compiling inside a timed decision.
        width = next(n for n in STOCHASTIC_BATCHES if n >= len(pending))
        batch = pending + [pending[-1]] * (width - len(pending))
        obs = jax.tree.map(lambda *xs: np.concatenate(xs), *(c.duel.obs for c in batch))
        states = jax.tree.map(lambda *xs: np.stack(xs), *(c.states[c.duel.to_play] for c in batch))
        next_states, probs, values = predict(obs, states)
        probs = np.asarray(probs)
        values = np.asarray(values).reshape(len(batch))
        _check_time(deadline)

        for i, candidate in enumerate(pending):
            duel = candidate.duel
            actor = duel.to_play
            if _is_leaf(candidate, root_player, root_turn, options):
                if not np.isfinite(values[i]):
                    raise ValueError("nonfinite leaf value")
                # The underlying Flax critic is linear and can overshoot.
                leaf = float(np.clip(values[i], -1.0, 1.0))
                candidate.score = leaf if actor == root_player else -leaf
            else:
                legal_probs = probs[i, :duel.num_options]
                if not np.isfinite(legal_probs).all():
                    raise ValueError("nonfinite rollout policy")
                candidate.states[actor] = jax.tree.map(lambda x: x[i], next_states)
                _check_time(deadline)
                duel.step(_rollout_action(duel, legal_probs, rng))
                candidate.decisions += 1
                candidate.own_decisions += int(actor == root_player)


def choose_action(duel, priors, states, predict, *, budget_s=1.5, options=SearchOptions(), seed=0):
    """Return (action, status), with the legal policy argmax as fallback.

    priors comes from the real root prediction. states holds the search
    model's unbatched carry for each seat *after* that prediction. predict
    takes batched observations and acting-seat carries and returns updated
    carries, policy probabilities, and acting-seat values.
    """
    deadline = monotonic() + budget_s
    priors = np.asarray(priors)[:duel.num_options]
    greedy = int(np.argmax(priors))
    try:
        if not is_search_decision(duel, options):
            return greedy, "skipped"
        if not np.isfinite(priors).all():
            raise ValueError("nonfinite root policy")
        root_turn = duel.turn
        rng = np.random.default_rng(seed) if options.stochastic else None
        actions = np.argsort(-priors, kind="stable")[:options.candidates]
        candidates = []
        with ExitStack() as handles:
            for action in np.repeat(actions, options.samples):
                _check_time(deadline)
                branch = duel.branch(deadline=deadline)
                handles.callback(branch.close)
                _check_time(deadline)
                branch.step(int(action))
                candidates.append(_Candidate(branch, list(states), int(action)))
            _evaluate(candidates, duel.to_play, root_turn, predict, deadline, options, rng)
            scores = np.array([c.score for c in candidates]).reshape(len(actions), options.samples)
            best = actions[np.argmax(scores.mean(axis=1) + PRIOR_WEIGHT * priors[actions])]
        _check_time(deadline)
        return int(best), "searched"
    except TimeoutError:
        return greedy, "timeout"
    except Exception as exc:
        return greedy, f"error: {type(exc).__name__}: {exc}"
