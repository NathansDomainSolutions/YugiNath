"""Greedy, perfect-information look-ahead for replayable offline battles."""

from contextlib import ExitStack
from dataclasses import dataclass
from time import monotonic

import jax
import numpy as np


# ygopro.h's msg2id table, as stored in actions_[action, 3].
IDLE_COMMAND = 1
BATTLE_COMMAND = 8
TOP_K = 3
OWN_DECISIONS = 3
PRIOR_WEIGHT = 0.2


def is_search_decision(duel):
    return duel.num_options > 1 and duel.obs["actions_"][0, 0, 3] in (IDLE_COMMAND, BATTLE_COMMAND)


def _check_time(deadline):
    if monotonic() >= deadline:
        raise TimeoutError("decision budget exhausted")


@dataclass
class _Candidate:
    duel: object
    states: list
    action: int
    own_decisions: int = 0
    score: float | None = None


def _evaluate(candidates, root_player, root_turn, predict, deadline):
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
        batch = pending if len(pending) != 2 else [*pending, pending[-1]]
        obs = jax.tree.map(lambda *xs: np.concatenate(xs), *(c.duel.obs for c in batch))
        states = jax.tree.map(lambda *xs: np.stack(xs), *(c.states[c.duel.to_play] for c in batch))
        next_states, probs, values = predict(obs, states)
        probs = np.asarray(probs)
        values = np.asarray(values).reshape(len(batch))
        _check_time(deadline)

        for i, candidate in enumerate(pending):
            duel = candidate.duel
            actor = duel.to_play
            if candidate.own_decisions >= OWN_DECISIONS or duel.turn != root_turn:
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
                duel.step(int(legal_probs.argmax()))
                candidate.own_decisions += int(actor == root_player)


def choose_action(duel, priors, states, predict, *, budget_s=1.5):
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
        if not is_search_decision(duel):
            return greedy, "skipped"
        if not np.isfinite(priors).all():
            raise ValueError("nonfinite root policy")
        root_turn = duel.turn
        candidates = []
        with ExitStack() as handles:
            for action in np.argsort(-priors, kind="stable")[:TOP_K]:
                _check_time(deadline)
                branch = duel.branch(deadline=deadline)
                handles.callback(branch.close)
                _check_time(deadline)
                branch.step(int(action))
                candidates.append(_Candidate(branch, list(states), int(action)))
            _evaluate(candidates, duel.to_play, root_turn, predict, deadline)
            best = max(candidates, key=lambda c: c.score + PRIOR_WEIGHT * float(priors[c.action]))
        _check_time(deadline)
        return best.action, "searched"
    except TimeoutError:
        return greedy, "timeout"
    except Exception as exc:
        return greedy, f"error: {type(exc).__name__}: {exc}"
