"""Search semantics independent of the deck database and checkpoint."""

import unittest
from unittest.mock import patch

try:
    import numpy as np
    from yuginath.lookahead import SearchOptions, choose_action
except ImportError:
    choose_action = None


class Duel:
    """A tiny scripted turn. Row i is the actor, turn count, leaf value."""

    num_options = 4
    to_play = 0
    turn = 18
    done = False
    winner = None

    def __init__(self, scenarios, *, msg=1):
        self.scenarios = scenarios
        self.msg = msg
        self.scenario = None
        self.row = -1
        self.children = []
        self.closed = False

    @property
    def obs(self):
        value = 0
        if self.row >= 0:
            _, _, value = self.scenario[self.row]
        return {
            "actions_": np.full((1, 4, 4), self.msg),
            "global_": np.array([[0] * 7 + [self.to_play == (self.turn % 2)]]),
            "value": np.array([value]),
            "actor": np.array([self.to_play]),
            "mask_": None,
        }

    def snapshot(self):
        return self

    def branch(self, deadline):
        child = Duel(self.scenarios)
        self.children.append(child)
        return child

    def step(self, action):
        if self.row < 0:
            self.scenario = self.scenarios[action]
        elif action != 0:
            raise AssertionError("rollout did not follow greedy policy")
        self.row += 1
        if self.scenario in (0, 1):
            self.done, self.winner = True, self.scenario
        else:
            self.to_play, self.turn, _ = self.scenario[self.row]

    def close(self):
        self.closed = True


@unittest.skipIf(choose_action is None, "search requires the ygo-agent environment")
class LookaheadTest(unittest.TestCase):
    def setUp(self):
        self.priors = [0.51, 0.3, 0.19, 0.0]
        self.carries = [(np.array([10]),), (np.array([20]),)]

    @staticmethod
    def predict(obs, states):
        p = np.zeros((len(obs["actor"]), 4))
        p[:, 0] = 1.0
        return (states[0] + 1,), p, obs["value"]

    def test_depth_perspective_and_independent_seat_memory(self):
        # Rank 0 loses immediately. Rank 1 reaches the next turn.
        # Rank 2 reaches a depth leaf with
        # value -0.8 from seat 1 after three friendly and two opposing moves.
        next_turn = [(1, 19, -0.3)]
        same_turn = [(p, 18, v) for p, v in [(1, 0), (0, 0), (1, 0), (0, 0), (0, 0), (1, -0.8)]]
        duel = Duel([1, next_turn, same_turn])
        seen = []

        def predict(obs, states):
            seen.append((obs["actor"].tolist(), states[0][:, 0].tolist()))
            return self.predict(obs, states)

        self.assertEqual(choose_action(duel, self.priors, self.carries, predict), (2, "searched"))
        self.assertEqual([child.row for child in duel.children], [0, 0, 5])
        self.assertEqual(seen[0][1], [20, 20, 20])
        self.assertEqual([x[1][0] for x in seen[1:]], [10, 21, 11, 12, 22])
        self.assertTrue(all(c.closed for c in duel.children))
        self.assertEqual(self.carries[0][0].tolist(), [10])
        self.assertEqual(duel.row, -1)

    def test_next_turn_rolls_through_opponent_and_caps_at_60(self):
        next_turn = [(1, 19, 0.9), (0, 19, -0.9), (1, 20, -0.8)]
        capped = [(1, 19, -0.1)] * 60
        duel = Duel([next_turn, 1, capped])
        self.assertEqual(
            choose_action(duel, self.priors, self.carries, self.predict,
                          options=SearchOptions(next_turn=True)),
            (0, "searched"),
        )
        self.assertEqual([child.row for child in duel.children], [2, 0, 59])

    def test_stochastic_chain_repeats_each_candidate(self):
        duel = Duel([1, 0, 1, 1], msg=2)
        self.assertEqual(
            choose_action(duel, self.priors, self.carries, self.predict,
                          options=SearchOptions(stochastic=True, chains=True)),
            (1, "searched"),
        )
        self.assertEqual(len(duel.children), 16)
        self.assertTrue(all(child.closed for child in duel.children))

    def test_fallback_discards_partial_results_and_closes_branches(self):
        duel = Duel([1, 0, [(0, 0, 0)]], msg=8)

        def fail(*_args):
            raise ValueError("invalid inference")

        action, status = choose_action(duel, self.priors, self.carries, fail)
        self.assertEqual(action, 0)
        self.assertIn("ValueError", status)
        self.assertTrue(all(c.closed for c in duel.children))
        # Expire during evaluation, even though some terminal scores were found.
        with patch("yuginath.lookahead.monotonic", side_effect=lambda: 99 if late[0] else 0):
            late = [False]

            def stall(*args):
                late[0] = True
                return self.predict(*args)

            self.assertEqual(choose_action(duel, self.priors, self.carries, stall), (0, "timeout"))
        self.assertTrue(all(c.closed for c in duel.children))

    def test_chain_preserves_plain_policy(self):
        duel = Duel([], msg=2)
        self.assertEqual(choose_action(duel, self.priors, self.carries, self.predict), (0, "skipped"))
        self.assertFalse(duel.children)


def _init_broken_predictor(crash):
    def predict(*_):
        if crash:
            import os
            os._exit(20)
        else:
            from time import sleep
            sleep(30)

    return predict


@unittest.skipIf(choose_action is None, "search requires the ygo-agent environment")
class WorkerFallbackTest(unittest.TestCase):
    def test_blocked_or_crashed_native_call_cannot_break_real_duel(self):
        from time import monotonic
        from yuginath.search_worker import SearchWorker

        duel = Duel([1, 0, [(0, 18, 0)]])
        for crash in (False, True):
            with self.subTest(crash=crash), SearchWorker(_init_broken_predictor, (crash,)) as worker:
                self.assertTrue(worker.ready)
                start = monotonic()
                action, status = worker.choose(duel, np.array([.5, .3, .2, 0]), [None, None], budget_s=.25)
                self.assertLess(monotonic() - start, 1.5)
                self.assertEqual(action, 0)
                self.assertEqual(status.split(":")[0], "error" if crash else "timeout")
                self.assertFalse(duel.children)
