"""Anti-passivity bias for live play (user: bot too passive, 2026-12-01).

At chain prompts the "pass" option's probability is scaled by YN_PASS_SCALE;
at battle commands attack options are scaled by YN_ATTACK_SCALE. 1.0 = off.
Works on the env's actions_ rows: col 3 = message id, col 4 = ActionAct.
"""
import os

import numpy as np

CHAIN, BATTLE = 2, 8          # msg2id
CANCEL, ATTACK, DIRECT = 9, 6, 7  # ActionAct


def scales():
    return (float(os.environ.get("YN_PASS_SCALE", "1")), float(os.environ.get("YN_ATTACK_SCALE", "1")))


def biased(priors, rows, n):
    """priors: legal-action probabilities; rows: actions_ (n x 12) for this prompt."""
    pass_scale, attack_scale = scales()
    p = np.asarray(priors[:n], dtype=np.float64).copy()
    msg = int(rows[0][3])
    for i in range(n):
        act = int(rows[i][4])
        if msg == CHAIN and act == CANCEL:
            p[i] *= pass_scale
        elif msg == BATTLE and act in (ATTACK, DIRECT):
            p[i] *= attack_scale
    return p


class BiasChooser:
    """Drop-in for the search worker in search_battle: biased greedy, no search."""
    def choose(self, duel, priors, states, *, budget_s=0):
        n = duel.num_options
        greedy = int(np.argmax(priors[:n]))
        p = biased(priors, duel.obs["actions_"][0], n)
        a = int(np.argmax(p))
        return a, ("searched" if a != greedy else "skipped")
