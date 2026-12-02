"""No-peek offline test of the live Dueling Nexus search.

The offline duel knows every hidden card. This dumps the board, hides what a
live player could not see (opponent hand, deck and face-down cards; own deck
order), and runs the same sampling + puzzle search as nexus_search.py.
"""

from collections import Counter
import os
from pathlib import Path
from time import monotonic

import numpy as np

from . import replay
from .lookahead import BATTLE_COMMAND, CHAIN, IDLE_COMMAND, TOP_K, _message
from .nexus_search import LOCATIONS, MetaPool, Position, Slot, search_position

ZONES = {v: k for k, v in LOCATIONS.items()}
FACEUP = 0x5


def _public(loc, pos, material):
    return loc == LOCATIONS["grave"] or material >= 0 or bool(pos & FACEUP and loc != LOCATIONS["deck"]
                                                              and loc != LOCATIONS["hand"])


def visible_position(dump, actor, chain):
    cards, lp0, lp1, turn, turn_player, phase = dump
    pos = Position.__new__(Position)
    pos.bot = actor
    pos.lp = (lp0, lp1)
    pos.turn = turn
    pos.turn_player = turn_player
    pos.phase = phase
    pos.chain = chain
    pos.my_extra = Counter()
    pos.known, pos.hidden, pos.my_deck = [], [], []
    opp_public = Counter()
    for code, owner, player, loc, seq, p, material in cards:
        zone = ZONES[loc]
        mine = player == actor
        if mine and zone == "deck" and not os.environ.get("YN_NOPEEK_CHEAT"):
            pos.my_deck.append(code)
            continue
        if os.environ.get("YN_NOPEEK_CHEAT"):  # diagnostic: keep every true card
            pass
        elif not mine and (zone in ("deck", "hand") or not _public(loc, p, material)):
            code = 0
        elif not mine and owner != actor:
            opp_public[code] += 1
        (pos.known if code else pos.hidden).append(Slot(code, owner, player, zone, seq, p, material))
    pos.my_deck_size = len(pos.my_deck)
    return pos, opp_public


class _Request:
    """search_position only needs these fields when the root is precomputed."""


def nopeek_search(duel, priors, states_for_actor, opponent_init, revealed, pool, predict, deadline, rng):
    msg = _message(duel)
    actor = duel.to_play
    position, opp_public = visible_position(duel._duel.dump_position(), actor, msg == CHAIN)
    revealed |= opp_public
    if position.phase & 0x60 and msg == CHAIN:  # damage step / calculation
        return None, 0
    native = duel._duel.position_actions()
    order = np.argsort(-np.asarray(priors), kind="stable")[:TOP_K].tolist()
    roots = [(i, *native[i]) for i in order]
    history = duel._duel.position_history(actor) if os.environ.get("YN_NOPEEK_HISTORY") else None
    return search_position(None, priors, states_for_actor, history, revealed, pool, predict, deadline, rng,
                           position=position, roots=roots, opponent_state=opponent_init, bot=actor)


class NoPeekSearcher:
    def __init__(self, predict, opponent_init, root, chains=False, seed=0):
        self.predict = predict
        self.opponent_init = opponent_init
        self.pool = MetaPool(Path(root) / "runs/meta/decks")
        self.rng = np.random.default_rng(seed)
        self.chains = chains
        self.revealed = [Counter(), Counter()]
        self.current = None

    def choose(self, duel, priors, states, *, budget_s=1.5):
        deadline = monotonic() + budget_s
        greedy = int(np.argmax(priors[:duel.num_options]))
        if duel is not self.current:
            self.current = duel
            self.revealed = [Counter(), Counter()]
        msg = _message(duel)
        if duel.num_options < 2 or msg not in (IDLE_COMMAND, BATTLE_COMMAND) + ((CHAIN,) if self.chains else ()):
            return greedy, "skipped"
        try:
            action, samples = nopeek_search(duel, priors, states[duel.to_play], self.opponent_init,
                                            self.revealed[duel.to_play], self.pool, self.predict,
                                            deadline - 0.02, self.rng)
        except Exception as exc:  # noqa: BLE001 - same fallback as live
            return greedy, f"error: {type(exc).__name__}: {exc}"
        if action is None:
            return greedy, "nosample"
        return int(action), "searched"
