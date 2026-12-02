"""No-peek offline test of the live Dueling Nexus search.

The offline duel knows every hidden card. This dumps the board, hides what a
live player could not see (opponent hand, deck and face-down cards; own deck
order), and runs the same sampling + puzzle search as nexus_search.py.
"""

from collections import Counter
import os
from time import monotonic

import numpy as np

from .lookahead import BATTLE_COMMAND, CHAIN, IDLE_COMMAND, TOP_K, _message
from .nexus_search import LOCATIONS, Position, Slot, free_chain_window, search_position

ZONES = {v: k for k, v in LOCATIONS.items()}
FACEUP = 0x5


def _public(loc, pos, material):
    return loc == LOCATIONS["grave"] or material >= 0 or bool(pos & FACEUP and loc != LOCATIONS["deck"])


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
    cheat = bool(os.environ.get("YN_NOPEEK_CHEAT"))
    for code, owner, player, loc, seq, p, material in cards:
        zone = ZONES[loc]
        mine = player == actor
        if mine and zone == "deck" and not cheat:
            pos.my_deck.append(code)
            continue
        public = _public(loc, p, material)
        if public and owner != actor:
            opp_public[code] += 1
        if not cheat and not mine and not public:
            code = 0
        (pos.known if code else pos.hidden).append(Slot(code, owner, player, zone, seq, p, material))
    pos.my_deck_size = len(pos.my_deck)
    return pos, opp_public


def nopeek_search(duel, position, priors, own_state, opponent_init, revealed, workers, deadline, rng,
                  diagnostics):
    actor = duel.to_play
    native = duel._duel.position_actions()
    order = np.argsort(-np.asarray(priors), kind="stable")[:TOP_K].tolist()
    if position.chain:
        skip = next((i for i, action in enumerate(native) if action[0] == 9), None)
        if skip is None:
            diagnostics.append("skipped")
            return None, 0
        if skip not in order:
            order[-1] = skip
    roots = [(i, *native[i]) for i in order]
    history = duel._duel.position_history(actor) if os.environ.get("YN_NOPEEK_HISTORY") else None
    return search_position(None, priors, own_state, history, revealed, None, None, deadline, rng,
                           position=position, roots=roots, opponent_state=opponent_init, bot=actor,
                           workers=workers, diagnostics=diagnostics)


class NoPeekSearcher:
    def __init__(self, opponent_init, workers, chains=False, seed=0):
        self.opponent_init = opponent_init
        self.workers = workers
        self.rng = np.random.default_rng(seed)
        self.main = os.environ.get("YN_SEARCH_MAIN", "1") == "1"
        self.chains = chains and os.environ.get("YN_SEARCH_CHAIN", "1") == "1"
        self.revealed = [Counter(), Counter()]
        self.current = None

    def choose(self, duel, priors, states, *, budget_s=1.5):
        deadline = monotonic() + budget_s
        greedy = int(np.argmax(priors[:duel.num_options]))
        if duel is not self.current:
            self.current = duel
            self.revealed = [Counter(), Counter()]
        msg = _message(duel)
        actor = duel.to_play
        position, opp_public = visible_position(duel._duel.dump_position(), actor, msg == CHAIN)
        self.revealed[actor] |= opp_public
        enabled = self.main if msg in (IDLE_COMMAND, BATTLE_COMMAND) else self.chains and msg == CHAIN
        if duel.num_options < 2 or not enabled:
            return greedy, "skipped"
        if msg == CHAIN and not free_chain_window(position, None if duel._duel.has_open_chain() else ()):
            return greedy, "skipped"
        diagnostics = []
        try:
            action, samples = nopeek_search(duel, position, priors, states[actor], self.opponent_init,
                                            self.revealed[actor], self.workers, deadline, self.rng, diagnostics)
        except Exception as exc:  # noqa: BLE001 - same fallback as live
            return greedy, f"error: {type(exc).__name__}: {exc}"
        if action is None:
            return greedy, diagnostics[0] if diagnostics else "nosample"
        return int(action), "searched"
