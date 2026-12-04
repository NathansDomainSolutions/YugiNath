"""One synchronous YGOPro-v1 duel, branchable by replaying legal-action indices.

Initialize from ygo-agent/scripts (where ./script is installed) once per process.
The seed is an envpool seed for environment 0, including deck shuffling.
"""
from dataclasses import dataclass
from sysconfig import get_config_var
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import time

import numpy as np


_native = None
_deck_names = None


def init_replay(lang, deck, code_list_file):
    """Load the engine's scripts and card IDs. Pass no deck for puzzle positions."""
    global _native, _deck_names
    from ygoai.utils import get_root_directory, _languages

    if _native is not None:
        raise RuntimeError("Replay engine already initialized in this process")
    engine_dir = Path(__file__).resolve().parents[1] / "external/replay"
    engine = engine_dir / ("_ygoreplay" + get_config_var("EXT_SUFFIX"))
    if not engine.is_file():
        raise RuntimeError(f"Build the replay engine with scripts/build_replay.sh ({engine})")
    spec = spec_from_file_location("_ygoreplay", engine)
    native = module_from_spec(spec)
    spec.loader.exec_module(native)

    db = Path(get_root_directory(), "assets", "locale", _languages[lang], "cards.cdb")
    deck = Path(deck) if deck is not None else None
    decks = {}
    if deck is not None:
        decks = {p.stem: str(p) for p in deck.glob("*.ydk")} if deck.is_dir() else {deck.stem: str(deck)}
    if (deck is not None and not decks) or not Path(code_list_file).is_file() or not all(
        Path(p).is_file() for p in decks.values()
    ):
        raise ValueError("Replay needs a readable deck and card code list")
    native.init_module(str(db), str(code_list_file), decks)
    _deck_names = set(decks) | {"random"}
    _native = native
    if deck is not None:
        return "random" if deck.is_dir() else deck.stem


def _check_deadline(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("Duel replay exceeded decision budget")


@dataclass(frozen=True)
class ReplayRoot:
    """Serializable search handoff. No native pointers or recurrent state."""

    config: tuple
    responses: tuple
    obs: dict
    to_play: int
    num_options: int
    turn: int
    done: bool
    winner: int | None

    def branch(self, deadline=None):
        """Rebuild the hidden engine state and verify the model's full root input."""
        _check_deadline(deadline)
        branch = ReplayDuel(*self.config)
        try:
            for response in self.responses:
                _check_deadline(deadline)
                branch.step(response)
            _check_deadline(deadline)
            if (self.to_play, self.num_options, self.turn, self.done, self.winner) != (
                branch.to_play, branch.num_options, branch.turn, branch.done, branch.winner
            ) or not all(np.array_equal(value, branch.obs[key]) for key, value in self.obs.items()):
                raise ValueError("Replayed duel does not match the search root")
        except BaseException:
            branch.close()
            raise
        return branch


class ReplayDuel:
    def __init__(self, seed, decks, max_options, n_history_actions, oppo_info):
        if _native is None:
            raise RuntimeError("Call init_replay before starting a duel")
        if len(decks) != 2 or any(name not in _deck_names for name in decks):
            raise ValueError(f"Unknown replay decks {decks!r}")
        if max_options < 1 or n_history_actions < 1:
            raise ValueError("max_options and n_history_actions must be positive")
        self._config = (seed, tuple(decks), max_options, n_history_actions, oppo_info)
        self._responses = []
        self._duel = _native.Duel(seed, *decks, max_options, n_history_actions, oppo_info)
        self._update(self._duel.start())

    def _update(self, state):
        self.obs, self.to_play, self.num_options, self.done, winner, self.turn = state
        self.winner = winner if winner in (0, 1) else None  # PLAYER_NONE means a draw

    def step(self, response):
        """Play a legal-action index for the current player."""
        if self._duel is None:
            raise RuntimeError("Duel closed")
        self._update(self._duel.step(response))
        self._responses.append(response)

    def snapshot(self):
        if self._duel is None:
            raise RuntimeError("Duel closed")
        return ReplayRoot(self._config, tuple(self._responses), self.obs, self.to_play,
                          self.num_options, self.turn, self.done, self.winner)

    def branch(self, deadline=None):
        return self.snapshot().branch(deadline)

    def close(self):
        self._duel = None


def new_from_history(seed, decks, responses=(), *, max_options=24, n_history_actions=32, oppo_info=False):
    duel = ReplayDuel(seed, decks, max_options, n_history_actions, oppo_info)
    try:
        for response in responses:
            duel.step(response)
    except BaseException:
        duel.close()
        raise
    return duel


def puzzle_card_type(code):
    return _native.card_type(code)


class PuzzleDuel:
    """A fresh core state at a decision, initialized directly from card placements."""

    def __init__(self, seed, cards, lp, turn, turn_player, phase, actor, chain, history=None):
        self._duel = _native.Duel(seed, "", "", 24, 32, False)
        self._update(self._duel.start_position(cards, *lp, turn, turn_player, phase, actor, chain))
        if history is not None:
            self._duel.set_position_history(actor, *history)

    def _update(self, state):
        self.obs, self.to_play, self.num_options, self.done, winner, self.turn = state
        self.winner = winner if winner in (0, 1) else None
        del self.obs["mask_"]

    def actions(self):
        return self._duel.position_actions()

    def step(self, action):
        self._update(self._duel.step(action))

    def close(self):
        self._duel = None
