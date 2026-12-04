"""Run the installed ygo-agent battle, with optional YugiNath search."""
from dataclasses import dataclass
from pathlib import Path
import os
import sys

import ygoai


if __name__ == "__main__":
    upstream = Path(ygoai.__file__).resolve().parents[1] / "scripts"
    search_flags = [arg for arg in sys.argv[1:] if arg in ("--search", "--no-search")]
    search = bool(search_flags and search_flags[-1] == "--search")
    if not search and not any(arg in ("--help", "-h") for arg in sys.argv):
        args = [arg for arg in sys.argv[1:] if arg not in ("--no-search", "--search")]
        os.execv(sys.executable, [sys.executable, str(upstream / "battle.py"), *args])
    sys.path.insert(0, str(upstream))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import battle
    import tyro
    from yuginath.search_battle import run_search_battle

    @dataclass
    class Args(battle.Args):
        search: bool = False
        """Use look-ahead for agent 1 in an offline same-checkpoint evaluation."""

        search_next_turn: bool = False
        """Roll out to the next turn owned by the root player, capped at 60 decisions."""
        search_stochastic: bool = False
        """Use six candidates and four temperature-0.5 rollouts per candidate."""
        search_chains: bool = False
        """Also search at chain response prompts."""
        search_targets: str = ""
        """Collect teacher targets from both seats in a new output directory."""
        search_nopeek: bool = False
        """Use the live Nexus search on a board with hidden cards resampled (no peeking)."""
        search_budget: float = 1.5
        """Wall-clock seconds per decision, including policy inference."""

    run_search_battle(tyro.cli(Args), battle.create_agent1)
