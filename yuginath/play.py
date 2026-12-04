"""Play a text duel against a trained checkpoint.

The duel itself runs in `duel/play_runner.py` with ygo-agent's Python. The
engine prints every message twice, once for each seat, plus debug lines, so this
filters the output down to what your seat is allowed to see. Without that, the
opponent's hand would be on screen.
"""

from __future__ import annotations

import json
import random
import re
import subprocess
import tempfile
from pathlib import Path

RUNNER = Path(__file__).parent / "duel" / "play_runner.py"

HELP = """Card positions: h = your hand, m = monster zone, s = spell/trap zone,
g = graveyard, r = banished, x = extra deck. A leading o means your opponent's
(om2 is their second monster zone).
"""


class Filter:
    """Turn the engine's output into the lines meant for one seat."""

    def __init__(self, seat: int):
        self.seat = seat
        self.picks: tuple[int, int] | None = None  # (min, max) of a multi-card choice
        self.picked = 0

    def feed(self, line: str) -> str | None:
        line = line.rstrip("\n")
        if line.startswith("@ "):
            return line[2:]
        mine = f"{self.seat} "
        if line.startswith(mine):
            text = line[len(mine) :]
            m = re.match(r"Select (\d+) to (\d+) cards", text)
            if m:
                self.picks, self.picked = (int(m[1]), int(m[2])), 0
            if text.endswith(("Select a card and action to perform.", "Battle menu:", "Select chain:")) or m:
                return "\n" + text
            if "Your turn." in text or "'s turn." in text:
                return "\n=== " + text + " ==="
            return text
        # "Player N chose X in [{..}, ..]": hidden, except to renumber your own
        # next pick, which the engine asks for without printing the list again.
        chose = re.match(rf'Player {self.seat} chose "(.*)" in \[(.*)\]$', line)
        if chose and self.picks:
            self.picked += 1
            low, high = self.picks
            options = re.findall(r"\{([^{}]*)\}", chose[2])
            specs = [re.search(r"spec='([^']*)'", o) for o in options]
            left = [s[1] for s in specs if s and s[1] != chose[1]]
            if chose[1] == "{finish=true}" or self.picked >= high or not left:
                self.picks = None
                return None
            rows = [f"  {i}: card {s}" for i, s in enumerate(left, 1)]
            if self.picked >= low:
                rows.append(f"  {len(left) + 1}: done choosing")
            return "Pick another (new numbering):\n" + "\n".join(rows)
        return None


def latest_checkpoint(runs_dir: Path) -> str | None:
    state = runs_dir / "state.json"
    if state.exists():
        return json.loads(state.read_text()).get("checkpoint")
    return None


def play(cfg: dict, deck: str, checkpoint: str | None, second: bool = False, seed: int | None = None) -> int:
    runs_dir = Path(cfg["run"]["runs_dir"])
    checkpoint = checkpoint or latest_checkpoint(runs_dir)
    if not checkpoint or not Path(checkpoint).exists():
        raise SystemExit("no trained checkpoint found; run `python -m yuginath train` first")
    seat = 1 if second else 0
    job = {
        "ygo_agent_dir": str(Path(cfg["duel"]["ygo_agent_dir"]).resolve()),
        "code_list_file": str(Path(cfg["duel"]["code_list_file"]).resolve()),
        "num_embeddings": cfg["duel"].get("num_embeddings"),
        "deck": str(Path(deck).resolve()),
        "checkpoint": str(Path(checkpoint).resolve()),
        "ai_seat": 1 - seat,
        "seed": random.randrange(1, 2**31) if seed is None else seed,
    }
    python = str(Path(cfg["duel"]["python"]).absolute())
    runs_dir.mkdir(parents=True, exist_ok=True)
    log_path = runs_dir / "play.log"
    print(f"Opponent: {Path(checkpoint).name}. Both sides use {Path(deck).name}.")
    print(HELP, flush=True)
    keep = Filter(seat)
    with tempfile.TemporaryDirectory() as d, open(log_path, "w") as log:
        job_path = Path(d) / "job.json"
        job_path.write_text(json.dumps(job))
        # -u also unbuffers the engine's C++ output, so prompts appear at once.
        proc = subprocess.Popen(
            [python, "-u", str(RUNNER), str(job_path)],
            stdout=subprocess.PIPE, stderr=log, text=True, errors="replace",
        )
        try:
            for line in proc.stdout:
                shown = keep.feed(line)
                if shown is not None:
                    print(shown, flush=True)
        except KeyboardInterrupt:
            proc.kill()
        code = proc.wait()
    if code > 0:
        tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-8:])
        print(f"\nthe duel stopped with an error (full log: {log_path}):\n{tail}")
    return max(code, 0)
