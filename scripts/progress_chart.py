#!/usr/bin/env python3
"""Draw results/progress.svg: the bot's rating after each kept round.

No dependencies, runs in milliseconds; scripts/maintain.py calls it before each
results push, so the chart on GitHub updates after every round.

Rating: Elo-style points, 0 = the model Sky Striker training started from (the
best Toon model). Each kept round adds 400*log10(p/(1-p)) for its win rate p
against the previous best. Chained self-play ratings overstate progress against
people (beating your old self isn't beating a human), so treat it as a trend.

Reference lines are GUESSES, not measurements. Nobody can measure Jesse Kotton
against this bot; the line is placed by hand from tonight's Dueling Nexus games
(the user's friend beat the bot 4-0 when it was around +300) plus the usual gap
between a strong casual player and a YCS champion. Move them as real games come in.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

# (run, run it started from): dracotail and striker both started from skystriker's best (1e836e15).
RUNS = [("skystriker", None), ("striker", "skystriker")]  # dracotail branch (other deck) left off
COLORS = {"skystriker": "#2a7de1", "dracotail": "#d9480f", "striker": "#2f9e44"}
REFERENCES = [  # (label, rating) -- hand-placed guesses, see the docstring
    ("Devlin, locals player (guess)", 300),
    ("Haven (guess: bot is 0-6 vs him on Dueling Nexus)", 650),
    ("Joshua Schmidt (very rough guess)", 1300),
    ("Jesse Kotton (very rough guess)", 1450),
]


def points() -> list[tuple[str, int, float, int | None]]:
    """(run, x, rating, index of the point this one connects from)."""
    out = [("start", 0, 0.0, None)]
    ends = {None: 0}  # run -> index of its last point
    for run, parent in RUNS:
        f = Path(f"results/{run}/lineage.jsonl")
        if not f.exists():
            continue
        prev = ends[parent]
        x, rating = out[prev][1], out[prev][2]
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            p = min(max(json.loads(line)["eval"]["win_rate"], 0.02), 0.98)
            rating += 400 * math.log10(p / (1 - p))
            x += 1
            out.append((run, x, rating, prev))
            prev = len(out) - 1
        ends[run] = prev
    return out


def svg(pts: list[tuple[str, int, float]]) -> str:
    W, H, L, R, T, B = 760, 380, 60, 20, 40, 50
    top = max([p[2] for p in pts] + [v for _, v in REFERENCES]) * 1.1
    xmax = max(max(p[1] for p in pts), 1)
    X = lambda i: L + (W - L - R) * i / xmax
    Y = lambda r: H - B - (H - T - B) * r / top
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="12">',
         f'<rect width="{W}" height="{H}" fill="white"/>',
         f'<text x="{L}" y="22" font-size="15" font-weight="bold">YugiNath strength after each kept training round</text>']
    for k in range(0, int(top) + 1, 200):
        s.append(f'<line x1="{L}" x2="{W-R}" y1="{Y(k):.1f}" y2="{Y(k):.1f}" stroke="#eee"/>'
                 f'<text x="{L-8}" y="{Y(k)+4:.1f}" text-anchor="end" fill="#666">{k}</text>')
    for label, v in REFERENCES:
        s.append(f'<line x1="{L}" x2="{W-R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#888" stroke-dasharray="6 4"/>'
                 f'<text x="{W-R-4}" y="{Y(v)-5:.1f}" text-anchor="end" fill="#555">{label}</text>')
    for run, x, r, prev in pts:
        if prev is None:
            continue
        px, pr = pts[prev][1], pts[prev][2]
        s.append(f'<line x1="{X(px):.1f}" y1="{Y(pr):.1f}" x2="{X(x):.1f}" y2="{Y(r):.1f}" '
                 f'stroke="{COLORS.get(run, "#333")}" stroke-width="3"/>')
    for run, x, r, _ in pts:
        s.append(f'<circle cx="{X(x):.1f}" cy="{Y(r):.1f}" r="4" fill="{COLORS.get(run, "#333")}"/>')
    s.append(f'<text x="{(L+W-R)/2}" y="{H-12}" text-anchor="middle" fill="#666">kept rounds '
             f'(blue: first run, green: current run) - Elo vs the starting model; '
             f'dashed lines are guesses</text></svg>')
    return "\n".join(s)


if __name__ == "__main__":
    pts = points()
    Path("results/progress.svg").write_text(svg(pts))
    # GitHub's file view doesn't always render SVG; a PNG always shows.
    import shutil, subprocess
    if shutil.which("rsvg-convert"):
        subprocess.run(["rsvg-convert", "results/progress.svg", "-o", "results/progress.png"], check=False)
    print(f"results/progress.svg: {len(pts) - 1} rounds, now {pts[-1][2]:+.0f}")
