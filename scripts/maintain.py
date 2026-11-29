#!/usr/bin/env python3
"""Unattended upkeep for long grinds: prune old models, publish results.

Run from the repo root on a timer (scripts/overnight.sh does, every 20 min):
  python3 scripts/maintain.py [--run dracotail] [--keep 3] [--no-push]

Pruning deletes runs/community/models/<sha>.flax_model files that nothing
still needs. Kept: every model named in community/ledger.jsonl,
results/*/best.txt, runs/nexus/current.txt or any run's grind.json (best and
start), the last --keep models of every run's lineage, and anything modified in the last
hour (a model being written or evaluated). Files not named <sha>.flax_model
(hand-made conversions such as 9e27-text) are never touched.

Publishing copies the run's lineage.jsonl, grind.csv and best model id into
results/<run>/, then commits and pushes them if they changed.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

SHA = re.compile(r"[0-9a-f]{64}")
MODELS = Path("runs/community/models")


def referenced(run: str, keep: int) -> set[str]:
    refs: set[str] = set()
    for p in [Path("community/ledger.jsonl"), Path("runs/nexus/current.txt"), *Path("results").glob("*/best.txt"),
              *Path("runs").glob("*/grind.json")]:
        if p.is_file():
            refs |= set(SHA.findall(p.read_text(errors="ignore")))
    # ledger entries on any branch (e.g. a community PR not merged yet)
    hist = subprocess.run(["git", "log", "--all", "-p", "--", "community/ledger.jsonl"],
                          capture_output=True, text=True).stdout
    refs |= set(SHA.findall(hist))
    for lineage in Path("runs").glob("*/lineage.jsonl"):  # every run's newest few
        lines = [json.loads(l) for l in lineage.read_text().splitlines() if l.strip()]
        refs |= {l["model"] for l in lines[-keep:]}
    return refs


def prune(run: str, keep: int) -> list[str]:
    refs = referenced(run, keep)
    gone = []
    for f in MODELS.glob("*.flax_model"):
        if SHA.fullmatch(f.stem) and f.stem not in refs and time.time() - f.stat().st_mtime > 3600:
            f.unlink()
            gone.append(f.stem[:12])
    return gone


def publish(run: str, push: bool) -> str:
    src, dst = Path(f"runs/{run}"), Path(f"results/{run}")
    dst.mkdir(parents=True, exist_ok=True)
    for name in ["lineage.jsonl", "grind.csv"]:
        if (src / name).exists():
            (dst / name).write_bytes((src / name).read_bytes())
    state = src / "grind.json"
    if state.exists():
        (dst / "best.txt").write_text(Path(json.loads(state.read_text())["best"]).name + "\n")
    subprocess.run(["python3", "scripts/progress_chart.py"], capture_output=True)  # results/progress.svg
    subprocess.run(["git", "add", str(dst), "results/progress.svg", "results/progress.png"], check=True)
    if subprocess.run(["git", "diff", "--cached", "--quiet"]).returncode == 0:
        return "no new results"
    kept = len((dst / "lineage.jsonl").read_text().splitlines()) if (dst / "lineage.jsonl").exists() else 0
    best = (dst / "best.txt").read_text().strip()[:12] if (dst / "best.txt").exists() else "?"
    email = subprocess.run(["git", "log", "-1", "--format=%ae"], capture_output=True, text=True).stdout.strip()
    msg = f"{run} grind: {kept} models kept so far, best {best}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
    subprocess.run(["git", "-c", "user.name=NathansDomainSolutions", "-c", f"user.email={email}",
                    "commit", "-qm", msg, "--", str(dst), "results/progress.svg", "results/progress.png"], check=True)
    if push:
        branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "@{u}"], capture_output=True,
                                text=True).stdout.strip().split("/", 1)[-1] or "HEAD"
        subprocess.run(["git", "push", "-q", "origin", f"HEAD:{branch}"], check=True)
    return f"committed best {best}" + (" and pushed" if push else "")


def main() -> int:
    a = argparse.ArgumentParser()
    a.add_argument("--run", default="dracotail")
    a.add_argument("--keep", type=int, default=3, help="newest lineage models to keep besides the best")
    a.add_argument("--no-push", action="store_true")
    a = a.parse_args()
    gone = prune(a.run, a.keep)
    print(time.strftime("%F %T"), f"pruned {len(gone)}: {' '.join(gone) or '-'};", publish(a.run, not a.no_push), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
