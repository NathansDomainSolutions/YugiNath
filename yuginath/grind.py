"""Train for as long as you let it, keeping only rounds that make the bot better.

    python3 -m yuginath --config config/toon.toml grind             # until Ctrl+C
    python3 -m yuginath --config config/toon.toml grind --rounds 5

Each round:

1. picks a problem nobody has trained before (seeds checked against the
   community ledger and every earlier round, as `community contribute` does)
2. trains the best model so far on it (train.iterations PPO updates, against
   the opponent decks in train.opponent_decks)
3. plays the result against the best model, both piloting the champion deck.
   It becomes the new best only if it wins at least half; otherwise the next
   round starts from the old best again, on a new problem.
4. every --progress-every rounds, plays the best model against the model the
   run started from, so you can see how far it has come

The best model goes to runs/nexus/current.txt, so the Dueling Nexus bot plays
the next duel with it. Everything is logged to runs/<name>/grind.csv.
"""

from __future__ import annotations

import csv
import os
import json
import shutil
import time
from pathlib import Path

from yuginath import community as C


def state_paths(cfg: dict) -> tuple[Path, Path, Path, Path]:
    base = Path(cfg["run"]["runs_dir"]) / cfg["run"]["name"]
    return base, base / "grind.json", base / "grind.csv", base / "seeds.jsonl"


def used_entries(seeds_file: Path) -> list[dict]:
    entries = C.read_ledger(C.LEDGER)
    if seeds_file.exists():
        entries += [json.loads(line) for line in seeds_file.read_text().splitlines() if line.strip()]
    return entries


def keep(cfg: dict, path: str) -> Path:
    sha = C.sha256_file(path)
    final = Path(cfg["run"]["runs_dir"]) / "community" / "models" / f"{sha}.flax_model"
    final.parent.mkdir(parents=True, exist_ok=True)
    if not final.exists():
        shutil.copy(path, final)
    return final


def grind(cfg: dict, a) -> int:
    from yuginath.train import get_trainer

    base, state_file, log_file, seeds_file = state_paths(cfg)
    base.mkdir(parents=True, exist_ok=True)
    t = cfg["train"]
    deck = Path(cfg["run"]["champion"])
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    if not state:
        start = keep(cfg, t["initial_checkpoint"])
        state = {"start": str(start), "best": str(start), "round": 0, "accepted": 0}
    trainer = get_trainer(t)
    new_log = not log_file.exists()
    log = open(log_file, "a", newline="")
    w = csv.writer(log)
    if new_log:
        w.writerow(["time", "round", "seed", "train_s", "win_vs_best", "accepted", "best", "win_vs_start"])

    done = 0
    while a.rounds == 0 or done < a.rounds:
        # `nexus learn` may have kept a model trained on real Dueling Nexus games since
        # the last round (it repoints runs/nexus/current.txt): build on it, so lessons
        # from real opponents aren't overwritten by the next self-play best.
        pointer = Path("runs/nexus/current.txt")
        if pointer.exists():
            live = Path(pointer.read_text().strip())
            if live.exists() and live.resolve() != Path(state["best"]).resolve():
                print(f"[grind] adopting {live.name[:12]} (learned from Dueling Nexus games)", flush=True)
                state["best"] = str(live)
        state["round"] += 1
        rnd = state["round"]
        problem = C.pick_problem(used_entries(seeds_file), t)
        with open(seeds_file, "a") as f:  # spent, whatever happens next
            f.write(json.dumps({"seed": problem.seed, "seed_ranges": [list(r) for r in problem.ranges],
                                "round": rnd}) + "\n")
        print(f"\n[grind] round {rnd}: seed {problem.seed}, from best {Path(state['best']).name[:12]}", flush=True)
        t0 = time.time()
        out = base / "rounds" / f"r{rnd:04d}"
        # Small reward for LP swings early on, fading to none: it helps a young
        # model find damage, and fades so it ends up playing purely to win.
        shaping = max(0.0, a.lp_shaping * (1 - (rnd - 1) / a.shaping_rounds)) if a.shaping_rounds else 0.0
        if shaping > 0:
            os.environ["YGOENV_LP_SHAPING"] = f"{shaping:.4f}"
            print(f"[grind] LP-swing reward {shaping:.3f}", flush=True)
        try:
            cand = trainer.train(deck, state["best"], out, problem.seed)
        except RuntimeError as e:
            os.environ.pop("YGOENV_LP_SHAPING", None)
            print(f"[grind] training failed: {e}; trying a new problem", flush=True)
            continue
        os.environ.pop("YGOENV_LP_SHAPING", None)  # judging games use the true reward
        train_s = time.time() - t0
        ev = C.head_to_head(cfg, deck, cand, state["best"], a.eval_games, problem.seed % 1_000_000)
        accepted = ev["win_rate"] >= C.MIN_WIN_RATE
        print(f"[grind] new model won {ev['win_rate']:.1%} against the best; "
              + ("NEW BEST" if accepted else "kept the old best"), flush=True)
        if accepted:
            best = keep(cfg, cand)
            state["best"] = str(best)
            state["accepted"] += 1
            nexus = Path("runs/nexus")
            nexus.mkdir(parents=True, exist_ok=True)
            (nexus / "current.txt").write_text(str(best.resolve()) + "\n")
            with open(base / "lineage.jsonl", "a") as f:
                f.write(json.dumps({"round": rnd, "seed": problem.seed, "seed_ranges": [list(r) for r in problem.ranges],
                                    "model": best.stem, "eval": ev, "iterations": int(t["iterations"])}) + "\n")
        shutil.rmtree(out, ignore_errors=True)  # kept models live in runs/community/models

        vs_start = ""
        if a.progress_every and rnd % a.progress_every == 0 and state["best"] != state["start"]:
            pe = C.head_to_head(cfg, deck, state["best"], state["start"], a.eval_games, (problem.seed + 1) % 1_000_000)
            vs_start = pe["win_rate"]
            print(f"[grind] best model vs the starting model: {vs_start:.1%}", flush=True)
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), rnd, problem.seed, round(train_s), ev["win_rate"],
                    int(accepted), Path(state["best"]).stem[:12], vs_start])
        log.flush()
        state_file.write_text(json.dumps(state, indent=2))
        done += 1
    return 0


def add_parser(sub) -> None:
    g = sub.add_parser("grind", help="train round after round, keeping only rounds that beat the best model")
    g.add_argument("--rounds", type=int, default=0, help="stop after this many rounds (0: until Ctrl+C)")
    g.add_argument("--eval-games", type=int, default=256)
    g.add_argument("--lp-shaping", type=float, default=0.1, help="LP-swing reward at round 1")
    g.add_argument("--shaping-rounds", type=int, default=30, help="rounds over which it fades to 0")
    g.add_argument("--progress-every", type=int, default=3, help="measure against the starting model every N rounds")


def main(cfg: dict, a) -> int:
    return grind(cfg, a)
