"""Train for as long as you let it, keeping only rounds that make the bot better.

    python3 -m yuginath --config config/toon.toml grind             # until Ctrl+C
    python3 -m yuginath --config config/toon.toml grind --rounds 5

Each round:

1. picks a problem nobody has trained before (seeds checked against the
   community ledger and every earlier round, as `community contribute` does)
2. trains the best model so far on it (train.iterations PPO updates, against
   the opponent decks in train.opponent_decks)
3. judges the result against the best model, both piloting the champion deck,
   in two stages (see judge()): 256 games, then 768 more when that is too
   close to call. It is PROMOTED (new best: chart, GitHub, Dueling Nexus) only
   when the gain is statistically clear. A candidate that is about as good
   but not provably better is not thrown away: the next round keeps training
   it (the "trainee"), so small gains can pile up until they are measurable.
   A clearly worse one is dropped and training resets to the best.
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
import signal
import subprocess
import sys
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


# ---------------------------------------------------------------- look-ahead teacher
#
# Expert iteration: while the GPU runs PPO, CPU workers play self-play games with
# look-ahead (search_battle.py --search-targets) from the same starting model and save
# the move the search chose at every idle / battle / chain decision. After PPO, the
# candidate is distilled towards those moves (yuginath/distill.py), and the distilled
# and plain candidates play each other: the winner goes on to the gate.

def _teacher_session():
    """Own process group (killed as a unit), and die if the grind dies (watchdog kill -9)."""
    import ctypes
    os.setsid()
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG


def kill_stale_teachers(base: Path) -> None:
    pids = base / "teacher" / "pids"
    if pids.exists():
        for line in pids.read_text().split():
            try:
                os.killpg(int(line), signal.SIGKILL)
            except (ProcessLookupError, ValueError, PermissionError):
                pass
        pids.unlink()


def core_split(workers: int) -> tuple[list[str], str]:
    """One whole physical core (both SMT threads) per teacher, from the top; the rest for PPO."""
    cores: dict[int, list[int]] = {}
    out = subprocess.run(["lscpu", "-p=CPU,CORE"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if line and not line.startswith("#"):
            cpu, core = map(int, line.split(","))
            cores.setdefault(core, []).append(cpu)
    ids = sorted(cores)
    teach = ids[len(ids) - workers:] if workers else []
    rest = [c for i in ids if i not in teach for c in cores[i]]
    return [",".join(map(str, cores[i])) for i in reversed(teach)], ",".join(map(str, sorted(rest)))


def start_teachers(cfg: dict, model: str, out: Path, a, seed: int) -> list[subprocess.Popen]:
    t = cfg["train"]
    root = Path(t["ygo_agent_dir"]).resolve()
    python = str(Path(t["python"]).absolute())
    battle = str(Path(__file__).resolve().parents[1] / "scripts" / "battle.py")
    env = dict(os.environ, JAX_PLATFORMS="cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false")
    env.pop("YGOENV_LP_SHAPING", None)
    out.mkdir(parents=True, exist_ok=True)
    teach_cpus, _ = core_split(a.search_workers)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    if a.search_gpu:  # batched teacher (yuginath/teacher.py): network on the GPU, small memory cap
        env.pop("JAX_PLATFORMS", None)
        # Allocate only what's used (~0.8 GB each incl. CUDA context); a fixed .12 fraction
        # (1.3 GB each) ran the 12 GB card out of memory with 4 teachers + PPO (2026-12-03).
        env.pop("XLA_PYTHON_CLIENT_MEM_FRACTION", None)
        env["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
    worlds = [int(x) for x in str(a.search_worlds).split(",")]
    procs = []

    def launch(i: int, restart: int = 0) -> subprocess.Popen:
        if a.search_gpu:
            cmd = ["taskset", "-c", teach_cpus[i], python, "-u", "-m", "yuginath.teacher",
                   str(Path(model).resolve()), str(out / f"w{i}"),
                   "--deck", str(Path(cfg["run"]["champion"]).resolve()),
                   "--opponents", str(Path(t["opponent_decks"]).resolve()) if t.get("opponent_decks") else "",
                   "--code-list-file", str(Path(t["code_list_file"]).resolve()),
                   "--num-embeddings", str(t["num_embeddings"]), "--games", str(a.search_games),
                   "--worlds", str(worlds[i % len(worlds)]), "--seed", str((seed + 1000 * i + 7 * restart) % 2**31)]
        else:
            cmd = ["taskset", "-c", teach_cpus[i], python, "-u", battle,
               "--search", "--search-next-turn", "--search-chains", "--search-budget", str(a.search_budget),
               "--search-targets", str(out / f"w{i}"), "--deck", str(Path(cfg["run"]["champion"]).resolve()),
               "--code-list-file", str(Path(t["code_list_file"]).resolve()),
               "--num-embeddings", str(t["num_embeddings"]),
               "--checkpoint1", str(Path(model).resolve()), "--checkpoint2", str(Path(model).resolve()),
               "--num-episodes", "2000", "--num-envs", "2000", "--env-threads", "1",
               "--seed", str((seed + 1000 * i) % 2**31), "--verbose"]
        if a.search_gpu and restart:
            cmd[cmd.index(str(out / f"w{i}"))] = str(out / f"w{i}-{restart}")
        log = open(out / f"w{i}.log", "a")
        return subprocess.Popen(cmd, cwd=root / "scripts", env=env, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, preexec_fn=_teacher_session)

    for i in range(a.search_workers):
        procs.append(launch(i))
    procs_ref = {"stop": False, "restarts": 0}

    def supervise():
        # A teacher that dies mid-round (GPU out of memory, engine error) is restarted, up to 3x each.
        tries = [0] * len(procs)
        # PDEATHSIG follows the thread that spawned a child: stay alive until every teacher
        # has exited, or a restarted one would be killed while saving its last games.
        while not (procs_ref["stop"] and all(p.poll() is not None for p in procs)):
            time.sleep(2 if procs_ref["stop"] else 20)
            for i, p in enumerate(procs):
                if procs_ref["stop"] or p.poll() is None or tries[i] >= 3:
                    continue
                tries[i] += 1
                procs_ref["restarts"] += 1
                print(f"[grind] teacher {i} exited ({p.returncode}); restart {tries[i]}", flush=True)
                procs[i] = launch(i, tries[i])
                with open(out.parent / "pids", "a") as f:
                    f.write(f"{procs[i].pid}\n")

    import threading
    threading.Thread(target=supervise, daemon=True).start()
    procs_ref["procs"] = procs
    with open(out.parent / "pids", "a") as f:
        f.writelines(f"{p.pid}\n" for p in procs)
    print(f"[grind] look-ahead: {len(procs)} teacher workers on {Path(model).name[:12]}"
          + (f" (worlds per worker {a.search_worlds}; 0 = sees hidden cards)" if a.search_gpu else ""), flush=True)
    return procs_ref


def stop_teachers(procs, base: Path | None = None) -> None:
    if isinstance(procs, dict):  # from start_teachers: stop the supervisor first
        procs["stop"] = True
        procs = procs.get("procs", [])
    for p in procs:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.time() + 60  # teachers save unfinished games' decisions on SIGTERM
    for p in procs:
        try:
            p.wait(timeout=max(0.1, deadline - time.time()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    if base is not None and (base / "teacher" / "pids").exists():
        (base / "teacher" / "pids").unlink()


def distill_round(cfg: dict, base: Path, rnd: int, cand: str, a, seed: int) -> tuple[str, dict]:
    """Distil this and the last few rounds' teacher targets into cand; keep it only if it beats cand."""
    teach = base / "teacher"
    dirs = sorted(d for d in teach.glob("r*") if d.is_dir())
    for old in dirs[:-a.search_keep_rounds]:
        shutil.rmtree(old, ignore_errors=True)
    dirs = [str(d) for d in dirs[-a.search_keep_rounds:]]
    info = {"round": rnd, "targets": 0, "base_match": "", "ab": "", "used": 0}
    if not dirs:
        return cand, info
    out = base / "rounds" / f"r{rnd:04d}" / "distilled.flax_model"
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(Path(cfg["train"]["python"]).absolute()), "-m", "yuginath.distill", str(Path(cand).resolve()),
           str(out.resolve()), *[str(Path(d).resolve()) for d in dirs],
           "--epochs", str(a.distill_epochs), "--lr", str(a.distill_lr), "--seed", str(seed % 100000)]
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    env.pop("YGOENV_LP_SHAPING", None)
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired:
        print("[grind] distillation timed out; using the plain candidate", flush=True)
        return cand, info
    (base / "teacher" / f"distill-r{rnd:04d}.log").write_text(proc.stdout + proc.stderr[-20000:])
    last = [l for l in proc.stdout.splitlines() if l.startswith("{")]
    if last and not json.loads(last[-1]).get("out"):
        print(f"[grind] distillation refused: {json.loads(last[-1]).get('reason')}; using the plain candidate", flush=True)
        return cand, info
    if proc.returncode != 0 or not last:
        sys.stderr.write(proc.stdout[-1500:] + proc.stderr[-3000:])
        print(f"[grind] distillation failed (exit {proc.returncode}); using the plain candidate", flush=True)
        return cand, info
    res = json.loads(last[-1])
    info["targets"] = res["decisions"]
    info["base_match"] = res.get("base_match", "")
    if not res.get("out"):
        return cand, info
    print(f"[grind] distilled {res['decisions']} searched decisions (network agreed with search "
          f"{res['base_match']:.1%})", flush=True)
    try:
        ev = C.head_to_head(cfg, Path(cfg["run"]["champion"]), str(out), cand, a.eval_games, (seed + 31) % 1_000_000)
    except RuntimeError as e:
        print(f"[grind] look-ahead A/B failed: {e}; using the plain candidate", flush=True)
        return cand, info
    info["ab"] = ev["win_rate"]
    # Ties go to look-ahead: 256 games can't tell 46-54% apart, and the distilled model carries
    # search knowledge plain PPO never saw. The gate against the best still decides promotion.
    use = ev["win_rate"] >= a.lookahead_min
    info["used"] = int(use)
    print(f"[grind] look-ahead model vs plain PPO model: {ev['win_rate']:.1%} -> "
          + ("using look-ahead" if use else "using plain PPO"), flush=True)
    return (str(out) if use else cand), info


def judge(cfg: dict, deck: Path, cand: str, best: str, seed: int, a) -> tuple[str, dict]:
    """Two-stage gate. Returns (verdict, eval) with verdict promote | continue | reset.

    Stage 1 (a.eval_games, default 256, SE ~3.1%): a clear win promotes, a clear
    loss resets. Otherwise stage 2 plays a.confirm_games more (default 768, in
    chunks of a.eval_games with fresh seeds) and decides on the pooled ~1024
    games (SE ~1.6%): >= a.promote promotes, >= a.keep_trainee continues.
    """
    ev = C.head_to_head(cfg, deck, cand, best, a.eval_games, seed % 1_000_000)
    wins, games = ev["win_rate"] * a.eval_games, a.eval_games
    p = ev["win_rate"]
    print(f"[grind] stage 1: {p:.1%} of {games}", flush=True)
    if p >= a.fast_promote:
        return "promote", {**ev, "stage": 1}
    if p < a.fast_reset:
        return "reset", {**ev, "stage": 1}
    left, k = a.confirm_games, 1
    while left > 0:
        n = min(a.eval_games, left)
        e = C.head_to_head(cfg, deck, cand, best, n, (seed + 7919 * k) % 1_000_000)
        wins += e["win_rate"] * n
        games += n
        left -= n
        k += 1
    p = wins / games
    print(f"[grind] stage 2: {p:.1%} of {games}", flush=True)
    ev = {"opponent": "base_model", "games": games, "win_rate": round(p, 4), "seed": seed, "stage": 2}
    if p >= a.promote:
        return "promote", ev
    return ("continue" if p >= a.keep_trainee else "reset"), ev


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

    kill_stale_teachers(base)
    if a.search_workers > 0:
        os.environ["YUGINATH_TRAIN_CPUS"] = core_split(a.search_workers)[1]
        print(f"[grind] PPO on CPUs {os.environ['YUGINATH_TRAIN_CPUS']}; "
              f"teachers on {' / '.join(core_split(a.search_workers)[0])}", flush=True)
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
                state["trainee"] = str(live)
        trainee = state.get("trainee") or state["best"]
        if not Path(trainee).exists():
            trainee = state["best"]
        state["round"] += 1
        rnd = state["round"]
        problem = C.pick_problem(used_entries(seeds_file), t)
        with open(seeds_file, "a") as f:  # spent, whatever happens next
            f.write(json.dumps({"seed": problem.seed, "seed_ranges": [list(r) for r in problem.ranges],
                                "round": rnd}) + "\n")
        src = "best" if trainee == state["best"] else "trainee"
        print(f"\n[grind] round {rnd}: seed {problem.seed}, from {src} {Path(trainee).name[:12]}"
              f" (best {Path(state['best']).name[:12]})", flush=True)
        t0 = time.time()
        out = base / "rounds" / f"r{rnd:04d}"
        # Small reward for LP swings early on, fading to none: it helps a young
        # model find damage, and fades so it ends up playing purely to win.
        shaping = max(0.0, a.lp_shaping * (1 - (rnd - 1) / a.shaping_rounds)) if a.shaping_rounds else 0.0
        if shaping > 0:
            os.environ["YGOENV_LP_SHAPING"] = f"{shaping:.4f}"
            print(f"[grind] LP-swing reward {shaping:.3f}", flush=True)
        teachers = []
        if a.search_workers > 0:
            os.environ.pop("YGOENV_LP_SHAPING", None)  # teachers play for the real result
            teachers = start_teachers(cfg, trainee, (base / "teacher" / f"r{rnd:04d}").resolve(), a, problem.seed)
            if shaping > 0:
                os.environ["YGOENV_LP_SHAPING"] = f"{shaping:.4f}"
        try:
            cand = trainer.train(deck, trainee, out, problem.seed)
        except RuntimeError as e:
            os.environ.pop("YGOENV_LP_SHAPING", None)
            stop_teachers(teachers)
            print(f"[grind] training failed: {e}; trying a new problem", flush=True)
            continue
        finally:
            stop_teachers(teachers, base if teachers else None)
        os.environ.pop("YGOENV_LP_SHAPING", None)  # judging games use the true reward
        train_s = time.time() - t0
        if a.search_workers > 0:
            cand, sinfo = distill_round(cfg, base, rnd, cand, a, problem.seed)
            slog = base / "search.csv"
            new_s = not slog.exists()
            with open(slog, "a", newline="") as f:
                sw = csv.writer(f)
                if new_s:
                    sw.writerow(["time", "round", "targets", "net_agrees_with_search", "lookahead_vs_plain", "used"])
                sw.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), rnd, sinfo["targets"], sinfo["base_match"],
                             sinfo["ab"], sinfo["used"]])
        try:
            verdict, ev = judge(cfg, deck, cand, state["best"], problem.seed, a)
        except RuntimeError as e:
            print(f"[grind] judging failed: {e}; trying a new problem", flush=True)
            shutil.rmtree(out, ignore_errors=True)
            state_file.write_text(json.dumps(state, indent=2))
            continue
        accepted = verdict == "promote"
        print(f"[grind] new model won {ev['win_rate']:.1%} of {ev['games']} against the best; "
              + {"promote": "NEW BEST", "continue": "not clearly better: keep training it",
                 "reset": "kept the old best"}[verdict], flush=True)
        if accepted:
            best = keep(cfg, cand)
            state["best"] = str(best)
            state["trainee"] = str(best)
            state["streak"] = 0
            state["accepted"] += 1
            nexus = Path("runs/nexus")
            nexus.mkdir(parents=True, exist_ok=True)
            (nexus / "current.txt").write_text(str(best.resolve()) + "\n")
            with open(base / "lineage.jsonl", "a") as f:
                f.write(json.dumps({"round": rnd, "seed": problem.seed, "seed_ranges": [list(r) for r in problem.ranges],
                                    "model": best.stem, "eval": ev, "iterations": int(t["iterations"])}) + "\n")
        elif verdict == "continue" and state.get("streak", 0) + 1 >= a.max_trainee_rounds:
            print(f"[grind] {a.max_trainee_rounds} rounds without a clear gain: back to the best", flush=True)
            verdict = "reset"
        if verdict == "continue":
            state["streak"] = state.get("streak", 0) + 1
            tdir = base / "trainee"
            tdir.mkdir(exist_ok=True)
            for old_t in tdir.glob("*.flax_model"):
                old_t.unlink()
            kept = tdir / f"r{rnd:04d}.flax_model"
            shutil.copy(cand, kept)
            state["trainee"] = str(kept)
        else:
            state["trainee"] = state["best"]
            state["streak"] = 0
        shutil.rmtree(out, ignore_errors=True)  # kept models live in runs/community/models

        vs_start = ""
        if a.progress_every and rnd % a.progress_every == 0 and state["best"] != state["start"]:
            try:
                pe = C.head_to_head(cfg, deck, state["best"], state["start"], a.eval_games, (problem.seed + 1) % 1_000_000)
                vs_start = pe["win_rate"]
                print(f"[grind] best model vs the starting model: {vs_start:.1%}", flush=True)
            except RuntimeError as e:
                print(f"[grind] progress check failed: {e}", flush=True)
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), rnd, problem.seed, round(train_s), ev["win_rate"],
                    {"promote": 1, "continue": "c", "reset": 0}[verdict], Path(state["best"]).stem[:12], vs_start])
        log.flush()
        state_file.write_text(json.dumps(state, indent=2))
        done += 1
    return 0


def add_parser(sub) -> None:
    g = sub.add_parser("grind", help="train round after round, keeping only rounds that beat the best model")
    g.add_argument("--rounds", type=int, default=0, help="stop after this many rounds (0: until Ctrl+C)")
    g.add_argument("--eval-games", type=int, default=256, help="stage-1 games (also the chunk size)")
    g.add_argument("--confirm-games", type=int, default=768, help="stage-2 extra games when stage 1 is close")
    g.add_argument("--fast-promote", type=float, default=0.57, help="stage-1 win rate that promotes at once (z~2.2)")
    g.add_argument("--fast-reset", type=float, default=0.45, help="stage-1 win rate below which the candidate is dropped")
    g.add_argument("--promote", type=float, default=0.525, help="pooled win rate that promotes (z~1.6 over 1024)")
    g.add_argument("--search-workers", type=int, default=0, help="CPU look-ahead teachers per round (one physical core each; 0: off)")
    g.add_argument("--search-gpu", type=int, default=1, help="1: batched GPU teacher (teacher.py); 0: CPU battle.py teachers")
    g.add_argument("--search-worlds", default="0,4",
                   help="per GPU teacher: 0 = search sees hidden cards, N = N sampled worlds (no peeking)")
    g.add_argument("--search-games", type=int, default=64, help="games each GPU teacher plays at once")
    g.add_argument("--search-budget", type=float, default=1.0, help="seconds of look-ahead per teacher decision")
    g.add_argument("--lookahead-min", type=float, default=0.46,
                   help="use the look-ahead model unless it wins less than this against plain PPO")
    g.add_argument("--search-keep-rounds", type=int, default=3, help="distil targets from this many recent rounds")
    g.add_argument("--distill-epochs", type=int, default=3)
    g.add_argument("--distill-lr", type=float, default=3e-5)
    g.add_argument("--max-trainee-rounds", type=int, default=4, help="reset to the best after this many unproven rounds")
    g.add_argument("--keep-trainee", type=float, default=0.485, help="pooled win rate to keep training the candidate")
    g.add_argument("--lp-shaping", type=float, default=0.1, help="LP-swing reward at round 1")
    g.add_argument("--shaping-rounds", type=int, default=30, help="rounds over which it fades to 0")
    g.add_argument("--progress-every", type=int, default=3, help="measure against the starting model every N rounds")


def main(cfg: dict, a) -> int:
    return grind(cfg, a)
