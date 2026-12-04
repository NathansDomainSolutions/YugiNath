"""The bot on Dueling Nexus, and learning from every game it plays there.

    python -m yuginath nexus serve            # the bot server the bridge talks to (port 3001)
    python -m yuginath nexus games            # recorded games, won and lost
    python -m yuginath nexus learn            # learn from new games; keep the result only if it's better
    python -m yuginath nexus learn --watch    # ... after every few games, for as long as it runs

`learn` replays the new games through the model (nexus_learn.py, PPO on the bot's
own decisions), then plays the result against the model it started from. It
keeps the new model only if it wins at least half; the server then plays the
next duel with it. Every game is learned from once: used games are recorded,
in the community ledger when the result is kept, so no game is trained twice.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from yuginath import community as C

NEXUS = Path("runs/nexus")
GAMES = NEXUS / "games"
POINTER = NEXUS / "current.txt"
USED = NEXUS / "used.txt"
LINEAGE = NEXUS / "lineage.jsonl"


def venv_python(cfg: dict) -> str:
    py = os.environ.get("YUGINATH_YGO_PYTHON") or cfg["train"]["python"]
    return str(Path(py).absolute()) if os.sep in py else py


def current_model(cfg: dict) -> Path:
    if POINTER.exists():
        return Path(POINTER.read_text().strip())
    entries = C.read_ledger(C.LEDGER)
    if not entries:
        raise SystemExit("no model yet: train one, or run `community latest`")
    return C.fetch_model(entries[-1], cfg["community"]["repo"], Path(cfg["run"]["runs_dir"]) / "community" / "models")


def used_games() -> set[str]:
    used = set(USED.read_text().split()) if USED.exists() else set()
    for e in C.read_ledger(C.LEDGER):
        used.update(e.get("games", []))
    return used


def new_games() -> list[Path]:
    used = used_games()
    return sorted((p for p in GAMES.glob("*.npz") if p.stem not in used), key=lambda p: p.stat().st_mtime)


def game_meta(p: Path) -> dict:
    j = p.with_suffix(".json")
    return json.loads(j.read_text()) if j.exists() else {"id": p.stem}


def serve(cfg: dict, a) -> int:
    model = Path(a.checkpoint) if a.checkpoint else current_model(cfg)
    NEXUS.mkdir(parents=True, exist_ok=True)
    POINTER.write_text(str(model.resolve()) + "\n")
    play = Path("runs/play")
    play.mkdir(parents=True, exist_ok=True)
    codes = play / "codes_only.txt"
    codes.write_text("".join(line.split()[0] + "\n" for line in Path(cfg["train"]["code_list_file"]).read_text().splitlines() if line.strip()))
    env = dict(os.environ, CODE_LIST=str(codes.resolve()), YUGINATH_ROOT=str(Path.cwd()))
    print(f"[nexus] bot server on http://127.0.0.1:{a.port}, playing {model.name}", flush=True)
    os.execvpe(venv_python(cfg), [venv_python(cfg), "-m", "uvicorn", "yuginath.nexus_server:app",
                                  "--host", "127.0.0.1", "--port", str(a.port)], env)


def games(cfg: dict, a) -> int:
    used = used_games()
    rows = [game_meta(p) for p in sorted(GAMES.glob("*.npz"), key=lambda p: p.stat().st_mtime)]
    won = sum(1 for r in rows if r.get("outcome", 0) > 0)
    lost = sum(1 for r in rows if r.get("outcome", 0) < 0)
    for r in rows:
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(r.get("finished", 0)))
        res = {1.0: "won ", -1.0: "lost", 0.0: "draw"}.get(r.get("outcome"), "?   ")
        print(f"{when}  {res}  {r.get('steps', '?'):>4} decisions  {r['id'][:12]}  "
              f"model {str(r.get('model', ''))[:12]}  {'learned' if r['id'] in used else 'new'}")
    print(f"{len(rows)} games: {won} won, {lost} lost; {len([r for r in rows if r['id'] not in used])} not learned from yet")
    return 0


def learn_once(cfg: dict, a) -> int:
    fresh = new_games()
    if len(fresh) < a.min_games:
        print(f"[nexus] {len(fresh)} new game(s); waiting for {a.min_games}", flush=True)
        return 2
    base = current_model(cfg)
    out_dir = NEXUS / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f"candidate-{int(time.time())}.flax_model"
    print(f"[nexus] learning from {len(fresh)} game(s), starting from {base.name}", flush=True)
    env = dict(os.environ, JAX_PLATFORMS=os.environ.get("JAX_PLATFORMS", ""))
    proc = subprocess.run([venv_python(cfg), "-m", "yuginath.nexus_learn", str(base), str(tmp),
                           *map(str, fresh), "--epochs", str(a.epochs), "--lr", str(a.lr)], env=env)
    if proc.returncode != 0 or not tmp.exists():
        print("[nexus] learning failed", flush=True)
        return 1

    # The rule: never the same problem twice. These games are spent either way.
    with open(USED, "a") as f:
        f.writelines(p.stem + "\n" for p in fresh)

    ev = C.head_to_head(cfg, Path(cfg["run"]["champion"]), str(tmp), str(base), a.eval_games, int(time.time()) % 1_000_000)
    print(f"[nexus] new model won {ev['win_rate']:.1%} of {ev['games']} games against the old one", flush=True)
    if ev["win_rate"] < C.MIN_WIN_RATE:
        print("[nexus] not better: kept the old model", flush=True)
        tmp.unlink(missing_ok=True)
        return 0

    sha = C.sha256_file(tmp)
    final = Path(cfg["run"]["runs_dir"]) / "community" / "models" / f"{sha}.flax_model"
    final.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(tmp), final)
    POINTER.write_text(str(final.resolve()) + "\n")  # the server plays the next duel with it
    from yuginath.deck import read_ydk
    metas = [game_meta(p) for p in fresh]
    entry = {
        "kind": "nexus",
        "id": C.nexus_id([p.stem for p in fresh]),
        "contributor": a.name or "",
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "deck": read_ydk(cfg["run"]["champion"]).fingerprint(),
        "seed": 0,
        "seed_ranges": [],
        "games": [p.stem for p in fresh],
        "record": {"won": sum(1 for m in metas if m.get("outcome", 0) > 0),
                   "lost": sum(1 for m in metas if m.get("outcome", 0) < 0)},
        "base_model": C.sha256_file(base),
        "model": sha,
        "model_url": "",
        "model_bytes": final.stat().st_size,
        "iterations": a.epochs,
        "timesteps": sum(int(m.get("steps", 0)) for m in metas),
        "settings": {"lr": a.lr, "epochs": a.epochs, "source": "duelingnexus"},
        "eval": ev,
    }
    with open(LINEAGE, "a") as f:
        f.write(json.dumps(entry) + "\n")
    print(f"[nexus] kept: now playing {sha[:12]}", flush=True)
    if a.submit:
        entries = C.fetch_ledger(cfg["community"]["repo"], cfg["community"].get("branch") or None, C.LEDGER)
        entry["n"] = len(entries) + 1
        if entries and entries[-1]["model"] != entry["base_model"]:
            print("[nexus] not submitted: the community model has moved on since this one started", flush=True)
        else:
            C.submit(cfg["community"]["repo"], entry, final, a.name)
    return 0


def learn(cfg: dict, a) -> int:
    if not a.watch:
        r = learn_once(cfg, a)
        return 0 if r == 2 else r
    while True:
        learn_once(cfg, a)
        time.sleep(a.interval)


def add_parser(sub) -> None:
    n = sub.add_parser("nexus", help="the bot on Dueling Nexus, learning from every game")
    ns = n.add_subparsers(dest="nexus_cmd", required=True)
    s = ns.add_parser("serve", help="run the bot server the Dueling Nexus bridge talks to")
    s.add_argument("--port", type=int, default=3001)
    s.add_argument("--checkpoint", help="model to start with (default: the last one kept, else the community model)")
    ns.add_parser("games", help="list recorded games")
    le = ns.add_parser("learn", help="learn from new games, keep the result only if it beats the old model")
    le.add_argument("--min-games", type=int, default=3, help="wait for this many new games")
    le.add_argument("--epochs", type=int, default=4)
    le.add_argument("--lr", type=float, default=2e-5)
    le.add_argument("--eval-games", type=int, default=256)
    le.add_argument("--watch", action="store_true", help="keep going: check for new games every --interval seconds")
    le.add_argument("--interval", type=int, default=120)
    le.add_argument("--name", help="name to credit in the ledger")
    le.add_argument("--submit", action="store_true", help="also open a community pull request for each kept model")


def main(cfg: dict, a) -> int:
    return {"serve": serve, "games": games, "learn": learn}[a.nexus_cmd](cfg, a)
