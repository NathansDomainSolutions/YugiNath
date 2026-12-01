"""Community training: anyone can train the shared model, and no problem is trained twice.

A *problem* is one stretch of self-play: the champion deck, and the exact game seeds
the trainer's environments use. ygo-agent's trainer turns its --seed into a "real
seed", and environment i of actor thread t then plays from seed real + t*envs + i.
Two runs whose seed ranges overlap would replay the same shuffles and the same
games, so the ledger (community/ledger.jsonl) records every range ever trained,
and a contribution is only accepted if its ranges touch none of them.

Each line of the ledger is one accepted contribution. Line n+1 must start from the
model line n produced, so the model only ever moves forward:

    genesis -> model A -> model B -> ...

Commands (see `python -m yuginath community --help`):

    contribute   fetch the latest model, pick an unused problem, train, check the
                 result beats the model it started from, write a ledger entry and,
                 with --submit, upload the model and open the pull request
    check        validate a ledger (CI runs this on every pull request)
    latest       download the current community model and print its path
    used         list the seed ranges already trained

Everything here is standard library, so CI can run `check` on plain Python.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import random
import re
import secrets
import shutil
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

LEDGER = Path("community/ledger.jsonl")
DEFAULT_REPO = "NathansDomainSolutions/YugiNath"
MIRROR_TAG = "community-models"  # release on the main repo holding every accepted model
MAX_MODEL_BYTES = 200 * 1024 * 1024
SEED_SPACE = 2**31 - 1
# cleanba plays its evaluation games from seed real + thread*envs + 100000.
EVAL_SEED_OFFSET = 100_000
# A contribution must win at least this share of games against the model it
# started from. Below it, training made the model worse and nothing is submitted.
MIN_WIN_RATE = 0.5


# ---------------------------------------------------------------- problems

def real_seed(seed: int, local_rank: int = 0) -> int:
    """The seed cleanba.py actually seeds environments from (cleanba.py, "seeding")."""
    rng = random.Random(seed)
    s = rng.randint(0, int(1e8)) + local_rank
    return random.Random(s).randint(0, int(1e8))


@dataclass(frozen=True)
class Problem:
    seed: int
    ranges: tuple[tuple[int, int], ...]  # half-open [lo, hi) game-seed ranges

    def overlaps(self, other_ranges) -> bool:
        return any(lo < ohi and olo < hi for lo, hi in self.ranges for olo, ohi in other_ranges)


def problem_for(seed: int, train: dict) -> Problem:
    """The game seeds a cleanba run with this --seed and these settings plays."""
    threads = int(train["num_actor_threads"]) * len(train["actor_device_ids"])
    envs = int(train["local_num_envs"])
    evals = int(train["eval_episodes"])
    base = real_seed(seed)
    training = (base, base + threads * envs)
    evaluation = (base + EVAL_SEED_OFFSET, base + EVAL_SEED_OFFSET + (threads - 1) * envs + evals)
    return Problem(seed, (training, evaluation))


def used_ranges(entries: list[dict]) -> list[tuple[int, int]]:
    return [tuple(r) for e in entries for r in e.get("seed_ranges", [])]


def pick_problem(entries: list[dict], train: dict, rng=None, tries: int = 1000) -> Problem:
    """A fresh problem: a seed never used, whose game seeds overlap no earlier run."""
    rng = rng or secrets.SystemRandom()
    seeds = {e["seed"] for e in entries}
    used = used_ranges(entries)
    for _ in range(tries):
        seed = rng.randrange(1, SEED_SPACE)
        if seed in seeds:
            continue
        p = problem_for(seed, train)
        if not p.overlaps(used):
            return p
    raise RuntimeError("could not find an unused problem; the seed space is full")


# ---------------------------------------------------------------- ledger

REQUIRED = {
    "n": int, "id": str, "contributor": str, "date": str, "deck": str, "seed": int,
    "seed_ranges": list, "model": str, "model_url": str, "model_bytes": int,
    "iterations": int, "timesteps": int, "settings": dict, "eval": dict,
}
SHA256 = re.compile(r"^[0-9a-f]{64}$")


def read_ledger(path: str | Path = LEDGER) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return parse_ledger(path.read_text(encoding="utf-8"))


def parse_ledger(text: str) -> list[dict]:
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"ledger line {i} is not JSON: {e}") from None
    return out


def problem_id(deck: str, seed: int) -> str:
    return "p-" + hashlib.sha256(f"{deck}:{seed}".encode()).hexdigest()[:12]


def nexus_id(games: list[str]) -> str:
    """Id of a contribution learned from recorded Dueling Nexus games."""
    return "n-" + hashlib.sha256(",".join(sorted(games)).encode()).hexdigest()[:12]


def validate(entries: list[dict], base_count: int = 0) -> list[str]:
    """Every rule a ledger must follow. Returns the broken ones (empty means valid).

    base_count is how many lines the target branch already has: lines past it are
    new, and those must also continue from the last accepted model.
    """
    errors = []
    seen_ids, seen_seeds, seen_models, seen_games = set(), set(), set(), set()
    ranges_so_far: list[tuple[int, int]] = []
    prev_model = None
    for i, e in enumerate(entries):
        where = f"entry {i + 1}"
        for k, t in REQUIRED.items():
            if not isinstance(e.get(k), t) or isinstance(e.get(k), bool):
                errors.append(f"{where}: '{k}' missing or not {t.__name__}")
        if any(err.startswith(where + ":") for err in errors):
            continue
        if e["n"] != i + 1:
            errors.append(f"{where}: n is {e['n']}, expected {i + 1} (append only, no gaps)")
        nexus = e.get("kind") == "nexus"
        if nexus:
            # Learned from games the bot played on Dueling Nexus: the problem is
            # those games, and each one may be learned from only once.
            games = e.get("games")
            if not isinstance(games, list) or not games or not all(isinstance(g, str) and SHA256.match(g) for g in games):
                errors.append(f"{where}: games must be a list of game sha256s")
                games = []
            elif e["id"] != nexus_id(games):
                errors.append(f"{where}: id does not match its games")
            for g in games:
                if g in seen_games:
                    errors.append(f"{where}: game {g[:12]} was already learned from")
            seen_games.update(games)
        elif e["id"] != problem_id(e["deck"], e["seed"]):
            errors.append(f"{where}: id does not match its deck and seed")
        if not SHA256.match(e["model"]):
            errors.append(f"{where}: model is not a sha256")
        if e["model_bytes"] <= 0 or e["model_bytes"] > MAX_MODEL_BYTES:
            errors.append(f"{where}: model_bytes out of range")
        if not e["model_url"].startswith("https://github.com/"):
            errors.append(f"{where}: model_url must be a GitHub release download")
        # The rule: never the same problem twice.
        if e["id"] in seen_ids:
            errors.append(f"{where}: problem {e['id']} was already trained")
        if not nexus and e["seed"] in seen_seeds:
            errors.append(f"{where}: seed {e['seed']} was already trained")
        try:
            mine = [(int(lo), int(hi)) for lo, hi in e["seed_ranges"]]
            if (not mine and not nexus) or any(lo >= hi for lo, hi in mine):
                raise ValueError
        except (TypeError, ValueError):
            errors.append(f"{where}: seed_ranges must be a list of [lo, hi) pairs")
            mine = []
        clash = Problem(e["seed"], tuple(mine)).overlaps(ranges_so_far)
        if clash:
            errors.append(f"{where}: its game seeds overlap a problem already trained")
        if e["model"] in seen_models:
            errors.append(f"{where}: model {e['model'][:12]} was already submitted")
        # The model only moves forward.
        base = e.get("base_model")
        if i == 0:
            if base not in (None, ""):
                pass  # the genesis entry may record where it came from
        elif base != prev_model:
            msg = f"{where}: starts from model {str(base)[:12]}, but the latest is {str(prev_model)[:12]}"
            if i >= base_count:
                msg += ". Someone else's training was merged first: run `contribute` again"
            errors.append(msg)
        ev = e["eval"]
        if i > 0 and not (isinstance(ev.get("win_rate"), (int, float)) and ev.get("games", 0) > 0):
            errors.append(f"{where}: eval needs games and win_rate against the base model")
        elif i > 0 and ev["win_rate"] < MIN_WIN_RATE:
            errors.append(f"{where}: won only {ev['win_rate']:.1%} against the model it started from")
        seen_ids.add(e["id"])
        if not nexus:
            seen_seeds.add(e["seed"])
        seen_models.add(e["model"])
        ranges_so_far += mine
        prev_model = e["model"]
    return errors


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def looks_like_flax_model(path: str | Path) -> bool:
    """flax.serialization.to_bytes writes a msgpack map: no code, safe to load."""
    with open(path, "rb") as f:
        head = f.read(1)
    return bool(head) and (head[0] & 0xF0 == 0x80 or head[0] in (0xDE, 0xDF))


# ---------------------------------------------------------------- models

def mirror_url(repo: str, sha: str) -> str:
    return f"https://github.com/{repo}/releases/download/{MIRROR_TAG}/{sha}.flax_model"


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "yuginath"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        total = 0
        while chunk := r.read(1 << 20):
            total += len(chunk)
            if total > MAX_MODEL_BYTES:
                raise ValueError(f"{url} is larger than {MAX_MODEL_BYTES} bytes")
            f.write(chunk)
    tmp.replace(dest)


def fetch_model(entry: dict, repo: str, cache: Path) -> Path:
    """The model a ledger entry produced, from the main repo's mirror or its own URL."""
    dest = cache / f"{entry['model']}.flax_model"
    if dest.exists() and sha256_file(dest) == entry["model"]:
        return dest
    errors = []
    for url in (mirror_url(repo, entry["model"]), entry["model_url"]):
        try:
            download(url, dest)
        except Exception as e:  # noqa: BLE001 - try the next source
            errors.append(f"{url}: {e}")
            continue
        if sha256_file(dest) == entry["model"] and looks_like_flax_model(dest):
            return dest
        errors.append(f"{url}: wrong sha256 or not a flax model")
        dest.unlink(missing_ok=True)
    raise RuntimeError("could not download model " + entry["model"][:12] + ":\n  " + "\n  ".join(errors))


def fetch_ledger(repo: str, branch: str | None, local: Path) -> list[dict]:
    """The ledger as GitHub has it now (newer than a stale checkout), else the local file."""
    url = f"https://raw.githubusercontent.com/{repo}/{branch or 'HEAD'}/{LEDGER.as_posix()}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "yuginath", "Cache-Control": "no-cache"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return parse_ledger(r.read().decode())
    except Exception as e:  # noqa: BLE001
        print(f"[community] couldn't read the ledger from GitHub ({e}); using {local}", flush=True)
        return read_ledger(local)


# ---------------------------------------------------------------- head-to-head

def head_to_head(cfg: dict, deck: Path, new: str, old: str, games: int, seed: int,
                 *, search: bool = False) -> dict:
    """new vs old, each piloting the same deck, half the games each going first.

    With search=True, the first checkpoint uses offline look-ahead and the
    result also contains exact counts, a confidence interval and timings.
    """
    t = cfg["train"]
    root = Path(t["ygo_agent_dir"]).resolve()
    python = os.environ.get("YUGINATH_YGO_PYTHON") or t["python"]
    python = str(Path(python).absolute()) if os.sep in python else python
    cmd = [
        python, "-u", "battle.py",
        "--deck", str(deck.resolve()),
        "--code-list-file", str(Path(t["code_list_file"]).resolve()),
        *(["--num-embeddings", str(t["num_embeddings"])] if t.get("num_embeddings") else []),
        "--checkpoint1", str(Path(new).resolve()),
        "--checkpoint2", str(Path(old).resolve()),
        "--num-episodes", str(games),
        # battle.py records one game per environment (--accurate), so it needs one
        # environment per game.
        "--num-envs", str(games),
        "--env-threads", str(min(games, os.cpu_count() or 8)),
        "--seed", str(seed),
    ]
    env = dict(os.environ)
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if t.get("xla_device"):
        env["JAX_PLATFORMS"] = t["xla_device"]
    if search:
        cmd[2] = str(Path(__file__).resolve().parents[1] / "scripts" / "battle.py")
        cmd.append("--search")
        env["JAX_PLATFORMS"] = "cpu"
        env.pop("YGOENV_LP_SHAPING", None)
    print(f"[community] {new_name(new)} vs {new_name(old)}, {games} games", flush=True)
    proc = subprocess.run(cmd, cwd=root / "scripts", env=env, capture_output=True, text=True)
    if search:
        for line in reversed(proc.stdout.splitlines()):
            if proc.returncode == 0 and line.startswith("SEARCH_RESULT "):
                result = json.loads(line.removeprefix("SEARCH_RESULT "))
                if result["games"] != games:
                    raise RuntimeError(f"battle.py completed {result['games']} of {games} games")
                return {**result, "opponent": "greedy", "seed": seed}
        sys.stderr.write(proc.stdout[-2000:] + proc.stderr[-4000:])
        raise RuntimeError(f"battle.py search evaluation failed (exit {proc.returncode})")
    m = re.search(r"win_rate=([0-9.]+)", proc.stdout)
    if proc.returncode != 0 or not m:
        sys.stderr.write(proc.stdout[-2000:] + proc.stderr[-4000:])
        raise RuntimeError(f"battle.py failed (exit {proc.returncode})")
    return {"opponent": "base_model", "games": games, "win_rate": round(float(m.group(1)), 4), "seed": seed}


def new_name(path: str) -> str:
    return Path(path).name[:24]


# ---------------------------------------------------------------- contribute

def gh(*args: str, input: str | None = None) -> str:
    proc = subprocess.run(["gh", *args], capture_output=True, text=True, input=input)
    if proc.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args[:3])} failed: {proc.stderr.strip()}")
    return proc.stdout


def contribute(cfg: dict, args) -> int:
    from yuginath.deck import read_ydk
    from yuginath.train import get_trainer

    C = cfg["community"]
    repo = args.repo or C["repo"]
    runs = Path(cfg["run"]["runs_dir"]) / "community"
    cache = runs / "models"
    t = dict(cfg["train"])
    if args.iterations:
        t["iterations"] = args.iterations

    entries = fetch_ledger(repo, C.get("branch") or None, LEDGER)
    bad = validate(entries)
    if bad:
        raise SystemExit("the community ledger is broken:\n  " + "\n  ".join(bad))
    if not entries:
        raise SystemExit("the ledger is empty: the maintainer has to add the genesis model first")
    base = entries[-1]
    print(f"[community] {len(entries)} contributions so far; latest model {base['model'][:12]} by {base['contributor']}")
    base_path = fetch_model(base, repo, cache)

    deck_path = Path(cfg["run"]["champion"])
    deck = read_ydk(deck_path)
    problem = pick_problem(entries, t)
    pid = problem_id(deck.fingerprint(), problem.seed)
    print(f"[community] fresh problem {pid}: seed {problem.seed}, game seeds "
          + ", ".join(f"{lo}-{hi - 1}" for lo, hi in problem.ranges), flush=True)

    out_dir = runs / "out" / pid
    trained = get_trainer(t).train(deck_path, str(base_path), out_dir, problem.seed)
    ev = head_to_head(cfg, deck_path, trained, str(base_path), args.eval_games, problem.seed % 1_000_000)
    print(f"[community] new model won {ev['win_rate']:.1%} of {ev['games']} games against the model it started from")

    sha = sha256_file(trained)
    model = cache / f"{sha}.flax_model"
    shutil.copy(trained, model)
    batch = int(t["local_num_envs"]) * int(t["num_steps"]) * int(t["num_actor_threads"]) * len(t["actor_device_ids"])
    entry = {
        "n": len(entries) + 1,
        "id": pid,
        "contributor": args.name or "",
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "deck": deck.fingerprint(),
        "seed": problem.seed,
        "seed_ranges": [list(r) for r in problem.ranges],
        "base_model": base["model"],
        "model": sha,
        "model_url": "",
        "model_bytes": model.stat().st_size,
        "iterations": int(t["iterations"]),
        "timesteps": int(t["iterations"]) * batch,
        "settings": {k: t[k] for k in ("local_num_envs", "num_actor_threads", "num_steps", "num_minibatches",
                                        "learning_rate", "eval_episodes") if k in t}
                    | {"actor_devices": len(t["actor_device_ids"])},
        "eval": ev,
    }
    (out_dir / "entry.json").write_text(json.dumps(entry, indent=2))
    if ev["win_rate"] < MIN_WIN_RATE:
        print(f"[community] below {MIN_WIN_RATE:.0%}: this run made the model worse, so it isn't submitted. "
              "Run contribute again; you'll get a different problem.")
        return 1
    if not args.submit:
        print(f"[community] done. Model: {model}\n[community] entry: {out_dir / 'entry.json'}\n"
              "[community] run again with --submit (needs the GitHub CLI, `gh auth login`) to send it in.")
        return 0
    return submit(repo, entry, model, args.name)


def submit(repo: str, entry: dict, model: Path, name: str | None) -> int:
    """Upload the model to a release on your fork and open the ledger pull request."""
    login = json.loads(gh("api", "user"))["login"]
    entry["contributor"] = name or login
    upstream = json.loads(gh("api", f"repos/{repo}"))
    branch = upstream["default_branch"]
    fork = f"{login}/{upstream['name']}"
    if upstream["owner"]["login"].lower() == login.lower():
        fork = repo  # the maintainer submits straight to the main repo
    else:
        gh("repo", "fork", repo, "--clone=false")
        for _ in range(10):  # forks take a moment to appear
            try:
                gh("api", f"repos/{fork}")
                break
            except RuntimeError:
                time.sleep(3)
        gh("api", "-X", "POST", f"repos/{fork}/merge-upstream", "-f", f"branch={branch}")

    tag = f"yuginath-model-{entry['model'][:12]}"
    try:
        gh("release", "view", tag, "--repo", fork)
    except RuntimeError:
        gh("release", "create", tag, str(model), "--repo", fork, "--title", f"YugiNath model {entry['model'][:12]}",
           "--notes", f"Community training contribution {entry['id']} (ledger entry {entry['n']}).")
    entry["model_url"] = f"https://github.com/{fork}/releases/download/{tag}/{model.name}"

    # Append to the ledger as the main repo has it right now, through the API, so
    # the contributor's own checkout is left alone.
    current = gh("api", f"repos/{repo}/contents/{LEDGER.as_posix()}?ref={branch}")
    text = base64.b64decode(json.loads(current)["content"]).decode()
    entries = parse_ledger(text)
    if entries and entries[-1]["model"] != entry["base_model"]:
        raise SystemExit("someone else's training was merged while you trained; run contribute again")
    new_text = text if text.endswith("\n") or not text else text + "\n"
    new_text += json.dumps(entry, separators=(",", ":")) + "\n"
    errors = validate(parse_ledger(new_text), base_count=len(entries))
    if errors:
        raise SystemExit("the entry doesn't pass the ledger rules:\n  " + "\n  ".join(errors))

    head = f"contribution/{entry['id']}"
    sha = json.loads(gh("api", f"repos/{fork}/git/ref/heads/{branch}"))["object"]["sha"]
    gh("api", "-X", "POST", f"repos/{fork}/git/refs", "-f", f"ref=refs/heads/{head}", "-f", f"sha={sha}")
    on_fork = json.loads(gh("api", f"repos/{fork}/contents/{LEDGER.as_posix()}?ref={head}"))
    gh("api", "-X", "PUT", f"repos/{fork}/contents/{LEDGER.as_posix()}",
       "-f", f"message=Community training {entry['id']} by {entry['contributor']}",
       "-f", f"content={base64.b64encode(new_text.encode()).decode()}",
       "-f", f"branch={head}", "-f", f"sha={on_fork['sha']}")
    if entry.get("kind") == "nexus":
        what = (f"- learned from {len(entry['games'])} Dueling Nexus games "
                f"({entry['record']['won']} won, {entry['record']['lost']} lost), {entry['timesteps']:,} decisions\n")
    else:
        what = f"- {entry['iterations']} PPO updates, {entry['timesteps']:,} steps, seed {entry['seed']}\n"
    body = (
        f"Community training contribution **{entry['id']}**\n\n"
        f"- trained by: {entry['contributor']}\n"
        f"- started from model `{entry['base_model'][:12]}`, made `{entry['model'][:12]}`\n"
        + what +
        f"- won **{entry['eval']['win_rate']:.1%}** of {entry['eval']['games']} games against the model it started from\n"
        f"- model: {entry['model_url']}\n\n"
        "The ledger check confirms this problem was never trained before.\n"
    )
    head_ref = head if fork == repo else f"{fork.split('/')[0]}:{head}"
    url = gh("pr", "create", "--repo", repo, "--base", branch, "--head", head_ref,
             "--title", f"Community training {entry['id']} ({entry['eval']['win_rate']:.0%} vs previous)",
             "--body", body).strip()
    print(f"[community] pull request: {url}")
    return 0


def genesis(cfg: dict, a, repo: str) -> int:
    from yuginath.deck import read_ydk

    if read_ledger(LEDGER):
        raise SystemExit(f"{LEDGER} already has entries; genesis only starts an empty ledger")
    t = cfg["train"]
    deck = read_ydk(cfg["run"]["champion"])
    problem = problem_for(a.seed, t)
    sha = sha256_file(a.checkpoint)
    if not looks_like_flax_model(a.checkpoint):
        raise SystemExit(f"{a.checkpoint} doesn't look like a .flax_model file")
    batch = int(t["local_num_envs"]) * int(t["num_steps"]) * int(t["num_actor_threads"]) * len(t["actor_device_ids"])
    entry = {
        "n": 1,
        "id": problem_id(deck.fingerprint(), a.seed),
        "contributor": a.name,
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "deck": deck.fingerprint(),
        "seed": a.seed,
        "seed_ranges": [list(r) for r in problem.ranges],
        "base_model": a.from_model,
        "model": sha,
        "model_url": mirror_url(repo, sha),
        "model_bytes": Path(a.checkpoint).stat().st_size,
        "iterations": a.iterations,
        "timesteps": a.iterations * batch,
        "settings": {k: t[k] for k in ("local_num_envs", "num_actor_threads", "num_steps", "num_minibatches",
                                        "learning_rate", "eval_episodes") if k in t}
                    | {"actor_devices": len(t["actor_device_ids"])},
        "eval": {},
    }
    errors = validate([entry])
    if errors:
        raise SystemExit("\n".join(errors))
    if a.upload:
        try:
            gh("release", "view", MIRROR_TAG, "--repo", repo)
        except RuntimeError:
            gh("release", "create", MIRROR_TAG, "--repo", repo, "--title", "Community models",
               "--notes", "Every model accepted into community/ledger.jsonl, named by its sha256.")
        named = Path(cfg["run"]["runs_dir"]) / "community" / "models" / f"{sha}.flax_model"
        named.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(a.checkpoint, named)
        gh("release", "upload", MIRROR_TAG, str(named), "--repo", repo, "--clobber")
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, separators=(",", ":")) + "\n")
    print(f"wrote genesis entry {entry['id']} (model {sha[:12]}) to {LEDGER}; commit and push it")
    return 0


# ---------------------------------------------------------------- CLI

def add_parser(sub) -> None:
    c = sub.add_parser("community", help="train the shared model; never the same problem twice")
    cs = c.add_subparsers(dest="community_cmd", required=True)
    k = cs.add_parser("contribute", help="train the latest community model on a fresh problem")
    k.add_argument("--iterations", type=int, help="PPO updates (default: train.iterations from the config)")
    k.add_argument("--eval-games", type=int, default=256, help="games against the starting model")
    k.add_argument("--submit", action="store_true", help="upload the model and open the pull request (needs gh)")
    k.add_argument("--name", help="name to credit in the ledger (default: your GitHub login)")
    k.add_argument("--repo", help=f"main repository (default: {DEFAULT_REPO})")
    ch = cs.add_parser("check", help="validate the ledger (what CI runs)")
    ch.add_argument("ledger", nargs="?", default=str(LEDGER))
    ch.add_argument("--base", help="the target branch's ledger: its lines must stay unchanged")
    ch.add_argument("--download", action="store_true", help="download new models and check their sha256")
    ch.add_argument("--repo", help=f"main repository (default: {DEFAULT_REPO})")
    la = cs.add_parser("latest", help="download the current community model and print its path")
    la.add_argument("--repo", help=f"main repository (default: {DEFAULT_REPO})")
    cs.add_parser("used", help="list every problem already trained")
    g = cs.add_parser("genesis", help="maintainer: start an empty ledger from a checkpoint you trained")
    g.add_argument("checkpoint")
    g.add_argument("--seed", type=int, required=True, help="the --seed that training run used")
    g.add_argument("--iterations", type=int, required=True, help="PPO updates that run made")
    g.add_argument("--name", required=True, help="who trained it")
    g.add_argument("--from-model", help="sha256 or name of the checkpoint it started from, if any")
    g.add_argument("--upload", action="store_true", help=f"upload it to the '{MIRROR_TAG}' release (needs gh)")
    g.add_argument("--repo", help=f"main repository (default: {DEFAULT_REPO})")


def main(cfg: dict, a) -> int:
    repo = getattr(a, "repo", None) or cfg["community"]["repo"]
    if a.community_cmd == "contribute":
        return contribute(cfg, a)
    if a.community_cmd == "check":
        entries = read_ledger(a.ledger)
        base = read_ledger(a.base) if a.base else []
        errors = []
        if entries[: len(base)] != base:
            errors.append("existing ledger lines were changed or removed; the ledger is append-only")
        new = entries[len(base):]
        if a.base and len(new) > 1:
            errors.append("add one contribution per pull request")
        errors += validate(entries, base_count=len(base))
        if a.download and not errors:
            cache = Path(cfg["run"]["runs_dir"]) / "community" / "models"
            for e in new:
                try:
                    p = fetch_model(e, repo, cache)
                    if p.stat().st_size != e["model_bytes"]:
                        errors.append(f"entry {e['n']}: model_bytes doesn't match the file")
                except RuntimeError as ex:
                    errors.append(f"entry {e['n']}: {ex}")
        for e in new if a.base else []:
            print(f"new: #{e.get('n')} {e.get('id')} by {e.get('contributor')} "
                  f"({e.get('eval', {}).get('win_rate', 0):.1%} vs previous model)")
        if errors:
            print("ledger check FAILED:\n  " + "\n  ".join(errors))
            return 1
        print(f"ledger OK: {len(entries)} contributions, no problem trained twice")
        return 0
    if a.community_cmd == "latest":
        entries = fetch_ledger(repo, cfg["community"].get("branch") or None, LEDGER)
        if not entries:
            raise SystemExit("the ledger is empty")
        print(fetch_model(entries[-1], repo, Path(cfg["run"]["runs_dir"]) / "community" / "models"))
        return 0
    if a.community_cmd == "genesis":
        return genesis(cfg, a, repo)
    if a.community_cmd == "used":
        for e in read_ledger(LEDGER):
            ranges = ", ".join(f"{lo}-{hi - 1}" for lo, hi in e["seed_ranges"])
            print(f"#{e['n']:<4} {e['id']}  deck {e['deck']}  seed {e['seed']:<11} games {ranges}  by {e['contributor']}")
        return 0
    return 2
