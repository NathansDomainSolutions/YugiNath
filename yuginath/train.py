"""Player training between deck-search rounds.

"ygo-agent" runs ygo-agent's scripts/cleanba.py (self-play PPO with an LSTM,
JAX) on the champion deck, continuing from the previous checkpoint, and
returns the checkpoint it saved. "none" skips training and keeps whatever
checkpoint you already have (or plays random moves if there is none).
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path


# Size of ygo-agent's card embedding table (without --num-embeddings).
MAX_CARDS = 999


class NoTrainer:
    name = "none"

    def train(self, deck_path: Path, checkpoint: str | None, out_dir: Path, seed: int) -> str | None:
        return checkpoint


class YgoAgentTrainer:
    name = "ygo-agent"

    def __init__(self, s: dict):
        self.s = s
        self.root = Path(s["ygo_agent_dir"]).resolve()
        python = os.environ.get("YUGINATH_YGO_PYTHON") or s.get("python") or "python"
        # absolute(), not resolve(): resolving follows the venv symlink to the base interpreter.
        self.python = str(Path(python).absolute()) if os.sep in python else python

    def code_list(self) -> Path:
        path = Path(self.s["code_list_file"]).resolve()
        cards = sum(1 for line in path.read_text().splitlines() if line.strip())
        room = int(self.s.get("num_embeddings") or MAX_CARDS)
        if cards > room:
            raise ValueError(f"{path} lists {cards} cards; the model only has room for {room}")
        return path

    def deck_args(self, deck_path: Path, out_dir: Path) -> list[str]:
        """The training deck alone (self-play mirror), or against a pool of opponents.

        With train.opponent_decks (a folder of .ydk files), every training game is
        the champion against a random deck from that folder (itself included), in
        a random seat: the bot learns to beat many decks, not just its mirror.
        """
        pool = self.s.get("opponent_decks")
        if not pool:
            return ["--deck", str(deck_path.resolve())]
        decks = out_dir.resolve() / "decks"
        decks.mkdir(parents=True, exist_ok=True)
        for old in decks.glob("*.ydk"):
            old.unlink()
        for f in Path(pool).glob("*.ydk"):
            (decks / f.name).write_bytes(f.read_bytes())
        (decks / "Champion.ydk").write_bytes(Path(deck_path).read_bytes())
        return ["--deck", str(decks), "--deck1", "Champion", "--deck2", "random"]

    def command(self, deck_path: Path, checkpoint: str | None, out_dir: Path, seed: int) -> list[str]:
        s = self.s
        iters = int(s["iterations"])
        batch = int(s["local_num_envs"]) * int(s["num_steps"]) * int(s["num_actor_threads"]) * len(s["actor_device_ids"])
        cmd = [
            self.python, "-u", "cleanba.py",
            *self.deck_args(deck_path, out_dir),
            "--code-list-file", str(self.code_list()),
            *(["--num-embeddings", str(s["num_embeddings"])] if s.get("num_embeddings") else []),
            "--actor-device-ids", *map(str, s["actor_device_ids"]),
            "--learner-device-ids", *map(str, s["learner_device_ids"]),
            "--local-num-envs", str(s["local_num_envs"]),
            "--num-actor-threads", str(s["num_actor_threads"]),
            "--num-steps", str(s["num_steps"]),
            "--num-minibatches", str(s["num_minibatches"]),
            "--learning-rate", str(s["learning_rate"]),
            "--vloss-clip", "1.0",
            "--total-timesteps", str(iters * batch),
            # cleanba only saves when the update count is a multiple of save_interval,
            # so save (and evaluate against random play) exactly at the end.
            "--save-interval", str(iters),
            "--eval-interval", str(iters),
            "--local-eval-episodes", str(s["eval_episodes"]),
            "--seed", str(seed),
            "--tb-dir", "None",
            "--ckpt-dir", str(out_dir.resolve()),
        ]
        if checkpoint:
            cmd += ["--checkpoint", str(Path(checkpoint).resolve())]
        cmd += [str(a) for a in s.get("extra_args", [])]
        return cmd

    def train(self, deck_path: Path, checkpoint: str | None, out_dir: Path, seed: int) -> str | None:
        out_dir.mkdir(parents=True, exist_ok=True)
        before = set(out_dir.glob("*.flax_model"))
        env = dict(os.environ)
        # JAX grabs 75% of GPU memory up front by default; on a card the desktop
        # already uses, cuBLAS then fails with "No BLAS support for stream".
        env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        # Not .9: the second round ran out of memory building CUDA graphs. And no
        # CUDA graphs at all: that's what failed.
        env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", ".85")
        env.setdefault("XLA_FLAGS", "--xla_gpu_enable_command_buffer=")
        if self.s.get("xla_device"):
            env["JAX_PLATFORMS"] = self.s["xla_device"]
        cmd = self.command(deck_path, checkpoint, out_dir, seed)
        if os.environ.get("YUGINATH_TRAIN_CPUS"):  # grind leaves whole cores to look-ahead teachers
            cmd = ["taskset", "-c", os.environ["YUGINATH_TRAIN_CPUS"], *cmd]
        print(f"[train] {' '.join(cmd)}", flush=True)
        start = time.time()
        # cleanba hangs instead of exiting when the GPU runs out of memory; give
        # up after a generous time limit so a long run moves on.
        limit = int(self.s.get("timeout_s") or 0) or None
        try:
            proc = subprocess.run(cmd, cwd=self.root / "scripts", env=env, timeout=limit)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"cleanba.py took longer than {limit}s; stopped it") from None
        if proc.returncode != 0:
            raise RuntimeError(f"cleanba.py failed with exit code {proc.returncode}")
        new = sorted(set(out_dir.glob("*.flax_model")) - before, key=lambda p: p.stat().st_mtime)
        if not new:
            raise RuntimeError(f"training finished but saved no checkpoint in {out_dir}")
        print(f"[train] saved {new[-1].name} after {time.time() - start:.0f}s", flush=True)
        return str(new[-1])


def get_trainer(s: dict):
    if s["backend"] == "none":
        return NoTrainer()
    if s["backend"] == "ygo-agent":
        return YgoAgentTrainer(s)
    raise ValueError(f"unknown train backend {s['backend']!r} (use 'ygo-agent' or 'none')")
