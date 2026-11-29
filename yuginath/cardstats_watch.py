"""Background card-stats watcher: plays the current best model on spare CPU.

Started by `python -m yuginath cardstats watch` under `nice -n 19` with JAX on the
CPU, so it only uses cycles training leaves idle. Each batch plays the champion
against random training decks, notes which cards each side showed, and adds the
results to runs/cardstats/watch.json. Picks up a new best model between batches.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yuginath import cardstats  # noqa: E402
from yuginath.duel.ygoenv_runner import build_policy  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--decks", default="")
    p.add_argument("--champion", required=True)
    p.add_argument("--code-list", required=True)
    p.add_argument("--ygo-agent", required=True)
    p.add_argument("--num-embeddings", type=int, default=0)
    p.add_argument("--envs", type=int, default=8)
    a = p.parse_args()
    repo = Path.cwd()
    pointer = repo / "runs/nexus/current.txt"
    codes = cardstats.code_list(a.code_list)
    root = Path(a.ygo_agent).resolve()
    decks = {f.stem: str(f.resolve()) for f in Path(a.decks).glob("*.ydk")} if a.decks else {}
    decks["Champion"] = str(Path(a.champion).resolve())
    code_list = str(Path(a.code_list).resolve())
    os.chdir(root / "scripts")  # card scripts load from ./script
    import ygoenv
    from ygoai.rl.env import EnvPreprocess
    from ygoenv.ygopro import init_module

    init_module(str(root / "assets/locale/en/cards.cdb"), code_list, decks)
    model, policy = None, None
    while True:
        want = pointer.read_text().strip() if pointer.exists() else None
        if want != model:
            model = want
            job = {"checkpoint": model, "num_embeddings": a.num_embeddings or None}
            policy = None  # rebuilt below with the env's observation space
            print(f"[cardstats] watching games of {Path(model).name if model else 'random play'}", flush=True)
        n = a.envs
        envs = ygoenv.make(task_id="YGOPro-v1", env_type="gymnasium", num_envs=n, num_threads=2,
                           seed=random.randrange(2**31), player=-1, max_options=24, n_history_actions=32,
                           play_mode="self", async_reset=False, verbose=False, record=False,
                           deck1="Champion", deck2="random" if len(decks) > 1 else "Champion", oppo_info=False)
        envs.num_envs = n
        envs = EnvPreprocess(envs, skip_mask=True)
        if policy is None:
            policy = build_policy(job if model else {}, envs.observation_space, random.randrange(2**31))
        obs, infos = envs.reset()
        to_play = infos["to_play"]
        dones = np.zeros(n, dtype=np.bool_)
        done_env = np.zeros(n, dtype=np.bool_)
        seen = [[set(), set()] for _ in range(n)]  # per env, per seat
        state = policy.init_state(n)
        while not done_env.all():
            ids = obs["cards_"][:, :, 0].astype(np.int32) * 256 + obs["cards_"][:, :, 1]
            for i in range(n):
                if done_env[i]:
                    continue
                x = obs["cards_"][i]
                keep = (ids[i] > 0) & np.isin(x[:, 2], list(cardstats.SEEN_LOCATIONS))
                for cid, side in zip(ids[i][keep].tolist(), x[keep, 4].tolist()):
                    if 0 < cid <= len(codes):
                        seat = to_play[i] if side == 0 else 1 - to_play[i]
                        seen[i][seat].add(codes[cid - 1])
            main = to_play == 0
            state, actions = policy.act(state, obs, infos, main, dones)
            mover = to_play
            obs, rewards, term, trunc, infos = envs.step(actions)
            dones = term | trunc
            to_play = infos["to_play"]
            for i in np.nonzero(dones & ~done_env)[0]:
                done_env[i] = True
                r = float(rewards[i])
                if r == 0:
                    continue
                winner = mover[i] if r > 0 else 1 - mover[i]
                cardstats.record("watch", seen[i][winner], seen[i][1 - winner])
        os.chdir(repo)
        cardstats.write_html({"train": {"ygo_agent_dir": str(root)}})
        os.chdir(root / "scripts")
        time.sleep(1)


if __name__ == "__main__":
    sys.exit(main())
