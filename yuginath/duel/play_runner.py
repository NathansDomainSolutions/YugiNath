"""One text duel, human against a checkpoint, in ygo-agent's ygoenv. Run by yuginath.play.

Usage: python play_runner.py job.json

The engine handles the human seat itself: it prints the options and reads a
number from stdin. This script only moves for the AI seat. Lines it wants the
player to see start with "@ ".
"""

import json
import os
import sys
from dataclasses import asdict
from pathlib import Path


def main(job_path):
    job = json.loads(Path(job_path).read_text())
    os.environ.setdefault("JAX_PLATFORMS", "cpu")  # one duel doesn't need the GPU

    import flax
    import jax
    import jax.numpy as jnp
    import numpy as np
    import ygoenv
    from ygoai.rl.env import EnvPreprocess
    from ygoai.rl.jax.agent import ModelArgs, RNNAgent
    from ygoenv.ygopro import init_module

    root = Path(job["ygo_agent_dir"])
    db = root / "assets" / "locale" / "en" / "cards.cdb"
    scripts_dir = root / "scripts"
    if not (scripts_dir / "script").is_dir():
        sys.exit(f"card scripts not found at {scripts_dir / 'script'}; run the setup script")
    os.chdir(scripts_dir)  # the engine reads card scripts from ./script/
    init_module(str(db), job["code_list_file"], {"champion": job["deck"]})

    ai_seat = job["ai_seat"]
    envs = ygoenv.make(
        task_id="YGOPro-v1",
        env_type="gymnasium",
        num_envs=1,
        num_threads=1,
        seed=job["seed"],
        player=ai_seat,
        max_options=24,
        n_history_actions=32,
        play_mode="human",
        verbose=True,
        async_reset=False,
        record=False,
        deck1="champion",
        deck2="champion",
        oppo_info=False,
    )
    envs.num_envs = 1
    envs = EnvPreprocess(envs, skip_mask=True)

    # Load and compile before reset(): if you go first, reset() already waits for you.
    print("@ Loading the model...", flush=True)
    agent = RNNAgent(**asdict(ModelArgs()), embedding_shape=job.get("num_embeddings"))
    sample = jax.tree.map(lambda x: jnp.array([x]), envs.observation_space.sample())
    params = jax.jit(agent.init)(jax.random.PRNGKey(0), sample, agent.init_rnn_state(1))
    with open(job["checkpoint"], "rb") as f:
        params = flax.serialization.from_bytes(params, f.read())

    @jax.jit
    def step(params, rstate, obs):
        rstate, logits = agent.apply(params, obs, rstate)[:2]
        return rstate, jax.nn.softmax(logits, -1)

    rstate = agent.init_rnn_state(1)
    step(params, rstate, {**sample, "mask_": None})  # the shape real turns have

    you = "first" if ai_seat == 1 else "second"
    print(f"@ Duel start. You go {you}. Type a number and press Enter; type quit to stop.", flush=True)
    obs, infos = envs.reset()
    done = False
    while not done:
        rstate, probs = step(params, rstate, obs)
        probs = np.asarray(probs)
        if not np.isfinite(probs).all():
            sys.exit("the model returned NaN; this checkpoint is broken")
        obs, _, terminated, truncated, infos = envs.step(probs.argmax(axis=1))
        done = bool(terminated[0] or truncated[0])
    print("@ Duel over.", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
