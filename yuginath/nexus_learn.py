"""Learn from recorded Dueling Nexus games (PPO on the bot's own decisions).

Each game in runs/nexus/games/ holds every decision the model made, exactly as
it saw it, plus the result. This replays each game through the model step by
step (the LSTM memory carries over, as when it played), and nudges it towards
moves from games it won and away from moves in games it lost, with PPO's
clipped update so a handful of games can't drag it far.

Runs with ygo-agent's Python (JAX). `python -m yuginath nexus learn` calls it and
then decides whether to keep the result.

    external/venv/bin/python -m yuginath.nexus_learn BASE.flax_model OUT.flax_model GAME.npz [GAME.npz ...]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import flax  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402
from ygoinf.features import init_rstate, sample_input  # noqa: E402

# The model's card table size (train.num_embeddings). ygoinf hardcodes the old
# 999-card table, so build its agent with ours.
import ygoinf.jax_inf as _jax_inf  # noqa: E402
from ygoai.rl.jax.agent import RNNAgent as _RNNAgent  # noqa: E402

_NUM_EMBEDDINGS = int(os.environ.get("YUGINATH_NUM_EMBEDDINGS", "16384")) or None


def _create_agent():
    return _RNNAgent(num_layers=2, rnn_channels=512, use_history=True, rnn_type="lstm", num_channels=128,
                     film=True, noam=True, version=2, embedding_shape=_NUM_EMBEDDINGS)


_jax_inf.create_agent = _create_agent

OBS_KEYS = ("cards_", "global_", "actions_", "h_actions_")


def load_params(path: str):
    agent = _create_agent()
    sample = jax.tree.map(lambda x: jnp.array([x]), sample_input())
    params = agent.init(jax.random.PRNGKey(0), sample, init_rstate())
    with open(path, "rb") as f:
        return flax.serialization.from_bytes(params, f.read())


def load_game(path: str, gamma: float) -> dict:
    z = np.load(path)
    T = len(z["action"])
    outcome = float(z["outcome"])
    ret = outcome * gamma ** np.arange(T - 1, -1, -1, dtype=np.float32)
    return {
        "obs": {k: z[k] for k in OBS_KEYS},
        "action": z["action"].astype(np.int32),
        "old_logp": np.log(np.clip(z["prob"], 1e-8, 1.0)).astype(np.float32),
        "ret": ret.astype(np.float32),
        "adv": (ret - z["value"]).astype(np.float32),
        "T": T,
    }


def pad(game: dict, length: int) -> dict:
    """Pad to a fixed length by repeating the last step (masked out of the loss),
    so one compiled function serves every game of that size."""
    T = game["T"]
    idx = np.minimum(np.arange(length), T - 1)
    out = {"obs": {k: v[idx] for k, v in game["obs"].items()}}
    for k in ("action", "old_logp", "ret", "adv"):
        out[k] = game[k][idx]
    out["mask"] = (np.arange(length) < T).astype(np.float32)
    return out


def bucket(T: int) -> int:
    n = 32
    while n < T:
        n *= 2
    return n


def make_loss(clip: float, vf_coef: float, ent_coef: float):
    agent = _create_agent()

    def unroll(params, obs):
        def step(rstate, o):
            o1 = jax.tree.map(lambda x: x[None], o)
            rstate, logits, value = agent.apply(params, o1, rstate)[:3]
            return rstate, (logits[0], value.reshape(-1)[0])
        rstate0 = tuple(jnp.asarray(x) for x in init_rstate())
        _, (logits, values) = jax.lax.scan(step, rstate0, obs)
        return logits, values

    def loss_fn(params, b):
        logits, values = unroll(params, b["obs"])
        logp_all = jax.nn.log_softmax(logits)
        logp = jnp.take_along_axis(logp_all, b["action"][:, None], axis=1)[:, 0]
        ratio = jnp.exp(logp - b["old_logp"])
        adv = b["adv"]
        pg = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - clip, 1 + clip) * adv)
        vloss = 0.5 * (values - b["ret"]) ** 2
        ent = -jnp.sum(jnp.exp(logp_all) * logp_all, axis=-1)
        m = b["mask"]
        total = jnp.sum((pg + vf_coef * vloss - ent_coef * ent) * m) / jnp.sum(m)
        stats = {
            "pg": jnp.sum(pg * m) / jnp.sum(m),
            "v": jnp.sum(vloss * m) / jnp.sum(m),
            "ent": jnp.sum(ent * m) / jnp.sum(m),
            "kl": jnp.sum((b["old_logp"] - logp) * m) / jnp.sum(m),
        }
        return total, stats

    return jax.jit(jax.value_and_grad(loss_fn, has_aux=True))


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("base")
    p.add_argument("out")
    p.add_argument("games", nargs="+")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--max-kl", type=float, default=0.02, help="stop early once the policy moves this far")
    a = p.parse_args(argv)

    params = load_params(a.base)
    games = [load_game(g, a.gamma) for g in a.games]
    # Normalise advantages over all decisions, as PPO does per batch.
    allv = np.concatenate([g["adv"] for g in games])
    mu, sd = float(allv.mean()), float(allv.std()) + 1e-6
    for g in games:
        g["adv"] = (g["adv"] - mu) / sd if len(allv) > 1 else g["adv"]
    batches = [jax.tree.map(jnp.asarray, pad(g, bucket(g["T"]))) for g in games]

    grad_fn = make_loss(a.clip, 0.5, 0.01)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(a.lr))
    opt_state = opt.init(params)
    history = []
    for epoch in range(a.epochs):
        grads_sum, stats_sum = None, None
        for b in batches:
            (_, stats), grads = grad_fn(params, b)
            grads_sum = grads if grads_sum is None else jax.tree.map(jnp.add, grads_sum, grads)
            stats_sum = stats if stats_sum is None else jax.tree.map(jnp.add, stats_sum, stats)
        n = len(batches)
        stats = {k: float(v) / n for k, v in stats_sum.items()}
        history.append(stats)
        print(f"[learn] epoch {epoch + 1}: " + " ".join(f"{k}={v:.4f}" for k, v in stats.items()), flush=True)
        if epoch > 0 and stats["kl"] > a.max_kl:
            print("[learn] policy moved far enough; stopping early", flush=True)
            break
        grads = jax.tree.map(lambda g: g / n, grads_sum)
        updates, opt_state = opt.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)

    with open(a.out, "wb") as f:
        f.write(flax.serialization.to_bytes(params))
    print(json.dumps({"out": a.out, "games": len(games), "decisions": int(sum(g["T"] for g in games)),
                      "epochs": history}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
