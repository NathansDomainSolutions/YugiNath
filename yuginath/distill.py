"""Distil look-ahead into the network (expert iteration).

Teacher files come from `battle.py --search --search-targets DIR` (yuginath/search_battle.py):
self-play games where every idle / battle / chain decision was searched, saved as the exact
observation, the LSTM state the network had there, and a one-hot of the move the search chose.
Because the state is stored, each decision is an independent example: no game replay needed.

Policy target (when the file has search scores, as yuginath/teacher.py writes): AlphaZero-style
soft target instead of a one-hot, built like Gumbel MuZero's "completed Q":
    target = softmax( log prior + q_scale * (q - v) )      over the legal moves
where q is each searched move's look-ahead score and unsearched moves get q = v (the network's own
value), so they keep their prior weight. A move the search found +0.1 better gets e^(0.1*q_scale)
times more weight. Older one-hot files fall back to the one-hot.
Value target: the search's score of the move it played (value_coef * MSE on the value head).
Loss = cross-entropy to the target + kl_coef * KL(base || new) + value term.

    external/venv/bin/python -m yuginath.distill BASE.flax_model OUT.flax_model DIR [DIR ...]

Prints one JSON line at the end: decisions, how often search disagreed with the network, and
how often the new network now plays the search's move.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import flax  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402

from yuginath.nexus_learn import _create_agent, load_params  # noqa: E402

OBS_KEYS = ("cards_", "global_", "actions_", "h_actions_")


def load_targets(dirs: list[str], max_files: int = 0) -> dict:
    files = sorted(f for d in dirs for f in glob.glob(os.path.join(d, "**", "game-*.npz"), recursive=True))
    if max_files:
        files = files[-max_files:]
    parts = []
    for f in files:
        try:
            z = np.load(f)
            part = {k: z[k] for k in (*OBS_KEYS, "carry_0", "carry_1", "targets")}
            T = len(part["targets"])
            if "q" in z.files:
                part.update(q=z["q"], prior=z["prior"], root_value=z["root_value"], has_q=np.ones(T, np.float32))
            else:
                part.update(q=np.full_like(part["targets"], np.nan), prior=part["targets"],
                            root_value=np.zeros(T, np.float32), has_q=np.zeros(T, np.float32))
            parts.append(part)
        except Exception as e:  # a worker killed mid-write leaves a broken file
            print(f"[distill] skipping {f}: {e}", file=sys.stderr)
    if not parts:
        return {}
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    # Drop any row with a non-finite number outside the intentional NaNs of unsearched moves.
    ok = np.ones(len(data["targets"]), bool)
    for k, v in data.items():
        if v.dtype.kind == "f":
            x = np.nan_to_num(v, nan=0.0) if k == "q" else v
            ok &= np.isfinite(x.reshape(len(x), -1)).all(1)
    if not ok.all():
        print(f"[distill] dropped {int((~ok).sum())} rows with non-finite values", file=sys.stderr)
        data = {k: v[ok] for k, v in data.items()}
    data["action"] = data.pop("targets").argmax(-1).astype(np.int32)
    data["files"] = len(parts)
    return data


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("base")
    p.add_argument("out")
    p.add_argument("dirs", nargs="+")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--kl-coef", type=float, default=1.0)
    p.add_argument("--q-scale", type=float, default=10.0, help="soft target sharpness on search scores")
    p.add_argument("--value-coef", type=float, default=0.5, help="weight of the value-head target (0: off)")
    p.add_argument("--max-files", type=int, default=0, help="use only the newest N games (0: all)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    data = load_targets(a.dirs, a.max_files)
    if not data or len(data["action"]) < a.batch:
        print(json.dumps({"out": None, "decisions": int(len(data.get("action", []))), "reason": "too few targets"}))
        return 2
    N = len(data["action"])
    agent = _create_agent()
    params = load_params(a.base)
    base_params = params

    def apply(params, b):
        obs = {k: b[k] for k in OBS_KEYS}
        out = agent.apply(params, obs, (b["carry_0"], b["carry_1"]))
        return out[1], out[2].reshape(-1)

    @jax.jit
    def base_logp(b):
        return jax.nn.log_softmax(apply(base_params, b)[0])

    def loss_fn(params, b):
        logits, value = apply(params, b)
        logp = jax.nn.log_softmax(logits)
        valid = b["base_logp"] > -1e8  # options the network can play here
        ce = -jnp.sum(jnp.where(valid, b["target"] * logp, 0.0), axis=-1)
        pb = jnp.exp(b["base_logp"])
        kl = jnp.sum(jnp.where(valid, pb * (b["base_logp"] - logp), 0.0), axis=-1)
        vt = b["value_target"]
        vl = jnp.where(b["has_q"] > 0, (value - vt) ** 2, 0.0)
        loss = jnp.mean(ce + a.kl_coef * kl) + a.value_coef * jnp.sum(vl) / jnp.maximum(jnp.sum(b["has_q"]), 1.0)
        return loss, {"ce": jnp.mean(ce), "kl": jnp.mean(kl),
                      "vloss": jnp.sum(vl) / jnp.maximum(jnp.sum(b["has_q"]), 1.0),
                      "match": jnp.mean(jnp.argmax(logits, -1) == b["action"])}

    # Skip (don't apply) any update whose gradients aren't finite.
    opt = optax.apply_if_finite(optax.chain(optax.clip_by_global_norm(1.0), optax.adam(a.lr)), 20)
    opt_state = opt.init(params)

    @jax.jit
    def step(params, opt_state, b):
        (_, stats), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, b)
        updates, opt_state = opt.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, stats

    def batch(idx):
        return {k: jnp.asarray(data[k][idx]) for k in (*OBS_KEYS, "carry_0", "carry_1", "action")}

    def build_targets():
        """Soft policy targets (completed Q) and value targets, in numpy."""
        valid = data["base_logp"] > -1e8
        onehot = np.eye(data["q"].shape[1], dtype=np.float32)[data["action"]]
        q, v = data["q"], data["root_value"][:, None]
        qc = np.where(np.isnan(q), v, q)
        prior = np.clip(np.exp(data["base_logp"]), 1e-8, 1.0)
        z = np.where(valid, np.log(prior) + a.q_scale * (qc - v), -np.inf)
        z = z - z.max(axis=1, keepdims=True)
        soft = np.where(valid, np.exp(z), 0.0)
        soft = soft / soft.sum(axis=1, keepdims=True)
        has = data["has_q"][:, None] > 0
        data["target"] = np.where(has, soft, onehot).astype(np.float32)
        played = np.take_along_axis(np.nan_to_num(q), data["action"][:, None], axis=1)[:, 0]
        data["value_target"] = np.clip(played, -1.0, 1.0).astype(np.float32)

    # Base policy on every target, once (also gives the disagreement rate).
    blp = []
    for s in range(0, N, a.batch):
        blp.append(np.asarray(base_logp(batch(np.arange(s, min(N, s + a.batch))))))
    data["base_logp"] = np.concatenate(blp)
    build_targets()
    base_match = float(np.mean(data["base_logp"].argmax(-1) == data["action"]))
    print(f"[distill] {int(data['has_q'].sum())} with search scores (soft + value targets)", flush=True)
    print(f"[distill] {N} searched decisions from {data['files']} games; "
          f"network already plays the search's move {base_match:.1%} of the time", flush=True)

    rng = np.random.default_rng(a.seed)
    # Hold out 5% of decisions to check the result on positions it didn't train on.
    perm = rng.permutation(N)
    n_hold = min(max(a.batch, N // 20), N // 2)
    hold, train_idx = perm[:n_hold], perm[n_hold:]

    @jax.jit
    def evaluate(params, b):
        logits, value = apply(params, b)
        lp = jax.nn.log_softmax(logits)
        valid = b["base_logp"] > -1e8
        return (jnp.argmax(logits, -1), jnp.sum(jnp.where(valid, jnp.exp(b["base_logp"]) * (b["base_logp"] - lp), 0.0), -1),
                jnp.all(jnp.isfinite(jnp.where(valid, logits, 0.0)), -1) & jnp.isfinite(value))

    def held_out(params):
        moves, kls, ok = [], [], []
        for s in range(0, len(hold) - a.batch + 1, a.batch):
            idx = hold[s:s + a.batch]
            b = batch(idx)
            b["base_logp"] = jnp.asarray(data["base_logp"][idx])
            m, k, f = (np.asarray(x) for x in evaluate(params, b))
            moves.append(m); kls.append(k); ok.append(f)
        moves, kls, ok = np.concatenate(moves), np.concatenate(kls), np.concatenate(ok)
        used = hold[:len(moves)]
        return {"finite": float(ok.mean()), "search_match": float(np.mean(moves == data["action"][used])),
                "base_match": float(np.mean(moves == data["base_logp"][used].argmax(-1))), "kl": float(np.mean(kls))}

    def finite(tree):
        return all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree.leaves(tree))

    before = held_out(params)
    print(f"[distill] held-out before: " + " ".join(f"{k}={v:.4f}" for k, v in before.items()), flush=True)
    history, good, stop = [], params, ""
    skipped = streak = 0
    for epoch in range(a.epochs):
        order = rng.permutation(train_idx)
        sums, n = {}, 0
        for s in range(0, len(order) - a.batch + 1, a.batch):  # fixed batch shape: one compile
            idx = order[s:s + a.batch]
            b = batch(idx)
            for k in ("base_logp", "target", "value_target", "has_q"):
                b[k] = jnp.asarray(data[k][idx])
            params, opt_state, stats = step(params, opt_state, b)
            stats = {k: float(v) for k, v in stats.items()}
            if not all(np.isfinite(v) for v in stats.values()):
                skipped += 1  # apply_if_finite already threw this update away
                streak += 1
                if streak >= 20:
                    stop = f"20 non-finite batches in a row at epoch {epoch + 1}: {stats}"
                    break
                continue
            streak = 0
            for k, v in stats.items():
                sums[k] = sums.get(k, 0.0) + v
            n += 1
        if stop:
            break
        if not finite(params):
            stop = f"non-finite weights after epoch {epoch + 1}"
            break
        stats = {k: v / max(n, 1) for k, v in sums.items()}
        stats["skipped"] = skipped
        h = held_out(params)
        stats.update({f"held_{k}": v for k, v in h.items()})
        history.append(stats)
        print(f"[distill] epoch {epoch + 1}: " + " ".join(f"{k}={v:.4f}" for k, v in stats.items()), flush=True)
        # Sanity: the network must stay sane on positions it never trained on.
        if h["finite"] < 1.0 or h["base_match"] < 0.6 or h["kl"] > 0.5:
            stop = f"held-out check failed after epoch {epoch + 1}: {h}"
            break
        good = params
    if stop:
        print(f"[distill] STOPPED: {stop}; keeping the last good weights", flush=True)
    if good is base_params:
        print(json.dumps({"out": None, "decisions": N, "games": data["files"], "base_match": round(base_match, 4),
                          "reason": stop or "no epoch finished"}), flush=True)
        return 3
    with open(a.out, "wb") as f:
        f.write(flax.serialization.to_bytes(good))
    print(json.dumps({"out": a.out, "decisions": N, "games": data["files"], "base_match": round(base_match, 4),
                      "held_before": before, "final": history[-1] if history else {}, "stopped": stop}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
