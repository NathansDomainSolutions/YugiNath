"""Train the policy head on recorded offline search decisions."""
import argparse
from dataclasses import asdict
from pathlib import Path

import flax.serialization
import jax
import jax.numpy as jnp
import numpy as np
import optax
from ygoai.rl.jax.agent import ModelArgs, RNNAgent


def train(base, target_dir, output, *, epochs, lr, embeddings, seed, batch_size):
    with open(base, "rb") as f:
        variables = flax.serialization.msgpack_restore(f.read())
    agent = RNNAgent(**asdict(ModelArgs()), embedding_shape=embeddings)
    # The encoder and LSTM stay frozen, so the stored pre-decision carries
    # still correspond to the student's recurrent state on the same history.
    params = variables["params"]
    actor_key, = (key for key in params if key.startswith(("Actor_", "FiLMActor_")))
    actor = params[actor_key]
    optimizer = optax.adam(lr)
    opt_state = optimizer.init(actor)
    variables = jax.device_put(variables)

    def loss(actor, frozen, obs, carries, target):
        params = {**frozen["params"], actor_key: actor}
        logits = agent.apply({**frozen, "params": params}, obs, carries)[1]
        log_probs = jax.nn.log_softmax(logits)
        return -jnp.mean(jnp.sum(target * jnp.where(target > 0, log_probs, 0), axis=-1))

    @jax.jit
    def update(actor, opt_state, frozen, obs, carries, target):
        value, grads = jax.value_and_grad(loss)(actor, frozen, obs, carries, target)
        updates, opt_state = optimizer.update(grads, opt_state, actor)
        return optax.apply_updates(actor, updates), opt_state, value

    batches = []
    for path in sorted(Path(target_dir).glob("game-*.npz")):
        with np.load(path) as data:
            batches.append({key: data[key] for key in data.files})
    if not batches:
        raise ValueError("No completed games with teacher targets")
    data = {key: np.concatenate([game[key] for game in batches]) for key in batches[0]}
    rng = np.random.default_rng(seed)
    count = len(data["targets"])
    for epoch in range(epochs):
        losses = []
        order = rng.permutation(count)
        for start in range(0, count, batch_size):
            indices = order[start:start + batch_size]
            obs = {key: data[key][indices] for key in ("cards_", "global_", "actions_", "h_actions_")}
            obs["mask_"] = None
            carry = tuple(data[key][indices] for key in ("carry_0", "carry_1"))
            actor, opt_state, value = update(actor, opt_state, variables, obs, carry, data["targets"][indices])
            losses.append(float(value))
        print(f"epoch={epoch + 1} targets={count} loss={np.mean(losses):.4f}", flush=True)
    params[actor_key] = jax.device_get(actor)
    with open(output, "xb") as f:
        f.write(flax.serialization.to_bytes({**variables, "params": params}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("target_dir")
    parser.add_argument("output")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--embeddings", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    train(**vars(args))


if __name__ == "__main__":
    main()
