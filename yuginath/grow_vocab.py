"""Move a checkpoint onto a bigger card table, keeping everything it learned.

ygo-agent's model looks cards up in an embedding table (999 cards by default).
This builds a model with a bigger table (train.num_embeddings) and copies every
weight across: all layers unchanged, and each known card's embedding into its
row in the new list. Cards new to the model start from the average embedding
of the cards it knows, so they read as "some card" rather than noise.

Runs with ygo-agent's Python:

    external/venv/bin/python -m yuginath.grow_vocab OLD.flax_model OLD_LIST NEW_LIST NEW_SIZE OUT.flax_model
"""

from __future__ import annotations

import sys

import flax
import jax
import jax.numpy as jnp
import numpy as np
from flax.traverse_util import flatten_dict, unflatten_dict
from ygoai.rl.jax.agent import RNNAgent
from ygoinf.features import init_rstate, sample_input


def agent(n):
    return RNNAgent(num_layers=2, rnn_channels=512, use_history=True, rnn_type="lstm", num_channels=128,
                    film=True, noam=True, version=2, embedding_shape=n)


def init(n):
    sample = jax.tree.map(lambda x: jnp.array([x]), sample_input())
    return agent(n).init(jax.random.PRNGKey(0), sample, init_rstate())


def codes(path):
    return [int(line.split()[0]) for line in open(path) if line.strip()]


def main(old_ckpt, old_list, new_list, new_size, out):
    new_size = int(new_size)
    old_params = init(None)
    with open(old_ckpt, "rb") as f:
        old_params = flax.serialization.from_bytes(old_params, f.read())
    new_params = init(new_size)
    old_flat, new_flat = flatten_dict(old_params), flatten_dict(new_params)
    old_codes, new_codes = codes(old_list), codes(new_list)
    old_row = {c: i + 1 for i, c in enumerate(old_codes)}  # row 0 is "unknown card"
    copied = 0
    for key, new_val in new_flat.items():
        old_val = old_flat[key]
        if old_val.shape == new_val.shape:
            new_flat[key] = old_val
            copied += 1
            continue
        # The card embedding table: same width, more rows.
        old_np, table = np.asarray(old_val), np.asarray(new_val).copy()
        known = [old_row[c] for c in old_codes]
        table[:] = old_np[known].mean(axis=0)
        table[0] = old_np[0]
        moved = 0
        for i, c in enumerate(new_codes):
            if c in old_row:
                table[i + 1] = old_np[old_row[c]]
                moved += 1
        new_flat[key] = jnp.asarray(table)
        print(f"card table {'/'.join(map(str, key))}: {old_np.shape} -> {table.shape}, {moved} known cards kept")
    with open(out, "wb") as f:
        f.write(flax.serialization.to_bytes(unflatten_dict(new_flat)))
    print(f"copied {copied} other weight arrays unchanged; wrote {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
