"""The learned part of the GPIDE history encoder (Char & Schneider, 2023,
"PID-inspired inductive biases for deep RL in partially observable control
tasks"), for input traces computed outside the network (rtu_ppo.py, "Input
traces").

GPIDE projects each step's inputs linearly, accumulates the projections over
time (one "head" per way of accumulating: exponential smoothing at a fixed
rate, or a sum), and decodes the heads' concatenation. Smoothing and summing
are linear, so accumulating the projections equals projecting the accumulated
inputs: the accumulation can be done on the raw inputs, with no gradient
through time, and the projection learned here.

Differences from the paper: LayerNorm stands in for the batch normalisation
after each head (acting is one step at a time, so there is no batch), and there
are no attention heads (they lowered scores in the paper's own ablation).
"""

import flax.linen as nn
import jax.numpy as jnp
import numpy as np
from flax.linen.initializers import constant, orthogonal


def encode_traces(traces, heads, prefix, dim=32, out=64):
    """traces: (..., heads * features), one block of features per head.
    Returns the history encoding, (..., out), in (-1, 1). Call from inside a
    compact module; prefix ("actor" or "critic") names the parameters."""
    blocks = jnp.reshape(traces, (*traces.shape[:-1], heads, -1))
    projected = []
    for head in range(heads):
        v = nn.Dense(
            dim,
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
            name=f"{prefix}_trace_proj{head}",
        )(blocks[..., head, :])
        projected.append(nn.LayerNorm(name=f"{prefix}_trace_norm{head}")(v))
    z = nn.Dense(
        out,
        kernel_init=orthogonal(np.sqrt(2)),
        bias_init=constant(0.0),
        name=f"{prefix}_trace_decoder",
    )(jnp.concatenate(projected, axis=-1))
    return jnp.tanh(z)
