from dataclasses import dataclass

from jax.tree_util import register_static

import jax
import jax.numpy as jnp

from rtu_ppo import create_minibaches, create_seq_minibatches


@register_static
@dataclass(frozen=True)
class Config:
    agent_type: str = "RealTimeActorCriticConv-paired"
    rollout_steps: int = 128
    num_mini_batch: int = 8
    seq_len: int = 2
    rtrl_group_size: int = 2


def test_rtrl_pairs_match_bptt_and_retain_each_steps_traces():
    cfg = Config()
    steps = jnp.arange(cfg.rollout_steps)
    carry = (steps[:, None, None], (steps + 1000)[:, None, None, None])
    batch = (steps, steps + 1, steps + 2)
    key = jax.random.PRNGKey(21)
    (seq, _), _ = create_seq_minibatches(cfg, carry, batch, key)
    (paired, (states, traces)), _ = create_minibaches(cfg, carry, batch, key, None)
    for a, b in zip(seq, paired, strict=True):
        assert jnp.array_equal(a.swapaxes(1, 2).reshape(8, 16), b)
    assert jnp.array_equal(states[..., 0], paired[0])
    assert jnp.array_equal(traces[..., 0, 0], paired[0] + 1000)
