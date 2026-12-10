# pyright: reportAttributeAccessIssue=false, reportArgumentType=false
"""Input traces in rtu_ppo.py: decaying averages of the agent's inputs."""
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np

from rtu_ppo import (
    TRACE_SUM_CLIP,
    TRACE_SUM_SCALE,
    _traces_advance,
    _traces_dim,
    _traces_init,
)

OBS_SHAPE = (5, 5, 3)
DECAYS = (0.5, 0.9, 1.0)


def config(inputs="action_reward", reset=False):
    return SimpleNamespace(trace_inputs=inputs, trace_decays=DECAYS, trace_reset=reset)


def run(cfg, steps):
    """steps: (obs, last action, last reward). Returns the last traces and encoding."""
    traces = _traces_init(cfg, OBS_SHAPE)
    encoded = jnp.zeros((0,))
    for obs, action, reward in steps:
        traces, encoded = _traces_advance(cfg, traces, obs, action, reward)
    return traces, encoded


def test_dims():
    obs = int(np.prod(OBS_SHAPE))
    assert _traces_dim(config(), OBS_SHAPE) == 3 * 5
    assert _traces_dim(config(reset=True), OBS_SHAPE) == 2 * 3 * 5
    assert _traces_dim(config("action_reward_obs"), OBS_SHAPE) == 3 * (5 + 2 * obs)
    _, encoded = run(config("action_reward_obs", True), [(jnp.zeros(OBS_SHAPE), 0, 0.0)])
    assert encoded.shape == (_traces_dim(config("action_reward_obs", True), OBS_SHAPE),)


def test_ema_is_the_decayed_average():
    actions = [1, 1, 3, 2, 1]
    traces, _ = run(config(), [(jnp.zeros(OBS_SHAPE), a, 0.0) for a in actions])
    for k, d in enumerate(DECAYS):
        want = np.zeros(4)
        for a in actions:
            want = d * want + (1 - d) * np.eye(4)[a]
        np.testing.assert_allclose(traces["ema"][k, :4], want, rtol=1e-5, atol=1e-6)
    # An average of one-hots stays in [0, 1]
    assert float(traces["ema"].max()) <= 1.0


def test_sum_counts_moves_since_the_last_reward():
    zero = jnp.zeros(OBS_SHAPE)
    steps = [(zero, 1, 0.0), (zero, 1, 0.0), (zero, 2, 1.0), (zero, 3, 0.0), (zero, 3, 0.0)]
    traces, _ = run(config(reset=True), steps)
    # decay 1.0: an exact count, restarted by the step that follows the reward
    np.testing.assert_allclose(
        traces["sum"][2, :4], TRACE_SUM_SCALE * np.array([0, 0, 0, 2.0]), atol=1e-6
    )
    # The averages are not reset
    assert float(traces["ema"][1, 1]) > 0
    # Clipped
    long = [(zero, 0, 0.0)] * 100
    traces, _ = run(config(reset=True), long)
    assert float(traces["sum"].max()) == TRACE_SUM_CLIP


def test_observation_and_its_difference():
    a, b = jnp.zeros(OBS_SHAPE), jnp.ones(OBS_SHAPE)
    traces, _ = run(config("action_reward_obs"), [(a, 0, 0.0), (b, 0, 0.0)])
    n = int(np.prod(OBS_SHAPE))
    # decay 0.5: obs trace = 0.5 * b, difference trace = 0.5 * (b - a)
    np.testing.assert_allclose(traces["ema"][0, 5 : 5 + n], 0.5)
    np.testing.assert_allclose(traces["ema"][0, 5 + n :], 0.5)
    np.testing.assert_allclose(traces["prev_obs"], 1.0)
