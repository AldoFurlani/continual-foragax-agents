"""Tests for DRQN with RTUs trained by T-BPTT (ForagerBPTTRTUNetReLU)."""

from typing import cast

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ml_instrumentation.Collector import Collector
from ml_instrumentation.Sampler import Ignore

from algorithms.nn.DRQN import DRQN
from algorithms.nn.rtus.linear_rtus import LinearRTUs, RealTimeLinearRTUs
from experiment import ExperimentModel
from problems.registry import getProblem
from representations.networks import BPTTRTU

SWEEP = "experiments/E145-buffer-size/foragax-sweep/ForagaxBig-v5/9"
EXP = f"{SWEEP}/DRQN-RTU-BPTT_T8_LN_HINT_B100K.json"


def _filled_agent(burn_in_steps, exp_path=EXP) -> DRQN:
    exp = ExperimentModel.load(exp_path)
    problem = getProblem(exp.problem)(exp, 0, Collector(config={}, default=Ignore()))
    # No updates, so every stored state comes from the parameters the loss sees.
    problem.params["freeze_steps"] = 0
    problem.params["burn_in_steps"] = burn_in_steps
    problem.params["buffer_size"] = 1000
    agent = cast(DRQN, problem.getAgent())

    shapes = cast(dict, problem.observations)
    image_shape, hint_shape = shapes["image"], shapes["hint"]
    rng = np.random.default_rng(0)

    def obs():
        return {
            "image": jnp.asarray(rng.random(image_shape), jnp.float32),
            "hint": jnp.asarray(rng.random(hint_shape), jnp.float32),
        }

    agent.start(obs())
    for _ in range(300):
        agent.step(jnp.float32(rng.random()), obs(), {})
    return agent


def _loss_metrics(agent: DRQN, params):
    batch = agent.buffer.sample(agent.state.buffer_state, jax.random.key(1))
    return agent._loss(params, agent.state.target_params, batch.experience, batch.probabilities)[1]


@pytest.mark.parametrize("burn_in_steps", [0, 16])
def test_replay_unroll_reproduces_the_states_stored_while_acting(burn_in_steps):
    # delta_q compares Q from the replay unroll with Q from each step's stored
    # state. With unchanged parameters they agree only if unrolling T steps in
    # one call is the same recurrence as acting one step at a time.
    agent = _filled_agent(burn_in_steps)
    metrics = _loss_metrics(agent, agent.state.params)
    assert float(metrics["delta_q_first"]) == pytest.approx(0.0, abs=1e-5)
    assert float(metrics["delta_q_last"]) == pytest.approx(0.0, abs=1e-5)


def test_stored_state_is_the_two_rtu_components_and_no_traces():
    agent = _filled_agent(16)
    d_hidden = agent.rep_params["d_hidden"]
    carry = agent.state.buffer_state.experience["carry"]
    assert carry.shape[-1] == 2 * d_hidden
    assert carry.ndim == 3  # [add batch, time, state]: one array, not a trace tuple


def _unroll(d_hidden=5, features=3, steps=6, batch=2):
    def forward(x, reset, carry, is_target):
        return BPTTRTU(d_hidden, name="rtu")(x, reset, carry, is_target=is_target)

    net = hk.without_apply_rng(hk.transform(forward))
    x = jax.random.normal(jax.random.key(0), (batch, steps, features))
    reset = jnp.zeros((batch, steps), dtype=bool)
    carry = jax.random.normal(jax.random.key(1), (batch, steps, 2 * d_hidden))
    params = net.init(jax.random.key(2), x, reset, carry, False)
    return net, params, x, reset, carry


def test_unroll_starts_from_the_first_carry_and_ignores_the_rest():
    net, params, x, reset, carry = _unroll()
    out, states, _ = net.apply(params, x, reset, carry, False)
    other = carry.at[:, 1:].set(0.0)
    out_other, _, _ = net.apply(params, x, reset, other, False)
    np.testing.assert_allclose(out, out_other, atol=1e-6)
    # ...and equals stepping one transition at a time from that carry.
    state = carry[:, 0]
    for t in range(x.shape[1]):
        step_out, step_states, _ = net.apply(params, x[:, t : t + 1], reset[:, :1], state, False)
        state = step_states[:, -1]
        np.testing.assert_allclose(step_out[:, 0], out[:, t], atol=1e-5)
    np.testing.assert_allclose(state, states[:, -1], atol=1e-5)


def test_reset_restarts_online_calls_from_zero_and_target_calls_from_the_carry():
    net, params, x, reset, carry = _unroll()
    t = 3
    reset = reset.at[:, t].set(True)

    out, _, _ = net.apply(params, x, reset, carry, False)
    fresh, _, _ = net.apply(params, x[:, t:], reset[:, t:] & False, jnp.zeros_like(carry[:, t:]), False)
    np.testing.assert_allclose(out[:, t:], fresh, atol=1e-6)

    out_target, _, _ = net.apply(params, x, reset, carry, True)
    from_carry, _, _ = net.apply(params, x[:, t:], reset[:, t:] & False, carry[:, t:], True)
    np.testing.assert_allclose(out_target[:, t:], from_carry, atol=1e-6)


def test_gradient_reaches_inputs_from_earlier_steps():
    net, params, x, reset, carry = _unroll()

    def last_output(x):
        return jnp.sum(net.apply(params, x, reset, carry, False)[0][:, -1])

    grad = jax.grad(last_output)(x)
    assert float(jnp.abs(grad[:, 0]).max()) > 1e-6


def test_bptt_gradient_matches_the_real_time_rtu_with_fresh_traces():
    # The recurrence is shared with the real-time RTU. From a zero state, with
    # traces accumulated under the same parameters, RTRL's gradient for the
    # RTU's own parameters is exact, so backprop through the unroll must give
    # the same numbers. (What differs in DRQN is that replayed traces are stale.)
    d_hidden, features, steps, batch = 4, 3, 7, 2
    xs = jax.random.normal(jax.random.key(0), (steps, batch, features))
    target = jax.random.normal(jax.random.key(1), (batch, 2 * d_hidden))
    zeros = jnp.zeros((batch, d_hidden))

    bptt_cell = LinearRTUs(d_hidden, params_type="exp_exp")
    params = bptt_cell.init(jax.random.key(2), (zeros, zeros), xs[0])

    def bptt_loss(params):
        h = (zeros, zeros)
        for x_t in xs:
            h, _ = bptt_cell.apply(params, h, x_t)
        return jnp.sum(jnp.concatenate(h, axis=-1) * target)

    rt_cell = RealTimeLinearRTUs(d_hidden, params_type="exp_exp")
    traces = (zeros,) * 4 + (jnp.zeros((batch, features, d_hidden)),) * 4
    rt_params = rt_cell.init(jax.random.key(3), ((zeros, zeros), traces), xs[0])
    # Same weights under the real-time cell's nesting.
    (inner,) = rt_params["params"].keys()
    rt_params = {"params": {inner: params["params"]}}

    carry = ((zeros, zeros), traces)
    for x_t in xs[:-1]:
        carry, _ = rt_cell.apply(rt_params, carry, x_t)

    def rt_loss(rt_params):
        _, (c1, c2) = cast(tuple, rt_cell.apply(rt_params, carry, xs[-1]))
        return jnp.sum(jnp.concatenate([c1, c2], axis=-1) * target)

    np.testing.assert_allclose(bptt_loss(params), rt_loss(rt_params), rtol=1e-5)
    bptt_grad = jax.grad(bptt_loss)(params)["params"]
    rt_grad = jax.grad(rt_loss)(rt_params)["params"][inner]
    for leaf_bptt, leaf_rt in zip(jax.tree.leaves(bptt_grad), jax.tree.leaves(rt_grad), strict=True):
        np.testing.assert_allclose(leaf_bptt, leaf_rt, rtol=1e-4, atol=1e-5)


def test_real_time_rtu_net_still_rejects_sequences():
    agent = _filled_agent(0, f"{SWEEP}/DRQN-RTU_LN_HINT_B100K.json")
    shapes = agent.state.buffer_state.experience
    x = jnp.zeros((1, 2, *shapes["x"].shape[2:]))
    with pytest.raises(AssertionError, match="one step per call"):
        agent.phi(agent.state.params, x)

