"""Tests for FPP_DRQN: DRQN with learnable stored recurrent states."""

from dataclasses import replace
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from ml_instrumentation.Collector import Collector
from ml_instrumentation.Sampler import Ignore

from algorithms.nn.FPP_DRQN import FPP_DRQN
from experiment import ExperimentModel
from problems.registry import getProblem

GRU_EXP = "experiments/E144-patch-offsets/foragax-sweep/ForagaxBig-v5/9/DRQN_LN_HINT.json"
RTU_EXP = "experiments/E145-buffer-size/foragax-sweep/ForagaxBig-v5/9/DRQN-RTU-BPTT_T8_LN_HINT_B100K.json"

# Each filled agent's observation sampler, for tests that step it further.
_OBS: dict = {}


def _filled_agent(exp_path, freeze_steps=0, steps=300, **overrides) -> FPP_DRQN:
    exp = ExperimentModel.load(exp_path)
    exp.agent = "FPP_DRQN"
    problem = getProblem(exp.problem)(exp, 0, Collector(config={}, default=Ignore()))
    # freeze_steps=0 means no updates while filling, so every stored state
    # comes from the parameters the loss sees.
    problem.params["freeze_steps"] = freeze_steps
    problem.params["burn_in_steps"] = 0
    problem.params["buffer_size"] = 1000
    problem.params["sequence_length"] = 8
    problem.params["batch"] = 4
    problem.params.update(overrides)
    agent = cast(FPP_DRQN, problem.getAgent())
    assert isinstance(agent, FPP_DRQN)

    shapes = cast(dict, problem.observations)
    image_shape, hint_shape = shapes["image"], shapes["hint"]
    rng = np.random.default_rng(0)

    def obs():
        return {
            "image": jnp.asarray(rng.random(image_shape), jnp.float32),
            "hint": jnp.asarray(rng.random(hint_shape), jnp.float32),
        }

    _OBS[id(agent)] = obs
    agent.start(obs())
    for _ in range(steps):
        agent.step(jnp.float32(rng.random()), obs(), {})
    return agent


def _drift(params, scale=0.1):
    leaves, treedef = jax.tree.flatten(params)
    keys = jax.random.split(jax.random.key(2), len(leaves))
    return jax.tree.unflatten(
        treedef,
        [x + scale * jax.random.normal(k, x.shape) for x, k in zip(leaves, keys, strict=True)],
    )


def _grads(agent: FPP_DRQN, params, batch):
    carry = batch["carry"]
    return jax.grad(agent._fpp_loss, argnums=(1, 2), has_aux=True)(
        params, carry[:, 0], carry[:, -1], agent.state.target_params, batch, 1.0
    )


@pytest.mark.parametrize("exp_path", [GRU_EXP, RTU_EXP])
def test_stored_states_are_a_fixed_point_of_the_params_that_made_them(exp_path):
    agent = _filled_agent(exp_path)
    batch = agent.buffer.sample(agent.state.buffer_state, jax.random.key(1)).experience
    (_, g_end), metrics = _grads(agent, agent.state.params, batch)
    assert float(metrics["fpp_gap"]) == pytest.approx(0.0, abs=1e-5)
    np.testing.assert_allclose(np.asarray(g_end), 0.0, atol=1e-5)


@pytest.mark.parametrize("exp_path", [GRU_EXP, RTU_EXP])
def test_states_get_gradient_once_params_drift(exp_path):
    agent = _filled_agent(exp_path)
    batch = agent.buffer.sample(agent.state.buffer_state, jax.random.key(1)).experience
    (g_start, g_end), metrics = _grads(agent, _drift(agent.state.params), batch)
    assert float(metrics["fpp_gap"]) > 1e-3
    assert float(jnp.abs(g_start).sum()) > 0
    assert float(jnp.abs(g_end).sum()) > 0


def test_update_writes_the_learned_states_back_to_the_sampled_slots():
    # lambda = state lr = 1 makes the end state's step land exactly on s_hat.
    agent = _filled_agent(RTU_EXP, fpp_lambda=1.0, fpp_state_lr=1.0)
    state = agent.state
    state = replace(state, params=_drift(state.params))

    before = np.asarray(state.buffer_state.experience["carry"][0])
    # The same sample _update will draw.
    _, sample_key = jax.random.split(state.key)
    sample = agent.buffer.sample(state.buffer_state, sample_key)
    batch = sample.experience
    carry = batch["carry"]
    (g_start, _), _ = _grads(agent, state.params, batch)
    states = agent.phi(
        state.params,
        batch["x"][:, :-1],
        scalars=batch["scalars"][:, :-1],
        carry=carry[:, :-1],
        reset=batch["reset"][:, :-1],
        is_target=False,
    )[1]
    s_hat = np.asarray(states[:, -1])

    # The update records its state steps; they reach the buffer afterwards.
    new_state, metrics = agent._update(state)
    np.testing.assert_array_equal(
        np.asarray(new_state.buffer_state.experience["carry"][0]), before
    )
    new_state = agent._apply_pending_states(new_state)
    after = np.asarray(new_state.buffer_state.experience["carry"][0])

    max_length = before.shape[0]
    window = agent.n_step + agent.sequence_length
    t_start = np.asarray(sample.indices) % max_length
    t_end = (t_start + window - 1) % max_length
    np.testing.assert_allclose(before[t_start], np.asarray(carry[:, 0]))
    np.testing.assert_allclose(before[t_end], np.asarray(carry[:, -1]))

    touched = np.concatenate([t_start, t_end])
    assert len(set(touched.tolist())) == len(touched), "pick a key with distinct slots"

    # End states land on the unroll's prediction; start states take their step.
    B = len(t_start)
    np.testing.assert_allclose(after[t_end], s_hat, atol=1e-5)
    np.testing.assert_allclose(
        after[t_start], before[t_start] - B * np.asarray(g_start), atol=1e-5
    )
    assert float(np.abs(after[t_start] - before[t_start]).sum()) > 0

    # Nothing else in the buffer moves.
    untouched = np.setdiff1d(np.arange(max_length), touched)
    np.testing.assert_array_equal(after[untouched], before[untouched])
    for k, v in state.buffer_state.experience.items():
        if k != "carry":
            np.testing.assert_array_equal(
                np.asarray(new_state.buffer_state.experience[k]), np.asarray(v)
            )
    assert float(metrics["fpp_state_change"]) > 0


def test_duplicate_slots_accumulate_their_steps():
    agent = _filled_agent(RTU_EXP)
    buffer_state = agent.state.buffer_state
    before = np.asarray(buffer_state.experience["carry"][0])
    H = before.shape[-1]
    window = agent.n_step + agent.sequence_length
    # Window 0 ends where window 1 starts, and window 2 repeats window 0.
    t_start = jnp.array([10, 10 + window - 1, 10])
    t_end = t_start + window - 1
    d_start = jnp.ones((3, H)) * jnp.array([1.0, 10.0, 100.0])[:, None]
    d_end = jnp.ones((3, H)) * jnp.array([1000.0, 0.0, 0.0])[:, None]
    after = np.asarray(
        agent._write_back_states(buffer_state, t_start, t_end, d_start, d_end).experience["carry"][0]
    )
    np.testing.assert_allclose(after[10] - before[10], 101.0)
    np.testing.assert_allclose(after[10 + window - 1] - before[10 + window - 1], 1010.0)


def test_burn_in_is_rejected():
    with pytest.raises(ValueError, match="burn-in"):
        _filled_agent(GRU_EXP, steps=0, burn_in_steps=4)


@pytest.mark.parametrize("exp_path", [GRU_EXP, RTU_EXP])
def test_training_runs_and_stays_finite(exp_path):
    agent = _filled_agent(exp_path, freeze_steps=10**9, steps=200, buffer_size=64)
    assert int(agent.state.updates) > 0
    metrics = cast(Any, agent.state.metrics)
    assert np.isfinite(float(metrics.loss))
    assert np.isfinite(float(metrics.fpp_gap))
    assert np.all(np.isfinite(np.asarray(agent.state.buffer_state.experience["carry"])))
    assert float(metrics.fpp_state_change) > 0


def test_the_next_step_writes_pending_state_steps_before_adding_its_transition():
    agent = _filled_agent(RTU_EXP)
    state = agent.state
    B, H = state.fpp_d_start.shape
    state = replace(
        state,
        fpp_t_start=jnp.full(B, 5, jnp.int32),
        fpp_t_end=jnp.full(B, 9, jnp.int32),
        fpp_d_start=jnp.ones((B, H)),
        fpp_d_end=2 * jnp.ones((B, H)),
    )
    before = np.asarray(state.buffer_state.experience["carry"][0])
    new_state, _ = agent._step_without_update(state, jnp.float32(0.0), _OBS[id(agent)](), {})
    after = np.asarray(new_state.buffer_state.experience["carry"][0])

    np.testing.assert_allclose(after[5] - before[5], B * 1.0, rtol=1e-5)
    np.testing.assert_allclose(after[9] - before[9], B * 2.0, rtol=1e-5)
    assert float(jnp.abs(new_state.fpp_d_start).sum()) == 0
    assert float(jnp.abs(new_state.fpp_d_end).sum()) == 0
