# pyright: reportAttributeAccessIssue=false, reportArgumentType=false
"""The auxiliary targets of rtu_ppo.py, checked against a plain-Python replay."""
import jax
import jax.numpy as jnp
import numpy as np

import rtu_ppo
from rtu_ppo import (
    AUX_DR_CLIP,
    AUX_DR_SCALE,
    AUX_HISTORY,
    AUX_LAGS,
    _aux_advance,
    _aux_dim,
    _aux_init,
    _aux_loss,
    _aux_target,
)

STEPS = {0: (0, 1), 1: (1, 0), 2: (0, -1), 3: (-1, 0)}  # DOWN, RIGHT, UP, LEFT


def replay(actions, rewards):
    """Targets at every step, as env_step builds them."""
    disp, history = _aux_init()
    last_action, last_reward = 0, 0.0
    dead_reckoning, past_actions = [], []
    for t, (action, reward) in enumerate(zip(actions, rewards, strict=True)):
        disp = _aux_advance(disp, t, last_action, last_reward)
        dead_reckoning.append(np.array(_aux_target("dead_reckoning", disp, history)))
        past_actions.append(np.array(_aux_target("past_actions", disp, history)))
        history = jnp.concatenate([jnp.array([action], dtype=jnp.int32), history[:-1]])
        last_action, last_reward = action, reward
    return np.array(dead_reckoning), np.array(past_actions)


def test_action_steps_match_foragax():
    from foragax.env import DIRECTIONS

    np.testing.assert_array_equal(np.array(rtu_ppo._ACTION_STEPS), np.array(DIRECTIONS))


def test_dead_reckoning_sums_moves_since_the_last_reward():
    rng = np.random.default_rng(0)
    actions = rng.integers(0, 4, 300)
    rewards = (rng.random(300) < 0.05).astype(float)
    dead_reckoning, _ = replay(actions, rewards)

    expected, total = [], np.zeros(2)
    for t in range(300):
        if t > 0:
            total = np.zeros(2) if rewards[t - 1] > 0 else total + STEPS[actions[t - 1]]
        expected.append(total * AUX_DR_SCALE)
    np.testing.assert_allclose(dead_reckoning, np.array(expected), atol=1e-6)
    assert (dead_reckoning[0] == 0).all()


def test_dead_reckoning_is_clipped():
    actions = np.ones(100, dtype=int)  # RIGHT, for ever
    dead_reckoning, _ = replay(actions, np.zeros(100))
    assert dead_reckoning[:, 0].max() == np.float32(AUX_DR_CLIP * AUX_DR_SCALE)
    assert (dead_reckoning[:, 1] == 0).all()


def test_past_actions_are_the_actions_k_steps_ago():
    actions = np.random.default_rng(1).integers(0, 4, 200)
    _, past_actions = replay(actions, np.zeros(200))
    assert past_actions.shape == (200, len(AUX_LAGS))
    for column, lag in enumerate(AUX_LAGS):
        np.testing.assert_array_equal(
            past_actions[AUX_HISTORY:, column], actions[AUX_HISTORY - lag : 200 - lag]
        )


def test_losses():
    assert _aux_dim("none") == 0
    assert _aux_dim("dead_reckoning") == 2
    assert _aux_dim("past_actions") == 4 * len(AUX_LAGS)
    target = jnp.array([[0.3, -0.2], [1.0, 0.0]])
    assert float(_aux_loss("dead_reckoning", target, target)) == 0.0
    assert float(_aux_loss("dead_reckoning", target + 0.5, target)) > 0.0

    labels = jnp.array([[0, 1, 2, 3, 0], [3, 3, 3, 3, 3]], dtype=jnp.float32)
    right = 50.0 * jax.nn.one_hot(labels.astype(jnp.int32), 4).reshape((2, -1))
    assert float(_aux_loss("past_actions", right, labels)) < 1e-6
    uniform = jnp.zeros((2, 4 * len(AUX_LAGS)))
    np.testing.assert_allclose(
        float(_aux_loss("past_actions", uniform, labels)), np.log(4), rtol=1e-5
    )
