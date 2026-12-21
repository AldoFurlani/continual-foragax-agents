# pyright: reportAttributeAccessIssue=false, reportArgumentType=false, reportReturnType=false, reportIndexIssue=false, reportCallIssue=false, reportAssignmentType=false
"""The Shell Game environment and the GRU agent of E154."""
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax.traverse_util import flatten_dict
from foragax.env import DIRECTIONS

from algorithms.nn.BPTTACGRU import BPTTActorCriticGRU
from algorithms.PPORegistry import getAgent
from environments.ForagaxObsExtras import make
from environments.ShellGame import (
    ENV_ID,
    FIRST_RIGHT,
    FIRST_WRONG,
    LATER_RIGHT,
    MISSED,
    ROOMS,
    apply_cue,
    best_reward,
    cue_offset,
)
from environments.TimedMorel import MOREL_ID, OYSTER_ID
from rtu_ppo import _param_labels

STEPS = 3000


def play(env, policy, memory, steps=STEPS, seed=0):
    """Run ``policy(memory, obs) -> (action, memory)``, which is then told the
    reward by ``memory = policy.learn(memory, action, reward)``."""
    params = env.default_params
    key, reset_key = jax.random.split(jax.random.key(seed))
    obs, state = env.reset(reset_key, params)

    def step(carry, _):
        key, state, obs, memory = carry
        key, step_key = jax.random.split(key)
        action, memory = policy(memory, obs, state)
        obs, state, reward, _, info = env.step(step_key, state, action, params)
        memory = learn(memory, action, reward)
        return (key, state, obs, memory), (reward, info, state.prize)

    _, (rewards, info, prize) = jax.lax.scan(
        step, (key, state, obs, memory), None, length=steps
    )
    return np.array(rewards), {k: np.array(v) for k, v in info.items()}, np.array(prize)


def learn(memory, action, reward):
    """After a go step: the room that paid is the prize's; one that did not is
    not. (Morels pay less than 0.5, the prize more.)"""
    belief, tries, go = memory
    found = go & (reward > 0.5)
    belief = jnp.where(found, action, belief)
    tries = jnp.where(go & ~found, tries + 1, 0)
    return belief, tries, go


def oracle(env):
    def policy(memory, obs, state):
        go = state.phase_step >= state.cycle_swaps
        return jnp.where(go, state.prize, state.food), memory

    return policy


def tracker(env):
    """Follows the prize from the observations alone."""
    morel = int(env.object_to_color_map[MOREL_ID - 1])
    oyster = int(env.object_to_color_map[OYSTER_ID - 1])
    rooms = jnp.arange(ROOMS)
    food_cells = 2 + DIRECTIONS[rooms]  # (dx, dy) in a 5 x 5 view
    cue_cells = 2 + jax.vmap(lambda c: cue_offset(env.cue_type, c))(rooms)

    def policy(memory, obs, state):
        belief, tries, _ = memory
        food_seen = obs[food_cells[:, 1], food_cells[:, 0], morel]
        cue_seen = obs[cue_cells[:, 1], cue_cells[:, 0], oyster]
        go = food_seen.sum() == 0
        moved = apply_cue(env.cue_type, jnp.argmax(cue_seen), belief)
        belief = jnp.where(go, belief, moved)
        action = jnp.where(go, (belief + tries) % ROOMS, jnp.argmax(food_seen))
        return action.astype(jnp.int32), (belief, tries, go)

    return policy


MEMORY = (jnp.array(0), jnp.array(0), jnp.array(False))


@pytest.mark.parametrize("cue", ["swap", "absolute"])
@pytest.mark.parametrize("swaps", [1, 4, 16])
def test_observations_are_enough(cue, swaps):
    """An agent that reads the cues and remembers one room is never wrong once
    it has found the prize the first time: the cues shown are the moves made."""
    env = make(ENV_ID, cue=cue, swaps=swaps)
    obs, _ = env.reset(jax.random.key(0), env.default_params)
    assert obs.shape == (5, 5, 4)
    rewards, info, _ = play(env, tracker(env), MEMORY)
    outcome = info["object_collected_id"]
    found = np.flatnonzero((outcome == FIRST_RIGHT) | (outcome == LATER_RIGHT))
    assert len(found) > 20
    after = outcome[found[0] + 1 :]
    assert not np.isin(after, [FIRST_WRONG, MISSED]).any()
    assert (after == FIRST_RIGHT).sum() == len(found) - 1
    # Whole cycles from then on, at the best average reward
    whole = rewards[found[0] + 1 : found[-1] + 1]
    np.testing.assert_allclose(whole.mean(), best_reward(swaps), rtol=1e-5)
    # The step of the cycle, as saved
    assert info["biome_id"].max() == swaps and info["biome_id"].min() == 0


def test_prize_moves_only_as_cued():
    """Under "swap" the prize changes room on about half the cue steps, and
    blind guessing is right a quarter of the time."""
    env = make(ENV_ID, cue="swap", swaps=4)
    rewards, info, prize = play(env, oracle(env), MEMORY)
    np.testing.assert_allclose(rewards.mean(), best_reward(4), rtol=0.01)
    moved = (prize[1:] != prize[:-1]).mean()
    assert 0.3 < moved < 0.5  # 4 of every 5 steps draw a swap; half move the prize

    def blind(memory, obs, state):
        """Tries the rooms in the same order in every go phase."""
        belief, tries, _ = memory
        go = state.phase_step >= state.cycle_swaps
        return jnp.where(go, tries % ROOMS, state.food), (belief, tries, go)

    _, info, _ = play(env, blind, MEMORY)
    outcome = info["object_collected_id"]
    first = (outcome == FIRST_RIGHT).sum() / np.isin(outcome, [FIRST_RIGHT, FIRST_WRONG]).sum()
    assert 0.15 < first < 0.35


@pytest.mark.parametrize("cue", ["swap", "absolute"])
def test_cycles_of_unequal_length(cue):
    """With swaps_min every cycle length from swaps_min to swaps turns up, the
    go step records its cycle's length, and the cues still say every move."""
    env = make(ENV_ID, cue=cue, swaps=16, swaps_min=1)
    rewards, info, _ = play(env, tracker(env), MEMORY, steps=6000)
    outcome, step = info["object_collected_id"], info["biome_id"]
    found = np.flatnonzero((outcome == FIRST_RIGHT) | (outcome == LATER_RIGHT))
    lengths = step[found]
    assert set(lengths) == set(range(1, 17))
    assert abs(lengths.mean() - 8.5) < 0.6
    # The go step is the one after the cycle's last cue step
    np.testing.assert_array_equal(step[found[1:] - 1], lengths[1:] - 1)
    after = outcome[found[0] + 1 :]
    assert not np.isin(after, [FIRST_WRONG, MISSED]).any()
    whole = rewards[found[0] + 1 : found[-1] + 1]
    cycles = len(found) - 1
    np.testing.assert_allclose(whole.sum(), 0.1 * (len(whole) - cycles) + cycles, rtol=1e-5)


def test_cycles_grow():
    """With grow_every the longest cycle doubles on schedule, from swaps_min
    up to swaps, and the first stage is the one-swap task."""
    env = make(ENV_ID, cue="swap", swaps=16, swaps_min=1, grow_every=1000)
    assert [int(env.longest(jnp.array(t))) for t in (0, 999, 1000, 2000, 3999, 4000, 10**7)] == [
        1, 1, 2, 4, 8, 16, 16
    ]
    rewards, info, _ = play(env, tracker(env), MEMORY, steps=6000)
    outcome, step = info["object_collected_id"], info["biome_id"]
    go = np.flatnonzero((outcome == FIRST_RIGHT) | (outcome == LATER_RIGHT))
    for stage, longest in enumerate([1, 2, 4, 8, 16]):
        # cycles that started in this stage (a cycle starts the step after a find)
        starts = go[:-1] + 1
        lengths = step[go[1:]][(starts // 1000) == stage]
        assert lengths.min() == 1 and lengths.max() == longest, stage
    after = outcome[go[0] + 1 :]
    assert not np.isin(after, [FIRST_WRONG, MISSED]).any()


def test_render():
    env = make(ENV_ID)
    _, state = env.reset(jax.random.key(0), env.default_params)
    frame = env.render(state, None, render_mode="world_reward")
    assert frame.ndim == 3 and frame.shape[-1] == 3


# ---- The GRU agent ----------------------------------------------------------
D_HIDDEN, HIDDEN_SIZE, ACTION_DIM, T, B = 8, 6, 4, 5, 3


def gru_net():
    net = BPTTActorCriticGRU(action_dim=ACTION_DIM, d_hidden=D_HIDDEN, hidden_size=HIDDEN_SIZE)
    obs = tuple(
        jnp.ones((T, B, *shape))
        for shape in [(5, 5, 4), (ACTION_DIM,), (1,), (1,), (1,), (1,)]
    )
    hidden = BPTTActorCriticGRU.initialize_memory(B, D_HIDDEN)
    return net, net.init(jax.random.PRNGKey(0), hidden, obs), hidden, obs


def test_gru_agent():
    assert getAgent("BPTTActorCriticGRU_T16-frozen") is BPTTActorCriticGRU
    net, params, hidden, obs = gru_net()
    new_hidden, pi, value = net.apply(params, hidden, obs)
    assert pi.logits.shape == (T, B, ACTION_DIM) and value.shape == (T, B)
    assert jax.tree_util.tree_structure(new_hidden) == jax.tree_util.tree_structure(hidden)
    assert all(h.shape == (B, D_HIDDEN) for h in new_hidden)
    # Unrolling the whole sequence = stepping it, carrying the state
    carry, logits = hidden, []
    for t in range(T):
        carry, step_pi, _ = net.apply(params, carry, tuple(x[t : t + 1] for x in obs))
        logits.append(step_pi.logits[0])
    np.testing.assert_allclose(np.stack(logits), pi.logits, atol=1e-5)
    np.testing.assert_allclose(carry[0], new_hidden[0], atol=1e-5)


def test_gru_freeze():
    _, params, _, _ = gru_net()
    plain = flatten_dict(_param_labels(params), sep="/")
    assert set(plain.values()) == {"pi", "vf"}
    labels = _param_labels(params, freeze_rtu="all")
    frozen = {p for p, label in flatten_dict(labels, sep="/").items() if label == "frozen"}
    gru = {p for p in plain if "_gru" in p}
    assert frozen == gru and len(gru) >= 12  # 3 gates x (input, state) x 2 branches
    tx = optax.partition(
        {"pi": optax.adam(1e-2), "vf": optax.adam(1e-2), "frozen": optax.set_to_zero()},
        labels,
    )
    grads = jax.tree_util.tree_map(jnp.ones_like, params)
    updates, _ = tx.update(grads, tx.init(params), params)
    new = flatten_dict(optax.apply_updates(params, updates), sep="/")
    for path, old in flatten_dict(params, sep="/").items():
        assert bool((new[path] != old).any()) == (path not in gru), path
