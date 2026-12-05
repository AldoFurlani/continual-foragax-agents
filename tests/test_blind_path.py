# pyright: reportAttributeAccessIssue=false, reportArgumentType=false, reportReturnType=false, reportIndexIssue=false, reportCallIssue=false
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from foragax.env import Actions

from environments.BlindPath import DOOR, ENV_ID, distance, goal_cell
from environments.ForagaxObsExtras import make
from environments.TimedMorel import MOREL_ID, WALL_ID

MOVE = {(-1, 0): Actions.LEFT, (1, 0): Actions.RIGHT, (0, 1): Actions.DOWN, (0, -1): Actions.UP}


def rollout(env, actions, seed=0):
    params = env.default_params
    key = jax.random.key(seed)
    key, reset_key = jax.random.split(key)
    obs, state = env.reset(reset_key, params)

    def step(carry, action):
        key, state = carry
        key, step_key = jax.random.split(key)
        obs, state, reward, _, info = env.step(step_key, state, action, params)
        return (key, state), (obs, state, reward, info)

    _, out = jax.lax.scan(step, (key, state), actions)
    return (obs, state), out


def walk(goal, laps):
    """Actions of the shortest walks from the door to the morel."""
    left, down = [Actions.LEFT] * goal[0], [Actions.DOWN] * goal[1]
    return jnp.array((left + down) * laps, dtype=jnp.int32)


def round_trip(goal, laps):
    """Without teleport: start cell -> door -> morel -> door, again and again."""
    left, down = [Actions.LEFT] * goal[0], [Actions.DOWN] * goal[1]
    right, up = [Actions.RIGHT] * goal[0], [Actions.UP] * goal[1]
    return jnp.array([Actions.LEFT] + (left + down + up + right) * laps, dtype=jnp.int32)


def test_layout():
    env = make(ENV_ID)
    obs, state = env.reset(jax.random.key(0), env.default_params)
    assert obs.shape == (5, 5, 4)
    grid = np.array(state.object_state.object_id)
    walls = np.zeros((9, 16), dtype=bool)
    walls[:, [7, 15]] = True
    walls[DOOR[1], DOOR[0]] = False  # the only door
    walls[DOOR[1], DOOR[0] + 1] = True  # closed behind: an alcove
    np.testing.assert_array_equal(grid == WALL_ID, walls)
    column, row = goal_cell((4, 4))
    assert (column, row) == (3, 5)
    morels = np.argwhere(grid == MOREL_ID)
    np.testing.assert_array_equal(morels, [[row, column]])
    assert set(np.unique(grid)) == {0, MOREL_ID, WALL_ID}
    assert tuple(int(v) for v in state.pos) == DOOR

    _, state = make(ENV_ID, teleport=False).reset(jax.random.key(0), env.default_params)
    assert tuple(int(v) for v in state.pos) == (8, 1)
    assert int(state.object_state.object_id[DOOR[1], DOOR[0] + 1]) == 0


@pytest.mark.parametrize("goal", [(4, 0), (2, 2), (4, 2), (4, 4)])
def test_shortest_walk_gets_the_best_rate(goal):
    env = make(ENV_ID, goal_in=goal[0], goal_down=goal[1])
    laps = 20
    _, (_, states, rewards, info) = rollout(env, walk(goal, laps))
    rewards, pos = np.array(rewards), np.array(states.pos)
    assert distance(goal) == goal[0] + goal[1]
    # One reward every distance(goal) steps, and nothing else
    assert len(rewards) == laps * distance(goal)
    np.testing.assert_array_equal(np.flatnonzero(rewards) % distance(goal), distance(goal) - 1)
    assert rewards.sum() == laps
    assert int(info["collections"][-1]) == laps
    # Each collection puts the agent on the door cell and the morel back
    assert (pos[rewards > 0] == DOOR).all()
    grid = np.array(states.object_state.object_id)
    assert ((grid == MOREL_ID).sum(axis=(1, 2)) == 1).all()


def test_agent_stays_on_the_fog_side():
    env = make(ENV_ID)
    actions = jax.random.randint(jax.random.key(2), (20_000,), 0, 4)
    _, (_, states, _, _) = rollout(env, actions)
    assert np.array(states.pos)[:, 0].max() == DOOR[0]


@pytest.mark.parametrize("goal", [(4, 0), (4, 4)])
def test_round_trip_without_teleport(goal):
    env = make(ENV_ID, goal_in=goal[0], goal_down=goal[1], teleport=False)
    laps = 10
    _, (_, _, rewards, _) = rollout(env, round_trip(goal, laps))
    rewards = np.array(rewards)
    assert rewards.sum() == laps
    assert len(rewards) - 1 == laps * 2 * distance(goal)


def test_morel_comes_back_only_at_the_door():
    goal = (4, 2)
    env = make(ENV_ID, goal_in=goal[0], goal_down=goal[1], teleport=False)
    out_and_wait = [Actions.LEFT] * 5 + [Actions.DOWN] * 2
    # Wander in the fog without touching the door cell; ends at (6, 3)
    wander = [Actions.UP, Actions.DOWN] * 20 + [Actions.LEFT] * 3 + [Actions.RIGHT] * 9
    back = [Actions.UP] * 2 + [Actions.RIGHT]
    actions = jnp.array(out_and_wait + wander + back, dtype=jnp.int32)
    _, (_, states, rewards, _) = rollout(env, actions)
    present = (np.array(states.object_state.object_id) == MOREL_ID).any(axis=(1, 2))
    collected_at = len(out_and_wait) - 1
    assert np.array(rewards)[collected_at] == 1.0
    assert present[:collected_at].all()
    assert not present[collected_at:-1].any()
    assert tuple(int(v) for v in states.pos[-1]) == DOOR
    assert present[-1]
    assert np.array(rewards).sum() == 1.0


def test_fog_hides_the_morel_and_no_fog_shows_it():
    actions = walk((2, 2), 3)
    for fog in (True, False):
        env = make(ENV_ID, goal_in=2, goal_down=2, fog=fog)
        _, (obs, _, _, _) = rollout(env, actions)
        assert (np.array(obs)[..., 0].sum() > 0) == (not fog)


def test_blank_cells():
    """Around the turn of the (4, 4) path the agent sees nothing at FOV 5."""
    env = make(ENV_ID)
    # Stops one cell short of the morel, so there is no teleport
    _, (obs, states, _, _) = rollout(env, walk((4, 4), 1)[:-1])
    obs, pos = np.array(obs), np.array(states.pos)
    blank = obs.reshape(len(obs), -1).sum(axis=1) == 0
    for column, row in [(3, 1), (3, 2), (3, 3), (3, 4), (4, 1)]:
        at = (pos[:, 0] == column) & (pos[:, 1] == row)
        assert at.any() and blank[at].all()
    # Next to the door the wall is in view
    assert not blank[(pos[:, 0] == 6) & (pos[:, 1] == 1)].any()


def test_position_input():
    env = make(ENV_ID, position_input=True)
    space = env.observation_space(env.default_params)
    assert space.spaces["image"].shape == (5, 5, 4)
    assert space.spaces["hint"].shape == (25,)
    _, (obs, states, _, _) = rollout(env, walk((4, 4), 2))
    hint, pos = np.array(obs["hint"]), np.array(states.pos)
    np.testing.assert_array_equal(hint[:, :16].argmax(axis=1), pos[:, 0])
    np.testing.assert_array_equal(hint[:, 16:].argmax(axis=1), pos[:, 1])
    assert (hint.sum(axis=1) == 2).all()


@pytest.mark.parametrize("k", [1, 3])
def test_goal_moves_every_k_collections(k):
    env = make(ENV_ID, goal_move_every=k, fog=False)
    actions = jax.random.randint(jax.random.key(1), (60_000,), 0, 4)
    _, (_, states, rewards, _) = rollout(env, actions)
    goals = np.array(states.goal)
    count = np.array(states.collections)
    assert count[-1] >= 3 * k
    moved = np.flatnonzero((np.diff(goals, axis=0) != 0).any(axis=1)) + 1
    collected = np.flatnonzero(np.diff(count)) + 1
    # The goal moves at every k-th collection and at no other time
    np.testing.assert_array_equal(moved, collected[count[collected] % k == 0])
    assert goals[:, 0].max() <= 6 and goals[:, 0].min() >= 0
    # The morel is always there, at the goal
    grid = np.array(states.object_state.object_id)
    assert ((grid == MOREL_ID).sum(axis=(1, 2)) == 1).all()
    for step in range(0, len(grid), 500):
        row, column = np.argwhere(grid[step] == MOREL_ID)[0]
        assert (column, row) == tuple(goals[step])


@pytest.mark.parametrize("goal", [(6, 6), (12, 12)])
def test_larger_fog(goal):
    env = make(ENV_ID, fog_width=15, height=25, goal_in=goal[0], goal_down=goal[1])
    params = env.default_params
    obs, state = env.reset(jax.random.key(0), params)
    assert obs.shape == (5, 5, 4)
    grid = np.array(state.object_state.object_id)
    assert grid.shape == (25, 32)
    walls = np.zeros((25, 32), dtype=bool)
    walls[:, [15, 31]] = True
    walls[1, 15] = False
    walls[1, 16] = True
    np.testing.assert_array_equal(grid == WALL_ID, walls)
    assert goal_cell(goal, 15, 25) == (15 - goal[0], 1 + goal[1])
    assert tuple(int(v) for v in state.pos) == (15, 1)

    laps = 5
    _, (_, states, rewards, _) = rollout(env, walk(goal, laps))
    rewards = np.array(rewards)
    assert distance(goal, 25) == goal[0] + goal[1]
    assert rewards.sum() == laps and len(rewards) == laps * distance(goal, 25)
    assert (np.array(states.pos)[rewards > 0] == (15, 1)).all()

    space = make(ENV_ID, fog_width=15, height=25, position_input=True).observation_space(params)
    assert space.spaces["hint"].shape == (32 + 25,)


@pytest.mark.parametrize("k", [1, 3])
def test_goal_switches_between_two_places(k):
    first, second = (6, 6), (6, -6)
    env = make(
        ENV_ID,
        fog_width=15,
        height=25,
        goal_in=first[0],
        goal_down=first[1],
        goal_alt_in=second[0],
        goal_alt_down=second[1],
        goal_move_every=k,
    )
    cells = [goal_cell(first, 15, 25), goal_cell(second, 15, 25)]
    assert cells == [(9, 7), (9, 20)]
    assert distance(first, 25) == distance(second, 25) == 12

    # Walk to whichever place is current, knowing the schedule
    to_first = [Actions.LEFT] * 6 + [Actions.DOWN] * 6
    to_second = [Actions.LEFT] * 6 + [Actions.UP] * 6
    laps = 4 * k
    actions = []
    for lap in range(laps):
        actions += to_first if (lap // k) % 2 == 0 else to_second
    _, (_, states, rewards, _) = rollout(env, jnp.array(actions, dtype=jnp.int32))
    rewards, goals = np.array(rewards), np.array(states.goal)
    assert rewards.sum() == laps and (rewards[11::12] == 1).all()
    assert {tuple(g) for g in goals} == set(cells)
    # After lap n the goal is the place of lap n + 1
    for lap in range(laps):
        expected = cells[((lap + 1) // k) % 2]
        assert tuple(goals[12 * lap + 11]) == expected

    # Walking to the wrong place pays nothing and moves nothing
    wrong = jnp.array(to_second * 3, dtype=jnp.int32)
    _, (_, states, rewards, _) = rollout(env, wrong)
    assert np.array(rewards).sum() == 0
    assert (np.array(states.goal) == cells[0]).all()


def test_second_goal_needs_both_numbers():
    with pytest.raises(ValueError):
        make(ENV_ID, goal_alt_in=4)
    with pytest.raises(ValueError):
        make(ENV_ID, goal_in=4, goal_down=4, goal_alt_in=4, goal_alt_down=4)
