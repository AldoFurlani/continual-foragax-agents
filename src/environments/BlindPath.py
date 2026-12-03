# pyright: reportAttributeAccessIssue=false, reportArgumentType=false, reportReturnType=false, reportIncompatibleMethodOverride=false
# (flax struct dataclasses and gymnax annotations trip pyright up, as in
# TimedMorel.py)
"""Blind Path: the Timed-Morel Forager cut down to one question.

Can an agent walk a path through cells that all look the same? The map is the
Timed-Morel one (16 x 9 torus, wall columns 7 and 15, fog over columns 0-6)
with everything else taken out: no oysters, no deathcaps, no clock.

- One door, at column 7, row 1. Column 15 is a solid wall.
- One morel, in the fog, paying ``morel_reward``.
- ``teleport`` (the default): collecting the morel puts the agent back on the
  door cell and the morel back in its place, so every reward is a one-way walk
  from the one landmark and the best possible average reward is
  ``morel_reward / distance``. The door is then an alcove: the cell behind it
  is a wall, and the agent stays on the fog side.
- Without ``teleport`` the agent starts outside the door and the morel is gone
  after collection until the agent stands on the door cell again, so every
  reward is a round trip (best average reward ``morel_reward / (2 * distance)``).
  The reward is then much rarer under a random walk: DQN did not get off the
  random level in 200k steps, with or without fog.
- ``goal_in`` and ``goal_down`` place the morel: cells in from the door and
  rows down from it. (Two numbers, not a pair: a list in an experiment config
  is a hyperparameter sweep.)
- ``goal_move_every`` moves the morel to another cell of the fog after that
  many collections, with no signal. 0 keeps it where it is.
- ``position_input`` adds the agent's position to the observation (a one-hot
  column and a one-hot row), as the "hint" vector the agents already read.
  In a deterministic grid this is also what an exact count of the agent's own
  moves since the door would give.

The observation has the Timed-Morel channels (morel, oyster, deathcap, wall),
so E146's agent configs run unchanged.
"""

from typing import Any, Dict, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from gymnax.environments import spaces

from foragax.env import (
    BIOME_ID_DTYPE,
    ID_DTYPE,
    REWARD_DTYPE,
    BiomeState,
    EnvParams,
    EnvState,
    ForagaxEnv,
    ObjectState,
)

from environments.TimedMorel import (
    BIOME_WIDTH,
    HEIGHT,
    MOREL_BIOME_COLUMNS,
    MOREL_BIOME_ID,
    MOREL_ID,
    OYSTER_BIOME_ID,
    WALL_ID,
    WIDTH,
    TimedMorelForagaxEnv,
)

DOOR = (7, 1)  # (column, row)
SOLID_WALL_COLUMN = 15


@struct.dataclass
class BlindPathEnvState(EnvState):
    goal: jax.Array  # (column, row) of the morel's cell
    collections: jax.Array  # morels collected so far


def goal_cell(goal: Tuple[int, int]) -> Tuple[int, int]:
    """(column, row) of a goal given as (cells in from the door, rows down)."""
    return DOOR[0] - goal[0], (DOOR[1] + goal[1]) % HEIGHT


def distance(goal: Tuple[int, int]) -> int:
    """Steps of the shortest walk from the door to the morel (the rows wrap)."""
    down = goal[1] % HEIGHT
    return goal[0] + min(down, HEIGHT - down)


class BlindPathForagaxEnv(TimedMorelForagaxEnv):
    """One morel in the fog, at a place the agent reaches from the door."""

    def __init__(
        self,
        name: str = "ForagaxBlindPath-v1",
        aperture_size: Union[Tuple[int, int], int] = (5, 5),
        observation_type: str = "color",
        fog: bool = True,
        goal_in: int = 4,
        goal_down: int = 4,
        goal_move_every: int = 0,
        position_input: bool = False,
        teleport: bool = True,
        morel_reward: float = 1.0,
    ):
        goal = (int(goal_in), int(goal_down))
        if not 1 <= goal[0] <= BIOME_WIDTH:
            raise ValueError(f"The goal must be 1 to {BIOME_WIDTH} cells in from the door")
        super().__init__(
            name=name,
            aperture_size=aperture_size,
            observation_type=observation_type,
            fog=fog,
            band_move_every=0,
            morel_reward=morel_reward,
            num_morels=1,
            num_morel_deathcaps=0,
            num_oysters=0,
            num_oyster_deathcaps=0,
        )
        self.goal = goal
        self.goal_move_every = int(goal_move_every or 0)
        self.position_input = position_input
        self.teleport = teleport

        wall_mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
        wall_mask[:, [DOOR[0], SOLID_WALL_COLUMN]] = True
        wall_mask[DOOR[1], DOOR[0]] = False
        if teleport:
            wall_mask[DOOR[1], DOOR[0] + 1] = True
        self.wall_mask = jnp.array(wall_mask)
        self.door = jnp.array(DOOR, dtype=jnp.int32)

    def _morel_at(self, goal: jax.Array) -> jax.Array:
        """Grid with a morel at ``goal`` (column, row), 0 elsewhere."""
        grid = jnp.zeros((HEIGHT, WIDTH), dtype=ID_DTYPE)
        return grid.at[goal[1], goal[0]].set(jnp.array(MOREL_ID, dtype=ID_DTYPE))

    def _sample_goal(self, key: jax.Array, goal: jax.Array) -> jax.Array:
        """A cell of the fog other than ``goal``, uniformly."""
        cells = BIOME_WIDTH * HEIGHT
        current = goal[1] * BIOME_WIDTH + (goal[0] - MOREL_BIOME_COLUMNS[0])
        cell = jax.random.randint(key, (), 0, cells - 1)
        cell = jnp.where(cell >= current, cell + 1, cell)
        return jnp.stack(
            [MOREL_BIOME_COLUMNS[0] + cell % BIOME_WIDTH, cell // BIOME_WIDTH]
        ).astype(jnp.int32)

    def reset_env(
        self, key: jax.Array, params: EnvParams
    ) -> Tuple[jax.Array, BlindPathEnvState]:
        """Reset environment state."""
        object_state = ObjectState.create_empty(self.size, 3)
        biome_id = jnp.full((HEIGHT, WIDTH), -1, dtype=BIOME_ID_DTYPE)
        biome_id = jnp.where(self.morel_biome_mask, MOREL_BIOME_ID, biome_id)
        biome_id = jnp.where(self.oyster_biome_mask, OYSTER_BIOME_ID, biome_id)
        object_state = object_state.replace(biome_id=biome_id.astype(BIOME_ID_DTYPE))

        walls = jnp.where(self.wall_mask, WALL_ID, 0).astype(ID_DTYPE)
        object_state = self._place(object_state, walls)

        goal = jnp.array(goal_cell(self.goal), dtype=jnp.int32)
        object_state = self._place(object_state, self._morel_at(goal))

        state = BlindPathEnvState(
            # On the door cell, or just outside it
            pos=jnp.array(
                [DOOR[0] + (0 if self.teleport else 1), DOOR[1]], dtype=jnp.int32
            ),
            time=jnp.array(0, dtype=jnp.int32),
            offset=jnp.array(0, dtype=jnp.int32),
            digestion_buffer=jnp.zeros((self.max_reward_delay,), dtype=REWARD_DTYPE),
            object_state=object_state,
            biome_state=BiomeState(
                consumption_count=jnp.zeros(2, dtype=ID_DTYPE),
                total_objects=jnp.array([1, 0], dtype=ID_DTYPE),
                generation=jnp.zeros(2, dtype=ID_DTYPE),
            ),
            goal=goal,
            collections=jnp.array(0, dtype=jnp.int32),
        )
        return jax.lax.stop_gradient(
            self.get_obs(state, params)
        ), jax.lax.stop_gradient(state)

    def step_env(
        self,
        key: jax.Array,
        state: BlindPathEnvState,
        action: Union[int, float, jax.Array],
        params: EnvParams,
    ) -> Tuple[jax.Array, BlindPathEnvState, jax.Array, jax.Array, Dict[Any, Any]]:
        """Perform single timestep state transition."""
        key, goal_key = jax.random.split(key)
        was_there = (state.object_state.object_id == MOREL_ID).any()
        # Movement and collection (not TimedMorel's step: there is no clock)
        _, base, reward, done, info = ForagaxEnv.step_env(
            self, key, state, action, params
        )
        is_there = (base.object_state.object_id == MOREL_ID).any()
        collected = was_there & ~is_there
        collections = (state.collections + collected).astype(jnp.int32)

        goal = state.goal
        if self.goal_move_every > 0:
            move = collected & (collections % self.goal_move_every == 0)
            goal = jnp.where(move, self._sample_goal(goal_key, goal), goal)

        if self.teleport:
            # Collecting puts the agent back on the door cell and the morel back
            pos = jnp.where(collected, self.door, base.pos)
            regrow = collected
        else:
            # Standing on the door cell puts the morel back
            pos = base.pos
            regrow = (pos == self.door).all() & ~is_there
        grown = jnp.where(regrow, self._morel_at(goal), jnp.array(0, dtype=ID_DTYPE))
        object_state = self._place(base.object_state, grown)

        state = BlindPathEnvState(
            pos=pos,
            time=base.time,
            offset=base.offset,
            digestion_buffer=base.digestion_buffer,
            object_state=object_state,
            biome_state=base.biome_state,
            goal=goal.astype(jnp.int32),
            collections=collections,
        )

        reward_grid = self._reward_grid(state, state.object_state)
        if not self.full_world:
            reward_grid = self._get_aperture(reward_grid, state.pos)
        info["rewards"] = reward_grid.astype(jnp.float16)
        info["collections"] = collections

        return (
            jax.lax.stop_gradient(self.get_obs(state, params)),
            jax.lax.stop_gradient(state),
            reward,
            done,
            info,
        )

    def get_obs(
        self, state: EnvState, params: EnvParams, key=None
    ) -> Union[jax.Array, Dict[str, jax.Array]]:
        """Observation; with position_input, the image and the agent's position."""
        image = super().get_obs(state, params, key)
        if not self.position_input:
            return image
        position = jnp.concatenate(
            [
                jax.nn.one_hot(state.pos[0], WIDTH),
                jax.nn.one_hot(state.pos[1], HEIGHT),
            ]
        )
        return {"image": image, "hint": position.astype(image.dtype)}

    def observation_space(self, params: EnvParams):
        image = super().observation_space(params)
        if not self.position_input:
            return image
        return spaces.Dict(
            {"image": image, "hint": spaces.Box(0, 1, (WIDTH + HEIGHT,), float)}
        )


ENV_ID = "ForagaxBlindPath-v1"


def make(
    env_id: str = ENV_ID,
    observation_type: str = "color",
    aperture_size: Union[Tuple[int, int], int] = (5, 5),
    **kwargs: Any,
) -> BlindPathForagaxEnv:
    """Stand-in for foragax.registry.make(ENV_ID, ...)."""
    if observation_type not in ("object", "rgb", "color"):
        raise ValueError(f"Unknown observation_type: {observation_type}")
    return BlindPathForagaxEnv(
        name=env_id,
        observation_type=observation_type,
        aperture_size=aperture_size,
        **kwargs,
    )
