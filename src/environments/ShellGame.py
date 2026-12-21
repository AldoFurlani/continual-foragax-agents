# pyright: reportAttributeAccessIssue=false, reportArgumentType=false, reportReturnType=false, reportIncompatibleMethodOverride=false
# (flax struct dataclasses and gymnax annotations trip pyright up, as in
# BlindPath.py)
"""Shell Game: can an agent follow a hidden prize through a run of swaps?

The agent stands on one cell, the hub, and never leaves it. Its four moves are
four rooms (down, right, up, left: the Forager actions 0 to 3). A prize is in
one room and the agent is never shown which. Time runs in cycles of ``swaps``
cue steps and then a go phase:

- A cue step shows a morel in one of the four cells next to the hub, drawn
  afresh each step, and a cue (an oyster). Moving onto the morel pays
  ``food_reward``; any other move pays ``penalty``.
- The go phase shows nothing. Moving into the prize's room pays
  ``prize_reward`` and starts the next cycle; any other move pays ``penalty``
  and the go phase goes on until the prize is found. So the first reward of a
  go phase tells the agent where the prize is, and every cycle starts from a
  known room.

``swaps_min`` makes the cycles of unequal length: each has a number of cue
steps drawn afresh, uniformly from ``swaps_min`` to ``swaps``. Nothing tells
the agent which cue step is the last. Short cycles are where following the
prize is learned (after one swap the prize is where it was half the time, so
even a partial memory pays); long ones are where it is tested.

``grow_every`` (with ``swaps_min``) makes the cycles grow over the run: the
longest cycle allowed starts at ``swaps_min`` and doubles every ``grow_every``
steps, up to ``swaps``. With swaps_min 1, swaps 16 and grow_every 800,000 a
4M-step run has cycles of 1 cue, then 1 to 2, 1 to 4, 1 to 8 and 1 to 16, for
800k steps each, and its first 800k steps are the task with swaps = 1.

``cue`` sets what the oyster says:

- ``"swap"``: two neighbouring rooms have exchanged their contents. The oyster
  is on the diagonal cell between them (4 cues: down-right, right-up, up-left,
  left-down). The prize moves if it was in either room. The cue does not say
  where the prize is, so the agent has to apply it to the room it remembers,
  and the swaps do not commute, so counting cues of each kind is not enough.
- ``"absolute"``: the prize has been put in a room drawn afresh, and the oyster
  is two cells out in that room's direction. Only the last cue matters. This is
  the control: the same stream of cues, with nothing to track.

Why the morels. The agent is given its last action as an input. If its moves
during the cue steps were free it could point at the prize's room at every step
and read the answer back from its own last action, with no memory at all. The
morel fixes the paying move of every cue step at random, so pointing costs
about 0.75 * (``food_reward`` - ``penalty``) a step.

Best average reward, knowing the prize: (swaps * food_reward + prize_reward) /
(swaps + 1). Collecting every morel but guessing the room, each room tried
once: (swaps * food_reward + prize_reward + 1.5 * penalty) / (swaps + 2.5).
With ``swaps_min``, put the mean cycle length for ``swaps``.

What a run saves about each step (the info keys rtu_ppo.py writes to disk):

- ``biome_id``: the step of the cycle, counting from 0 over the cue steps;
  in the go phase, the number of cue steps the cycle had.
- ``object_collected_id``: what the move did,
    -1  cue step, morel missed        0  cue step, morel collected
     1  go, first guess, prize        2  go, first guess, wrong
     3  go, later guess, prize        4  go, later guess, wrong
  so the share of first guesses that are right is #1 / (#1 + #2).

The observation has the Timed-Morel channels (morel, oyster, deathcap, wall),
so the agent configs of E146 and E147 run unchanged.
"""

from typing import Any, Dict, Tuple, Union

import jax
import jax.numpy as jnp
from flax import struct

from foragax.env import (
    BIOME_ID_DTYPE,
    COLOR_DTYPE,
    DIRECTIONS,
    ID_DTYPE,
    REWARD_DTYPE,
    Biome,
    BiomeState,
    EnvParams,
    EnvState,
    ForagaxEnv,
    ObjectState,
)
from foragax.objects import WALL

from environments.TimedMorel import (
    DEATHCAP_COLOR,
    MOREL_COLOR,
    MOREL_ID,
    OYSTER_COLOR,
    OYSTER_ID,
    NoRegenForagaxObject,
)

ROOMS = 4
SIZE = 7  # the world is SIZE x SIZE; the hub is its centre
HUB = (SIZE // 2, SIZE // 2)  # (column, row)
CUES = ("swap", "absolute")

# info["object_collected_id"]
MISSED, COLLECTED, FIRST_RIGHT, FIRST_WRONG, LATER_RIGHT, LATER_WRONG = -1, 0, 1, 2, 3, 4


@struct.dataclass
class ShellGameEnvState(EnvState):
    prize: jax.Array  # room of the prize, 0 to 3 (the action that enters it)
    cycle_swaps: jax.Array  # cue steps in this cycle
    phase_step: jax.Array  # 0 to cycle_swaps - 1: cue step; cycle_swaps: go phase
    food: jax.Array  # direction of the morel on a cue step
    cue: jax.Array  # the cue on a cue step: a swap, or a room
    guesses: jax.Array  # wrong guesses so far in this go phase


def swap_rooms(cue: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """The two rooms swap ``cue`` exchanges: ``cue`` and the next one round."""
    return cue, (cue + 1) % ROOMS


def cue_offset(cue_type: str, cue: jax.Array) -> jax.Array:
    """(dx, dy) from the hub to the oyster of ``cue``."""
    if cue_type == "swap":
        first, second = swap_rooms(cue)
        return DIRECTIONS[first] + DIRECTIONS[second]
    return 2 * DIRECTIONS[cue]


def apply_cue(cue_type: str, cue: jax.Array, prize: jax.Array) -> jax.Array:
    """The prize's room after ``cue``."""
    if cue_type == "swap":
        first, second = swap_rooms(cue)
        return jnp.where(prize == first, second, jnp.where(prize == second, first, prize))
    return cue


def best_reward(swaps: float, food_reward: float = 0.1, prize_reward: float = 1.0) -> float:
    """Average reward of an agent that always knows the prize's room. ``swaps``
    is the number of cue steps in a cycle, or its mean if cycles vary."""
    return (swaps * food_reward + prize_reward) / (swaps + 1)


def guessing_reward(
    swaps: float, food_reward: float = 0.1, prize_reward: float = 1.0, penalty: float = -1.0
) -> float:
    """Average reward of an agent that collects every morel and then tries the
    rooms in a random order: 1.5 wrong guesses a cycle on average."""
    return (swaps * food_reward + prize_reward + 1.5 * penalty) / (swaps + 2.5)


class ShellGameForagaxEnv(ForagaxEnv):
    """A prize hidden in one of four rooms, moved by cues the agent is shown."""

    def __init__(
        self,
        name: str = "ForagaxShellGame-v1",
        aperture_size: Union[Tuple[int, int], int] = (5, 5),
        observation_type: str = "color",
        cue: str = "swap",
        swaps: int = 4,
        swaps_min: Union[int, None] = None,
        grow_every: int = 0,
        food_reward: float = 0.1,
        prize_reward: float = 1.0,
        penalty: float = -1.0,
    ):
        if cue not in CUES:
            raise ValueError(f"cue must be one of {CUES}, not {cue!r}")
        if int(swaps) < 1:
            raise ValueError("swaps must be at least 1")
        self.cue_type = cue
        self.swaps = int(swaps)
        self.swaps_min = self.swaps if swaps_min is None else int(swaps_min)
        if not 1 <= self.swaps_min <= self.swaps:
            raise ValueError("swaps_min must be between 1 and swaps")
        self.grow_every = int(grow_every or 0)
        self.food_reward = float(food_reward)
        self.prize_reward = float(prize_reward)
        self.penalty = float(penalty)

        # The Timed-Morel object table, so the observation has its channels
        # (morel, oyster, deathcap, wall). Only the morel and the oyster are
        # used, and only as things to look at: step_env pays the rewards.
        objects = (
            NoRegenForagaxObject(
                name="morel", reward=self.food_reward, collectable=True, color=MOREL_COLOR
            ),
            NoRegenForagaxObject(
                name="oyster", reward=0.0, collectable=True, color=OYSTER_COLOR
            ),
            NoRegenForagaxObject(
                name="morel_deathcap", reward=0.0, collectable=True, color=DEATHCAP_COLOR
            ),
            NoRegenForagaxObject(
                name="oyster_deathcap", reward=0.0, collectable=True, color=DEATHCAP_COLOR
            ),
            WALL,
        )
        # Nominal, as in BlindPath: reset_env and step_env place everything.
        biomes = (
            Biome(
                start=(0, 0),
                stop=(SIZE, SIZE),
                object_frequencies=(1 / (SIZE * SIZE), 0.0, 0.0, 0.0, 0.0),
            ),
        )
        super().__init__(
            name=name,
            size=(SIZE, SIZE),
            aperture_size=aperture_size,
            objects=objects,
            biomes=biomes,
            nowrap=False,
            observation_type=observation_type,
        )
        self.hub = jnp.array(HUB, dtype=jnp.int32)

    def _objects(
        self, shown: jax.Array, food: jax.Array, cue: jax.Array
    ) -> ObjectState:
        """The world as the agent sees it: a morel and an oyster on a cue step
        (``shown``), nothing in the go phase."""
        grid = jnp.zeros((SIZE, SIZE), dtype=ID_DTYPE)
        food_cell = self.hub + DIRECTIONS[food]
        cue_cell = self.hub + cue_offset(self.cue_type, cue)
        grid = grid.at[food_cell[1], food_cell[0]].set(
            jnp.where(shown, MOREL_ID, 0).astype(ID_DTYPE)
        )
        grid = grid.at[cue_cell[1], cue_cell[0]].set(
            jnp.where(shown, OYSTER_ID, 0).astype(ID_DTYPE)
        )
        object_state = ObjectState.create_empty(self.size, 3)
        return object_state.replace(
            object_id=grid,
            color=jnp.where(
                (grid > 0)[..., None],
                self.object_colors[grid].astype(COLOR_DTYPE),
                object_state.color,
            ),
            biome_id=jnp.zeros((SIZE, SIZE), dtype=BIOME_ID_DTYPE),
        )

    def _draw(self, key: jax.Array) -> Tuple[jax.Array, jax.Array]:
        """A cue and a morel direction for a cue step."""
        cue_key, food_key = jax.random.split(key)
        cue = jax.random.randint(cue_key, (), 0, ROOMS).astype(jnp.int32)
        food = jax.random.randint(food_key, (), 0, ROOMS).astype(jnp.int32)
        return cue, food

    def longest(self, time: jax.Array) -> jax.Array:
        """The longest cycle allowed at step ``time``."""
        if self.grow_every <= 0:
            return jnp.array(self.swaps, dtype=jnp.int32)
        doublings = jnp.minimum(time // self.grow_every, 20)
        return jnp.minimum(self.swaps_min * 2**doublings, self.swaps).astype(jnp.int32)

    def _draw_length(self, key: jax.Array, time: jax.Array) -> jax.Array:
        """The number of cue steps of a cycle that starts at step ``time``."""
        return jax.random.randint(
            key, (), self.swaps_min, self.longest(time) + 1
        ).astype(jnp.int32)

    def reset_env(
        self, key: jax.Array, params: EnvParams
    ) -> Tuple[jax.Array, ShellGameEnvState]:
        """Reset environment state: the first cue step of the first cycle."""
        prize_key, draw_key, length_key = jax.random.split(key, 3)
        prize = jax.random.randint(prize_key, (), 0, ROOMS).astype(jnp.int32)
        cue, food = self._draw(draw_key)
        prize = apply_cue(self.cue_type, cue, prize).astype(jnp.int32)
        phase_step = jnp.array(0, dtype=jnp.int32)
        state = ShellGameEnvState(
            pos=self.hub,
            time=jnp.array(0, dtype=jnp.int32),
            offset=jnp.array(0, dtype=jnp.int32),
            digestion_buffer=jnp.zeros((self.max_reward_delay,), dtype=REWARD_DTYPE),
            object_state=self._objects(jnp.array(True), food, cue),
            biome_state=BiomeState(
                consumption_count=jnp.zeros(1, dtype=ID_DTYPE),
                total_objects=jnp.ones(1, dtype=ID_DTYPE),
                generation=jnp.zeros(1, dtype=ID_DTYPE),
            ),
            prize=prize,
            cycle_swaps=self._draw_length(length_key, jnp.array(0, dtype=jnp.int32)),
            phase_step=phase_step,
            food=food,
            cue=cue,
            guesses=jnp.array(0, dtype=jnp.int32),
        )
        return jax.lax.stop_gradient(
            self.get_obs(state, params)
        ), jax.lax.stop_gradient(state)

    def step_env(
        self,
        key: jax.Array,
        state: ShellGameEnvState,
        action: Union[int, float, jax.Array],
        params: EnvParams,
    ) -> Tuple[jax.Array, ShellGameEnvState, jax.Array, jax.Array, Dict[Any, Any]]:
        """Perform single timestep state transition."""
        action = jnp.asarray(action).astype(jnp.int32)
        draw_key, length_key = jax.random.split(key)
        go = state.phase_step >= state.cycle_swaps
        right = action == jnp.where(go, state.prize, state.food)
        reward = jnp.where(
            right,
            jnp.where(go, self.prize_reward, self.food_reward),
            self.penalty,
        ).astype(REWARD_DTYPE)
        first = state.guesses == 0
        outcome = jnp.where(
            go,
            jnp.where(
                right,
                jnp.where(first, FIRST_RIGHT, LATER_RIGHT),
                jnp.where(first, FIRST_WRONG, LATER_WRONG),
            ),
            jnp.where(right, COLLECTED, MISSED),
        )

        # A cue step always passes; the go phase lasts until the prize is found.
        phase_step = jnp.where(
            go, jnp.where(right, 0, state.phase_step), state.phase_step + 1
        ).astype(jnp.int32)
        # Finding the prize starts a cycle, of a length drawn afresh
        drawn = self._draw_length(length_key, jnp.asarray(state.time) + 1)
        cycle_swaps = jnp.where(go & right, drawn, state.cycle_swaps).astype(jnp.int32)
        new_cue_step = (phase_step < cycle_swaps) & (~go | right)
        cue, food = self._draw(draw_key)
        cue = jnp.where(new_cue_step, cue, state.cue)
        food = jnp.where(new_cue_step, food, state.food)
        prize = jnp.where(
            new_cue_step, apply_cue(self.cue_type, cue, state.prize), state.prize
        ).astype(jnp.int32)
        guesses = jnp.where(go & ~right, state.guesses + 1, 0).astype(jnp.int32)

        info = {
            "discount": self.discount(state, params),
            "biome_id": state.phase_step.astype(BIOME_ID_DTYPE),
            "object_collected_id": outcome.astype(ID_DTYPE),
            "biome_regret": jnp.zeros((), dtype=jnp.float32),
            "biome_rank": jnp.ones((), dtype=jnp.int32),
        }

        state = ShellGameEnvState(
            pos=self.hub,
            time=(state.time + 1).astype(jnp.int32),
            offset=state.offset,
            digestion_buffer=state.digestion_buffer,
            object_state=self._objects(phase_step < cycle_swaps, food, cue),
            biome_state=state.biome_state,
            prize=prize,
            cycle_swaps=cycle_swaps,
            phase_step=phase_step,
            food=food,
            cue=cue,
            guesses=guesses,
        )
        done = self.is_terminal(state, params)
        return (
            jax.lax.stop_gradient(self.get_obs(state, params)),
            jax.lax.stop_gradient(state),
            reward,
            done,
            info,
        )


ENV_ID = "ForagaxShellGame-v1"


def make(
    env_id: str = ENV_ID,
    observation_type: str = "color",
    aperture_size: Union[Tuple[int, int], int] = (5, 5),
    **kwargs: Any,
) -> ShellGameForagaxEnv:
    """Stand-in for foragax.registry.make(ENV_ID, ...)."""
    if observation_type not in ("object", "rgb", "color"):
        raise ValueError(f"Unknown observation_type: {observation_type}")
    return ShellGameForagaxEnv(
        name=env_id,
        observation_type=observation_type,
        aperture_size=aperture_size,
        **kwargs,
    )
