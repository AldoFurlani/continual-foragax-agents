"""Writes the E147 sweep configs, eval config templates and Random baselines.

Every agent config is E146's sweep config (the paper's XFinal one) with only
the environment block and the run length changed. Run from the repo root:
    python experiments/E147-blind-path/make_configs.py
The eval templates are written only if missing, so hypers already selected by
foragax-sweep/hypers.py are not overwritten.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
E146 = ROOT.parent / "E146-timed-morel/foragax-sweep/ForagaxTimedMorel-v1-k1/5"

ENV_ID = "ForagaxBlindPath-v1"
FOV = 5
SWEEP_STEPS = 200_000  # 10% of the eval
EVAL_STEPS = 2_000_000
AGENTS = ["DQN", "DRQN", "ActorCriticMLP", "RealTimeActorCriticMLP"]

# goal_in = cells in from the door, goal_down = rows down from it
TASKS = {
    "straight": {"goal_in": 4, "goal_down": 0},
    "near2": {"goal_in": 2, "goal_down": 2},
    "turn2": {"goal_in": 4, "goal_down": 2},
    "turn4": {"goal_in": 4, "goal_down": 4},
    "moving-k1": {"goal_in": 4, "goal_down": 4, "goal_move_every": 1},
    "moving-k10": {"goal_in": 4, "goal_down": 4, "goal_move_every": 10},
    "moving-k1000": {"goal_in": 4, "goal_down": 4, "goal_move_every": 1000},
}
# Tasks that also get the two controls: no fog, and fog + position input
CONTROLLED = ["turn2", "turn4", "moving-k10"]

CONDITIONS = {name: {"fog": True, **task} for name, task in TASKS.items()}
for name in CONTROLLED:
    CONDITIONS[f"{name}-no-fog"] = {"fog": False, **TASKS[name]}
    CONDITIONS[f"{name}-pos"] = {"fog": True, "position_input": True, **TASKS[name]}


def environment(condition):
    return {
        "env_id": ENV_ID,
        "aperture_size": FOV,
        "observation_type": "color",
        **CONDITIONS[condition],
    }


def write(path, config, overwrite=True):
    if path.exists() and not overwrite:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=4) + "\n")


def main():
    for condition in CONDITIONS:
        directory = f"{ENV_ID}-{condition}"
        for agent in AGENTS:
            config = json.loads((E146 / f"{agent}.json").read_text())
            config["metaParameters"]["environment"] = environment(condition)

            config["total_steps"] = SWEEP_STEPS
            write(ROOT / "foragax-sweep" / directory / str(FOV) / f"{agent}.json", config)

            # hypers.py fills the swept values into this file
            config["total_steps"] = EVAL_STEPS
            config["metaParameters"]["experiment"]["seed_offset"] = 0
            write(
                ROOT / "foragax" / directory / str(FOV) / f"{agent}.json",
                config,
                overwrite=False,
            )

        # Random behaves the same with or without fog or the position input
        if condition in TASKS:
            write(
                ROOT / "foragax" / directory / "Baselines" / "Random.json",
                {
                    "agent": "Random",
                    "problem": "Foragax",
                    "total_steps": EVAL_STEPS,
                    "episode_cutoff": -1,
                    "metaParameters": {
                        "environment": environment(condition),
                        "experiment": {"seed_offset": 0},
                    },
                },
            )
    print(" ".join(f"{ENV_ID}-{condition}" for condition in CONDITIONS))


if __name__ == "__main__":
    main()
