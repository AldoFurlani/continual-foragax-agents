"""Writes the E147 sweep configs, eval config templates and Random baselines.

Every agent config is E146's sweep config (the paper's XFinal one) with only
the environment block and the run length changed. The T-BPTT agents are E142's
BPTTActorCriticMLP config (RTU-PPO's architecture, trained by backprop through
a window of seq_len steps), one fixed window each. Run from the repo root:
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
E142 = ROOT.parent / "E142-bptt/foragax-sweep/ForagaxSquareWaveTwoBiome-v11/9"
# T-BPTT windows; each must divide rollout_steps. The walks are 4 to 24 steps.
# 1 is the floor (no gradient through earlier steps): in a 100k-step local run
# on turn4 even T=1 reached ~0.11 of the best 0.125, as did 4 and 16, so the
# RTU's state carries the path without being trained through time.
BPTT_WINDOWS = [1, 4, 8, 16, 32]
# Steps between logs of rtu_r_mean / rtu_r_max, for the agents with an RTU:
# the mean and the largest eigenvalue magnitude of the RTU's recurrent matrix
# (each unit is a rotation scaled by r, so its eigenvalues have magnitude r).
# 2048 = one rollout, so every update is logged.
R_STATS_FREQ = 2048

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
# Longer paths, in a larger fog (15 x 25) so that only the distance changes
# between them: 12, 16 and 24 steps.
LARGE = {"fog_width": 15, "height": 25}
TASKS.update(
    {
        "long12": {"goal_in": 6, "goal_down": 6, **LARGE},
        "long16": {"goal_in": 8, "goal_down": 8, **LARGE},
        "long24": {"goal_in": 12, "goal_down": 12, **LARGE},
    }
)
# Tasks that also get the two controls: no fog, and fog + position input
CONTROLLED = ["turn2", "turn4", "moving-k10", "long12", "long16", "long24"]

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


def agent_configs():
    """(agent name, sweep config) for every agent."""
    for agent in AGENTS:
        config = json.loads((E146 / f"{agent}.json").read_text())
        if agent.startswith("RealTime"):
            config["metaParameters"]["experiment"]["r_stats_freq"] = R_STATS_FREQ
        yield agent, config
    for window in BPTT_WINDOWS:
        agent = f"BPTTActorCriticMLP_T{window}"
        config = json.loads((E142 / "BPTTActorCriticMLP_T16.json").read_text())
        config["agent"] = agent
        config["metaParameters"]["seq_len"] = window
        config["metaParameters"]["experiment"]["r_stats_freq"] = R_STATS_FREQ
        yield agent, config


def write(path, config, overwrite=True):
    if path.exists() and not overwrite:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=4) + "\n")


def main():
    for condition in CONDITIONS:
        directory = f"{ENV_ID}-{condition}"
        for agent, config in agent_configs():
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
