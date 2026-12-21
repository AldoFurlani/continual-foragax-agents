"""Writes the E154 sweep configs and eval configs.

E154 asks where a memory has to be learned. In E147 to E149 a frozen RTU and
fixed input traces did as well as a trained RTU: what those tasks ask of a
memory (how far the agent has walked, which patch paid lately) is a decaying
sum of its inputs. The Shell Game (src/environments/ShellGame.py) asks for an
update that depends on what the memory already holds: a prize sits in one of
four rooms, cues say which two rooms have swapped, and at the end of a cycle of
cues the agent has to enter the prize's room.

Two cues, the test and its control:
    swap      the cue is the swap, so it has to be applied to a remembered room
    absolute  the cue is the prize's new room, so only the last cue has to be
              kept: the same stream of cues with nothing to follow

Conditions, one directory each (ForagaxShellGame-v1-<cue>-<name>):
    k1      every cycle has one cue. The sweep: 400k steps.
    grow16  the eval: 4M steps in which the longest cycle doubles every 800k
            steps, from 1 cue to 16, each cycle's length drawn from 1 up to the
            longest. Its first 800k steps are k1, so it has no sweep of its
            own: every agent runs it at the hypers selected on k1, the first
            tenth of the run.
(A first sweep, at a fixed 4, 16 and 64 cues a cycle, left every agent at
chance on "swap", the GRUs included, though all with a memory learned one swap
and all kept an absolute cue for 64 steps: with four swaps to follow before any
reward, following some of them hardly pays. Hence the growing cycles.)

Agents. Every config is E146's sweep config (the paper's XFinal one) or E142's
T-BPTT one, with the environment block and the run length changed:
    ActorCriticMLP               PPO, no memory
    ActorCriticMLP-traces-obs    PPO given decaying averages of its inputs
    ActorCriticMLP-gpide         the same through the GPIDE encoder
    RealTimeActorCriticMLP       RTU-PPO, trained by RTRL (configs written, but
                                 too slow for a CPU: see foragax-sweep/slurm.sh)
    BPTTActorCriticMLP_T64       RTU-PPO's network, trained by T-BPTT
    BPTTActorCriticGRU_T<n>      the same network with a GRU in place of each
                                 RTU (src/algorithms/nn/BPTTACGRU.py), at
                                 windows of 4, 16 and 64 steps (64 is the
                                 longest a 2048-step rollout cut into 32
                                 minibatches allows)

The frozen agents (<agent>-frozen: freeze_rtu = "all", every parameter of the
RTUs or GRUs left at its initial value) run at the plain agent's hypers, with
the same seeds, so the two differ only in what the optimizer may change.

Order of work, from the repo root:
    python experiments/E154-shell-game/make_configs.py        sweep configs
    bash experiments/E154-shell-game/foragax-sweep/slurm.sh   the k1 sweep
    python experiments/E154-shell-game/foragax-sweep/select_hypers.py
        fills foragax/<cue>-k1/5/<agent>.json with the selected hypers and
        runs this script again, which then writes the grow16 and frozen configs
    bash experiments/E154-shell-game/foragax/slurm.sh         the eval
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
E146 = ROOT.parent / "E146-timed-morel/foragax-sweep/ForagaxTimedMorel-v1-k1/5"
E142 = ROOT.parent / "E142-bptt/foragax-sweep/ForagaxSquareWaveTwoBiome-v11/9"

ENV_ID = "ForagaxShellGame-v1"
FOV = 5
SWEEP_STEPS = 400_000  # 10% of the eval
EVAL_STEPS = 4_000_000
GROW_EVERY = 800_000  # 5 stages in the eval: cycles of up to 1, 2, 4, 8, 16 cues

CUES = ["swap", "absolute"]
# Swept, and the source of every other condition's hypers
SWEEP_CONDITIONS = {f"{cue}-k1": {"cue": cue, "swaps": 1} for cue in CUES}
# condition -> (environment, the swept condition whose hypers it takes)
GROW_CONDITIONS = {
    f"{cue}-grow16": (
        {"cue": cue, "swaps": 16, "swaps_min": 1, "grow_every": GROW_EVERY},
        f"{cue}-k1",
    )
    for cue in CUES
}
CONDITIONS = {**SWEEP_CONDITIONS, **{name: env for name, (env, _) in GROW_CONDITIONS.items()}}

# T-BPTT windows; each must divide rollout_steps (2048), and num_mini_batch
# (32) must divide the number of windows in a rollout.
RTU_WINDOWS = [64]
GRU_WINDOWS = [4, 16, 64]
# One state vector per GRU. An RTU of d_hidden 512 keeps 1024 numbers, so the
# GRU is given the smaller memory of the two.
GRU_D_HIDDEN = 256

# Input traces as in E147 and E149: horizons of about 2, 10, 30, 100 and 300
# steps (a string, since a list in a config is a sweep). Only the variants that
# trace the observation: the cues are in it, so traces of the action and reward
# alone never see them.
TRACE_DECAYS = "0.5,0.9,0.97,0.99,0.997"
TRACE_AGENTS = {
    "traces-obs": {"inputs": "action_reward_obs", "decays": TRACE_DECAYS},
    "gpide": {
        "inputs": "action_reward_obs",
        "decays": "0,0.1,0.5,0.75,0.9",
        "sum_window": 64,
        "encoder": "gpide",
    },
}

FROZEN_AGENTS = (
    ["RealTimeActorCriticMLP"]
    + [f"BPTTActorCriticMLP_T{t}" for t in RTU_WINDOWS]
    + [f"BPTTActorCriticGRU_T{t}" for t in GRU_WINDOWS]
)


def environment(condition):
    return {
        "env_id": ENV_ID,
        "aperture_size": FOV,
        "observation_type": "color",
        **CONDITIONS[condition],
    }


def eval_dir(condition):
    return ROOT / "foragax" / f"{ENV_ID}-{condition}" / str(FOV)


def agent_configs():
    """(agent name, sweep config) for every swept agent."""
    for agent in ["ActorCriticMLP", "RealTimeActorCriticMLP"]:
        yield agent, json.loads((E146 / f"{agent}.json").read_text())
    for tag, traces in TRACE_AGENTS.items():
        config = json.loads((E146 / "ActorCriticMLP.json").read_text())
        config["agent"] = f"ActorCriticMLP-{tag}"
        config["metaParameters"]["input_traces"] = traces
        yield config["agent"], config
    for window in RTU_WINDOWS:
        config = json.loads((E142 / "BPTTActorCriticMLP_T16.json").read_text())
        config["agent"] = f"BPTTActorCriticMLP_T{window}"
        config["metaParameters"]["seq_len"] = window
        yield config["agent"], config
    for window in GRU_WINDOWS:
        config = json.loads((E142 / "BPTTActorCriticMLP_T16.json").read_text())
        config["agent"] = f"BPTTActorCriticGRU_T{window}"
        config["metaParameters"]["seq_len"] = window
        config["metaParameters"]["representation"]["d_hidden"] = GRU_D_HIDDEN
        yield config["agent"], config


AGENTS = [agent for agent, _ in agent_configs()]


def swept(value):
    """True if a config value still holds a sweep list."""
    if isinstance(value, dict):
        return any(swept(v) for v in value.values())
    return isinstance(value, list)


def selected(path):
    """The config at ``path`` if it exists and its hypers have been selected."""
    if not path.exists():
        return None
    config = json.loads(path.read_text())
    return None if swept(config["metaParameters"]) else config


def write(path, config, overwrite=True):
    if path.exists() and not overwrite:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=4) + "\n")


def main():
    for condition in SWEEP_CONDITIONS:
        directory = f"{ENV_ID}-{condition}"
        for agent, config in agent_configs():
            config["metaParameters"]["environment"] = environment(condition)

            config["total_steps"] = SWEEP_STEPS
            config["metaParameters"]["experiment"]["seed_offset"] = 1_000_000
            write(ROOT / "foragax-sweep" / directory / str(FOV) / f"{agent}.json", config)

            # select_hypers.py fills the swept values into this file
            config["total_steps"] = EVAL_STEPS
            config["metaParameters"]["experiment"]["seed_offset"] = 0
            write(eval_dir(condition) / f"{agent}.json", config, overwrite=False)

    # The growing conditions: the swept condition's eval config, on another
    # environment. Rewritten every time, so that it follows the selection.
    for condition, (_, source) in GROW_CONDITIONS.items():
        ready, waiting = 0, []
        for agent in AGENTS:
            config = selected(eval_dir(source) / f"{agent}.json")
            if config is None:
                waiting.append(agent)
                continue
            config["metaParameters"]["environment"] = environment(condition)
            write(eval_dir(condition) / f"{agent}.json", config)
            ready += 1
        print(f"{condition}: {ready} configs written at the hypers of {source}", end="")
        print(f", waiting for its hypers: {' '.join(waiting)}" if waiting else "")

    # The frozen agents, on every condition: the plain agent's eval config plus
    # freeze_rtu.
    for condition in CONDITIONS:
        ready, waiting = 0, []
        for base in FROZEN_AGENTS:
            config = selected(eval_dir(condition) / f"{base}.json")
            if config is None:
                waiting.append(f"{base}-frozen")
                continue
            config["agent"] = f"{base}-frozen"
            config["metaParameters"]["freeze_rtu"] = "all"
            write(eval_dir(condition) / f"{base}-frozen.json", config)
            ready += 1
        print(f"{condition}: {ready} frozen configs written", end="")
        print(f", waiting for the plain agent's hypers: {' '.join(waiting)}" if waiting else "")


if __name__ == "__main__":
    main()
