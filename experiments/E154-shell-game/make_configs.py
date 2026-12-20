"""Writes the E154 sweep configs and eval config templates.

E154 asks where a memory has to be learned. In E147 to E149 a frozen RTU and
fixed input traces did as well as a trained RTU: what those tasks ask of a
memory (how far the agent has walked, which patch paid lately) is a decaying
sum of its inputs. The Shell Game (src/environments/ShellGame.py) asks for an
update that depends on what the memory already holds: a prize sits in one of
four rooms, cues say which two rooms have swapped, and after `swaps` cues the
agent has to enter the prize's room.

Conditions, one directory each (ForagaxShellGame-v1-<cue>-k<swaps>):
    swap-k1, -k4, -k16, -k64      the test: the cue is the swap
    absolute-k1, -k4, -k16, -k64  the control: the cue is the prize's new room,
                                  so only the last cue has to be kept
    swap-k1to16, absolute-k1to16  each cycle has 1 to 16 cues, drawn afresh.
                                  Added after the first sweep: at a fixed 4
                                  cues or more no agent left chance on "swap"
                                  in 400k steps, the GRUs included, while all
                                  with a memory learned one swap. Short cycles
                                  give the signal to learn from; accuracy.py
                                  reports the long ones separately.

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
                                 windows of 4, 16 and 64 steps
A cycle is swaps + 1 steps or more, so the three GRU windows are shorter than,
about as long as, and longer than a cycle at k4 and k16; every window covers a
cycle at k1 and none does at k64 (64 is the longest window a 2048-step rollout
cut into 32 minibatches allows).

The frozen agents (<agent>-frozen: freeze_rtu = "all", every parameter of the
RTUs or GRUs left at its initial value) have no sweep. Each is evaluated at the
hypers selected for its plain agent on the same condition, with the same seeds,
so the two differ only in what the optimizer may change. Their configs are
written once foragax-sweep/process_hypers.sh has filled the plain agent's eval
config: run this script again then (foragax/slurm.sh does).

Run from the repo root:
    python experiments/E154-shell-game/make_configs.py
The eval templates are written only if missing, so hypers already selected by
foragax-sweep/hypers.py are not overwritten.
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

CUES = ["swap", "absolute"]
SWAPS = [1, 4, 16, 64]
CONDITIONS = {
    f"{cue}-k{swaps}": {"cue": cue, "swaps": swaps} for cue in CUES for swaps in SWAPS
}
# Cycles of 1 to 16 cues
CONDITIONS.update(
    {f"{cue}-k1to16": {"cue": cue, "swaps": 16, "swaps_min": 1} for cue in CUES}
)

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


def swept(value):
    """True if a config value still holds a sweep list."""
    if isinstance(value, dict):
        return any(swept(v) for v in value.values())
    return isinstance(value, list)


def frozen_configs(condition):
    """(agent name, eval config) of every frozen agent whose plain agent has
    selected hypers on this condition, and the names of the rest."""
    ready, waiting = [], []
    directory = ROOT / "foragax" / f"{ENV_ID}-{condition}" / str(FOV)
    for base in FROZEN_AGENTS:
        agent = f"{base}-frozen"
        config = json.loads((directory / f"{base}.json").read_text())
        if swept(config["metaParameters"]):
            waiting.append(agent)
            continue
        config["agent"] = agent
        config["metaParameters"]["freeze_rtu"] = "all"
        ready.append((agent, config))
    return ready, waiting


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
            config["metaParameters"]["experiment"]["seed_offset"] = 1_000_000
            write(ROOT / "foragax-sweep" / directory / str(FOV) / f"{agent}.json", config)

            # hypers.py fills the swept values into this file
            config["total_steps"] = EVAL_STEPS
            config["metaParameters"]["experiment"]["seed_offset"] = 0
            write(
                ROOT / "foragax" / directory / str(FOV) / f"{agent}.json",
                config,
                overwrite=False,
            )
    print(" ".join(f"{ENV_ID}-{condition}" for condition in CONDITIONS))

    # No sweep: the eval config only, rewritten every time so that it follows
    # the plain agent's selected hypers.
    for condition in CONDITIONS:
        ready, waiting = frozen_configs(condition)
        for agent, config in ready:
            write(ROOT / "foragax" / f"{ENV_ID}-{condition}" / str(FOV) / f"{agent}.json", config)
        print(f"{condition}: {len(ready)} frozen configs written", end="")
        print(f", waiting for the plain agent's hypers: {' '.join(waiting)}" if waiting else "")


if __name__ == "__main__":
    main()
