"""Writes the E154 sweep configs.

E154 asks where a memory has to be learned. In E147 to E149 a frozen RTU and
fixed input traces did as well as a trained RTU: what those tasks ask of a
memory (how far the agent has walked, which patch paid lately) is a decaying
sum of its inputs. The Shell Game (src/environments/ShellGame.py) asks for an
update that depends on what the memory already holds: a prize sits in one of
four rooms, cues say which two rooms have swapped, and at the end of a cycle of
cues the agent has to enter the prize's room.

Conditions, one directory each (ForagaxShellGame-v1-<name>):
    swap-grow16      the test: the cue is the swap, so it has to be applied to
                     a remembered room
    absolute-grow16  the control: the cue is the prize's new room, so only the
                     last cue has to be kept. The same stream of cues with
                     nothing to follow.
Both are 4M steps in which the longest cycle doubles every 800k steps, from 1
cue to 16, each cycle's length drawn from 1 up to the longest.
(Fixed cycles came first. At 4, 16 and 64 cues a cycle every agent stayed at
chance on "swap" over 400k steps, the GRUs included, though all with a memory
learned one swap and all kept an absolute cue for 64 steps: with four swaps to
follow before any reward, following some of them hardly pays. Hence the
growing cycles.)

The sweep is the full 4M steps, not its first tenth as in E147: 27 settings
(entropy_coef x actor alpha x critic lr_scale) x 10 seeds for every agent. The
question here is whether an agent can come to follow the prize at all, so each
agent is given the setting that does best at the end of the run
(foragax-sweep/select_hypers.py), and a failure is a failure at all 27. The
selected setting is then run on 30 new seeds (foragax/).

Agents. Every config is E146's sweep config (the paper's XFinal one) or E142's
T-BPTT one, with the environment block and the run length changed:
    ActorCriticMLP               PPO, no memory
    ActorCriticMLP-traces-obs    PPO given decaying averages of its inputs
    ActorCriticMLP-gpide         the same through the GPIDE encoder
    RealTimeActorCriticMLP       RTU-PPO, trained by RTRL (not in the default
                                 sweep: see foragax-sweep/slurm.sh)
    BPTTActorCriticMLP_T<n>      RTU-PPO's network, trained by T-BPTT, at the same
                                 windows as the GRU (4 and 16 added after the
                                 first sweep, in which only 64 was run)
    BPTTActorCriticGRU_T<n>      the same network with a GRU in place of each
                                 RTU (src/algorithms/nn/BPTTACGRU.py), at
                                 windows of 4, 16 and 64 steps (64 is the
                                 longest a 2048-step rollout cut into 32
                                 minibatches allows)
    <agent>-frozen               an RTU or GRU agent with every parameter of
                                 its RTUs or GRUs left at its initial value
                                 (freeze_rtu = "all"). Swept like the others,
                                 so that a frozen memory is not held to
                                 settings chosen for a trained one.

Order of work, from the repo root:
    python experiments/E154-shell-game/make_configs.py        sweep configs
    bash experiments/E154-shell-game/foragax-sweep/slurm.sh   the sweep
    python experiments/E154-shell-game/foragax-sweep/select_hypers.py
        writes foragax/<condition>/5/<agent>.json at the selected setting
    bash experiments/E154-shell-game/foragax/slurm.sh         30 new seeds
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
E146 = ROOT.parent / "E146-timed-morel/foragax-sweep/ForagaxTimedMorel-v1-k1/5"
E142 = ROOT.parent / "E142-bptt/foragax-sweep/ForagaxSquareWaveTwoBiome-v11/9"

ENV_ID = "ForagaxShellGame-v1"
FOV = 5
STEPS = 4_000_000  # the sweep and the eval
GROW_EVERY = 800_000  # 5 stages: cycles of up to 1, 2, 4, 8, 16 cues

CONDITIONS = {
    f"{cue}-grow16": {"cue": cue, "swaps": 16, "swaps_min": 1, "grow_every": GROW_EVERY}
    for cue in ["swap", "absolute"]
}

# T-BPTT windows; each must divide rollout_steps (2048), and num_mini_batch
# (32) must divide the number of windows in a rollout.
RTU_WINDOWS = [4, 16, 64]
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


def environment(condition):
    return {
        "env_id": ENV_ID,
        "aperture_size": FOV,
        "observation_type": "color",
        **CONDITIONS[condition],
    }


def sweep_dir(condition):
    return ROOT / "foragax-sweep" / f"{ENV_ID}-{condition}" / str(FOV)


def eval_dir(condition):
    return ROOT / "foragax" / f"{ENV_ID}-{condition}" / str(FOV)


def plain_configs():
    """(agent name, sweep config) for every agent that trains its memory, and
    for those that have none."""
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


def agent_configs():
    """(agent name, sweep config) for every agent, the frozen ones included."""
    for agent, config in plain_configs():
        yield agent, config
        if agent.startswith(("RealTime", "BPTT")):
            frozen = json.loads(json.dumps(config))
            frozen["agent"] = f"{agent}-frozen"
            frozen["metaParameters"]["freeze_rtu"] = "all"
            yield frozen["agent"], frozen


AGENTS = [agent for agent, _ in agent_configs()]


def write(path, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=4) + "\n")


def main():
    for condition in CONDITIONS:
        for agent, config in agent_configs():
            config["metaParameters"]["environment"] = environment(condition)
            config["total_steps"] = STEPS
            config["metaParameters"]["experiment"]["seed_offset"] = 1_000_000
            write(sweep_dir(condition) / f"{agent}.json", config)
    print(" ".join(f"{ENV_ID}-{condition}" for condition in CONDITIONS))


if __name__ == "__main__":
    main()
