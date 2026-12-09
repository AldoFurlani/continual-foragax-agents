"""Writes the configs of E148, the frozen-RTU experiment on the other
environments (E147 ran it on the Blind Path).

A frozen-RTU agent is an RTU agent with RTU parameters left at their initial
values, actor and critic (freeze_rtu in src/rtu_ppo.py):
    <agent>-frozen      all of them: r, theta and the input weights
    <agent>-frozen-rec  only the decay r and rotation theta
It has no sweep. Its config is its plain agent's eval config (the "twin": same
hypers, same seeds, same length) plus freeze_rtu, written NEXT TO the twin, so
that both land in the same results directory and data.parquet:

    ForagaxBig-v5         RealTimeActorCriticConv (E141), BPTTActorCriticConv_T1,
                          _T2 (the best window there) and _T16 (E142), FOV 9
    ForagaxTimedMorel-v1  RealTimeActorCriticMLP on E146's four conditions
    ForagaxSquareWaveTwoBiome-v11
                          BPTTActorCriticMLP_T1, _T16 and _T32 (E142), and
                          RealTimeActorCriticMLP in this experiment, FOV 9

A twin that is missing or still holds sweep lists has no selected hypers here:
its frozen configs are not written and it is listed as waiting. E146's eval
configs exist only where process_hypers.sh has been run (the cluster).

RTU-PPO's eval on ForagaxSquareWaveTwoBiome-v11 is the paper's (XFinal). So as
not to add agents to that experiment, its eval config is copied here, with its
selected hypers, and the plain agent is run again next to its frozen ones. The
copy also logs rtu_r_mean and rtu_r_max, as E142's agents do.

Run from the repo root:
    python experiments/E148-frozen-rtu/make_configs.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT.parent

# Agent suffix -> freeze_rtu
FROZEN_MODES = {"frozen": "all", "frozen-rec": "recurrence"}

# Eval configs of the plain agents, relative to experiments/
TWINS = [
    "E141-unending-forager/foragax/ForagaxBig-v5/9/RealTimeActorCriticConv.json",
    "E142-bptt/foragax/ForagaxBig-v5/9/BPTTActorCriticConv_T1.json",
    "E142-bptt/foragax/ForagaxBig-v5/9/BPTTActorCriticConv_T2.json",
    "E142-bptt/foragax/ForagaxBig-v5/9/BPTTActorCriticConv_T16.json",
    "E146-timed-morel/foragax/ForagaxTimedMorel-v1-no-fog/17/RealTimeActorCriticMLP.json",
    "E146-timed-morel/foragax/ForagaxTimedMorel-v1-k1/5/RealTimeActorCriticMLP.json",
    "E146-timed-morel/foragax/ForagaxTimedMorel-v1-k1250/5/RealTimeActorCriticMLP.json",
    "E146-timed-morel/foragax/ForagaxTimedMorel-v1-fixed/5/RealTimeActorCriticMLP.json",
    "E142-bptt/foragax/ForagaxSquareWaveTwoBiome-v11/9/BPTTActorCriticMLP_T1.json",
    "E142-bptt/foragax/ForagaxSquareWaveTwoBiome-v11/9/BPTTActorCriticMLP_T16.json",
    "E142-bptt/foragax/ForagaxSquareWaveTwoBiome-v11/9/BPTTActorCriticMLP_T32.json",
    "E148-frozen-rtu/foragax/ForagaxSquareWaveTwoBiome-v11/9/RealTimeActorCriticMLP.json",
]

# The paper's RTU-PPO eval config on ForagaxSquareWaveTwoBiome-v11, copied here
SQUARE_WAVE = "foragax/ForagaxSquareWaveTwoBiome-v11/9/RealTimeActorCriticMLP.json"
R_STATS_FREQ = 100_000  # E142's


def swept(value):
    """True if a config value still holds a sweep list."""
    if isinstance(value, dict):
        return any(swept(v) for v in value.values())
    return isinstance(value, list)


def write(path, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=4) + "\n")


def main():
    config = json.loads((EXPERIMENTS / "XFinal" / SQUARE_WAVE).read_text())
    config["metaParameters"]["experiment"]["r_stats_freq"] = R_STATS_FREQ
    write(ROOT / SQUARE_WAVE, config)

    for twin in TWINS:
        path = EXPERIMENTS / twin
        names = {f"{path.stem}-{tag}": mode for tag, mode in FROZEN_MODES.items()}
        if not path.exists() or swept(json.loads(path.read_text())["metaParameters"]):
            print(f"WAITING for the plain agent's hypers: {twin}")
            continue
        for name, mode in names.items():
            config = json.loads(path.read_text())
            config["agent"] = name
            config["metaParameters"]["freeze_rtu"] = mode
            write(path.with_name(f"{name}.json"), config)
        print(f"written: {path.parent.relative_to(EXPERIMENTS)}/{{{','.join(names)}}}.json")


if __name__ == "__main__":
    main()
