"""Writes the configs of E149: the input-trace agents of E147 on
ForagaxSquareWaveTwoBiome-v11 and ForagaxBig-v5.

An input-trace agent is PPO, with no recurrent layer, given decaying averages
of its own inputs at five fixed time scales ("Input traces" in
src/rtu_ppo.py). Nothing in its memory is learned.
    <PPO agent>-traces      traces of the last action and reward
    <PPO agent>-traces-obs  and of the observation and its change
    <PPO agent>-gpide       the paper's encoder: its smoothing rates, the sum
                            of the last 64 inputs, and a learned projection,
                            normalisation and decoder (see GPIDE below)
(E147's -traces-reset keeps sums since the last reward: built for the Blind
Path, where a reward ends a walk. Not run here.)

ForagaxSquareWaveTwoBiome-v11, FOV 9: ActorCriticMLP, with the paper's
(XFinal's) PPO sweep config. The plain PPO eval config is XFinal's, with its
selected hypers, run again here next to the trace agents.

ForagaxBig-v5, FOV 9: ActorCriticConv, RTU-PPO Conv's network without the RTU,
with E141's sweep config. No plain conv PPO had been run on this setting of the
environment, so ActorCriticConv itself is swept here too.

Sweeps are 1M steps (10% of the 10M eval). An eval template is written only if
missing, so hypers selected by foragax-sweep/hypers.py are kept. Run from the
repo root:
    python experiments/E149-input-traces/make_configs.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT.parent

SWEEP_STEPS = 1_000_000  # 10% of the eval
EVAL_STEPS = 10_000_000
# Horizons of about 2, 10, 30, 100 and 300 steps (a string, since a list in a
# config is a sweep).
TRACE_DECAYS = "0.5,0.9,0.97,0.99,0.997"
TRACE_AGENTS = {
    "traces": {"inputs": "action_reward"},
    "traces-obs": {"inputs": "action_reward_obs"},
}

# GPIDE as in the paper (Char & Schneider, 2023), its exponential-smoothing and
# summation heads: smoothing weights 1, 0.9, 0.5, 0.25 and 0.1 on the new input
# (decays 0 to 0.9; decay 0 is the input itself, so the change in observation
# enters unsmoothed, the "D" of PID) and the sum of the last 64 inputs. Each
# head is projected by a learned linear layer, normalised, and the heads are
# decoded together (src/algorithms/nn/trace_encoder.py).
GPIDE = {
    "inputs": "action_reward_obs",
    "decays": "0,0.1,0.5,0.75,0.9",
    "sum_window": 64,
    "encoder": "gpide",
}

SQUARE_WAVE = "ForagaxSquareWaveTwoBiome-v11/9"
BIG = "ForagaxBig-v5/9"


def write(path, config, overwrite=True):
    if path.exists() and not overwrite:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=4) + "\n")


def write_agent(directory, config):
    """The sweep config, and the eval template that hypers.py fills."""
    name = f"{config['agent']}.json"
    config["total_steps"] = SWEEP_STEPS
    config["metaParameters"]["experiment"]["seed_offset"] = 1_000_000
    write(ROOT / "foragax-sweep" / directory / name, config)
    config["total_steps"] = EVAL_STEPS
    config["metaParameters"]["experiment"]["seed_offset"] = 0
    write(ROOT / "foragax" / directory / name, config, overwrite=False)


def with_traces(config, tag):
    config = json.loads(json.dumps(config))
    config["agent"] = f"{config['agent']}-{tag}"
    if tag == "gpide":
        config["metaParameters"]["input_traces"] = GPIDE
    else:
        config["metaParameters"]["input_traces"] = {**TRACE_AGENTS[tag], "decays": TRACE_DECAYS}
    return config


def main():
    # SquareWave: the paper's PPO
    xfinal = EXPERIMENTS / "XFinal"
    ppo = json.loads((xfinal / "foragax-sweep" / SQUARE_WAVE / "ActorCriticMLP.json").read_text())
    for tag in [*TRACE_AGENTS, "gpide"]:
        write_agent(SQUARE_WAVE, with_traces(ppo, tag))
    tuned = (xfinal / "foragax" / SQUARE_WAVE / "ActorCriticMLP.json").read_text()
    write(ROOT / "foragax" / SQUARE_WAVE / "ActorCriticMLP.json", json.loads(tuned))

    # Big: RTU-PPO Conv's config, for the network without the RTU
    conv = json.loads(
        (EXPERIMENTS / "E141-unending-forager/foragax-sweep" / BIG / "RealTimeActorCriticConv.json").read_text()
    )
    conv["agent"] = "ActorCriticConv"
    write_agent(BIG, json.loads(json.dumps(conv)))
    for tag in [*TRACE_AGENTS, "gpide"]:
        write_agent(BIG, with_traces(conv, tag))


if __name__ == "__main__":
    main()
