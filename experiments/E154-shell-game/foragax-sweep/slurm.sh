#!/bin/bash
# 400k-step sweep for E154, the Shell Game (src/environments/ShellGame.py), on
# fir's CPU nodes: 27 settings (entropy_coef x actor alpha x critic lr_scale)
# x 10 seeds = 270 runs per agent and condition, on the two one-cue conditions
# (swap-k1, absolute-k1). The eval's growing cycles start as exactly this task,
# and its 4M steps are 10 times the sweep, as in E147. Run from the repo root,
# on fir:
#   bash experiments/E154-shell-game/foragax-sweep/slurm.sh
# then, once every job has finished:
#   python experiments/E154-shell-game/foragax-sweep/select_hypers.py
#
# Conditions and agents are described in ../make_configs.py, which this runs
# first. A subset: CONDITIONS="swap-k1" AGENTS="BPTTActorCriticGRU_T16"
# A preview that submits nothing: bash .../slurm.sh --debug (prints the first
# job's script and stops). Runs that already have a result are not submitted.
#
# Packing. 4 runs to a core (one process, the runs vmapped), 3G a core:
# scripts/slurm.py then asks for 68 cores a config, one job each. Timed on a
# laptop core, a 2048-step update of 4 vmapped runs takes about 0.3 s (PPO),
# 0.8 s (gpide), 1.3 s (T-BPTT RTU) or 4 s (GRU, T = 64), so the sweep's 196
# updates take 1 to 13 minutes; the limit leaves room for fir's cores and for
# compilation.
#
# RTU-PPO (RealTimeActorCriticMLP, trained by RTRL) is not a CPU job: the same
# update took 13 minutes for 4 runs on that core, months for a sweep. It is
# left out unless asked for, and then goes to a GPU, 6 runs each as in E147:
#   GPU_AGENTS="RealTimeActorCriticMLP" AGENTS="" bash .../slurm.sh
# BPTTActorCriticMLP_T64 is the same network trained by backprop, on CPU.
set -eu
SWEEP=experiments/E154-shell-game/foragax-sweep
: "${CONDITIONS:=swap-k1 absolute-k1}"
: "${AGENTS:=ActorCriticMLP ActorCriticMLP-traces-obs ActorCriticMLP-gpide BPTTActorCriticMLP_T64 BPTTActorCriticGRU_T4 BPTTActorCriticGRU_T16 BPTTActorCriticGRU_T64}"
: "${GPU_AGENTS=}"
: "${RUNS:=10}"

python experiments/E154-shell-game/make_configs.py > /dev/null

for name in $CONDITIONS; do
    for agent in $AGENTS; do
        python scripts/slurm.py --cluster clusters/fir-cpu.json --tasks 4 --time "${TIME:-02:00:00}" --runs "$RUNS" --force --entry src/rtu_ppo.py -e $SWEEP/ForagaxShellGame-v1-$name/5/$agent.json "$@"
    done
    for agent in $GPU_AGENTS; do
        python scripts/slurm.py --cluster clusters/fir-gpu-vmap-32G.json --tasks 6 --time "${TIME_GPU:-02:00:00}" --runs "$RUNS" --force --entry src/rtu_ppo.py -e $SWEEP/ForagaxShellGame-v1-$name/5/$agent.json "$@"
    done
done
