#!/bin/bash
# The sweep for E154, the Shell Game (src/environments/ShellGame.py), on fir's
# CPU nodes: 27 settings (entropy_coef x actor alpha x critic lr_scale) x 10
# seeds = 270 runs of the full 4M steps, per agent and condition. Run from the
# repo root, on fir:
#   bash experiments/E154-shell-game/foragax-sweep/slurm.sh
# then, once every job has finished:
#   python experiments/E154-shell-game/foragax/accuracy.py --sweep
#   python experiments/E154-shell-game/foragax-sweep/select_hypers.py
#
# Conditions and agents are described in ../make_configs.py, which this runs
# first. A subset: CONDITIONS="swap-grow16" AGENTS="BPTTActorCriticGRU_T16"
# A preview that submits nothing: bash .../slurm.sh --debug (prints the first
# job's script and stops). Runs that already have a result are not submitted,
# so running this again resubmits only what failed or timed out.
#
# Packing. 4 runs to a core (one process, the runs vmapped), 3G a core:
# scripts/slurm.py then asks for 68 cores a config, one job each, 22 jobs.
# Timed on a laptop core, the 1954 updates of 4 vmapped runs take about 10
# minutes (PPO), 25 (gpide), 40 (T-BPTT RTU) or 2.2 hours (GRU, T = 64). The
# limit allows several times that for fir's cores, 68 processes sharing a
# node, and compilation; a run cut off by it starts again from step 0, so
# raise TIME rather than resubmitting as is.
#
# RTU-PPO (RealTimeActorCriticMLP, trained by RTRL) and its frozen twin are
# left out unless asked for, as are the RTU's T-BPTT windows of 4 and 16
# (BPTTActorCriticMLP_T4, _T16 and their -frozen twins; name them in AGENTS).
# RTRL keeps every step's traces for the rollout, about 5 GB a run, so it gets
# a core and 8 GB to itself (clusters/fir-cpu-8G.json):
#   RTRL_AGENTS="RealTimeActorCriticMLP RealTimeActorCriticMLP-frozen" AGENTS="" bash .../slurm.sh
# On one laptop thread an update took 1 s, 33 minutes for the 4M steps, so
# about 2 hours on fir; not yet timed there. (An earlier note here put RTRL at
# 13 minutes an update and off the CPU; that figure was wrong.)
# GPU_AGENTS sends agents to a GPU instead, 6 runs each as in E147.
set -eu
SWEEP=experiments/E154-shell-game/foragax-sweep
: "${CONDITIONS:=swap-grow16 absolute-grow16}"
: "${AGENTS:=ActorCriticMLP ActorCriticMLP-traces-obs ActorCriticMLP-gpide BPTTActorCriticMLP_T64 BPTTActorCriticMLP_T64-frozen BPTTActorCriticGRU_T4 BPTTActorCriticGRU_T4-frozen BPTTActorCriticGRU_T16 BPTTActorCriticGRU_T16-frozen BPTTActorCriticGRU_T64 BPTTActorCriticGRU_T64-frozen}"
: "${GPU_AGENTS=}"
: "${RTRL_AGENTS=}"
: "${RUNS:=10}"

python experiments/E154-shell-game/make_configs.py > /dev/null

for name in $CONDITIONS; do
    for agent in $AGENTS; do
        python scripts/slurm.py --cluster clusters/fir-cpu.json --tasks 4 --time "${TIME:-16:00:00}" --runs "$RUNS" --force --entry src/rtu_ppo.py -e $SWEEP/ForagaxShellGame-v1-$name/5/$agent.json "$@"
    done
    for agent in $RTRL_AGENTS; do
        python scripts/slurm.py --cluster clusters/fir-cpu-8G.json --tasks 1 --time "${TIME_RTRL:-8:00:00}" --runs "$RUNS" --force --entry src/rtu_ppo.py -e $SWEEP/ForagaxShellGame-v1-$name/5/$agent.json "$@"
    done
    for agent in $GPU_AGENTS; do
        python scripts/slurm.py --cluster clusters/fir-gpu-vmap-32G.json --tasks 6 --time "${TIME_GPU:-12:00:00}" --runs "$RUNS" --force --entry src/rtu_ppo.py -e $SWEEP/ForagaxShellGame-v1-$name/5/$agent.json "$@"
    done
done
