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
# RTU-PPO (RealTimeActorCriticMLP, trained by RTRL) is not a CPU job: one
# update took 13 minutes for 4 runs on that core. It and its frozen twin are
# left out unless asked for, and then go to a GPU, 6 runs each as in E147:
#   GPU_AGENTS="RealTimeActorCriticMLP RealTimeActorCriticMLP-frozen" AGENTS="" bash .../slurm.sh
# BPTTActorCriticMLP_T64 is the same network trained by backprop, on CPU.
set -eu
SWEEP=experiments/E154-shell-game/foragax-sweep
: "${CONDITIONS:=swap-grow16 absolute-grow16}"
: "${AGENTS:=ActorCriticMLP ActorCriticMLP-traces-obs ActorCriticMLP-gpide BPTTActorCriticMLP_T64 BPTTActorCriticMLP_T64-frozen BPTTActorCriticGRU_T4 BPTTActorCriticGRU_T4-frozen BPTTActorCriticGRU_T16 BPTTActorCriticGRU_T16-frozen BPTTActorCriticGRU_T64 BPTTActorCriticGRU_T64-frozen}"
: "${GPU_AGENTS=}"
: "${RUNS:=10}"

python experiments/E154-shell-game/make_configs.py > /dev/null

for name in $CONDITIONS; do
    for agent in $AGENTS; do
        python scripts/slurm.py --cluster clusters/fir-cpu.json --tasks 4 --time "${TIME:-16:00:00}" --runs "$RUNS" --force --entry src/rtu_ppo.py -e $SWEEP/ForagaxShellGame-v1-$name/5/$agent.json "$@"
    done
    for agent in $GPU_AGENTS; do
        python scripts/slurm.py --cluster clusters/fir-gpu-vmap-32G.json --tasks 6 --time "${TIME_GPU:-12:00:00}" --runs "$RUNS" --force --entry src/rtu_ppo.py -e $SWEEP/ForagaxShellGame-v1-$name/5/$agent.json "$@"
    done
done
