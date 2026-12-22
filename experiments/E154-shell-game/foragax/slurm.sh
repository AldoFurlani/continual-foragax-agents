#!/bin/bash
# The eval for E154, the Shell Game, on fir's CPU nodes: each agent at the
# setting foragax-sweep/select_hypers.py selected, on 30 new seeds
# (seed_offset 0; the sweep used 1,000,000), 4M steps. Run after
# select_hypers.py, from the repo root, on fir:
#   bash experiments/E154-shell-game/foragax/slurm.sh
# then, once every job has finished:
#   python experiments/E154-shell-game/foragax/accuracy.py
#
# A prize sits in one of four rooms round the agent (src/environments/
# ShellGame.py). A cycle is a run of cue steps and then a go phase, in which
# the agent has to enter the prize's room: +1 if it does, -1 for each wrong
# room.
#   swap-grow16      each cue says two neighbouring rooms have swapped, so the
#                    agent has to apply it to the room it remembers
#   absolute-grow16  the control: each cue says which room the prize is in now
# The longest cycle doubles every 800k steps: 1 cue, then up to 2, 4, 8 and 16,
# each cycle's length drawn from 1 up to the longest. accuracy.py reports the
# share of first guesses that were right (0.25 by chance), by stage and by the
# cycle's length.
#
# Agents (see ../make_configs.py): PPO; PPO with input traces (traces-obs,
# gpide); RTU-PPO's network trained by T-BPTT (T = 64); the same network with
# GRUs for RTUs, at T = 4, 16 and 64; and <agent>-frozen, an RTU or GRU agent
# with every parameter of its RTUs or GRUs left at its initial value, at its
# own selected setting.
#
# Every config select_hypers.py has written is submitted. A subset:
#   CONDITIONS="swap-grow16" AGENTS="BPTTActorCriticGRU_T16 BPTTActorCriticGRU_T16-frozen"
# A preview that submits nothing: bash .../slurm.sh --debug
#
# Packing as in the sweep: 4 runs to a core, 8 cores a config. Running this
# script again submits only the runs that have no result; a run cut off by its
# limit starts again from step 0, so raise TIME for it. RTU-PPO, if it was
# swept (on a GPU), runs here with GPU_AGENTS="RealTimeActorCriticMLP ...".
set -eu
EVAL=experiments/E154-shell-game/foragax
: "${CONDITIONS:=swap-grow16 absolute-grow16}"
: "${AGENTS:=ActorCriticMLP ActorCriticMLP-traces-obs ActorCriticMLP-gpide BPTTActorCriticMLP_T64 BPTTActorCriticMLP_T64-frozen BPTTActorCriticGRU_T4 BPTTActorCriticGRU_T4-frozen BPTTActorCriticGRU_T16 BPTTActorCriticGRU_T16-frozen BPTTActorCriticGRU_T64 BPTTActorCriticGRU_T64-frozen}"
: "${GPU_AGENTS=}"
# RTRL agents on CPU, a core and 8 GB each (see foragax-sweep/slurm.sh):
#   RTRL_AGENTS="RealTimeActorCriticMLP RealTimeActorCriticMLP-frozen" AGENTS="" bash .../slurm.sh
: "${RTRL_AGENTS=}"
: "${RUNS:=30}"

for name in $CONDITIONS; do
    cond=ForagaxShellGame-v1-$name
    for agent in $AGENTS; do
        config=$EVAL/$cond/5/$agent.json
        if [ ! -f "$config" ]; then
            echo "NO CONFIG YET (run foragax-sweep/select_hypers.py first): $config"
            continue
        fi
        python scripts/slurm.py --cluster clusters/fir-cpu.json --tasks 4 --time "${TIME:-12:00:00}" --runs "$RUNS" --force --entry src/rtu_ppo.py -e "$config" "$@"
    done
    for agent in $RTRL_AGENTS; do
        config=$EVAL/$cond/5/$agent.json
        [ -f "$config" ] || { echo "NO CONFIG YET: $config"; continue; }
        python scripts/slurm.py --cluster clusters/fir-cpu-8G.json --tasks 1 --time "${TIME_RTRL:-8:00:00}" --runs "$RUNS" --force --entry src/rtu_ppo.py -e "$config" "$@"
    done
    for agent in $GPU_AGENTS; do
        config=$EVAL/$cond/5/$agent.json
        [ -f "$config" ] || { echo "NO CONFIG YET: $config"; continue; }
        python scripts/slurm.py --cluster clusters/fir-gpu-vmap-32G.json --tasks 6 --time "${TIME_GPU:-12:00:00}" --runs "$RUNS" --force --entry src/rtu_ppo.py -e "$config" "$@"
    done
done
