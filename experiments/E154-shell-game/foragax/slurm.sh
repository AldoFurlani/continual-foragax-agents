#!/bin/bash
# 4M-step eval for E154, the Shell Game, on fir's CPU nodes: 30 new seeds
# (seed_offset 0; the sweep used 1,000,000). Run AFTER
# foragax-sweep/select_hypers.py has selected the hypers and written the
# configs, from the repo root, on fir:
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
# each cycle's length drawn from 1 up to the longest. Every agent runs at the
# hypers selected on the one-cue sweep (<cue>-k1), which is what the first
# 800k steps of these runs are. accuracy.py reports the share of first guesses
# that were right (0.25 by chance), by stage and by the cycle's length.
#   swap-k1, absolute-k1   the swept conditions themselves, for 4M steps; not
#                          run unless asked for (CONDITIONS="swap-k1 absolute-k1")
#
# Agents (see ../make_configs.py): PPO; PPO with input traces (traces-obs,
# gpide); RTU-PPO's network trained by T-BPTT (T = 64); and the same network
# with GRUs for RTUs, at T = 4, 16 and 64.
#
# <agent>-frozen is an RTU or GRU agent with every parameter of its RTUs or
# GRUs left at its initial value (freeze_rtu = "all"), at the hypers selected
# for the plain agent, with the same seeds.
#
# A subset: CONDITIONS="swap-grow16" AGENTS="BPTTActorCriticGRU_T16" FROZEN=""
# A preview that submits nothing: bash .../slurm.sh --debug
#
# Packing as in the sweep: 4 runs to a core, 8 cores a config. 1954 updates
# take 10 minutes (PPO) to 2.2 hours (GRU, T = 64) on a laptop core; the limit
# leaves about 4 times that. Running this script again submits only the runs
# that have no result; a run cut off by its limit starts again from step 0, so
# raise TIME for it.
#
# RTU-PPO (RealTimeActorCriticMLP, RTRL) and its frozen twin are far too slow
# on a CPU (see foragax-sweep/slurm.sh) and are left out unless asked for, on a
# GPU:
#   GPU_AGENTS="RealTimeActorCriticMLP RealTimeActorCriticMLP-frozen" AGENTS="" FROZEN="" bash .../slurm.sh
set -eu
EVAL=experiments/E154-shell-game/foragax
: "${CONDITIONS:=swap-grow16 absolute-grow16}"
: "${AGENTS:=ActorCriticMLP ActorCriticMLP-traces-obs ActorCriticMLP-gpide BPTTActorCriticMLP_T64 BPTTActorCriticGRU_T4 BPTTActorCriticGRU_T16 BPTTActorCriticGRU_T64}"
: "${FROZEN=BPTTActorCriticMLP_T64 BPTTActorCriticGRU_T4 BPTTActorCriticGRU_T16 BPTTActorCriticGRU_T64}"
: "${GPU_AGENTS=}"
: "${RUNS:=30}"

# Write the grow16 and frozen configs of every agent whose hypers have been
# selected (make_configs.py; select_hypers.py has usually done this already).
python experiments/E154-shell-game/make_configs.py

# An eval config that still holds sweep lists has had no hypers selected (its
# sweep did not run or did not finish): submitting it would run every sweep
# setting for 4M steps. Such configs are skipped.
submit() {  # submit <cpu|gpu> <config> <extra scripts/slurm.py arguments...>
    local where=$1 config=$2
    shift 2
    if [ ! -f "$config" ]; then
        echo "NO CONFIG YET (run foragax-sweep/select_hypers.py first): $config"
        return
    fi
    if ! python -c "
import json, sys
def swept(x):
    return isinstance(x, list) or (isinstance(x, dict) and any(swept(v) for v in x.values()))
sys.exit(swept(json.load(open(sys.argv[1]))['metaParameters']))" "$config"; then
        echo "SKIPPED, no hypers selected yet: $config"
        return
    fi
    if [ "$where" = gpu ]; then
        python scripts/slurm.py --cluster clusters/fir-gpu-vmap-32G.json --tasks 6 --time "${TIME_GPU:-08:00:00}" --runs "$RUNS" --force --entry src/rtu_ppo.py -e "$config" "$@"
    else
        python scripts/slurm.py --cluster clusters/fir-cpu.json --tasks 4 --time "${TIME:-10:00:00}" --runs "$RUNS" --force --entry src/rtu_ppo.py -e "$config" "$@"
    fi
}

for name in $CONDITIONS; do
    cond=ForagaxShellGame-v1-$name
    for agent in $AGENTS; do
        submit cpu $EVAL/$cond/5/$agent.json "$@"
    done
    for agent in $FROZEN; do
        submit cpu $EVAL/$cond/5/$agent-frozen.json "$@"
    done
    for agent in $GPU_AGENTS; do
        submit gpu $EVAL/$cond/5/$agent.json "$@"
    done
done
