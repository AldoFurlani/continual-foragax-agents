#!/bin/bash
# 4M-step eval for E154, the Shell Game, on fir's CPU nodes: 30 new seeds
# (seed_offset 0; the sweep used 1,000,000). Run AFTER
# foragax-sweep/process_hypers.sh has filled the selected hypers into
# ./<condition>/5/<agent>.json (until then those files still hold the sweep
# lists), from the repo root, on fir:
#   bash experiments/E154-shell-game/foragax/slurm.sh
# then, once every job has finished:
#   python experiments/E154-shell-game/foragax/accuracy.py
#
# A prize sits in one of four rooms round the agent (src/environments/
# ShellGame.py). A cycle is `swaps` cue steps and then a go phase, in which the
# agent has to enter the prize's room: +1 if it does, -1 for each wrong room.
#   swap-k<n>      each cue says two neighbouring rooms have swapped, so the
#                  agent has to apply it to the room it remembers
#   absolute-k<n>  the control: each cue says which room the prize is in now
#   <cue>-k1to16   each cycle has 1 to 16 cues, drawn afresh (best 0.195,
#                  guessing 0.032)
# n = 1, 4, 16, 64 cues a cycle. Best average reward (0.1 for each cue step's
# morel, 1 for the prize): 0.550, 0.280, 0.153, 0.114. Collecting the morels
# and guessing the room: -0.114, -0.015, 0.059, 0.089. accuracy.py reports the
# share of first guesses that were right (0.25 by chance), which does not
# shrink with n as the reward gap does.
#
# Agents (see ../make_configs.py): PPO; PPO with input traces (traces-obs,
# gpide); RTU-PPO's network trained by T-BPTT (T = 64); and the same network
# with GRUs for RTUs, at T = 4, 16 and 64.
#
# <agent>-frozen is an RTU or GRU agent with every parameter of its RTUs or
# GRUs left at its initial value (freeze_rtu = "all"), at the hypers selected
# for the plain agent, with the same seeds. make_configs.py, run below, writes
# those configs once the plain agent's hypers are in.
#
# A subset: CONDITIONS="swap-k4 absolute-k4" AGENTS="BPTTActorCriticGRU_T16" FROZEN=""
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
: "${CONDITIONS:=swap-k1 swap-k4 swap-k16 swap-k64 absolute-k1 absolute-k4 absolute-k16 absolute-k64 swap-k1to16 absolute-k1to16}"
: "${AGENTS:=ActorCriticMLP ActorCriticMLP-traces-obs ActorCriticMLP-gpide BPTTActorCriticMLP_T64 BPTTActorCriticGRU_T4 BPTTActorCriticGRU_T16 BPTTActorCriticGRU_T64}"
: "${FROZEN=BPTTActorCriticMLP_T64 BPTTActorCriticGRU_T4 BPTTActorCriticGRU_T16 BPTTActorCriticGRU_T64}"
: "${GPU_AGENTS=}"
: "${RUNS:=30}"

# Write the frozen configs of every plain agent whose hypers have been
# selected (make_configs.py; it overwrites no other eval config).
python experiments/E154-shell-game/make_configs.py | grep "frozen configs"

# An eval config that still holds sweep lists has had no hypers selected (its
# sweep did not run or did not finish): submitting it would run every sweep
# setting for 4M steps. Such configs are skipped.
submit() {  # submit <cpu|gpu> <config> <extra scripts/slurm.py arguments...>
    local where=$1 config=$2
    shift 2
    if [ ! -f "$config" ]; then
        echo "NO CONFIG YET (select the plain agent's hypers first): $config"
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
