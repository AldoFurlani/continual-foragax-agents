#!/bin/bash
# E149's input-trace agents on ForagaxBig-v5 at the hypers of the T-BPTT T=2
# agent (E142's BPTTActorCriticConv_T2), as ../ForagaxBig-v5 does for plain PPO:
# entropy 0.1, actor alpha 1e-4, critic lr_scale 1.0, rollout 128, 8
# minibatches. Each config is ../ForagaxBig-v5/9/ActorCriticConv.json plus the
# input_traces block of E149's agent of the same name. 10M steps, 30 seeds.
#   ActorCriticConv-traces      traces of the last action and reward
#   ActorCriticConv-traces-obs  and of the observation and its change
#   ActorCriticConv-gpide       the GPIDE encoder
#
# In its own directory because it runs on fir: a shared directory with
# ../ForagaxBig-v5 would give two different data.parquet files of the same name.
#
# From the repo root on fir. A subset: AGENTS="traces" bash .../slurm.sh
# A preview that submits nothing: bash .../slurm.sh --debug
# CPU, one core and 8 GB per run. The time on a CPU core is not measured: the
# 36h cap is that of E151's paired RTRL run on this environment (about 15 h),
# which does more work per step. A run that times out starts over.
set -eu
DIR=experiments/E152-matched-ppo/foragax/ForagaxBig-v5-traces
: "${AGENTS:=traces traces-obs gpide}"
for agent in $AGENTS; do
    python scripts/slurm.py --cluster "${CLUSTER:-clusters/fir-cpu-8G.json}" \
        --tasks 1 --time "${TIME:-36:00:00}" --runs "${RUNS:-30}" --force \
        --entry src/rtu_ppo.py -e "$DIR/9/ActorCriticConv-$agent.json" "$@"
done
