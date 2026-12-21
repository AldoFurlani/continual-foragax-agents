#!/bin/bash
# E151's paired RTRL control on ForagaxBig-v5 with its RTUs frozen
# (freeze_rtu = "all"): RTRL at learned T=2's hypers, 8 minibatches of adjacent
# pairs (rtrl_group_size 2), 10M steps, 30 seeds. Compare with
# RealTimeActorCriticConv-paired in ../ForagaxBig-v5.
#
# In its own directory because it runs on fir while the other E151 controls'
# results are on vulcan: a shared directory would give two different
# data.parquet files of the same name.
#
# From the repo root on fir. Optional: RUNS=10 bash .../slurm.sh
# Packing as the paired control (8 runs per GPU, 12h), not timed on fir.
set -eu
python scripts/slurm.py --cluster "${CLUSTER:-clusters/fir-gpu-vmap-32G.json}" \
    --tasks 8 --time "${TIME:-12:00:00}" --runs "${RUNS:-30}" --force \
    --entry src/rtu_ppo.py \
    -e experiments/E151-encoder-credit/foragax/ForagaxBig-v5-paired-frozen/9/RealTimeActorCriticConv-paired-frozen.json
