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
# A CPU job, one core per run. On one laptop thread 40 updates took 9 s, about
# 5 hours for 10M steps, so about 15 on fir, whose cores have been 3x slower:
# hence the 36h cap; a run that times out starts over. 8 GB a core: at fir-cpu's
# 3 GB the job was killed for memory 14.6 hours in. A run starts under 2 GB, so
# its memory grows as it goes (the logged steps are held until the run is saved).
set -eu
python scripts/slurm.py --cluster "${CLUSTER:-clusters/fir-cpu-8G.json}" \
    --tasks 1 --time "${TIME:-36:00:00}" --runs "${RUNS:-30}" --force \
    --entry src/rtu_ppo.py \
    -e experiments/E151-encoder-credit/foragax/ForagaxBig-v5-paired-frozen/9/RealTimeActorCriticConv-paired-frozen.json
