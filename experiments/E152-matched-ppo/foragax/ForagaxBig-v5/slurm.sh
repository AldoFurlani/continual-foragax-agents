#!/bin/bash
# Run from the project root. Pass --debug for a submission preview.
#
# Default: 8 seeds per GPU on fir. For CPU nodes, one seed per core:
#   CLUSTER=clusters/vulcan-cpu.json TASKS=1 TIME=24:00:00 bash .../slurm.sh
set -eu
python scripts/slurm.py --cluster "${CLUSTER:-clusters/fir-gpu-vmap-32G.json}" \
    --tasks "${TASKS:-8}" --time "${TIME:-12:00:00}" --runs "${RUNS:-30}" --force \
    --entry src/rtu_ppo.py \
    -e experiments/E152-matched-ppo/foragax/ForagaxBig-v5/9/ActorCriticConv.json "$@"
