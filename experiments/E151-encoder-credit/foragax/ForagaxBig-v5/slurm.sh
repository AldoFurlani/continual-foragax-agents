#!/bin/bash
# From the repo root. Optional: RUNS=10 bash .../slurm.sh detached matched paired
# On fir: CLUSTER=clusters/fir-gpu-vmap-32G.json bash .../slurm.sh
set -eu
dir=experiments/E151-encoder-credit/foragax/ForagaxBig-v5/9
if [ "$#" -eq 0 ]; then
    set -- detached matched paired
fi
for control in "$@"; do
    case "$control" in
        detached) agent=BPTTActorCriticConv_T2-frozen-detached; tasks=20 ;;
        matched) agent=BPTTActorCriticConv_T1-frozen-matched; tasks=20 ;;
        paired) agent=RealTimeActorCriticConv-paired; tasks=8 ;;
        *) echo "Unknown control: $control" >&2; exit 1 ;;
    esac
    python scripts/slurm.py --cluster "${CLUSTER:-clusters/vulcan-gpu-vmap-32G.json}" \
        --tasks "$tasks" --time 12:00:00 --runs "${RUNS:-30}" --force \
        --entry src/rtu_ppo.py -e "$dir/$agent.json"
done
