#!/bin/bash
# E151 on ForagaxSquareWaveTwoBiome-v11: the controls that put RTRL, frozen
# T-BPTT and the detached carry at learned T-BPTT's hypers. 10M steps, 30 seeds.
#
# E142's learned BPTTActorCriticMLP_T16 ran at entropy_coef 0.01, actor alpha
# 1e-3, critic lr_scale 0.1 (as recorded in its parquet; the JSON in E142 says
# otherwise). Its frozen twins and every RTRL run on this environment ran at
# RTU-PPO's hypers instead (0.1, 3e-4, 10), so none of them is matched to it.
# All four agents here use T=16's hypers, with its 2048-step rollout and 32
# minibatches:
#   matched          BPTTActorCriticMLP_T16-frozen-matched: frozen RTU, T=16
#   detached         BPTTActorCriticMLP_T16-frozen-detached: the same, and no
#                    gradient from a later step reaches the encoder through
#                    the carried state. Compare with "matched".
#   grouped          RealTimeActorCriticMLP-grouped: RTRL, its minibatches made
#                    of the same 16-step windows as T=16 (rtrl_group_size 16).
#                    Compare with E142's learned T=16.
#   grouped-frozen   RealTimeActorCriticMLP-grouped-frozen: the same with the
#                    RTUs frozen. Compare with "grouped".
#
# From the repo root on fir (on vulcan: CLUSTER=clusters/vulcan-gpu-vmap-32G.json).
# Optional: RUNS=10 bash .../slurm.sh matched detached
# Packing and time as E148's: 20 T-BPTT runs or 6 RTRL runs per GPU, which has
# not been timed for RTRL at these hypers.
set -eu
dir=experiments/E151-encoder-credit/foragax/ForagaxSquareWaveTwoBiome-v11/9
if [ "$#" -eq 0 ]; then
    set -- matched detached grouped grouped-frozen
fi
for control in "$@"; do
    case "$control" in
        matched) agent=BPTTActorCriticMLP_T16-frozen-matched; tasks=20; time=06:00:00 ;;
        detached) agent=BPTTActorCriticMLP_T16-frozen-detached; tasks=20; time=06:00:00 ;;
        grouped) agent=RealTimeActorCriticMLP-grouped; tasks=6; time=12:00:00 ;;
        grouped-frozen) agent=RealTimeActorCriticMLP-grouped-frozen; tasks=6; time=12:00:00 ;;
        *) echo "Unknown control: $control" >&2; exit 1 ;;
    esac
    python scripts/slurm.py --cluster "${CLUSTER:-clusters/fir-gpu-vmap-32G.json}" \
        --tasks "$tasks" --time "${TIME:-$time}" --runs "${RUNS:-30}" --force \
        --entry src/rtu_ppo.py -e "$dir/$agent.json"
done
