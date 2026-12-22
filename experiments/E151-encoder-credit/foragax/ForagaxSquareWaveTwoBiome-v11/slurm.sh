#!/bin/bash
# E151 on ForagaxSquareWaveTwoBiome-v11: the controls that put RTRL, frozen
# T-BPTT and the detached carry at learned T-BPTT's hypers. 10M steps, 30 seeds.
#
# E142's learned BPTTActorCriticMLP_T16 ran at entropy_coef 0.01, actor alpha
# 1e-3, critic lr_scale 0.1 (as recorded in its parquet; the JSON in E142 says
# otherwise). Its frozen twins and every RTRL run on this environment ran at
# RTU-PPO's hypers instead (0.1, 3e-4, 10), so none of them is matched to it.
# All five agents here use T=16's hypers, with its 2048-step rollout and 32
# minibatches:
#   matched          BPTTActorCriticMLP_T16-frozen-matched: frozen RTU, T=16
#   detached         BPTTActorCriticMLP_T16-frozen-detached: the same, and no
#                    gradient from a later step reaches the encoder through
#                    the carried state. Compare with "matched".
#   t1               BPTTActorCriticMLP_T1-frozen-matched: frozen RTU, T=1.
#                    With the RTU frozen RTRL has no traces to use, so this is
#                    frozen RTRL except that it shuffles single steps where
#                    "grouped-frozen" shuffles 16-step windows.
#   grouped          RealTimeActorCriticMLP-grouped: RTRL, its minibatches made
#                    of the same 16-step windows as T=16 (rtrl_group_size 16).
#                    Compare with E142's learned T=16.
#   grouped-frozen   RealTimeActorCriticMLP-grouped-frozen: the same with the
#                    RTUs frozen. Compare with "grouped".
#
# From the repo root on fir. Optional: RUNS=10 bash .../slurm.sh matched detached
# All CPU jobs. The T-BPTT controls pack 4 runs per core as in E154 (whose
# T-BPTT RTU agent took 5 to 8 hours for 10M steps' worth). The RTRL ones get a
# core each: on one laptop thread an RTRL update of a single run took 1.5 s,
# about 2 hours for 10M steps, so about 6 on fir, whose cores have been 3x
# slower. An RTRL run peaks at about 5 GB (it keeps every step's traces for the
# 2048-step rollout), so those two go to clusters/fir-cpu-8G.json: at fir-cpu's
# 3 GB a core both were killed for memory.
set -eu
dir=experiments/E151-encoder-credit/foragax/ForagaxSquareWaveTwoBiome-v11/9
if [ "$#" -eq 0 ]; then
    set -- matched detached t1 grouped grouped-frozen
fi
for control in "$@"; do
    case "$control" in
        matched) agent=BPTTActorCriticMLP_T16-frozen-matched; tasks=4; cluster=clusters/fir-cpu.json ;;
        detached) agent=BPTTActorCriticMLP_T16-frozen-detached; tasks=4; cluster=clusters/fir-cpu.json ;;
        t1) agent=BPTTActorCriticMLP_T1-frozen-matched; tasks=4; cluster=clusters/fir-cpu.json ;;
        grouped) agent=RealTimeActorCriticMLP-grouped; tasks=1; cluster=clusters/fir-cpu-8G.json ;;
        grouped-frozen) agent=RealTimeActorCriticMLP-grouped-frozen; tasks=1; cluster=clusters/fir-cpu-8G.json ;;
        *) echo "Unknown control: $control" >&2; exit 1 ;;
    esac
    python scripts/slurm.py --cluster "${CLUSTER:-$cluster}" --tasks "$tasks" \
        --time "${TIME:-16:00:00}" --runs "${RUNS:-30}" --force \
        --entry src/rtu_ppo.py -e "$dir/$agent.json"
done
