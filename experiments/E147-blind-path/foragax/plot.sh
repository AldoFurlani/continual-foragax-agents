#!/bin/bash
# Figures for E147, the Blind Path benchmark, laid out like E144-E146: the
# learning curve next to horizontal bars of each series' average. One figure
# per condition, with every agent (the T-BPTT windows next to each other) and,
# where it was run, Random. For a
# fixed morel the dashed line is the best possible average reward, 1 / distance.
#
# METRICS:
#   ewm_reward   the EWM over rewards with alpha 1e-3
#   rtu_r_mean   mean eigenvalue magnitude of the RTU's recurrent matrix
#   rtu_r_max    largest eigenvalue magnitude of it
# Each RTU unit is a rotation scaled by r, so its two eigenvalues have
# magnitude r; r near 1 is long memory (time constant -1 / ln r steps). Both
# are over all units, actor and critic, logged every update, and plotted for
# the agents that have an RTU (RTU-PPO and the T-BPTT windows).
#
# Assumes process_data_job.sh has produced
#   results/E147-blind-path/foragax/<condition>/data.parquet
#
# Run from the repo root:
#   bash experiments/E147-blind-path/foragax/plot.sh
set -e

PY=.venv/bin/python
RTU_AGENTS="RealTimeActorCriticMLP:5 BPTTActorCriticMLP_T1:5 BPTTActorCriticMLP_T4:5 \
    BPTTActorCriticMLP_T8:5 BPTTActorCriticMLP_T16:5 BPTTActorCriticMLP_T32:5"
AGENTS="DQN:5 ActorCriticMLP:5 DRQN:5 RealTimeActorCriticMLP:5 \
    BPTTActorCriticMLP_T1:5 BPTTActorCriticMLP_T4:5 BPTTActorCriticMLP_T8:5 BPTTActorCriticMLP_T16:5 BPTTActorCriticMLP_T32:5"

best() {  # best <condition name> -> the best average reward, or nothing
    case $1 in
        straight*|near2*) echo 0.25 ;;
        turn2*) echo 0.1667 ;;
        turn4*) echo 0.125 ;;
        long12*) echo 0.0833 ;;
        long16*) echo 0.0625 ;;
        long24*) echo 0.0417 ;;
    esac
}

for name in straight near2 turn2 turn4 long12 long16 long24 moving-k1 moving-k10 moving-k1000 turn2-no-fog turn2-pos turn4-no-fog turn4-pos long12-no-fog long12-pos long16-no-fog long16-pos long24-no-fog long24-pos moving-k10-no-fog moving-k10-pos; do
    dir=ForagaxBlindPath-v1-$name
    series="$AGENTS"
    if [ -f experiments/E147-blind-path/foragax/$dir/Baselines/Random.json ]; then
        series="Random $AGENTS"
    fi
    lines=()
    if [ -n "$(best $name)" ]; then
        lines=(--horizontal-lines "$(best $name):Best")
    fi
    $PY src/learning_curve.py experiments/E147-blind-path/foragax/$dir \
        --metrics ewm_reward \
        --filter-alg-apertures $series \
        --end-frame 2000000 \
        --xlim 0 2000000 \
        --plot-name "${dir}_reward" \
        --legend-on-bar \
        --plot-avg \
        --horizontal-bars \
        "${lines[@]}"

    for metric in rtu_r_mean rtu_r_max; do
        $PY src/learning_curve.py experiments/E147-blind-path/foragax/$dir \
            --metrics $metric \
            --filter-alg-apertures $RTU_AGENTS \
            --end-frame 2000000 \
            --xlim 0 2000000 \
            --plot-name "${dir}_${metric}" \
            --legend
    done
done

echo "Done -> experiments/E147-blind-path/foragax/<condition>/plots/"
