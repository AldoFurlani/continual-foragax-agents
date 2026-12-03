#!/bin/bash
# Figures for E147, the Blind Path benchmark, laid out like E144-E146: the
# learning curve next to horizontal bars of each series' average. One figure
# per condition, with the four agents and (where it was run) Random. For a
# fixed morel the dashed line is the best possible average reward, 1 / distance.
#
# METRIC: ewm_reward, the EWM over rewards with alpha 1e-3.
#
# Assumes process_data_job.sh has produced
#   results/E147-blind-path/foragax/<condition>/data.parquet
#
# Run from the repo root:
#   bash experiments/E147-blind-path/foragax/plot.sh
set -e

PY=.venv/bin/python
AGENTS="DQN:5 ActorCriticMLP:5 DRQN:5 RealTimeActorCriticMLP:5"

best() {  # best <condition name> -> the best average reward, or nothing
    case $1 in
        straight*|near2*) echo 0.25 ;;
        turn2*) echo 0.1667 ;;
        turn4*) echo 0.125 ;;
    esac
}

for name in straight near2 turn2 turn4 moving-k1 moving-k10 moving-k1000 turn2-no-fog turn2-pos turn4-no-fog turn4-pos moving-k10-no-fog moving-k10-pos; do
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
done

echo "Done -> experiments/E147-blind-path/foragax/<condition>/plots/"
