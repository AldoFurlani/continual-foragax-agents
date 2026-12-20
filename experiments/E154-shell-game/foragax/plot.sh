#!/bin/bash
# Figures for E154, the Shell Game, laid out like E147's: the learning curve
# next to horizontal bars of each series' average. Per condition:
#   reward         every agent that learns its memory, and PPO
#   reward_frozen  each RTU or GRU agent next to its frozen twin (every
#                  parameter of its RTUs or GRUs left at its initial value),
#                  both at the plain agent's hypers
# The metric is ewm_reward, the EWM over rewards with alpha 1e-3. The dashed
# lines are the average reward of an agent that always knows the prize's room
# (Best) and of one that collects the morels and guesses the room (Guessing).
# The two lines draw together as cycles get longer, since every agent collects
# the same morels: read accuracy.py's first-guess accuracy next to these.
#
# Only agents with runs in the data are drawn, so this works on a part of the
# eval. Assumes process_data_job.sh has produced
#   results/E154-shell-game/foragax/<condition>/data.parquet
#
# Run from the repo root:
#   bash experiments/E154-shell-game/foragax/plot.sh
set -e

PY=.venv/bin/python
EVAL=experiments/E154-shell-game/foragax
OUT=$EVAL/plots
STEPS=4000000
AGENTS="ActorCriticMLP ActorCriticMLP-traces-obs ActorCriticMLP-gpide RealTimeActorCriticMLP \
    BPTTActorCriticMLP_T64 BPTTActorCriticGRU_T4 BPTTActorCriticGRU_T16 BPTTActorCriticGRU_T64"
FROZEN_AGENTS="RealTimeActorCriticMLP BPTTActorCriticMLP_T64 \
    BPTTActorCriticGRU_T4 BPTTActorCriticGRU_T16 BPTTActorCriticGRU_T64"

lines() {  # lines <swaps, or <min>to<max>> -> the two reference lines
    $PY -c "
import sys
ends = [int(n) for n in sys.argv[1].split('to')]
k = sum(ends) / len(ends)  # the mean cycle length
print(f'{(0.1 * k + 1) / (k + 1):.4f}:Best {(0.1 * k - 0.5) / (k + 2.5):.4f}:Guessing')" "$1"
}

present() {  # present <data.parquet> <agents...> -> those with runs, as <agent>:5
    $PY -c "
import sys, polars as pl
algs = set(pl.scan_parquet(sys.argv[1]).select(pl.col('alg').unique()).collect()['alg'].to_list())
print(' '.join(f'{a}:5' for a in sys.argv[2:] if a in algs))" "$@"
}

curve() {  # curve <condition directory> <plot name> <reference lines> <series...>
    local dir=$1 plot=$2 refs=$3
    shift 3
    $PY src/learning_curve.py $EVAL/$dir \
        --metrics ewm_reward \
        --filter-alg-apertures "$@" \
        --end-frame $STEPS \
        --xlim 0 $STEPS \
        --plot-name "${dir}_$plot" \
        --legend-on-bar \
        --plot-avg \
        --horizontal-bars \
        --horizontal-lines $refs
    mv $EVAL/$dir/plots/${dir}_$plot.pdf $OUT/${dir#ForagaxShellGame-v1-}/$plot.pdf
}

for name in swap-k1 swap-k4 swap-k16 swap-k64 absolute-k1 absolute-k4 absolute-k16 absolute-k64 swap-k1to16 absolute-k1to16; do
    dir=ForagaxShellGame-v1-$name
    data=results/E154-shell-game/foragax/$dir/data.parquet
    if [ ! -f $data ]; then
        echo "SKIPPED, no data.parquet: $dir"
        continue
    fi
    refs=$(lines "${name##*-k}")
    mkdir -p $OUT/$name

    series=$(present $data $AGENTS)
    if [ -n "$series" ]; then
        curve $dir reward "$refs" $series
    fi

    pairs=$(present $data $(for agent in $FROZEN_AGENTS; do echo "$agent $agent-frozen"; done))
    case $pairs in
        *-frozen:5*) curve $dir reward_frozen "$refs" $pairs ;;
    esac
    rmdir "$EVAL/${dir:?}/plots" 2>/dev/null || true
done

echo "Done -> $OUT/<condition>/"
