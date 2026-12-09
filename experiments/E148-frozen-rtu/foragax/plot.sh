#!/bin/bash
# Figures for E148: each plain RTU agent next to its two frozen-RTU agents
# (-frozen: every RTU parameter left at its initial value; -frozen-rec: only r
# and theta), all at the plain agent's hypers. The learning curve next to
# horizontal bars of each series' average, as in E144-E147, and, where the
# agents logged it, rtu_r_mean (flat for a frozen agent).
#
# The agents live in four experiments (E142 twice); a figure is skipped until the
# data.parquet of its experiment holds the frozen agents:
#   results/E141-unending-forager/foragax/ForagaxBig-v5/data.parquet
#   results/E142-bptt/foragax/ForagaxBig-v5/data.parquet
#   results/E146-timed-morel/foragax/<condition>/data.parquet
#   results/E142-bptt/foragax/ForagaxSquareWaveTwoBiome-v11/data.parquet
#   results/E148-frozen-rtu/foragax/ForagaxSquareWaveTwoBiome-v11/data.parquet
#
# Run from the repo root:
#   bash experiments/E148-frozen-rtu/foragax/plot.sh
set -e

PY=.venv/bin/python
OUT=experiments/E148-frozen-rtu/foragax/plots
mkdir -p $OUT

figure() {  # figure <experiment dir> <output name> <fov> <r stats: yes|no> <agent>...
    local exp=$1 name=$2 fov=$3 r_stats=$4
    shift 4
    local data=results/${exp#experiments/}/data.parquet
    if [ ! -f $data ] || ! $PY -c "
import sys, polars as pl
algs = pl.scan_parquet(sys.argv[1]).select(pl.col('alg').unique()).collect()['alg']
sys.exit(not any(str(a) == sys.argv[2] + '-frozen' for a in algs))" $data $1; then
        echo "SKIPPED, no frozen agents in $data"
        return
    fi
    local series=""
    for agent in "$@"; do
        series="$series $agent:$fov $agent-frozen:$fov $agent-frozen-rec:$fov"
    done
    $PY src/learning_curve.py $exp \
        --metrics ewm_reward \
        --filter-alg-apertures $series \
        --end-frame 10000000 \
        --xlim 0 10000000 \
        --plot-name "E148_${name}_reward" \
        --legend-on-bar \
        --plot-avg \
        --horizontal-bars
    mv $exp/plots/E148_${name}_reward.pdf $OUT/${name}_reward.pdf
    if [ $r_stats = yes ]; then
        $PY src/learning_curve.py $exp \
            --metrics rtu_r_mean \
            --filter-alg-apertures $series \
            --end-frame 10000000 \
            --xlim 0 10000000 \
            --plot-name "E148_${name}_rtu_r_mean" \
            --legend
        mv $exp/plots/E148_${name}_rtu_r_mean.pdf $OUT/${name}_rtu_r_mean.pdf
    fi
}

figure experiments/E141-unending-forager/foragax/ForagaxBig-v5 big_rtu_ppo 9 no RealTimeActorCriticConv
figure experiments/E142-bptt/foragax/ForagaxBig-v5 big_bptt 9 yes BPTTActorCriticConv_T1 BPTTActorCriticConv_T2 BPTTActorCriticConv_T16
for cond in no-fog:17 k1:5 k1250:5 fixed:5; do
    figure experiments/E146-timed-morel/foragax/ForagaxTimedMorel-v1-${cond%:*} timed_morel_${cond%:*} ${cond#*:} no RealTimeActorCriticMLP
done
figure experiments/E142-bptt/foragax/ForagaxSquareWaveTwoBiome-v11 square_wave_bptt 9 yes BPTTActorCriticMLP_T1 BPTTActorCriticMLP_T16 BPTTActorCriticMLP_T32
figure experiments/E148-frozen-rtu/foragax/ForagaxSquareWaveTwoBiome-v11 square_wave_rtu_ppo 9 yes RealTimeActorCriticMLP

echo "Done -> $OUT/"
