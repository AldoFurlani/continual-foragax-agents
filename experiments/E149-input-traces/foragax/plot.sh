#!/bin/bash
# Figures for E149: PPO next to PPO with input traces, on
# ForagaxSquareWaveTwoBiome-v11 and ForagaxBig-v5. The learning curve next to
# horizontal bars of each series' average, as in E144-E148.
#
# The RTU agents were run in other experiments, so each is drawn as a dashed
# line at its average reward over the same 10M steps, where its data is here:
#   square-wave  RTU-PPO (E148's run), T-BPTT (T=16) (E142)
#   big          RTU-PPO Conv (E141), T-BPTT Conv (T=2) (E142)
#
# Assumes process_data_job.sh has produced
#   results/E149-input-traces/foragax/<environment>/data.parquet
#
# Run from the repo root:
#   bash experiments/E149-input-traces/foragax/plot.sh
set -e

PY=.venv/bin/python
EXP=experiments/E149-input-traces/foragax
OUT=$EXP/plots
mkdir -p $OUT

reference() {  # reference <experiment dir> <agent> <label> -> "<average>:<label>", or nothing
    $PY - "results/${1#experiments/}/data.parquet" "$2" "$3" <<'PYEOF'
import sys
from pathlib import Path

import polars as pl

path, alg, label = sys.argv[1:]
if Path(path).exists():
    mean = (
        pl.scan_parquet(path)
        .filter(
            (pl.col("alg").cast(pl.Utf8) == alg)
            & (pl.col("sample_type") == "every")
            & (pl.col("frame") <= 10_000_000)
        )
        .select(pl.col("ewm_reward").cast(pl.Float64).mean())
        .collect()
        .item()
    )
    if mean is not None:
        print(f"{mean:.4f}:{label}")
PYEOF
}

figure() {  # figure <environment> <output name> <agent>... -- <reference>...
    local env=$1 name=$2 series=() lines=()
    shift 2
    while [ $# -gt 0 ] && [ "$1" != "--" ]; do series+=("$1:9"); shift; done
    shift || true
    for ref in "$@"; do [ -n "$ref" ] && lines+=("$ref"); done
    if [ ! -f results/E149-input-traces/foragax/$env/data.parquet ]; then
        echo "SKIPPED, no data.parquet: $env"
        return
    fi
    local extra=()
    if [ ${#lines[@]} -gt 0 ]; then extra=(--horizontal-lines "${lines[@]}"); fi
    $PY src/learning_curve.py $EXP/$env \
        --metrics ewm_reward \
        --filter-alg-apertures "${series[@]}" \
        --end-frame 10000000 \
        --xlim 0 10000000 \
        --plot-name "${name}_reward" \
        --legend-on-bar \
        --plot-avg \
        --horizontal-bars \
        "${extra[@]}"
    mv $EXP/$env/plots/${name}_reward.pdf $OUT/${name}_reward.pdf
}

figure ForagaxSquareWaveTwoBiome-v11 square_wave \
    ActorCriticMLP ActorCriticMLP-traces ActorCriticMLP-traces-obs ActorCriticMLP-gpide -- \
    "$(reference experiments/E148-frozen-rtu/foragax/ForagaxSquareWaveTwoBiome-v11 RealTimeActorCriticMLP RTU-PPO)" \
    "$(reference experiments/E142-bptt/foragax/ForagaxSquareWaveTwoBiome-v11 BPTTActorCriticMLP_T16 'T-BPTT (T=16)')"

figure ForagaxBig-v5 big \
    ActorCriticConv ActorCriticConv-traces ActorCriticConv-traces-obs ActorCriticConv-gpide -- \
    "$(reference experiments/E141-unending-forager/foragax/ForagaxBig-v5 RealTimeActorCriticConv 'RTU-PPO Conv')" \
    "$(reference experiments/E142-bptt/foragax/ForagaxBig-v5 BPTTActorCriticConv_T2 'T-BPTT Conv (T=2)')"

echo "Done -> $OUT/"
