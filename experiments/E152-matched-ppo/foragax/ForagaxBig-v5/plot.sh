#!/bin/bash
# Reward over time for E152's matched PPO next to the agents it is compared
# with, plus the average-reward bars. Same five agents as compare.py:
#   PPO at its own E149 hypers, PPO at the matched hypers (E152),
#   frozen T=1 at the matched hypers (E151), frozen T=2 and learned T=2 (E142).
# Agents whose parquet or runs are missing are left out.
#
# The agents live in four experiments, so their rows are stitched into a
# comparison directory first -- same pattern as E142's ForagaxBig-v5-vs-oracle.
# Both PPO runs are stored as ActorCriticConv, so E152's is relabelled
# ActorCriticConv-matched.
#
# METRIC: ewm_reward_5 (alpha 1e-5, ~100k-step horizon), with the same --xlim
# and --bar-tick-step as E142's and E151's ForagaxBig-v5 figures. The bars show
# a bootstrapped 95% interval, where compare.py shows +- one standard error.
#
# Run from the repo root:
#   bash experiments/E152-matched-ppo/foragax/ForagaxBig-v5/plot.sh

set -e

ENV=ForagaxBig-v5
CMP=experiments/E152-matched-ppo/foragax/ForagaxBig-v5-vs-recurrent
CMP_PARQUET=results/E152-matched-ppo/foragax/ForagaxBig-v5-vs-recurrent/data.parquet

PY=.venv/bin/python

mkdir -p "$(dirname "$CMP_PARQUET")" "$CMP"
SERIES=$($PY - "$ENV" "$CMP_PARQUET" <<'PYEOF'
import sys
from pathlib import Path

import polars as pl

env, out_path = sys.argv[1:3]
# (experiment, agent as stored, agent as plotted), in plotting order.
agents = [
    ("E149-input-traces", "ActorCriticConv", "ActorCriticConv"),
    ("E152-matched-ppo", "ActorCriticConv", "ActorCriticConv-matched"),
    ("E151-encoder-credit", "BPTTActorCriticConv_T1-frozen-matched", "BPTTActorCriticConv_T1-frozen-matched"),
    ("E142-bptt", "BPTTActorCriticConv_T2-frozen", "BPTTActorCriticConv_T2-frozen"),
    ("E142-bptt", "BPTTActorCriticConv_T2", "BPTTActorCriticConv_T2"),
]
frames, present = [], []
for experiment, stored, plotted in agents:
    path = Path("results") / experiment / "foragax" / env / "data.parquet"
    rows = None
    if path.exists():
        rows = (
            pl.scan_parquet(path)
            .filter(pl.col("alg") == stored)
            .with_columns(alg=pl.lit(plotted))
            .collect()
        )
    if rows is None or rows.is_empty():
        print(f"  {plotted}: no processed runs in {path}, left out", file=sys.stderr)
        continue
    print(f"  {plotted}: {rows['seed'].n_unique()} seeds ({experiment})", file=sys.stderr)
    frames.append(rows)
    present.append(plotted)
combined = pl.concat(frames, how="diagonal_relaxed").sort(["env", "group", "alg", "id", "frame"])
combined.write_parquet(out_path)
print(" ".join(f"{alg}:9" for alg in present))
PYEOF
)

# shellcheck disable=SC2086  # SERIES is a space-separated list of alg:aperture
$PY src/learning_curve.py "$CMP" \
    --metrics ewm_reward_5 \
    --filter-alg-apertures $SERIES \
    --end-frame 10000000 \
    --xlim 0 10000000 \
    --plot-name ForagaxBig-v5_ewm_reward_matched_ppo \
    --legend-on-bar \
    --plot-avg \
    --horizontal-bars \
    --bar-tick-step 0.1

echo "Done -> $CMP/plots/"
