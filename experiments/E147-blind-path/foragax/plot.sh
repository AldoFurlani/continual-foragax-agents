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
# Each RTU unit is a rotation scaled by r, so its two eigenvalues have
# magnitude r; r near 1 is long memory (time constant -1 / ln r steps). It
# is over all units, actor and critic, logged every update, and plotted for
# the agents that have an RTU (RTU-PPO and the T-BPTT windows).
#
# Where the auxiliary-loss agents have been run (<RTU agent>-aux-dr, -aux-act)
# there are two more figures per auxiliary loss, of the RTU agents with and
# without it: the reward, and aux_loss (the auxiliary loss itself, which says
# whether the RTU state came to hold the target).
#
# Where the frozen-RTU agents have been run (<RTU agent>-frozen: every RTU
# parameter left at its initial value; -frozen-rec: only r and theta) there
# are two more figures, of those agents next to their plain ones, all at the
# plain agent's hypers: reward_frozen, and rtu_r_mean_frozen, which is flat for
# a frozen agent (a check that r did not move).
#
# Where the input-trace agents have been run (ActorCriticMLP-traces, -reset,
# -obs: PPO given decaying averages of its inputs) there is one more figure,
# reward_traces: those agents next to PPO, RTU-PPO, T-BPTT (T=1) and RTU-PPO
# with r and theta frozen.
#
# Assumes process_data_job.sh has produced
#   results/E147-blind-path/foragax/<condition>/data.parquet
#
# Run from the repo root:
#   bash experiments/E147-blind-path/foragax/plot.sh
set -e

PY=.venv/bin/python
OUT=experiments/E147-blind-path/foragax/plots
RTU_AGENTS="RealTimeActorCriticMLP:5 BPTTActorCriticMLP_T1:5 BPTTActorCriticMLP_T4:5 \
    BPTTActorCriticMLP_T8:5 BPTTActorCriticMLP_T16:5 BPTTActorCriticMLP_T32:5"
FROZEN_AGENTS="RealTimeActorCriticMLP BPTTActorCriticMLP_T1 BPTTActorCriticMLP_T32"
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
        switch*) echo 0.0833 ;;  # for an agent that always knows the place
    esac
}

for name in straight near2 turn2 turn4 long12 long16 long24 moving-k1 moving-k10 moving-k1000 turn2-no-fog turn2-pos turn4-no-fog turn4-pos long12-no-fog long12-pos long16-no-fog long16-pos long24-no-fog long24-pos moving-k10-no-fog moving-k10-pos switch-k1 switch-k10 switch-k1000 switch-k10-no-fog switch-k10-pos; do
    dir=ForagaxBlindPath-v1-$name
    if [ ! -f results/E147-blind-path/foragax/$dir/data.parquet ]; then
        echo "SKIPPED, no data.parquet: $dir"
        continue
    fi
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

    $PY src/learning_curve.py experiments/E147-blind-path/foragax/$dir \
        --metrics rtu_r_mean \
        --filter-alg-apertures $RTU_AGENTS \
        --end-frame 2000000 \
        --xlim 0 2000000 \
        --plot-name "${dir}_rtu_r_mean" \
        --legend

    # Collect the figures in one place: plots/<condition>/{reward,rtu_r_mean}.pdf
    mkdir -p $OUT/$name

    for aux in dr act; do
        with_aux=$(for agent in $RTU_AGENTS; do echo "${agent%:5}-aux-$aux:5"; done)
        if ! $PY -c "
import sys, polars as pl
algs = pl.scan_parquet(sys.argv[1]).select(pl.col('alg').unique()).collect()['alg']
sys.exit(not any(str(a).endswith('-aux-' + sys.argv[2]) for a in algs))" \
            results/E147-blind-path/foragax/$dir/data.parquet $aux; then
            continue
        fi
        $PY src/learning_curve.py experiments/E147-blind-path/foragax/$dir \
            --metrics ewm_reward \
            --filter-alg-apertures $RTU_AGENTS $with_aux \
            --end-frame 2000000 \
            --xlim 0 2000000 \
            --plot-name "${dir}_reward_aux_$aux" \
            --legend-on-bar \
            --plot-avg \
            --horizontal-bars \
            "${lines[@]}"
        $PY src/learning_curve.py experiments/E147-blind-path/foragax/$dir \
            --metrics aux_loss \
            --filter-alg-apertures $with_aux \
            --end-frame 2000000 \
            --xlim 0 2000000 \
            --plot-name "${dir}_aux_loss_$aux" \
            --legend
        mv experiments/E147-blind-path/foragax/$dir/plots/${dir}_reward_aux_$aux.pdf $OUT/$name/reward_aux_$aux.pdf
        mv experiments/E147-blind-path/foragax/$dir/plots/${dir}_aux_loss_$aux.pdf $OUT/$name/aux_loss_$aux.pdf
    done
    if $PY -c "
import sys, polars as pl
algs = pl.scan_parquet(sys.argv[1]).select(pl.col('alg').unique()).collect()['alg']
sys.exit(not any(str(a).endswith('-frozen') for a in algs))" \
        results/E147-blind-path/foragax/$dir/data.parquet; then
        pairs=$(for agent in $FROZEN_AGENTS; do echo "$agent:5 $agent-frozen:5 $agent-frozen-rec:5"; done)
        $PY src/learning_curve.py experiments/E147-blind-path/foragax/$dir \
            --metrics ewm_reward \
            --filter-alg-apertures $pairs \
            --end-frame 2000000 \
            --xlim 0 2000000 \
            --plot-name "${dir}_reward_frozen" \
            --legend-on-bar \
            --plot-avg \
            --horizontal-bars \
            "${lines[@]}"
        $PY src/learning_curve.py experiments/E147-blind-path/foragax/$dir \
            --metrics rtu_r_mean \
            --filter-alg-apertures $pairs \
            --end-frame 2000000 \
            --xlim 0 2000000 \
            --plot-name "${dir}_rtu_r_mean_frozen" \
            --legend
        mv experiments/E147-blind-path/foragax/$dir/plots/${dir}_reward_frozen.pdf $OUT/$name/reward_frozen.pdf
        mv experiments/E147-blind-path/foragax/$dir/plots/${dir}_rtu_r_mean_frozen.pdf $OUT/$name/rtu_r_mean_frozen.pdf
    fi
    if $PY -c "
import sys, polars as pl
algs = pl.scan_parquet(sys.argv[1]).select(pl.col('alg').unique()).collect()['alg']
sys.exit(not any('-traces' in str(a) or '-gpide' in str(a) for a in algs))" \
        results/E147-blind-path/foragax/$dir/data.parquet; then
        $PY src/learning_curve.py experiments/E147-blind-path/foragax/$dir \
            --metrics ewm_reward \
            --filter-alg-apertures ActorCriticMLP:5 ActorCriticMLP-traces:5 \
                ActorCriticMLP-traces-reset:5 ActorCriticMLP-traces-obs:5 \
                ActorCriticMLP-gpide:5 \
                RealTimeActorCriticMLP:5 BPTTActorCriticMLP_T1:5 \
                RealTimeActorCriticMLP-frozen-rec:5 \
            --end-frame 2000000 \
            --xlim 0 2000000 \
            --plot-name "${dir}_reward_traces" \
            --legend-on-bar \
            --plot-avg \
            --horizontal-bars \
            "${lines[@]}"
        mv experiments/E147-blind-path/foragax/$dir/plots/${dir}_reward_traces.pdf $OUT/$name/reward_traces.pdf
    fi
    mv experiments/E147-blind-path/foragax/$dir/plots/${dir}_reward.pdf $OUT/$name/reward.pdf
    mv experiments/E147-blind-path/foragax/$dir/plots/${dir}_rtu_r_mean.pdf $OUT/$name/rtu_r_mean.pdf
    rmdir "experiments/E147-blind-path/foragax/${dir:?}/plots" 2>/dev/null || true
done

echo "Done -> $OUT/<condition>/"
