#!/bin/bash
# 10M eval for E150 on ForagaxSquareWaveTwoBiome-v11. Run AFTER the sweep's
# process_hypers.sh has written ./9/FPP_DRQN_T16.json and ./9/FPP_DRQN_T8.json
# (the sweep's configs at the selected alpha / fpp_state_lr, 10M steps and
# seed_offset 0), and only once no eval job is still running: scripts/slurm.py
# counts results on disk, so runs still in flight would be submitted again.
#
# 30 seeds, as the paper's DRQN on this environment (RUNS=10 for a first look;
# the script only schedules the missing ones when raised later).
#
# The baseline is XFinal's DRQN, whose 30 runs already exist. ./9/DRQN.json is
# that config with delta_q_metric and checkpoints switched on, for a re-run on
# current code: BASELINE=1 adds it. It is not needed to compare rewards.
#
# save_every 1M checkpoints the full agent state, so if a job times out,
# re-run this once no job is running and each unfinished run resumes.
# CPU jobs on fir, one core per run. From the laptop timing in the sweep's
# script a 10M run should take 6 to 8 hours on fir; the cap is 16.
# For a GPU instead: CLUSTER=clusters/fir-gpu-mps.json
EVAL=experiments/E150-fpp/foragax/ForagaxSquareWaveTwoBiome-v11/9

AGENTS="FPP_DRQN_T16 FPP_DRQN_T8"
[ -n "$BASELINE" ] && AGENTS="DRQN $AGENTS"

for alg in $AGENTS; do
    python scripts/slurm.py --cluster ${CLUSTER:-clusters/fir-cpu.json} --time ${TIME:-16:00:00} --runs ${RUNS:-30} --force --entry src/continuing_main.py -e $EVAL/${alg}.json
done
