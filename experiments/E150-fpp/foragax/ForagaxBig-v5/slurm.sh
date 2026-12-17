#!/bin/bash
# 10M eval for E150, 10 seeds per agent. Run AFTER the sweep's
# process_hypers.sh has written the selected alpha / fpp_state_lr into ./9/
# (it creates those configs: the sweep's, at 10M steps and seed_offset 0), and
# only once no eval job is still running: scripts/slurm.py counts results on
# disk, so runs still in flight would be submitted again.
#
# 10 seeds, not the 30 of E145's DRQN, for cost: confidence intervals are
# wider and should be read that way. Raise --runs to add seeds later; the
# script only schedules the missing ones.
#
# Packing as E145's DRQN eval: one process per run, 8 per GPU on
# vulcan-gpu-mps-c8-16G.json (16G host and 10% of the GPU each), 36h. E145's
# 10M DRQN runs took ~20h. FPP is not yet timed on vulcan; locally, on one CPU
# thread, it stepped no slower than the DRQN baseline.
# save_every 1M checkpoints the full agent state, so if a job times out,
# re-run this once no job is running and each unfinished run resumes.
EVAL=experiments/E150-fpp/foragax/ForagaxBig-v5/9

for alg in DRQN_LN_HINT10_B100K FPP_DRQN_T48_LN_HINT10_B100K FPP_DRQN_T8_LN_HINT10_B100K; do
    python scripts/slurm.py --cluster clusters/vulcan-gpu-mps-c8-16G.json --time 36:00:00 --runs 10 --force --entry src/continuing_main.py -e $EVAL/${alg}.json
done
