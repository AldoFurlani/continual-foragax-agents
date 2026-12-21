#!/bin/bash
# Hyperparameter sweep for E150 on ForagaxSquareWaveTwoBiome-v11, tuned at 1M
# steps = 10% of a 10M eval: Fixed Point Propagation (FPP_DRQN, see
# src/algorithms/nn/FPP_DRQN.py) against the paper's GRU DRQN.
#
#   FPP_DRQN_T16  FPP at the DRQN's trained window, 32 x 16
#   FPP_DRQN_T8   FPP at T=8, 64 x 8
#
# The baseline is XFinal's DRQN (experiments/XFinal/foragax/<env>/9/DRQN.json:
# sequence_length 32 of which 16 burn-in, batch 32, buffer 1000, selected
# epsilon 0.25 and alpha 1e-4), which is already tuned and run, so it is not
# swept again here. Both FPP configs are that config with:
#   burn_in_steps 0   FPP learns the state entering the window, so the agent
#                     rejects burn-in; sequence_length is the trained window.
#   batch             set so every update trains on 512 transitions, as the
#                     DRQN does (32 x 16 after its burn-in). FPP unrolls only
#                     those; the DRQN unrolls 32 x 32 = 1024.
#   epsilon 0.25      fixed at the DRQN's selected value.
#   alpha             3 values around the DRQN's selected 1e-4, not 5.
#   fpp_state_lr      0.01, 0.1, 1.0 (SGD step on the stored states).
#   fpp_lambda 1.0    fixed, as in the FPP paper and on ForagaxBig-v5.
# Unlike ForagaxBig-v5 there is no hint, and the buffer is the paper's 1000
# transitions, not 100K: a stored state is replayed for 1000 steps and then
# gone, so FPP has far less time to correct it than on Big-v5.
#
# Grid: 9 configurations x 10 seeds x 2 agents = 180 runs.
#
# One process per run under MPS. FPP is not yet timed on this environment; 12h
# is a guess from Big-v5's ~2h per 1M-step DRQN run on vulcan.
# For fir: clusters/fir-gpu-mps.json gives each job a 10GB slice of an H100 and
# 3 cores, so about 3 runs per job. On vulcan:
#   CLUSTER=clusters/vulcan-gpu-mps.json bash <this script>
SWEEP=experiments/E150-fpp/foragax-sweep/ForagaxSquareWaveTwoBiome-v11/9

for alg in FPP_DRQN_T16 FPP_DRQN_T8; do
    python scripts/slurm.py --cluster ${CLUSTER:-clusters/fir-gpu-mps.json} --time ${TIME:-12:00:00} --runs 10 --force --entry src/continuing_main.py -e $SWEEP/${alg}.json
done
