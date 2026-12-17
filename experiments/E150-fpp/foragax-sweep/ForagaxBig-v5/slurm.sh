#!/bin/bash
# Hyperparameter sweep for E150 on ForagaxBig-v5, tuned at 1M steps = 10% of
# a 10M eval: does Fixed Point Propagation (FPP_DRQN, see
# src/algorithms/nn/FPP_DRQN.py) improve the GRU DRQN?
#
#   DRQN_LN_HINT10_B100K          E145's best DRQN (GRU, T=48, burn-in 16)
#   FPP_DRQN_T48_LN_HINT10_B100K  FPP at the same trained window, 4 x 48
#   FPP_DRQN_T8_LN_HINT10_B100K   FPP at T=8, 24 x 8
#
# What differs from E145:
#   hint_duration 10    the registry default: the best-biome hint is shown for
#                       10 of every 100 steps, so the agent has to carry it
#                       for 90. E144/E145 ran with 100 (always on), where
#                       little memory is needed. E145's DRQN is therefore
#                       re-run here as the baseline.
#   epsilon 0.25        fixed: every DRQN variant in E145 selected it.
#   FPP only:
#     burn_in_steps 0   FPP learns the state entering the window, so the agent
#                       rejects burn-in; sequence_length is the trained window.
#     alpha             3 values bracketing E145's selected 3e-4, not 5.
#     fpp_state_lr      0.01, 0.1, 1.0 (SGD step on the stored states).
#     fpp_lambda 1.0    fixed, as in the FPP paper, for cost.
#   All three train on 192 transitions per update. FPP unrolls only those;
#   the baseline unrolls 4 x 64 = 256 with its burn-in.
#
# Grid sizes: DRQN 5, FPP 9 each -> 23 configurations x 10 seeds = 230 runs
# (E145's DRQN sweep alone was 150).
#
# There is no DRQN arm without burn-in, for cost: a gap between FPP and the
# baseline is FPP plus the removal of burn-in, not FPP alone.
#
# Packing as E145's DRQN sweep: one process per run under MPS, 16 per GPU,
# 24h (its 1M runs took ~2h each at 15 per GPU). FPP is not yet timed on
# vulcan.
SWEEP=experiments/E150-fpp/foragax-sweep/ForagaxBig-v5/9

for alg in DRQN_LN_HINT10_B100K FPP_DRQN_T48_LN_HINT10_B100K FPP_DRQN_T8_LN_HINT10_B100K; do
    python scripts/slurm.py --cluster clusters/vulcan-gpu-mps.json --time 24:00:00 --runs 10 --force --entry src/continuing_main.py -e $SWEEP/${alg}.json
done
