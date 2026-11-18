#!/bin/bash
# Hyperparameter sweep for E145 on ForagaxBig-v5, tuned at 1M steps = 10% of
# the 10M eval. Replay buffer size is the variable (<agent>_B<size>):
#   DQN_LN_HINT, DQN_LN_HINT_TARGET   10K and 100K
#   DRQN_LN_HINT                      100K, logging delta_q
#   DRQN-RTU_LN_HINT                  100K: DRQN with the GRU swapped for RTUs
#   DRQN-RTU-BPTT_T<T>_LN_HINT        100K: RTUs trained by T-BPTT, T = 8, 48
#   DRQN_T8_LN_HINT                   100K: the GRU DRQN at T = 8
#
# Every config is E144's with only buffer_size changed (plus delta_q_metric on
# DRQN), so E144's own runs (buffer_size 1000, same grids, seeds and code) are
# the 1K arm -- plot.sh stitches them in rather than re-running them.
# buffer_min_size stays at 50 so every size starts learning at the same step.
#
# What the sizes test, against ForagaxBig-v5's drift (each patch's reward holds
# for 1000 steps; a cycle takes 10K-1M steps; eaten-out patches regrow with a
# new reward function):
#   DQN 1K -> 10K     is DQN's late collapse (E144) a narrow-data effect?
#   10K -> 100K       does stale reward data slow tracking (ewm_biome_rank_5)?
#   DRQN 1K -> 100K   does the agent that did not collapse at 1K change, and do
#                     its stored hidden states go stale (delta_q_first/_last;
#                     the buffer fills over the first 100K steps, so its early
#                     trend is the state-age effect)?
# A 1M buffer is left out: a 1M-step sweep could never fill it.
#
# DRQN-RTU_LN_HINT_B100K is DRQN_LN_HINT_B100K with ForagerGRUNetReLU replaced
# by ForagerRTUNetReLU (same conv, dense layers, layer norm and scalar inputs;
# same alpha / epsilon grid). What has to differ:
#   d_hidden 32         32 RTUs give 64 recurrent features, the GRU's width.
#   sequence_length 1   RTUs carry their gradient traces forward online, so
#                       replay is single transitions, each stored with the
#                       state and traces the agent had when acting; no unroll,
#                       no burn-in (the net asserts T == 1), no delta_q.
#   batch 192           the GRU trains on 4 sequences x (64 - 16 burn-in) = 192
#                       transitions per update; this replays as many.
# The stored traces make the buffer big: 4 x 73 inputs x 32 units of float32
# per transition, ~38 KB, so ~3.8 GB at 100K against the GRU's ~130 MB.
# Those traces were computed under the weights the agent had when it acted --
# up to 100K steps old here -- which RTU-PPO, on-policy, never faces.
#
# DRQN-RTU-BPTT_T<T>_LN_HINT_B100K (ForagerBPTTRTUNetReLU) is the same RTU
# network unrolled over the replayed sequence and trained by backprop through
# it, as the GRU is: no traces, so the stored state is the 64 RTU components
# and the buffer is the GRU's size. With DRQN (GRU, T-BPTT) and DRQN-RTU (RTUs,
# real-time) it separates the cell from how it is trained.
#   T, the trained window, is 48 and 8, one file per T so selection cannot
#     tune the window away (E142; XN34 lost DRQN's that way).
#   burn_in_steps 16 at both, so sequence_length = T + 16. T=48 is exactly
#     DRQN_LN_HINT_B100K's 64 / 16 with the core swapped: only the cell differs.
#   batch = 192 / T, so both train on 192 transitions per update.
# DRQN_T8_LN_HINT_B100K is the GRU DRQN at T=8 (sequence_length 24, batch 24),
# so each window has both cells: GRU and RTU at T=48, GRU and RTU at T=8.
# Shorter windows (E142 found T=2 best for T-BPTT RTU-PPO) are left out for
# cost: with burn-in fixed at 16, an update unrolls 192/T sequences of T + 16
# steps, so locally T=2 ran at ~2x and T=1 at ~3.3x the GRU DRQN's step time.
#
# Packing:
# - DQN vmaps runs on one GPU. Vmapped runs each write their buffer at their
#   own index, which flashbax does with an out-of-place scatter costing
#   O(total buffer) per step (~6x slower steps at 100K than 10K on CPU), so
#   B100K packs 16 runs/job.
# - DRQN runs one process per run under MPS, 16 per GPU on vulcan-gpu-mps.json
#   as in E144's DRQN sweep: each gets ~2% of the GPU, room for the ~130 MB
#   buffer (if not, a run fails at start-up, when the buffer is allocated).
#   The 8-per-GPU vulcan-gpu-mps-c8-16G.json is for the 10M evals, where E144
#   hit host OOM on this profile.
#
# - DRQN-RTU runs one process per run on CPU nodes, 8 per job at 32G each: its
#   ~3.8 GB buffer does not fit an MPS slice of the GPU (~2% of it at 16 per
#   GPU). On vulcan a 1M run takes ~2h. 16G per run is not enough: at 15 runs
#   per 240G job, every job used all 240G and had one run OOM-killed (140 of
#   150 finished). Locally the peak was 7.2 GB with a full buffer, so the
#   extra on vulcan is unexplained. 4h; a run that times out restarts from zero.
# - DRQN-RTU-BPTT also runs one process per run on CPU nodes, 15 per job, at
#   8G each: its buffer is the GRU's size (~2.5 GB of host memory locally).
#   Locally, one thread: T=48 2.6 ms/step (~45 min per 1M), T=8 3.5 ms (~1h),
#   against the GRU DRQN's 3.2 ms. Not yet timed on vulcan, hence 12h.
#
# scripts/slurm.py is idempotent: re-run to fill seeds lost to OOM or timeout.
SWEEP=experiments/E145-buffer-size/foragax-sweep/ForagaxBig-v5/9

for alg in DQN_LN_HINT DQN_LN_HINT_TARGET; do
    python scripts/slurm.py --cluster clusters/vulcan-gpu-vmap-32G.json --tasks 256 --time 03:00:00 --runs 10 --force --entry src/continuing_main.py -e $SWEEP/${alg}_B10K.json
    python scripts/slurm.py --cluster clusters/vulcan-gpu-vmap-32G.json --tasks 16 --time 03:00:00 --runs 10 --force --entry src/continuing_main.py -e $SWEEP/${alg}_B100K.json
done

# DRQN: 24h as in E144 -- its 1M sweep runs took up to 9h, and a sweep run never
# reaches the 1M checkpoint, so one that times out restarts from zero.
python scripts/slurm.py --cluster clusters/vulcan-gpu-mps.json --time 24:00:00 --runs 10 --force --entry src/continuing_main.py -e $SWEEP/DRQN_LN_HINT_B100K.json

python scripts/slurm.py --cluster clusters/vulcan-cpu-32G.json --time 04:00:00 --runs 10 --force --entry src/continuing_main.py -e $SWEEP/DRQN-RTU_LN_HINT_B100K.json

# DRQN_T8 is not timed locally; expect about the RTU's T=8 step time.
for alg in DRQN-RTU-BPTT_T8 DRQN-RTU-BPTT_T48 DRQN_T8; do
    python scripts/slurm.py --cluster clusters/vulcan-cpu.json --time 12:00:00 --runs 10 --force --entry src/continuing_main.py -e $SWEEP/${alg}_LN_HINT_B100K.json
done
