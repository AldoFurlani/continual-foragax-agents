#!/bin/bash
# 10M eval, 30 seeds (10 for the RTU-DRQN variants and DRQN_T8). Run AFTER process_hypers.sh has filled the selected
# epsilon / alpha into ./9/, and only once no eval job is still running:
# scripts/slurm.py counts results on disk, so runs still in flight would be
# submitted again.
#
# The 1K arm is E144's DQN_LN_HINT / DQN_LN_HINT_TARGET / DRQN_LN_HINT eval,
# not re-run here.
#
# DQN: seeds run vmapped, 15 per process on one GPU, as in the sweep, rather
# than E144's one process per run (vulcan-gpu-mps-c8-16G, 4 jobs per config)
# -- ~8x less by scripts/slurm.py's estimate. The sweep's DQN jobs took 43 min
# (B10K) and ~22 min (B100K) per 1M steps, and vmapped step time barely depends
# on the number of runs, so a 10M eval job should take ~7h / ~4h.
#
# Why 15 runs per job: with no save_every, a run's 10M steps are one chunk, so
# every step's logged data stays on the GPU and lands in host memory at once
# at the end -- ~5.5 GB for 15 runs, the scale of the sweep's 150 x 1M jobs.
# 30 runs would be ~11 GB on each side, close to the job's 32 GB. 15 also
# keeps B100K's O(total buffer) per-step buffer-write cost at the sweep's.
EVAL=experiments/E145-buffer-size/foragax/ForagaxBig-v5/9

for alg in DQN_LN_HINT DQN_LN_HINT_TARGET; do
    python scripts/slurm.py --cluster clusters/vulcan-gpu-vmap-32G.json --tasks 15 --time 24:00:00 --runs 30 --force --entry src/continuing_main.py -e $EVAL/${alg}_B10K.json
    python scripts/slurm.py --cluster clusters/vulcan-gpu-vmap-32G.json --tasks 15 --time 24:00:00 --runs 30 --force --entry src/continuing_main.py -e $EVAL/${alg}_B100K.json
done

# DRQN: one process per run, 8 per GPU on vulcan-gpu-mps-c8-16G.json (16G host
# and 10% of the GPU each), as E144's eval: vulcan-gpu-mps.json hit host OOM
# on 10M runs (E144's 15-per-GPU eval jobs ran out of memory after ~17-18h).
# A 10M run takes ~20h: E145's DRQN sweep took ~2h per 1M steps at 15 per
# GPU, and E144's 10M runs were nearly done at 17-18h. 36h leaves ~1.8x margin
# and stays in vulcan's 3-day GPU partition.
# save_every 1M (from the sweep config) checkpoints the full agent state, so if
# a job still times out, re-run this line once no DRQN job is running and it
# resumes each unfinished run from its last checkpoint.
python scripts/slurm.py --cluster clusters/vulcan-gpu-mps-c8-16G.json --time 36:00:00 --runs 30 --force --entry src/continuing_main.py -e $EVAL/DRQN_LN_HINT_B100K.json

# The RTU-DRQN variants and the GRU DRQN at T=8 below run 10 seeds, not the 30
# of the agents above, for cost (a 30-seed real-time eval alone is ~0.55 core
# years): their confidence intervals are wider and should be read that way.
#
# DRQN-RTU: one process per run on CPU nodes, 8 per job at 32G each, as its
# sweep (the ~3.8 GB buffer of stored RTU traces does not fit an MPS slice,
# and 16G per run was not enough on vulcan). The sweep's 1M runs took ~2h, so
# a 10M run should take ~20h; 36h. save_every 1M checkpoints the full
# agent state, so a job that times out resumes as DRQN's does -- but each
# checkpoint holds the buffer, ~3.8 GB per run, ~38 GB for the 10 runs under
# $SCRATCH/checkpoints.
python scripts/slurm.py --cluster clusters/vulcan-cpu-32G.json --time 36:00:00 --runs 10 --force --entry src/continuing_main.py -e $EVAL/DRQN-RTU_LN_HINT_B100K.json

# DRQN-RTU-BPTT (T = 8, 48) and the GRU DRQN at T=8: CPU nodes as above, 16G
# each because a 10M run
# holds a 1M chunk of logged data in host memory (the GRU DRQN's 10M runs hit
# host OOM at 8G). Small buffers, so their 1M checkpoints are small too. Set
# --time from the sweep's timings: locally a 10M run would take ~7-10h.
for alg in DRQN-RTU-BPTT_T8 DRQN-RTU-BPTT_T48 DRQN_T8; do
    python scripts/slurm.py --cluster clusters/vulcan-cpu-16G.json --time 36:00:00 --runs 10 --force --entry src/continuing_main.py -e $EVAL/${alg}_LN_HINT_B100K.json
done
