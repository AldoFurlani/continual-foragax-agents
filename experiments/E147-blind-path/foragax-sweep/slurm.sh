#!/bin/bash
# Hyperparameter sweep for E147, the Blind Path benchmark, tuned at 200k steps
# = 10% of the 2M eval, 10 seeds. Each condition is tuned on its own.
#
# One fixed morel in the fog (ForagaxBlindPath-v1, src/environments/BlindPath.py):
# collecting it puts the agent back on the door cell, so each reward is a
# one-way walk through cells that all look the same. No oysters, deathcaps or
# clock. FOV 5.
#
# Conditions, one directory each (ForagaxBlindPath-v1-<condition>/5/<agent>.json),
# written by make_configs.py. goal = cells in from the door, rows down:
#   straight       4 in, 0 down   no turn: the sanity check        best 0.250
#   near2          2 in, 2 down   in sight of the door the whole way    0.250
#   turn2          4 in, 2 down   turn and 2 more cells, all blank      0.167
#   turn4          4 in, 4 down   turn and 4 more cells, all blank      0.125
#   long12, long16, long24        6+6, 8+8, 12+12, in a larger fog (15 x 25)
#                                                    0.083, 0.063, 0.042
#   moving-k1, -k10, -k1000       the morel moves every k collections
#   <task>-no-fog  control: the morel is visible within the FOV
#   <task>-pos     control: fog, plus the agent's position as input
# ("best" is the best possible average reward, 1 / distance.)
#
# Agents, with E146's sweep configs (the paper's XFinal ones) unchanged outside
# the environment block: DQN and ActorCriticMLP (PPO) have no memory; DRQN and
# RealTimeActorCriticMLP (RTU-PPO) do. BPTTActorCriticMLP_T<n> is RTU-PPO's
# network trained by backprop through a window of n steps (E142's config), at
# n = 1, 4, 8, 16 and 32: the walks are 4 to 24 steps long. To run other windows:
# WINDOWS="8 16" (and add them to make_configs.py if they are new).
#
# The RTU agents log rtu_r_mean and rtu_r_max every update: the mean and the
# largest eigenvalue magnitude of the RTU's recurrent matrix.
#
# To run a subset: CONDITIONS="straight turn4" bash experiments/E147-blind-path/foragax-sweep/slurm.sh
#
# Packing is E146's, with shorter limits for the 5x shorter runs; nothing here
# has been timed on the cluster yet. RTU-PPO stays at 6 per GPU (memory).
# scripts/slurm.py is idempotent: re-run to fill seeds lost to OOM or timeout,
# but only once the queue is empty.
SWEEP=experiments/E147-blind-path/foragax-sweep
: "${CONDITIONS:=straight near2 turn2 turn4 long12 long16 long24 moving-k1 moving-k10 moving-k1000 turn2-no-fog turn2-pos turn4-no-fog turn4-pos long12-no-fog long12-pos long16-no-fog long16-pos long24-no-fog long24-pos moving-k10-no-fog moving-k10-pos}"
: "${WINDOWS:=1 4 8 16 32}"

for name in $CONDITIONS; do
    cond=ForagaxBlindPath-v1-$name/5
    python scripts/slurm.py --cluster clusters/vulcan-gpu-vmap-32G.json --tasks 256 --time 01:00:00 --runs 10 --force --entry src/continuing_main.py -e $SWEEP/$cond/DQN.json

    python scripts/slurm.py --cluster clusters/vulcan-cpu.json --time 01:00:00 --runs 10 --force --entry src/continuing_main.py -e $SWEEP/$cond/DRQN.json

    python scripts/slurm.py --cluster clusters/vulcan-gpu-vmap-32G.json --tasks 54 --time 01:00:00 --runs 10 --force --entry src/rtu_ppo.py -e $SWEEP/$cond/ActorCriticMLP.json

    # RTU-PPO's GPU memory grows with its input size: ~4.4 GiB per run with no
    # extra input, ~8 GiB with the 57 position inputs of the large fog (6 runs
    # asked for 47.85 GiB and died of RESOURCE_EXHAUSTED; ~38 GiB is usable).
    case $name in
        long*-pos) rtu_tasks=3 ;;
        *-pos) rtu_tasks=4 ;;
        *) rtu_tasks=6 ;;
    esac
    python scripts/slurm.py --cluster clusters/vulcan-gpu-vmap-32G.json --tasks $rtu_tasks --time 01:00:00 --runs 10 --force --entry src/rtu_ppo.py -e $SWEEP/$cond/RealTimeActorCriticMLP.json

    for T in $WINDOWS; do
        python scripts/slurm.py --cluster clusters/vulcan-gpu-vmap-32G.json --tasks 50 --time 01:00:00 --runs 10 --force --entry src/rtu_ppo.py -e $SWEEP/$cond/BPTTActorCriticMLP_T$T.json
    done
done
