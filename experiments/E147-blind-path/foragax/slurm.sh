#!/bin/bash
# 2M eval for E147, the Blind Path benchmark, 30 new seeds (seed_offset 0; the
# sweep used 1,000,000). Run AFTER foragax-sweep/process_hypers.sh has filled
# the selected hypers into ./<condition>/5/<agent>.json (until then those files
# still hold the sweep lists), and only once no eval job is still running.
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
# To run a subset: CONDITIONS="straight turn4" bash experiments/E147-blind-path/foragax/slurm.sh
#
# Packing is E146's eval packing with limits scaled to 2M steps; not yet timed.
# Random runs on CPU nodes, where a scripted agent is fast.
EVAL=experiments/E147-blind-path/foragax
: "${CONDITIONS:=straight near2 turn2 turn4 long12 long16 long24 moving-k1 moving-k10 moving-k1000 turn2-no-fog turn2-pos turn4-no-fog turn4-pos long12-no-fog long12-pos long16-no-fog long16-pos long24-no-fog long24-pos moving-k10-no-fog moving-k10-pos}"
: "${WINDOWS:=1 4 8 16 32}"

for name in $CONDITIONS; do
    cond=ForagaxBlindPath-v1-$name
    python scripts/slurm.py --cluster clusters/vulcan-gpu-vmap-32G.json --tasks 15 --time 03:00:00 --runs 30 --force --entry src/continuing_main.py -e $EVAL/$cond/5/DQN.json

    python scripts/slurm.py --cluster clusters/vulcan-cpu.json --time 06:00:00 --runs 30 --force --entry src/continuing_main.py -e $EVAL/$cond/5/DRQN.json

    python scripts/slurm.py --cluster clusters/vulcan-gpu-vmap-32G.json --tasks 15 --time 02:00:00 --runs 30 --force --entry src/rtu_ppo.py -e $EVAL/$cond/5/ActorCriticMLP.json

    # RTU-PPO's GPU memory grows with its input size: ~4.4 GiB per run with no
    # extra input, ~8 GiB with the 57 position inputs of the large fog (6 runs
    # asked for 47.85 GiB and died of RESOURCE_EXHAUSTED; ~38 GiB is usable).
    case $name in
        long*-pos) rtu_tasks=3 ;;
        *-pos) rtu_tasks=4 ;;
        *) rtu_tasks=6 ;;
    esac
    python scripts/slurm.py --cluster clusters/vulcan-gpu-vmap-32G.json --tasks $rtu_tasks --time 03:00:00 --runs 30 --force --entry src/rtu_ppo.py -e $EVAL/$cond/5/RealTimeActorCriticMLP.json

    for T in $WINDOWS; do
        python scripts/slurm.py --cluster clusters/vulcan-gpu-vmap-32G.json --tasks 15 --time 02:00:00 --runs 30 --force --entry src/rtu_ppo.py -e $EVAL/$cond/5/BPTTActorCriticMLP_T$T.json
    done

    # Random does not depend on the sweep; the controls have no Random config.
    if [ -f $EVAL/$cond/Baselines/Random.json ]; then
        python scripts/slurm.py --cluster clusters/vulcan-cpu.json --time 01:00:00 --runs 30 --force --entry src/continuing_main.py -e $EVAL/$cond/Baselines/Random.json
    fi
done
