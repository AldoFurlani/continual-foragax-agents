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
#   moving-k1, -k10, -k1000       the morel moves every k collections, to a
#                                 random cell of the (7 x 9) fog
#   switch-k1, -k10, -k1000       the morel switches between two places every k
#                                 collections: 6 in and 6 down, 6 in and 6 up
#                                 (12 steps each, 15 x 25 fog)        0.083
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
# <RTU agent>-aux-dr and -aux-act are the RTU agents (RTU-PPO and the T-BPTT
# windows) with an auxiliary loss on the RTU output, on the blind conditions
# only (long*, switch-k*; AUX="dr act", AUX="" for none):
#   dr   dead reckoning: predict the sum of the agent's own moves since its
#        last reward
#   act  past actions: predict the action taken 1, 2, 4, 8 and 16 steps ago
# Neither uses the environment state (src/rtu_ppo.py, "Auxiliary losses").
# Their other hypers are the ones selected for the plain agent on the same
# condition; only the loss weight aux_coef is swept (0.01, 0.1, 1). So their
# configs exist only once the plain agent has been through process_hypers.sh
# and make_configs.py has been run again (see make_configs.py).
#
# The frozen-RTU agents are RTU agents with RTU parameters left at their
# initial values, actor and critic (freeze_rtu in src/rtu_ppo.py):
#   <RTU agent>-frozen      all of them (r, theta and the input weights): the
#                           RTU is a fixed random recurrence and only the
#                           layers around it learn
#   <RTU agent>-frozen-rec  only the decay r and rotation theta: the units'
#                           time scales are fixed, their input weights learn
# If one does as well as the plain agent, the plain agent did not need to
# train what was frozen. RTU-PPO and the T-BPTT windows 1 and 32, on long12,
# long16, long24 and switch-k10. They have no sweep: each runs the eval at the
# hypers selected for its plain agent on the same condition, with the same
# seeds (make_configs.py copies them once process_hypers.sh has run).
#
# ActorCriticMLP-traces, -traces-reset and -traces-obs are PPO, with no
# recurrent layer, given decaying averages of its own inputs at five fixed time
# scales (decays 0.5 to 0.997; "Input traces" in src/rtu_ppo.py). Nothing in
# the memory is learned. On long12, long16, long24 and switch-k10, with PPO's
# sweep (TRACES="" for none):
#   traces        of the last action and reward
#   traces-reset  and a second set, summed since the last reward: here that is
#                 close to the agent's position, so it is told more than the rest
#   traces-obs    of the last action and reward, the observation and its change
#   gpide         the encoder of the paper these follow (Char & Schneider, 2023),
#                 its smoothing and summation heads: faster rates (decays 0 to
#                 0.9), the sum of the last 64 inputs, and a learned projection
#                 of each trace, a normalisation and a decoder. Named
#                 ActorCriticMLP-gpide; the others are ActorCriticMLP-<name>.
#
# To run a subset: CONDITIONS="straight turn4" bash experiments/E147-blind-path/foragax-sweep/slurm.sh
# To sweep the input-trace agents alone:
#   CONDITIONS="long12 long16 long24 switch-k10" ONLY_TRACES=1 bash experiments/E147-blind-path/foragax-sweep/slurm.sh
#
# Packing is E146's, with shorter limits for the 5x shorter runs; nothing here
# has been timed on the cluster yet. RTU-PPO stays at 6 per GPU (memory).
# scripts/slurm.py is idempotent: re-run to fill seeds lost to OOM or timeout,
# but only once the queue is empty.
SWEEP=experiments/E147-blind-path/foragax-sweep
: "${CONDITIONS:=straight near2 turn2 turn4 long12 long16 long24 moving-k1 moving-k10 moving-k1000 turn2-no-fog turn2-pos turn4-no-fog turn4-pos long12-no-fog long12-pos long16-no-fog long16-pos long24-no-fog long24-pos moving-k10-no-fog moving-k10-pos switch-k1 switch-k10 switch-k1000 switch-k10-no-fog switch-k10-pos}"
: "${WINDOWS:=1 4 8 16 32}"
: "${AUX=dr act}"
: "${TRACES=traces traces-reset traces-obs gpide}"
: "${ONLY_TRACES=}"

# Write the auxiliary-loss configs of every plain agent whose hypers have been
# selected since the last run (make_configs.py; it changes nothing else).
python experiments/E147-blind-path/make_configs.py | grep "auxiliary-loss configs"

# The input-trace agents (configs only on long12, long16, long24, switch-k10).
# PPO's packing; the traces add at most a few hundred inputs.
submit_traces() {  # submit_traces <condition>/5
    local tag config
    for tag in $TRACES; do
        config=$SWEEP/$1/ActorCriticMLP-$tag.json
        [ -f $config ] || continue
        python scripts/slurm.py --cluster clusters/vulcan-gpu-vmap-32G.json --tasks 54 --time 01:00:00 --runs 10 --force --entry src/rtu_ppo.py -e $config
    done
}

for name in $CONDITIONS; do
    cond=ForagaxBlindPath-v1-$name/5
    if [ -n "$ONLY_TRACES" ]; then
        submit_traces $cond
        continue
    fi
    python scripts/slurm.py --cluster clusters/vulcan-gpu-vmap-32G.json --tasks 256 --time 01:00:00 --runs 10 --force --entry src/continuing_main.py -e $SWEEP/$cond/DQN.json

    python scripts/slurm.py --cluster clusters/vulcan-cpu.json --time 01:00:00 --runs 10 --force --entry src/continuing_main.py -e $SWEEP/$cond/DRQN.json

    python scripts/slurm.py --cluster clusters/vulcan-gpu-vmap-32G.json --tasks 54 --time 01:00:00 --runs 10 --force --entry src/rtu_ppo.py -e $SWEEP/$cond/ActorCriticMLP.json

    # RTU-PPO's GPU memory grows with its input size: ~4.4 GiB per run with no
    # extra input, ~8 GiB with the 57 position inputs of the large fog (6 runs
    # asked for 47.85 GiB and died of RESOURCE_EXHAUSTED; ~38 GiB is usable).
    case $name in
        long*-pos|switch*-pos) rtu_tasks=3 ;;
        *-pos) rtu_tasks=4 ;;
        *) rtu_tasks=6 ;;
    esac
    python scripts/slurm.py --cluster clusters/vulcan-gpu-vmap-32G.json --tasks $rtu_tasks --time 01:00:00 --runs 10 --force --entry src/rtu_ppo.py -e $SWEEP/$cond/RealTimeActorCriticMLP.json

    for T in $WINDOWS; do
        python scripts/slurm.py --cluster clusters/vulcan-gpu-vmap-32G.json --tasks 50 --time 01:00:00 --runs 10 --force --entry src/rtu_ppo.py -e $SWEEP/$cond/BPTTActorCriticMLP_T$T.json
    done

    submit_traces $cond

    # The auxiliary-loss agents: 3 settings (aux_coef) x 10 seeds each. Their
    # configs are missing until the plain agent's hypers have been selected.
    for aux in $AUX; do
        config=$SWEEP/$cond/RealTimeActorCriticMLP-aux-$aux.json
        if [ -f $config ]; then
            python scripts/slurm.py --cluster clusters/vulcan-gpu-vmap-32G.json --tasks $rtu_tasks --time 01:00:00 --runs 10 --force --entry src/rtu_ppo.py -e $config
        else
            case $name in long*-*|switch*-*) ;; long*|switch*) echo "NO CONFIG YET (select the plain agent's hypers, then make_configs.py): $config" ;; esac
        fi
        for T in $WINDOWS; do
            config=$SWEEP/$cond/BPTTActorCriticMLP_T$T-aux-$aux.json
            if [ -f $config ]; then
                python scripts/slurm.py --cluster clusters/vulcan-gpu-vmap-32G.json --tasks 50 --time 01:00:00 --runs 10 --force --entry src/rtu_ppo.py -e $config
            else
                case $name in long*-*|switch*-*) ;; long*|switch*) echo "NO CONFIG YET (select the plain agent's hypers, then make_configs.py): $config" ;; esac
            fi
        done
    done
done
