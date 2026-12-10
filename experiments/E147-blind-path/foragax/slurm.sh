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
# To run them alone:
#   CONDITIONS="long12 long16 long24 switch-k10" ONLY_FROZEN=1 bash experiments/E147-blind-path/foragax/slurm.sh
# (FROZEN="" for none of them.)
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
# To run a subset: CONDITIONS="straight turn4" bash experiments/E147-blind-path/foragax/slurm.sh
# To run the input-trace agents alone:
#   CONDITIONS="long12 long16 long24 switch-k10" ONLY_TRACES=1 bash experiments/E147-blind-path/foragax/slurm.sh
#
# Packing is E146's eval packing with limits scaled to 2M steps; not yet timed.
# Random runs on CPU nodes, where a scripted agent is fast.
EVAL=experiments/E147-blind-path/foragax
: "${CONDITIONS:=straight near2 turn2 turn4 long12 long16 long24 moving-k1 moving-k10 moving-k1000 turn2-no-fog turn2-pos turn4-no-fog turn4-pos long12-no-fog long12-pos long16-no-fog long16-pos long24-no-fog long24-pos moving-k10-no-fog moving-k10-pos switch-k1 switch-k10 switch-k1000 switch-k10-no-fog switch-k10-pos}"
: "${WINDOWS:=1 4 8 16 32}"
: "${AUX=dr act}"
: "${FROZEN=RealTimeActorCriticMLP BPTTActorCriticMLP_T1 BPTTActorCriticMLP_T32}"
: "${ONLY_FROZEN=}"
: "${TRACES=traces traces-reset traces-obs gpide}"
: "${ONLY_TRACES=}"

# Write the frozen-RTU configs of every plain agent whose hypers have been
# selected (make_configs.py; it overwrites no other eval config).
python experiments/E147-blind-path/make_configs.py | grep "frozen-RTU configs"

# An eval config that still holds sweep lists has had no hypers selected (its
# sweep did not run or did not finish): submitting it would run every sweep
# setting for 2M steps. Such configs are skipped.
submit() {  # submit <config> <scripts/slurm.py arguments...>
    local config=$1
    shift
    if [ ! -f "$config" ]; then
        return  # an auxiliary-loss config that make_configs.py has not written
    fi
    if python -c "
import json, sys
def swept(x):
    return isinstance(x, list) or (isinstance(x, dict) and any(swept(v) for v in x.values()))
sys.exit(swept(json.load(open(sys.argv[1]))['metaParameters']))" "$config"; then
        python scripts/slurm.py "$@" -e "$config"
    else
        echo "SKIPPED, no hypers selected yet: $config"
    fi
}

# The frozen-RTU agents (configs only on long12, long16, long24, switch-k10)
submit_frozen() {  # submit_frozen <condition directory> <RTU-PPO runs per GPU>
    local agent tag
    for agent in $FROZEN; do
        for tag in frozen frozen-rec; do
            case $agent in
                RealTime*) submit $EVAL/$1/5/$agent-$tag.json --cluster clusters/vulcan-gpu-vmap-32G.json --tasks $2 --time 03:00:00 --runs 30 --force --entry src/rtu_ppo.py ;;
                *) submit $EVAL/$1/5/$agent-$tag.json --cluster clusters/vulcan-gpu-vmap-32G.json --tasks 15 --time 02:00:00 --runs 30 --force --entry src/rtu_ppo.py ;;
            esac
        done
    done
}

# The input-trace agents (configs only on long12, long16, long24, switch-k10)
submit_traces() {  # submit_traces <condition directory>
    local tag
    for tag in $TRACES; do
        submit $EVAL/$1/5/ActorCriticMLP-$tag.json --cluster clusters/vulcan-gpu-vmap-32G.json --tasks 15 --time 02:00:00 --runs 30 --force --entry src/rtu_ppo.py
    done
}

for name in $CONDITIONS; do
    cond=ForagaxBlindPath-v1-$name
    if [ -n "$ONLY_TRACES" ]; then
        submit_traces $cond
        continue
    fi
    if [ -n "$ONLY_FROZEN" ]; then
        submit_frozen $cond 6  # no frozen agent on a -pos condition
        continue
    fi
    submit $EVAL/$cond/5/DQN.json --cluster clusters/vulcan-gpu-vmap-32G.json --tasks 15 --time 03:00:00 --runs 30 --force --entry src/continuing_main.py

    submit $EVAL/$cond/5/DRQN.json --cluster clusters/vulcan-cpu.json --time 06:00:00 --runs 30 --force --entry src/continuing_main.py

    submit $EVAL/$cond/5/ActorCriticMLP.json --cluster clusters/vulcan-gpu-vmap-32G.json --tasks 15 --time 02:00:00 --runs 30 --force --entry src/rtu_ppo.py

    # RTU-PPO's GPU memory grows with its input size: ~4.4 GiB per run with no
    # extra input, ~8 GiB with the 57 position inputs of the large fog (6 runs
    # asked for 47.85 GiB and died of RESOURCE_EXHAUSTED; ~38 GiB is usable).
    case $name in
        long*-pos|switch*-pos) rtu_tasks=3 ;;
        *-pos) rtu_tasks=4 ;;
        *) rtu_tasks=6 ;;
    esac
    submit $EVAL/$cond/5/RealTimeActorCriticMLP.json --cluster clusters/vulcan-gpu-vmap-32G.json --tasks $rtu_tasks --time 03:00:00 --runs 30 --force --entry src/rtu_ppo.py

    for T in $WINDOWS; do
        submit $EVAL/$cond/5/BPTTActorCriticMLP_T$T.json --cluster clusters/vulcan-gpu-vmap-32G.json --tasks 15 --time 02:00:00 --runs 30 --force --entry src/rtu_ppo.py
    done

    submit_frozen $cond $rtu_tasks
    submit_traces $cond

    # The auxiliary-loss agents (blind conditions only)
    for aux in $AUX; do
        submit $EVAL/$cond/5/RealTimeActorCriticMLP-aux-$aux.json --cluster clusters/vulcan-gpu-vmap-32G.json --tasks $rtu_tasks --time 03:00:00 --runs 30 --force --entry src/rtu_ppo.py
        for T in $WINDOWS; do
            submit $EVAL/$cond/5/BPTTActorCriticMLP_T$T-aux-$aux.json --cluster clusters/vulcan-gpu-vmap-32G.json --tasks 15 --time 02:00:00 --runs 30 --force --entry src/rtu_ppo.py
        done
    done

    # Random does not depend on the sweep; the controls have no Random config.
    if [ -f $EVAL/$cond/Baselines/Random.json ]; then
        submit $EVAL/$cond/Baselines/Random.json --cluster clusters/vulcan-cpu.json --time 01:00:00 --runs 30 --force --entry src/continuing_main.py
    fi
done
