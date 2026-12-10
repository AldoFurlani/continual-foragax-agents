#!/bin/bash
# Hyperparameter sweep for E149: the input-trace agents of E147 on
# ForagaxSquareWaveTwoBiome-v11 and ForagaxBig-v5, tuned at 1M steps = 10% of
# the 10M eval, 10 seeds, 27 settings each.
#
# An input-trace agent is PPO, with no recurrent layer, given decaying averages
# of its own inputs at five fixed time scales (decays 0.5 to 0.997; "Input
# traces" in src/rtu_ppo.py). Nothing in its memory is learned.
#   <PPO agent>-traces      traces of the last action and reward
#   <PPO agent>-traces-obs  and of the observation and its change
#   <PPO agent>-gpide       the encoder of the paper these follow (Char &
#                           Schneider, 2023): faster rates (decays 0 to 0.9),
#                           the sum of the last 64 inputs, and a learned
#                           projection of each trace, a normalisation and a decoder
#
#   square-wave  ActorCriticMLP-traces, -traces-obs, -gpide, FOV 9, with the paper's
#                (XFinal's) PPO sweep config. Plain PPO is not swept again: its
#                eval uses XFinal's selected hypers.
#   big          ActorCriticConv (plain conv PPO: RTU-PPO Conv's network
#                without the RTU, not run before on this setting),
#                ActorCriticConv-traces, -traces-obs, -gpide, FOV 9, with E141's config
#
# To run a subset: ENVS="square-wave" bash experiments/E149-input-traces/foragax-sweep/slurm.sh
#
# Packing: PPO's from E146 (54 runs per GPU) and RTU-PPO Conv's from E141 (24).
# Neither has been timed for these agents at FOV 9; the traces of the
# observation add 2,455 inputs. scripts/slurm.py is idempotent: re-run to fill
# seeds lost to OOM or timeout, but only once the queue is empty.
#
# Then: sbatch experiments/E149-input-traces/foragax-sweep/process_hypers.sh
SWEEP=experiments/E149-input-traces/foragax-sweep
: "${ENVS:=square-wave big}"
GPU="--cluster clusters/vulcan-gpu-vmap-32G.json --runs 10 --force --entry src/rtu_ppo.py"

python experiments/E149-input-traces/make_configs.py

for env in $ENVS; do
    case $env in
        square-wave)
            for agent in ActorCriticMLP-traces ActorCriticMLP-traces-obs ActorCriticMLP-gpide; do
                python scripts/slurm.py $GPU --tasks 54 --time 03:00:00 -e $SWEEP/ForagaxSquareWaveTwoBiome-v11/9/$agent.json
            done
            ;;
        big)
            for agent in ActorCriticConv ActorCriticConv-traces ActorCriticConv-traces-obs ActorCriticConv-gpide; do
                python scripts/slurm.py $GPU --tasks 24 --time 03:00:00 -e $SWEEP/ForagaxBig-v5/9/$agent.json
            done
            ;;
        *) echo "unknown environment: $env (square-wave, big)" ;;
    esac
done
