#!/bin/bash
# 10M eval for E149: the input-trace agents of E147 on
# ForagaxSquareWaveTwoBiome-v11 and ForagaxBig-v5, 30 new seeds (seed_offset 0;
# the sweep used 1,000,000). Run AFTER foragax-sweep/process_hypers.sh has
# filled the selected hypers into ./<environment>/9/<agent>.json.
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
#   square-wave  ActorCriticMLP (plain PPO at the paper's selected hypers, run
#                again here), ActorCriticMLP-traces, -traces-obs
#   big          ActorCriticConv (plain conv PPO), ActorCriticConv-traces,
#                -traces-obs
# The RTU agents they are compared with are not run again: plot.sh reads their
# averages from E141, E142 and E148.
#
# To run a subset: ENVS="square-wave" bash experiments/E149-input-traces/foragax/slurm.sh
#
# Packing on Big is set by GPU memory (see below); limits are not
# timed for these agents.
# Then: sbatch experiments/E149-input-traces/foragax/process_data_job.sh
EVAL=experiments/E149-input-traces/foragax
: "${ENVS:=square-wave big}"
GPU="--cluster clusters/vulcan-gpu-vmap-32G.json --runs 30 --force --entry src/rtu_ppo.py"

# An eval config that still holds sweep lists has had no hypers selected:
# submitting it would run every sweep setting for 10M steps. Such configs are
# skipped.
submit() {  # submit <config> <scripts/slurm.py arguments...>
    local config=$1
    shift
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

for env in $ENVS; do
    case $env in
        square-wave)
            for agent in ActorCriticMLP ActorCriticMLP-traces ActorCriticMLP-traces-obs ActorCriticMLP-gpide; do
                submit $EVAL/ForagaxSquareWaveTwoBiome-v11/9/$agent.json $GPU --tasks 15 --time 06:00:00
            done
            ;;
        big)
            # Packing is set by GPU memory (about 41 GiB). A 10M job that
            # wants more does not die: it runs, and no run in it learns. At 15
            # per job ActorCriticConv wanted 59.5 GiB (4 GiB a run) and stayed
            # at 0.004 reward, where the same setting reaches 0.07 in a 1M run.
            # The warning to look for in $SCRATCH/job_output_<jobid>.txt is
            # "Can't reduce memory use". -traces-obs fits at 6 per GPU.
            # -gpide wanted 58.8 GiB at 6 (9.8 GiB a run), so 3.
            for agent in ActorCriticConv ActorCriticConv-traces; do
                submit $EVAL/ForagaxBig-v5/9/$agent.json $GPU --tasks 8 --time 12:00:00
            done
            submit $EVAL/ForagaxBig-v5/9/ActorCriticConv-traces-obs.json $GPU --tasks 6 --time 24:00:00
            submit $EVAL/ForagaxBig-v5/9/ActorCriticConv-gpide.json $GPU --tasks 3 --time 24:00:00
            ;;
        *) echo "unknown environment: $env (square-wave, big)" ;;
    esac
done
