#!/bin/bash
# Evals for E148: the frozen-RTU experiment of E147 on ForagaxBig-v5,
# ForagaxTimedMorel-v1 and ForagaxSquareWaveTwoBiome-v11, 30 seeds.
#
# A frozen-RTU agent is an RTU agent with RTU parameters left at their initial
# values, actor and critic (freeze_rtu in src/rtu_ppo.py):
#   <agent>-frozen      all of them (r, theta and the input weights): the RTU
#                       is a fixed random recurrence, only the layers around
#                       it learn
#   <agent>-frozen-rec  only the decay r and rotation theta
# Each runs at its plain agent's selected hypers, with the same seeds and
# length, and its config sits NEXT TO the plain agent's, so both end up in the
# same data.parquet (make_configs.py writes them, and is run below):
#   big          experiments/E141-unending-forager/foragax/ForagaxBig-v5/9/
#                    RealTimeActorCriticConv
#                experiments/E142-bptt/foragax/ForagaxBig-v5/9/
#                    BPTTActorCriticConv_T1, _T2 (the best window), _T16
#   timed-morel  experiments/E146-timed-morel/foragax/<condition>/<fov>/
#                    RealTimeActorCriticMLP, four conditions
#   square-wave  experiments/E142-bptt/foragax/ForagaxSquareWaveTwoBiome-v11/9/
#                    BPTTActorCriticMLP_T1, _T16, _T32
#                experiments/E148-frozen-rtu/foragax/ForagaxSquareWaveTwoBiome-v11/9/
#                    RealTimeActorCriticMLP, and the plain agent itself: a copy
#                    of the paper's (XFinal) eval config, run again here so that
#                    no agent is added to XFinal
# The other plain agents are NOT resubmitted: their results are E141's, E142's
# and E146's.
#
# To run a subset: ENVS="big timed-morel" bash experiments/E148-frozen-rtu/foragax/slurm.sh
#
# Packing and limits are the plain agents'; the frozen ones have not been timed.
# Afterwards, process the data of every experiment that got new agents:
#   sbatch experiments/E141-unending-forager/foragax/ForagaxBig-v5/process_data_job.sh
#   sbatch experiments/E142-bptt/foragax/ForagaxBig-v5/process_data_job.sh
#   sbatch experiments/E146-timed-morel/foragax/process_data_job.sh
#   sbatch experiments/E142-bptt/foragax/ForagaxSquareWaveTwoBiome-v11/process_data_job.sh
#   sbatch experiments/E148-frozen-rtu/foragax/process_data_job.sh
: "${ENVS:=big timed-morel square-wave}"
GPU="--cluster clusters/vulcan-gpu-vmap-32G.json --runs 30 --force --entry src/rtu_ppo.py"

python experiments/E148-frozen-rtu/make_configs.py

# A config that is missing or still holds sweep lists has had no hypers
# selected: submitting it would run every sweep setting. Such configs are skipped.
submit() {  # submit <config> <scripts/slurm.py arguments...>
    local config=$1
    shift
    if [ ! -f "$config" ]; then
        echo "SKIPPED, no config (the plain agent has no selected hypers): $config"
        return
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

for env in $ENVS; do
    case $env in
        big)
            # RTU-PPO Conv at 8 per GPU. At 15 per job XLA wanted 63.9 GiB (4.3
            # GiB a run) on a GPU with about 41 GiB: the job did not die, but no
            # run learned (reward 0 from 100k steps on). The warning to look for
            # in $SCRATCH/job_output_<jobid>.txt is "Can't reduce memory use".
            for tag in frozen frozen-rec; do
                submit experiments/E141-unending-forager/foragax/ForagaxBig-v5/9/RealTimeActorCriticConv-$tag.json $GPU --tasks 8 --time 12:00:00
                for T in 1 2 16; do
                    submit experiments/E142-bptt/foragax/ForagaxBig-v5/9/BPTTActorCriticConv_T$T-$tag.json $GPU --tasks 20 --time 12:00:00
                done
            done
            ;;
        timed-morel)
            for cond in ForagaxTimedMorel-v1-no-fog/17 ForagaxTimedMorel-v1-k1/5 ForagaxTimedMorel-v1-k1250/5 ForagaxTimedMorel-v1-fixed/5; do
                for tag in frozen frozen-rec; do
                    submit experiments/E146-timed-morel/foragax/$cond/RealTimeActorCriticMLP-$tag.json $GPU --tasks 6 --time 06:00:00
                done
            done
            ;;
        square-wave)
            for tag in frozen frozen-rec; do
                for T in 1 16 32; do
                    submit experiments/E142-bptt/foragax/ForagaxSquareWaveTwoBiome-v11/9/BPTTActorCriticMLP_T$T-$tag.json $GPU --tasks 20 --time 06:00:00
                done
            done
            # RTU-PPO at FOV 9 has not been timed with this packing (E146's, FOV 5)
            for agent in RealTimeActorCriticMLP RealTimeActorCriticMLP-frozen RealTimeActorCriticMLP-frozen-rec; do
                submit experiments/E148-frozen-rtu/foragax/ForagaxSquareWaveTwoBiome-v11/9/$agent.json $GPU --tasks 6 --time 12:00:00
            done
            ;;
        *) echo "unknown environment: $env (big, timed-morel, square-wave)" ;;
    esac
done
