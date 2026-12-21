#!/bin/bash
#SBATCH --account=def-amw8
#SBATCH --job-name=E154-shell-game_foragax-sweep_report
#SBATCH --mem-per-cpu=2G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --output=/scratch/%u/logs/slurm-%j.out
#SBATCH --time=02:00:00

# Reads the finished sweep: first-guess accuracy of every agent
# (foragax/accuracy.py --sweep), then the hyper selection
# (select_hypers.py, which writes the eval configs under foragax/). Both read
# about 6000 run files of 4M steps, too much for a login node. For fir; submit
# from the repo root once every sweep job has finished:
#   sbatch experiments/E154-shell-game/foragax-sweep/report_job.sh
# The tables are in the job's log, /scratch/$USER/logs/slurm-<jobid>.out, and
# accuracy.csv etc. under results/E154-shell-game/foragax-sweep/.
set -e

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

# the environment, as the other job scripts set it up
module load arrow/19
cp -R .venv $SLURM_TMPDIR
PY=$SLURM_TMPDIR/.venv/bin/python

$PY experiments/E154-shell-game/foragax/accuracy.py --sweep
$PY experiments/E154-shell-game/foragax-sweep/select_hypers.py
