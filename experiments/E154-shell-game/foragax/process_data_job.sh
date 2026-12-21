#!/bin/bash
#SBATCH --account=def-amw8
#SBATCH --job-name=E154-shell-game_foragax_process_data
#SBATCH --mem-per-cpu=16G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --output=/scratch/%u/logs/slurm-%j.out
#SBATCH --time=02:00:00

# Builds results/E154-shell-game/foragax/<condition>/data.parquet, which
# plot.sh reads, from the eval runs. Submit from the repo root once the eval
# jobs have finished:
#   sbatch experiments/E154-shell-game/foragax/process_data_job.sh
# (accuracy.py does not need this: it reads the runs' npz files.)
set -e

module load arrow/19

cp -R .venv $SLURM_TMPDIR

export MPLBACKEND=TKAgg
export OMP_NUM_THREADS=1
export POLARS_MAX_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NPROC=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export JAX_PLATFORMS=cpu

for name in swap-grow16 absolute-grow16 swap-k1 absolute-k1; do
    # conditions that were not run have no results directory
    [ -d results/E154-shell-game/foragax/ForagaxShellGame-v1-$name ] || continue
    $SLURM_TMPDIR/.venv/bin/python src/process_data.py experiments/E154-shell-game/foragax/ForagaxShellGame-v1-$name
done
