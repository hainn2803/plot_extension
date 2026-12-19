#!/bin/bash -l
#SBATCH --job-name=dbm_diag
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="h200|a100"
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err

set -eo pipefail
module load anaconda/2025.06.0
eval "$(conda shell.bash hook)"
conda activate "${MCQA_ENV:-$HOME/workspace/condaenv/MCQA}"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

exec python -u diagnose_dbm.py "$@"
