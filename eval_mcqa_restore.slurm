#!/bin/bash -l
#SBATCH --job-name=mcqa_restore
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="h200|a100"
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ $# != 2 || ! $1 =~ ^(SDAS|GDAS-R|GDAS-O)$ || ! $2 =~ ^(32|64|128|256)$ ]]; then
    echo "Usage: sbatch eval_mcqa_restore.slurm {SDAS|GDAS-R|GDAS-O} {32|64|128|256}" >&2
    exit 2
fi
module load anaconda/2025.06.0
eval "$(conda shell.bash hook)"
conda activate "${MCQA_ENV:-$HOME/workspace/condaenv/MCQA}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
exec python -u mcqa_eval_restore.py --method "$1" --dim "$2" --seed 0
