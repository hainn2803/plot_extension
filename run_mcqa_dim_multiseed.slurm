#!/bin/bash -l
#SBATCH --job-name=mcqa_dim
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="h200|a100"
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

set -eo pipefail
module load anaconda/2025.06.0
eval "$(conda shell.bash hook)"
conda activate ~/workspace/condaenv/MCQA
cd ~/workspace/plot_extension

DIM=${1:?Specify dimension}
case "$DIM" in 32|64|128|256) ;; *) echo "Invalid dimension: $DIM" >&2; exit 1;; esac
export SEEDS="${3:?Specify seed}"
export STAGE=${2:-all}
export DIMS="$DIM"
export ROOT=results_dim_ablation_shared_banks
export PYTHONUNBUFFERED=1
nvidia-smi
bash mcqa_ablate_dim_full.sh
