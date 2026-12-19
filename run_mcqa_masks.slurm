#!/bin/bash -l
#SBATCH --job-name=mcqa_masks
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

stage=${1:?Specify a pipeline stage}
shift
case "$stage" in
  all|dbm_all)
    seed=${SLURM_ARRAY_TASK_ID:?Use one array task per seed}
    [[ $seed =~ ^[0-4]$ ]] || { echo "Invalid seed $seed" >&2; exit 1; }
    method=plot
    if [[ $stage == dbm_all ]]; then method=dbm; fi
    stage=all
    set -- "$@" --methods "$method" --seeds "$seed"
    ;;
  train|eval|select_eval)
    task=${SLURM_ARRAY_TASK_ID:?Use 0-4 for PLOT or 5-9 for DBM}
    [[ $task =~ ^[0-9]$ ]] || { echo "Invalid task $task" >&2; exit 1; }
    method=plot
    if ((task >= 5)); then method=dbm; fi
    set -- "$@" --methods "$method" --seeds "$((task % 5))"
    if [[ $stage == select_eval ]]; then
      python -u mcqa_mask_pipeline.py "$@" --stage select
      stage=eval
    fi
    ;;
  select)
    [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]] || { echo 'Select once across seeds' >&2; exit 1; }
    ;;
  *) echo "Unknown stage $stage" >&2; exit 1;;
esac
exec python -u mcqa_mask_pipeline.py "$@" --stage "$stage"
