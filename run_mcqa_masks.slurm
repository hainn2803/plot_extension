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
  plot_both|all)
    seed=${SLURM_ARRAY_TASK_ID:?Use one array task per PLOT seed}
    [[ $seed =~ ^[0-4]$ ]] || { echo "Invalid PLOT seed $seed" >&2; exit 1; }
    if [[ $stage == plot_both ]]; then
      (( $# == 0 )) || { echo 'plot_both takes no options' >&2; exit 1; }
      root=results_mcqa_plot
      common=(--methods plot --seeds "$seed" --stage all --batch-size 64 --result-root "$root")
      python -u mcqa_mask_pipeline.py "${common[@]}" --feature-basis native
      exec python -u mcqa_mask_pipeline.py "${common[@]}" --feature-basis pca \
        --reuse-coarse-root "$root/native"
    fi
    set -- "$@" --methods plot --seeds "$seed"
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
