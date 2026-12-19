#!/usr/bin/env bash
# Each array task trains all layers, selects by controlled CAL, then evaluates on its own GPU.
set -euo pipefail
cd "$(dirname "$0")"
seed=${1-0}
usage() {
  echo "Usage: bash submit_dbm_topk.sh [seed] [64|128|both] [native|pca|sae|all]" >&2
  exit 1
}
if (( $# > 3 )) || [[ ! $seed =~ ^[0-4]$ ]]; then usage; fi
case ${2-both} in
  both) budgets=(64 128) ;;
  64|128) budgets=("$2") ;;
  *) usage ;;
esac
case ${3-all} in
  all) bases=(native pca sae) ;;
  native|pca|sae) bases=("$3") ;;
  *) usage ;;
esac
for k in "${budgets[@]}"; do
  for basis in "${bases[@]}"; do
    opts=(--feature-basis "$basis" --dbm-top-k "$k" --layers all --epochs 10 --threshold-pct 5
          --result-root "results_mcqa_dbm_topk/d${k}")
    if [[ $basis == pca ]]; then opts+=(--dbm-pca-mode standardized --pca-rank full); fi
    echo "DBM Top-$k $basis seed $seed"
    sbatch --array="$seed" --job-name="dbm${k}_${basis}" run_mcqa_masks.slurm dbm_all "${opts[@]}"
  done
done
