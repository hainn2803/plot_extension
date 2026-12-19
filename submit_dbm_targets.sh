#!/usr/bin/env bash
# Both requested widths share the same positive-lambda sweeps within a task.
set -euo pipefail
cd "$(dirname "$0")"
seed=${1-0}
if (( $# > 2 )) || [[ ! $seed =~ ^[0-4]$ ]]; then
  echo 'Usage: bash submit_dbm_targets.sh [seed] [native|pca|sae|all]' >&2
  exit 1
fi
case ${2-all} in
  all) bases=(native pca sae) ;;
  native|pca|sae) bases=("$2") ;;
  *) echo "Expected native, pca, sae or all" >&2; exit 1 ;;
esac
for basis in "${bases[@]}"; do
  opts=(--feature-basis "$basis" --layers all --epochs 10 --threshold-pct 5
        --dbm-targets 64 128 --dbm-lambdas 0.1 1 10 100 --dbm-refine 2
        --result-root results_mcqa_dbm_sparse)
  if [[ $basis == pca ]]; then opts+=(--dbm-pca-mode standardized --pca-rank full); fi
  echo "Regularized DBM $basis seed $seed"
  sbatch --array="$seed" --job-name="dbm_l1_${basis}" run_mcqa_masks.slurm dbm_all "${opts[@]}"
done
