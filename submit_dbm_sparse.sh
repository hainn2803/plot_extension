#!/usr/bin/env bash
# One independent train/select/eval job per (seed, basis, fixed lambda).
set -euo pipefail
cd "$(dirname "$0")"
seed=${1-0}
if (( $# > 2 )) || [[ ! $seed =~ ^[0-4]$ ]]; then
  echo 'Usage: bash submit_dbm_sparse.sh [seed] [native|pca|sae|all]' >&2
  exit 1
fi
case ${2-all} in
  all) bases=(native pca sae) ;;
  native|pca|sae) bases=("$2") ;;
  *) echo "Expected native, pca, sae or all" >&2; exit 1 ;;
esac
for basis in "${bases[@]}"; do
  for lam in 0.1 1 10 100; do
    opts=(--feature-basis "$basis" --layers all --epochs 10 --threshold-pct 5
          --dbm-regularization "$lam" --reuse-dbm-trials results_mcqa_dbm_sparse/sweep
          --result-root "results_mcqa_dbm_lambda/lambda_${lam}")
    if [[ $basis == pca ]]; then opts+=(--dbm-pca-mode standardized --pca-rank full); fi
    echo "DBM $basis lambda=$lam seed=$seed"
    sbatch --array="$seed" --job-name="dbm_${lam}_${basis}" run_mcqa_masks.slurm dbm_all "${opts[@]}"
  done
done
