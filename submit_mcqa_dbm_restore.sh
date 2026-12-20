#!/usr/bin/env bash
# Check every requested run before submitting one independent GPU job per lambda and basis.
set -euo pipefail
cd "$(dirname "$0")"

usage() {
    echo 'Usage: bash submit_mcqa_dbm_restore.sh [0.1|1|10|100|all] [native|pca|pca_std_rfull|sae|all]' >&2
    exit 2
}
if (( $# > 2 )); then usage; fi
case ${1-all} in
    all) lambdas=(0.1 1 10 100) ;;
    0.1|1|10|100|1.0|10.0|100.0) lambdas=("${1%.0}") ;;
    *) usage ;;
esac
case ${2-all} in
    all) bases=(native pca sae) ;;
    pca_std_rfull) bases=(pca) ;;
    native|pca|sae) bases=("$2") ;;
    *) usage ;;
esac
for lam in "${lambdas[@]}"; do
    for basis in "${bases[@]}"; do
        python mcqa_eval_dbm_restore.py --check --lambda "$lam" --basis "$basis" --seed 0
    done
done
for lam in "${lambdas[@]}"; do
    for basis in "${bases[@]}"; do
        echo "[Restore] DBM lambda=$lam basis=$basis seed=0"
        sbatch --job-name="mcqa_restore_dbm_${basis}_${lam}" eval_mcqa_dbm_restore.slurm "$lam" "$basis"
    done
done
