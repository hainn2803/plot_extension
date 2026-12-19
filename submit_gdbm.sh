#!/usr/bin/env bash
# Independent GPU jobs. Optional arguments select a single seed and the loss weights.
set -euo pipefail
cd "$(dirname "$0")"
if (( $# > 2 )) || { (( $# > 0 )) && [[ ! $1 =~ ^[0-9]+$ ]]; }; then
  echo "Usage: bash submit_gdbm.sh [seed [1|2|both]]" >&2
  exit 1
fi
seeds=(0 1)
if (( $# > 0 )); then seeds=("$1"); fi
case "${2-1}" in
  1|2) coefs=("${2-1}") ;;
  both) coefs=(1 2) ;;
  *) echo "Expected 1, 2 or both for the coefficient" >&2; exit 1 ;;
esac
for seed in "${seeds[@]}"; do
  python3 mcqa_gdbm.py --seed "$seed" --check
done
for seed in "${seeds[@]}"; do
  for coef in "${coefs[@]}"; do
    for variant in gdbm_r gdbm_o; do
      sbatch --job-name="${variant}_w${coef}_s${seed}" run_gdbm.slurm "$variant" "$seed" "$coef"
    done
  done
done
