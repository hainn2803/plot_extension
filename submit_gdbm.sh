#!/usr/bin/env bash
# One independent GPU job per variant and seed. Validate both baselines first.
set -euo pipefail
cd "$(dirname "$0")"
seeds=(0 1)
if (( $# )); then
  if (( $# != 1 )) || [[ ! $1 =~ ^[0-9]+$ ]]; then
    echo "Usage: bash submit_gdbm.sh [seed]" >&2
    exit 1
  fi
  seeds=("$1")
fi
for seed in "${seeds[@]}"; do
  python3 mcqa_gdbm.py --seed "$seed" --check
done
for seed in "${seeds[@]}"; do
  for variant in gdbm_r gdbm_o; do
    sbatch --job-name="${variant}_w1_s${seed}" run_gdbm.slurm "$variant" "$seed"
  done
done
