#!/usr/bin/env bash
# One task per variant. Seed 0 only unless another seed is explicitly requested.
set -euo pipefail
cd "$(dirname "$0")"
seed=${1-0}
if (( $# > 1 )) || [[ ! $seed =~ ^[0-9]+$ ]]; then
  echo "Usage: bash submit_gdbm.sh [seed]" >&2
  exit 1
fi
python3 mcqa_gdbm.py --seed "$seed" --check
for variant in gdbm_r gdbm_o; do
  sbatch --job-name="${variant}_s${seed}" run_gdbm.slurm "$variant" "$seed"
done
