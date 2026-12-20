#!/bin/bash
# Each method/dimension pair gets its own GPU allocation for seed 0.
set -euo pipefail
cd "$(dirname "$0")"
if (( $# )); then
    echo "For a single job use sbatch eval_mcqa_restore.slurm METHOD DIM" >&2
    exit 2
fi
for dim in 32 64 128 256; do
    for method in SDAS GDAS-R GDAS-O; do
        echo "[MCQA Restore] $method d=$dim seed=0"
        sbatch --job-name="mcqa_restore_${method}_d${dim}" eval_mcqa_restore.slurm "$method" "$dim"
    done
done
