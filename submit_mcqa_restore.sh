#!/bin/bash
# Each method/dimension pair gets its own GPU allocation for seed 0.
set -euo pipefail
cd "$(dirname "$0")"
resume=0
if [[ $# == 1 && $1 == --resume ]]; then
    resume=1
    python mcqa_eval_restore.py --check-all
    active=$(squeue --me --noheader --format='%j')
    root=results_mcqa_restore
elif (( $# )); then
    echo "Usage: bash submit_mcqa_restore.sh [--resume]" >&2
    exit 2
fi
for dim in 32 64 128 256; do
    for method in SDAS GDAS-R GDAS-O; do
        name="mcqa_restore_${method}_d${dim}"
        if (( resume )); then
            folder="$root/d$dim/seed_0/$method"
            if [[ ! -d "$folder" && ${GDAS_AP_EPOCHS:-10} == 10 ]]; then
                folder="results_mcqa_restore_ap10/d$dim/seed_0/$method"
            fi
            if [[ -s "$folder/summary.csv" && -s "$folder/per_config.csv" ]]; then
                echo "[complete] $name"
                continue
            fi
            if grep -Fxq "$name" <<< "$active"; then
                echo "[queued] $name"
                continue
            fi
        fi
        echo "[MCQA Restore] $method d=$dim seed=0"
        sbatch --job-name="$name" eval_mcqa_restore.slurm "$method" "$dim"
    done
done
