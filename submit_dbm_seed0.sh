#!/bin/bash -l
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="h200|a100"
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Attach an independent seed-0 evaluation to existing DBM training arrays.
# Usage: bash submit_dbm_seed0.sh TRAIN_ARRAY_ID [TRAIN_ARRAY_ID ...]
# For the default MCQA data, result root, PCA rank 512 and canonical SAE.
set -eo pipefail

if [[ ${1:-} == --worker ]]; then
    cd "${SLURM_SUBMIT_DIR:?}"
    basis=$2
    case "$basis" in
        native|sae) folder=$basis ;;
        pca) folder=pca_r512 ;;
        *) exit 2 ;;
    esac
    src="$PWD/results_mcqa_masks/$folder/dbm_seed_0"
    out="$PWD/results_mcqa_masks/early_seed0"
    dst="$out/$folder/dbm_seed_0"
    mkdir -p "$dst"
    exec 9>"$dst/.eval.lock"
    flock -n 9 || { echo "Already evaluating $basis seed 0" >&2; exit 1; }
    # Only training inputs are shared. Selection, banks and metrics stay private.
    for item in run_manifest.json summary.csv trained_handles; do
        [[ -e "$src/$item" ]] || { echo "Missing $src/$item" >&2; exit 1; }
        if [[ ! -e "$dst/$item" ]]; then ln -s "$src/$item" "$dst/$item"; fi
        [[ "$src/$item" -ef "$dst/$item" ]] || exit 1
    done
    module load anaconda/2025.06.0
    eval "$(conda shell.bash hook)"
    conda activate "${MCQA_ENV:-$HOME/workspace/condaenv/MCQA}"
    export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
    opts=(--methods dbm --seeds 0 --feature-basis "$basis" --result-root "$out" --threshold-pct 5)
    python -u mcqa_mask_pipeline.py --stage select "${opts[@]}"
    exec python -u mcqa_mask_pipeline.py --stage eval "${opts[@]}"
fi

set -u
cd "$(dirname "$0")"
(( $# )) || { echo "Usage: bash submit_dbm_seed0.sh TRAIN_ARRAY_ID ..." >&2; exit 2; }
declare -A seen=()
for job in "$@"; do
    id=${job%_5}
    [[ $id =~ ^[0-9]+$ ]] || { echo "Invalid array ID: $job" >&2; exit 2; }
    task=${id}_5
    # Resolve the basis by full job name, independent of submission order.
    name=$(squeue --me -h -r -j "$task" -o '%j' 2>/dev/null || true)
    deps=("--dependency=afterok:$task" --kill-on-invalid-dep=yes)
    if [[ -z $name ]]; then
        record=$(sacct -X -n -P -j "$task" -o JobID,JobName%80,State |
                 awk -F'|' -v id="$task" '$1==id && $3=="COMPLETED" {print $2; exit}')
        name=$record
        deps=()
    fi
    case "$name" in
        mcqa_dbm_native|mcqa_dbm_pca|mcqa_dbm_sae) basis=${name#mcqa_dbm_} ;;
        *) echo "Cannot verify DBM training task $task (name '$name')" >&2; exit 1 ;;
    esac
    [[ -z ${seen[$basis]:-} ]] || { echo "Duplicate $basis" >&2; exit 2; }
    seen[$basis]=1
    echo "$task -> $basis seed 0 selection and evaluation"
    sbatch "${deps[@]}" --job-name="early0_$basis" submit_dbm_seed0.sh --worker "$basis"
done
