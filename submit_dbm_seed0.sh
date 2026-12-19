#!/usr/bin/env bash
# Convert active default DBM arrays from pooled selection to per-seed selection.
# Run once: bash submit_dbm_seed0.sh TRAIN_ARRAY_ID [TRAIN_ARRAY_ID ...]
set -euo pipefail
cd "$(dirname "$0")"
(( $# )) || { echo 'Supply DBM training array IDs' >&2; exit 2; }
for id in "$@"; do
    [[ $id =~ ^[0-9]+$ ]] || exit 2
    # Check full job names and actual dependency edges, never infer consecutive IDs.
    queue=$(squeue --me -h -r -o '%F|%K|%j|%T|%E|%Z')
    lookup() {
        awk -F'|' -v dep="$1" -v name="$2" -v here="$PWD" '
          $4=="PENDING" && $6==here && $5 ~ ("^afterok:" dep "($|[(])") &&
          (name=="" ? $3 ~ /^mcqa_dbm_(native|pca|sae)_select$/ : $3==name) {
            print $1, $3
          }' <<< "$queue" | sort -u
    }
    sel=$(lookup "$id" "")
    if [[ ! $sel =~ ^([0-9]+)\ mcqa_dbm_(native|pca|sae)_select$ ]]; then
        echo "$id: no unique pending joint selection in this checkout. Skipping."
        continue
    fi
    select_id=${BASH_REMATCH[1]}
    basis=${BASH_REMATCH[2]}
    name="mcqa_dbm_${basis}_eval"
    old=$(lookup "$select_id" "$name")
    if [[ ! $old =~ ^([0-9]+)\ $name$ ]]; then
        echo "$id: no unique pending joint evaluation. Skipping."
        continue
    fi
    eval_id=${BASH_REMATCH[1]}
    # Retire only a pending preview tied to this exact seed-0 task, if any.
    preview=$(lookup "${id}_5" "early0_$basis")
    if [[ -n $preview && ! $preview =~ ^[0-9]+\ early0_${basis}$ ]]; then
        echo "$id: ambiguous preview jobs. Skipping."
        continue
    fi
    # Queue replacements before retiring the old chain. Never cancel training.
    new=$(sbatch --parsable --hold --array=5,6 --dependency="aftercorr:$id" \
        --kill-on-invalid-dep=yes --job-name="$name" run_mcqa_masks.slurm \
        select_eval --feature-basis "$basis" --threshold-pct 5)
    new=${new%%;*}
    echo "$basis train $id -> per-seed select/eval $new"
    # Holding selection prevents it from starting during the switch.
    if ! scontrol hold "$select_id"; then
        scancel "$new"
        echo "Could not hold $select_id, leaving existing jobs unchanged" >&2
        exit 1
    fi
    if [[ $(squeue --me -h -j "$select_id" -o '%T') != PENDING ]]; then
        scancel "$new"
        echo "Selection already started, skipping $id" >&2
        continue
    fi
    if [[ -n $preview ]]; then
        scancel --state=PENDING "${preview%% *}"
    fi
    scancel "$eval_id" "$select_id"
    scontrol release "$new"
done
