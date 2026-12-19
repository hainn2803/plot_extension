#!/usr/bin/env bash
# Each PLOT task fits, selects and evaluates one seed in a single allocation.
set -euo pipefail
cd "$(dirname "$0")"
basis=${1:-native}
case "$basis" in
  native|identity|pca) methods=(plot dbm);;
  sae) methods=(dbm);;
  *) echo "Expected native, pca or sae" >&2; exit 1;;
esac
if (( $# )); then shift; fi
if [[ ${1:-} == plot || ${1:-} == dbm ]]; then
  if [[ $basis == sae && $1 == plot ]]; then echo "SAE requires DBM" >&2; exit 1; fi
  methods=("$1")
  shift
fi
for flag in "$@"; do
  case "$flag" in
    --methods*|--stage*|--feature-basis*|--seeds*)
      echo "Use submit_mcqa_masks.sh BASIS [plot|dbm] [options] for seeds 0 and 1" >&2; exit 1;;
  esac
done
opts=(--feature-basis "$basis" "$@")
for method in "${methods[@]}"; do
  name="mcqa_${method}_${basis}"
  if [[ $method == plot ]]; then
    job=$(sbatch --parsable --array=0,1 --job-name="$name" run_mcqa_masks.slurm all "${opts[@]}")
    echo "$name per-seed fit + select + eval $job"
    continue
  fi
  indices=5,6
  if [[ $basis == pca ]]; then
    opts=(--feature-basis pca --dbm-pca-mode standardized "$@")
    name="mcqa_dbm_pca_std"
  fi
  train=$(sbatch --parsable --array="$indices" --job-name="$name" run_mcqa_masks.slurm train "${opts[@]}")
  echo "$name train $train"
  # Each DBM array element waits only for its corresponding training task.
  eval_id=$(sbatch --parsable --dependency="aftercorr:${train%%;*}" --kill-on-invalid-dep=yes \
    --array="$indices" --job-name="${name}_eval" run_mcqa_masks.slurm select_eval "${opts[@]}")
  echo "$name per-seed select + eval $eval_id"
done
