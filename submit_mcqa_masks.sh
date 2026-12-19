#!/usr/bin/env bash
# Submit independent two-seed chains so DBM does not have to wait for PLOT.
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
cpu=()
if [[ -n ${MCQA_SELECT_PARTITION:-} ]]; then cpu+=(--partition="$MCQA_SELECT_PARTITION"); fi
for method in "${methods[@]}"; do
  indices=0,1
  if [[ $method == dbm ]]; then indices=5,6; fi
  name="mcqa_${method}_${basis}"
  if [[ $method == dbm && $basis == pca ]]; then
    opts=(--feature-basis pca --dbm-pca-mode standardized "$@")
    name="mcqa_dbm_pca_std"
  fi
  train=$(sbatch --parsable --array="$indices" --job-name="$name" run_mcqa_masks.slurm train "${opts[@]}")
  echo "$name train $train"
  if [[ $method == dbm ]]; then
    # Each array element waits only for its corresponding training task.
    eval_id=$(sbatch --parsable --dependency="aftercorr:${train%%;*}" --kill-on-invalid-dep=yes \
      --array="$indices" --job-name="${name}_eval" run_mcqa_masks.slurm select_eval "${opts[@]}")
    echo "$name per-seed select + eval $eval_id"
    continue
  fi
  # Submit a CPU-only script without inheriting the GPU SBATCH directives.
  select=$(sbatch --parsable --dependency="afterok:${train%%;*}" --kill-on-invalid-dep=yes \
    --job-name="${name}_select" "${cpu[@]}" --mem=2G --time=00:10:00 \
    --output="%x_%j.out" --error="%x_%j.err" \
    run_mcqa_mask_select.slurm \
    "${opts[@]}" --methods "$method" --seeds 0 1)
  echo "$name select $select"
  eval_id=$(sbatch --parsable --dependency="afterok:${select%%;*}" --kill-on-invalid-dep=yes \
    --array="$indices" --job-name="${name}_eval" run_mcqa_masks.slurm eval "${opts[@]}")
  echo "$name eval $eval_id"
done
