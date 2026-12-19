#!/usr/bin/env bash
# One independent GPU per (basis, seed). Array index equals seed.
set -euo pipefail
cd "$(dirname "$0")"
seeds=${1-0,1}
mode=${2-top6}
if (( $# > 2 )) || [[ $seeds != 0 && $seeds != 1 && $seeds != 0,1 ]] ||
   [[ $mode != top6 && $mode != top1 ]]; then
  echo 'Usage: bash submit_plot.sh [0|1|0,1] [top6|top1]' >&2
  exit 1
fi
if [[ $mode == top6 ]]; then
  opts=(--plot-use-shortlist --plot-layer-top-k 6 --threshold-pct 5
        --reuse-plot-root results_mcqa_plot --result-root results_mcqa_plot_top6)
else
  opts=(--result-root results_mcqa_plot)
fi
for basis in native pca; do
  echo "PLOT $mode $basis seeds $seeds"
  sbatch --array="$seeds" --job-name="plot_${mode}_$basis" run_mcqa_masks.slurm all \
    --feature-basis "$basis" --batch-size 64 "${opts[@]}"
done
