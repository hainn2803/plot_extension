#!/usr/bin/env bash
# One independent GPU per (basis, seed). Array index equals seed.
set -euo pipefail
cd "$(dirname "$0")"
seeds=${1-0,1}
if (( $# > 1 )) || [[ $seeds != 0 && $seeds != 1 && $seeds != 0,1 ]]; then
  echo 'Usage: bash submit_plot.sh [0|1|0,1]' >&2
  exit 1
fi
for basis in native pca; do
  echo "PLOT $basis seeds $seeds"
  sbatch --array="$seeds" --job-name="plot_$basis" run_mcqa_masks.slurm all \
    --feature-basis "$basis" --batch-size 64 --result-root results_mcqa_plot
done
