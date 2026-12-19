#!/usr/bin/env bash
# Native and PCA PLOT share Stage A within each seed.
set -euo pipefail
cd "$(dirname "$0")"
seeds=${1-0,1}
if (( $# > 1 )) || [[ $seeds != 0 && $seeds != 1 && $seeds != 0,1 ]]; then
  echo 'Usage: bash submit_plot.sh [0|1|0,1]' >&2
  exit 1
fi
exec sbatch --array="$seeds" --job-name=mcqa_plot run_mcqa_masks.slurm plot_both
