#!/usr/bin/env bash
# MCQA DBM, seeds 0 and 1. Train, select by CAL IIA, then evaluate all three regimes.
set -euo pipefail
cd "$(dirname "$0")"
exec bash submit_mcqa_masks.sh pca dbm --epochs 10 --threshold-pct 5 --pca-rank full "$@"
