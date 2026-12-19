#!/usr/bin/env bash
# MCQA DBM, seeds 0 and 1. Train, select by CAL IIA, then evaluate all three regimes.
set -euo pipefail
cd "$(dirname "$0")"
exec bash submit_mcqa_masks.sh sae dbm --epochs 10 --threshold-pct 5 --sae-release gemma-scope-2b-pt-res-canonical --sae-id-template "layer_{layer}/width_16k/canonical" "$@"
