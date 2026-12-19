#!/bin/bash -l
# Only standard-library Python is needed to select the shared two-seed grid.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
exec python3 -u mcqa_mask_pipeline.py "$@" --stage select
