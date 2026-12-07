#!/bin/bash -l
#SBATCH --job-name=mcqa_sdas_full
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="h200|a100"
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

set -euo pipefail

module load anaconda/2025.06.0
eval "$(conda shell.bash hook)"
conda activate ~/workspace/condaenv/MCQA

cd ~/workspace/plot_extension

DIM=${1:?Specify dimension}
SEED=${2:?Specify seed}

ROOT=results_dim_ablation_shared_banks
DATA_PATH=randomized_copycolors_include_ap_at_no_distractor

SDAS_DIR="$ROOT/seed${SEED}/dim${DIM}/SDAS"
BANK_DIR="$ROOT/seed${SEED}/shared_training_banks"

echo "===== SDAS ALL LAYERS | DIM=$DIM | SEED=$SEED ====="

# Reuse the controlled training wrapper from the existing pipeline.
PIPELINE=mcqa_ablate_dim_full.sh

if ! grep -q '^train_controlled()' "$PIPELINE"; then
    PIPELINE=mcqa_ablate_dim_train_only.sh
fi

TRAIN_FUNCTION=$(python - "$PIPELINE" <<'PY'
import re
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text()

match = re.search(
    r"^train_controlled\(\)\s*\{.*?^PY\s*\n\}",
    text,
    flags=re.MULTILINE | re.DOTALL
)

if match is None:
    raise RuntimeError("Cannot locate controlled training wrapper")

print(match.group(0))
PY
)

eval "$TRAIN_FUNCTION"

train_controlled standard "$SDAS_DIR" "$BANK_DIR" \
    --data-path "$DATA_PATH" \
    --result-dir "$SDAS_DIR" \
    --variables AT,AP,C \
    --layers all \
    --dim "$DIM" \
    --at-epochs 10 \
    --ap-epochs 10 \
    --c-epochs 20 \
    --seed "$SEED"

echo "===== FINISHED ====="
