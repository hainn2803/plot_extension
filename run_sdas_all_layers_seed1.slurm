#!/bin/bash
#SBATCH --job-name=sdas_all_s1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="a100|h200"
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=15:00:00
#SBATCH --output=sdas_all_s1_%j.out
#SBATCH --error=sdas_all_s1_%j.err

set -e

module load anaconda/2025.06.0
eval "$(conda shell.bash hook)"
conda activate ~/workspace/condaenv/MCQA

cd ~/workspace/mcqa-diverse

DATASET=data_mcqa_3objects_v4_full_balanced_seed1_800_200_200
SDAS=results_mcqa_3objects_v4_full_balanced_sdas_seed1_ep10

if [ ! -f "$DATASET/metadata.json" ]; then
    python -u mcqa_dataset_3objects.py \
        --output "$DATASET" \
        --model meta-llama/Llama-3.1-8B \
        --dtype bfloat16 \
        --device cuda:0 \
        --seed 1 \
        --split-seed 0 \
        --n-train 800 \
        --n-cal 200 \
        --n-test 200 \
        --batch-size 16 \
        --max-candidates 500000
fi

python -u mcqa_sdas_3objects.py \
    --dataset "$DATASET" \
    --output "$SDAS" \
    --seed 1 \
    --epochs 10 \
    --dim 128 \
    --lr 0.01 \
    --train-batch-size 8 \
    --eval-batch-size 16 \
    --variables O1_swap O2_swap O3_swap Q AP AT \
    --layers $(seq 0 31)
