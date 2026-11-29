# #!/bin/bash
# set -euo pipefail

# cd /u/hnguyen23/plot_extension

# source /sw/rh9.4/python/miniforge3/etc/profile.d/conda.sh
# conda activate PLOT

# CONFIG=020202

# for SEED in {0..4}; do
#     echo "========== Evaluating seed ${SEED} =========="

#     python3 -u mcqa_eval_gradual_completed_recipient.py \
#         --result-dir "results_gradual_${CONFIG}_selected_layers_controlled_seed${SEED}_no_distractor" \
#         --seed "$SEED"
# done

# echo "All evaluations completed."

# CONFIG=202020

# for SEED in {0..4}; do
#     echo "========== Evaluating seed ${SEED} =========="

#     python3 -u mcqa_eval_gradual_completed_recipient.py \
#         --result-dir "results_gradual_${CONFIG}_selected_layers_controlled_seed${SEED}_no_distractor" \
#         --seed "$SEED"
# done

# echo "All evaluations completed."


# echo "All evaluations completed."

# CONFIG=222200

# SEED=4
# echo "========== Evaluating seed ${SEED} =========="

# python3 -u mcqa_eval_gradual_completed_recipient.py \
#     --result-dir "results_gradual_${CONFIG}_selected_layers_controlled_seed${SEED}_no_distractor" \
#     --seed "$SEED"

# echo "All evaluations completed."




# SEED=0
# echo "========== Evaluating seed ${SEED} =========="

# python3 -u mcqa_eval_gradual_completed_recipient.py \
#     --result-dir results_gradual_222222_selected_layers_controlled_seed${SEED}_no_distractor\
#     --seed "$SEED"

python3 -u mcqa_eval_selected_layers.py \
    --result-dir results_standard_all_layers_controlled_seed0_no_distractor \
    --at-layers 23 24 25 \
    --ap-layers 4 5 6 7 8 9 10 11 12 13 14 15 \
    --c-layers 0 1 2 \
    --seed 0