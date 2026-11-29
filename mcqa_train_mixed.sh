python3 -u mcqa_train_gradual_efficient_v2.py \
    --data-path randomized_copycolors_include_ap_at_no_distractor \
    --result-dir results_gradual_222222_selected_layers_mixedall_seed0_no_distractor \
    --ap-lambda-med 2 \
    --ap-lambda-readout 2 \
    --c-lambda-ap-med 2 \
    --c-lambda-ap-readout 2 \
    --c-lambda-at-med 2 \
    --c-lambda-at-readout 2 \
    --seed 0

python3 -u mcqa_train_gradual_efficient_v2.py \
    --data-path randomized_copycolors_include_ap_at_no_distractor \
    --result-dir results_gradual_202020_selected_layers_mixedall_seed0_no_distractor \
    --ap-lambda-med 2 \
    --ap-lambda-readout 0 \
    --c-lambda-ap-med 2 \
    --c-lambda-ap-readout 0 \
    --c-lambda-at-med 2 \
    --c-lambda-at-readout 0 \
    --seed 0