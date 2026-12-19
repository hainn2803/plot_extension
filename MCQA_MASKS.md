# Two-stage PLOT and per-layer DBM on MCQA

Use the existing four-choice CopyColors setup on the `gradual-das-mcqa` branch.
Keep your local `mcqa_constants.py` (`NUM_CHOICES = 4`, `MODEL_NAME = "google/gemma-2-2b"`,
`HF_TOKEN` from the environment), working Gemma credentials, and the same
`randomized_copycolors_include_ap_at_no_distractor` directory as the DAS runs.
On a fresh installation with no data, run `python mcqa_generation.py` once.
The constants, datasets and result folders are gitignored.

### Two seeds on Slurm

For DBM only, run any or all of the following from the repo root.
Each launcher submits its own two-seed chain with 10 epochs and a
5 percentage point CAL window. The three commands can run concurrently.

```bash
bash submit_dbm_native.sh  # results_mcqa_masks/native/
bash submit_dbm_pca.sh     # results_mcqa_masks/pca_std_rfull/
bash submit_dbm_sae.sh     # results_mcqa_masks/sae/ (Gemma Scope 16k)
```

The DBM array indices 5 and 6 map to seeds 0 and 1. Each basis selects
layers independently. Compare CAL IIA at matched layers as well as the
final test metrics since both the feature count and selected layers can vary.
These launchers use the same paths as the generic launcher below.
Avoid submitting the same run twice.

Start from the repo root. Run only the lines you need. Each line submits jobs.

```bash
# Native PLOT and native DBM, seeds 0 and 1
bash submit_mcqa_masks.sh native

# Alternatively, submit just one method
bash submit_mcqa_masks.sh native dbm
bash submit_mcqa_masks.sh native plot

# Optional runs, isolated from native results
bash submit_mcqa_masks.sh pca dbm --pca-rank full
bash submit_mcqa_masks.sh pca plot --pca-rank 512
bash submit_mcqa_masks.sh sae
```

DBM uses an aftercorr dependency. Each seed selects layers using its own
controlled CAL scores and evaluates immediately once its GPU is available.
Results stay in the standard dbm_seed_0 and dbm_seed_1 folders. The two
seeds may select different grids. PLOT retains joint selection after both seeds.
To switch existing default DBM arrays while the joint jobs are still pending,
run `bash submit_dbm_seed0.sh TRAIN_ID [TRAIN_ID ...]` once. It checks
the dependencies and replaces only pending joint selection and evaluation jobs. GPU tasks
request one H200 or A100 each with a 12-hour limit. This is a scheduler
limit, not a runtime estimate. The launcher follows the Tufts setup in
`run_mcqa_dim_tufts.slurm`. Override `MCQA_ENV` for the GPU environment
and `MCQA_SELECT_PARTITION` if the CPU job needs a specific partition.
Selection only uses Python 3 and the standard library. Avoid concurrent
runs writing to the same method, basis, seed and result root.

For joint selection across both seeds, run the following commands in order. Wait for
each array to finish before selecting. Indices 0–4 are PLOT seeds 0–4,
5–9 are DBM seeds 0–4. Specify the same basis, rank and paths at each stage.

```bash
opts=(--feature-basis native --result-root results_mcqa_masks)
sbatch --array=0,1,5,6 run_mcqa_masks.slurm train "${opts[@]}"
python mcqa_mask_pipeline.py --stage select --seeds 0 1 --threshold-pct 5 "${opts[@]}"
sbatch --array=0,1,5,6 run_mcqa_masks.slurm eval "${opts[@]}"
```

On one device, `python mcqa_mask_pipeline.py --methods dbm --stage all`
runs both seeds sequentially. Use `--help` for the full CLI. Do not use
`--stage all` independently per seed if a common layer grid is desired.

### Fitting and calibration

The token sites follow MCQA SDAS. C uses the question color, AP concatenates
the four option color tokens in order, and AT uses the last prompt token.
All requested depths are eligible by default. The model stays frozen.

* Use the GDAS-v2 bank builder with the controlled overrides from the
  dimension experiment. Keep clean-correct base/source pairs, 800 TRAIN
  and 400 CAL per variable, drawn from `C_only`, `AP_only`, `AT_only`
  respectively. CAL requires a changed answer. No held-out score is used
  in fitting, tuning, or layer selection. Fit frozen linear probes using
  the same factual sampler and optimizer as DAS (1,300 TRAIN and 520 validation).
* **DBM** trains one independent mask per variable per layer. Defaults are
  10 epochs, AdamW with zero weight decay, learning rate 0.01, batch 32,
  linear temperature annealing from 1 to 0.01, no sparsity penalty.
  Select the epoch with highest controlled hard-mask CAL IIA (logit > 0).
  The number of active features is learned.
* **PLOT A** uses all coordinates at each prescribed token site. The 3 x L
  matrix compares the abstract effect of each variable with the full swap
  at its corresponding MCQA site at each depth across the three TRAIN
  families. Effects use centered, normalized A–Z logit changes. Solve
  one-sided UOT (epsilon 0.5, neural betas 0.1/0.3/1/3). Rank layers by
  mass per row. Select beta by the mean of the three best full-site CAL
  IIAs within each row's top six. Retain all six per variable for Stage B,
  or all candidate depths if fewer. Ties preserve input order.
* **PLOT B** fits only shortlisted variable/layer combinations. For each
  width, compare block effects at that site across the same three TRAIN
  families, solve balanced OT (epsilon 1) and use the target row. Normalize
  the selected masses to sum to one, then multiply by strength. Tune block
  width (16, 32, 64, 128, 256), top-k (1, 2, 4, 8) and strength (0.5, 1, 2,
  4, 8, 16) independently by controlled CAL IIA at each site. Top-k clips to
  available blocks. A final block may be shorter. Save the actual width.
  Gates remain soft, may exceed one, and are used consistently for all
  interventions and readouts. The default search has no 64-coordinate cap.
* CAL and TEST score the decoded full-vocabulary argmax by default. The
  optional `--output-space az` restricts scoring and DBM training to A–Z.
* **Selection** takes the per-layer mean CAL IIA on all requested seeds.
  For PLOT, intersect each variable's shortlists across seeds first.
  Retain every layer within 5 percentage points of the best mean for
  that variable, then evaluate every triple satisfying C < AP < AT.
  Missing cells within a shortlist, incompatible seeds or an empty grid
  are errors. The pipeline never substitutes an untrained handle.

### Feature bases and compute

* `native` (alias `identity`) uses 2,304 coordinates for C/AT and 9,216 for
  the joint AP site on Gemma-2-2B.
* DBM PCA follows [upstream PCABasis.fit](https://github.com/jchang153/causal-abstractions-ot/blob/a4d38e47eb1a06a0d8dbdf80d472ef91216c6499/experiments/mcqa/mcqa_experiment/dbm.py).
  Fit each layer on paired base and source states from the target variable's
  controlled TRAIN bank only. Standardize each coordinate by its sample
  standard deviation (floor 1e-6) after centering. Compute the float32 SVD
  and apply its directions to raw activation differences. Keep the MCQA
  token positions described above. The default full width is min(2N-1, D),
  or 1,599 for 800 pairs at all three sites, even if numerical rank is lower.
  A numeric `--pca-rank` further caps this. The exact components are saved
  in the handle. New directories use `pca_std_rfull` or `pca_std_rK`.
  For older DBM checkpoints pass `--dbm-pca-mode legacy --pca-rank 512`.
  Unversioned select/eval commands recognize an existing legacy folder if
  the corresponding standardized run is absent.
* PLOT and legacy DBM retain centered PCA over all three TRAIN banks,
  default cap 512, or numerical rank with `--pca-rank full`.
* `sae` runs DBM only. The frozen [Gemma Scope residual dictionaries](https://huggingface.co/google/gemma-scope-2b-pt-res)
  use the [canonical 16k IDs](https://github.com/decoderesearch/SAELens/blob/main/sae_lens/pretrained_saes.yaml)
  for layers 0–25. Each token has its own gate, so AP has 65,536 candidate
  features. Each swap adds the difference between the decoded mixed codes
  and decoded base codes to the current base, preserving its residual.
  The same encoding and patch rules apply in readouts, replay, restoration,
  and recipient evaluation. Weights download via huggingface_hub on demand
  (about 7.9 GB total for all 26 layers). Keep the cache available for TEST.

Native AP can be expensive. Its first resolution has 576 blocks per layer.
To run a smaller diagnostic in a **separate** folder, for example:

```bash
bash submit_mcqa_masks.sh native plot --result-root results_mcqa_quick \
  --plot-train-size 64 --plot-block-sizes 64 128 --plot-top-k 1 2 --plot-strengths 1 2
```

This changes the PLOT TRAIN signature sample and Stage B grid. CAL remains
complete. For the earlier fixed support use `--plot-block-sizes 16 --plot-top-k 4`.
To reuse completed native Stage A for a PCA experiment with identical
data and Stage A settings, pass `--reuse-coarse-root results_mcqa_masks/native`.
For a changed sweep use a new `--result-root`. Rerunning with identical
arguments resumes saved handles and readouts, Stage A results and Stage B
costs (saved every 32 blocks and at family boundaries). Incomplete DBM
cells start again from epoch 1. After a timeout, resubmit the same chain
or retry just the failed tasks and then select and evaluate manually.

### Held-out evaluation and files

The repository evaluator reports IIA, clean and post-intervention readouts,
joint accuracy, replay, restoration, and different-value recipient transfer
where defined (C via AP and AT, AP via AT). Controlled uses 300 examples
per variable. Sensitive pools these with 300 changing C_AP_AT examples.
Invariance uses 300 same-value pairs. SDAS/GDAS keep their original
same/different recipient protocol.

Under `results_mcqa_masks/{native,pca_std_rfull,pca_std_r512,pca_r512,pca_rfull,sae}/{method}_seed_{seed}/`:

* `run_manifest.json`, `summary.csv`, `trained_handles/` and for PLOT
  `coarse_layers.json` plus `stage_b/` record settings, CAL IIA and widths.
* `cal_mean.csv` and `selected_layers_{method}.{json,csv}` record the
  layer selection for the requested seed(s). Evaluation reads these saved choices.
* `eval_configs_controlled_different/`, `eval_configs_sensitive_different/`
  and `eval_invariance_different/` contain `config_summary.csv`,
  `all_config_metrics.csv` and per-triple `metrics.json`. Use the summary
  for the active grid if you reselect with a different threshold.

Run offline tests with `python -m unittest discover -s tests -v`.
The implementation adapts the [Addition pipeline](https://github.com/hainn2803/plot_extension_addition/tree/cefc08ff446fe93cc692d2823f175becdd5c11c9)
and [upstream MCQA baselines](https://github.com/jchang153/causal-abstractions-ot/tree/a4d38e47eb1a06a0d8dbdf80d472ef91216c6499/experiments/mcqa).
