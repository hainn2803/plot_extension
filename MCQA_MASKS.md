# Two-stage PLOT and per-layer DBM on MCQA

Use the existing four-choice CopyColors setup on the `gradual-das-mcqa` branch.
Keep your local `mcqa_constants.py` (`NUM_CHOICES = 4`, `MODEL_NAME = "google/gemma-2-2b"`,
`HF_TOKEN` from the environment), working Gemma credentials, and the same
`randomized_copycolors_include_ap_at_no_distractor` directory as the DAS runs.
On a fresh installation with no data, run `python mcqa_generation.py` once.
The constants, datasets and result folders are gitignored.

### Fixed-lambda DBM sweep

Run `bash submit_dbm_sparse.sh 0` for seed 0 or `bash submit_dbm_sparse.sh 1`
for seed 1. Each submits 12 independent one-GPU jobs. An optional second
argument (`native`, `pca` or `sae`) restricts the sweep to one basis.

Each job fixes one lambda (0.1, 1, 10 or 100) across all 26 layers and
C, AP and AT. Train DBM for 10 epochs on Controlled with the mean sigmoid
gate penalty. Positive logits determine width, with no width target or
refinement. For every fit keep the best hard-mask CAL IIA epoch. Within
each job retain layers within 5 percentage points of each variable's best
CAL IIA and evaluate every C < AP < AT triple on Controlled, Sensitive and
Invariance with IIA, all IF metrics and different-value recipients.

Compatible completed masks and PCA axes from `results_mcqa_dbm_sparse/sweep`
are read only. Missing trials are trained. Each job builds its own readouts
and writes `summary.csv` (including `dbm_lambda` and `width`), layer selection
and test metrics in `results_mcqa_dbm_lambda/lambda_<lambda>/<basis>/dbm_seed_<seed>/`.

```bash
for lam in 0.1 1 10 100; do
    root="results_mcqa_dbm_lambda/lambda_${lam}"
    python read_mcqa_masks.py --root "$root" --method dbm --seeds 0 --all-metrics --csv "$root/report"
done
```

### Restore for the fixed-lambda DBM sweep

From the MCQA repository root, submit the seed-0 Restore jobs with

```bash
bash submit_mcqa_dbm_restore.sh
```

The launcher first checks the saved TEST pairs and the 15 checkpoint files
for each requested run. It then submits 12 independent jobs with one GPU and
one hour each. Each job handles one lambda (0.1, 1, 10 or 100) and one basis
(Native, standardized full PCA or Gemma Scope SAE). To submit just one job,
use e.g. `bash submit_mcqa_dbm_restore.sh 0.1 pca`.

Each job reads the trained masks from
`results_mcqa_dbm_lambda/lambda_{value}/{basis}/dbm_seed_0/trained_handles/`.
It also supports the handles linked in `results_mcqa_dbm_lambda_sdas33/`.
No training, calibration, layer selection or probe fitting runs. The evaluator
uses C layer 0, AP layers 5–15 and AT layers 23–25, giving 33 triples.

All jobs use the MCQA Restore scoring code for C → AP, C → AT and AP → AT.
Controlled requires a correct clean answer and a successful change to the
counterfactual answer. Sensitive pools the counts from Controlled and the
additional C_AP_AT pairs. Invariance keeps all 300 examples. Each path
restores the selected mediator from the clean base while retaining the
upstream patch. Success means the final answer equals the base answer.
An empty denominator leaves the score blank and reduces `valid_configs`.

New runs prefer the SDAS d=64 TEST pairs in `results_mcqa_restore/` or
the earlier `results_mcqa_restore_ap10/`. Next they look in the shared
dimension banks, then in the saved DBM banks in a fixed order. To specify
a bank, export `MCQA_RESTORE_TEST_PAIRS` pointing to a Restore
`test_pairs.json` or pooled `evaluation_pairs.json`. The log prints the
selected path. Completed triples and their saved donors are reused by
path without signature checks. After changing checkpoints or donors, use
a new output directory or recompute on a GPU with e.g.
`python mcqa_eval_dbm_restore.py --lambda 0.1 --basis pca --force`.

After the jobs finish, run

```bash
python read_mcqa_dbm_restore.py
```

The reader writes `results_mcqa_dbm_restore/summary.csv` and
`results_mcqa_dbm_restore/per_config.csv`. Each job keeps its own files
under `lambda_{value}/{basis}/dbm_seed_0/` within that folder.
For a subset, use e.g. `python read_mcqa_dbm_restore.py --lambdas 0.1`.
Means and sample standard deviations give equal weight to each valid
configuration within a run.

### Separate DBM budget experiments at 64 and 128 features, seed 0

Run the two experiments independently from the repository root.

```bash
bash submit_dbm_topk.sh 0
bash submit_dbm_targets.sh 0
```

Both commands default to seed 0 only. Each task requests one GPU for up to
12 hours and runs training, layer selection and evaluation in that order.
No task waits for another basis. The original DBM and GDBM runs are untouched.

| Experiment | Tasks | Output roots |
| --- | ---: | --- |
| DBM Top-k | 6, one per basis and k | `results_mcqa_dbm_topk/d{64,128}` |
| DBM with a sparsity penalty | 3, one per basis sharing trials across both targets | `results_mcqa_dbm_sparse/target{64,128}` |

Each root contains `{native,pca_std_rfull,sae}/dbm_seed_0/`. A mask selects
native coordinates, standardized PCA directions fitted on TRAIN, or frozen
Gemma Scope 16k latent indices. AP has a single budget across its four
positions. SAE width counts selected indices, which can be inactive on a
given prompt. These feature counts do not imply equal linear subspace rank.

**Top-k** (`--dbm-top-k`) is a constrained DBM variant. Rank logits across
the entire site and enable exactly k features in the forward pass, CAL
and TEST. Training uses a sigmoid straight-through gradient and zero
sparsity penalty. Small seeded jitter breaks ties at initialization.

**Regularized DBM** (`--dbm-targets 64 128`) trains the usual sigmoid mask
with output CE plus lambda times the mean gate. The hard mask keeps positive
logits. For each variable and layer, try lambdas 0.1, 1, 10 and 100, then
refine for two rounds using geometric midpoints or tenfold expansion.
Each trial keeps its highest hard-mask CAL IIA epoch. For each target, take
the trial closest in width, breaking ties by higher CAL IIA and then smaller
lambda. The actual width can differ from the target, even reaching zero.
Report `width` and `dbm_lambda` from `summary.csv`. The full search is under
`results_mcqa_dbm_sparse/sweep/<basis>/dbm_seed_0/<variable>_L<layer>/trials.csv`.

Both experiments use 10 epochs per fit and scan all 26 layers for C, AP
and AT on the existing Controlled TRAIN and CAL banks (800 and 400 pairs
per variable). For each basis and budget separately, retain layers within
5 percentage points of each variable's best CAL IIA, inclusive. Evaluate
all triples in `selected_layers_dbm.csv` satisfying C < AP < AT on Controlled,
Sensitive and Invariance with IIA and all IF metrics, using different-value
recipients. An empty grid is reported as an error. Sparse runs still try
the other target.

The sparse sweep costs 4–8 fits per cell. After a timeout, rerun the
interrupted task, e.g. `bash submit_dbm_targets.sh 0 sae` or
`bash submit_dbm_topk.sh 0 64 pca`. Completed trials and handles are reused.
To inspect the four output roots, run

```bash
for root in results_mcqa_dbm_topk/d{64,128} results_mcqa_dbm_sparse/target{64,128}; do
    python read_mcqa_masks.py --root "$root" --method dbm --seeds 0 --all-metrics --csv "$root/report"
done
```

### Gradual DBM on the 63 native DBM configurations

To run **seed 1 alone at both loss weights**, submit once from the repo root.

```bash
bash submit_gdbm.sh 1 both
```

This starts four independent jobs, GDBM-R and GDBM-O at weights 1 and 2.
Only the native DBM seed 1 baseline is required. Each run uses 20 epochs
and evaluates all 63 triples. The direct output CE keeps weight 1.
A compatible checkpoint in the corresponding results directory resumes.
For a single weight, use `bash submit_gdbm.sh 1 1` or `bash submit_gdbm.sh 1 2`.
To report seed 1 separately for the two weights, run

```bash
python read_gdbm.py --seeds 1 --root results_mcqa_gdbm_coef1 --csv results_mcqa_gdbm_coef1/report_seed1
python read_gdbm.py --seeds 1 --root results_mcqa_gdbm --csv results_mcqa_gdbm/report_seed1
```

The no-argument command runs the coefficient-1 sweep for **both seeds**. It uses native DBM
checkpoints and probes from `results_mcqa_masks/native/dbm_seed_{0,1}/`.

```bash
bash submit_gdbm.sh
```

The launcher checks both native baselines before submitting four independent
single-GPU jobs. The job names are `gdbm_r_w1_s0`, `gdbm_o_w1_s0`,
`gdbm_r_w1_s1` and `gdbm_o_w1_s1`. Each job fits AP and C and then
evaluates its variant. Each seed's R job also evaluates the frozen native
DBM baseline on the same grid, reusing metrics when their signatures match.
This requires no additional jobs. The coefficient-1 runs write under
`results_mcqa_gdbm_coef1/`. Coefficient-2 runs use
`results_mcqa_gdbm/`, matching the original coefficient-2 directory.

Each job requests one A100 or H200 for up to 12 hours. To run only one
seed, use `bash submit_gdbm.sh 0` or `bash submit_gdbm.sh 1`. To resume
one interrupted variant after it exits, for example O at seed 0, use
`sbatch --job-name=gdbm_o_w1_s0 run_gdbm.slurm gdbm_o 0`.
Completed handles and readouts are reused. An interrupted handle restarts
at epoch 1.

The grid is fixed in AT, AP, C order with AT 23–25, AP 6–12 and C 0–2.
Both variants reuse all three native DBM AT handles and probes. Each
learns 21 AP masks conditioned on AT and 63 C masks conditioned on the
selected downstream handles. The C intervention uses the newly fitted AP
mask and readout for that pair of layers. Gemma, downstream masks and
their probes stay frozen. Gradients flow through the induced states.
The objective includes direct output CE with weight 1 at both stages.

| Variant | AP training | C training |
| --- | --- | --- |
| GDBM-R (010101 or 020202) | AT readout | AP and AT readouts |
| GDBM-O (111100 or 222200) | AT replay and readout | AP replay and readout |

Each listed auxiliary CE has the requested weight (default 1). Both variants use 20 epochs,
AdamW with lr 0.01, batch size 32, zero weight decay, no sparsity penalty
and a sigmoid temperature annealed from 1 to 0.01. At each epoch use
the hard mask (positive logits) and score the minimum of controlled CAL
IIA and all enabled auxiliary accuracies. Maximize this score with the
same tie rule as GDAS (earliest AP, latest C). The original DBM training
budget is recorded in the manifest and is unchanged. For existing 10-epoch
DBM runs this comparison has unequal training budgets.

Data and site conventions follow the controlled native DBM run. The
runner checks the original training, CAL and probe bank fingerprints.
Held-out evaluation includes all three regimes and different-value
recipients, including C via AT even when that loss is disabled.
Each run in `results_mcqa_gdbm_coef1/native/{dbm,gdbm_r,gdbm_o}_seed_{0,1}/`
contains per-triple metrics. Gradual runs also store `summary.csv` and
compact native gate checkpoints with per-epoch history. To compare all
methods after all four jobs finish, run

```bash
python read_gdbm.py --all-metrics --csv results_mcqa_gdbm_coef1/report
```

The report checks the exact grid, test pair and recipient fingerprints,
and writes `gdbm_comparison.csv` with means, SD across configurations
and differences from native DBM in percentage points. To inspect one
finished variant while the other runs, use

```bash
python read_mcqa_masks.py --root results_mcqa_gdbm_coef1 --method gdbm_r --seeds 0 --all-metrics
```

### Two seeds on Slurm

The dedicated launcher runs **PLOT with six Stage B candidates per variable**.

```bash
bash submit_plot.sh             # native and PCA, seeds 0 and 1
# To run just seed 0, use bash submit_plot.sh 0
```

Two Slurm arrays each request one GPU per seed. All four tasks can run
concurrently. Each task runs through evaluation independently with batch
size 64. New outputs go to
`results_mcqa_plot_top6/{native,pca_rfull}/plot_seed_{0,1}/`.
The launcher looks for existing Stage A results under `results_mcqa_plot`
for the same seed and basis. Missing runs start from scratch. A mismatched
Stage A signature stops the run. When the training manifest matches apart
from the shortlist flag, the launcher also copies completed Stage B
resolution caches and PCA axes. It selects the shared epsilon again, and
creates new handles, probes and evaluations in the new root. Resubmit the
same command to resume an interrupted task. Avoid submitting an active
seed twice.

```bash
cat results_mcqa_plot_top6/native/plot_seed_0/selected_layers_plot.csv
python read_mcqa_masks.py --root results_mcqa_plot_top6 --method plot --seeds 0 1 --all-metrics
```

The [reference MCQA launcher](https://github.com/jchang153/causal-abstractions-ot/blob/a4d38e47eb1a06a0d8dbdf80d472ef91216c6499/experiments/mcqa/slurm/run_delta_mcqa_one_seed_unified_iia.sh#L102-L137)
forwards one layer each for AP and AT at the last token. Our experiment
uses C, AP and AT at the prescribed token sites, controlled TRAIN and CAL,
and three-regime IF evaluation. The top-six extension changes which layers
enter Stage B and adds the post-fit CAL window. To run the original
single-layer variant, use `bash submit_plot.sh 0,1 top1`. Its results stay
in `results_mcqa_plot`. The generic Python CLI and `submit_mcqa_masks.sh`
also keep single-layer behavior unless passed `--plot-use-shortlist`.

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

The generic launcher writes to `results_mcqa_masks` by default. Its standalone
PLOT commands run one basis per job and fit Stage A unless given a compatible
`--reuse-coarse-root`. Run only the lines you need.

```bash
# Native PLOT and native DBM, seeds 0 and 1
bash submit_mcqa_masks.sh native

# Alternatively, submit just one method
bash submit_mcqa_masks.sh native dbm
bash submit_mcqa_masks.sh native plot

# Optional runs, isolated from native results
bash submit_mcqa_masks.sh pca dbm --pca-rank full
bash submit_mcqa_masks.sh pca plot
bash submit_mcqa_masks.sh sae
```

DBM uses an aftercorr dependency. Each seed selects layers using its own
controlled CAL scores and evaluates immediately once its GPU is available.
Results stay in the standard dbm_seed_0 and dbm_seed_1 folders. The two
seeds may select different grids. Each PLOT seed fits and evaluates in one Slurm task.
To switch existing default DBM arrays while the joint jobs are still pending,
run `bash submit_dbm_seed0.sh TRAIN_ID [TRAIN_ID ...]` once. It checks
the dependencies and replaces only pending joint selection and evaluation jobs. GPU tasks
request one H200 or A100 each with a 12-hour limit. This is a scheduler
limit, not a runtime estimate. The launcher follows the Tufts setup in
`run_mcqa_dim_tufts.slurm`. Override `MCQA_ENV` for the GPU environment
as needed.
Selection only uses Python 3 and the standard library. Avoid concurrent
runs writing to the same method, basis, seed and result root.

For joint DBM selection across both seeds, run the following commands in order. Wait for
each array to finish before selecting. Indices 0–4 are PLOT seeds 0–4,
5–9 are DBM seeds 0–4. Specify the same basis, rank and paths at each stage.

```bash
opts=(--feature-basis native --result-root results_mcqa_masks)
sbatch --array=5,6 run_mcqa_masks.slurm train "${opts[@]}"
python mcqa_mask_pipeline.py --stage select --methods dbm --seeds 0 1 --threshold-pct 5 "${opts[@]}"
sbatch --array=5,6 run_mcqa_masks.slurm eval "${opts[@]}"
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
* **PLOT Stage A** builds a joint three-row matrix over depths separately at
  each prescribed token site. Each column compares one full-site intervention
  against C, AP and AT on the same pooled TRAIN pairs. Use the matching row
  at each site. The `family_label_delta_norm` signature uses the maximum
  logit over single-token spaced and bare variants for each A–Z symbol,
  then centers and normalizes the mean logit change within each family.
  Run one-sided UOT over epsilon 0.5/1/2/4 and neural beta 0.1/0.3/1/3.
  For each setting, rank by mass and calibrate the top six layers per target
  with full swaps at strength 1. Pick the best layer per variable by CAL IIA
  (ties favor higher mass, then earlier rank). Pick the shared epsilon and
  beta by the mean of those three scores. With `--plot-use-shortlist`,
  send the six layers in each winning UOT row to Stage B. Use only this
  setting's `shortlist` from `coarse_layers.json`. The `selected_layers`
  field still records the full-swap winners for the top-one comparison.
* **PLOT Stage B** uses balanced OT across the three abstract rows at each
  selected site. Reuse the cost matrix for epsilon 0.5/1/2/4. For each target
  and epsilon, maximize controlled CAL IIA over resolutions, top-k 1/2/4
  and strengths 0.5/1/2/4. Renormalize the selected masses to sum to one
  before multiplying by strength. The gates stay soft and can exceed one.
  For each seed and basis, score each epsilon by averaging the best
  feature-level CAL IIA for C, AP and AT, maximizing over the candidate
  layers separately for each variable. Ties keep the first epsilon. At this
  shared epsilon, save a separate winning gate and readout for every
  variable and layer (18 rows in `summary.csv` for top six). Native widths are
  16/32/48/64/128/144/192/256/288/384/576/768. PCA uses 1/2/4/8/16/32/64
  equal bands over the retained components. There is no fixed support cap.
* **PLOT evaluation** in top-six mode keeps layers whose Stage B CAL IIA
  is within 5 percentage points of the best for that variable, inclusive.
  Apply the window independently per basis and seed. Form every triple
  satisfying C < AP < AT and evaluate the same grid on Controlled,
  Sensitive and Invariance. The single-layer variant bypasses this
  window. An empty ordered grid is an error in either mode.
* CAL and TEST score the decoded full-vocabulary argmax by default. The
  optional `--output-space az` restricts scoring and DBM training to A–Z.
* **DBM selection** takes the per-layer mean CAL IIA on the requested seed(s).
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
* PLOT-PCA uses one observation per unique base or source prompt across
  all three controlled TRAIN banks. Fit centered float32 SVD at each candidate
  site, keeping the full numerical rank unless explicitly capped. Legacy
  DBM retains its pooled centered PCA with the old default cap of 512.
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

For the generic launcher, under `results_mcqa_masks/{native,pca_std_rfull,pca_std_r512,pca_r512,pca_rfull,sae}/{method}_seed_{seed}/`:

* `run_manifest.json`, `summary.csv`, `trained_handles/` and for PLOT
  `coarse_layers.json`, `stage_b/` and `stage_b_selection.json` record settings,
  all UOT trials, selected layers, resolution caches and the shared Stage B
  epsilon. PLOT manifest v2 rejects stale training caches from the earlier grid.
* `cal_mean.csv` and `selected_layers_{method}.{json,csv}` record the
  layer selection for the requested seed(s). Evaluation reads these saved choices.
* `eval_configs_controlled_different/`, `eval_configs_sensitive_different/`
  and `eval_invariance_different/` contain `config_summary.csv`,
  `all_config_metrics.csv` and per-triple `metrics.json`. Use the summary
  for the active grid if you reselect with a different threshold.

Run offline tests with `python -m unittest discover -s tests -v`.
The implementation adapts the [Addition pipeline](https://github.com/hainn2803/plot_extension_addition/tree/cefc08ff446fe93cc692d2823f175becdd5c11c9)
and [upstream MCQA baselines](https://github.com/jchang153/causal-abstractions-ot/tree/a4d38e47eb1a06a0d8dbdf80d472ef91216c6499/experiments/mcqa).
