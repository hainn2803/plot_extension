# PLOT Extension

## Installation
conda create -p /anvil/scratch/x-hnguyen23/env/PLOT python=3.11 -y

For Anvil Cluster (H100, CUDA Version 13.0):
python -m pip install torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu130

For Delta Cluster (A100, CUDA Version 12.8):
python -m pip install torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128

python -m pip install -r requirements.txt


## Controlled MCQA GDAS

The dimension sweep in `mcqa_ablate_dim_full.sh` trains each GDAS AP and C
handle for 20 epochs. AT stays frozen and uses the corresponding 10-epoch
SDAS checkpoint and readout. Calibration selects the saved epoch for AP
and C. The 33 layer triples and the three evaluation regimes stay fixed.

For example, run dimension 64 and seed 0 on Tufts with

```bash
sbatch run_mcqa_dim_multiseed.slurm 64 all 0
```

In `results_dim_ablation_shared_banks/seed0/dim64/`, the runs use
`GDAS_<coefficients>_ep20/` for training and evaluation. Compatible SDAS
checkpoints and data banks are reused. To evaluate the earlier AP10/C20
results in the original folders, use
`GDAS_AP_EPOCHS=10 sbatch run_mcqa_dim_multiseed.slurm 64 eval 0`.

## MCQA PLOT and DBM

[Run the controlled mask pipeline](MCQA_MASKS.md) for two-stage PLOT and
per-layer DBM, including native coordinates, PCA and Gemma Scope SAE (DBM).


## MCQA restoration only

Use the trained SDAS, GDAS-R (`020202`) and GDAS-O (`222200`) handles for
C → AP, C → AT and AP → AT. Each job evaluates the 33 triples with C at 0,
AP at 5–15 and AT at 23–25. It reads the checkpoints without retraining or
running readouts, replay or recipient transfer.

For Controlled and Sensitive, count a pair only when the clean prediction
matches the base answer and the upstream swap changes it to the correct
counterfactual answer. Keep the swap in place and restore just the selected
mediator's clean base projection. Score whether the final answer returns to
the base answer. The two C paths share the same eligible examples but run
independently. Sensitive pools counts from 300 Controlled and 300 additional
C_AP_AT pairs per intervention before division. Invariance measures final
answer stability over all 300 pairs per intervention.

From the repo root, check the checkpoint paths and TEST banks, then submit
12 independent one-hour GPU jobs for seed 0 across d = 32, 64, 128 and 256.

```bash
python mcqa_eval_restore.py --check-all && bash submit_mcqa_restore.sh
```

To verify checkpoint metadata on CPU or submit one job separately, use

```bash
python mcqa_eval_restore.py --check --method GDAS-O --dim 64
sbatch eval_mcqa_restore.slurm GDAS-O 64
```

To recover after a failed submission, run `bash submit_mcqa_restore.sh --resume`.
It checks the grid and TEST data first, skips completed jobs and job names
already in your Slurm queue, and submits the remaining method/dimension pairs.

All dimensions use the same TEST donors for each seed. The evaluator checks
the seed and checksum of each saved `evaluation_banks_full_recipient_v2/evaluation_pairs.json`
and prefers a file matching the shared full-evaluation identity. When that
identity has no match, the evaluator uses the ordered C and AP donors
shared by all valid candidates, or by at least three of the four dimensions.
It logs this choice and uses the same donors for every job, including
the outlying dimension. AT-only donors are unused.
To override the choice or resolve a tie, set `MCQA_RESTORE_TEST_PAIRS` to the path of
the intended pooled `evaluation_pairs.json` before running the check and
submission. This pins the same verified file for every job. The check
also detects conflicts with existing Restore outputs. If there are no
saved banks, jobs use the original held-out TEST sampler. Training caches
and original evaluation files remain unchanged.

Restore defaults to the existing `SDAS/`, `GDAS_020202/` and `GDAS_222200/`
folders under `results_dim_ablation_shared_banks/seed0/dim{dim}/`. The original
flat controlled directories for d = 128 are supported too. The evaluator
checks the saved training budgets when recorded. Use `GDAS_AP_EPOCHS=20`
only to opt in to separate `_ep20` checkpoints and `results_mcqa_restore/`.
This setting for Restore does not change training.

After jobs finish, run `python read_mcqa_restore.py`.
Use `--dims 64` to report one completed dimension. The default output root is
`results_mcqa_restore_ap10/`. Each `d{dim}/seed_0/{method}/` directory holds the
ordered TEST pairs, settings, per-triple JSON files, `per_config.csv` and
`summary.csv`. Re-submitting a job reuses completed triples with matching
settings and handle signatures. The reader verifies complete grids and
consistent TEST banks before writing combined CSVs. The summary gives the
mean percentage and sample standard deviation across equally weighted valid
triples. A zero denominator leaves the score blank and reduces `valid_configs`.
