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
