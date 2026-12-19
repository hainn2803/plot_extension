"""Evaluate existing MCQA DBM checkpoints on the 33 SDAS configurations.

python3 dbm_sdas_grid.py --check
python3 dbm_sdas_grid.py --submit
python3 dbm_sdas_grid.py --report
Use --basis and --seeds to submit just a subset, e.g. --basis sae --seeds 0.
The original training and evaluation files are never modified.
"""
import argparse
import csv
import hashlib
import itertools
import os
from pathlib import Path
import subprocess
import sys

import mcqa_mask_pipeline as pipe

BASIS = {
    "native": ["--feature-basis", "native"],
    "pca_r512": ["--feature-basis", "pca", "--dbm-pca-mode", "legacy", "--pca-rank", "512"],
    "pca_std_rfull": ["--feature-basis", "pca", "--dbm-pca-mode", "standardized", "--pca-rank", "full"],
    "sae": ["--feature-basis", "sae"],
}
# Same grid and ordering as mcqa_ablate_dim_full.sh.
LAYERS = {"C": [0], "AP": list(range(5, 16)), "AT": [23, 24, 25]}
GRID = [dict(AT_layer=t, AP_layer=p, C_layer=c)
        for t,p,c in itertools.product(LAYERS["AT"], LAYERS["AP"], LAYERS["C"])]
REQUIRED = {(v, layer) for v, layers in LAYERS.items() for layer in layers}


def prepare(src, dst, basis, seed, check=False):
    args = pipe.parse_args(["--methods", "dbm", "--stage", "eval", *BASIS[basis]])
    m = pipe.read_json(src / "run_manifest.json")
    if (m["seed"], m["method"], m["feature_basis"], m["pca_rank"]) != (
            seed, "dbm", args.feature_basis, args.pca_rank):
        raise ValueError(f"Wrong seed, method, basis or rank in {src}")
    if args.feature_basis == "pca" and m["params"].get("dbm_pca_mode","legacy") != args.dbm_pca_mode:
        raise ValueError(f"Wrong PCA preprocessing in {src}")
    if m["output_space"] != "full":
        raise ValueError(f"Expected full-vocabulary training in {src}")
    data = (src / "summary.csv").read_bytes()
    seen = set()
    for row in csv.DictReader(data.decode().splitlines()):
        key = (row["variable"], int(row["layer"]))
        if int(row["seed"]) != seed or key in seen:
            raise ValueError(f"Wrong seed or duplicate {key} in {src}")
        seen.add(key)
    if REQUIRED - seen:
        raise ValueError(f"{src} still missing {sorted(REQUIRED - seen)}")
    for var, layer in sorted(REQUIRED):
        for path in pipe.handle_paths(src, var, layer):
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(f"Missing handle or readout: {path}")
    if src.resolve() == dst.resolve() or dst.is_symlink():
        raise ValueError("Use a separate output folder")
    handles = dst / "trained_handles"
    if handles.exists() and not handles.samefile(src / "trained_handles"):
        raise ValueError(f"Unexpected checkpoint location: {handles}")
    choice = dict(method="dbm", feature_basis=args.feature_basis, seeds=[seed],
                  selection_source="mcqa_ablate_dim_full.sh", layers=LAYERS, configs=GRID,
                  threshold_pct=None, summary_sha256={str(seed): hashlib.sha256(data).hexdigest()})
    if check:
        return
    dst.mkdir(parents=True, exist_ok=True)
    if not handles.exists():
        handles.symlink_to((src / "trained_handles").resolve(), target_is_directory=True)
    # Snapshot metadata and share only the already fitted handles and probes.
    for name in ("summary.csv", "run_manifest.json", "selected_layers_dbm.json", "selected_layers_dbm.csv"):
        if (dst / name).is_symlink():
            raise ValueError(f"Refusing to overwrite a linked result: {dst/name}")
    (dst / "summary.csv").write_bytes(data)
    pipe.write_json(dst / "run_manifest.json", m)
    pipe.write_csv(dst / "selected_layers_dbm.csv", GRID)
    pipe.write_json(dst / "selected_layers_dbm.json", choice)


def main():
    os.chdir(Path(__file__).resolve().parent)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    for name in ("check", "submit", "report"):
        mode.add_argument("--"+name, action="store_true")
    p.add_argument("--basis", nargs="+", choices=list(BASIS), default=list(BASIS))
    p.add_argument("--seeds", nargs="+", type=int, choices=[0,1], default=[0,1])
    p.add_argument("--root", type=Path, default=Path("results_mcqa_masks"))
    p.add_argument("--out", type=Path, default=Path("results_mcqa_masks_sdas33"))
    a = p.parse_args()
    if len(set(a.basis)) != len(a.basis) or len(set(a.seeds)) != len(a.seeds):
        p.error("Duplicate basis or seed")
    if a.report:
        # Match donors and recipient schedules across methods within each seed.
        for seed in a.seeds:
            reference = None
            for basis in a.basis:
                path = a.out / basis / f"dbm_seed_{seed}" / "evaluation_settings_different.json"
                if not path.is_file():
                    continue
                settings = pipe.read_json(path)
                if settings["layers"] != [[x["AT_layer"], x["AP_layer"], x["C_layer"]] for x in GRID]:
                    p.error(f"Unexpected grid in {path}")
                identity = tuple(settings[k] for k in ("model", "pair_sha256", "recipient_sha256", "output_space"))
                if reference is not None and identity != reference:
                    p.error(f"Model, pairs or recipient schedules differ across bases at {path}")
                reference = identity
        return subprocess.call([sys.executable, "read_mcqa_masks.py", "--root", str(a.out),
                                "--basis", *a.basis, "--seeds", *map(str, a.seeds),
                                "--csv", str(a.out / "report")])
    if a.root.resolve() == a.out.resolve():
        p.error("Output must differ from the training root")
    tasks = [(b,s,Path(b)/f"dbm_seed_{s}") for b in a.basis for s in a.seeds]
    errors = []
    for b,s,sub in tasks:
        try:
            prepare(a.root/sub, a.out/sub, b, s, check=True)
            print(f"Ready {sub}: 15 handles + readouts, {len(GRID)} SDAS configs", flush=True)
        except (ValueError, KeyError, OSError) as exc:
            errors.append(str(exc))
    if errors:
        p.error("No jobs submitted. Use --basis/--seeds for a ready subset.\n"+"\n".join(errors))
    if a.check:
        return 0
    for b,s,sub in tasks:
        prepare(a.root/sub, a.out/sub, b, s)
    for b in a.basis:
        indices = ",".join(str(5+s) for s in a.seeds)
        subprocess.run(["sbatch", "--array="+indices, "--job-name=dbm33_"+b,
                        "run_mcqa_masks.slurm", "eval", *BASIS[b], "--result-root", str(a.out)],
                       check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
