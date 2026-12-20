#!/usr/bin/env python3
"""Re-evaluate only MCQA Restore on one fixed-lambda DBM run and the 33 SDAS triples."""

import argparse
from functools import lru_cache
from itertools import product
import json
import os
from pathlib import Path

from dbm_lambda_sdas33 import BASES, LAMBDAS as LAMBDA_NAMES
from mcqa_eval_restore import FAMILIES, GRID, evaluate_grid, validate_pairs
from mcqa_mask_pipeline import handle_paths

LAMBDAS = tuple(map(float, LAMBDA_NAMES))
OUTPUT_ROOT = Path("results_mcqa_dbm_restore")
TRAIN_ROOT = Path("results_mcqa_dbm_lambda")
GRID_ROOT = Path("results_mcqa_dbm_lambda_sdas33")


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--lambda", dest="lam", type=float, choices=LAMBDAS, required=True)
    p.add_argument("--basis", choices=(*BASES, "pca"), required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--result-root", type=Path, default=TRAIN_ROOT)
    p.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT)
    p.add_argument("--test-pairs", type=Path, default=os.getenv("MCQA_RESTORE_TEST_PAIRS") or None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--check", action="store_true", help="Locate 15 trained handles and TEST pairs without Gemma")
    p.add_argument("--force", action="store_true", help="Recompute this run, including previously saved triples")
    args = p.parse_args(argv)
    if args.seed < 0 or args.batch_size < 1:
        p.error("Expected a nonnegative seed and a positive batch size")
    if args.basis == "pca":
        args.basis = "pca_std_rfull"
    folder = Path(f"lambda_{args.lam:g}") / args.basis / f"dbm_seed_{args.seed}"
    args.run = args.result_root / folder
    grid_run = args.result_root.parent / GRID_ROOT / folder
    if not (args.run / "trained_handles").is_dir() and (grid_run / "trained_handles").is_dir():
        args.run = grid_run
    args.out = args.output_dir / folder
    for root in {args.run, grid_run, args.result_root / folder, args.result_root.parent / TRAIN_ROOT / folder}:
        if args.out.resolve() == root.resolve():
            p.error("Use a separate output directory to preserve the DBM training and evaluation files")
    return args


def checkpoint_plan(root):
    """Only C, AP and AT masks are required. No probes or CAL shortlist."""
    plan = {}
    for triple in GRID:
        plan[triple] = {v: handle_paths(root, v, layer)[0]
                        for v, layer in zip(("C", "AP", "AT"), triple)}
    unique = {p for files in plan.values() for p in files.values()}
    missing = [str(p) for p in sorted(unique) if not p.is_file() or not p.stat().st_size]
    if missing:
        raise FileNotFoundError("Missing DBM checkpoints:\n" + "\n".join(missing))
    return plan


def bank_candidates(args):
    """Keep a deterministic TEST bank across all 12 jobs, independent of the selected basis."""
    if not args.force and (args.out / "test_pairs.json").is_file():
        yield args.out / "test_pairs.json"
        return
    if args.test_pairs is not None:
        yield args.test_pairs
        return
    parent = args.result_root.parent
    for folder in ("results_mcqa_restore", "results_mcqa_restore_ap10"):
        yield parent / folder / "d64" / f"seed_{args.seed}" / "SDAS" / "test_pairs.json"
    shared = parent / "results_dim_ablation_shared_banks" / f"seed{args.seed}"
    for dim in (64, 32, 256, 128):
        yield shared / f"dim{dim}" / "evaluation_banks_full_recipient_v2" / "evaluation_pairs.json"
    for root in dict.fromkeys((parent / GRID_ROOT, args.result_root)):
        for lam, basis in product(LAMBDA_NAMES, BASES):
            run = root / f"lambda_{lam}" / basis / f"dbm_seed_{args.seed}"
            yield run / "evaluation_banks_different" / "evaluation_pairs.json"


def saved_pairs(args):
    """Accept both raw Restore pairs and the pooled evaluation banks, ignoring signatures."""
    for path in bank_candidates(args):
        if not path.is_file():
            if path == args.test_pairs:
                raise FileNotFoundError(path)
            continue
        payload = json.loads(path.read_text())
        if payload.get("seed", args.seed) != args.seed:
            raise ValueError(f"Wrong TEST seed in {path}")
        data = payload.get("banks", payload)
        pairs = {f: {v: data[f][v] for v in ("C", "AP")} for f in FAMILIES}
        validate_pairs(pairs)
        return path, pairs
    raise FileNotFoundError("No saved TEST bank. Set MCQA_RESTORE_TEST_PAIRS to test_pairs.json or evaluation_pairs.json.")


def main(argv=None, *, loaded=None):
    args = parse_args(argv)
    plan = checkpoint_plan(args.run)
    source, pairs = saved_pairs(args)
    print(f"[DBM Restore] lambda={args.lam:g} basis={args.basis} seed={args.seed} "
          f"{len(plan)} triples, handles={args.run}/trained_handles, TEST={source}", flush=True)
    if args.check:
        return

    import torch
    from mcqa_mask_ops import load_basis
    from mcqa_mask_training import POSITIONS

    @lru_cache(maxsize=None)
    def get_handle(var, layer, path, device):
        # Disk checkpoints can include large PCA axes. Keep only the selected basis on device.
        info = torch.load(path, map_location="cpu", weights_only=False)
        basis = "pca" if args.basis == "pca_std_rfull" else args.basis
        expected = dict(method="dbm", variable=var, layer=layer, token_position=POSITIONS[var],
                        seed=args.seed, feature_basis=basis, dbm_lambda=args.lam, output_space="full")
        for key, value in expected.items():
            if info.get(key) != value:
                raise ValueError(f"Unexpected {key}={info.get(key)!r}, expected {value!r} at {path}")
        if info.get("dbm_top_k") is not None or info.get("target_width") is not None:
            raise ValueError(f"Expected a fixed-lambda checkpoint at {path}")
        return load_basis(info, device), layer, info["token_position"], path

    labels = dict(dbm_lambda=args.lam, basis=args.basis, seed=args.seed, method="dbm")
    metadata = dict(training_root=str(args.run.resolve()), test_pairs_source=str(source))
    evaluate_grid(args, plan, labels, metadata, pairs, get_handle, loaded)


if __name__ == "__main__":
    main()
