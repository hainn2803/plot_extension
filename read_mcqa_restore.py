#!/usr/bin/env python3
"""Summarize complete MCQA restoration runs on CPU. Default to all dimensions, seed 0."""

import argparse
import csv
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean

from mcqa_eval_restore import DIMS, GRID, METHODS, PATHS, REGIMES, OUTPUT_ROOT, summarize, write_csv

LAYERS = ("C_layer", "AP_layer", "AT_layer")
COUNTS = ("n_total", "n_eligible", "n_restored")


def read_method(folder, dim, seed, method):
    return read_records(folder, seed=seed, method=method, dim=dim)


def read_records(folder, *, seed, method, **parameters):
    """Read one complete Restore run and validate its labels, grid and counts."""
    records = {}
    with (folder / "per_config.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            for field in ("seed", *LAYERS, *COUNTS):
                row[field] = int(row[field])
            key = row["regime"], tuple(row[k] for k in LAYERS), (row["intervention"], row["mediator"])
            if "dim" in parameters:
                row["dim"] = int(row["dim"])
            if "dbm_lambda" in parameters:
                row["dbm_lambda"] = float(row["dbm_lambda"])
            if (key in records or row["seed"] != seed or row["method"] != method
                    or any(row[k] != v for k, v in parameters.items())):
                raise ValueError(f"Duplicate or mislabeled row {key}")
            inv = row["regime"] == "invariance"
            total, n, k = (row[field] for field in COUNTS)
            if (total <= 0 or not 0 <= k <= n <= total or (inv and n != total)
                    or row["denominator"] != ("all" if inv else "successful_change")):
                raise ValueError(f"Invalid counts or denominator for {key}")
            score = None if row["restore_pct"] == "" else float(row["restore_pct"])
            if (n and (score is None or not isclose(score, 100 * k / n))) or (not n and score is not None):
                raise ValueError(f"Invalid restore_pct for {key}")
            row["restore_pct"] = score
            records[key] = row

    expected = set(product(REGIMES, GRID, PATHS))
    if records.keys() != expected:
        raise ValueError(f"Expected all {len(GRID)} configurations per path and regime, "
                         f"{len(expected - records.keys())} missing, {len(records.keys() - expected)} unexpected")
    for regime in REGIMES:
        if len({r["n_total"] for r in records.values() if r["regime"] == regime}) != 1:
            raise ValueError(f"Inconsistent TEST sizes for {regime}")
        for layers in GRID:
            if (records[regime, layers, ("C", "AP")]["n_eligible"] !=
                    records[regime, layers, ("C", "AT")]["n_eligible"]):
                raise ValueError(f"Inconsistent C denominators for {regime}, {layers}")
    for layers, path in product(GRID, PATHS):
        a, b = (records[regime, layers, path] for regime in ("controlled", "sensitive"))
        extra, eligible, restored = (b[f] - a[f] for f in COUNTS)
        if extra <= 0 or not 0 <= restored <= eligible <= extra:
            raise ValueError(f"Invalid pooled Sensitive counts for {layers}, {path}")
    return list(records.values())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Results directory (default: results_mcqa_restore)")
    parser.add_argument("--dims", nargs="+", type=int, choices=DIMS, default=DIMS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    args = parser.parse_args(argv)
    if len(set(args.dims)) != len(args.dims) or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Use distinct dimensions and distinct nonnegative seeds")

    root = args.root or OUTPUT_ROOT
    rows, groups, errors, sizes_by_seed = [], {}, [], {}
    for dim, seed, method in product(args.dims, args.seeds, METHODS):
        run = Path(f"d{dim}") / f"seed_{seed}" / method
        folder = root / run
        # Jobs launched before the rename keep writing to their original folder.
        if args.root is None and not folder.exists():
            old = Path("results_mcqa_restore_ap10") / run
            if (old / "per_config.csv").is_file():
                folder = old
                print(f"[read] {folder}")
        try:
            batch = read_method(folder, dim, seed, method)
            sizes = {r["regime"]: r["n_total"] for r in batch}
            if sizes != sizes_by_seed.setdefault(seed, sizes):
                raise ValueError("Different TEST sizes across methods or dimensions")
        except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
            errors.append(f"{folder}: {exc}")
            continue
        rows.extend(batch)
        for r in summarize(batch):
            key = dim, method, r["regime"], r["intervention"], r["mediator"]
            groups.setdefault(key, []).append(r)
    if errors:
        parser.error("No report written. Check these runs:\n" + "\n".join(errors))

    report = []
    for (dim, method, regime, src, via), group in groups.items():
        result = dict(dim=dim, method=method, regime=regime, intervention=src, mediator=via,
                      denominator=group[0]["denominator"], seeds=" ".join(map(str, args.seeds)),
                      n_seeds=len(group))
        for field in ("configs", "valid_configs", *COUNTS):
            result[field] = sum(r[field] for r in group)
        # Equal weight per seed. Keep an aggregate blank if any requested seed lacks it.
        for field in ("mean_pct", "sd_pp"):
            values = [r[field] for r in group]
            result[field] = mean(values) if None not in values else None
        report.append(result)
        score, sd = ("N/A" if result[k] is None else f"{result[k]:.2f}" for k in ("mean_pct", "sd_pp"))
        print(f"d={dim:3} {method:6} {regime:10} {src:>2}->{via} mean={score}% SD={sd} pp "
              f"valid={result['valid_configs']}/{result['configs']}")
    write_csv(root / "per_config.csv", rows)
    write_csv(root / "summary.csv", report)
    print(f"Saved per_config.csv and summary.csv in {root}")


if __name__ == "__main__":
    main()
