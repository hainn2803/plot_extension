#!/usr/bin/env python3
"""Summarize complete MCQA restoration runs on CPU. Default to all dimensions, seed 0."""

import argparse
import csv
import json
import os
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean

from mcqa_eval_restore import DIMS, GRID, METHODS, PATHS, REGIMES, output_root, summarize, write_csv

LAYERS = ("C_layer", "AP_layer", "AT_layer")
COUNTS = ("n_total", "n_eligible", "n_restored")


def read_method(folder, dim, seed, method):
    records = {}
    with (folder / "per_config.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            for field in ("dim", "seed", *LAYERS, *COUNTS):
                row[field] = int(row[field])
            key = row["regime"], tuple(row[k] for k in LAYERS), (row["intervention"], row["mediator"])
            if key in records or (row["dim"], row["seed"], row["method"]) != (dim, seed, method):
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
    parser.add_argument("--root", type=Path, default=output_root(int(os.getenv("GDAS_AP_EPOCHS", "10"))))
    parser.add_argument("--dims", nargs="+", type=int, choices=DIMS, default=DIMS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    args = parser.parse_args(argv)
    if len(set(args.dims)) != len(args.dims) or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Use distinct dimensions and distinct nonnegative seeds")

    rows, groups, errors, identities = [], {}, [], {}
    at_handles = {}
    for dim, seed, method in product(args.dims, args.seeds, METHODS):
        folder = args.root / f"d{dim}" / f"seed_{seed}" / method
        try:
            batch = read_method(folder, dim, seed, method)
            settings = json.loads((folder / "settings.json").read_text())
            digest = settings["test_pairs_sha256"]
            protocol = tuple(settings.get(k) for k in (
                "version", "model", "revision", "tokenizer", "output_space", "gdas_ap_epochs"))
            identity = (digest, protocol, sorted({(r["regime"], r["n_total"]) for r in batch}))
            if settings.get("gdas_ap_epochs") == 20:
                shared = settings["at_handles"]
                if shared != at_handles.setdefault((dim, seed), shared):
                    raise ValueError("Different frozen AT handles across methods")
            if not digest or identity != identities.setdefault(seed, identity):
                raise ValueError("Different TEST pairs, sizes or settings across methods or dimensions")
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
    write_csv(args.root / "per_config.csv", rows)
    write_csv(args.root / "summary.csv", report)
    print(f"Saved per_config.csv and summary.csv in {args.root}")


if __name__ == "__main__":
    main()
