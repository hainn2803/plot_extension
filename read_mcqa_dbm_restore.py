#!/usr/bin/env python3
"""Report MCQA DBM Restore over the 33 fixed SDAS layer configurations on CPU."""

import argparse
import csv
from itertools import product
from pathlib import Path

from mcqa_eval_dbm_restore import BASES, LAMBDAS, OUTPUT_ROOT
from mcqa_eval_restore import summarize, write_csv
from read_mcqa_restore import read_records

LABELS = {"native": "Native", "pca_std_rfull": "PCA", "sae": "SAE"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lambdas", nargs="+", type=float, choices=LAMBDAS, default=LAMBDAS)
    parser.add_argument("--basis", nargs="+", choices=[*BASES, "pca"], default=BASES)
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("Expected a nonnegative seed")

    bases = dict.fromkeys("pca_std_rfull" if b == "pca" else b for b in args.basis)
    rows, report, errors = [], [], []
    sizes = None
    for lam, basis in product(dict.fromkeys(args.lambdas), bases):
        folder = args.root / f"lambda_{lam:g}" / basis / f"dbm_seed_{args.seed}"
        try:
            batch = read_records(folder, seed=args.seed, method="dbm", dbm_lambda=lam, basis=basis)
            current = {r["regime"]: r["n_total"] for r in batch}
            if sizes is not None and current != sizes:
                raise ValueError("Different TEST sizes across lambdas or bases")
            sizes = current
        except (OSError, ValueError, TypeError, KeyError, csv.Error) as exc:
            errors.append(f"{folder}: {exc}")
            continue
        rows.extend(batch)
        report.extend(summarize(batch))
    if errors:
        parser.error("No report written. Check these runs:\n" + "\n".join(errors))

    for r in report:
        score = "N/A" if r["mean_pct"] is None else f"{r['mean_pct']:.2f}%"
        sd = "N/A" if r["sd_pp"] is None else f"{r['sd_pp']:.2f} pp"
        print(f"seed={args.seed} lambda={r['dbm_lambda']:3g} DBM-{LABELS[r['basis']]:6} "
              f"{r['regime']:10} {r['intervention']:>2}->{r['mediator']} "
              f"mean={score} SD={sd} valid={r['valid_configs']}/{r['configs']}")
    write_csv(args.root / "per_config.csv", rows)
    write_csv(args.root / "summary.csv", report)
    print(f"Saved per_config.csv and summary.csv in {args.root}")


if __name__ == "__main__":
    main()
