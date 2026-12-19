"""Compare native DBM and Gradual DBM on all 63 configurations.

python read_gdbm.py --seeds 0 1 --csv results_mcqa_gdbm_coef1/report
"""
import argparse
import itertools
from pathlib import Path
from statistics import mean

from read_mcqa_masks import read_run, save

GRID = set(itertools.product(range(23, 26), range(6, 13), range(3)))
METHODS = ("dbm", "gdbm_r", "gdbm_o")


def compare(root, seeds, detailed=False):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide distinct seeds")
    results = {m: [] for m in METHODS}
    reference = None
    for seed in seeds:
        identity = None
        for method in METHODS:
            directory = root / "native" / f"{method}_seed_{seed}"
            run = read_run(directory, method, seed, detailed)
            if run is None:
                raise ValueError(f"Incomplete run {directory}. Request only fully evaluated seeds.")
            grid, metrics, _, _, settings = run
            if set(grid) != GRID or settings["feature_basis"] != "native":
                raise ValueError(f"Expected all 63 native layer configurations in {directory}")
            if settings["recipient_conditions"] != ["different"]:
                raise ValueError(f"Expected different recipients in {directory}")
            hashes = (settings["pair_sha256"], settings["recipient_sha256"])
            if not all(hashes) or (identity is not None and hashes != identity):
                raise ValueError(f"Test pairs or recipient schedules do not match for seed {seed} at {directory}")
            identity = hashes
            protocol = tuple(settings[k] for k in (
                "model", "version", "output_space", "controlled_size", "extra_size", "invariance_size"))
            current = (protocol, metrics.keys())
            if reference is not None and current != reference:
                raise ValueError(f"Incompatible evaluation settings or metrics in {directory}")
            reference = current
            results[method].append(metrics)

    rows = []
    for key in results["dbm"][0]:
        variable, metric, regime = key
        row = dict(seeds=",".join(map(str, seeds)), configs_per_seed=len(GRID), regime=regime,
                   variable=variable, metric=metric)
        for method in METHODS:
            pairs = [r[key] for r in results[method]]
            row[method + "_pct"] = mean(mu for mu, _ in pairs)
            row[method + "_sd_pp"] = mean(sd for _, sd in pairs)
            if method != "dbm":
                row[method + "_minus_dbm_pp"] = row[method + "_pct"] - row["dbm_pct"]
        rows.append(row)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results_mcqa_gdbm_coef1"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--all-metrics", action="store_true")
    parser.add_argument("--csv", type=Path, help="Output directory for gdbm_comparison.csv")
    args = parser.parse_args(argv)
    try:
        rows = compare(args.root, args.seeds, args.all_metrics)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
    print(f"\nSeeds {args.seeds}, {len(GRID)} configurations per seed. "
          "Mean accuracy (%) and sample SD (pp) across configurations, averaged over seeds.")
    width = max(16, max(len(r["metric"]) for r in rows))
    print(f"{'Regime':<12} {'Site':<4} {'Metric':<{width}} {'DBM':>15} {'G-DBM-R':>15} "
          f"{'G-DBM-O':>15} {'R-DBM':>8} {'O-DBM':>8}")
    for row in rows:
        line = f"{row['regime']:<12} {row['variable']:<4} {row['metric']:<{width}}"
        for m in METHODS:
            line += f" {row[m+'_pct']:7.2f} ({row[m+'_sd_pp']:5.2f})"
        print(line + "".join(f" {row[m+'_minus_dbm_pp']:+8.2f}" for m in METHODS[1:]))
    if args.csv:
        args.csv.mkdir(parents=True, exist_ok=True)
        save(args.csv / "gdbm_comparison.csv", rows)


if __name__ == "__main__":
    main()
