"""Compare native DBM and Gradual DBM on all 63 configurations.

python read_gdbm.py --seeds 0 1 --csv results_mcqa_gdbm_coef1/report
"""
import argparse
import itertools
from pathlib import Path
from statistics import mean

from read_mcqa_masks import FOLDERS, read_run, save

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


def progress(root, seeds):
    """Count the expected files only. compare() separately validates their contents."""
    print(f"\n{root}/native  |  TEST files per regime (expected {len(GRID)})")
    print(f"{'Seed':>4}  {'Method':<9}" + "".join(f"{name:>14}" for name in FOLDERS))
    ready = []
    for seed in seeds:
        complete = True
        for method in METHODS:
            run = root / "native" / f"{method}_seed_{seed}"
            counts = []
            for folder in FOLDERS.values():
                n = sum((run / folder / f"AT_L{at}__AP_L{ap}__C_L{c}" / "metrics.json").is_file()
                        for at, ap, c in GRID)
                counts.append(f"{n}/{len(GRID)}")
                if n != len(GRID) or not (run / folder / "eval_settings.json").is_file():
                    complete = False
            if not (run / "evaluation_settings_different.json").is_file() or not (
                    run / f"selected_layers_{method}.json").is_file():
                complete = False
            print(f"{seed:4}  {method:<9}" + "".join(f"{count:>14}" for count in counts))
        if complete:
            ready.append(seed)
    return ready


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results_mcqa_gdbm_coef1"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--all-metrics", action="store_true")
    parser.add_argument("--csv", type=Path, help="Output directory for gdbm_comparison.csv")
    parser.add_argument("--check", action="store_true",
                        help="Show progress, then report fully matched seeds. Never average incomplete grids.")
    args = parser.parse_args(argv)
    if args.root.name == "native":
        args.root = args.root.parent
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Expected distinct nonnegative seeds")
    try:
        if args.check:
            ready = progress(args.root, args.seeds)
            if not ready:
                print("Waiting for all three methods on at least one seed.")
                return
            individual = [compare(args.root, [seed], args.all_metrics) for seed in ready]
            if args.csv:
                args.csv.mkdir(parents=True, exist_ok=True)
                path = args.csv / "gdbm_by_seed.csv"
                save(path, [row for table in individual for row in table])
                print(f"Saved {path} for seeds {ready}")
            if ready != args.seeds:
                print(f"Only seeds {ready} are complete. No combined report written.")
                for seed, table in zip(ready, individual):
                    display([seed], table)
                return
            rows = individual[0] if len(ready) == 1 else compare(args.root, ready, args.all_metrics)
        else:
            rows = compare(args.root, args.seeds, args.all_metrics)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
    display(args.seeds, rows)
    if args.csv:
        args.csv.mkdir(parents=True, exist_ok=True)
        path = args.csv / "gdbm_comparison.csv"
        save(path, rows)
        print(f"Saved {path}")


def display(seeds, rows):
    print(f"\nSeeds {seeds}, {len(GRID)} configurations per seed. "
          "Mean accuracy (%) and sample SD (pp) across configurations, averaged over seeds.")
    width = max(16, max(len(r["metric"]) for r in rows))
    print(f"{'Regime':<12} {'Site':<4} {'Metric':<{width}} {'DBM':>15} {'G-DBM-R':>15} "
          f"{'G-DBM-O':>15} {'R-DBM':>8} {'O-DBM':>8}")
    for row in rows:
        line = f"{row['regime']:<12} {row['variable']:<4} {row['metric']:<{width}}"
        for m in METHODS:
            line += f" {row[m+'_pct']:7.2f} ({row[m+'_sd_pp']:5.2f})"
        print(line + "".join(f" {row[m+'_minus_dbm_pp']:+8.2f}" for m in METHODS[1:]))


if __name__ == "__main__":
    main()
