#!/usr/bin/env python3
"""Read completed MCQA mask evaluations. No model, GPU, or third-party packages.

python read_mcqa_masks.py --basis sae --seeds 0 1
python read_mcqa_masks.py --csv results_mcqa_masks/report
python read_mcqa_masks.py --method plot --all-metrics
"""
import argparse
import csv
import json
import math
import statistics as stats
import sys
from pathlib import Path

FOLDERS = dict(controlled="eval_configs_controlled_different",
               sensitive="eval_configs_sensitive_different",
               invariance="eval_invariance_different")
VARS = ("C", "AP", "AT")
JOINT = dict(C="Joint_C_AP_AT_Y_after_C", AP="Joint_AP_AT_Y_after_AP", AT="Joint_AT_Y_after_AT")
VIA = dict(C=("AP", "AT"), AP=("AT",), AT=())


def load(path):
    return json.loads(path.read_text())


def scores(record, detailed):
    out = {}
    for var in VARS:
        m = record["metrics"][var]
        out[var, "IIA"] = m["Y_after_" + var]
        out[var, "Joint"] = m[JOINT[var]]
        for via in VIA[var]:
            out[var, "Replay_" + via] = m[f"Y_via_{via}_replay"]
            out[var, "Restore_" + via] = m[f"Y_restored_via_{via}"]
            out[var, "Recipient_" + via] = record["recipient"][var + "_only"][
                f"Y_after_{via}_replay_recipient_different"]
        if detailed:
            for k, v in sorted(m.items()):
                if not k.startswith(("Joint_", "Y_")):
                    out[var, k] = v
            for k, v in sorted(record.get("clean", {}).items()):
                if k.startswith(var + "_"):
                    out[var, "clean_" + k] = v
            for k, v in sorted(record["recipient"].get(var + "_only", {}).items()):
                if k.endswith("_recipient_different") and not k.startswith("Y_"):
                    out[var, k] = v
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in out.values()):
        raise ValueError("invalid accuracy")
    return {k: 100*v for k, v in out.items()}


def read_run(run, method, seed, detailed):
    selected = run / f"selected_layers_{method}.json"
    if not selected.is_file():
        print(f"{run}: waiting for layer selection")
        return
    choice = load(selected)
    grid = [(r["AT_layer"], r["AP_layer"], r["C_layer"]) for r in choice["configs"]]
    if (not grid or len(set(grid)) != len(grid) or choice["method"] != method
            or seed not in choice["seeds"] or any(not c < ap < at for at, ap, c in grid)):
        raise ValueError("invalid layer selection or seed")
    tag = " ".join(f"{v}={sorted(set(col))}" for v, col in zip(VARS, reversed(list(zip(*grid)))))
    print(f"\n{run.parent.name} {method} seed={seed}  {len(grid)} configs  {tag}")
    settings_path = run / "evaluation_settings_different.json"
    if not settings_path.is_file():
        print("  waiting for evaluation")
        return
    settings = load(settings_path)
    budget = choice.get("dbm_top_k")
    target = choice.get("dbm_target")
    if method == "dbm" and (settings.get("dim") != budget or settings.get("dbm_target") != target):
        raise ValueError("DBM budget differs from the current selection")
    if (settings["layers"] != [list(g) for g in grid] or settings["seed"] != seed
            or settings["method"] != method or settings["feature_basis"] != choice["feature_basis"]):
        raise ValueError("evaluation settings differ from active selection")
    records = {}
    for regime, folder in FOLDERS.items():
        root = run / folder
        paths = [root / f"AT_L{at}__AP_L{ap}__C_L{c}" / "metrics.json" for at,ap,c in grid]
        done = sum(path.is_file() for path in paths)
        meta = root / "eval_settings.json"
        if done != len(grid) or not meta.is_file():
            print(f"  {regime}: {done}/{len(grid)} files, waiting for completion")
            continue
        saved = load(meta)
        if saved["setting"] != regime or any(saved.get(k) != v for k,v in settings.items()):
            raise ValueError(f"{regime}: stale eval_settings.json")
        for path, triple in zip(paths, grid):
            rec = load(path)
            if budget is not None and (rec["dim"] != budget or any(rec["widths"][v] != budget for v in VARS)):
                raise ValueError(f"incorrect DBM Top-k width at {path}")
            if ((rec["at_layer"],rec["ap_layer"],rec["c_layer"]) != triple
                    or rec["seed"] != seed or rec["method"] != method
                    or rec["feature_basis"] != settings["feature_basis"]
                    or rec["protocol"] != settings["version"]
                    or rec["n_examples_per_variable"] != saved["n_examples_per_variable"]
                    or rec["recipient_n"] != saved["n_examples_per_variable"]):
                raise ValueError(f"unexpected metadata in {path}")
            records[regime, triple] = rec
    if len(records) != len(grid)*len(FOLDERS):
        return
    if target is not None or budget is not None:
        # Count a handle once even if its layer occurs in multiple triples.
        for index, var in enumerate(reversed(VARS)):
            widths = {g[index]: records["controlled", g]["widths"][var] for g in grid}
            print(f"  {var} {'target' if target is not None else 'top-k'}={target or budget} "
                  f"active by layer={widths}")
    for g in grid:
        if len({records[r, g]["signature"] for r in FOLDERS}) != 1:
            raise ValueError(f"mixed evaluation signatures for {g}")
    values = {key: scores(rec, detailed) for key,rec in records.items()}
    keys = next(iter(values.values())).keys()
    if any(row.keys() != keys for row in values.values()):
        raise ValueError("inconsistent metric names")
    result = {}
    for regime in FOLDERS:
        for var, metric in keys:
            xs = [values[regime, g][var, metric] for g in grid]
            result[var, metric, regime] = (stats.mean(xs), stats.stdev(xs) if len(xs)>1 else None)
    return grid, result, records, values, settings


def report(basis, method, seeds, runs, rows):
    results = [run[1] for run in runs]
    if any(x.keys() != results[0].keys() for x in results):
        raise ValueError("metrics differ across seeds")
    label = ",".join(map(str, seeds))
    sizes = [len(run[0]) for run in runs]
    same = all(set(run[0]) == set(runs[0][0]) for run in runs)
    if len(seeds)>1:
        msg = "same grid" if same else "different grids, per-seed averages"
        print(f"\n{basis} {method} seeds={label}  configs={sizes}  {msg}")
    width = max(16, max(len(m) for _,m,_ in results[0]))
    print(f"{'Site':5} {'Metric':<{width}}" + "".join(f"{r:>18}" for r in FOLDERS))
    for var, metric, reg in results[0]:
        if reg != "controlled":
            continue
        line = f"{var:5} {metric:<{width}}"
        for regime in FOLDERS:
            pairs = [x[var, metric, regime] for x in results]
            mu = stats.mean(x for x,_ in pairs)
            sd = stats.mean(s for _,s in pairs) if all(s is not None for _,s in pairs) else None
            cell = f"{mu:.2f} ({sd:.2f})" if sd is not None else f"{mu:.2f} (n/a)"
            line += f"{cell:>18}"
            rows.append(dict(method=method, basis=basis, seeds=label, configs_per_seed=",".join(map(str,sizes)),
                             same_grid=same, regime=regime, variable=var, metric=metric,
                             mean_pct=mu, mean_within_seed_sd_pp=sd))
        print(line)


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=Path("results_mcqa_masks"))
    p.add_argument("--method", choices=["dbm","plot","gdbm_r","gdbm_o"], default="dbm")
    p.add_argument("--basis", nargs="+", help="Basis folder names, e.g. native pca_r512 pca_std_rfull sae")
    p.add_argument("--seeds", nargs="+", type=int, default=[0,1])
    p.add_argument("--all-metrics", action="store_true", help="Add readouts and recipient components")
    p.add_argument("--csv", type=Path, help="Output directory for mask_summary.csv and mask_per_config.csv")
    a = p.parse_args()
    if len(set(a.seeds)) != len(a.seeds):
        p.error("Duplicate seed")
    bases = a.basis or sorted({x.parent.name for x in a.root.glob(f"*/{a.method}_seed_*") if x.is_dir()})
    if not bases:
        p.error(f"No {a.method} runs found under {a.root}")
    print("Accuracy % (sample SD across configurations, pp). Multi-seed rows average both statistics equally.")
    rows, details = [], []
    failed = False
    for basis in bases:
        runs = []
        for seed in a.seeds:
            run = a.root / basis / f"{a.method}_seed_{seed}"
            if not run.is_dir():
                print(f"{run}: missing")
                continue
            try:
                r = read_run(run, a.method, seed, a.all_metrics)
            except (ValueError, KeyError, TypeError, OSError) as exc:
                print(f"Skipped {run}: {exc}", file=sys.stderr)
                failed = True
                continue
            if not r:
                continue
            runs.append(r)
            report(basis, a.method, [seed], [r], rows)
            for (regime, (at,ap,c)), rec in r[2].items():
                vals = r[3][regime, (at,ap,c)]
                details.append(dict(method=a.method,basis=basis,seed=seed,regime=regime,
                                    c_layer=c,ap_layer=ap,at_layer=at,n=rec["n_examples_per_variable"],
                                    **{f"{v}_width":rec["widths"][v] for v in VARS},
                                    **{f"{v}.{m}_pct":x for (v,m),x in vals.items()}))
        if len(a.seeds)>1 and len(runs)==len(a.seeds):
            fields = ("model","version","output_space","controlled_size","extra_size","invariance_size","data_path")
            if len({(tuple(r[4][k] for k in fields), r[4].get("dim"), r[4].get("dbm_target"))
                    for r in runs}) == 1:
                report(basis, a.method, a.seeds, runs, rows)
            else:
                print(f"{basis}: incompatible settings, skipping combined results")
        elif len(a.seeds)>1:
            print(f"{basis}: {len(runs)}/{len(a.seeds)} seeds complete, no combined results")
    if a.csv and rows:
        a.csv.mkdir(exist_ok=True, parents=True)
        save(a.csv / "mask_summary.csv", rows)
        save(a.csv / "mask_per_config.csv", details)
        print(f"Saved report in {a.csv}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
