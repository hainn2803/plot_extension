"""Check, submit or report fixed-lambda MCQA DBM evaluation on the SDAS grid."""
import argparse
import csv
import itertools
import os
from pathlib import Path
import subprocess

from dbm_sdas_grid import BASIS, GRID, prepare
from mcqa_mask_pipeline import read_json
from read_mcqa_masks import read_run, report, save

LAMBDAS = ("0.1", "1", "10", "100")
BASES = ("native", "pca_std_rfull", "sae")
TRIPLES = [(r["AT_layer"], r["AP_layer"], r["C_layer"]) for r in GRID]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "submit", "report"))
    parser.add_argument("--seed", type=int, choices=range(5), default=0)
    parser.add_argument("--basis", choices=BASES, default=BASES, nargs="+")
    parser.add_argument("--lambdas", choices=LAMBDAS, default=LAMBDAS, nargs="+")
    args = parser.parse_args(argv)
    seed = args.seed
    out = Path("results_mcqa_dbm_lambda_sdas33")
    jobs = []
    rows, details = [], []
    reference = None
    for lam, basis in itertools.product(dict.fromkeys(args.lambdas), dict.fromkeys(args.basis)):
        folder = Path(f"lambda_{lam}") / basis / f"dbm_seed_{seed}"
        src = Path("results_mcqa_dbm_lambda") / folder
        dst = out / folder
        folder_in = dst if args.action == "report" else src
        print(folder, flush=True)
        params = read_json(folder_in / "run_manifest.json")["params"]
        if (params.get("dbm_regularization") != float(lam) or params.get("dbm_targets")
                or params.get("dbm_top_k") is not None):
            parser.error(f"Expected fixed lambda={lam} at {folder_in}")
        with (folder_in / "summary.csv").open() as f:
            if any(float(row["dbm_lambda"]) != float(lam) for row in csv.DictReader(f)):
                parser.error(f"Mixed lambdas at {folder_in}")
        if args.action != "report":
            prepare(src, dst, basis, seed, check=True)
            jobs.append((src, dst, lam, basis))
            continue
        result = read_run(dst, "dbm", seed, True)
        if not result or result[0] != TRIPLES:
            parser.error(f"Expected all 33 SDAS configurations in all three regimes at {dst}")
        _, _, records, scores, settings = result
        identity = [settings[k] for k in ("model", "output_space", "pair_sha256", "recipient_sha256")]
        if reference is not None and identity != reference:
            parser.error(f"Model, test pairs or recipients differ at {dst}")
        reference = identity
        summary = []
        report(basis, "dbm", [seed], [result], summary)
        rows.extend(dict(dbm_lambda=lam, **row) for row in summary)
        for (regime, (at, ap, c)), record in records.items():
            details.append(dict(dbm_lambda=lam, basis=basis, seed=seed, regime=regime,
                                C_layer=c, AP_layer=ap, AT_layer=at,
                                **{f"{v}_width": w for v, w in record["widths"].items()},
                                **{f"{v}.{m}_pct": x for (v, m), x in scores[regime, (at, ap, c)].items()}))
    if args.action == "report":
        directory = out / f"report_seed_{seed}"
        if set(args.lambdas) != set(LAMBDAS) or set(args.basis) != set(BASES):
            directory /= "_".join([*args.lambdas, *args.basis])
        directory.mkdir(parents=True, exist_ok=True)
        save(directory / "summary.csv", rows)
        save(directory / "per_config.csv", details)
        print(directory)
        return
    print(f"{len(jobs)} runs ready x {len(GRID)} configurations x 3 regimes")
    if args.action == "submit":
        for src, dst, lam, basis in jobs:
            prepare(src, dst, basis, seed)
            subprocess.run(["sbatch", f"--array={5 + seed}", f"--job-name=d33_{lam}_{basis}",
                            "run_mcqa_masks.slurm", "eval", *BASIS[basis],
                            "--dbm-regularization", lam, "--result-root", str(dst.parent.parent)],
                           check=True)


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    try:
        main()
    except (OSError, KeyError, ValueError) as exc:
        raise SystemExit(f"Cannot process SDAS grid: {exc}") from exc
