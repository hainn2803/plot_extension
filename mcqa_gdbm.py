"""Train native Gradual DBM and evaluate the fixed 63 MCQA triples, one seed at a time."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import mcqa_mask_pipeline as pipe

GRID = tuple(itertools.product(range(23, 26), range(6, 13), range(3)))
ORDER = ("AT", "AP", "C")
# Each edge has (replay, readout) coefficients. Direct output CE always has weight 1.
WEIGHTS = {
    "gdbm_r": {"AP": {"AT": (0., 1.)}, "C": {"AP": (0., 1.), "AT": (0., 1.)}},
    "gdbm_o": {"AP": {"AT": (1., 1.)}, "C": {"AP": (1., 1.)}},
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=WEIGHTS, default="gdbm_r")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--coef", type=int, choices=(1, 2), default=1,
                   help="Weight of each enabled auxiliary loss. Output CE always has weight 1.")
    p.add_argument("--baseline-root", type=Path, default=Path("results_mcqa_masks"))
    p.add_argument("--result-root", type=Path, help="Override the coefficient-specific results directory")
    p.add_argument("--data-path", default="randomized_copycolors_include_ap_at_no_distractor")
    p.add_argument("--device", default="cuda")
    p.add_argument("--check", action="store_true", help="Validate input files without loading Gemma")
    p.add_argument("--force", action="store_true", help="Recompute held-out metrics")
    args = p.parse_args(argv)
    if args.seed < 0 or args.epochs < 1:
        p.error("Expected a nonnegative seed and positive epochs")
    # Use the original folders and floating-point loss tuples so matching
    # runs from the earlier single-coefficient scripts can resume.
    if args.result_root is None:
        args.result_root = Path("results_mcqa_gdbm_coef1" if args.coef == 1 else "results_mcqa_gdbm")
    args.loss_weights = {
        var: {dst: tuple(args.coef * w for w in edge) for dst, edge in targets.items()}
        for var, targets in WEIGHTS[args.variant].items()
    }
    args.dbm_dir = args.baseline_root / "native" / f"dbm_seed_{args.seed}"
    if args.result_root.resolve() == args.baseline_root.resolve():
        p.error("GDBM outputs need a separate root")
    args.feature_basis, args.pca_rank, args.output_space = "native", None, "full"
    args.lr, args.train_batch_size, args.dbm_regularization = .01, 32, 0.
    args.controlled_size, args.extra_size, args.invariance_size = 300, 300, 300
    return args


def preflight(args, grid):
    src = args.dbm_dir
    ref = pipe.read_json(src / "run_manifest.json")
    if (ref["method"], ref["seed"], ref["feature_basis"], ref["output_space"]) != (
            "dbm", args.seed, "native", "full"):
        raise ValueError(f"Expected native DBM, seed {args.seed}, full vocabulary in {src}")
    needed = {item for triple in grid for item in zip(ORDER, triple)}
    for var, layer in sorted(needed):
        for path in pipe.handle_paths(src, var, layer):
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(f"Missing DBM native input: {path}")
    args.train_size, args.cal_size = ref["train_size"], ref["cal_size"]
    args.readout_train_size, args.readout_val_size = ref["readout_sizes"]
    args.batch_size = ref["batch_size"]
    print(f"[native DBM seed {args.seed}] {len(needed)} handles + probes, "
          f"{len(grid)} configurations, baseline epochs={ref['params'].get('epochs')}")
    return ref


def save_plan(root, method, seed, grid):
    root.mkdir(parents=True, exist_ok=True)
    configs = [dict(AT_layer=t, AP_layer=p, C_layer=c) for t, p, c in grid]
    choice = dict(method=method, seeds=[seed], feature_basis="native", threshold_pct=None,
                  selection_source="fixed_native_dbm", configs=configs,
                  layers={v: sorted(set(col)) for v, col in zip(ORDER, zip(*grid))})
    pipe.write_json(root / f"selected_layers_{method}.json", choice)
    pipe.write_csv(root / f"selected_layers_{method}.csv", configs)


def fit_cell(model, tokenizer, args, root, banks, shared, variable, layers,
             downstream, dep_ids, run_id):
    import torch
    from mcqa_gdbm_training import train_gdbm
    from mcqa_mask_training import POSITIONS, save_tensor
    from mcqa_train_gradual_efficient_v2 import handle_path, readout_file, stable_digest, file_sha256
    from mcqa_train_grid_gradual_das import fit_one_readout

    key = (layers["AT"], layers["AP"], layers.get("C"))
    cp = handle_path(root, variable, *key)
    ro = readout_file(root, variable, *key)
    weights = args.loss_weights[variable]
    signature = stable_digest([run_id, variable, layers, dep_ids])
    if cp.is_file():
        info = torch.load(cp, map_location="cpu", weights_only=False)
        if info.get("training_signature") != signature:
            raise ValueError(f"Stale GDBM checkpoint or changed dependencies: {cp}")
        print(f"[resume] {cp}", flush=True)
    else:
        if ro.exists():
            raise ValueError(f"Readout without matching handle: {ro}")
        train, cal, _ = banks[variable]
        info = train_gdbm(model, tokenizer, train, cal, variable, layers,
                          {v: downstream[v] for v in weights}, weights, args)
        # A native hard gate determines the entire selector matrix.
        info.pop("basis", None)
        info.update(basis_format="native_gate_v1", conditioning=layers, weights=weights,
                    dependencies=dep_ids, training_signature=signature,
                    basis_sha256=hashlib.sha256(info["gate"].numpy().tobytes()).hexdigest())
        save_tensor(cp, info)
    if not ro.is_file():
        tmp = ro.with_suffix(".pt.tmp")
        tmp.unlink(missing_ok=True)
        fit_one_readout(model, cp, tmp, variable, shared, POSITIONS[variable], args.batch_size, args.seed)
        tmp.replace(ro)
    probe = torch.load(ro, map_location="cpu", weights_only=False)
    if (info["basis_sha256"] != probe["basis_sha256"]
            or info["basis_sha256"] != hashlib.sha256(info["gate"].numpy().tobytes()).hexdigest()):
        raise ValueError(f"Mask and probe mismatch: {cp}")
    row = dict(variable=variable, layer=layers[variable], seed=args.seed, at_layer=key[0],
               ap_layer=key[1], c_layer=key[2], best_epoch=info["best_epoch"],
               cal_iia=info["cal_iia"], cal_score=info["cal_score"], width=info["subspace_dim"],
               readout_cal_acc=probe["readout_cal_acc"], cal_metrics=json.dumps(info["cal_metrics"]))
    return (cp, ro), row, (file_sha256(cp), file_sha256(ro))


def train_grid(model, tokenizer, args, root, banks, shared, grid, run_id):
    from mcqa_eval_all_settings import get_handle
    from mcqa_mask_training import POSITIONS
    from mcqa_train_gradual_efficient_v2 import file_sha256

    def load(paths, var, layer):
        (q, pos, w, b, _), _ = get_handle(paths, layer, var, next(model.parameters()).device,
                                          None, args.seed, args.variant, "native")
        if pos != POSITIONS[var]:
            raise ValueError(f"Wrong {var} positions in {paths[0]}")
        return q, w, b

    plans, rows = {}, []
    for at, at_group in itertools.groupby(grid, key=lambda x: x[0]):
        at_paths = pipe.handle_paths(args.dbm_dir, "AT", at)
        at_id = tuple(file_sha256(path) for path in at_paths)
        at_handle = load(at_paths, "AT", at)
        for ap, group in itertools.groupby(at_group, key=lambda x: x[1]):
            ap_paths, row, ap_id = fit_cell(
                model, tokenizer, args, root, banks, shared, "AP", dict(AT=at, AP=ap),
                {"AT": at_handle}, {"AT": at_id}, run_id)
            rows.append(row)
            pipe.write_csv(root / "summary.csv", rows)
            ap_handle = load(ap_paths, "AP", ap)
            for triple in group:
                c_paths, row, _ = fit_cell(
                    model, tokenizer, args, root, banks, shared, "C", dict(zip(ORDER, triple)),
                    {"AP": ap_handle, "AT": at_handle}, {"AT": at_id, "AP": ap_id}, run_id)
                rows.append(row)
                pipe.write_csv(root / "summary.csv", rows)
                plans[triple] = dict(AT=at_paths, AP=ap_paths, C=c_paths)
            del ap_handle
    return plans


def run(args, grid=GRID):
    ref = preflight(args, grid)
    if args.check:
        return
    from mcqa_eval_all_settings import evaluate_gdbm
    from mcqa_gradual_das import set_seed
    from mcqa_mask_training import controlled_banks
    from mcqa_train_gradual_efficient_v2 import stable_digest

    root = args.result_root / "native" / f"{args.variant}_seed_{args.seed}"
    print(f"[{args.variant} seed {args.seed}] coef={args.coef} weights={args.loss_weights} "
          f"epochs={args.epochs} root={root}", flush=True)
    model, tokenizer = pipe.load_model(args)
    model.eval().requires_grad_(False)
    set_seed(args.seed)
    banks, shared = controlled_banks(model, tokenizer, args, args.seed)
    manifest = pipe.manifest_for(model, tokenizer, args, "dbm", args.seed, ref["layers"], banks, shared)
    for key in ("model", "tokenizer", "positions", "sampled_sha256", "data"):
        if ref[key] != manifest[key]:
            raise ValueError(f"{key} differs from original DBM: {args.dbm_dir}")
    manifest.update(method=args.variant, grid=grid, loss_weights=args.loss_weights,
                    baseline_epochs=ref["params"].get("epochs"), gdbm_version=1)
    run_id = stable_digest(manifest)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "run_manifest.json"
    if path.exists() and stable_digest(pipe.read_json(path)) != run_id:
        raise ValueError(f"Changed GDBM settings in {root}. Use a fresh --result-root.")
    pipe.write_json(path, manifest)
    save_plan(root, args.variant, args.seed, grid)
    plans = train_grid(model, tokenizer, args, root, banks, shared, grid, run_id)
    del banks, shared
    evaluate_gdbm(model, tokenizer, root, grid, args, plans, args.variant)

    # A single writer evaluates the unchanged native baseline on the identical grid.
    if args.variant == "gdbm_r":
        baseline = root.parent / f"dbm_seed_{args.seed}"
        if baseline.resolve() == args.dbm_dir.resolve():
            raise ValueError("Baseline evaluation output must be separate")
        save_plan(baseline, "dbm", args.seed, grid)
        original = {cfg: {v: pipe.handle_paths(args.dbm_dir, v, layer)
                          for v, layer in zip(ORDER, cfg)} for cfg in grid}
        evaluate_gdbm(model, tokenizer, baseline, grid, args, original, "dbm")


if __name__ == "__main__":
    run(parse_args())
