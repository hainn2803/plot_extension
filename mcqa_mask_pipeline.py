"""Train, select and test MCQA PLOT and DBM. Selection needs only Python."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import shutil
from pathlib import Path
from statistics import mean

VARIABLES = ("C", "AP", "AT")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--stage", choices=("train", "select", "eval", "all"), default="all")
    p.add_argument("--methods", choices=("plot", "dbm"), nargs="+")
    p.add_argument("--seeds", type=int, nargs="+", help="Default 0 for DBM budget runs, otherwise 0 and 1")
    p.add_argument("--feature-basis", choices=("native", "identity", "pca", "sae"), default="native")
    p.add_argument("--pca-rank", help="Rank cap or full. Defaults to full for PLOT and standardized DBM")
    p.add_argument("--dbm-pca-mode", choices=("standardized", "legacy"),
                   help="Per-target standardized PCA (default) or legacy pooled centered PCA")
    p.add_argument("--sae-release", default="gemma-scope-2b-pt-res-canonical")
    p.add_argument("--sae-id-template", default="layer_{layer}/width_16k/canonical")
    p.add_argument("--layers", default="all", help="all, comma-separated IDs or half-open ranges")
    p.add_argument("--threshold-pct", type=float, default=5., help="CAL IIA window in percentage points")
    p.add_argument("--result-root", type=Path, help="Separate defaults for ordinary, Top-k and regularized DBM")
    p.add_argument("--data-path", default="randomized_copycolors_include_ap_at_no_distractor")
    p.add_argument("--train-size", "--ft-size", type=int, default=800)
    p.add_argument("--cal-size", type=int, default=400)
    p.add_argument("--readout-train-size", type=int, default=1300)
    p.add_argument("--readout-val-size", type=int, default=520)
    p.add_argument("--controlled-size", type=int, default=300)
    p.add_argument("--extra-size", type=int, default=300)
    p.add_argument("--invariance-size", type=int, default=300)
    p.add_argument("--batch-size", "--eval-batch-size", type=int, help="64 for PLOT alone, 32 otherwise")
    p.add_argument("--device", default="cuda")
    p.add_argument("--output-space", choices=("full", "az"), default="full")
    p.add_argument("--force", action="store_true", help="Recompute TEST metrics")
    dbm = p.add_argument_group("DBM")
    dbm.add_argument("--epochs", type=int, default=10)
    dbm.add_argument("--train-batch-size", type=int, default=32)
    dbm.add_argument("--lr", type=float, default=.01)
    dbm.add_argument("--dbm-regularization", type=float, default=0.)
    dbm.add_argument("--reuse-dbm-trials", type=Path, help="Read compatible fixed-lambda fits from a previous sweep")
    budget = dbm.add_mutually_exclusive_group()
    budget.add_argument("--dbm-top-k", type=int,
                        help="Select exactly K native, PCA or SAE features per site using a straight-through mask")
    budget.add_argument("--dbm-targets", type=int, nargs="+",
                        help="Tune positive sparsity penalties for these approximate active widths")
    dbm.add_argument("--dbm-lambdas", type=float, nargs="+", help="Initial positive penalty grid")
    dbm.add_argument("--dbm-refine", type=int, help="Rounds of log-scale refinement per target")
    plot = p.add_argument_group("PLOT")
    plot.add_argument("--plot-layer-top-k", type=int, default=6)
    plot.add_argument("--plot-use-shortlist", action="store_true", default=argparse.SUPPRESS,
                      help="Fit Stage B on every UOT finalist, then apply --threshold-pct per variable and seed")
    plot.add_argument("--plot-layer-epsilon", type=float, nargs="+", default=[.5, 1., 2., 4.])
    plot.add_argument("--plot-layer-betas", type=float, nargs="+", default=[.1, .3, 1., 3.])
    reuse = plot.add_mutually_exclusive_group()
    reuse.add_argument("--reuse-coarse-root", type=Path, help="Require a compatible saved Stage A")
    reuse.add_argument("--reuse-plot-root", type=Path,
                       help="Reuse existing Stage A and matching Stage B resolution caches when available")
    plot.add_argument("--plot-block-sizes", "--plot-block-size", type=int, nargs="+", default=[16, 32, 48, 64, 128, 144, 192, 256, 288, 384, 576, 768])
    plot.add_argument("--plot-pca-bands", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    plot.add_argument("--plot-top-k", type=int, nargs="+", default=[1, 2, 4])
    plot.add_argument("--plot-strengths", type=float, nargs="+", default=[.5, 1., 2., 4.])
    plot.add_argument("--plot-epsilon", type=float, nargs="+", default=[.5, 1., 2., 4.])
    plot.add_argument("--plot-beta", type=float, help="Optional UOT penalty in Stage B (default balanced)")
    plot.add_argument("--plot-train-size", type=int, default=0, help="Signature cap per TRAIN family, 0 for all")
    plot.add_argument("--plot-signature-mode", default="family_label_delta_norm",
                      choices=("family_label_delta_norm", "transition_label_delta_norm"))
    args = p.parse_args(argv)
    if args.feature_basis == "identity":
        args.feature_basis = "native"
    budgeted = args.dbm_top_k is not None or args.dbm_targets is not None
    if args.seeds is None:
        args.seeds = [0] if budgeted else [0, 1]
    if args.dbm_targets:
        args.dbm_lambdas = args.dbm_lambdas or [.1, 1., 10., 100.]
        args.dbm_refine = 2 if args.dbm_refine is None else args.dbm_refine
        if (args.dbm_refine < 0 or any(not 0 < x < math.inf for x in args.dbm_lambdas)
                or any(len(set(xs)) != len(xs) for xs in (args.dbm_lambdas, args.dbm_targets))):
            p.error("Use distinct positive lambdas and targets and nonnegative --dbm-refine")
    elif args.dbm_lambdas is not None or args.dbm_refine is not None:
        p.error("--dbm-lambdas and --dbm-refine require --dbm-targets")
    if args.result_root is None:
        args.result_root = Path("results_mcqa_masks")
        if args.dbm_targets:
            args.result_root = Path("results_mcqa_dbm_sparse")
        elif args.dbm_top_k is not None:
            args.result_root = Path("results_mcqa_dbm_topk") / f"d{args.dbm_top_k}"
    if args.methods is None:
        args.methods = ["dbm"] if args.feature_basis == "sae" or budgeted else ["plot", "dbm"]
    if budgeted:
        widths = args.dbm_targets or [args.dbm_top_k]
        if min(widths) < 1 or args.methods != ["dbm"]:
            p.error("DBM budgets require positive widths and DBM alone")
        if args.dbm_regularization:
            p.error("Choose either a fixed regularization coefficient or a DBM budget experiment")
    if args.reuse_dbm_trials and (budgeted or args.methods != ["dbm"] or args.dbm_regularization <= 0):
        p.error("--reuse-dbm-trials requires DBM alone and a fixed positive lambda")
    if args.feature_basis == "sae" and "plot" in args.methods:
        p.error("Gemma Scope SAE is available for DBM only")
    if args.batch_size is None:
        args.batch_size = 64 if args.methods == ["plot"] else 32
    args.default_pca_rank = args.pca_rank is None
    if args.feature_basis == "pca":
        if args.dbm_pca_mode is None:
            args.dbm_pca_mode = "standardized"
            # Queued pre-upgrade select/eval scripts use the old unversioned CLI.
            # Recognize an existing legacy manifest only for those read stages.
            if args.stage in ("select", "eval") and "dbm" in args.methods and not budgeted:
                old = args.result_root / f"pca_r{args.pca_rank or '512'}"
                new = args.result_root / f"pca_std_r{args.pca_rank or 'full'}"
                def exists(directory):
                    return any((directory / f"dbm_seed_{s}" / "run_manifest.json").exists()
                               for s in args.seeds)
                if exists(old) and not exists(new):
                    args.dbm_pca_mode = "legacy"
                    print(f"Using legacy DBM PCA checkpoints from {old}")
        if args.pca_rank == "full":
            args.pca_rank = None
        elif args.pca_rank is None:
            args.pca_rank = 512 if args.dbm_pca_mode == "legacy" and "dbm" in args.methods else None
        elif args.pca_rank.isdecimal() and int(args.pca_rank) > 0:
            args.pca_rank = int(args.pca_rank)
        else:
            p.error("--pca-rank needs a positive integer or full")
    elif args.pca_rank is not None:
        p.error("--pca-rank requires --feature-basis pca")
    if budgeted and args.feature_basis == "pca":
        if args.dbm_pca_mode != "standardized":
            p.error("DBM budget experiments use standardized PCA")
        if max(widths) > min(2 * args.train_size - 1, args.pca_rank or math.inf):
            p.error("DBM budget exceeds the available PCA width")
    if min(args.seeds) < 0 or any(len(set(xs)) != len(xs) for xs in (args.methods, args.seeds)):
        p.error("Use distinct methods and distinct nonnegative seeds")
    numbers = [args.train_size, args.cal_size, args.readout_train_size, args.readout_val_size,
               args.controlled_size, args.extra_size, args.invariance_size, args.batch_size,
               args.epochs, args.train_batch_size, args.lr, args.plot_layer_top_k,
               *args.plot_layer_epsilon, *args.plot_epsilon, *args.plot_layer_betas, *args.plot_pca_bands,
               *args.plot_block_sizes, *args.plot_top_k, *args.plot_strengths]
    if args.plot_beta is not None:
        numbers.append(args.plot_beta)
    if not all(0 < x < math.inf for x in numbers):
        p.error("Sizes, epochs, learning rate, strengths and transport parameters must be positive")
    if (not 0 <= args.threshold_pct <= 100 or not 0 <= args.dbm_regularization < math.inf
            or args.plot_train_size < 0):
        p.error("Invalid CAL threshold, mask penalty or signature cap")
    return args


def method_args(args, method):
    if args.feature_basis == "pca" and method == "plot" and args.default_pca_rank:
        return argparse.Namespace(**dict(vars(args), pca_rank=None))
    return args


def run_dir(args, method, seed):
    name = args.feature_basis
    if name == "pca":
        prefix = "pca_std" if method == "dbm" and args.dbm_pca_mode == "standardized" else "pca"
        name = f"{prefix}_r{method_args(args, method).pca_rank or 'full'}"
    return args.result_root / name / f"{method}_seed_{seed}"


def handle_paths(root, var, layer):
    directory = root / "trained_handles" / f"{var}_L{layer}"
    return directory / f"das_{var.lower()}.pt", directory / f"{var.lower()}_readout_LogisticRegression.pt"


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, obj):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def write_csv(path, rows):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def layer_ids(spec, n):
    if spec == "all":
        return list(range(n))
    layers = set()
    for part in spec.split(","):
        if ":" in part:
            start, end = map(int, part.split(":"))
            layers.update(range(start, end))
        else:
            layers.add(int(part))
    if not layers or min(layers) < 0 or max(layers) >= n:
        raise ValueError(f"Layers must be in [0, {n-1}]")
    return sorted(layers)


def manifest_for(model, tokenizer, args, method, seed, layers, banks, shared):
    from mcqa_mask_training import POSITIONS
    from mcqa_train_gradual_efficient_v2 import dataset_stamp
    keys = (["epochs", "lr", "dbm_regularization", "train_batch_size"] if method == "dbm"
            else [k for k in vars(args) if k.startswith("plot_")])
    if args.feature_basis == "sae":
        keys += ["sae_release", "sae_id_template"]
    if method == "dbm" and args.feature_basis == "pca" and args.dbm_pca_mode == "standardized":
        keys += ["dbm_pca_mode"]
    if method == "dbm" and getattr(args, "dbm_top_k", None) is not None:
        keys += ["dbm_top_k"]
    if method == "dbm" and getattr(args, "dbm_targets", None):
        keys.remove("dbm_regularization")  # Each cell records its fitted lambda separately.
        keys += ["dbm_targets", "dbm_lambdas", "dbm_refine", "dbm_target"]
    # Compare actual selected pairs across reruns. Each seed samples its own banks.
    pairs = {v: [b["pairs"] for b in banks[v][:2]] for v in VARIABLES}
    pairs["factual"] = [bank["prompts"] for bank in shared]
    digest = hashlib.sha256(json.dumps(pairs, sort_keys=True).encode()).hexdigest()
    return dict(version=2 if method == "plot" else 1, method=method, seed=seed, layers=layers, positions=POSITIONS,
                feature_basis=args.feature_basis, pca_rank=args.pca_rank, model=model.config._name_or_path,
                tokenizer=getattr(tokenizer, "name_or_path", None), output_space=args.output_space,
                data=dataset_stamp(args.data_path), sampled_sha256=digest, batch_size=args.batch_size,
                train_size=args.train_size, cal_size=args.cal_size,
                readout_sizes=[args.readout_train_size, args.readout_val_size],
                params={k: getattr(args, k) for k in keys})


def stage_a_signature(manifest):
    shared = {k: v for k, v in manifest.items() if k not in ("params", "feature_basis", "pca_rank")}
    shared["params"] = {k: v for k, v in manifest["params"].items()
                        if k.startswith("plot_layer_") or k in ("plot_train_size", "plot_signature_mode")}
    return shared


def frozen_plot(manifest):
    # The original v2 protocol forwards just the best full-swap layer.
    return manifest.get("version", 1) >= 2 and not manifest["params"].get("plot_use_shortlist", False)


def shortlist_for(root, manifest):
    layers = manifest["layers"]
    if manifest["method"] == "dbm":
        return {v: layers for v in VARIABLES}
    coarse = read_json(root / "coarse_layers.json")
    if coarse["signature"] != stage_a_signature(manifest):
        raise ValueError(f"Incompatible Stage A in {root}")
    selected = coarse["shortlist"]
    n = min(len(layers), manifest["params"]["plot_layer_top_k"])
    if coarse["layers"] != layers or any(
        len(selected[v]) != n or len(set(selected[v])) != n or not set(selected[v]) <= set(layers)
        for v in VARIABLES
    ):
        raise ValueError(f"Invalid UOT shortlist in {root}")
    if manifest.get("version", 1) >= 2:
        winners = coarse["selected_layers"]
        if any(winners[v] not in selected[v] for v in VARIABLES):
            raise ValueError(f"Stage A winner outside shortlist in {root}")
        if frozen_plot(manifest):
            return {v: [winners[v]] for v in VARIABLES}
    return selected


def reuse_plot_cache(previous, root, manifest):
    """Copy completed per-resolution fits only. The new grid can change the shared epsilon."""
    source = previous / "run_manifest.json"
    if not source.is_file():
        return
    old = read_json(source)
    old["params"].pop("plot_use_shortlist", None)
    params = dict(manifest["params"])
    params.pop("plot_use_shortlist", None)
    if old != dict(manifest, params=params):
        return
    copied = 0
    for path in (previous / "stage_b").glob("*.pt"):
        dest = root / "stage_b" / path.name
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".pt.tmp")
        shutil.copyfile(path, tmp)
        tmp.replace(dest)
        copied += 1
    print(f"[PLOT Stage B] reused {copied} cache files from {previous}", flush=True)


def ensure_manifest(root, manifest):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "run_manifest.json"
    if path.exists():
        if read_json(path) != manifest:
            raise ValueError(f"Changed settings or training data in {root}. Use a fresh --result-root.")
    elif any(root.iterdir()):
        raise ValueError(f"Missing manifest for nonempty {root}")
    else:
        write_json(path, manifest)


def matching_trials(directory, manifest):
    path = directory / "run_manifest.json"
    if not path.is_file():
        return None
    saved = read_json(path)
    params = dict(saved["params"])
    lam = manifest["params"]["dbm_regularization"]
    if lam not in params.pop("dbm_lambdas", []):
        return None
    params.pop("dbm_targets", None)
    params.pop("dbm_refine", None)
    params["dbm_regularization"] = lam
    if dict(saved, params=params) != manifest:
        print(f"[DBM] incompatible trial settings at {directory}, fitting from scratch", flush=True)
        return None
    return directory


def train_run(model, tokenizer, args, method, seed, banks, shared):
    from mcqa_mask_training import PlotSearch, fit_cell
    if (method == "dbm" and args.feature_basis != "sae"
            and max(args.dbm_targets or [args.dbm_top_k or 0]) > model.config.hidden_size):
        raise ValueError("DBM budget exceeds the C/AT site width")
    root = run_dir(args, method, seed)
    layers = layer_ids(args.layers, len(model.model.layers))
    manifest = manifest_for(model, tokenizer, args, method, seed, layers, banks, shared)
    ensure_manifest(root, manifest)
    if args.reuse_dbm_trials:
        directory = args.reuse_dbm_trials / root.parent.name / root.name
        args.trial_dir = matching_trials(directory, manifest)
    if args.dbm_targets:
        # The per-cell search is identical for every target within this sweep.
        params = dict(manifest["params"])
        params.pop("dbm_target")
        ensure_manifest(args.sweep_dir, dict(manifest, params=params))
    search = None
    if method == "plot":
        search = PlotSearch(model, tokenizer, banks, args, seed)
        coarse_path = root / "coarse_layers.json"
        if not coarse_path.exists():
            reuse = args.reuse_coarse_root or args.reuse_plot_root
            if reuse:
                previous = reuse / root.name
                if not (previous / "coarse_layers.json").is_file():
                    previous = reuse / root.parent.name / root.name
            if args.reuse_coarse_root or (reuse and (previous / "coarse_layers.json").is_file()):
                shortlist_for(previous, manifest)
                coarse = read_json(previous / "coarse_layers.json")
                print(f"[PLOT Stage A] reused {previous}", flush=True)
                if args.reuse_plot_root:
                    reuse_plot_cache(previous, root, manifest)
            else:
                coarse = search.coarse(layers)
                coarse["signature"] = stage_a_signature(manifest)
            write_json(coarse_path, coarse)
    shortlist = shortlist_for(root, manifest)
    print(f"[{method} seed {seed}] {shortlist}", flush=True)
    if search is not None:
        plan = search.prepare(shortlist, root)
        write_json(root / "stage_b_selection.json", plan)
    summary = []
    for layer in layers:
        for var in VARIABLES:
            if layer not in shortlist[var]:
                continue
            row = fit_cell(model, tokenizer, banks, shared, args, seed, layer, var, root,
                           search, handle_paths(root, var, layer))
            print(f"[{method}] {var} L{layer} CAL={row['cal_iia']:.4f} width={row['width']}", flush=True)
            summary.append(row)
            write_csv(root / "summary.csv", summary)


class NoOrderedGrid(ValueError):
    """No admissible ordered triple survived the requested CAL window."""


def select_layers(args, method):
    # Only legacy PLOT runs used intersections and a CAL window across seeds.
    frozen = False
    if method == "dbm" and (args.dbm_top_k is not None or args.dbm_targets) and len(args.seeds) > 1:
        return [select_layers(argparse.Namespace(**dict(vars(args), seeds=[seed])), method)
                for seed in args.seeds]
    if method == "plot":
        manifests = [read_json(run_dir(args, method, seed) / "run_manifest.json") for seed in args.seeds]
        modes = {(m.get("version", 1), frozen_plot(m)) for m in manifests}
        if len(modes) != 1:
            raise ValueError("Cannot mix different PLOT selection protocols")
        version, frozen = modes.pop()
        if version >= 2 and len(args.seeds) > 1:
            return [select_layers(argparse.Namespace(**dict(vars(args), seeds=[seed])), method)
                    for seed in args.seeds]
    reference, scores, hashes = None, {}, {}
    for seed in args.seeds:
        root = run_dir(args, method, seed)
        manifest = read_json(root / "run_manifest.json")
        if method == "dbm" and (manifest["params"].get("dbm_top_k") != args.dbm_top_k or
                                manifest["params"].get("dbm_target") != getattr(args, "dbm_target", None)):
            raise ValueError(f"DBM budget mismatch in {root}")
        if (manifest["method"], manifest["seed"], manifest["feature_basis"], manifest["pca_rank"]) != (
                method, seed, args.feature_basis, args.pca_rank):
            raise ValueError(f"Unexpected method, seed or basis in {root}")
        settings = {k: v for k, v in manifest.items() if k not in ("seed", "sampled_sha256")}
        if reference is not None and settings != reference:
            raise ValueError("Cannot pool mismatched training settings across seeds")
        reference = settings
        shortlisted = shortlist_for(root, manifest)
        expected = {(v, l) for v in VARIABLES for l in shortlisted[v]}
        summary = root / "summary.csv"
        hashes[str(seed)] = hashlib.sha256(summary.read_bytes()).hexdigest()
        with summary.open() as f:
            for row in csv.DictReader(f):
                key = row["variable"], int(row["layer"])
                score = float(row["cal_iia"])
                if args.dbm_top_k is not None and int(row["width"]) != args.dbm_top_k:
                    raise ValueError(f"Incorrect Top-k width for {key} in {root}")
                if args.dbm_targets and (int(row["target_width"]) != args.dbm_target
                                         or not 0 < float(row["dbm_lambda"]) < math.inf):
                    raise ValueError(f"Invalid sparse DBM selection for {key} in {root}")
                if int(row["seed"]) != seed or key not in expected or not 0 <= score <= 1:
                    raise ValueError(f"Invalid or duplicate CAL result {row} in {root}")
                for path in handle_paths(root, *key):
                    if not path.is_file():
                        raise FileNotFoundError(path)
                expected.remove(key)
                scores.setdefault(key, []).append(score)
        if expected:
            raise ValueError(f"Incomplete CAL sweep in {root}: missing {sorted(expected)}")
    rows = [dict(variable=v, layer=l, cal_iia=mean(values), n_seeds=len(values))
            for (v, l), values in sorted(scores.items()) if len(values) == len(args.seeds)]
    selected = {}
    for v in VARIABLES:
        per_layer = {r["layer"]: r["cal_iia"] for r in rows if r["variable"] == v}
        if not per_layer:
            raise ValueError(f"No shared {v} layers across seeds. Inspect UOT shortlists.")
        if frozen:
            if len(per_layer) != 1:
                raise ValueError(f"Expected one frozen layer for {v}")
            selected[v] = list(per_layer)
            continue
        cutoff = max(per_layer.values()) - args.threshold_pct / 100
        selected[v] = [l for l, score in per_layer.items() if score >= cutoff - 1e-12]
    triples = [dict(AT_layer=at, AP_layer=ap, C_layer=c) for at, ap, c in
               itertools.product(selected["AT"], selected["AP"], selected["C"]) if c < ap < at]
    if not triples:
        if frozen:
            raise ValueError(f"Frozen PLOT layers {selected} do not satisfy C < AP < AT. "
                             "IF evaluation requires this order. No layers were reselected.")
        raise NoOrderedGrid(f"No C < AP < AT configurations within {args.threshold_pct} pp: {selected}")
    choice = dict(method=method, feature_basis=args.feature_basis, seeds=args.seeds, layers=selected,
                  threshold_pct=None if frozen else args.threshold_pct, configs=triples, summary_sha256=hashes)
    if args.dbm_top_k is not None:
        choice["dbm_top_k"] = args.dbm_top_k
    if args.dbm_targets:
        choice["dbm_target"] = args.dbm_target
    for seed in args.seeds:
        root = run_dir(args, method, seed)
        write_csv(root / "cal_mean.csv", rows)
        write_csv(root / f"selected_layers_{method}.csv", triples)
        write_json(root / f"selected_layers_{method}.json", choice)
    print(f"[{method}] {selected}, {len(triples)} configurations", flush=True)
    return choice


def evaluate(model, tokenizer, args, method, seed):
    from mcqa_eval_all_settings import evaluate_masks
    from mcqa_train_gradual_efficient_v2 import dataset_stamp
    root = run_dir(args, method, seed)
    choice = read_json(root / f"selected_layers_{method}.json")
    manifest = read_json(root / "run_manifest.json")
    if (choice["method"] != method or seed not in choice["seeds"]
            or manifest["params"].get("dbm_top_k") != args.dbm_top_k
            or choice.get("dbm_top_k") != args.dbm_top_k
            or manifest["params"].get("dbm_target") != getattr(args, "dbm_target", None)
            or choice.get("dbm_target") != getattr(args, "dbm_target", None)
            or manifest["model"] != model.config._name_or_path or manifest["seed"] != seed
            or manifest["feature_basis"] != args.feature_basis or manifest["pca_rank"] != args.pca_rank
            or manifest["output_space"] != args.output_space or manifest["data"] != dataset_stamp(args.data_path)
            or choice["summary_sha256"][str(seed)] != hashlib.sha256((root / "summary.csv").read_bytes()).hexdigest()):
        raise ValueError(f"Stale selection or evaluation settings mismatch for {root}")
    configs = [(r["AT_layer"], r["AP_layer"], r["C_layer"]) for r in choice["configs"]]
    options = argparse.Namespace(**vars(args), seed=seed)
    evaluate_masks(model, tokenizer, root, method, configs, options)


def load_model(args):
    from mcqa_neural_net import load_gemma_model
    return load_gemma_model(args.device)


def run_stages(args, model, tokenizer):
    if args.stage in ("train", "all"):
        from mcqa_gradual_das import set_seed
        from mcqa_mask_training import controlled_banks
        for seed in args.seeds:
            set_seed(seed)
            banks, shared = controlled_banks(model, tokenizer, args, seed)
            for method in args.methods:
                train_run(model, tokenizer, method_args(args, method), method, seed, banks, shared)
            del banks, shared
    if args.stage in ("select", "all"):
        for method in args.methods:
            select_layers(method_args(args, method), method)
    if args.stage in ("eval", "all"):
        for seed in args.seeds:
            for method in args.methods:
                evaluate(model, tokenizer, method_args(args, method), method, seed)


def main(argv=None):
    args = parse_args(argv)
    model = tokenizer = None
    if args.stage != "select":
        model, tokenizer = load_model(args)
        model.eval().requires_grad_(False)
    if args.dbm_top_k is None and not args.dbm_targets:
        return run_stages(args, model, tokenizer)
    failures = []
    for seed in args.seeds:
        for target in args.dbm_targets or [None]:
            single = argparse.Namespace(**dict(vars(args), seeds=[seed]))
            if target is not None:
                single.dbm_target = target
                single.result_root = args.result_root / f"target{target}"
                relative = run_dir(args, "dbm", seed).relative_to(args.result_root)
                single.sweep_dir = args.result_root / "sweep" / relative
            print(f"[DBM seed {seed}] {single.feature_basis} {single.result_root}", flush=True)
            try:
                run_stages(single, model, tokenizer)
            except NoOrderedGrid as exc:
                failures.append(f"{single.result_root} seed={seed}: {exc}")
                print(failures[-1], flush=True)
    if failures:
        raise NoOrderedGrid("\n".join(failures))


if __name__ == "__main__":
    main()
