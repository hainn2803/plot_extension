#!/usr/bin/env python3
"""Re-evaluate MCQA restoration only, using saved SDAS or GDAS handles."""

import argparse
from collections import Counter
import csv
from functools import lru_cache
import hashlib
import json
import os
import random
from pathlib import Path
from statistics import mean, stdev

DIMS = (32, 64, 128, 256)
METHODS = {"SDAS": None, "GDAS-R": "020202", "GDAS-O": "222200"}
GRID = tuple((0, ap, at) for at in (23, 24, 25) for ap in range(5, 16))
PATHS = (("C", "AP"), ("C", "AT"), ("AP", "AT"))
REGIMES = {"controlled": ("controlled",), "sensitive": ("controlled", "extra"),
           "invariance": ("invariance",)}
FAMILIES = ("controlled", "extra", "invariance")
VERSION = "mcqa_restore_successful_change_v1"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def regime_rows(families):
    """Sensitive pools the two strata's raw successes and eligible counts."""
    for regime, names in REGIMES.items():
        for src, via in PATHS:
            groups = [families[name][src] for name in names]
            n = sum(len(group["eligible_indices"]) for group in groups)
            k = sum(group["n_restored"][via] for group in groups)
            yield dict(regime=regime, intervention=src, mediator=via,
                       denominator="all" if regime == "invariance" else "successful_change",
                       n_total=sum(group["n_total"] for group in groups),
                       n_eligible=n, n_restored=k, restore_pct=100 * k / n if n else None)


def summarize(rows):
    """Weight layer triples equally, with a separate valid count for each path."""
    groups = {}
    for row in rows:
        key = (row["regime"], row["intervention"], row["mediator"])
        groups.setdefault(key, []).append(row)
    for group in groups.values():
        fields = ("dim", "seed", "method", "regime", "intervention", "mediator", "denominator")
        result = {field: group[0][field] for field in fields}
        values = [r["restore_pct"] for r in group if r["restore_pct"] is not None]
        for field in ("n_total", "n_eligible", "n_restored"):
            result[field] = sum(r[field] for r in group)
        yield dict(result, configs=len(group), valid_configs=len(values),
                   mean_pct=mean(values) if values else None,
                   sd_pp=stdev(values) if len(values) > 1 else None)


def make_evaluator(model, tokenizer, banks, batch_size):
    """Cache clean states and direct predictions, never patched mediator states."""
    import torch
    import mcqa_train_grid_gradual_das as das

    device = next(model.parameters()).device
    restore = {("C", "AP"): das.run_c_with_ap_restoration,
               ("C", "AT"): das.run_c_with_at_restoration,
               ("AP", "AT"): das.run_ap_with_at_restoration}
    direct = {}

    @lru_cache(maxsize=None)
    def states(family, src, side, layer, tokens):
        bank = banks[family][src]
        pos = list(tokens) if isinstance(tokens, tuple) else tokens
        return das.collect_states(model, bank[side + "_input_ids"], bank[side + "_attention_mask"],
                                  bank[side + "_position_by_id"], layer, pos, batch_size)

    @lru_cache(maxsize=None)
    def clean_correct(family, src):
        bank = banks[family][src]
        result = []
        for start in range(0, len(bank["base_input_ids"]), batch_size):
            batch = slice(start, start + batch_size)
            ids = bank["base_input_ids"][batch].to(device)
            mask = bank["base_attention_mask"][batch].to(device)
            output = model.model(input_ids=ids, attention_mask=mask,
                                 position_ids=(mask.long().cumsum(-1) - 1).clamp(min=0),
                                 use_cache=False, return_dict=True)
            logits = das.answer_logits(model, output, mask, None)
            result.append(das.output_correct(logits, bank["base_answer_label_ids"][batch],
                                             tokenizer, "full"))
        return torch.cat(result)

    def evaluate_source(family, src, handles):
        bank = banks[family][src]
        base = bank["base_answer_label_ids"]
        target = bank["intervention_targets"][f"Y_after_{src}_intervene"]
        q, layer, pos, identity = handles[src]
        donor = states(family, src, "source", layer, tuple(pos) if isinstance(pos, list) else pos)
        row = dict(n_total=len(base), n_restored={}, restored_correct={})
        if family == "invariance":
            if not torch.equal(target, base):
                raise ValueError("Invariance targets must equal the base answers")
            idx = torch.arange(len(base))
        else:
            # A successful change requires the actual clean output to be right,
            # then a different output matching the abstract counterfactual.
            key = family, src, identity
            if key not in direct:
                logits = das.run_das_intervention_generic(
                    model, bank, donor, q, layer, None, pos, batch_size, False)
                direct[key] = das.output_correct(logits, target, tokenizer, "full")
                del logits
            clean, patched = clean_correct(family, src), direct[key]
            idx = (clean & (base != target) & patched).nonzero(as_tuple=True)[0]
            row.update(clean_correct=clean.tolist(), patched_correct=patched.tolist())

        # Both C paths use these exact rows. Restore each B in a separate
        # forward pass while retaining the source intervention at A.
        row["eligible_indices"] = idx.tolist()
        sub = das.subset_base_bank(bank, idx)
        for a, b in PATHS:
            if a != src:
                continue
            ok = []
            if len(idx):
                qb, lb, pb, _ = handles[b]
                original = states(family, src, "base", lb, tuple(pb) if isinstance(pb, list) else pb)
                logits = restore[a, b](model, sub, donor[idx], original[idx],
                                       q, layer, pos, qb, lb, pb, None, batch_size)
                ok = das.output_correct(logits, base[idx], tokenizer, "full").tolist()
                del logits
            row["restored_correct"][b] = ok
            row["n_restored"][b] = sum(ok)
        return row

    @torch.no_grad()
    def evaluate(handles):
        return {f: {src: evaluate_source(f, src, handles) for src in ("C", "AP")}
                for f in FAMILIES}

    return evaluate


def method_root(args, dim, method):
    code = METHODS[method]
    suffix = "_ep20" if args.gdas_ap_epochs == 20 else ""
    root = args.root / f"seed{args.seed}" / f"dim{dim}"
    path = root / (f"GDAS_{code}{suffix}" if code else "SDAS")
    # The original 128-d runs predate the shared dimension sweep. Never
    # substitute an AP10 checkpoint when a GDAS AP20 run was requested.
    if dim == 128 and (not code or not suffix) and not (path / "trained_handles").exists():
        prefix = f"gradual_{code}_selected_layers" if code else "standard_all_layers"
        legacy = args.root.parent / f"results_{prefix}_controlled_seed{args.seed}_no_distractor"
        if (legacy / "trained_handles").is_dir():
            return legacy
    return path


def checkpoint_plan(root, method):
    plan = {}
    for c, ap, at in GRID:
        names = {"C": f"C_L{c}", "AP": f"AP_L{ap}", "AT": f"AT_L{at}"}
        if method != "SDAS":
            names["AP"] = f"AT_L{at}__AP_L{ap}"
            names["C"] = f"AT_L{at}__AP_L{ap}__C_L{c}"
        files = {v: root / "trained_handles" / name / f"das_{v.lower()}.pt"
                 for v, name in names.items()}
        for path in files.values():
            if not path.is_file():
                raise FileNotFoundError(path)
        plan[c, ap, at] = files
    return plan


def load_checkpoints(args, plan):
    """Validate each distinct DAS basis once on CPU before loading Gemma."""
    import torch
    code = METHODS[args.method]
    positions = {"C": "color", "AP": [f"color_{i}" for i in range(4)], "AT": "last_token"}
    handles = {}
    metadata = {}
    observed_epochs = set()
    for triple, files in plan.items():
        layers = dict(zip(("C", "AP", "AT"), triple))
        for var in ("AT", "AP", "C"):
            path = files[var]
            if path in handles:
                continue
            info = torch.load(path, map_location="cpu", weights_only=False)
            hp = info.get("hyperparameters", {})
            q = info["basis"].detach().cpu().contiguous()
            sha = hashlib.sha256(q.numpy().tobytes()).hexdigest()
            pos, layer = positions[var], layers[var]
            if (info["variable"] != var or info["layer"] != layer or info["token_position"] != pos
                    or q.ndim != 2 or q.shape[1] != args.dim or info.get("subspace_dim", args.dim) != args.dim
                    or info.get("seed", hp.get("seed")) != args.seed
                    or info.get("basis_sha256", sha) != sha):
                raise ValueError(f"Wrong variable, layer, position, seed, dimension or checksum: {path}")
            if "training_signature" in info and info["training_signature"] != digest(hp):
                raise ValueError(f"Wrong training signature: {path}")
            epochs = {"AT": 10, "AP": args.gdas_ap_epochs if code else 10, "C": 20}[var]
            if var not in observed_epochs:
                observed_epochs.add(var)
                actual = hp.get("epochs", info.get("epochs", "unknown"))
                print(f"[checkpoint] {var} saved training budget={actual} epochs ({path})", flush=True)
            expected = dict(seed=args.seed, dim=args.dim, epochs=epochs, output_space="full",
                            train_pair_types=[f"{var}_only"], cal_pair_types=[f"{var}_only"])
            if code and var == "AP":
                expected.update(lambda_med=int(code[0]), lambda_readout=int(code[1]), at_layer=layers["AT"])
            if code and var == "C":
                expected.update(lambda_ap_med=int(code[2]), lambda_ap_readout=int(code[3]),
                                lambda_at_med=int(code[4]), lambda_at_readout=int(code[5]),
                                at_layer=layers["AT"], ap_layer=layers["AP"])
            for field, value in expected.items():
                if hp.get(field, info.get(field, value)) != value:
                    actual = hp.get(field, info.get(field))
                    raise ValueError(f"Unexpected {field}={actual!r} in {path}, expected {value}")
            for parent, number in info.get("conditioning", {}).items():
                if number is not None and number != layers[parent]:
                    raise ValueError(f"Wrong {parent} conditioning: {path}")
            for parent, dep in hp.get("dependencies", {}).items():
                if dep["handle"] != metadata[files[parent]]:
                    raise ValueError(f"Different {parent} dependency: {path}")
            metadata[path] = dict(basis_sha256=sha, training_signature=info.get("training_signature"))
            # Include layer and token positions even for identical basis tensors.
            handles[path] = (q.float(), layer, pos, digest([var, layer, pos, sha]))
    return handles


def read_donors(path, seed):
    """Check the full archived bank before projecting to the two donor types."""
    payload = json.loads(path.read_text())
    banks = payload["banks"]
    if payload["seed"] != seed or payload["pair_sha256"] != digest(banks):
        raise ValueError(f"Wrong seed or TEST bank checksum: {path}")
    pairs = {f: {v: banks[f][v] for v in ("C", "AP")} for f in FAMILIES}
    validate_pairs(pairs)
    return payload["pair_sha256"], digest(pairs), pairs


def saved_pairs(args, dim):
    """Resolve one seed-wide bank independently of which dimension starts first."""
    parent = args.root / f"seed{args.seed}"
    if args.test_pairs:
        full, donors, pairs = read_donors(args.test_pairs, args.seed)
        print(f"[TEST] Explicit {args.test_pairs} full={full[:12]} C/AP={donors[:12]}", flush=True)
        return pairs

    identity = parent / "shared_evaluation_identity_full_recipient_v2.json"
    expected = None
    if identity.is_file():
        meta = json.loads(identity.read_text())
        if meta.get("seed", args.seed) != args.seed:
            raise ValueError(f"Wrong seed in {identity}")
        expected = meta["pair_sha256"]

    # Pooled evaluation writes a dimension's bank before comparing it to the
    # shared identity. A locally valid file can therefore be from another run.
    candidates = []
    errors = []
    for d in DIMS:
        path = parent / f"dim{d}" / "evaluation_banks_full_recipient_v2" / "evaluation_pairs.json"
        if not path.is_file():
            continue
        try:
            full, donors, pairs = read_donors(path, args.seed)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(f"{path}: {exc}")
            continue
        candidates.append((path, full, donors, pairs))
        print(f"[TEST] dim{d} full={full[:12]} C/AP={donors[:12]}", flush=True)
    for error in errors:
        print(f"[TEST] Invalid bank skipped: {error}", flush=True)
    if not candidates:
        if errors:
            raise ValueError("No valid saved TEST bank. " + " | ".join(errors))
        if not args.data_path.exists():
            raise FileNotFoundError(f"No evaluation_pairs.json or TEST dataset at {args.data_path}")
        return None

    selected = next((item for item in candidates if item[1] == expected), None)
    if selected is None:
        # AT-only donors are never used by C->AP, C->AT or AP->AT. Compare
        # the actual ordered C/AP rows, not the old full-evaluation hash.
        counts = Counter(item[2] for item in candidates)
        donors, support = counts.most_common(1)[0]
        if len(counts) > 1:
            # Only resolve a disagreement automatically when at least three
            # of the four sweep dimensions have identical ordered donors.
            if support < 3:
                raise ValueError(
                    f"Conflicting C/AP TEST pairs and no full match for {expected} in {parent}. "
                    "Set MCQA_RESTORE_TEST_PAIRS to one verified evaluation_pairs.json "
                    "for the entire sweep, then repeat --check-all.")
            print(f"[TEST] No shared full match. Using identical C/AP donors from "
                  f"{support}/{len(DIMS)} dimensions for ALL jobs. "
                  "Set MCQA_RESTORE_TEST_PAIRS to override.", flush=True)
        elif expected:
            print(f"[TEST] No file matches {identity} ({expected[:12]}). "
                  "Using the only distinct verified C/AP bank.", flush=True)
        selected = next(item for item in candidates if item[2] == donors)
    path, full, donors, pairs = selected
    print(f"[TEST] Seed {args.seed} using {path} full={full[:12]} C/AP={donors[:12]}", flush=True)
    return pairs


def validate_pairs(pairs, size=300):
    for family in FAMILIES:
        for var in ("C", "AP"):
            rows = pairs[family][var]
            kind = {"controlled": f"{var}_only", "extra": "C_AP_AT",
                    "invariance": f"{var}_invariance"}[family]
            if len(rows) != size:
                raise ValueError(f"Expected {size} TEST pairs in {family}/{var}")
            for p in rows:
                if p["split"] != "test" or p["pair_type"] != kind or p["base_Y"] != p["base_AT"]:
                    raise ValueError(f"Wrong TEST stratum or base label for {family}/{var}")
                if family == "invariance":
                    field = "color" if var == "C" else "AP"
                    if p["base_" + field] != p["source_" + field] or p["target_Y"] != p["base_Y"]:
                        raise ValueError(f"Invalid invariance pair for {var}")
                elif p[f"Y_after_{var}_intervene"] == p["base_Y"]:
                    raise ValueError(f"Nonchanging TEST pair in {family}/{var}")


def test_banks(args, model, tokenizer, saved):
    from mcqa_eval_all_settings import standard, invariance, load_generated_dataset
    if saved is not None:
        def rebuild(family, rows):
            if family == "invariance":
                return invariance.create_invariance_bank(rows, tokenizer)
            # create_bank always shuffles. Invert that permutation so row i
            # remains donor i, without editing the hashed training data loader.
            order = list(range(len(rows)))
            random.Random(0).shuffle(order)
            inputs = [None] * len(rows)
            for index, row in zip(order, rows):
                inputs[index] = row
            return standard.create_bank(inputs, tokenizer, seed=0)

        return {f: {v: rebuild(f, rows) for v, rows in group.items()} for f, group in saved.items()}

    print("[TEST] Building held-out banks from the original MCQA sampler", flush=True)
    dataset = load_generated_dataset(str(args.data_path))
    inv_args = argparse.Namespace(seed=args.seed, eval_size=300, batch_size=32)
    sets, _ = invariance.load_pair_sets(model, tokenizer, dataset, inv_args, args.out / "invariance_cache")
    banks = {f: {} for f in FAMILIES}
    if not standard.EVAL_CHANGING_ONLY:
        raise ValueError("MCQA restoration requires the changing-only TEST sampler")
    for var in ("C", "AP"):
        for family, kind in (("controlled", f"{var}_only"), ("extra", "C_AP_AT")):
            banks[family][var] = standard.build_eval_bank(
                model, tokenizer, dataset["test"], var, [kind], 300, 32, args.seed)
        banks["invariance"][var] = invariance.create_invariance_bank(sets[var], tokenizer)
    return banks


def output_root(ap_epochs):
    return Path("results_mcqa_restore" if ap_epochs == 20 else "results_mcqa_restore_ap10")


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=METHODS)
    p.add_argument("--dim", type=int, choices=DIMS, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--root", type=Path, default="results_dim_ablation_shared_banks")
    p.add_argument("--gdas-ap-epochs", type=int, choices=(10, 20), default=os.getenv("GDAS_AP_EPOCHS", "10"),
                   help="Use unsuffixed GDAS checkpoints by default. Select 20 only for _ep20 runs.")
    p.add_argument("--data-path", type=Path, default="randomized_copycolors_include_ap_at_no_distractor")
    p.add_argument("--test-pairs", type=Path, default=os.getenv("MCQA_RESTORE_TEST_PAIRS") or None,
                   help="Pin a pooled evaluation_pairs.json for the sweep (MCQA_RESTORE_TEST_PAIRS)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--force", action="store_true", help="Recompute this job's restoration results")
    p.add_argument("--check", action="store_true", help="Verify checkpoint metadata on CPU")
    p.add_argument("--check-all", action="store_true", help="Locate the full sweep without loading Torch")
    args = p.parse_args(argv)
    if args.seed < 0 or args.batch_size < 1 or args.gdas_ap_epochs not in (10, 20):
        p.error("Expected seed >= 0, batch size > 0 and GDAS_AP_EPOCHS=10 or 20")
    if not args.check_all and not args.method:
        p.error("--method is required unless using --check-all")
    if args.output_dir is None:
        args.output_dir = output_root(args.gdas_ap_epochs)
    if args.method:
        args.out = args.output_dir / f"d{args.dim}" / f"seed_{args.seed}" / args.method
    return args


def check_all(args):
    errors = []
    for dim in DIMS:
        for method in METHODS:
            root = method_root(args, dim, method)
            try:
                plan = checkpoint_plan(root, method)
                print(f"[{len(plan)}/{len(GRID)}] d={dim} {method} {root.resolve()}/trained_handles")
            except FileNotFoundError as exc:
                errors.append(f"[missing] d={dim} {method} {exc}")
    try:
        pairs = saved_pairs(args, args.dim)
        if pairs is None:
            print(f"[TEST] Will build banks from {args.data_path}")
        else:
            fingerprint = digest(pairs)
            for dim in DIMS:
                for method in METHODS:
                    previous = args.output_dir / f"d{dim}" / f"seed_{args.seed}" / method / "settings.json"
                    if previous.is_file() and json.loads(previous.read_text())["test_pairs_sha256"] != fingerprint:
                        errors.append(f"Different C/AP TEST donors in existing run {previous}")
    except (OSError, KeyError, ValueError, TypeError) as exc:
        errors.append(f"[TEST] {exc}")
    if errors:
        if args.gdas_ap_epochs == 20 and any(e.startswith("[missing]") for e in errors):
            errors.append("For older AP10/C20 runs, use GDAS_AP_EPOCHS=10 for both check and submit.")
        raise SystemExit("\n".join(errors))


def main(argv=None, *, loaded=None):
    args = parse_args(argv)
    if args.check_all:
        return check_all(args)
    root = method_root(args, args.dim, args.method)
    plan = checkpoint_plan(root, args.method)
    print(f"[restore] {args.method} d={args.dim} seed={args.seed} {root.resolve()}", flush=True)
    saved = saved_pairs(args, args.dim)
    handles = load_checkpoints(args, plan)
    if args.check:
        print(f"Verified {len(handles)} checkpoints for {len(plan)} layer triples.")
        return

    from mcqa_eval_all_settings import load_gemma_model, write_json
    model, tokenizer = loaded if loaded is not None else load_gemma_model()
    model.eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    banks = test_banks(args, model, tokenizer, saved)
    pairs = {f: {v: bank["pairs"] for v, bank in group.items()} for f, group in banks.items()}
    validate_pairs(pairs)
    if saved is not None and pairs != saved:
        raise ValueError("Rebuilt banks changed the saved TEST pair order")
    settings = dict(version=VERSION, dim=args.dim, seed=args.seed, method=args.method,
                    training_root=str(root.resolve()), gdas_ap_epochs=args.gdas_ap_epochs,
                    model=str(model.config._name_or_path), revision=getattr(model.config, "_commit_hash", None),
                    tokenizer=tokenizer.name_or_path, output_space="full", batch_size=args.batch_size,
                    test_pairs_sha256=digest(pairs), layers=[list(t) for t in GRID])
    settings["at_handles"] = {str(at): handles[files["AT"]][-1] for (_, _, at), files in plan.items()}
    manifest = args.out / "settings.json"
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        raise ValueError(f"Different settings at {args.out}. Use a separate --output-dir.")
    write_json(manifest, settings)
    write_json(args.out / "test_pairs.json", pairs)
    evaluate = make_evaluator(model, tokenizer, banks, args.batch_size)
    device = next(model.parameters()).device
    rows = []
    for i, ((c, ap, at), files) in enumerate(plan.items(), 1):
        identity = dict(dim=args.dim, seed=args.seed, method=args.method,
                        C_layer=c, AP_layer=ap, AT_layer=at)
        signature = dict(**identity, settings=digest(settings),
                         handles={v: handles[p][-1] for v, p in files.items()})
        path = args.out / f"AT_L{at}__AP_L{ap}__C_L{c}.json"
        cached = path.exists() and not args.force
        if cached:
            result = json.loads(path.read_text())
            if result["signature"] != signature:
                raise ValueError(f"Changed checkpoint at {path}. Use --force to recompute.")
        else:
            selected = {}
            for v, p in files.items():
                q, layer, pos, key = handles[p]
                selected[v] = (q.to(device), layer, pos, key)
            result = dict(signature=signature, families=evaluate(selected))
            write_json(path, result)
        scores = list(regime_rows(result["families"]))
        rows.extend(dict(**identity, **score) for score in scores)
        print(f"[{i}/{len(plan)}] {args.method} {path.stem}" + (" (cached)" if cached else ""), flush=True)
    write_csv(args.out / "per_config.csv", rows)
    write_csv(args.out / "summary.csv", list(summarize(rows)))
    print(f"[saved] {args.out}/summary.csv")


if __name__ == "__main__":
    main()
