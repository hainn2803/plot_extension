#!/usr/bin/env python3
"""Evaluate SDAS and GDAS together: 300 controlled + 300 extra + 300 invariant.

The sensitive result is the pooled accuracy on controlled and C_AP_AT pairs.
No controlled IF metric is recomputed for the sensitive result.
Recipient transfer is evaluated on each donor bank, including invariance,
with same and different recipient mediator values. Sensitive pools controlled
and extra results. All banks are independent of method and dimension.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import random
import fcntl
from pathlib import Path

import torch

import mcqa_eval_selected_layers as standard
import mcqa_eval_gradual_completed_recipient as recipient
import mcqa_eval_invariance_random as invariance
from mcqa_neural_net import load_gemma_model
from mcqa_load_randomized_ap_at_c import load_generated_dataset
from mcqa_train_grid_gradual_das import (
    eval_at, eval_ap, eval_c, load_ckpt, load_readout,
    clean_readout_accuracy, color_targets,
)

VARS = ("AT", "AP", "C")
VERSION = "pooled_eval_v2_full_recipient"
FOLDERS = {"controlled": "eval_configs_controlled_full_recipient_v2",
           "sensitive": "eval_configs_sensitive_full_recipient_v2",
           "invariance": "eval_invariance_full_recipient_v2"}



REQUIRED = {
    "AT": {"Y_after_AT", "AT_after_AT", "Joint_AT_Y_after_AT"},
    "AP": {"Y_after_AP", "AP_after_AP", "AT_after_AP", "Joint_AP_AT_Y_after_AP", "Y_via_AT_replay", "Y_restored_via_AT"},
    "C": {"Y_after_C", "C_after_C", "AP_after_C", "AT_after_C", "Joint_C_AP_AT_Y_after_C", "Y_via_AP_replay", "Y_restored_via_AP", "Y_via_AT_replay", "Y_restored_via_AT"},
}
SPECS = (("AP_only", "AP", "AT", 4102), ("C_only", "C", "AP", 4202), ("C_only", "C", "AT", 4302))
CONDITIONS = ("different", "same")


def check_recipient_metrics(metrics, n):
    for family, var, mediator, _ in SPECS:
        components = ["AT", "Y"] if mediator == "AT" else ["AP", "AT", "Y"]
        joint = "Joint_" + "_".join(components)
        for condition in CONDITIONS:
            suffix = f"_after_{mediator}_replay_recipient_{condition}"
            values = metrics[family]
            for component in components + [joint]:
                key = component + suffix
                value = float(values[key])
                if not math.isfinite(value) or not 0 <= value <= 1 or abs(value*n - round(value*n)) > 1e-3:
                    raise ValueError(f"Invalid recipient accuracy {family}/{key}: {value}")
                values[key] = round(value*n)/n
            if any(values[joint+suffix] > values[c+suffix]+1e-9 for c in components):
                raise ValueError(f"Recipient joint exceeds component: {family}/{mediator}/{condition}")
    return metrics


def schedules_for(banks, setting, seed, controlled_pool):
    # Preserve the legacy controlled-different schedule exactly. For extra donors
    # use the same factual controlled pool; for invariance, reproduce the legacy
    # invariance pool order and source question identity.
    if setting == "invariance":
        by_prompt = {}
        for var in ("C", "AP", "AT"):
            for pair in banks[var]["pairs"]:
                for side in ("base", "source"):
                    state = {"prompt": pair[f"{side}_prompt"], "choices": pair[f"{side}_choices"],
                             "color": pair[f"{side}_color"], "AP": int(pair[f"{side}_AP"]),
                             "AT": str(pair[f"{side}_AT"]),
                             "question": pair["question"] if side == "base" else pair["source_question"]}
                    old = by_prompt.setdefault(state["prompt"], state)
                    if old != state:
                        raise ValueError("Inconsistent factual recipient state")
        pool = list(by_prompt.values())
    else:
        pool = controlled_pool
    schedules = {}
    for family, var, mediator, offset in SPECS:
        donors = banks[var]["pairs"]
        for condition in CONDITIONS:
            rng = random.Random(seed + offset + (10000 if condition == "same" else 0))
            schedule = []
            for donor in donors:
                if setting == "invariance":
                    raw = donor[f"base_{mediator}"]
                else:
                    raw = donor[f"{mediator}_after_{var}_intervene"]
                target = int(raw) if mediator == "AP" else str(raw)
                excluded = {donor["question"], donor.get("source_question", donor["question"])}
                eligible = []
                for candidate in pool:
                    if candidate["question"] in excluded:
                        continue
                    if (candidate[mediator] == target) != (condition == "same"):
                        continue
                    labels = candidate["choices"]["label"]
                    if mediator == "AP" and not 0 <= target < len(labels):
                        continue
                    if mediator == "AT" and target not in labels:
                        continue
                    eligible.append(candidate)
                if not eligible:
                    raise RuntimeError(f"No eligible {setting}/{family}/{mediator}/{condition} recipient for {target}")
                chosen = rng.choice(eligible)
                assert (chosen[mediator] == target) == (condition == "same")
                schedule.append({"recipient": chosen, "mediator_target": target})
            schedules[(family, mediator, condition)] = schedule
    return schedules


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with tmp.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def checked_metrics(metrics, variable, n):
    missing = REQUIRED[variable] - metrics.keys()
    if missing:
        raise ValueError(f"Missing {variable} metrics: {sorted(missing)}")
    # Every IF metric in the existing evaluators is a mean of n booleans.
    out = {}
    for key, value in metrics.items():
        value = float(value)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Invalid {variable}/{key}: {value}")
        count = round(value * n)
        if abs(value * n - count) > 1e-3:
            raise ValueError(f"{variable}/{key}: not an accuracy over {n} examples: {value}")
        out[key] = count / n
    joint = out[f"Joint_{'AT_Y' if variable == 'AT' else 'AP_AT_Y' if variable == 'AP' else 'C_AP_AT_Y'}_after_{variable}"]
    for key, value in out.items():
        if key.endswith(f"_after_{variable}") and not key.startswith("Joint_"):
            if joint > value + 1e-9:
                raise ValueError(f"{variable}: joint {joint} > {key} {value}")
    return out


def pool(a, b, na, nb):
    if a.keys() != b.keys():
        raise ValueError("Different metric keys in controlled and extra-sensitive banks")
    return {key: (a[key] * na + b[key] * nb) / (na + nb) for key in a}


def make_banks(model, tokenizer, dataset, args):
    standard.EVAL_CHANGING_ONLY = True
    controlled = {}
    extra = {}
    for var in VARS:
        controlled[var] = standard.build_eval_bank(
            model, tokenizer, dataset["test"], var, [f"{var}_only"],
            args.controlled_size, args.batch_size, args.seed,
        )
        extra[var] = standard.build_eval_bank(
            model, tokenizer, dataset["test"], var, ["C_AP_AT"],
            args.extra_size, args.batch_size, args.seed,
        )
    inv_args = argparse.Namespace(seed=args.seed, eval_size=args.invariance_size,
                                  batch_size=args.batch_size)
    sets, _ = invariance.load_pair_sets(model, tokenizer, dataset, inv_args, args.bank_dir)
    invariant = {var: invariance.create_invariance_bank(sets[var], tokenizer) for var in VARS}
    banks = {"controlled": controlled, "extra": extra, "invariance": invariant}
    sizes = {"controlled": args.controlled_size, "extra": args.extra_size,
             "invariance": args.invariance_size}
    for setting, bank_set in banks.items():
        for var, bank in bank_set.items():
            if len(bank["pairs"]) != sizes[setting]:
                raise ValueError(f"Wrong bank size: {setting}/{var}")
            if setting != "invariance":
                for pair in bank["pairs"]:
                    if pair[standard.TARGET_BY_VARIABLE[var]] == pair["base_Y"]:
                        raise ValueError(f"Nonchanging donor in {setting}/{var}")
    controlled_pool = recipient.build_recipient_pool(controlled)
    schedules = {setting: schedules_for(bank_set, setting, args.seed, controlled_pool)
                 for setting, bank_set in banks.items()}
    recipient_banks = {setting: recipient.prepare_recipient_banks(tokenizer, schedule)
                       for setting, schedule in schedules.items()}
    for setting, schedule_set in schedules.items():
        for key, schedule in schedule_set.items():
            if len(schedule) != sizes[setting]:
                raise ValueError(f"Wrong recipient count for {setting}/{key}")
    serialized = {setting: {str(k): v for k, v in schedule.items()}
                  for setting, schedule in schedules.items()}
    pair_fingerprint = digest({s: {v: b["pairs"] for v, b in bs.items()} for s, bs in banks.items()})
    recipient_fingerprint = digest(serialized)
    write_json(args.bank_dir / "evaluation_pairs.json", {
        "seed": args.seed, "sizes": sizes,
        "pair_sha256": pair_fingerprint, "recipient_sha256": recipient_fingerprint,
        "banks": {s: {v: b["pairs"] for v, b in bs.items()} for s, bs in banks.items()},
        "recipient_schedules": serialized,
    })
    return banks, recipient_banks, pair_fingerprint, recipient_fingerprint


def paths_for(root, method, at, ap, c):
    names = {"AT": f"AT_L{at}", "AP": f"AP_L{ap}", "C": f"C_L{c}"}
    if method == "GDAS":
        names["AP"] = f"AT_L{at}__AP_L{ap}"
        names["C"] = f"AT_L{at}__AP_L{ap}__C_L{c}"
    result = {}
    for var, name in names.items():
        folder = root / "trained_handles" / name
        cp = folder / f"das_{var.lower()}.pt"
        ro = folder / f"{var.lower()}_readout_LogisticRegression.pt"
        for path in (cp, ro):
            if not path.is_file():
                raise FileNotFoundError(path)
        result[var] = (cp, ro)
    return result


def file_hash(path, cache):
    if path not in cache:
        cache[path] = recipient.file_sha256(path)
    return cache[path]


def get_handle(paths, layer, var, device, dim, seed):
    cp, ro = paths
    info = torch.load(cp, map_location="cpu", weights_only=False)
    if info.get("variable") != var or int(info["layer"]) != layer:
        raise ValueError(f"Wrong checkpoint variable/layer: {cp}")
    saved_seed = info.get("seed", info.get("hyperparameters", {}).get("seed"))
    if saved_seed != seed or info["basis"].shape[1] != dim:
        raise ValueError(f"Wrong seed/dimension: {cp}")
    basis_hash = hashlib.sha256(info["basis"].detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    if info.get("basis_sha256") and info["basis_sha256"] != basis_hash:
        raise ValueError(f"Wrong basis checksum: {cp}")
    Q, saved_layer, pos = load_ckpt(cp, device)
    W, b, ro_info = load_readout(ro, var, device)
    if saved_layer != layer or W.shape[1] != dim:
        raise ValueError(f"Wrong readout dimension or layer: {ro}")
    if var == "AP" and (not isinstance(pos, list) or len(pos) != 4):
        raise ValueError(f"Expected four-token AP checkpoint: {cp}")
    return (Q, pos, W, b, ro_info), basis_hash


def clean_scores(model, bank, handle, var, layer, args):
    Q, pos, W, b, info = handle
    if var == "AT":
        targets = (bank["base_answer_label_ids"], bank["source_answer_label_ids"])
    elif var == "AP":
        targets = (bank["base_answer_pointer_ids"], bank["source_answer_pointer_ids"])
    else:
        targets = tuple(color_targets(bank, info["color_to_class"], side) for side in ("base", "source"))
    return {f"{var}_{side}": float(clean_readout_accuracy(
        model, bank, Q, layer, pos, W, b, target, args.batch_size, side))
        for side, target in zip(("base", "source"), targets)}


def evaluate_bank(model, tokenizer, bank, handles, var, layers, args):
    at, ap, c = layers
    Q_at, at_pos, W_at, b_at, _ = handles["AT"]
    Q_ap, ap_pos, W_ap, b_ap, _ = handles["AP"]
    if var == "AT":
        return eval_at(model, tokenizer, bank, Q_at, at, at_pos, W_at, b_at,
                       args.batch_size, args.output_space)
    if var == "AP":
        return eval_ap(model, tokenizer, bank, Q_ap, ap, ap_pos, W_ap, b_ap,
                       Q_at, at, at_pos, W_at, b_at, args.batch_size, args.output_space)
    Q_c, c_pos, W_c, b_c, info = handles["C"]
    return eval_c(model, tokenizer, bank, Q_c, c, c_pos, W_c, b_c,
                  info["color_to_class"], Q_ap, ap, ap_pos, W_ap, b_ap,
                  Q_at, at, at_pos, W_at, b_at, args.batch_size, args.output_space)


@torch.no_grad()
def eval_induced_recipients_all(model, tokenizer, banks, recipient_banks, handles,
                            layers, batch_size, output_space, ap_induced_at=None):
    """Three induced mediator transfers, both recipient conditions."""
    at_layer, ap_layer, c_layer = layers
    Q_at, at_pos, W_at, b_at, _ = handles["AT"]
    Q_ap, ap_pos, W_ap, b_ap, _ = handles["AP"]
    Q_c, c_pos, _, _, _ = handles["C"]
    output_ids = recipient.output_label_ids(recipient.answer_label_ids(tokenizer), output_space)

    if ap_induced_at is None:
        source_ap = recipient.collect_states(
            model, banks["AP"]["source_input_ids"],
            banks["AP"]["source_attention_mask"],
            banks["AP"]["source_position_by_id"], ap_layer, ap_pos, batch_size,
        )
        _, ap_induced_at = recipient.run_ap_intervention_and_capture_at(
            model, banks["AP"], source_ap, Q_ap, ap_layer, at_layer,
            output_ids, ap_pos, at_pos, batch_size, False,
        )

    source_c = recipient.collect_states(
        model, banks["C"]["source_input_ids"],
        banks["C"]["source_attention_mask"],
        banks["C"]["source_position_by_id"], c_layer, c_pos, batch_size,
    )
    _, c_induced_ap, c_induced_at = recipient.run_c_intervention_and_capture(
        model, banks["C"], source_c, Q_c, c_layer, ap_layer, at_layer,
        output_ids, c_pos, ap_pos, at_pos, batch_size, False,
    )

    metrics = {"AP_only": {}, "C_only": {}}
    for condition in CONDITIONS:
        ap_at = recipient.eval_at_recipient(
            model, tokenizer, recipient_banks[("AP_only", "AT", condition)],
            ap_induced_at, Q_at, at_layer, at_pos, W_at, b_at,
            batch_size, output_space,
        )
        for key, value in ap_at.items():
            metrics["AP_only"][f"{key}_recipient_{condition}"] = value

        c_ap = recipient.eval_ap_recipient(
            model, tokenizer, recipient_banks[("C_only", "AP", condition)],
            c_induced_ap, Q_ap, ap_layer, ap_pos, W_ap, b_ap,
            Q_at, at_layer, at_pos, W_at, b_at, batch_size, output_space,
        )
        for key, value in c_ap.items():
            metrics["C_only"][f"{key}_recipient_{condition}"] = value

        c_at = recipient.eval_at_recipient(
            model, tokenizer, recipient_banks[("C_only", "AT", condition)],
            c_induced_at, Q_at, at_layer, at_pos, W_at, b_at,
            batch_size, output_space,
        )
        for key, value in c_at.items():
            metrics["C_only"][f"{key}_recipient_{condition}"] = value
    return metrics, ap_induced_at


def read_result(path, signature, force):
    if not path.exists() or force:
        return None
    value = json.loads(path.read_text())
    if value.get("signature") != signature:
        raise RuntimeError(f"Incompatible existing result: {path}. Move old eval folders or pass --force explicitly.")
    return value


def save_summaries(root, records, seed):
    for setting, folder in FOLDERS.items():
        summaries = []
        detailed = []
        for record in records[setting]:
            layers = {k: record[k] for k in ("at_layer", "ap_layer", "c_layer")}
            row = dict(layers)
            if setting == "invariance":
                row.update({"method": "SDAS" if root.name == "SDAS" else "GDAS", "run": str(root), "seed": seed})
            for var in VARS:
                metrics = record[f"{var}_invariance"] if setting == "invariance" else record["metrics"][var]
                for key, value in metrics.items():
                    prefix = f"{var}_invariance" if setting == "invariance" else var
                    row[f"{prefix}_{key}"] = value
                    family = "mediator" if key.startswith("Y_via_") else "restoration" if key.startswith("Y_restored_") else "correctness"
                    dataset = f"{var}_invariance" if setting == "invariance" else ",".join(record["eval_pair_types"][var])
                    detailed.append({**layers, "family": family, "intervention": var,
                                     "dataset": dataset, "metric": key, "value": value})
            for family, metrics in record.get("recipient", {}).items():
                for key, value in metrics.items():
                    row[f"{family}_{key}"] = value
                    detailed.append({**layers, "family": "recipient", "intervention": family.split("_")[0],
                                     "dataset": family, "metric": key, "value": value})
            for key, value in record.get("clean", {}).items():
                row[f"clean_{key}"] = value
            summaries.append(row)
        write_csv(root / folder / "config_summary.csv", summaries)
        write_csv(root / folder / "all_config_metrics.csv", detailed)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True, help="Folder containing SDAS and GDAS_* methods")
    p.add_argument("--data-path", default="randomized_copycolors_include_ap_at_no_distractor")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--dim", type=int, required=True)
    p.add_argument("--controlled-size", type=int, default=300)
    p.add_argument("--extra-size", type=int, default=300)
    p.add_argument("--invariance-size", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--output-space", choices=["full", "az"], default="full")
    p.add_argument("--at-layers", type=int, nargs="+", default=[23, 24, 25])
    p.add_argument("--ap-layers", type=int, nargs="+", default=list(range(5, 16)))
    p.add_argument("--c-layers", type=int, nargs="+", default=[0])
    p.add_argument("--configs", nargs="+", default=["020202", "202020", "222200", "222222"])
    p.add_argument("--force", action="store_true", help="Explicitly replace existing results")
    args = p.parse_args()
    if min(args.controlled_size, args.extra_size, args.invariance_size, args.batch_size, args.dim) <= 0:
        p.error("Sizes and dimension must be positive")
    args.run_dir = args.run_dir.resolve()
    args.bank_dir = args.run_dir / "evaluation_banks_full_recipient_v2"
    configs = [(at, ap, c) for at, ap, c in itertools.product(args.at_layers, args.ap_layers, args.c_layers) if c < ap < at]
    if not configs:
        p.error("No valid C < AP < AT configurations")
    roots = [("SDAS", args.run_dir / "SDAS")]
    roots.extend(("GDAS", args.run_dir / f"GDAS_{config}") for config in args.configs)
    # Fail before GPU work if any checkpoint/readout is missing.
    plans = {root: [paths_for(root, method, *layers) for layers in configs] for method, root in roots}
    model, tokenizer = load_gemma_model()
    model.eval()
    device = next(model.parameters()).device
    dataset = load_generated_dataset(args.data_path)
    banks, recipient_banks, pair_hash, schedule_hash = make_banks(model, tokenizer, dataset, args)
    settings = {"version": VERSION, "seed": args.seed, "dim": args.dim,
                "model": str(model.config._name_or_path), "data_path": str(Path(args.data_path).resolve()),
                "controlled_size": args.controlled_size, "extra_size": args.extra_size,
                "invariance_size": args.invariance_size, "batch_size": args.batch_size,
                "output_space": args.output_space, "pair_sha256": pair_hash,
                "recipient_sha256": schedule_hash, "recipient_sizes": {"controlled": args.controlled_size, "sensitive": args.controlled_size+args.extra_size, "invariance": args.invariance_size},
                "recipient_conditions": list(CONDITIONS), "layers": configs}
    # Compare actual donor/recipient fingerprints across dimensions for this seed.
    identity = {"seed": args.seed, "pair_sha256": pair_hash, "recipient_sha256": schedule_hash,
                "sizes": [args.controlled_size, args.extra_size, args.invariance_size]}
    identity_path = args.run_dir.parent / "shared_evaluation_identity_full_recipient_v2.json"
    with identity_path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
            raise RuntimeError("Evaluation banks differ across dimensions; inspect data/settings")
        if not identity_path.exists():
            write_json(identity_path, identity)
    write_json(args.run_dir / "evaluation_settings_full_recipient_v2.json", settings)
    sizes = {"controlled": args.controlled_size, "extra": args.extra_size, "invariance": args.invariance_size}
    counts = {"controlled": args.controlled_size, "sensitive": args.controlled_size + args.extra_size,
              "invariance": args.invariance_size}
    # AT results can also be shared across methods with identical basis/readout.
    at_cache = {}
    clean_at_cache = {}
    hashes = {}
    sdas_at = {}
    recipient.VERIFY_SAVED_DEPENDENCIES = True
    for method, root in roots:
        records = {setting: [] for setting in FOLDERS}
        handles_cache = {"AT": {}, "AP": {}}
        ap_cache = {}
        clean_cache = {}
        ap_induced_cache = {}
        dependency_cache = {}
        for index, (layers, paths) in enumerate(zip(configs, plans[root]), 1):
            at, ap, c = layers
            name = f"AT_L{at}__AP_L{ap}__C_L{c}"
            if method == "GDAS":
                recipient.check_dependencies({"layers": layers, "name": name,
                                              "paths": recipient.paths_for(root, *layers)}, dependency_cache)
            artifacts = {var: [file_hash(path, hashes) for path in paths[var]] for var in VARS}
            signature = digest({"settings": settings, "layers": layers, "artifacts": artifacts})
            outputs = {s: root / folder / name / "metrics.json" for s, folder in FOLDERS.items()}
            # Validate shared AT even if this configuration has cached results.
            at_key = paths["AT"]
            if at_key not in handles_cache["AT"]:
                handles_cache["AT"][at_key] = get_handle(at_key, at, "AT", device, args.dim, args.seed)
            at_handle, at_basis_hash = handles_cache["AT"][at_key]
            at_identity = (at, at_basis_hash, artifacts["AT"][1])
            if method == "SDAS":
                sdas_at[at] = at_identity
            elif sdas_at[at] != at_identity:
                raise RuntimeError(f"GDAS AT is not identical to SDAS AT: {root}, L{at}")
            cached = {s: read_result(path, signature, args.force) for s, path in outputs.items()}
            if all(value is not None for value in cached.values()):
                for s, value in cached.items():
                    for var in VARS:
                        checked_metrics(value["metrics"][var], var, counts[s])
                    check_recipient_metrics(value["recipient"], counts[s])
                    records[s].append(value)
                print(f"[cached] {root.name} {name}", flush=True)
                continue
            ap_key = paths["AP"]
            if ap_key not in handles_cache["AP"]:
                handles_cache["AP"][ap_key] = get_handle(ap_key, ap, "AP", device, args.dim, args.seed)
            ap_handle, _ = handles_cache["AP"][ap_key]
            c_handle, _ = get_handle(paths["C"], c, "C", device, args.dim, args.seed)
            handles = {"AT": at_handle, "AP": ap_handle, "C": c_handle}
            print(f"[{root.name} {index}/{len(configs)}] {name}", flush=True)
            metrics = {}
            clean = {}
            for setting in ("controlled", "extra", "invariance"):
                metrics[setting] = {}
                clean[setting] = {}
                for var, layer in zip(VARS, layers):
                    if var == "AT":
                        cache = at_cache
                        key = (setting, at_identity)
                    elif var == "AP":
                        cache = ap_cache
                        key = (setting, at_identity, ap_key)
                    else:
                        cache = None
                        key = None
                    if cache is not None and key in cache:
                        value = cache[key]
                    else:
                        value = checked_metrics(evaluate_bank(model, tokenizer, banks[setting][var],
                                                             handles, var, layers, args), var, sizes[setting])
                        if cache is not None:
                            cache[key] = value
                    metrics[setting][var] = value
                    cache = clean_at_cache if var == "AT" else clean_cache
                    clean_key = (setting, var, at_identity if var == "AT" else paths[var])
                    if clean_key not in cache:
                        cache[clean_key] = clean_scores(model, banks[setting][var], handles[var], var, layer, args)
                    clean[setting].update(cache[clean_key])
            recipient_results = {}
            for setting in ("controlled", "extra", "invariance"):
                induced_key = (setting, at_identity, ap_key)
                scores, induced = eval_induced_recipients_all(
                    model, tokenizer, banks[setting], recipient_banks[setting], handles, layers,
                    args.batch_size, args.output_space, ap_induced_cache.get(induced_key),
                )
                ap_induced_cache[induced_key] = induced
                scores = {k: {m: float(v) for m, v in vals.items()} for k, vals in scores.items()}
                recipient_results[setting] = check_recipient_metrics(scores, sizes[setting])
            pooled_recipient = {family: pool(recipient_results["controlled"][family], recipient_results["extra"][family], args.controlled_size, args.extra_size) for family in ("AP_only", "C_only")}
            check_recipient_metrics(pooled_recipient, counts["sensitive"])
            base = {"at_layer": at, "ap_layer": ap, "c_layer": c, "seed": args.seed, "dim": args.dim,
                    "signature": signature, "protocol": VERSION}
            controlled = {**base, "n_examples_per_variable": counts["controlled"],
                          "eval_pair_types": {v: [f"{v}_only"] for v in VARS}, "eval_changing_only": True,
                          "metrics": metrics["controlled"], "clean": clean["controlled"],
                          "recipient": recipient_results["controlled"], "recipient_n": args.controlled_size}
            sensitive = {**base, "n_examples_per_variable": counts["sensitive"],
                         "eval_pair_types": {v: [f"{v}_only", "C_AP_AT"] for v in VARS}, "eval_changing_only": True,
                         "metrics": {v: pool(metrics["controlled"][v], metrics["extra"][v],
                                             args.controlled_size, args.extra_size) for v in VARS},
                         "clean": pool(clean["controlled"], clean["extra"], args.controlled_size, args.extra_size),
                         "recipient": pooled_recipient, "recipient_n": counts["sensitive"],
                         "extra_recipient": recipient_results["extra"],
                         "legacy_controlled_recipient": recipient_results["controlled"],
                         "component_sizes": {"controlled": args.controlled_size, "C_AP_AT": args.extra_size},
                         "extra_metrics": metrics["extra"], "extra_clean": clean["extra"]}
            invariant = {**base, "n_examples_per_variable": counts["invariance"],
                         **{f"{v}_invariance": metrics["invariance"][v] for v in VARS},
                         "metrics": metrics["invariance"], "clean": clean["invariance"],
                         "recipient": recipient_results["invariance"], "recipient_n": counts["invariance"]}
            for setting, value in (("controlled", controlled), ("sensitive", sensitive), ("invariance", invariant)):
                write_json(outputs[setting], value)
                records[setting].append(value)
            del c_handle, handles
        for setting in FOLDERS:
            if len(records[setting]) != len(configs):
                raise RuntimeError(f"Incomplete {setting} evaluation for {root}")
            write_json(root / FOLDERS[setting] / "eval_settings.json",
                       {**settings, "setting": setting, "n_examples_per_variable": counts[setting]})
        save_summaries(root, records, args.seed)
        print(f"[DONE] {root.name}: {len(configs)} configs x 3 settings", flush=True)
        # AP donor states may be large; release before loading the next method.
        del handles_cache, ap_induced_cache, ap_cache, clean_cache
    print("All evaluations completed.", flush=True)


if __name__ == "__main__":
    main()
