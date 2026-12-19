"""Controlled MCQA fitting, with three distinct token sites and a common layer grid."""

import hashlib
import random

import torch

from mcqa_dbm import (
    collect_source_states, fit_dbm_pca, fit_site_pca, gate_to_basis, hard_mask, mask_accuracy,
    run_mask_intervention, slice_mask_bank, train_dbm,
)
from mcqa_plot import (
    VARIABLES, _transport, coarse_shortlist, plot_candidates, plot_cost, shared_epsilon,
    signature_token_ids,
)
from mcqa_plot_pca import equal_band_ids, fit_plot_pca

POSITIONS = {"C": "color", "AP": ["color_0", "color_1", "color_2", "color_3"], "AT": "last_token"}


def controlled_banks(model, tokenizer, args, seed):
    """Use exactly the controlled quota, shuffle and correctness filters of SDAS."""
    import mcqa_train_gradual_efficient_v2 as gdas
    import mcqa_load_randomized_ap_at_c as loader

    saved = gdas.TRAIN_PAIR_TYPES, gdas.CAL_TEST_PAIR_TYPES, gdas.CHANGING_ONLY_CAL_TEST
    try:
        gdas.TRAIN_PAIR_TYPES = {v: [v + "_only"] for v in VARIABLES}
        gdas.CAL_TEST_PAIR_TYPES = {v: [v + "_only"] for v in VARIABLES}
        gdas.CHANGING_ONLY_CAL_TEST = True
        banks = gdas.make_banks(model, tokenizer, args.data_path, args.train_size, args.cal_size,
                                0, args.batch_size, seed, with_test=False)
    finally:
        gdas.TRAIN_PAIR_TYPES, gdas.CAL_TEST_PAIR_TYPES, gdas.CHANGING_ONLY_CAL_TEST = saved
    for var, (train, cal, _) in banks.items():
        for bank, n in [(train, args.train_size), (cal, args.cal_size)]:
            if len(bank["pairs"]) != n or set(bank["pair_types"]) != {var + "_only"}:
                raise ValueError(f"Expected {n} controlled {var} pairs")

    # Same factual readout sampling as build_shared_readout_banks. Build the
    # color vocabulary from TRAIN alone so no test labels inform the probe.
    data = loader.load_generated_dataset(args.data_path)
    colors = loader.color_to_class({"train": data["train"]})
    shared = []
    for split, n, rng in (("train", args.readout_train_size, seed),
                          ("validation", args.readout_val_size, seed + 1)):
        rows = list(data[split])
        random.Random(rng).shuffle(rows)
        good = loader.factual_rows_correct(model, tokenizer, rows, args.batch_size)
        if len(good) < n:
            raise ValueError(f"{split}: found {len(good)} correct factual examples, need {n}")
        shared.append(loader.factual_bank(good[:n], tokenizer, colors))
    return banks, tuple(shared)


def save_tensor(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def site_width(model, var):
    pos = POSITIONS[var]
    return model.config.hidden_size * (len(pos) if isinstance(pos, list) else 1)


class PlotSearch:
    """Share fixed TRAIN subsets and factual logits across sites and resolutions."""

    def __init__(self, model, tokenizer, banks, args, seed):
        self.model, self.tokenizer, self.banks, self.args = model, tokenizer, banks, args
        self.letters = signature_token_ids(tokenizer)
        self.indices, self.labels, self.factual = {}, {}, {}
        for var in VARIABLES:
            bank = banks[var][0]
            n = len(bank["base_input_ids"])
            ix = torch.arange(n)
            if args.plot_train_size and args.plot_train_size < n:
                ix = torch.randperm(n, generator=torch.Generator().manual_seed(seed))[:args.plot_train_size]
            self.indices[var] = ix
            self.labels[var] = (bank["base_answer_label_ids"][ix],
                                bank["intervention_targets"][f"Y_after_{var}_intervene"][ix])

    def inputs(self, layer, var, components=None):
        # All three TRAIN families are patched at the SAME candidate site.
        pos = POSITIONS[var]
        bs = self.args.batch_size
        width = site_width(self.model, var) if components is None else components.shape[1]
        sources = {}
        for family, ix in self.indices.items():
            bank = self.banks[family][0]
            subset = {k: bank[k][ix] for k in ("source_input_ids", "source_attention_mask")}
            subset["source_position_by_id"] = {k: v[ix] for k, v in bank["source_position_by_id"].items()}
            sources[family] = collect_source_states(self.model, subset, layer, pos, bs)

        def logits_for(family, mask):
            if mask is None and family in self.factual:
                return self.factual[family]
            bank = self.banks[family][0]
            ix = self.indices[family]
            gate = torch.zeros(width) if mask is None else mask
            chunks = []
            for start in range(0, len(ix), bs):
                sl = slice(start, start + bs)
                mini = slice_mask_bank(bank, ix[sl])
                chunks.append(run_mask_intervention(
                    self.model, mini, sources[family][sl], gate, layer, self.letters,
                    pos, components).cpu())
            # Take the max over spaced/unspaced token variants before differencing.
            out = torch.cat(chunks).reshape(-1, 26, 2).amax(-1)
            if mask is None:
                self.factual[family] = out
            return out
        return width, logits_for

    def scorer(self, var, layer, components=None):
        bank, pos = self.banks[var][1], POSITIONS[var]
        bs = self.args.batch_size
        source = collect_source_states(self.model, bank, layer, pos, bs)

        def evaluate(gate):
            return mask_accuracy(self.model, self.tokenizer, bank, source, gate, layer,
                                 pos, var, bs, self.args.output_space, components)
        return evaluate

    @torch.no_grad()
    def coarse(self, layers):
        # The upstream layer sweep has one joint transport per token position.
        # Keep all abstract rows at each fixed site, then use the prescribed row.
        args = self.args
        costs = torch.empty(len(VARIABLES), len(VARIABLES), len(layers))
        for col, layer in enumerate(layers):
            for site, var in enumerate(VARIABLES):
                width, fn = self.inputs(layer, var)
                costs[site, :, col] = plot_cost(width, width, fn, self.labels,
                                                args.plot_signature_mode)[:, 0]
                del fn
            print(f"[PLOT Stage A] layer {layer} costs={costs[:, :, col].tolist()}", flush=True)

        def full_layer_iia(var, layer):
            return self.scorer(var, layer)(torch.ones(site_width(self.model, var)))
        return coarse_shortlist(layers, costs, args.plot_layer_epsilon, args.plot_layer_betas,
                                args.plot_layer_top_k, full_layer_iia)

    def components(self, layer, var, root):
        if self.args.feature_basis != "pca":
            return None
        path = root / "stage_b" / f"{var}_L{layer}_components.pt"
        if path.exists():
            return torch.load(path, map_location="cpu", weights_only=True)
        train = {v: self.banks[v][0] for v in VARIABLES}
        pcs = fit_plot_pca(self.model, train, layer, POSITIONS[var], self.args.pca_rank,
                           self.args.batch_size)
        save_tensor(path, pcs)
        return pcs

    @torch.no_grad()
    def fine(self, layer, var, root):
        """Retain a CAL winner per epsilon. No TEST data or probes enter the search."""
        args = self.args
        components = self.components(layer, var, root)
        width = site_width(self.model, var)
        pcs_sha256 = None
        if components is not None:
            pcs_sha256 = hashlib.sha256(components.numpy().tobytes()).hexdigest()
            components = components.to(next(self.model.parameters()).device)
            width = components.size(1)
        resolutions = args.plot_block_sizes if components is None else args.plot_pca_bands
        best, history = {}, []
        fn = evaluate = None
        def cached(path):
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if saved["pcs_sha256"] != pcs_sha256:
                raise ValueError(f"PCA changed since {path}. Use a fresh result root.")
            return saved

        for size in dict.fromkeys(min(n, width) for n in resolutions):
            name = f"b{size}" if components is None else f"bands{size}"
            path = root / "stage_b" / f"{var}_L{layer}_{name}.pt"
            if path.is_file():
                result = cached(path)
            else:
                if fn is None:
                    _, fn = self.inputs(layer, var, components)
                    evaluate = self.scorer(var, layer, components)
                print(f"[PLOT Stage B] {var} L{layer} width={width} {name}", flush=True)
                progress = path.with_suffix(".progress")
                resume = cached(progress) if progress.exists() else None

                def save_progress(state):
                    save_tensor(progress, dict(state, pcs_sha256=pcs_sha256))

                partition = {}
                if components is not None:
                    partition = dict(num_bands=size, block_ids=equal_band_ids(width, size))
                block = size if components is None else width // size
                cost = plot_cost(width, block, fn, self.labels, args.plot_signature_mode,
                                 resume=resume, save_progress=save_progress,
                                 block_ids=partition.get("block_ids"))
                # One signature collection per resolution for all epsilons.
                winners, rows, scores = {}, [], {}
                for eps in args.plot_epsilon:
                    fit = dict(hidden_size=width, block_size=block, epsilon=eps,
                               signature_mode=args.plot_signature_mode, beta=args.plot_beta,
                               cost=cost, transport=_transport(cost, eps, args.plot_beta), **partition)
                    for gate, meta in plot_candidates(fit, var, args.plot_top_k, args.plot_strengths):
                        # Different epsilons can produce exactly the same gate, especially k=1.
                        key = gate.numpy().tobytes()
                        if key not in scores:
                            scores[key] = evaluate(gate)
                        score = scores[key]
                        if not 0 <= score <= 1:
                            raise ValueError(f"Invalid {var} CAL IIA: {score}")
                        rows.append(dict(meta, width=int((gate > 0).sum()), cal_iia=score))
                        if eps not in winners or score > winners[eps]["cal_iia"]:
                            winners[eps] = dict(cal_iia=score, gate=gate, selected=meta, fit=fit,
                                                subspace_dim=rows[-1]["width"])
                result = dict(pcs_sha256=pcs_sha256, winners=winners, history=rows)
                save_tensor(path, result)
                progress.unlink(missing_ok=True)
            history.extend(result["history"])
            for eps, record in result["winners"].items():
                if eps not in best or record["cal_iia"] > best[eps]["cal_iia"]:
                    best[eps] = record
        for record in best.values():
            record.update(history=history, train_indices=self.indices)
        return best

    def prepare(self, shortlist, root):
        # Keep all cell winners until the shared epsilon has been calibrated.
        candidates = {(v, layer): self.fine(layer, v, root)
                      for v in VARIABLES for layer in shortlist[v]}
        best = {
            v: {eps: max((candidates[v, layer][eps] for layer in shortlist[v]),
                         key=lambda fit: fit["cal_iia"])
                for eps in self.args.plot_epsilon}
            for v in VARIABLES
        }
        epsilon, trials = shared_epsilon(best, self.args.plot_epsilon)
        self.winners = {key: fits[epsilon] for key, fits in candidates.items()}
        print(f"[PLOT Stage B] shared epsilon={epsilon} layers={shortlist}", flush=True)
        if getattr(self.args, "plot_use_shortlist", False):
            selected = {v: {str(l): self.winners[v, l]["selected"] for l in shortlist[v]}
                        for v in VARIABLES}
            return dict(epsilon=epsilon, trials=trials, layers=shortlist, selected=selected)
        # Preserve the single-site plan format used by existing runs.
        layers = {v: shortlist[v][0] for v in VARIABLES}
        return dict(epsilon=epsilon, trials=trials, layers=layers,
                    selected={v: self.winners[v, l]["selected"] for v, l in layers.items()})


def train_handle(model, tokenizer, banks, args, seed, layer, var, root, search):
    pos = POSITIONS[var]
    components = None
    extra = {}
    trial = None
    if getattr(args, "trial_dir", None):
        directory = args.trial_dir / f"{var}_L{layer}"
        path = directory / f"lambda_{args.dbm_regularization}.pt"
        if path.is_file():
            trial = torch.load(path, map_location="cpu", weights_only=True)
            if ((trial["variable"], trial["layer"], trial["seed"], trial["dbm_lambda"],
                 trial["token_position"], trial["output_space"]) !=
                    (var, layer, seed, args.dbm_regularization, pos, args.output_space)
                    or not torch.equal(trial["gate"], hard_mask(trial["mask_logits"]))
                    or int(trial["gate"].sum()) != trial["subspace_dim"]):
                raise ValueError(f"Invalid DBM cached trial {path}")
            print(f"[DBM] reused {path}", flush=True)
    if args.feature_basis == "pca":
        if search is not None:
            components = search.components(layer, var, root)
        elif args.dbm_pca_mode == "standardized":
            axes = args.sweep_dir / f"{var}_L{layer}" / "pcs.pt" if args.dbm_targets else None
            if trial is not None:
                axes = directory / "pcs.pt"
                if not axes.is_file():
                    raise ValueError(f"Missing PCA axes for {path}")
            if axes is not None and axes.is_file():
                components = torch.load(axes, map_location="cpu", weights_only=True)
            else:
                if axes is not None and any(axes.parent.glob("lambda_*.pt")):
                    raise ValueError(f"Missing PCA axes for cached masks at {axes}")
                components = fit_dbm_pca(model, banks[var][0], var, layer, pos,
                                         args.pca_rank, args.batch_size)
                if axes is not None:
                    save_tensor(axes, components)
            # Retain the exact axes, including any degenerate singular vectors.
            extra.update(pca_components=components, pca_fit="target_standardized_v1")
        else:
            components = fit_site_pca(model, {v: banks[v][0] for v in VARIABLES}, layer,
                                      pos, args.pca_rank, args.batch_size)
        extra["pca_rank"] = components.size(1)
    elif args.feature_basis == "sae":
        from mcqa_sae import SaeSite, load_sae
        extra.update(sae_release=args.sae_release, sae_id=args.sae_id_template.format(layer=layer))
        sae = load_sae(args.sae_release, extra["sae_id"], next(model.parameters()).device)
        components = SaeSite(sae, len(pos) if isinstance(pos, list) else 1)
        if max(args.dbm_targets or [args.dbm_top_k or 0]) > components.feature_dim:
            raise ValueError(f"DBM budget exceeds the SAE feature dimension at {var} L{layer}")

    if trial is not None:
        info = trial
        if args.feature_basis != "sae":
            info["basis"] = gate_to_basis(info["gate"], components)
    elif search is not None:
        info = dict(search.winners[var, layer])
        info["basis"] = gate_to_basis(info["gate"], components)
    elif args.dbm_targets:
        from mcqa_dbm_sparse import fit_sparse
        info = fit_sparse(model, tokenizer, banks, args, seed, layer, var, pos, components)
    else:
        info = train_dbm(model, tokenizer, banks[var][0], banks[var][1], layer, var,
                         pos, args.epochs, args.lr, args.train_batch_size, args.batch_size,
                         seed, output_space=args.output_space, components=components,
                         regularization_coefficient=args.dbm_regularization, top_k=args.dbm_top_k)
    if search is None and args.dbm_regularization > 0:
        info["dbm_lambda"] = args.dbm_regularization
    info.update(method="plot" if search is not None else "dbm", layer=layer, variable=var,
                token_position=pos, seed=seed, feature_basis=args.feature_basis,
                output_space=args.output_space, **extra)
    tensor = info["gate"] if args.feature_basis == "sae" else info["basis"]
    info["basis_sha256"] = hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()
    return info


def fit_cell(model, tokenizer, banks, shared, args, seed, layer, var, root, search, paths):
    from mcqa_train_grid_gradual_das import fit_one_readout
    handle, probe = paths
    if not handle.is_file():
        info = train_handle(model, tokenizer, banks, args, seed, layer, var, root, search)
        save_tensor(handle, info)
    else:
        info = torch.load(handle, map_location="cpu", weights_only=False)
    if search is None and args.dbm_top_k is not None:
        k = args.dbm_top_k
        if (info.get("dbm_top_k") != k or info["subspace_dim"] != k
                or (args.feature_basis != "sae" and info["basis"].shape[1] != k)
                or not torch.equal(info["gate"], hard_mask(info["mask_logits"], k))):
            raise ValueError(f"Invalid Top-k DBM checkpoint at {handle}")
    if args.dbm_targets and (info.get("target_width") != args.dbm_target
                             or not 0 < info["dbm_lambda"] < float("inf")
                             or not torch.equal(info["gate"], hard_mask(info["mask_logits"]))):
        raise ValueError(f"Invalid regularized DBM checkpoint at {handle}")
    if not probe.is_file():
        tmp = probe.with_suffix(".pt.tmp")
        tmp.unlink(missing_ok=True)
        fit_one_readout(model, handle, tmp, var, shared, POSITIONS[var], args.batch_size, seed)
        tmp.replace(probe)
    readout = torch.load(probe, map_location="cpu", weights_only=False)
    if (info["variable"], info["layer"], info["seed"], info["feature_basis"],
        info["method"], info["basis_sha256"]) != (var, layer, seed, args.feature_basis,
        "plot" if search is not None else "dbm", readout["basis_sha256"]):
        raise ValueError(f"Checkpoint/readout mismatch at {handle}")
    selected = info.get("selected", {})
    if search is None and args.dbm_top_k is not None:
        selected = {"top_k": args.dbm_top_k}
    if search is not None and selected != search.winners[var, layer]["selected"]:
        raise ValueError(f"Stale Stage B handle at {handle}")
    return dict(variable=var, layer=layer, seed=seed, cal_iia=info["cal_iia"],
                readout_cal_acc=readout["readout_cal_acc"], best_epoch=info.get("best_epoch", ""),
                width=info["subspace_dim"], feature_dim=info["gate"].numel(),
                **({k: info[k] for k in ("target_width", "dbm_lambda")} if args.dbm_targets else {}),
                **({"dbm_lambda": args.dbm_regularization} if search is None and args.dbm_regularization > 0 else {}),
                **{k: selected.get(k, "") for k in ("block_size", "top_k", "strength")},
                **({k: selected.get(k, "") for k in ("epsilon", "num_bands")} if search else {}))
