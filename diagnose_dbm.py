"""Compare MCQA DBM gates on controlled CAL. No updates to the training run."""
import argparse
from pathlib import Path
import torch

import mcqa_mask_pipeline as pipeline
from mcqa_dbm import collect_source_states, fit_site_pca, hard_mask, mask_accuracy
from mcqa_gradual_das import set_seed
from mcqa_mask_training import controlled_banks, POSITIONS


@torch.no_grad()
def compare(model, tokenizer, banks, args, ckpt):
    var, layer = ckpt["variable"], ckpt["layer"]
    pos = POSITIONS[var]
    bank = banks[var][1]
    bs = args.batch_size
    donor = collect_source_states(model, bank, layer, pos, bs)
    logits = ckpt["mask_logits"].float()
    hard = hard_mask(logits, ckpt.get("dbm_top_k"))
    epoch = ckpt["best_epoch"]
    temp = next(x["temperature"] for x in ckpt["history"] if x["epoch"] == epoch)
    if not torch.equal(hard, ckpt["gate"]) or not 0 < temp or not torch.isfinite(logits).all():
        raise ValueError("Invalid checkpoint gate or temperature")
    components = None
    if args.feature_basis == "pca":
        if args.dbm_pca_mode == "standardized":
            if ckpt.get("pca_fit") != "target_standardized_v1":
                raise ValueError("Expected saved standardized DBM PCA directions")
            components = ckpt["pca_components"]
        else:
            components = fit_site_pca(model, {v: banks[v][0] for v in POSITIONS},
                                      layer, pos, args.pca_rank, bs)
        if components.shape[1] != len(hard):
            raise ValueError("PCA rank mismatch")
        if hard.any():
            alignment = (components[:, hard] * ckpt["basis"]).sum(0).abs()
            if not torch.allclose(alignment, torch.ones_like(alignment), atol=1e-5):
                raise ValueError("Recomputed PCA axes differ from checkpoint")
        components = components.to(next(model.parameters()).device)
    elif args.feature_basis == "sae":
        from mcqa_sae import SaeSite, load_sae
        sae = load_sae(ckpt["sae_release"], ckpt["sae_id"], next(model.parameters()).device)
        components = SaeSite(sae, len(pos) if isinstance(pos, list) else 1)

    def score(gate, basis):
        return mask_accuracy(model, tokenizer, bank, donor, gate, layer, pos, var, bs,
                             args.output_space, basis)

    measured = score(hard, components)
    if abs(measured - ckpt["cal_iia"]) > 1e-6:
        raise ValueError(f"Hard CAL mismatch: {measured} vs saved {ckpt['cal_iia']}")
    # Raw residual swap at the token site, including for PCA and SAE.
    full = score(torch.ones(donor.flatten(1).shape[1]), None)
    all_features = full if components is None else score(torch.ones_like(logits), components)
    soft = score(torch.sigmoid(logits / temp), components)
    return dict(basis=args.feature_basis, seed=ckpt["seed"], variable=var, layer=layer,
                n=len(donor), best_epoch=epoch, temperature=temp, full_swap=full,
                all_features=all_features, soft=soft, hard=measured,
                soft_minus_hard_pp=round(100*(soft-measured), 5),
                hard_minus_full_pp=round(100*(measured-full), 5))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--variable", choices=list(POSITIONS), default="C")
    p.add_argument("--bases", nargs="+", choices=["native","pca","sae"], default=["native","pca","sae"])
    p.add_argument("--result-root", type=Path, default=Path("results_mcqa_masks"))
    p.add_argument("--data-path", default="randomized_copycolors_include_ap_at_no_distractor")
    p.add_argument("--pca-rank")
    p.add_argument("--dbm-pca-mode", choices=["standardized","legacy"])
    p.add_argument("--device", default="cuda")
    o = p.parse_args(argv)
    seed, var, layer = o.seed, o.variable, o.layer
    model = None
    results = []
    for basis in o.bases:
        flags = ["--stage","eval"]
        if basis == "pca" and o.pca_rank:
            flags += ["--pca-rank", o.pca_rank]
        if basis == "pca" and o.dbm_pca_mode:
            flags += ["--dbm-pca-mode", o.dbm_pca_mode]
        args = pipeline.parse_args(["--methods","dbm","--feature-basis",basis,"--seeds",str(seed),
                                    "--result-root",str(o.result_root),"--device",o.device,
                                    "--data-path",o.data_path,*flags])
        root = pipeline.run_dir(args, "dbm", seed)
        m = pipeline.read_json(root / "run_manifest.json")
        path, _ = pipeline.handle_paths(root, var, layer)
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        for key in ("batch_size", "train_size", "cal_size", "output_space"):
            setattr(args, key, m[key])
        args.readout_train_size, args.readout_val_size = m["readout_sizes"]
        if model is None:
            model, tokenizer = pipeline.load_model(args)
            model.eval().requires_grad_(False)
            set_seed(seed)
            banks, shared = controlled_banks(model, tokenizer, args, seed)
        current = pipeline.manifest_for(model, tokenizer, args, "dbm", seed, m["layers"], banks, shared)
        if layer not in m["layers"] or any(current[k] != m[k] for k in current if k != "params"):
            raise ValueError(f"Model, data, sampled banks or settings differ from {root}")
        expected = dict(variable=var, token_position=POSITIONS[var], layer=layer, seed=seed,
                        method="dbm", feature_basis=basis, output_space=args.output_space)
        if any(ckpt[k] != v for k,v in expected.items()):
            raise ValueError(f"Wrong checkpoint at {path}")
        row = compare(model, tokenizer, banks, args, ckpt)
        print(f"{basis} {var} L{layer} seed={seed} epoch={row['best_epoch']} "
              f"full={row['full_swap']:.2%} all_features={row['all_features']:.2%} "
              f"soft={row['soft']:.2%} hard={row['hard']:.2%} "
              f"soft-hard={row['soft_minus_hard_pp']:+.2f} pp", flush=True)
        results.append(row)
    out = o.result_root / "diagnostics"
    out.mkdir(exist_ok=True, parents=True)
    target = out / f"dbm_{var}_L{layer}_seed{seed}_{'_'.join(o.bases)}.csv"
    pipeline.write_csv(target, results)
    print(target)


if __name__ == "__main__":
    main()
