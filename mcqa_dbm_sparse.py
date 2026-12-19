"""Positive-lambda DBM search on TRAIN and CAL only, shared by all requested widths."""

import math

import torch

from mcqa_dbm import collect_source_states, gate_to_basis, hard_mask, train_dbm
from mcqa_mask_pipeline import write_csv
from mcqa_mask_training import save_tensor


def closest(fits, target):
    """Prefer the closest observed count, then higher CAL IIA, then smaller lambda."""
    return min(fits, key=lambda x: (abs(fits[x]["subspace_dim"] - target), -fits[x]["cal_iia"], x))


def refinement(fits, target):
    """Refine a neighboring crossing, allowing the observed widths to be nonmonotone."""
    grid = sorted(fits)
    best = closest(fits, target)
    gap = {x: fits[x]["subspace_dim"] - target for x in grid}
    if not gap[best]:
        return None
    crossings = [(a, b) for a, b in zip(grid, grid[1:]) if gap[a] * gap[b] < 0]
    if crossings:
        left, right = min(crossings, key=lambda pair: sum(abs(gap[x]) for x in pair))
        return math.sqrt(left) * math.sqrt(right)
    return grid[-1] * 10 if gap[best] > 0 else grid[0] / 10


def fit_sparse(model, tokenizer, banks, args, seed, layer, var, pos, components):
    """Cache each completed lambda before fitting the next one. No Top-k projection."""
    directory = args.sweep_dir / f"{var}_L{layer}"
    directory.mkdir(parents=True, exist_ok=True)
    train, cal = banks[var][:2]
    fits = {}
    sources = None

    def trial(lam):
        nonlocal sources
        if lam in fits:
            return
        if not 0 < lam < math.inf:
            raise ValueError(f"Invalid DBM lambda {lam}")
        path = directory / f"lambda_{lam}.pt"
        if path.is_file():
            info = torch.load(path, map_location="cpu", weights_only=True)
        else:
            if sources is None:
                sources = tuple(collect_source_states(model, bank, layer, pos, args.batch_size)
                                for bank in (train, cal))
            print(f"[DBM {var} L{layer}] lambda={lam:g}", flush=True)
            info = train_dbm(model, tokenizer, train, cal, layer, var, pos,
                             args.epochs, args.lr, args.train_batch_size, args.batch_size, seed,
                             output_space=args.output_space, components=components,
                             regularization_coefficient=lam, source_states=sources, build_basis=False)
            info["dbm_lambda"] = lam
            save_tensor(path, info)
        if ((info["variable"], info["layer"], info["seed"], info["dbm_lambda"]) != (var, layer, seed, lam)
                or not torch.equal(info["gate"], hard_mask(info["mask_logits"]))
                or int(info["gate"].sum()) != info["subspace_dim"]):
            raise ValueError(f"Invalid DBM lambda cache at {path}")
        fits[lam] = info

    for lam in args.dbm_lambdas:
        trial(lam)
    for _ in range(args.dbm_refine):
        proposals = {refinement(fits, target) for target in args.dbm_targets}
        for lam in sorted(proposals - {None}):
            trial(lam)

    winners = {t: closest(fits, t) for t in args.dbm_targets}
    rows = [dict(dbm_lambda=x, width=info["subspace_dim"], best_epoch=info["best_epoch"],
                 cal_iia=info["cal_iia"], **{f"selected_for_{t}": x == w for t, w in winners.items()})
            for x, info in sorted(fits.items())]
    write_csv(directory / "trials.csv", rows)
    result = dict(fits[winners[args.dbm_target]])
    result["target_width"] = args.dbm_target
    if args.feature_basis != "sae":
        result["basis"] = gate_to_basis(result["gate"], components)
    print(f"[DBM {var} L{layer}] target={args.dbm_target} lambda={result['dbm_lambda']:g} "
          f"width={result['subspace_dim']} CAL={result['cal_iia']:.4f}", flush=True)
    return result
