"""Two-stage PLOT for controlled MCQA intervention families.

Adapted from plot_extension_addition/addition_plot.py and the MCQA
experiments in jchang153/causal-abstractions-ot. Rows are C, AP, AT.
Stage A columns are layers within one fixed token site. Stage B columns are feature blocks at a site.
"""

import math
import warnings

import torch
import torch.nn.functional as F


VARIABLES = ("C", "AP", "AT")


def _transport(cost, epsilon, beta=None):
    """Uniform Sinkhorn with the MCQA kernel, 500 iterations and neural KL relaxation."""
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("PLOT epsilon must be positive and finite")
    if beta is not None and (not math.isfinite(beta) or beta <= 0):
        raise ValueError("PLOT beta must be positive and finite")
    if cost.ndim != 2 or min(cost.shape) < 1 or not torch.isfinite(cost).all():
        raise ValueError("Expected a nonempty finite PLOT cost matrix")
    n_rows, n_cols = cost.shape
    # Keep explicit float64 inputs for numerical checks. Real signatures are float32.
    cost = cost if cost.dtype == torch.float64 else cost.float()
    kernel = torch.exp(-cost / epsilon).clamp_min(1e-30)
    p = kernel.new_full((n_rows,), 1. / n_rows)
    q = kernel.new_full((n_cols,), 1. / n_cols)
    v = torch.ones_like(q)
    for _ in range(500):
        u = p / (kernel @ v).clamp_min(1e-30)
        v = q / (kernel.T @ u).clamp_min(1e-30)
        if beta is not None:
            v = v.pow(beta / (epsilon + beta))
        else:
            plan = u[:, None] * kernel * v[None, :]
            if max((plan.sum(1) - p).abs().max(), (plan.sum(0) - q).abs().max()) <= 1e-9:
                break
    plan = (u[:, None] * kernel * v[None, :]).double()
    if not torch.isfinite(plan).all():
        raise ValueError("Nonfinite PLOT coupling")
    if beta is None and max((plan.sum(1) - p).abs().max(), (plan.sum(0) - q).abs().max(),
                            (plan.sum() - 1).abs()) > 1e-6:
        raise ValueError("Balanced PLOT coupling failed marginal checks")
    return plan


def signature_token_ids(tokenizer):
    """Flatten the two single-token variants for each A–Z symbol in order."""
    result = []
    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        encodings = [tokenizer(text, add_special_tokens=False)["input_ids"]
                     for text in (" " + letter, letter)]
        ids = [int(seq[0]) for seq in encodings if len(seq) == 1]
        if not ids:
            raise ValueError(f"No single-token encoding for {letter}")
        result.extend((ids[0], ids[-1]))
    return result


def shared_epsilon(best, epsilons):
    """Pick one epsilon per basis using each target's best CAL score at that epsilon."""
    trials = []
    for eps in epsilons:
        scores = {v: best[v][eps]["cal_iia"] for v in VARIABLES}
        if not all(0 <= x <= 1 for x in scores.values()):
            raise ValueError("Invalid Stage B CAL IIA")
        trials.append(dict(epsilon=eps, scores=scores,
                           mean_best_cal_iia=sum(scores.values()) / len(scores)))
    return max(trials, key=lambda trial: trial["mean_best_cal_iia"])["epsilon"], trials


def _family_signature(delta, groups, n_groups):
    """Center and normalize the mean label change over each group."""
    sums = delta.new_zeros(delta.shape[0], n_groups, delta.shape[-1])
    sums.index_add_(1, groups, delta)
    means = sums / torch.bincount(groups, minlength=n_groups)[None, :, None]
    return F.normalize(means - means.mean(dim=-1, keepdim=True), dim=-1)


def _logits(value, shape):
    if tuple(value.shape) != shape:
        raise ValueError(f"Expected PLOT logits of shape {shape}, got {tuple(value.shape)}")
    value = value.detach().to(device="cpu", dtype=torch.float32)
    if not torch.isfinite(value).all():
        raise ValueError("Nonfinite PLOT logits")
    return value


@torch.no_grad()
def plot_cost(hidden_size, block_size, logits_for, labels,
              signature_mode="family_label_delta_norm", mask_batch_size=1,
              resume=None, save_progress=None, block_ids=None):
    """Compute joint TRAIN signature costs for one layer or its feature blocks.

    labels[var] gives base Y and Y_after_var_intervene integer classes on
    var_only pairs. logits_for(var, None) returns factual [N, A] answer
    logits; logits_for(var, mask) patches the same site on this bank and
    returns [N, A]. With mask_batch_size > 1, a [K,H] mask returns [K,N,A].
    For a full layer set block_size equal to its unprojected hidden width.
    """
    if signature_mode not in ("family_label_delta_norm", "transition_label_delta_norm"):
        raise ValueError(f"Unknown PLOT signature mode: {signature_mode}")
    if min(hidden_size, block_size, mask_batch_size) < 1:
        raise ValueError("PLOT dimensions and mask batch size must be positive")
    if block_ids is None:
        block_ids = torch.arange(hidden_size) // block_size
    if block_ids.shape != (hidden_size,) or block_ids[0] != 0 or not torch.all(
            (block_ids.diff() == 0) | (block_ids.diff() == 1)):
        raise ValueError("Expected a contiguous feature partition")
    n_sites = int(block_ids[-1]) + 1
    cost = torch.zeros(len(VARIABLES), n_sites)
    start_offset = 0
    if resume is not None:
        start_offset = resume["completed"]
        if (not 0 <= start_offset <= n_sites * len(VARIABLES)
                or resume["cost"].shape != cost.shape or mask_batch_size != 1):
            raise ValueError("Invalid PLOT signature progress")
        cost.copy_(resume["cost"])
    n_labels = None
    for row, var in enumerate(VARIABLES):
        base, target = (torch.as_tensor(x, device="cpu") for x in labels[var])
        if (base.ndim != 1 or not base.numel() or base.shape != target.shape
                or any(x.is_floating_point() or x.min() < 0 for x in (base, target))
                or (base == target).any()):
            raise ValueError(f"Expected changed answer labels for controlled {var}_only pairs")
        base, target = base.long(), target.long()
        factual = logits_for(var, None)
        if n_labels is None:
            n_labels = factual.shape[-1]
        factual = _logits(factual, (len(base), n_labels))
        if max(base.max(), target.max()) >= n_labels:
            raise ValueError(f"Out of range {var}_only answer class")
        if signature_mode == "family_label_delta_norm":
            groups = torch.zeros_like(base)
            n_groups = 1
        else:
            transitions, groups = torch.unique(n_labels * base + target, return_inverse=True)
            n_groups = transitions.numel()
        abstract_delta = F.one_hot(target, n_labels) - F.one_hot(base, n_labels)
        abstract = _family_signature(abstract_delta.float()[None], groups, n_groups)
        if not abstract.any():
            warnings.warn(f"{var}_only PLOT mean label delta is zero. Consider "
                          "signature_mode='transition_label_delta_norm'.", stacklevel=2)
        for start in range(max(0, start_offset - row * n_sites), n_sites, mask_batch_size):
            stop = min(start + mask_batch_size, n_sites)
            masks = (torch.arange(start, stop)[:, None] == block_ids).float()
            patched = (logits_for(var, masks[0]).unsqueeze(0) if mask_batch_size == 1
                       else logits_for(var, masks))
            delta = _logits(patched, (stop - start, len(base), n_labels)) - factual
            neural = _family_signature(delta, groups, n_groups)
            # In a controlled family the other two abstract swaps are no-ops.
            # Score these against zero and give the three families equal weight.
            identity_cost = neural.square().sum(-1).mean(-1)
            cost[:, start:stop] += identity_cost
            cost[row, start:stop] += (neural - abstract).square().sum(-1).mean(-1) - identity_cost
            completed = row * n_sites + stop
            if save_progress and (completed % 32 == 0 or stop == n_sites):
                save_progress(dict(completed=completed, cost=cost.clone()))
    return cost


def fit_plot(hidden_size, block_size, logits_for, labels, *, epsilon=1.0,
             beta=None, mask_batch_size=1, signature_mode="family_label_delta_norm",
             resume=None, save_progress=None):
    """Fit a feature coupling for one Stage B block width, shared across rows."""
    cost = plot_cost(hidden_size, block_size, logits_for, labels, signature_mode, mask_batch_size, resume, save_progress)
    return {
        "hidden_size": hidden_size, "block_size": block_size,
        "epsilon": epsilon, "beta": beta, "signature_mode": signature_mode,
        "cost": cost, "transport": _transport(cost, epsilon, beta),
    }


def coarse_shortlist(layers, cost, epsilon, betas, top_k, full_layer_iia):
    """Select one shared UOT setting and one calibrated layer per variable.

    A [variable, layer] cost uses the same token site for all targets. For
    prescribed token sites, cost[site, variable, layer] provides one complete
    alignment problem per site in VARIABLES order.
    """
    epsilons = epsilon if isinstance(epsilon, (tuple, list)) else [epsilon]
    shape = (len(VARIABLES), len(layers))
    if (cost.shape not in (shape, (len(VARIABLES), *shape)) or not layers
            or len(set(layers)) != len(layers) or top_k < 1 or not epsilons or not betas):
        raise ValueError("Invalid coarse layer grid")
    if any(beta is None for beta in betas):
        raise ValueError("Stage A requires one-sided UOT")
    scores, trials = {}, []
    for eps in epsilons:
        for beta in betas:
            trial = dict(epsilon=eps, beta=beta)
            if cost.ndim == 3:
                plans = [_transport(site_cost, eps, beta) for site_cost in cost]
                trial["transport_by_site"] = {v: p.tolist() for v, p in zip(VARIABLES, plans)}
                mass = torch.stack([plan[i] for i, plan in enumerate(plans)])
            else:
                mass = _transport(cost, eps, beta)
            shortlist, selected = {}, {}
            for var, row in zip(VARIABLES, mass):
                order = row.argsort(descending=True, stable=True)[:top_k]
                shortlist[var] = [layers[i] for i in order.tolist()]
                for layer in shortlist[var]:
                    if (var, layer) not in scores:
                        score = float(full_layer_iia(var, layer))
                        if not 0 <= score <= 1:
                            raise ValueError("Invalid full-layer CAL IIA")
                        scores[var, layer] = score
                # The first maximum breaks CAL ties by mass, then original layer order.
                selected[var] = max(shortlist[var], key=lambda layer: scores[var, layer])
            mean = sum(scores[v, selected[v]] for v in VARIABLES) / len(VARIABLES)
            trial.update(transport=mass.tolist(), shortlist=shortlist, selected_layers=selected,
                         mean_best_cal_iia=mean)
            trials.append(trial)
    winner = max(trials, key=lambda t: t["mean_best_cal_iia"])
    return dict(layers=layers, variables=list(VARIABLES), cost=cost.tolist(), epsilon=winner["epsilon"],
                trials=trials, full_layer_cal=[dict(variable=v, layer=l, cal_iia=x)
                                               for (v, l), x in scores.items()],
                selected_beta=winner["beta"], shortlist=winner["shortlist"],
                selected_layers=winner["selected_layers"])


def plot_candidates(fit, var, top_ks=(1, 2, 4), strengths=(0.5, 1., 2., 4.)):
    """Yield soft feature gates for calibration, keeping transport ties stable."""
    mass = fit["transport"][VARIABLES.index(var)]
    order = mass.argsort(descending=True, stable=True)
    width = fit["block_size"]
    seen = set()
    for requested in top_ks:
        if requested < 1:
            raise ValueError("PLOT top-k must be positive")
        k = min(requested, len(order))
        if k in seen:
            continue
        seen.add(k)
        selected = order[:k]
        weights = mass[selected]
        selected_mass = weights.sum().item()
        # Match MCQA PLOT: renormalize truncated balanced rows only.
        if fit["beta"] is None:
            weights = weights / selected_mass
        support = torch.zeros_like(mass, dtype=torch.float32)
        support[selected] = weights.float()
        ids = fit.get("block_ids")
        gate = support[ids if ids is not None else torch.arange(fit["hidden_size"]) // width]
        for strength in strengths:
            if not math.isfinite(strength) or strength <= 0:
                raise ValueError("PLOT strengths must be positive and finite")
            yield gate * strength, {
                **({"num_bands": fit["num_bands"]} if "num_bands" in fit else {}),
                "block_size": width, "top_k": k, "block_indices": selected.tolist(),
                "selected_mass": selected_mass, "strength": strength,
                "epsilon": fit["epsilon"], "beta": fit["beta"],
                "signature_mode": fit["signature_mode"],
            }
