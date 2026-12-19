"""Two-stage PLOT for controlled MCQA intervention families.

Adapted from plot_extension_addition/addition_plot.py and the MCQA
experiments in jchang153/causal-abstractions-ot. Rows are C, AP, AT.
Stage A columns are layers. Stage B columns are feature blocks at a site.
"""

import math
import warnings

import torch
import torch.nn.functional as F


VARIABLES = ("C", "AP", "AT")


def _transport(cost, epsilon, beta=None):
    """Log-domain Sinkhorn with fixed uniform rows and optional neural KL relaxation."""
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("PLOT epsilon must be positive and finite")
    if beta is not None and (not math.isfinite(beta) or beta <= 0):
        raise ValueError("PLOT beta must be positive and finite")
    if cost.ndim != 2 or min(cost.shape) < 1 or not torch.isfinite(cost).all():
        raise ValueError("Expected a nonempty finite PLOT cost matrix")
    n_rows, n_cols = cost.shape
    log_k = -cost.double() / epsilon
    log_p = -math.log(n_rows)
    log_q = -math.log(n_cols)
    rho = 1.0 if beta is None else beta / (epsilon + beta)
    # Centering the log column scaling does not affect the next row-normalized
    # coupling. It removes a slow common shift for large neural KL penalties.
    log_v = log_k.new_zeros(n_cols)
    for _ in range(5000):
        log_u = log_p - torch.logsumexp(log_k + log_v, dim=1)
        log_v_next = rho * (log_q - torch.logsumexp(log_k + log_u[:, None], dim=0))
        log_v_next -= log_v_next.mean()
        if (log_v_next - log_v).abs().max().item() < 1e-11:
            return (log_u[:, None] + log_k + log_v).exp()
        log_v = log_v_next
    raise ValueError("PLOT Sinkhorn did not converge")


def _family_signature(delta, groups, n_groups):
    """Center and normalize the mean label change over each group."""
    sums = delta.new_zeros(delta.shape[0], n_groups, delta.shape[-1])
    sums.index_add_(1, groups, delta)
    return F.normalize(sums - sums.mean(dim=-1, keepdim=True), dim=-1)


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
              resume=None, save_progress=None):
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
    n_sites = (hidden_size + block_size - 1) // block_size
    block_ids = torch.arange(hidden_size) // block_size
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
    """Select Stage A beta by full-layer CAL IIA and retain all shortlisted layers."""
    if (cost.shape != (len(VARIABLES), len(layers)) or not layers
            or len(set(layers)) != len(layers) or top_k < 1 or not betas):
        raise ValueError("Invalid coarse layer grid")
    scores, trials = {}, []
    for beta in betas:
        if beta is None:
            raise ValueError("Stage A requires one-sided UOT")
        mass = _transport(cost, epsilon, beta)
        shortlist, best = {}, []
        for var, row in zip(VARIABLES, mass):
            order = row.argsort(descending=True, stable=True)[:top_k]
            shortlist[var] = [layers[i] for i in order.tolist()]
            for layer in shortlist[var]:
                if (var, layer) not in scores:
                    score = float(full_layer_iia(var, layer))
                    if not 0 <= score <= 1:
                        raise ValueError("Invalid full-layer CAL IIA")
                    scores[var, layer] = score
            best.append(max(scores[var, layer] for layer in shortlist[var]))
        trials.append(dict(beta=beta, transport=mass.tolist(), shortlist=shortlist,
                           mean_best_cal_iia=sum(best) / len(best)))
    winner = max(trials, key=lambda t: t["mean_best_cal_iia"])
    return dict(layers=layers, variables=list(VARIABLES), cost=cost.tolist(), epsilon=epsilon,
                trials=trials, full_layer_cal=[dict(variable=v, layer=l, cal_iia=x)
                                               for (v, l), x in scores.items()],
                selected_beta=winner["beta"], shortlist=winner["shortlist"])


def plot_candidates(fit, var, top_ks=(4,), strengths=(0.5, 1., 2., 4., 8., 16.)):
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
        gate = support[torch.arange(fit["hidden_size"]) // width]
        for strength in strengths:
            if not math.isfinite(strength) or strength <= 0:
                raise ValueError("PLOT strengths must be positive and finite")
            yield gate * strength, {
                "block_size": width, "top_k": k, "block_indices": selected.tolist(),
                "selected_mass": selected_mass, "strength": strength,
                "epsilon": fit["epsilon"], "beta": fit["beta"],
                "signature_mode": fit["signature_mode"],
            }
