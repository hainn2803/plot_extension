"""MCQA mask operations for PLOT and desiderata-based masking (DBM).

Training uses the Addition DBM schedule with the MCQA output objective and
sites. AP's four option-color states are flattened in token order just as
they are in the joint MCQA DAS patch, readout, and recipient evaluator.
"""

import math

import torch
import torch.nn.functional as F

from mcqa_gradual_das import (
    answer_label_ids, answer_logits, collect_joint_token_states_in_single_layer,
    collect_layer_states, output_iia, output_label_ids, output_targets, set_seed,
)


def slice_mask_bank(bank, idx):
    """Select the base inputs and unpadded token offsets for one batch."""
    return {
        "base_input_ids": bank["base_input_ids"][idx],
        "base_attention_mask": bank["base_attention_mask"][idx],
        "base_position_by_id": {k: v[idx] for k, v in bank["base_position_by_id"].items()},
    }


def _states(model, bank, side, layer, token_position, batch_size):
    collect = (collect_joint_token_states_in_single_layer if isinstance(token_position, list)
               else collect_layer_states)
    return collect(model, bank[f"{side}_input_ids"], bank[f"{side}_attention_mask"],
                   bank[f"{side}_position_by_id"], layer, token_position, batch_size)


def collect_source_states(model, bank, layer, token_position, batch_size):
    return _states(model, bank, "source", layer, token_position, batch_size)


def _check_family(bank, variable):
    if variable not in ("C", "AP", "AT"):
        raise ValueError(f"Invalid MCQA variable {variable}")
    if "pair_types" in bank and any(t != f"{variable}_only" for t in bank["pair_types"]):
        raise ValueError(f"Expected controlled {variable}_only pairs")


@torch.no_grad()
def fit_pca(observations, rank):
    """Top centered PCs, capped by numerical rank, returned as [width, rank].

    Diagonalizing the smaller Gram matrix avoids allocating a 9216 x 9216
    covariance for joint AP. Use float64 so the small eigenvalues are usable.
    """
    if (rank is not None and rank < 1) or observations.ndim != 2 or len(observations) < 2:
        raise ValueError("PCA needs positive rank and at least two observations")
    x = observations.to(device="cpu", dtype=torch.float64, copy=True)
    x -= x.mean(0)
    wide = x.size(1) > x.size(0)
    values, vectors = torch.linalg.eigh(x @ x.T if wide else x.T @ x)
    tolerance = values[-1] * max(x.shape) * torch.finfo(values.dtype).eps
    k = int((values > tolerance).sum())
    if rank is not None:
        k = min(rank, k)
    if not k:
        raise ValueError("No nonconstant PCA directions at this site")
    u = vectors[:, -k:].flip(1)
    if wide:
        u = (x.T @ u) / values[-k:].flip(0).sqrt()
    # Fix the irrelevant sign ambiguity for reproducible saved coordinates.
    u *= u[u.abs().argmax(0), torch.arange(k)].sign()
    return u.float().contiguous()


@torch.no_grad()
def fit_site_pca(model, train_banks, layer, token_position, rank, batch_size):
    """Pool base and source states from all controlled TRAIN families."""
    observations = []
    for var in ("C", "AP", "AT"):
        bank = train_banks[var]
        _check_family(bank, var)
        for side in ("base", "source"):
            states = _states(model, bank, side, layer, token_position, batch_size)
            observations.append(states.flatten(1))
    return fit_pca(torch.cat(observations), rank)


@torch.no_grad()
def fit_dbm_pca(model, train_bank, variable, layer, token_position, rank, batch_size):
    """Match upstream DBM PCABasis.fit at the prescribed MCQA token site.

    Only the SVD inputs are standardized. At patch time the directions
    project raw residual differences, as in the reference implementation.
    """
    _check_family(train_bank, variable)
    base, source = [
        _states(model, train_bank, side, layer, token_position, batch_size)
        .flatten(1).detach().cpu().float()
        for side in ("base", "source")
    ]
    if base.shape != source.shape or not len(base) or (rank is not None and rank < 1):
        raise ValueError("Expected paired TRAIN states and a positive PCA rank")
    # Preserve upstream ordering, including the last partial batch.
    x = torch.cat([part for pair in zip(base.split(batch_size), source.split(batch_size))
                   for part in pair])
    std = x.std(dim=0, unbiased=True).clamp_min(1e-6)
    standardized = (x - x.mean(dim=0)) / std
    limit = min(len(x) - 1, x.size(1))
    k = limit if rank is None else min(rank, limit)
    # The reference uses a shape bound even for repeated or low-rank states.
    vh = torch.linalg.svd(standardized, full_matrices=False).Vh
    return vh[:k].T.contiguous()


def run_mask_intervention(model, bank, source_states, gate, layer, output_ids,
                          token_position, components=None):
    """One differentiable forward with native, PCA or SAE gates, optionally per row."""
    device = next(model.parameters()).device
    ids = bank["base_input_ids"].to(device)
    mask = bank["base_attention_mask"].to(device)
    rows = torch.arange(len(ids), device=device)
    offsets = (mask == 0).sum(1)
    by_id = bank["base_position_by_id"]
    if isinstance(token_position, list):
        positions = offsets[:, None] + torch.stack([by_id[k] for k in token_position], 1).to(device)
        rows = rows[:, None]
    else:
        positions = offsets + by_id[token_position].to(device)
    donor = source_states.to(device=device, dtype=torch.float32).flatten(1)
    gate = gate.to(device=device, dtype=torch.float32)
    width = donor.shape[1]
    is_sae = hasattr(components, "patch")
    if is_sae:
        width = components.feature_dim
    elif components is not None:
        if components.ndim != 2 or components.size(0) != width:
            raise ValueError("PCA components must match flattened token states")
        components = components.to(device=device, dtype=torch.float32)
        width = components.size(1)
    if len(donor) != len(ids) or gate.shape not in ((width,), (len(ids), width)):
        raise ValueError("Expected one source per base and gate [features] or [batch, features]")

    def patch(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        base = hidden[rows, positions].float()
        flat = base.flatten(1)
        # PCA centering cancels in the difference. Keep the residual outside
        # the retained subspace intact, including when every PC is selected.
        if is_sae:
            patched = components.patch(flat, donor, gate)
        elif components is None:
            patched = flat + (donor - flat) * gate
        else:
            patched = flat + (((donor - flat) @ components) * gate) @ components.T
        updated = hidden.clone()
        updated[rows, positions] = patched.reshape_as(base).to(hidden.dtype)
        return (updated, *output[1:]) if isinstance(output, tuple) else updated

    handle = model.model.layers[layer].register_forward_hook(patch)
    try:
        outputs = model.model(input_ids=ids, attention_mask=mask,
                              position_ids=(mask.long().cumsum(-1) - 1).clamp(min=0),
                              use_cache=False, return_dict=True)
        return answer_logits(model, outputs, mask, output_ids)
    finally:
        handle.remove()


@torch.no_grad()
def gate_to_basis(gate, components=None):
    """Factor the patch operator as Q Q^T for the existing MCQA evaluator."""
    gate = gate.float()
    if gate.ndim != 1 or not torch.isfinite(gate).all() or (gate < 0).any():
        raise ValueError("Expected a finite nonnegative 1D gate")
    selected = torch.where(gate > 0)[0]
    if components is not None:
        if components.ndim != 2 or components.shape[1] != gate.numel():
            raise ValueError("PCA components must match the gate width")
        if not len(selected):
            return gate.new_zeros((components.shape[0], 1))
        return components.to(gate)[:, selected] * gate[selected].sqrt()
    # A null column permits a bias-only readout for an empty hard mask.
    basis = gate.new_zeros((gate.numel(), max(1, len(selected))))
    basis[selected, torch.arange(len(selected), device=gate.device)] = gate[selected].sqrt()
    return basis


@torch.no_grad()
def mask_accuracy(model, tokenizer, bank, source_states, gate, layer, token_position,
                  variable, batch_size, output_space="full", components=None):
    """Compute direct CAL IIA without storing all full-vocabulary logits."""
    output_ids = output_label_ids(answer_label_ids(tokenizer), output_space)
    target = bank["intervention_targets"][f"Y_after_{variable}_intervene"]
    if not len(target) or len(target) != len(bank["base_input_ids"]):
        raise ValueError("Invalid calibration target count")
    correct = 0
    for start in range(0, len(target), batch_size):
        ix = slice(start, start + batch_size)
        logits = run_mask_intervention(model, slice_mask_bank(bank, ix), source_states[ix],
                                       gate, layer, output_ids, token_position, components)
        correct += round(output_iia(logits, target[ix], tokenizer, output_space) * len(logits))
        del logits
    return correct / len(target)


def hard_mask(logits, top_k=None):
    """Rank the complete site, including all four AP positions, with reproducible ties."""
    if top_k is None:
        return logits > 0
    if logits.ndim != 1 or type(top_k) is not int or not 1 <= top_k <= logits.numel():
        raise ValueError(f"Expected 1 <= DBM top-k <= {logits.numel()}, got {top_k}")
    order = logits.detach().argsort(descending=True, stable=True)
    return torch.zeros_like(logits, dtype=torch.bool).index_fill_(0, order[:top_k], True)


def training_mask(logits, temperature, top_k=None):
    """For fixed budgets use a binary forward pass and a sigmoid straight-through gradient."""
    soft = torch.sigmoid(logits / temperature)
    if top_k is None:
        return soft
    return hard_mask(logits, top_k).to(soft.dtype) + (soft - soft.detach())


def train_dbm(model, tokenizer, train_bank, validation_bank, layer, variable, token_position,
              epochs, lr, train_batch_size, eval_batch_size, seed, *, output_space="full",
              regularization_coefficient=0., components=None,
              temperature_start=1., temperature_end=.01, top_k=None,
              source_states=None, build_basis=True):
    """Learn one independent DBM gate and select the best hard-mask CAL epoch."""
    _check_family(train_bank, variable)
    _check_family(validation_bank, variable)
    if min(epochs, train_batch_size, eval_batch_size) < 1:
        raise ValueError("Epochs and batch sizes must be positive")
    if not all(math.isfinite(x) and x > 0 for x in (lr, temperature_start, temperature_end)):
        raise ValueError("Learning rate and temperatures must be finite and positive")
    if not math.isfinite(regularization_coefficient) or regularization_coefficient < 0:
        raise ValueError("DBM regularization must be finite and nonnegative")
    if top_k is not None and regularization_coefficient:
        raise ValueError("Top-k DBM requires zero sparsity penalty")
    n = len(train_bank["base_input_ids"])
    if not n:
        raise ValueError("DBM training bank is empty")
    set_seed(seed)
    model.eval().requires_grad_(False)
    device = next(model.parameters()).device
    if source_states is None:
        source_states = tuple(collect_source_states(model, bank, layer, token_position, eval_batch_size)
                              for bank in (train_bank, validation_bank))
    train_source, cal_source = source_states
    labels = answer_label_ids(tokenizer)
    output_ids = output_label_ids(labels, output_space)
    targets = train_bank["intervention_targets"][f"Y_after_{variable}_intervene"]
    is_sae = hasattr(components, "patch")
    if is_sae:
        width = components.feature_dim
    elif components is None:
        width = train_source.flatten(1).size(1)
    else:
        components = components.to(device)
        width = components.size(1)
    initial = torch.zeros(width, dtype=torch.float32)
    if top_k is not None:
        # Break initial ties without systematically choosing the first AP token or first PCs.
        initial.uniform_(-1e-6, 1e-6, generator=torch.Generator().manual_seed(seed))
    mask_logits = torch.nn.Parameter(initial.to(device))
    optimizer = torch.optim.AdamW([mask_logits], lr=lr, weight_decay=0.)
    total_steps = epochs * math.ceil(n / train_batch_size)
    step = 0
    best_iia = -1.
    history = []
    for epoch in range(1, epochs + 1):
        order = torch.randperm(n, generator=torch.Generator().manual_seed(seed + epoch))
        total_loss = 0.
        for ix in order.split(train_batch_size):
            step += 1
            fraction = step / total_steps
            temperature = (1 - fraction) * temperature_start + fraction * temperature_end
            optimizer.zero_grad(set_to_none=True)
            gate = training_mask(mask_logits, temperature, top_k)
            logits = run_mask_intervention(model, slice_mask_bank(train_bank, ix), train_source[ix],
                                           gate, layer, output_ids, token_position, components)
            target = output_targets(targets[ix], labels, output_space, device)
            loss = F.cross_entropy(logits, target) + regularization_coefficient * gate.mean()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(ix)
            del logits

        if not math.isfinite(total_loss) or not torch.isfinite(mask_logits).all():
            raise FloatingPointError(f"Nonfinite DBM training at {variable} L{layer} epoch {epoch}")
        hard = hard_mask(mask_logits.detach(), top_k)
        iia = mask_accuracy(model, tokenizer, validation_bank, cal_source, hard, layer,
                            token_position, variable, eval_batch_size, output_space, components)
        count = int(hard.sum())
        history.append(dict(epoch=epoch, loss=total_loss / n, cal_iia=iia,
                            selected_feature_count=count, temperature=temperature))
        print(f"[DBM {variable} L{layer} epoch {epoch:02d}] loss={total_loss / n:.4f} "
              f"cal_iia={iia:.4f} width={count}", flush=True)
        if iia > best_iia:
            best_iia, best_epoch = iia, epoch
            best_logits = mask_logits.detach().cpu().clone()

    gate = hard_mask(best_logits, top_k)
    basis = None
    if build_basis and not is_sae:
        basis = gate_to_basis(gate, components.cpu() if components is not None else None)
    return dict(method="dbm", variable=variable, layer=layer, token_position=token_position,
                basis=basis, gate=gate, subspace_dim=int(gate.sum()), mask_logits=best_logits,
                selected_feature_count=int(gate.sum()), best_epoch=best_epoch, seed=seed,
                cal_iia=best_iia, history=history, output_space=output_space,
                **({"dbm_top_k": top_k} if top_k is not None else {}))
