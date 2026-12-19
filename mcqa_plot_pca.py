"""PLOT-PCA for the controlled MCQA banks.

Follow the all_variants fit and equal-band partition in the reference MCQA
experiment (mcqa_ot_pca_focus.py and mcqa_experiment/{pca,sites}.py).
"""

import torch

from mcqa_dbm import _check_family, _states


def equal_band_ids(rank, num_bands):
    """Assign contiguous PCs to equal bands, with the remainder at the tail."""
    if rank < 1 or num_bands < 1:
        raise ValueError("PCA rank and band count must be positive")
    count = min(rank, num_bands)
    width, remainder = divmod(rank, count)
    bands = torch.arange(count, dtype=torch.long, device="cpu")
    widths = width + (bands >= count - remainder).long()
    return torch.repeat_interleave(bands, widths)


@torch.no_grad()
def fit_plot_pca(model, train_banks, layer, token_position, rank, batch_size):
    """Return unstandardized, centered SVD directions [site width, retained rank].

    A prompt appearing in multiple families (or on both sides of a pair) counts
    once. Group before collecting states to avoid repeating model forwards.
    """
    if rank is not None and rank < 1:
        raise ValueError("Expected a positive PCA rank cap or None")
    groups = {}
    for var in ("C", "AP", "AT"):
        bank = train_banks[var]
        _check_family(bank, var)
        for i, pair in enumerate(bank["pairs"]):
            if pair.get("split", "train") != "train":
                raise ValueError("PLOT PCA must use only training prompts")
            base = pair["base_prompt"]
            group = groups.setdefault(base, {base: (var, "base", i)})
            group.setdefault(pair["source_prompt"], (var, "source", i))

    # Keep one row per prompt, ordered by factual group and then family.
    prompts = {}
    for group in groups.values():
        for prompt, record in group.items():
            prompts.setdefault(prompt, record)
    if len(prompts) < 2:
        raise ValueError("PLOT PCA needs at least two unique training prompts")

    # Reuse each bank's own padding and unpadded token offsets.
    selections = {}
    for out, (var, side, i) in enumerate(prompts.values()):
        selections.setdefault((var, side), []).append((out, i))
    x = None
    for (var, side), rows in selections.items():
        output_rows, input_rows = map(list, zip(*rows))
        bank = train_banks[var]
        subset = {key: bank[key][input_rows] for key in
                  (f"{side}_input_ids", f"{side}_attention_mask")}
        positions = f"{side}_position_by_id"
        subset[positions] = {k: v[input_rows] for k, v in bank[positions].items()}
        states = _states(model, subset, side, layer, token_position, batch_size)
        states = states.flatten(1).float().cpu()
        if x is None:
            x = states.new_empty(len(prompts), states.size(1))
        x[output_rows] = states

    x -= x.mean(dim=0)
    _, singular, vh = torch.linalg.svd(x, full_matrices=False)
    threshold = max(x.shape) * torch.finfo(singular.dtype).eps * singular.max().item()
    retained = int((singular > threshold).sum())
    if not retained:
        raise ValueError("No nonconstant PLOT PCA directions at this site")
    if rank is not None:
        retained = min(retained, rank)
    return vh[:retained].T.contiguous()
