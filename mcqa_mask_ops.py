"""Shared readout and intervention operations for linear and SAE handles."""

import torch


def project(states, basis):
    if torch.is_tensor(basis):
        return states @ basis
    # Bound temporary SAE activations on joint four-token readout banks.
    return torch.cat([basis.project(batch) for batch in states.split(32)])


def swap_delta(base, source, basis):
    if torch.is_tensor(basis):
        return ((source - base) @ basis) @ basis.T
    # SAE codes are nonlinear. Encode each state separately and preserve
    # the recipient's reconstruction residual.
    if base.shape != source.shape:
        raise ValueError("Mask swap requires matching base/source shapes")
    return torch.cat([basis.delta(b, s) for b, s in zip(base.split(32), source.split(32))])


def load_basis(checkpoint, device):
    if checkpoint.get("feature_basis") == "sae":
        from mcqa_sae import load_sae_handle
        return load_sae_handle(checkpoint, device)
    return checkpoint["basis"].float().to(device)
