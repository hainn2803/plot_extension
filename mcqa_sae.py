"""Frozen Gemma Scope JumpReLU residual SAEs for MCQA DBM.

Canonical 16k IDs use the layer-to-average-L0 mapping published under
gemma-scope-2b-pt-res-canonical in SAELens' sae_lens/pretrained_saes.yaml.
The weights are Google NPZs, available through the normal Hugging Face cache.
"""

from functools import lru_cache
import re
from types import SimpleNamespace

import numpy as np
import torch


DEFAULT_RELEASE = "gemma-scope-2b-pt-res-canonical"
DEFAULT_ID_TEMPLATE = "layer_{layer}/width_16k/canonical"
_REPO = "google/gemma-scope-2b-pt-res"
_AVERAGE_L0 = (105, 102, 141, 59, 124, 68, 70, 69, 71, 73, 77, 80, 82,
               84, 84, 78, 78, 77, 74, 73, 71, 70, 72, 75, 73, 116)


def _filename(sae_id):
    match = re.fullmatch(r"layer_(\d+)/width_16k/(canonical|average_l0_\d+)", sae_id)
    if not match or int(match[1]) >= len(_AVERAGE_L0):
        raise ValueError(f"Expected a Gemma Scope 2B 16k residual SAE ID, got {sae_id}")
    layer = int(match[1])
    folder = f"average_l0_{_AVERAGE_L0[layer]}" if match[2] == "canonical" else match[2]
    return f"layer_{layer}/width_16k/{folder}/params.npz"


class _JumpReLU(torch.nn.Module):
    """Gemma Scope residual encoder without input centering, affine decoder."""

    def __init__(self, weights):
        super().__init__()
        for key in ("W_enc", "W_dec", "b_enc", "b_dec", "threshold"):
            array = weights[key] if key in weights else weights[key.lower()]
            self.register_buffer(key, torch.as_tensor(array, dtype=torch.float32))
        if "scaling_factor" in weights and not np.allclose(weights["scaling_factor"], 1):
            raise ValueError("Unexpected Gemma Scope scaling factor")
        h, f = self.W_enc.shape
        if (self.W_dec.shape != (f, h) or self.b_dec.shape != (h,)
                or self.b_enc.shape != (f,) or self.threshold.shape != (f,)):
            raise ValueError("Inconsistent Gemma Scope parameter shapes")
        self.cfg = SimpleNamespace(d_in=h, d_sae=f)

    def encode(self, x):
        pre = x @ self.W_enc + self.b_enc
        return torch.relu(pre) * (pre > self.threshold)

    def decode(self, z):
        return z @ self.W_dec + self.b_dec


@lru_cache(maxsize=3)
def load_sae(release, sae_id, device):
    """Share dictionaries among sites on a layer. C/AP/AT have separate masks."""
    from huggingface_hub import hf_hub_download

    if release not in (DEFAULT_RELEASE, _REPO):
        raise ValueError(f"Unsupported SAE release {release}, expected {DEFAULT_RELEASE}")
    path = hf_hub_download(repo_id=_REPO, filename=_filename(sae_id))
    with np.load(path, allow_pickle=False) as weights:
        sae = _JumpReLU(weights)
    if (sae.cfg.d_in, sae.cfg.d_sae) != (2304, 16384):
        raise ValueError(f"Unexpected dimensions in {sae_id}")
    return sae.eval().requires_grad_(False).to(device)


class SaeSite:
    """Apply one frozen dictionary independently at each token in site order."""

    def __init__(self, sae, n_tokens):
        if n_tokens < 1:
            raise ValueError("A site needs at least one token")
        self.sae = sae.eval().requires_grad_(False)
        self.n_tokens = n_tokens
        self.hidden_dim = n_tokens * sae.cfg.d_in
        self.feature_dim = n_tokens * sae.cfg.d_sae
        # Gemma Scope tensors are float32, including for BF16 model forwards.
        weight = next(iter(sae.parameters()), None)
        if weight is None:
            weight = next(sae.buffers())
        self.device, self.dtype = weight.device, weight.dtype

    def encode(self, x):
        if x.ndim != 2 or x.shape[1] != self.hidden_dim:
            raise ValueError(f"Expected flattened site states [batch, {self.hidden_dim}]")
        tokens = x.to(self.device, self.dtype).reshape(-1, self.sae.cfg.d_in)
        return self.sae.encode(tokens).reshape(len(x), self.feature_dim)

    def _decode(self, z):
        tokens = z.reshape(-1, self.sae.cfg.d_sae)
        return self.sae.decode(tokens).reshape(len(z), self.hidden_dim)

    def delta(self, base, source, gate):
        if base.shape != source.shape or gate.shape not in (
                (self.feature_dim,), (len(base), self.feature_dim)):
            raise ValueError("SAE state or gate dimensions do not match this site")
        z_base = self.encode(base)
        z_source = self.encode(source)
        mixed = z_base + gate.to(z_base) * (z_source - z_base)
        # Subtracting the base reconstruction preserves its residual and
        # cancels the decoder bias. The gate stays differentiable in training.
        return (self._decode(mixed) - self._decode(z_base)).to(base)

    def patch(self, base, source, gate):
        return base + self.delta(base, source, gate)

    def handle(self, gate):
        return SaeHandle(self, gate)


class SaeHandle:
    """A fixed DBM gate. All replay/restoration paths must encode each state."""

    def __init__(self, site, gate):
        if gate.shape != (site.feature_dim,) or not ((gate == 0) | (gate == 1)).all():
            raise ValueError("A saved DBM SAE mask must be binary with one entry per feature")
        self.site = site
        self.device = site.device
        self.gate = gate.detach().to(self.device, torch.bool)
        self.selected = self.gate.nonzero(as_tuple=True)[0]
        self.shape = (site.hidden_dim, max(1, len(self.selected)))

    def project(self, x):
        if not len(self.selected):
            # A single zero coordinate supports a bias-only readout.
            return x.new_zeros((len(x), 1), dtype=torch.float32, device=self.device)
        return self.site.encode(x).index_select(1, self.selected).float()

    def delta(self, base, source):
        return self.site.delta(base, source, self.gate)


def load_sae_handle(checkpoint, device):
    """Rebuild the nonlinear handle from a saved gate and dictionary ID."""
    sae_id = checkpoint["sae_id"]
    if "layer" in checkpoint and not sae_id.startswith(f"layer_{checkpoint['layer']}/"):
        raise ValueError("SAE layer does not match the checkpoint")
    sae = load_sae(checkpoint["sae_release"], sae_id, device)
    pos = checkpoint["token_position"]
    return SaeSite(sae, len(pos) if isinstance(pos, list) else 1).handle(checkpoint["gate"])
