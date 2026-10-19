"""
Residual masked-reconstruction SSL head for the latent alignment backbone.

Motivation
----------
In the astro_perceiver alignment model the **shared** stream is supervised by
VICReg (cross-modal invariance + variance/covariance + smoothness) and the
**residual** stream is supervised ONLY by the per-modality catalog regression
(`modality_specific_targets`). That regression is gated by `m & ~isnan(label)`,
so on a star with a modality present but no catalog label the residual head gets
**zero gradient** — and a single-modality (n==1) star gets zero alignment
gradient too (no cross-modal pair exists).

This module adds a self-supervised objective that is defined for *every* present
modality regardless of label and regardless of how many modalities the star has:
mask a fraction of the cached unimodal feature dims, push the corrupted vector
through the (shared) backbone, and reconstruct the masked dims **from the
residual token only**. The reconstruction target is the *fixed cached `z_i`*
(frozen upstream encoder output) — a constant target, so collapse is impossible
and no stop-gradient bookkeeping is needed.

The decoder is intentionally attached to the *loss module* by the trainer so it
is checkpointed (loss_module.state_dict) and optimized (loss_module.parameters)
with zero extra plumbing. The masking + (optional second) backbone pass are
orchestrated in `train_one_step`, because the second pass needs the backbone.

Two trainer-selected variants (see `recon.mode` in the config):
  * ``two_pass``   (#2) — clean pass feeds VICReg + supervision; a SECOND masked
    pass feeds recon only. The shared/VICReg path never sees masked input.
  * ``single_pass`` (#3) — one masked pass feeds everything. Cheaper, but the
    shared space sees corrupted input; the experiment is whether that matters.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


def mask_features(
    latents: dict[str, Tensor], mask_ratio: float,
    generator: torch.Generator | None = None,
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    """Zero-mask a random ``mask_ratio`` fraction of each modality's input dims.

    Parameters
    ----------
    latents : {modality: [B, d_i]}  cached frozen features (on device).
    mask_ratio : fraction of feature dims to corrupt (per-sample, per-dim).

    Returns
    -------
    masked_latents : {modality: [B, d_i]}  copy with masked dims set to 0.
    masked_dims    : {modality: [B, d_i] bool}  True where a dim was masked
                     (the positions the recon loss is scored on).
    """
    masked_latents: dict[str, Tensor] = {}
    masked_dims: dict[str, Tensor] = {}
    for mod, x in latents.items():
        if generator is not None:
            rnd = torch.rand(x.shape, generator=generator, device=x.device)
        else:
            rnd = torch.rand_like(x)
        md = rnd < mask_ratio                       # True = masked
        masked_latents[mod] = x.masked_fill(md, 0.0)
        masked_dims[mod] = md
    return masked_latents, masked_dims


class ReconDecoder(nn.Module):
    """Per-modality MLP that reconstructs cached ``z_i`` from the residual token.

    One decoder per modality (input feature dims differ across modalities).
    ``d_res -> hidden -> d_i``.
    """

    def __init__(self, modality_dims: dict[str, int], d_res: int,
                 hidden: int = 256):
        super().__init__()
        self.decoders = nn.ModuleDict()
        for mod_name, d_i in modality_dims.items():
            key = mod_name.replace(".", "_")
            self.decoders[key] = nn.Sequential(
                nn.Linear(d_res, hidden),
                nn.GELU(),
                nn.Linear(hidden, d_i),
            )

    def forward_loss(
        self,
        residual_tokens: dict[str, Tensor],
        target_latents: dict[str, Tensor],
        mask: dict[str, Tensor],
        masked_dims: dict[str, Tensor],
    ) -> Tensor:
        """Masked-MSE reconstruction loss, averaged over present modalities.

        Scored only on (present star) x (masked dim) positions, against the
        clean cached features ``target_latents``.
        """
        device = next(iter(residual_tokens.values())).device
        total = torch.zeros((), device=device)
        n = 0
        for mod_name, r in residual_tokens.items():
            key = mod_name.replace(".", "_")
            if key not in self.decoders:
                continue
            m = mask.get(mod_name)
            tgt = target_latents.get(mod_name)
            md = masked_dims.get(mod_name)
            if m is None or tgt is None or md is None:
                continue
            if int(m.sum()) == 0:
                continue
            pred = self.decoders[key](r)                 # [B, d_i]
            sel = (m.unsqueeze(-1) & md).float()          # present & masked
            denom = sel.sum().clamp_min(1.0)
            se = ((pred - tgt) ** 2) * sel
            total = total + se.sum() / denom
            n += 1
        return total / max(n, 1)
