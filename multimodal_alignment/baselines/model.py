"""Vanilla-supervised multimodal model: raw data -> label, no pretraining.

The control for the whole pipeline. Deliberately GENERIC: a plain patch-embed +
transformer encoder per modality, concatenated and fed to an MLP head, trained
end to end on the downstream label. No unimodal pretraining, no alignment, no
VICReg, no reconstruction, and none of the project's bespoke encoder machinery
(no Astroconformer, no CNN/mixer split, no SpectralViT).

Why generic rather than architecture-matched: reusing the encoders' own stacks
made the baseline ~875M parameters (LAMOST's SpectralViT alone is 615M) to train
from scratch on 196k stars, and it would have entangled "does pretraining help"
with "is this specific architecture trainable from scratch at this data scale".
A standard transformer is the usual reference point in the SSL literature and
keeps the comparison about the TRAINING REGIME.

What is still held fixed on purpose: the INPUT REPRESENTATION. Each modality is
fed the same preprocessed channels the frozen encoders were trained on (LC:
flux_std, flux_med, proxy_long, proxy_mid, ACF, LS; spectra: continuum-normalized
flux) -- see ``baselines/transforms.py``. That is about what information the
model can see, not about architecture, so matching it keeps the comparison fair
in the one dimension that matters.

Missing modalities are zero-filled and flagged, exactly as the alignment
backbone treats them.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

# Aim for roughly this many tokens per modality regardless of raw length, so a
# 21,600-sample light curve and a 4,096-pixel spectrum cost about the same.
TARGET_TOKENS = 256


def _patch_size(seq_len: int, target_tokens: int = TARGET_TOKENS) -> int:
    return max(1, int(round(seq_len / target_tokens)))


class VanillaModalityEncoder(nn.Module):
    """Conv patch-embed -> learned positional embedding -> transformer -> pool.

    A standard 1-D vision-transformer stem. Nothing modality-specific beyond the
    input channel count and patch size implied by the sequence length.
    """

    def __init__(self, in_channels: int, seq_len: int, d_model: int = 256,
                 n_heads: int = 8, n_layers: int = 4, ffn_mult: int = 4,
                 dropout: float = 0.1, out_dim: int = 256):
        super().__init__()
        self.patch = _patch_size(seq_len)
        self.n_tokens = max(1, seq_len // self.patch)
        self.embed = nn.Conv1d(in_channels, d_model,
                               kernel_size=self.patch, stride=self.patch)
        self.pos = nn.Parameter(torch.zeros(1, self.n_tokens, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * ffn_mult,
            dropout=dropout, activation="gelu", batch_first=True,
            norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.proj = nn.Linear(d_model, out_dim)
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T] -> tokens [B, n_tokens, d_model]
        h = self.embed(x).transpose(1, 2)
        h = h[:, :self.n_tokens] + self.pos[:, :h.shape[1]]
        h = self.transformer(h)
        return self.proj(self.norm(h).mean(dim=1))


class SupervisedMultimodalModel(nn.Module):
    """Raw multimodal inputs -> quantile prediction of one scalar label.

    Parameters
    ----------
    shapes : {modality: (in_channels, seq_len)}
        Real per-modality tensor shapes coming out of the dataset.
    n_quantiles : int
        5 for the activity task -- (0.025, 0.16, 0.5, 0.84, 0.975), matching the
        pipeline arms so CQR conformalization and the metric are identical.
    """

    def __init__(self, shapes: dict[str, tuple[int, int]], d_model: int = 256,
                 n_heads: int = 8, n_layers: int = 4, d_embed: int = 256,
                 hidden: int = 512, dropout: float = 0.1, n_quantiles: int = 5):
        super().__init__()
        self.modalities = sorted(shapes)
        self.encoders = nn.ModuleDict({
            m: VanillaModalityEncoder(
                in_channels=shapes[m][0], seq_len=shapes[m][1], d_model=d_model,
                n_heads=n_heads, n_layers=n_layers, dropout=dropout,
                out_dim=d_embed)
            for m in self.modalities})
        self.d_embed = d_embed
        self.n_quantiles = n_quantiles
        # +len(modalities) presence bits: without them the head cannot tell a
        # genuinely zero embedding from an absent modality.
        in_dim = d_embed * len(self.modalities) + len(self.modalities)
        self.head = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, n_quantiles))

    def embed(self, modalities: dict, mask: dict) -> torch.Tensor:
        """The pre-head representation: per-modality embeddings concatenated with
        the presence bits, ``[B, n_mod * d_embed + n_mod]``.

        Split out of ``forward`` so the trained model can be FROZEN and probed
        with the same ridge sweep as the alignment encoders -- the supervised
        baseline then sits on identical footing (one frozen representation, a
        linear readout at varying n_train) instead of on a separate axis.
        """
        embs, bits = [], []
        # Batch size comes from the MASK, never from the modality tensors. The
        # collate emits None for any modality absent across the whole batch, so a
        # batch in which every star failed to load every modality has all-None
        # `modalities` -- and `next(t for t in modalities.values() ...)` then
        # raised StopIteration and killed the run (job 152741). The masks are
        # always full-length, so this cannot fail. Such a batch now produces
        # all-zero embeddings with all-zero presence bits, which is exactly what
        # "nothing was observed for these stars" should look like to the head.
        B = next(iter(mask.values())).shape[0]
        # Device comes from the PARAMETERS, not the batch. Taking it from the
        # batch leaves CPU inputs against CUDA weights, which under autocast
        # surfaces as a confusing "Input type (float) and bias type (BFloat16)".
        device = next(self.parameters()).device
        for m in self.modalities:
            x, present = modalities.get(m), mask[m].to(device)
            if x is None:
                embs.append(torch.zeros(B, self.d_embed, device=device))
            else:
                e = self.encoders[m](x.to(device))
                # Zero absent rows so a padded input cannot leak through.
                embs.append(e * present.unsqueeze(-1).to(e.dtype))
            bits.append(present.float().unsqueeze(-1).to(device))
        return torch.cat(embs + bits, dim=-1)

    def forward(self, modalities: dict, mask: dict) -> torch.Tensor:
        return self.head(self.embed(modalities, mask))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def describe(self) -> str:
        rows = [f"  {m:8s} patch={self.encoders[m].patch:5d} "
                f"tokens={self.encoders[m].n_tokens:4d} "
                f"params={sum(p.numel() for p in self.encoders[m].parameters()):,}"
                for m in self.modalities]
        head = sum(p.numel() for p in self.head.parameters())
        return ("\n".join(rows) + f"\n  {'head':8s} params={head:,}"
                f"\n  TOTAL {self.num_parameters():,}")


# Shapes the dataset actually emits, verified against baselines/transforms.py.
# Passed explicitly rather than probed so a silent preprocessing change shows up
# as a shape error instead of a quietly rebuilt model.
DEFAULT_SHAPES = {
    "kepler": (6, 21600),
    "tess": (4, 1000),
    "lamost": (1, 4096),
    "apogee": (1, 8576),
    "galah": (1, 14420),
    "gaia": (1, 340),
}
