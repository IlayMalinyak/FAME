"""Shared transformer backbone (alignment v2).

Re-mixes frozen per-modality encoder outputs through a small transformer that
attends over the *present* modalities of each star. Each modality contributes
one token; missing modalities are masked out of attention.

Spec reference: ``specs/prompts/fixes/alignment_v2_shared_backbone.md``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor


@dataclass
class BackboneConfig:
    """Configuration for the shared transformer backbone.

    The per-modality input projector ``P_in_i: z_i (modality_dim) → token (d_model)``
    is created from ``modality_dims``. A learnable per-modality embedding of
    size ``d_model`` is added to each token before the transformer.

    ``mixing_scale`` (alignment v2.1, spec
    ``specs/prompts/fixes/alignment_v2_1_constrained_mixing.md``) scales the
    per-block residual contribution of attention and MLP. ``mixing_scale=1.0``
    reproduces v2 exactly; ``mixing_scale=0.0`` reduces the backbone to
    "input-projector + modality-embedding + final_norm" (T contributes nothing).
    Each ``_Block`` keeps two scalars (one for attention, one for MLP), both
    initialized at ``mixing_scale``. ``mixing_scale_learnable=True`` registers
    them as learnable parameters (LayerScale-style); otherwise they are fixed
    buffers.
    """
    d_model: int = 256
    n_layers: int = 2
    n_heads: int = 8
    mlp_ratio: float = 4.0
    attn_dropout: float = 0.1
    mlp_dropout: float = 0.1
    norm_eps: float = 1e-5
    mixing_scale: float = 1.0
    mixing_scale_learnable: bool = False
    # Per-modality input dims; keys must match the modalities in the dataset.
    modality_dims: dict[str, int] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Transformer block (pre-norm self-attn + MLP)
# ---------------------------------------------------------------------------

class _Block(nn.Module):
    def __init__(self, cfg: BackboneConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = nn.MultiheadAttention(
            cfg.d_model, cfg.n_heads,
            dropout=cfg.attn_dropout, batch_first=True,
        )
        self.norm2 = nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)
        hidden = int(cfg.d_model * cfg.mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, hidden),
            nn.GELU(),
            nn.Dropout(cfg.mlp_dropout),
            nn.Linear(hidden, cfg.d_model),
            nn.Dropout(cfg.mlp_dropout),
        )
        # v2.1 — per-block residual scale for attention and MLP. Two
        # independent scalars so a future variant can tighten one but not the
        # other. Both initialised at cfg.mixing_scale.
        # Fixed α is a non-persistent buffer (recovered from config at init
        # time), so v2 state_dicts (which predate this knob) load cleanly into
        # v2.1 code. Learnable α is a parameter and is persisted normally.
        alpha_init = float(cfg.mixing_scale)
        if cfg.mixing_scale_learnable:
            self.alpha_attn = nn.Parameter(torch.tensor(alpha_init))
            self.alpha_mlp = nn.Parameter(torch.tensor(alpha_init))
        else:
            self.register_buffer("alpha_attn", torch.tensor(alpha_init), persistent=False)
            self.register_buffer("alpha_mlp", torch.tensor(alpha_init), persistent=False)

    def forward(self, x: Tensor, key_padding_mask: Tensor | None) -> Tensor:
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.alpha_attn * a
        x = x + self.alpha_mlp * self.mlp(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# Backbone: per-modality projector + transformer + per-modality output
# ---------------------------------------------------------------------------

class Backbone(nn.Module):
    """Shared transformer over per-modality tokens.

    Per-modality contract:
        z_i  (B, d_encoder_i)   — frozen encoder output for modality i
            ↓ P_in_i + modality embedding
        token_i  (B, d_model)
            ↓ stack tokens for present modalities into a (B, K, d_model) sequence
            ↓ self-attention with key-padding mask over the K seats
        h_i  (B, d_model)       — per-modality refined token

    The attention mask is keyed by the *seat* of each modality in the canonical
    ordering ``self.modality_names`` (sorted). For each star, seats whose
    modality is absent get key_padding_mask=True so they are ignored by every
    other seat's attention.
    """

    def __init__(self, cfg: BackboneConfig):
        super().__init__()
        if not cfg.modality_dims:
            raise ValueError("BackboneConfig.modality_dims must be non-empty")
        self.cfg = cfg

        self.modality_names: list[str] = sorted(cfg.modality_dims.keys())
        self._mod_to_seat: dict[str, int] = {
            name: i for i, name in enumerate(self.modality_names)
        }

        # Per-modality input projector zip together with a learnable modality
        # embedding so attention can tell tokens apart.
        self.input_projectors = nn.ModuleDict()
        for name in self.modality_names:
            key = name.replace(".", "_")
            self.input_projectors[key] = nn.Sequential(
                nn.LayerNorm(cfg.modality_dims[name], eps=cfg.norm_eps),
                nn.Linear(cfg.modality_dims[name], cfg.d_model),
            )
        self.modality_embedding = nn.Parameter(
            torch.zeros(len(self.modality_names), cfg.d_model)
        )
        nn.init.normal_(self.modality_embedding, std=0.02)

        self.blocks = nn.ModuleList([_Block(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)

    @property
    def d_model(self) -> int:
        return self.cfg.d_model

    def forward(
        self,
        latents: dict[str, Tensor],
        mask: dict[str, Tensor],
    ) -> dict[str, Tensor]:
        """Run the transformer over the present modalities for each star.

        Parameters
        ----------
        latents
            ``{modality_name: (B, d_encoder_i)}``. Modalities absent from this
            dict are treated as fully absent from every star in the batch.
        mask
            ``{modality_name: (B,) bool}`` — per-star presence flags. Stars with
            mask=False contribute a zero token (still occupies a seat for shape
            reasons but is masked out of attention).

        Returns
        -------
        ``{modality_name: (B, d_model)}`` — refined tokens. Only modalities
        listed in ``latents`` are returned. Rows where a modality is absent
        contain transformer output for an all-zeros input (and were masked
        out of attention by other seats), so consumers should re-mask using
        the original ``mask`` dict.
        """
        device = next(iter(latents.values())).device
        B = next(iter(latents.values())).shape[0]
        K = len(self.modality_names)

        # Build (B, K, d_model) sequence with one seat per declared modality.
        # Modalities absent from `latents` get a zero token + masked seat.
        tokens = torch.zeros(B, K, self.cfg.d_model, device=device, dtype=next(self.parameters()).dtype)
        # key_padding_mask=True means "ignore this seat in attention".
        key_padding = torch.ones(B, K, device=device, dtype=torch.bool)

        for name, seat in self._mod_to_seat.items():
            if name not in latents:
                continue
            key = name.replace(".", "_")
            z = latents[name]
            t = self.input_projectors[key](z)
            t = t + self.modality_embedding[seat]
            present = mask[name].to(torch.bool) if name in mask else torch.ones(B, dtype=torch.bool, device=device)
            # Zero out the token for stars where this modality is absent so
            # the transformer doesn't see encoder output for missing data.
            t = t * present.unsqueeze(-1).to(t.dtype)
            tokens[:, seat] = t
            key_padding[:, seat] = ~present

        # Edge case: a star with zero present modalities would mask every seat,
        # which crashes nn.MultiheadAttention (NaN softmax). Force at least one
        # seat unmasked (the first declared modality) for those rows; their
        # output is undefined but those stars are dropped downstream by
        # modality_mask anyway.
        any_present = (~key_padding).any(dim=1)
        if not bool(any_present.all().item()):
            key_padding[~any_present, 0] = False

        x = tokens
        for block in self.blocks:
            x = block(x, key_padding_mask=key_padding)
        x = self.final_norm(x)

        out: dict[str, Tensor] = {}
        for name in latents:
            seat = self._mod_to_seat[name]
            out[name] = x[:, seat]
        return out

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
