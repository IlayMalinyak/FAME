"""Dual-stream backbone with shared latents (alignment v3).

Splits each modality's frozen encoder output ``z_i`` into two architectural
branches:

- **Branch 1 (modality-specific, ``r_i``):** per-modality residual MLP stack
  with shared weights. No attention. By construction, ``r_i`` depends only on
  ``z_i`` — there is no information path from any other modality.
- **Branch 2 (cross-modal, ``s_i``):** a fixed-size learnable latent array
  ``L`` (shape ``K × d_lat``) mediates all cross-modal exchange. The encoder
  has the latents query the present-modality tokens; the decoder has each
  modality query the latents to read out its ``s_i``.

This caps the cross-modal channel capacity at ``K × d_lat``, which is what
v2's free self-attention failed to do. The architecture is **loss-agnostic**:
Supervised, JEPA, VICReg all consume ``(s_i, r_i)`` via the same
``AlignmentOutput`` contract.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class LatentBackboneConfig:
    """Configuration for the dual-stream + latent backbone (v3).

    Capacity of the cross-modal channel = ``K * d_lat``. Default 4 × 32 = 128.
    """
    d_model: int = 256          # per-modality token width
    # Branch 1 — per-modality residual MLP stack
    L_mod: int = 2              # number of MLP blocks per modality
    # Branch 2 — latents + encoder + decoder
    K: int = 4                  # number of latent tokens
    d_lat: int = 32             # latent token width (= cross-modal channel granularity)
    L_enc: int = 2              # encoder cross-attn depth (latents query tokens)
    L_dec: int = 1              # decoder cross-attn depth (modalities query latents)
    n_heads_enc: int = 4
    n_heads_dec: int = 4
    mlp_ratio: float = 4.0
    mlp_dropout: float = 0.1
    attn_dropout: float = 0.1
    norm_eps: float = 1e-5
    # Output dims
    d_shared: int = 64
    d_res: int = 192
    # Per-modality input dims; keys must match modality names in the dataset.
    modality_dims: dict[str, int] = field(default_factory=dict)
    # Aux side-channel: 0 disables (back-compat). When >0 the backbone builds
    # a single extra projector aux_dim -> d_model and prepends an "aux" token
    # to the encoder K/V set. The aux token does NOT pass through Branch 1
    # (no r_aux) or the decoder (no s_aux) — it is encoder-only conditioning.
    # See project_kinematics_aux memory for the design rationale.
    aux_dim: int = 0

    # --- astro_perceiver extensions (defaults 0 / False ⇒ v11 DualStream) ----
    # Latent self-attention ("latent transformer"). After the cross-attention
    # encoder reads the modality tokens into the K latents, run ``L_self``
    # pre-norm self-attention blocks so the latents can mix and coordinate.
    # 0 disables ⇒ bit-identical to the v11 backbone (no latent self-attn).
    L_self: int = 0
    n_heads_self: int = 4
    # Decoder query mode. False (v11): input-conditional ``q_i = Linear(t_i)``.
    # True (astro_perceiver / Perceiver-IO): a learned per-modality output-query
    # array, independent of the star's inputs — all per-star signal then flows
    # through the latents only.
    fixed_decoder_queries: bool = False

    # --- separate passes (defaults False) ---
    # separate_passes: each modality's shared token is encoded from that
    # modality's token alone (one Perceiver pass per modality), so the
    # invariance loss compares two single-modality views instead of two
    # readouts of one pooled latent.
    separate_passes: bool = False
    # aux_to_residual: the astrometry token is added to the residual branch
    # input and is no longer a key/value of the shared encoder, so the shared
    # tokens cannot be matched across modalities through astrometry.
    aux_to_residual: bool = False


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class _ModalityMLPBlock(nn.Module):
    """Pre-norm + MLP + residual. Per-token operation; no cross-token mixing."""

    def __init__(self, cfg: LatentBackboneConfig):
        super().__init__()
        self.norm = nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)
        hidden = int(cfg.d_model * cfg.mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, hidden),
            nn.GELU(),
            nn.Dropout(cfg.mlp_dropout),
            nn.Linear(hidden, cfg.d_model),
            nn.Dropout(cfg.mlp_dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.mlp(self.norm(x))


class _EncoderBlock(nn.Module):
    """Latents query modality tokens. q ∈ ℝ^{d_lat}, kv ∈ ℝ^{d_model}."""

    def __init__(self, cfg: LatentBackboneConfig):
        super().__init__()
        self.norm_q = nn.LayerNorm(cfg.d_lat, eps=cfg.norm_eps)
        self.norm_kv = nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)
        # nn.MultiheadAttention with kdim/vdim != embed_dim handles the
        # projection from d_model → d_lat internally for keys/values.
        self.attn = nn.MultiheadAttention(
            embed_dim=cfg.d_lat,
            num_heads=cfg.n_heads_enc,
            kdim=cfg.d_model,
            vdim=cfg.d_model,
            dropout=cfg.attn_dropout,
            batch_first=True,
        )
        self.norm_mlp = nn.LayerNorm(cfg.d_lat, eps=cfg.norm_eps)
        hidden = int(cfg.d_lat * cfg.mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_lat, hidden),
            nn.GELU(),
            nn.Dropout(cfg.mlp_dropout),
            nn.Linear(hidden, cfg.d_lat),
            nn.Dropout(cfg.mlp_dropout),
        )

    def forward(self, L: Tensor, T: Tensor, key_padding_mask: Tensor | None) -> Tensor:
        a, _ = self.attn(self.norm_q(L), self.norm_kv(T), self.norm_kv(T),
                         key_padding_mask=key_padding_mask, need_weights=False)
        L = L + a
        L = L + self.mlp(self.norm_mlp(L))
        return L


class _DecoderBlock(nn.Module):
    """Per-modality query reads from latents. q, kv both ∈ ℝ^{d_lat}."""

    def __init__(self, cfg: LatentBackboneConfig):
        super().__init__()
        self.norm_q = nn.LayerNorm(cfg.d_lat, eps=cfg.norm_eps)
        self.norm_kv = nn.LayerNorm(cfg.d_lat, eps=cfg.norm_eps)
        self.attn = nn.MultiheadAttention(
            embed_dim=cfg.d_lat,
            num_heads=cfg.n_heads_dec,
            dropout=cfg.attn_dropout,
            batch_first=True,
        )
        self.norm_mlp = nn.LayerNorm(cfg.d_lat, eps=cfg.norm_eps)
        hidden = int(cfg.d_lat * cfg.mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_lat, hidden),
            nn.GELU(),
            nn.Dropout(cfg.mlp_dropout),
            nn.Linear(hidden, cfg.d_lat),
            nn.Dropout(cfg.mlp_dropout),
        )

    def forward(self, q: Tensor, L: Tensor) -> Tensor:
        a, _ = self.attn(self.norm_q(q), self.norm_kv(L), self.norm_kv(L),
                         need_weights=False)
        q = q + a
        q = q + self.mlp(self.norm_mlp(q))
        return q


class _LatentSelfAttnBlock(nn.Module):
    """Pre-norm self-attention + MLP over the latent array (Perceiver latent
    transformer). Lets the ``K`` latents exchange information *after* they have
    read the modality tokens in the cross-attention encoder. q, k, v all
    ``∈ ℝ^{d_lat}``."""

    def __init__(self, cfg: LatentBackboneConfig):
        super().__init__()
        self.norm_attn = nn.LayerNorm(cfg.d_lat, eps=cfg.norm_eps)
        self.attn = nn.MultiheadAttention(
            embed_dim=cfg.d_lat,
            num_heads=cfg.n_heads_self,
            dropout=cfg.attn_dropout,
            batch_first=True,
        )
        self.norm_mlp = nn.LayerNorm(cfg.d_lat, eps=cfg.norm_eps)
        hidden = int(cfg.d_lat * cfg.mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_lat, hidden),
            nn.GELU(),
            nn.Dropout(cfg.mlp_dropout),
            nn.Linear(hidden, cfg.d_lat),
            nn.Dropout(cfg.mlp_dropout),
        )

    def forward(self, L: Tensor) -> Tensor:
        h = self.norm_attn(L)
        a, _ = self.attn(h, h, h, need_weights=False)
        L = L + a
        L = L + self.mlp(self.norm_mlp(L))
        return L


# ---------------------------------------------------------------------------
# DualStreamBackbone
# ---------------------------------------------------------------------------

class DualStreamBackbone(nn.Module):
    """Two-branch backbone with shared latents mediating cross-modal exchange.

    Forward returns ``(shared_tokens, residual_tokens)``: two dicts keyed by
    modality name, each value ``(B, d_shared)`` or ``(B, d_res)``.
    """

    def __init__(self, cfg: LatentBackboneConfig):
        super().__init__()
        if not cfg.modality_dims:
            raise ValueError("LatentBackboneConfig.modality_dims must be non-empty")
        self.cfg = cfg

        self.modality_names: list[str] = sorted(cfg.modality_dims.keys())
        self._mod_to_seat: dict[str, int] = {
            name: i for i, name in enumerate(self.modality_names)
        }

        # Input stem: per-modality projector + learnable modality embedding.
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

        # --- Branch 1: per-modality residual MLP (shared weights, no attn) ---
        self.modality_blocks = nn.ModuleList(
            [_ModalityMLPBlock(cfg) for _ in range(cfg.L_mod)]
        )
        self.modality_final_norm = nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)
        self.residual_proj = nn.Linear(cfg.d_model, cfg.d_res)

        # --- Aux side-channel (optional, encoder-only) ---
        self.aux_projector: Optional[nn.Sequential] = None
        self.aux_modality_embedding: Optional[nn.Parameter] = None
        if cfg.aux_dim > 0:
            self.aux_projector = nn.Sequential(
                nn.LayerNorm(cfg.aux_dim, eps=cfg.norm_eps),
                nn.Linear(cfg.aux_dim, cfg.d_model),
            )
            self.aux_modality_embedding = nn.Parameter(torch.zeros(cfg.d_model))
            nn.init.normal_(self.aux_modality_embedding, std=0.02)

        # --- Branch 2: learnable latents + cross-attn encoder/decoder ---
        self.latents = nn.Parameter(torch.zeros(cfg.K, cfg.d_lat))
        nn.init.normal_(self.latents, std=0.02)
        self.encoder_blocks = nn.ModuleList(
            [_EncoderBlock(cfg) for _ in range(cfg.L_enc)]
        )
        # Latent self-attention "transformer" (Perceiver-style). Empty list
        # when cfg.L_self == 0 ⇒ bit-identical to the v11 backbone.
        self.self_attn_blocks = nn.ModuleList(
            [_LatentSelfAttnBlock(cfg) for _ in range(cfg.L_self)]
        )
        self.encoder_final_norm = nn.LayerNorm(cfg.d_lat, eps=cfg.norm_eps)
        # Per-modality decoder query. Input-conditional (v11): q_i =
        # Linear(token_i). Fixed (astro_perceiver): a learned per-modality
        # output-query, independent of the star's inputs.
        if cfg.fixed_decoder_queries:
            self.decoder_query_proj = None
            self.decoder_query_embedding = nn.Parameter(
                torch.zeros(len(self.modality_names), cfg.d_lat))
            nn.init.normal_(self.decoder_query_embedding, std=0.02)
        else:
            self.decoder_query_proj = nn.Linear(cfg.d_model, cfg.d_lat)
            self.decoder_query_embedding = None
        self.decoder_blocks = nn.ModuleList(
            [_DecoderBlock(cfg) for _ in range(cfg.L_dec)]
        )
        self.decoder_final_norm = nn.LayerNorm(cfg.d_lat, eps=cfg.norm_eps)
        self.shared_proj = nn.Linear(cfg.d_lat, cfg.d_shared)

    @property
    def d_model(self) -> int:
        return self.cfg.d_model

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        latents: dict[str, Tensor],
        mask: dict[str, Tensor],
        aux: Optional[Tensor] = None,
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        """Run both branches and return ``(shared_tokens, residual_tokens)``.

        Parameters
        ----------
        latents
            ``{modality_name: (B, d_encoder_i)}`` — frozen encoder outputs for
            present modalities. Modalities absent from this dict are treated
            as fully absent across the batch.
        mask
            ``{modality_name: (B,) bool}`` — per-star presence flags.
        aux
            Optional ``(B, aux_dim)`` z-scored side-channel tensor (only
            consumed when ``cfg.aux_dim > 0``). Projected to a single extra
            token that prepends the encoder's K/V set; does NOT contribute
            to Branch 1 (residual) or the decoder. Aux is assumed
            always-present per star — the loader median-imputes missing
            rows and carries a 0/1 indicator in the vector itself.

        Returns
        -------
        ``(shared_tokens, residual_tokens)``: each a dict keyed by modality
        name (NOT including ``aux``). Outputs for stars where a given
        modality is absent are not zeroed here; the caller (AlignmentModule)
        applies the modality mask.
        """
        device = next(iter(latents.values())).device
        dtype = next(self.parameters()).dtype
        B = next(iter(latents.values())).shape[0]
        K = len(self.modality_names)

        # ---- Input stem: build (B, K, d_model) sequence of modality tokens.
        tokens = torch.zeros(B, K, self.cfg.d_model, device=device, dtype=dtype)
        present_mat = torch.zeros(B, K, device=device, dtype=torch.bool)
        for name, seat in self._mod_to_seat.items():
            if name not in latents:
                continue
            key = name.replace(".", "_")
            t = self.input_projectors[key](latents[name])
            t = t + self.modality_embedding[seat]
            present = (
                mask[name].to(torch.bool) if name in mask
                else torch.ones(B, dtype=torch.bool, device=device)
            )
            # Zero out token rows for stars where this modality is absent so
            # absent encoder outputs don't leak into either branch.
            t = t * present.unsqueeze(-1).to(t.dtype)
            tokens[:, seat] = t
            present_mat[:, seat] = present

        # ---- Branch 1: per-modality residual MLP stack (shared weights) -----
        # Operates on (B, K, d_model) but is a per-token MLP — no cross-token
        # interaction. Equivalent to running the stack independently on each
        # modality's token; we batch K together for efficiency.
        aux_t = None
        if self.aux_projector is not None:
            if aux is None:
                raise ValueError(
                    "DualStreamBackbone built with aux_dim > 0 but forward() "
                    "called without aux= argument"
                )
            aux_t = self.aux_projector(aux.to(dtype))            # (B, d_model)
            aux_t = (aux_t + self.aux_modality_embedding).unsqueeze(1)  # (B, 1, d_model)
        h_mod = tokens
        if aux_t is not None and self.cfg.aux_to_residual:
            h_mod = tokens + aux_t * present_mat.unsqueeze(-1).to(dtype)
        for block in self.modality_blocks:
            h_mod = block(h_mod)
        h_mod = self.modality_final_norm(h_mod)             # (B, K, d_model)
        r_all = self.residual_proj(h_mod)                   # (B, K, d_res)

        # ---- Branch 2 (encode): latents query modality tokens --------------
        L = self.latents.unsqueeze(0).expand(B, -1, -1).contiguous()  # (B, K_lat, d_lat)
        # key_padding_mask=True means "ignore this seat in attention".
        key_padding = ~present_mat                          # (B, K)
        # Edge case: a star with zero present modalities would mask every
        # seat → softmax NaN. Force seat 0 unmasked for those rows; their
        # outputs are masked downstream by AlignmentModule.
        any_present = present_mat.any(dim=1)
        if not bool(any_present.all().item()):
            key_padding = key_padding.clone()
            key_padding[~any_present, 0] = False

        # Aux side-channel: project (B, aux_dim) -> (B, 1, d_model), prepend
        # to the encoder K/V so latents can attend to it. Aux is always
        # present; missing-data semantics live inside the 13-d vector itself
        # (median-imputed + indicator dim). Branch 1 and the decoder do not
        # see the aux token — it only conditions the shared latent.
        if aux_t is not None and not self.cfg.aux_to_residual:
            enc_kv = torch.cat([tokens, aux_t], dim=1)           # (B, K+1, d_model)
            aux_pad = torch.zeros(B, 1, device=device, dtype=key_padding.dtype)
            key_padding = torch.cat([key_padding, aux_pad], dim=1)  # (B, K+1)
        else:
            enc_kv = tokens

        if self.cfg.separate_passes:
            # One pass per (star, modality): rows become (B*K), each seeing its
            # own modality token (plus aux when aux is still a shared K/V).
            # Absent seats read a zero token; AlignmentModule masks them.
            n_kv = enc_kv.shape[1] - K
            enc_kv = torch.cat([
                tokens.reshape(B * K, 1, -1),
                enc_kv[:, K:].repeat_interleave(K, dim=0)], dim=1)
            key_padding = torch.zeros(B * K, 1 + n_kv, device=device, dtype=torch.bool)
            L = self.latents.unsqueeze(0).expand(B * K, -1, -1).contiguous()

        for block in self.encoder_blocks:
            L = block(L, enc_kv, key_padding_mask=key_padding)
        # Latent transformer: let the K latents coordinate among themselves.
        # No-op when self_attn_blocks is empty (v11).
        for block in self.self_attn_blocks:
            L = block(L)
        L = self.encoder_final_norm(L)                      # (B, K_lat, d_lat)

        # ---- Branch 2 (decode): per-modality query reads from latents ------
        # Two query modes (batched over modality seats — cross-attention
        # queries don't interact, so this equals per-modality calls):
        #  - v11: input-conditional q_i = Linear(token_i).
        #  - astro_perceiver: a learned per-modality output-query, independent
        #    of the inputs (all per-star signal flows through the latents).
        if self.decoder_query_embedding is not None:
            q_all = self.decoder_query_embedding.unsqueeze(0).expand(
                B, -1, -1).contiguous()                     # (B, K, d_lat)
        else:
            q_all = self.decoder_query_proj(tokens)         # (B, K, d_lat)
        if self.cfg.separate_passes:
            q_all = q_all.reshape(B * K, 1, -1)             # row (b, k) -> query k
        decoded = q_all
        for block in self.decoder_blocks:
            decoded = block(decoded, L)                     # (B, K, d_lat)
        decoded = self.decoder_final_norm(decoded)
        s_all = self.shared_proj(decoded).reshape(B, K, -1)  # (B, K, d_shared)

        # ---- Pack into dicts keyed by modality name ------------------------
        shared_tokens: dict[str, Tensor] = {}
        residual_tokens: dict[str, Tensor] = {}
        for name in latents:
            seat = self._mod_to_seat[name]
            shared_tokens[name] = s_all[:, seat]
            residual_tokens[name] = r_all[:, seat]
        return shared_tokens, residual_tokens


def remap_legacy_state_dict(state_dict: dict) -> dict:
    """Map a pre-v9 checkpoint onto the current module layout.

    Before v9 the decoder was a single ``decoder_block``; v9 made it a
    ``decoder_blocks`` ModuleList (the ``L_dec`` knob). Pre-v9 checkpoints carry
    ``decoder_block.*`` keys — remap them onto ``decoder_blocks.0.*`` so v6-v8
    runs still load. A no-op on v9+ checkpoints (``decoder_blocks.`` keys do not
    contain the ``decoder_block.`` substring)."""
    return {k.replace("decoder_block.", "decoder_blocks.0."): v
            for k, v in state_dict.items()}
