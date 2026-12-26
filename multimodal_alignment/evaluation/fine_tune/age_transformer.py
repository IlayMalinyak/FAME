"""Single general transformer age predictor — NO regime split, NO gate.

Motivation
----------
The young-cluster age failure was diagnosed as *probe extrapolation* (see memory
``age_cluster_modality_diag`` fork #1 / ``age_regime_split``): a single weak head
(ridge / shallow MLP / single XGB) fit on the old-Kepler-dominated label mass
(~98% older than 1 Gyr) extrapolates to R^2 = -1.70 on rapid young stars, even
though a *within-young* fit reaches R^2 ~ 0.5-0.65. The remedy we shipped was a
young/old two-head split routed by a gate — but the gate is a 1.8%-base-rate
classifier whose recall/purity wall (PR-AUC ~0.75, encoder-independent) caps the
deployable young R^2 well below the oracle ceiling.

This script removes the split entirely and attacks the TWO root causes directly:
  1. **Representation capacity** — a deep transformer over the per-modality
     (shared physics + residual) token slots, expressive enough to hold both the
     old slow-rotator and young rapid-rotator regimes in one function.
  2. **Training distribution** — young stars are upsampled by inverse age-density
     (``--density-alpha``, 1/density at alpha=1) so they actually contribute to
     the loss instead of being a ~2% rounding error, AND every open-cluster
     member gets a flat ``--cluster-weight`` (x10) loss boost: clusters are coeval,
     gyro-independent ground truth — the trustworthy anchor at any age — and members
     are already purity-gated at p>=0.7 upstream (build_cluster_membership), so a
     flat boost suffices (grading by P was a near-no-op over the [0.7,1] band).

Two versions, one model (the ONLY difference is whether the DualStreamBackbone
— the Perceiver-IO latent backbone — is frozen):
  * ``--freeze-backbone`` (default)  — frozen encoder + transformer head. Tests
    "is a better head + reweighted loss enough?".
  * ``--unfreeze-backbone``          — the perceiver latent backbone trains
    end-to-end with the head (per-modality encoders stay frozen; their outputs
    are the cached z_i inputs). Tests "does reshaping the representation lift the
    young-Prot ceiling (~0.6 on TESS) further?".

PMS cut: stars younger than ``--min-age-myr`` (default 50) are dropped from
train+cal+test (gyrochronology invalid below ~50 Myr).

UQ: 5-quantile CQR head + split-conformal bands (same protocol as every other
age probe), so the cluster truth-vs-pred scatter is colored by an honest width.

    python -m multimodal_alignment.evaluation.fine_tune.age_transformer \
        --run-dir multimodal_alignment/logs/align_astro_perceiver_total \
        --raw-cache .../age_raw_tokens_tars.npz \
        --split both --density-alpha 1.0 --cluster-weight 7.0 \
        --freeze-backbone        # or --unfreeze-backbone
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from multimodal_alignment.dataset import (
    MultimodalRecordDataset, collate_records, MODALITY_NAMES,
)
from multimodal_alignment.evaluation.evaluate_alignment import (
    _build_module_from_checkpoint,
)
from multimodal_alignment.evaluation.fine_tune.datasets import atomic_savez, load_age
from multimodal_alignment.evaluation.fine_tune import runner as R
from multimodal_alignment.evaluation.fine_tune.age_regime_split import (
    QUANTILES, cqr_adjust, evaluate, plot_truth_vs_pred, r2,
)

# Capacity sweep: 8 transformer heads, nhead=8 throughout (every d_model is a
# multiple of 8 so head_dim is integer), ffn = 4*d_model, spanning ~1.7M -> ~20M
# head params. Encoder cost dominates (~12*d_model^2 per layer with ffn=4d), so
# we grow width (d_model) and depth (n_layers) together. Realised param counts
# are printed live and recorded per row.
CAPACITY_SWEEP = [
    dict(d_model=256, n_layers=2, ffn=1024),   # ~1.7M
    dict(d_model=320, n_layers=2, ffn=1280),   # ~2.5M
    dict(d_model=320, n_layers=4, ffn=1280),   # ~4.9M
    dict(d_model=384, n_layers=4, ffn=1536),   # ~7.1M
    dict(d_model=448, n_layers=4, ffn=1792),   # ~9.7M
    dict(d_model=512, n_layers=4, ffn=2048),   # ~12.6M
    dict(d_model=512, n_layers=5, ffn=2048),   # ~15.8M
    dict(d_model=576, n_layers=5, ffn=2304),   # ~19.9M
]
SWEEP_N_HEADS = 8

# Default stream configuration for every AgeTransformer built in this process.
# "both" reproduces every published number. The four fine-tune CLIs
# (age_gyro_benchmark, activity_xgb, binarity_unified, vsini_xgb) overwrite this
# once from --token-mode and PRINT the resolved value; see the AgeTransformer
# docstring for what the modes mean and why shared_mean exists.
#
# ⚠️ It is a module global rather than a threaded kwarg because AgeTransformer is
# built at three call sites behind six layers of helper signatures, and every
# one of those is a published code path. A default-valued global that no CLI
# sets leaves all of them byte-identical; threading would not. The cost is that
# it is settable action-at-a-distance, so: each CLI prints it, and every arm tag
# and out-dir carries the mode when it is not the default.
TOKEN_MODE = "both"


# --------------------------------------------------------------------------- #
# 1. raw per-modality token extraction (GPU, cached once) — the inputs the
#    DualStreamBackbone consumes, so the SAME cache serves both the frozen and
#    the unfrozen run.
# --------------------------------------------------------------------------- #
@torch.no_grad()
def extract_raw(run_dir: Path, checkpoint: str, cache: Path,
                batch_size: int, num_workers: int):
    """Dump frozen per-modality encoder outputs z_i + presence mask + aux for
    every age-labelled aligned star. Stored densely (absent modality -> zeros +
    mask False) so the backbone forward is a plain batched op."""
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        print(f"[raw] cache hit: {cache}")
        return d
    cfg = json.load(open(run_dir / "config.json"))
    dataset = MultimodalRecordDataset(
        cache_root=cfg["cache_root"], master_path=cfg["master_path"],
        anchor=cfg.get("anchor", "gaia_source_id"), mode="aligned",
        modalities=cfg.get("modalities"), cache_dirs=cfg.get("cache_dirs"),
        aux_enabled=bool(cfg.get("aux_enabled", False)),
        aux_stats_path=cfg.get("aux_stats_path"),
    )
    all_kids = np.array(dataset.kids, dtype=np.int64)
    lab = np.isfinite(load_age(all_kids)["y"])
    labelled_idx = np.flatnonzero(lab).tolist()
    print(f"[raw] {len(labelled_idx)} age-labelled stars (of {len(all_kids)})")

    loader = DataLoader(Subset(dataset, labelled_idx), batch_size=batch_size,
                        shuffle=False, collate_fn=collate_records,
                        num_workers=num_workers, pin_memory=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(str(run_dir / checkpoint), map_location="cpu", weights_only=False)
    module = _build_module_from_checkpoint(ckpt, dataset.modality_dims, device)
    module.eval()
    mod_dims = module.config.modality_dims
    mods = [m for m in MODALITY_NAMES if m in mod_dims]

    z_buf = {m: [] for m in mods}
    mask_buf = {m: [] for m in mods}
    aux_buf: list[np.ndarray] = []
    star_ids: list[int] = []
    t0 = time.time()
    for batch in loader:
        if batch is None:
            continue
        b = batch["modality_mask"].shape[0]
        for i, m in enumerate(MODALITY_NAMES):
            if m not in mod_dims:
                continue
            t = batch["modalities"][m]
            if t is None:
                z_buf[m].append(np.zeros((b, mod_dims[m]), dtype=np.float16))
                mask_buf[m].append(np.zeros(b, dtype=bool))
            else:
                z_buf[m].append(t.float().cpu().numpy().astype(np.float16))
                mask_buf[m].append(batch["modality_mask"][:, i].cpu().numpy().astype(bool))
        aux = batch.get("aux")
        aux_buf.append(np.zeros((b, module.config.latent_backbone.aux_dim), dtype=np.float32)
                       if aux is None else aux.float().cpu().numpy().astype(np.float32))
        star_ids.extend(int(s) for s in batch["star_ids"])
    out = {"mods": np.array(mods, dtype=object),
           "mod_dims": np.array([int(mod_dims[m]) for m in mods], dtype=np.int64),
           "aux": np.concatenate(aux_buf, axis=0),
           "star_ids": np.asarray(star_ids, dtype=np.int64)}
    for m in mods:
        out[f"z__{m}"] = np.concatenate(z_buf[m], axis=0)
        out[f"mask__{m}"] = np.concatenate(mask_buf[m], axis=0)
    print(f"[raw] extracted {len(star_ids)} stars in {time.time()-t0:.1f}s; "
          f"mods={mods}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    atomic_savez(cache, **out)
    print(f"[raw] cached -> {cache}")
    return np.load(cache, allow_pickle=True)


# --------------------------------------------------------------------------- #
# 2. model: DualStreamBackbone (frozen|unfrozen) -> transformer over per-modality
#    (shared, residual) token slots -> quantile head.
# --------------------------------------------------------------------------- #
class AgeTransformer(nn.Module):
    """Token bus over the aligned per-modality (shared, residual) slots.

    ``token_mode`` selects WHICH streams reach the head. Default ``"both"`` is
    the published configuration.

      ``both``        2M tokens: (shared 64, residual 192) per modality.
      ``shared_mean`` ONE token: the modality-mean shared vector
                      s̄ = Σ_m s_m / |present|, 64 dims.

    🔑 Why ``shared_mean`` exists. ``both`` feeds the head 192 residual dims per
    modality against 64 shared ones, and the residual is the stream the
    alignment's smoothness term provably does NOT touch (the residual Fourier
    node ladders are byte-identical between the L_smooth arms). Any alignment-loss ablation read
    through ``both`` is therefore diluted by a 3:1 majority of unaffected
    features. ``shared_mean`` is the undiluted probe, and it is not an arbitrary
    pooling: s̄ is EXACTLY the vector the smoothness penalty is computed on
    (``alignment/options/option_c.py:508`` ``z_star = z_sum / cnt``), and the
    same vector as the "money plot" token in ``analysis/plot_shared_money.py``.

    ⚠️ ``shared_mean`` leaves ONE non-CLS token, so the encoder has nothing to
    attend across — the head degenerates to an MLP on 64 dims. That is the point
    (it isolates the stream), but it means the arm is NOT capacity-matched to
    ``both`` and the two must never be compared to each other as if they were.
    Compare shared_mean-vs-shared_mean ACROSS ENCODERS; never shared_mean vs
    both within one encoder.
    """

    TOKEN_MODES = ("both", "shared_mean", "shared_mean_res")
    # shared_mean_res: ONE token for the modality-mean shared vector (the shared stream is
    # one star-level quantity, not M copies) + one RESIDUAL token per present modality -> 1+M tokens.

    def __init__(self, backbone, mods, d_shared, d_res, *,
                 d_model=256, n_heads=8, n_layers=6, ffn=1024, dropout=0.1,
                 n_quantiles=5, freeze_backbone=True, token_mode=None):
        super().__init__()
        self.backbone = backbone
        self.mods = list(mods)
        if "astrometry" in getattr(backbone, "modality_names", ()) and "astrometry" not in self.mods:
            self.mods.append("astrometry")  # stage 3: the head also reads the astrometry tokens
        self.freeze_backbone = freeze_backbone
        # None -> the module-level default, which each CLI sets once from
        # --token-mode and prints. Explicit kwarg always wins.
        self.token_mode = token_mode if token_mode is not None else TOKEN_MODE
        if self.token_mode not in self.TOKEN_MODES:
            raise ValueError(f"token_mode must be one of {self.TOKEN_MODES}, "
                             f"got {self.token_mode!r}")
        self.shared_proj = nn.Linear(d_shared, d_model)
        self.res_proj = nn.Linear(d_res, d_model)
        n_tok = (1 + len(self.mods) if self.token_mode == "shared_mean_res"
                 else 2 * len(self.mods))      # (shared, residual) per modality; byte-identical for the old modes
        # token-slot embedding identifies which (modality, branch) each slot is.
        self.slot_emb = nn.Parameter(torch.randn(n_tok, d_model) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=ffn, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=n_layers,
                                             enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.d_model = d_model
        self.head = nn.Linear(d_model, n_quantiles)
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()       # keep the frozen backbone deterministic
        return self

    def _cls_feature(self, z_dict, mask_dict, aux):
        """Shared trunk: encode the (shared, residual) token bus and return the
        normalized CLS feature [B, d_model]. Heads read from this."""
        bb_ctx = torch.no_grad() if self.freeze_backbone else contextlib.nullcontext()
        if "astrometry" in getattr(self.backbone, "modality_names", ()) and "astrometry" not in z_dict:
            # Stage 3 runs (aux_as_modality): astrometry enters as its own seat, same rule as AlignmentModule.forward.
            z_dict = {**z_dict, "astrometry": aux.to(next(iter(z_dict.values())).dtype)}
            mask_dict = {**mask_dict, "astrometry": torch.ones_like(aux[:, 12], dtype=torch.bool)
                         if getattr(self.backbone, "aux_always_present", False) else aux[:, 12] > 0.5}
        with bb_ctx:
            s, rdict = self.backbone(z_dict, mask_dict, aux)
        B = aux.shape[0]

        if self.token_mode == "shared_mean":
            # s̄ = mean over PRESENT modalities of the shared token, matching
            # option_c.py:508 exactly (sum over present / count, not a plain mean
            # over all M -- absent modalities must not drag the average to 0).
            S = torch.stack([s[m] for m in self.mods], dim=1)            # [B,M,d_s]
            Msk = torch.stack([mask_dict[m] for m in self.mods], dim=1)  # [B,M]
            cnt = Msk.sum(dim=1, keepdim=True)                           # [B,1]
            sbar = (S * Msk.unsqueeze(-1).to(S.dtype)).sum(dim=1) / cnt.clamp_min(1).to(S.dtype)
            tok = (self.shared_proj(sbar) + self.slot_emb[0]).unsqueeze(1)  # [B,1,d]
            cls = self.cls.expand(B, -1).unsqueeze(1)
            x = torch.cat([cls, tok], dim=1)                             # [B,2,d]
            # a star with zero present modalities has an undefined s̄ -> pad its
            # single token so the CLS attends to nothing rather than to garbage.
            pad = (cnt.squeeze(1) == 0).unsqueeze(1)                     # [B,1]
            kpm = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device),
                             pad], dim=1)
            z = self.encoder(x, src_key_padding_mask=kpm)
            return self.norm(z[:, 0])

        if self.token_mode == "shared_mean_res":
            S = torch.stack([s[m] for m in self.mods], dim=1)            # [B,M,d_s]
            Msk = torch.stack([mask_dict[m] for m in self.mods], dim=1)  # [B,M]
            cnt = Msk.sum(dim=1, keepdim=True)
            sbar = (S * Msk.unsqueeze(-1).to(S.dtype)).sum(dim=1) / cnt.clamp_min(1).to(S.dtype)
            toks = [self.shared_proj(sbar) + self.slot_emb[0]]
            toks += [self.res_proj(rdict[m]) + self.slot_emb[1 + j] for j, m in enumerate(self.mods)]
            pads = [cnt.squeeze(1) == 0] + [~mask_dict[m] for m in self.mods]
            x = torch.cat([self.cls.expand(B, -1).unsqueeze(1), torch.stack(toks, dim=1)], dim=1)   # [B, 2+M, d]
            kpm = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), torch.stack(pads, dim=1)], dim=1)
            return self.norm(self.encoder(x, src_key_padding_mask=kpm)[:, 0])

        toks, pads = [], []
        for j, m in enumerate(self.mods):
            sm = self.shared_proj(s[m]) + self.slot_emb[2 * j]
            rm = self.res_proj(rdict[m]) + self.slot_emb[2 * j + 1]
            toks += [sm, rm]
            absent = ~mask_dict[m]
            pads += [absent, absent]           # pad BOTH slots when modality absent
        x = torch.stack(toks, dim=1)           # [B, 2M, d_model]
        cls = self.cls.expand(B, -1).unsqueeze(1)
        x = torch.cat([cls, x], dim=1)         # [B, 1+2M, d_model]
        pad = torch.stack(pads, dim=1)
        kpm = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), pad], dim=1)
        z = self.encoder(x, src_key_padding_mask=kpm)
        return self.norm(z[:, 0])              # CLS -> [B, d_model]

    def forward(self, z_dict, mask_dict, aux):
        return self.head(self._cls_feature(z_dict, mask_dict, aux))


class ZiTransformer(nn.Module):
    """The AgeTransformer head pointed at the RAW z_i tokens: no alignment module.

    This is the missing rung of the benchmark ladder. The published arms are

        zi_xgb      XGBoost on raw z_i          (weak head, unaligned input)
        frozen_xgb  XGBoost on aligned features (weak head, aligned input)
        frozen_tx   transformer on aligned      (strong head, aligned input)
        unfrozen_tx transformer + backbone      (strong head, adapted input)

    so "z_i" and "aligned" were only ever compared under XGBoost, while the
    transformer was only ever shown ON the aligned features. `frozen_tx > zi_xgb`
    therefore confounds TWO changes -- a stronger head AND the alignment -- and
    cannot on its own show the alignment carries representational content. This
    class supplies the missing cell: strong head, unaligned input.

    🔑 WHAT IS HELD FIXED. Everything after the input projection is the same
    object as `AgeTransformer`: the same slot embedding + CLS scheme, the same
    `nn.TransformerEncoder` (norm_first, gelu), the same LayerNorm and the same
    n_quantiles CQR head, built from the same d_model / n_heads / n_layers / ffn.
    The training loop calls `model(z, mask, aux)` and never touches `.backbone`,
    so this drops in with no change to the optimiser, schedule, loss, early
    stopping or conformal calibration.

    ⚠️ WHAT NECESSARILY DIFFERS -- and it is not free:
      1. INPUT PROJECTIONS. z_i widths differ per modality (768 / 2048 / 1024 /
         512 / 512 / 1024 here), so one shared `Linear` is impossible; each
         modality gets its own minimal `Linear(d_i, d_model)`. That is ~1.51M
         parameters against the 66k of `AgeTransformer`'s shared_proj+res_proj,
         i.e. this arm is NOT parameter-matched to `frozen_tx` and must never be
         reported as if it were. `n_in_proj_params` is returned separately so the
         table can carry it.
      2. TOKEN COUNT. The aligned head emits 2 tokens per modality (shared,
         residual); raw z_i has no such split, so this emits ONE per modality.
      3. AUX. In the aligned head `aux` enters through the backbone. There is no
         backbone here, so aux would simply be DROPPED -- which would silently
         handicap this arm against `zi_xgb`, whose feature matrix includes it
         (`zi_flat`). It therefore gets its own always-present token. Modality
         presence, which `zi_flat` passes as explicit bits, is carried by the
         attention padding mask instead.
    """

    def __init__(self, z_dims: dict, mods, aux_dim: int, *,
                 d_model=256, n_heads=8, n_layers=2, ffn=1024, dropout=0.1,
                 n_quantiles=5):
        super().__init__()
        self.mods = list(mods)
        self.in_proj = nn.ModuleDict(
            {m: nn.Linear(int(z_dims[m]), d_model) for m in self.mods})
        self.aux_proj = nn.Linear(int(aux_dim), d_model)
        n_tok = len(self.mods) + 1                 # one per modality + aux
        self.slot_emb = nn.Parameter(torch.randn(n_tok, d_model) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=ffn, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=n_layers,
                                             enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.d_model = d_model
        self.head = nn.Linear(d_model, n_quantiles)

    @property
    def n_in_proj_params(self) -> int:
        """Input-projection cost, reported separately -- see the class note."""
        return (sum(p.numel() for p in self.in_proj.parameters())
                + sum(p.numel() for p in self.aux_proj.parameters()))

    def _cls_feature(self, z_dict, mask_dict, aux):
        B = aux.shape[0]
        toks, pads = [], []
        for j, m in enumerate(self.mods):
            toks.append(self.in_proj[m](z_dict[m]) + self.slot_emb[j])
            pads.append(~mask_dict[m])
        # aux is always observed, so its token is never padded. This is the same
        # conditioning channel zi_xgb gets; dropping it would make the comparison
        # against that arm unfair in the wrong direction.
        toks.append(self.aux_proj(aux) + self.slot_emb[len(self.mods)])
        pads.append(torch.zeros(B, dtype=torch.bool, device=aux.device))
        x = torch.stack(toks, dim=1)                    # [B, M+1, d_model]
        cls = self.cls.expand(B, -1).unsqueeze(1)
        x = torch.cat([cls, x], dim=1)                  # [B, 2+M, d_model]
        pad = torch.stack(pads, dim=1)
        kpm = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device),
                         pad], dim=1)
        z = self.encoder(x, src_key_padding_mask=kpm)
        return self.norm(z[:, 0])

    def forward(self, z_dict, mask_dict, aux):
        return self.head(self._cls_feature(z_dict, mask_dict, aux))


def zi_tx_n_params(z_dims: dict, mods, aux_dim: int, *, d_model=256, n_layers=2,
                   ffn=1024, n_quantiles=5) -> int:
    """Closed-form trainable-parameter count for a ZiTransformer.

    Analytic rather than "build it and count" so the capacity search below is
    free. Verified against the real module in the smoke test.
    """
    D, F, Q = d_model, ffn, n_quantiles
    M = len(list(mods))
    base = (sum(int(z_dims[m]) * D + D for m in mods)   # per-modality in_proj
            + int(aux_dim) * D + D                      # aux_proj
            + (M + 1) * D                               # slot_emb
            + D                                         # cls
            + 2 * D                                     # final LayerNorm
            + D * Q + Q)                                # quantile head
    # per encoder layer: MHA (4D^2+4D) + ffn (2DF+F+D) + 2 LayerNorms (4D)
    per_layer = 4 * D * D + 9 * D + 2 * D * F + F
    return int(base + n_layers * per_layer)


def unfrozen_tx_n_trainable(module, mods, *, d_model, n_heads, n_layers, ffn,
                            n_quantiles=5) -> int:
    """Exact trainable-param count of the `unfrozen_tx` arm for this module+head.

    The `zi_unfrozen_equiv` budget MUST be read off the task's own configuration
    rather than hardcoded: age runs a 2-layer head and activity a 4-layer one, so
    a single literal would silently mis-target one of them (age 4,374,719 vs
    activity ~5.95M). Building the real module and counting is exact and costs one
    allocation.
    """
    import copy
    m = AgeTransformer(copy.deepcopy(module.latent_backbone), mods,
                       module.config.d_shared, module.config.d_res,
                       d_model=d_model, n_heads=n_heads, n_layers=n_layers,
                       ffn=ffn, n_quantiles=n_quantiles, freeze_backbone=False)
    return int(sum(p.numel() for p in m.parameters() if p.requires_grad))


def zi_equiv_config(z_dims: dict, mods, aux_dim: int, target: int, *,
                    d_model=256, n_quantiles=5, layer_choices=(2, 3, 4, 5, 6),
                    ffn_min=256, ffn_max=8192, ffn_step=64):
    """Pick (n_layers, ffn) whose ZiTransformer param count is closest to `target`.

    Used for the `zi_unfrozen_equiv` arm, which asks a question `zi_tx` cannot:
    is `unfrozen_tx`'s advantage about ADAPTING THE ALIGNMENT, or just about
    having ~4.4M trainable parameters instead of ~1.7M? Matching the budget on
    raw z_i separates those. It is a CAPACITY match, not an architecture match --
    unfrozen_tx spends its extra parameters inside the alignment backbone and
    this arm spends them on depth/width, which is exactly the contrast.

    `ffn` is searched on a grid before `n_layers` is minimised, so ties resolve
    to the shallower model (closer to the published head's shape).
    """
    best = None
    for L in layer_choices:
        for F in range(ffn_min, ffn_max + 1, ffn_step):
            n = zi_tx_n_params(z_dims, mods, aux_dim, d_model=d_model,
                               n_layers=L, ffn=F, n_quantiles=n_quantiles)
            key = (abs(n - target), L)
            if best is None or key < best[0]:
                best = (key, L, F, n)
    _, L, F, n = best
    return {"n_layers": L, "ffn": F, "n_params": int(n),
            "rel_err": (n - target) / float(target)}


class AgeMoE(AgeTransformer):
    """Soft-gated residual age model on the shared AgeTransformer trunk.

    A BULK CQR head (= the inherited ``self.head``, the full-population predictor)
    + a young CORRECTION head + a gate, all reading the shared CLS feature.
    ``forward`` -> ``(q_bulk [B,nq], corr [B,nq], gate_logit [B])``.

    The DEPLOYED prediction is ``q = q_bulk + sigmoid(gate) * corr``: confident-old
    stars (gate≈0) get the bulk prediction UNCHANGED — so full-population accuracy
    is preserved by construction (no hard routing can replace a good bulk pred with
    a bad young one) — while young/cluster stars (gate≈1) receive the additive
    correction. No threshold => no precision wall.

    The correction reads the trunk through an optional stop-gradient so it cannot
    perturb the bulk-shaped trunk; the gate's BCE still keeps youth-discriminating
    variance alive in the shared trunk for the correction to use."""

    def __init__(self, *args, stopgrad_corr_trunk: bool = True, **kw):
        super().__init__(*args, **kw)
        nq = self.head.out_features
        self.gate = nn.Linear(self.d_model, 1)
        self.head_corr = nn.Linear(self.d_model, nq)
        self.stopgrad_corr_trunk = bool(stopgrad_corr_trunk)

    def forward(self, z_dict, mask_dict, aux):
        h = self._cls_feature(z_dict, mask_dict, aux)
        q_bulk = self.head(h)
        hc = h.detach() if self.stopgrad_corr_trunk else h
        corr = self.head_corr(hc)
        gate_logit = self.gate(h).squeeze(-1)
        return q_bulk, corr, gate_logit


# --------------------------------------------------------------------------- #
# 3. in-memory tensor store for the raw tokens + a fast index-batched trainer.
# --------------------------------------------------------------------------- #
class RawStore:
    """Holds the dense raw tokens; serves GPU minibatches by index.

    By default the tokens live on CPU and each minibatch is gathered on CPU and
    copied across PCIe. For the full-ages fold that is ~495k x 5,888 fp16 =
    5.8 GB re-gathered every epoch, which makes training host-bound: on a B200
    the GPU sits at ~30 % while the copy dominates.

    ``resident="cuda"`` (or ``AGE_STORE_ON_GPU=1``) uploads the whole store once
    and indexes it in device memory instead. 5.8 GB against 183 GB of HBM is
    nothing, and the arithmetic is identical -- same tensors, same order, same
    dtype casts -- so results are unchanged; only the transfer disappears.
    Falls back to CPU automatically if the upload does not fit.
    """

    def __init__(self, raw, device, resident: str | None = None):
        self.mods = [str(m) for m in raw["mods"]]
        self.device = device
        self.z = {m: torch.from_numpy(raw[f"z__{m}"]) for m in self.mods}   # fp16
        self.mask = {m: torch.from_numpy(raw[f"mask__{m}"]) for m in self.mods}
        self.aux = torch.from_numpy(raw["aux"])                              # fp32
        self.star_ids = raw["star_ids"].astype(np.int64)

        if resident is None:
            resident = "cuda" if os.environ.get("AGE_STORE_ON_GPU") == "1" else "cpu"
        self.resident = "cpu"
        if resident == "cuda" and device.type == "cuda":
            nbytes = (sum(t.numel() * t.element_size() for t in self.z.values())
                      + sum(t.numel() * t.element_size() for t in self.mask.values())
                      + self.aux.numel() * self.aux.element_size())
            free, _total = torch.cuda.mem_get_info(device)
            if nbytes < 0.5 * free:            # leave ample room for activations
                self.z = {m: t.to(device) for m, t in self.z.items()}
                self.mask = {m: t.to(device) for m, t in self.mask.items()}
                self.aux = self.aux.to(device)
                self.resident = "cuda"
                print(f"  [store] resident on {device}: {nbytes/2**30:.2f} GiB "
                      f"({free/2**30:.1f} GiB free) -- no per-batch host copy")
            else:
                print(f"  [store] {nbytes/2**30:.2f} GiB does not fit in "
                      f"{free/2**30:.1f} GiB free; staying on CPU")

    def batch(self, idx: np.ndarray):
        ii = torch.from_numpy(np.ascontiguousarray(idx))
        if self.resident == "cuda":
            ii = ii.to(self.device, non_blocking=True)
            z = {m: self.z[m][ii].float() for m in self.mods}
            mask = {m: self.mask[m][ii] for m in self.mods}
            return z, mask, self.aux[ii]
        z = {m: self.z[m][ii].to(self.device, non_blocking=True).float() for m in self.mods}
        mask = {m: self.mask[m][ii].to(self.device, non_blocking=True) for m in self.mods}
        aux = self.aux[ii].to(self.device, non_blocking=True)
        return z, mask, aux


def _cqr_loss():
    from nn.optim import CQR
    return CQR(quantiles=list(QUANTILES), reduction="none")


# --------------------------------------------------------------------------- #
# Coeval-group EQUALITY constraint (open clusters + wide-binary pairs).
# Ported from AlignmentProbe._cluster_loss/_build_cluster_aware_batches in
# probes.py, adapted to operate on GLOBAL RawStore indices so the constraint
# can pull in UNLABELLED wide-binary components (no age target) that live in
# the store alongside the gyro-labelled training stars. A "group" is any set of
# >=2 stars that must share an age: an open cluster (N members) OR a wide binary
# (exactly 2 members). The penalty is the p_member-weighted Huber spread of the
# group's normalized (z-space) predictions about their weighted mean — i.e. a
# within-group age-variance penalty that needs NO label, which is the whole
# point of adding wide binaries (most components have no gyro age).
# --------------------------------------------------------------------------- #
def _huber(x, delta: float):
    abs_x = torch.abs(x)
    return torch.where(abs_x < delta, 0.5 * x * x, delta * (abs_x - 0.5 * delta))


def cluster_equality_loss(pred_norm, cluster_ids_b, p_member_b, delta_norm: float):
    """Within-group equality penalty in normalized (z-scored log-age) space.

    pred_norm: [B] z-space predictions; cluster_ids_b: [B] int (>=0 = group id,
    -1 = unaffiliated); p_member_b: [B] in [0,1]. For each group with >=2
    members in the batch, Huber(pred - weighted_mean), averaged over groups.
    Returns a 0-d tensor (0 if no in-batch group has >=2 members)."""
    valid = (cluster_ids_b >= 0) & (p_member_b > 0)
    if not bool(valid.any()):
        return pred_norm.new_zeros(())
    cids = cluster_ids_b[valid]
    preds = pred_norm[valid]
    wts = p_member_b[valid]
    total = pred_norm.new_zeros(())
    n_contributing = 0
    for c in torch.unique(cids).tolist():
        mask = (cids == c)
        if int(mask.sum()) < 2:
            continue
        w = wts[mask]
        p = preds[mask]
        mu = (w * p).sum() / w.sum().clamp(min=1e-6)
        loss_per = _huber(p - mu, delta_norm)
        total = total + (w * loss_per).sum() / w.sum().clamp(min=1e-6)
        n_contributing += 1
    if n_contributing == 0:
        return pred_norm.new_zeros(())
    return total / float(n_contributing)


def cluster_equality_loss_icc(pred_norm, cluster_ids_b, p_member_b,
                              delta_norm: float, var_floor: float = 1e-6):
    """Variance-NORMALISED within-group equality (1 - ICC form).

    Same grouping as ``cluster_equality_loss`` but the pooled within-group
    Huber residual is divided by the between-star variance of the grouped
    predictions in the batch. The plain Huber(delta) term is minimised by a
    collapsed (constant) predictor (eq_loss can reach 0.006 while
    NGC-752 goes flat) — whereas this ratio is scale-free: it only rewards
    pairs agreeing MORE than unrelated stars do. ``var_floor`` is a pure
    numerical epsilon: any sizeable floor makes the ratio s²W/(s²B+f) GROW
    with the prediction scale s, i.e. re-creates a gradient toward collapse
    (caught by the unit check in the v3 build)."""
    valid = (cluster_ids_b >= 0) & (p_member_b > 0)
    if not bool(valid.any()):
        return pred_norm.new_zeros(())
    cids = cluster_ids_b[valid]
    preds = pred_norm[valid]
    wts = p_member_b[valid]
    within = pred_norm.new_zeros(())
    w_tot = pred_norm.new_zeros(())
    used = torch.zeros(int(valid.sum()), dtype=torch.bool, device=pred_norm.device)
    for c in torch.unique(cids).tolist():
        mask = (cids == c)
        if int(mask.sum()) < 2:
            continue
        w = wts[mask]
        p = preds[mask]
        mu = (w * p).sum() / w.sum().clamp(min=1e-6)
        within = within + (w * _huber(p - mu, delta_norm)).sum()
        w_tot = w_tot + w.sum()
        used = used | mask
    if float(w_tot) <= 0:
        return pred_norm.new_zeros(())
    pu, wu = preds[used], wts[used]
    mu_all = (wu * pu).sum() / wu.sum().clamp(min=1e-6)
    var_all = (wu * (pu - mu_all) ** 2).sum() / wu.sum().clamp(min=1e-6)
    return (within / w_tot) / (var_all + var_floor)


def build_cluster_aware_batches(group_to_members, free_idx, batch_size, rng, *,
                                pack_K, pack_k):
    """Per-epoch list of GLOBAL-index batches, each carrying pack_K group-packs
    so within-group pairs are present in every batch (a random shuffle over a
    ~1%-grouped pool would contain ~0 in-group pairs and the constraint would
    barely fire). Remaining slots filled from ``free_idx`` (the supervised
    train pool). Unlike the probes.py packer we sample min(pack_k, |group|)
    members WITHOUT replacement, so a 2-member wide binary contributes exactly
    its 2 stars (replacement would duplicate one star -> a self-pair with zero
    residual, silently diluting the penalty)."""
    group_keys = np.array(sorted(group_to_members.keys()), dtype=np.int64)
    n_free = len(free_idx)
    if len(group_keys) == 0 or n_free == 0:
        perm = rng.permutation(n_free)
        return [free_idx[perm[i:i + batch_size]]
                for i in range(0, n_free, batch_size)]
    n_batches = max(1, (n_free + batch_size - 1) // batch_size)
    free_perm = rng.permutation(n_free)
    free_cursor = 0
    grp_perm = rng.permutation(len(group_keys))
    grp_cursor = 0
    batches: list[np.ndarray] = []
    for _ in range(n_batches):
        pack: list[int] = []
        for _p in range(pack_K):
            if grp_cursor >= len(grp_perm):
                grp_perm = rng.permutation(len(group_keys))
                grp_cursor = 0
            members = group_to_members[int(group_keys[grp_perm[grp_cursor]])]
            grp_cursor += 1
            take = min(pack_k, len(members))
            pick = rng.choice(members, size=take, replace=False)
            pack.extend(int(x) for x in pick)
        n_fill = max(0, batch_size - len(pack))
        fill: list[int] = []
        while len(fill) < n_fill:
            if free_cursor >= n_free:
                free_perm = rng.permutation(n_free)
                free_cursor = 0
            take = min(n_fill - len(fill), n_free - free_cursor)
            fill.extend(int(free_idx[j])
                        for j in free_perm[free_cursor:free_cursor + take])
            free_cursor += take
        batch = np.concatenate([np.asarray(pack, dtype=np.int64),
                                np.asarray(fill, dtype=np.int64)])
        rng.shuffle(batch)
        batches.append(batch)
    return batches


def train_predict(store: RawStore, module, y, tr, cal, te, *,
                  freeze_backbone, density_alpha, cluster_weight, is_member,
                  d_model, n_heads, n_layers, ffn, dropout,
                  lr_head, lr_backbone, weight_decay, batch_size, max_epochs,
                  patience, val_frac, seed, device, return_extras=False,
                  cluster_ids=None, p_member=None, cluster_lambda=0.0,
                  cluster_huber_delta=0.1, cluster_pack_K=8, cluster_pack_k=8,
                  flex_dropout=None, val_weighted=False, zi_direct=False):
    """Fit the transformer on tr (with a carved val for early stop), predict raw
    quantiles on cal+te. Returns (yp_te, q_cqr_te, info).

    If ``return_extras`` is True, returns a 4th item: a dict with the trained
    ``model``, the train-space standardization ``y_mean``/``y_std`` and the
    conformal calibration ``q_cal``/``y_cal`` (= raw cal quantiles + cal targets).
    This lets a caller run the SAME fitted head on an out-of-sample RawStore (e.g.
    wide-binary companions) and conformalize with the identical calibration fold.
    Default False keeps the legacy 3-tuple return byte-for-byte unchanged."""
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)

    # --- per-sample loss weights: young-density upsample x FLAT cluster boost.
    # Members are already purity-gated at p>=0.7 upstream (build_cluster_membership
    # PROB_MIN), so every member is trustworthy coeval ground truth -> a flat
    # cluster_weight boost; field stars stay at 1.0. (Grading by P was a near-no-op
    # because P only spans [0.7,1] for surviving members.)
    w = R._density_weights(y[tr], density_alpha) if density_alpha > 0 else np.ones(len(tr), np.float32)
    boost = np.where(np.asarray(is_member, bool)[tr], cluster_weight, 1.0).astype(np.float32)
    w = w * boost
    w = (w / w.mean()).astype(np.float32)
    n_clu = int(np.asarray(is_member, bool)[tr].sum())
    print(f"  weights: density_alpha={density_alpha} cluster_weight={cluster_weight}x "
          f"(members in train={n_clu}; w range [{w.min():.2f},{w.max():.2f}])")

    # --- standardize y in train space (CQR loss trains in z-space) -------------
    # y may contain NaN for UNLABELLED stars (wide-binary components with no gyro
    # age that ride in the store only for the equality constraint). y[tr]/[cal]/[te]
    # are always finite (drawn from the eligible=finite set), so y_mean/std are
    # clean; we 0-fill NaN in z-space (those rows are masked out of the CQR loss).
    has_age = np.isfinite(y)
    y_mean, y_std = float(y[tr].mean()), float(y[tr].std() + 1e-6)
    yz = (y - y_mean) / y_std
    yz = np.where(has_age, yz, 0.0)

    # --- carve a val fold out of tr for early stopping -------------------------
    perm = rng.permutation(len(tr))
    n_val = max(256, int(len(tr) * val_frac))
    val_idx = tr[perm[:n_val]]
    fit_idx = tr[perm[n_val:]]
    w_fit = w[perm[n_val:]]
    w_val = w[perm[:n_val]]

    # `zi_direct` swaps in the raw-z_i head (ZiTransformer) and bypasses the
    # alignment module entirely -- see that class for what is held fixed and what
    # necessarily differs. Everything below this block is shared verbatim, which
    # is the point: same optimiser, schedule, loss, early stopping, conformal
    # calibration, so the arms differ ONLY in what the head reads.
    n_in_proj = 0
    if zi_direct:
        if not freeze_backbone:
            # There is no backbone to unfreeze. Capacity for the "unfrozen
            # equivalent" arm is added through n_layers/ffn instead, so silently
            # accepting this would produce an arm that is not what it claims.
            raise ValueError(
                "zi_direct=True has no backbone to unfreeze; pass "
                "freeze_backbone=True and match capacity via n_layers/ffn")
        z_dims = {m: int(store.z[m].shape[1]) for m in store.mods}
        model = ZiTransformer(
            z_dims, store.mods, int(store.aux.shape[1]),
            d_model=d_model, n_heads=n_heads, n_layers=n_layers, ffn=ffn,
            dropout=dropout, n_quantiles=len(QUANTILES)).to(device)
        n_in_proj = model.n_in_proj_params
        print(f"  [zi_direct] raw z_i head, no alignment module. "
              f"input projections {n_in_proj:,} params "
              f"({', '.join(f'{m}:{d}' for m, d in z_dims.items())}, aux:"
              f"{int(store.aux.shape[1])})")
    else:
        # fresh backbone copy per run so a sweep / repeated call never inherits a
        # previously fine-tuned backbone (critical for the unfrozen sweep).
        backbone = copy.deepcopy(module.latent_backbone)
        model = AgeTransformer(
            backbone, store.mods,
            module.config.d_shared, module.config.d_res,
            d_model=d_model, n_heads=n_heads, n_layers=n_layers, ffn=ffn,
            dropout=dropout, n_quantiles=len(QUANTILES),
            freeze_backbone=freeze_backbone).to(device)

    head_params = [p for n, p in model.named_parameters()
                   if not n.startswith("backbone.") and p.requires_grad]
    n_head_params = sum(p.numel() for p in head_params)
    print(f"  head: d_model={d_model} n_layers={n_layers} n_heads={n_heads} "
          f"ffn={ffn} -> {n_head_params/1e6:.2f}M head params")
    groups = [{"params": head_params, "lr": lr_head, "weight_decay": weight_decay}]
    if not freeze_backbone:
        bb_params = [p for n, p in model.named_parameters()
                     if n.startswith("backbone.") and p.requires_grad]
        groups.append({"params": bb_params, "lr": lr_backbone, "weight_decay": weight_decay})
        print(f"  unfreeze: backbone trainable params="
              f"{sum(p.numel() for p in bb_params):,}")
    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    loss_fn = _cqr_loss()

    yz_t = torch.from_numpy(yz.astype(np.float32)).to(device)
    w_t = torch.from_numpy(w_fit).to(device)
    val_w_t = torch.from_numpy(w_val).to(device) if val_weighted else None
    if val_weighted:
        print(f"  early stop: WEIGHTED val_pinball (same density x cluster "
              f"weights as training; val w range [{w_val.min():.2f},{w_val.max():.2f}])")

    def run_loss(b_idx, b_w=None, train=False):
        z, mask, aux = store.batch(b_idx)
        if train and flex_dropout is not None:
            flex_dropout.torch_masks(mask, device)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16):
            pred = model(z, mask, aux).float()
            yb = yz_t[torch.from_numpy(np.ascontiguousarray(b_idx)).to(device)]
            per = loss_fn(pred.unsqueeze(1), yb.view(-1, 1)).sum(dim=(-2, -1))  # [B]
        if b_w is None:
            return per.mean()
        return (per * b_w).sum() / b_w.sum().clamp(min=1e-6)

    # --- coeval-group EQUALITY constraint setup (off unless cluster_lambda>0) ---
    # A "group" = open cluster OR wide-binary pair (cluster_ids[i] >= 0). The
    # constraint pool packs >=2-member groups into every batch; we EXCLUDE the
    # supervised held-outs (val/cal/te) from the pool so no eval star is trained
    # on, and free-fill the rest of each batch from fit_idx (= labelled train).
    use_cluster = (cluster_lambda > 0.0 and cluster_ids is not None)
    if use_cluster:
        c_arr = np.asarray(cluster_ids, dtype=np.int64)
        pm_arr = (np.ones(len(c_arr), np.float32) if p_member is None
                  else np.asarray(p_member, dtype=np.float32))
        forbidden = np.zeros(len(c_arr), dtype=bool)
        forbidden[np.concatenate([val_idx, cal, te])] = True
        group_to_members: dict[int, np.ndarray] = {}
        for gid in np.unique(c_arr[c_arr >= 0]):
            members = np.flatnonzero((c_arr == gid) & (~forbidden) & (pm_arr > 0))
            if len(members) >= 2:                 # a singleton can't form a pair
                group_to_members[int(gid)] = members
        n_groups = len(group_to_members)
        n_pairs = sum(1 for v in group_to_members.values() if len(v) == 2)
        n_unlab = int((~has_age[np.concatenate(list(group_to_members.values()))]).sum()) \
            if n_groups else 0
        delta_norm = float(cluster_huber_delta) / max(y_std, 1e-6)
        c_t = torch.from_numpy(c_arr).to(device)
        pm_t = torch.from_numpy(pm_arr).to(device)
        has_age_t = torch.from_numpy(has_age).to(device)
        # global per-star supervised weight (mean-1 over tr); 0 elsewhere so only
        # labelled train stars contribute to the (masked) CQR term in a pack.
        w_global = np.zeros(len(c_arr), np.float32)
        w_global[tr] = w
        wg_t = torch.from_numpy(w_global).to(device)
        print(f"  [cluster_constraint] lambda={cluster_lambda:.3g} "
              f"delta={cluster_huber_delta:.3g}dex (={delta_norm:.3g} norm) "
              f"pack K={cluster_pack_K} k={cluster_pack_k}; {n_groups:,} groups "
              f"({n_pairs:,} wide-binary pairs), {n_unlab:,} unlabelled members "
              f"(equality-only)")

    def run_loss_cluster(b_idx):
        """Masked-supervised CQR + within-group equality on a mixed batch."""
        z, mask, aux = store.batch(b_idx)
        bt = torch.from_numpy(np.ascontiguousarray(b_idx)).to(device)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16):
            pred = model(z, mask, aux).float()                       # [B, n_q] z-space
            yb = yz_t[bt]
            per = loss_fn(pred.unsqueeze(1), yb.view(-1, 1)).sum(dim=(-2, -1))
        wmask = wg_t[bt] * has_age_t[bt].float()                     # 0 for unlabelled
        sup = (per * wmask).sum() / wmask.sum().clamp(min=1e-6)
        # equality acts on the MEDIAN quantile (index 2 = the q50 point estimate,
        # the same column used for yp); pred is [B, n_q], not a scalar per star.
        eq = cluster_equality_loss(pred[:, 2], c_t[bt], pm_t[bt], delta_norm)
        return sup + cluster_lambda * eq, eq.detach()

    best, best_state, bad = float("inf"), None, 0
    n_fit = len(fit_idx)
    eq_sum, eq_steps = 0.0, 0
    for ep in range(max_epochs):
        model.train()
        if use_cluster:
            batches = build_cluster_aware_batches(
                group_to_members, fit_idx, batch_size, rng,
                pack_K=cluster_pack_K, pack_k=cluster_pack_k)
            eq_sum, eq_steps = 0.0, 0
            for b_idx in batches:
                opt.zero_grad(set_to_none=True)
                loss, eq = run_loss_cluster(b_idx)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                eq_sum += float(eq.item()); eq_steps += 1
        else:
            order = rng.permutation(n_fit)
            for s in range(0, n_fit, batch_size):
                sl = order[s:s + batch_size]
                opt.zero_grad(set_to_none=True)
                loss = run_loss(fit_idx[sl], w_t[sl], train=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
        sched.step()
        # --- validation ------------------------------------------------------
        # ⚠️ The UNWEIGHTED pinball loss is blind to the population this model is
        # judged on. Stars younger than 100 Myr are ~0.4% of the validation fold
        # but ~40% of open-cluster members, so the young tail contributes almost
        # nothing to the stopping decision while it dominates the cluster metric.
        # Measured across the six shipped rw05 runs: those that early-stopped at
        # epoch 37-39 left the head unable to predict below -1.05 dex and scored
        # 0.278-0.308 on clusters; those that ran to 62-111 reached -1.37..-1.43
        # and scored 0.228-0.238. Spearman(min y_pred, cluster MAE) = 0.90.
        # `val_weight` (from --val-weighted) applies the SAME density x cluster
        # weights used for training, so the criterion sees the tail it is
        # optimising. Default stays unweighted for byte-compatibility.
        model.eval()
        with torch.no_grad():
            vlosses, vws = [], []
            for s in range(0, len(val_idx), 4096):
                chunk = val_idx[s:s + 4096]
                wv = None if val_w_t is None else val_w_t[s:s + 4096]
                vlosses.append(run_loss(chunk, wv).item()
                               * (len(chunk) if wv is None else float(wv.sum())))
                vws.append(len(chunk) if wv is None else float(wv.sum()))
            vloss = sum(vlosses) / max(sum(vws), 1e-6)
        if vloss < best - 1e-5:
            best, bad = vloss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if ep % 5 == 0 or bad >= patience:
            eq_msg = (f"  eq_loss={eq_sum / max(eq_steps, 1):.4f}"
                      if use_cluster else "")
            print(f"    ep {ep:3d}  val_pinball={vloss:.4f}  best={best:.4f}  "
                  f"bad={bad}{eq_msg}")
        if bad >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)

    # --- predict raw quantiles on cal + te, un-standardize, sort, conformalize -
    @torch.no_grad()
    def predict_q(idx):
        model.eval()
        out = []
        for s in range(0, len(idx), 4096):
            z, mask, aux = store.batch(idx[s:s + 4096])
            with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16):
                out.append(model(z, mask, aux).float().cpu().numpy())
        q = np.concatenate(out, axis=0) * y_std + y_mean
        return np.sort(q, axis=1)        # enforce monotone quantiles

    q_cal = predict_q(cal)
    q_te = predict_q(te)
    q_cqr = cqr_adjust(q_cal, y[cal], q_te)
    yp = q_te[:, 2].copy()               # median (0.5 is index 2 of QUANTILES)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    info = {"best_val_pinball": best, "stopped_epoch": ep,
            "n_train_fit": int(n_fit), "n_cluster_train": n_clu,
            "n_head_params": int(n_head_params), "n_trainable": int(n_trainable),
            # 0 for the aligned arms; for zi_direct this is the per-modality
            # input-projection cost that makes the arm NOT param-matched to
            # frozen_tx, so it has to reach the table on its own.
            "n_in_proj_params": int(n_in_proj)}
    if use_cluster:
        info.update({"cluster_lambda": float(cluster_lambda),
                     "cluster_huber_delta": float(cluster_huber_delta),
                     "n_cluster_groups": int(n_groups),
                     "n_wide_binary_pairs": int(n_pairs),
                     "n_unlabelled_members": int(n_unlab),
                     "final_eq_loss": float(eq_sum / max(eq_steps, 1))})
    if return_extras:
        extras = {"model": model, "y_mean": y_mean, "y_std": y_std,
                  "q_cal": q_cal, "y_cal": np.asarray(y[cal], dtype=float).copy()}
        return yp, q_cqr, info, extras
    return yp, q_cqr, info


def save_fitted_head(head_dir, extras, *, mods, d_shared, d_res, arch,
                     recipe=None) -> None:
    """Persist a train_predict(..., return_extras=True) result so future
    evaluations are load-and-predict instead of a 35-min retrain.

    Writes head_state.pt (full state_dict incl. any fine-tuned backbone +
    rebuild args), cqr_cal.npz (the conformal calibration fold) and
    head_meta.json (recipe provenance). Companion: ``load_fitted_head``.
    """
    import json
    from pathlib import Path
    head_dir = Path(head_dir)
    head_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": extras["model"].state_dict(),
        "mods": [str(m) for m in mods],
        "d_shared": int(d_shared), "d_res": int(d_res),
        "arch": dict(arch),
        "y_mean": float(extras["y_mean"]), "y_std": float(extras["y_std"]),
    }, head_dir / "head_state.pt")
    cal = {"q_cal": extras["q_cal"], "y_cal": extras["y_cal"]}
    if extras.get("g_cal") is not None:        # per-source CQR groups (v3)
        cal["g_cal"] = np.asarray(extras["g_cal"]).astype(str)
    np.savez(head_dir / "cqr_cal.npz", **cal)
    (head_dir / "head_meta.json").write_text(json.dumps({
        "class": "AgeTransformer", "quantiles": list(QUANTILES),
        "arch": dict(arch), "recipe": dict(recipe or {}),
        "contract": "load_fitted_head(head_dir, module, device) -> extras; "
                    "predict raw z-quantiles on a RawStore batch, "
                    "un-standardize with y_mean/y_std, conformalize with "
                    "cqr_adjust(q_cal, y_cal, q_te)  # cal fold FIRST",
    }, indent=1))
    print(f"[save-head] -> {head_dir}")


def load_fitted_head(head_dir, module, device, xp_encoder=None):
    """Rebuild a saved head (see ``save_fitted_head``) into the same extras
    dict train_predict(return_extras=True) returns: {model, y_mean, y_std,
    q_cal, y_cal}. ``module`` supplies the backbone skeleton from the base
    alignment checkpoint; the saved state_dict then overwrites its weights
    with the fine-tuned ones."""
    from pathlib import Path
    head_dir = Path(head_dir)
    blob = torch.load(head_dir / "head_state.pt", map_location="cpu",
                      weights_only=False)
    backbone = copy.deepcopy(module.latent_backbone)
    arch = dict(blob["arch"])
    flow = arch.pop("flow", None)
    model = AgeTransformer(
        backbone, list(blob["mods"]), blob["d_shared"], blob["d_res"],
        n_quantiles=len(QUANTILES), **arch)
    if flow is not None:
        model.head = FlowHead(arch["d_model"], **flow)
    model = model.to(device)
    if xp_encoder is not None:   # arms saved with an unfrozen XP encoder (xp_encoder_finetune) carry its weights
        model.xp_encoder = xp_encoder
    model.load_state_dict(blob["state_dict"])
    model.eval()
    cal = np.load(head_dir / "cqr_cal.npz")
    return {"model": model, "y_mean": blob["y_mean"], "y_std": blob["y_std"],
            "q_cal": cal["q_cal"], "y_cal": cal["y_cal"]}


def train_predict_moe(store, module, y, tr, cal, te, *,
                      young_thresh_gyr=1.0, young_oversample=6, cluster_oversample=10,
                      young_density_resample=True, corr_l2=0.1,
                      is_member=None, gate_lambda=1.0, stopgrad_corr_trunk=True,
                      freeze_backbone=False, d_model=256, n_heads=8, n_layers=2,
                      ffn=1024, dropout=0.1, lr_head=3e-4, lr_backbone=3e-5,
                      weight_decay=1e-4, batch_size=1024, max_epochs=120,
                      patience=12, val_frac=0.1, seed=42, device=None):
    """Soft-gated residual age fine-tune: a BULK CQR head + a young CORRECTION head
    + a gate, trained jointly; the deployed prediction is

        q_final = q_bulk + sigmoid(gate) * corr.

    This is built to be BEST on the full population AND good on young/clusters at
    once. The bulk head is trained on the NATURAL distribution (oversampled copies
    down-weighted 1/rep) so it equals the plain full-population predictor; the gate
    is BCE-supervised on true ``age<young_thresh`` and ALSO calibrated to the
    natural prior (1/rep) so confident-old stars get ``sigmoid(gate)≈0`` -> q_final
    ≈ q_bulk (full-population accuracy preserved BY CONSTRUCTION — no hard routing
    can swap a good bulk pred for a bad young one). The correction is a residual on
    ``q_bulk.detach()`` trained where the gate fires (``s`` weight) on the
    young-oversampled stream, with an L2 penalty pinning it to 0 where old, so it
    only moves young/cluster predictions. Inverse-density resampling within young
    (+ cluster oversample) feeds the correction the rare youngest/cluster stars.
    Calibration = single split-CQR on q_final (no routing -> one distribution).
    Returns yp, q_cqr_te, info, extras."""
    rng = np.random.RandomState(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_member = (np.zeros(len(y), bool) if is_member is None
                 else np.asarray(is_member, bool))

    young = (10.0 ** y < float(young_thresh_gyr))            # finite over tr/cal/te
    y_mean, y_std = float(y[tr].mean()), float(y[tr].std() + 1e-6)
    yz = ((y - y_mean) / y_std).astype(np.float32)

    perm = rng.permutation(len(tr))
    n_val = max(256, int(len(tr) * val_frac))
    val_idx, fit_idx = tr[perm[:n_val]], tr[perm[n_val:]]

    # young/cluster RESAMPLING for the correction's gradient signal (the youngest,
    # rarest get the most copies via inverse age-density). Old stars stay rep=1.
    yng = young[fit_idx]
    rep = np.ones(len(fit_idx), dtype=np.int64)
    if young_density_resample and yng.any():
        wy = R._density_weights(y[fit_idx][yng], 1.0).astype(np.float64)   # ~1/density(age)
        wy = wy / wy.mean() * float(young_oversample)
        rep[yng] = np.clip(np.round(wy), 1, 3 * young_oversample).astype(np.int64)
    else:
        rep[yng] = int(young_oversample)
    mem = is_member[fit_idx]
    rep[mem] = np.maximum(rep[mem], int(cluster_oversample))
    fit_pool = np.repeat(fit_idx, rep)                      # oversampled stream (for corr)
    # natural weight: undo the oversampling for the BULK head + gate so they see the
    # true distribution (each star totals weight 1) -> q_bulk == plain, gate calibrated.
    w_nat_pool = np.repeat((1.0 / rep).astype(np.float32), rep)

    backbone = copy.deepcopy(module.latent_backbone)
    model = AgeMoE(backbone, store.mods, module.config.d_shared, module.config.d_res,
                   d_model=d_model, n_heads=n_heads, n_layers=n_layers, ffn=ffn,
                   dropout=dropout, n_quantiles=len(QUANTILES),
                   freeze_backbone=freeze_backbone,
                   stopgrad_corr_trunk=stopgrad_corr_trunk).to(device)
    head_params = [p for n, p in model.named_parameters()
                   if not n.startswith("backbone.") and p.requires_grad]
    groups = [{"params": head_params, "lr": lr_head, "weight_decay": weight_decay}]
    if not freeze_backbone:
        bb_params = [p for n, p in model.named_parameters()
                     if n.startswith("backbone.") and p.requires_grad]
        groups.append({"params": bb_params, "lr": lr_backbone, "weight_decay": weight_decay})
    n_head_params = sum(p.numel() for p in head_params)
    _vy = 10.0 ** y[fit_pool] < 0.3
    print(f"  MoE soft-gated residual (q=bulk+sig(gate)*corr), stopgrad_corr_trunk="
          f"{stopgrad_corr_trunk}, corr_l2={corr_l2}, young<{young_thresh_gyr}Gyr "
          f"(fit young={int(young[fit_idx].sum())}/{len(fit_idx)}, members="
          f"{int(is_member[fit_idx].sum())}); resample young x{young_oversample} "
          f"(density={young_density_resample}) cluster x{cluster_oversample} -> stream "
          f"{len(fit_pool):,} (young frac {young[fit_pool].mean():.2f}, <0.3Gyr frac "
          f"{_vy.mean():.3f}); {n_head_params/1e6:.2f}M head params")
    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    loss_fn = _cqr_loss()
    bce_none = torch.nn.BCEWithLogitsLoss(reduction="none")
    yz_t = torch.from_numpy(yz).to(device)
    young_t = torch.from_numpy(young.astype(np.float32)).to(device)
    wnat_t = torch.from_numpy(w_nat_pool).to(device)
    _it = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)

    def per_cqr(pred, yb):                                   # [B,nq],[B] -> [B]
        return loss_fn(pred.unsqueeze(1), yb.view(-1, 1)).sum(dim=(-2, -1))

    def run_loss_moe(b_idx, b_wnat):
        z, mask, aux = store.batch(b_idx)
        bt = _it(b_idx)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16):
            q_bulk, corr, glog = model(z, mask, aux)
            q_bulk, corr, glog = q_bulk.float(), corr.float(), glog.float()
            yb, yy = yz_t[bt], young_t[bt]
            s = torch.sigmoid(glog).detach()                # soft gate (BCE-trained)
            wsum = b_wnat.sum().clamp(min=1e-6)
            # bulk head: NATURAL distribution -> = plain full-population predictor
            l_bulk = (b_wnat * per_cqr(q_bulk, yb)).sum() / wsum
            # correction trained in the DEPLOYED form (q_bulk + s*corr) so it is NOT
            # under-applied at inference (gate(young)~0.5 would otherwise halve it);
            # the grad to corr is ∝ s, so it auto-focuses on the young/cluster stars.
            l_corr = per_cqr(q_bulk.detach() + s.unsqueeze(-1) * corr, yb).mean()
            # pin corr -> 0 where old (1-s), so it never moves the bulk regime
            l_reg = corr_l2 * ((1 - s) * corr.pow(2).mean(-1)).mean()
            # gate: BCE, natural-weighted (calibrated to the true ~5% young prior)
            l_gate = (b_wnat * bce_none(glog, yy)).sum() / wsum
        return l_bulk + l_corr + l_reg + gate_lambda * l_gate

    @torch.no_grad()
    def val_pinball():
        model.eval()
        tot, n = 0.0, 0
        for s in range(0, len(val_idx), 4096):
            vb = val_idx[s:s + 4096]
            z, mask, aux = store.batch(vb)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16):
                q_bulk, corr, glog = model(z, mask, aux)
            q = q_bulk.float() + torch.sigmoid(glog.float()).unsqueeze(-1) * corr.float()
            tot += float(per_cqr(q, yz_t[_it(vb)]).sum()); n += len(vb)
        return tot / max(n, 1)

    best, best_state, bad, ep = float("inf"), None, 0, 0
    n_pool = len(fit_pool)
    for ep in range(max_epochs):
        model.train()
        order = rng.permutation(n_pool)
        for s in range(0, n_pool, batch_size):
            sl = order[s:s + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = run_loss_moe(fit_pool[sl], wnat_t[_it(sl)])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        vloss = val_pinball()
        if vloss < best - 1e-5:
            best, bad = vloss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if ep % 5 == 0 or bad >= patience:
            print(f"    ep {ep:3d}  val_pinball={vloss:.4f}  best={best:.4f}  bad={bad}")
        if bad >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)

    @torch.no_grad()
    def predict_all(idx):
        model.eval()
        qb, cr, gl = [], [], []
        for s in range(0, len(idx), 4096):
            z, mask, aux = store.batch(idx[s:s + 4096])
            with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16):
                a, b, c = model(z, mask, aux)
            qb.append(a.float().cpu().numpy()); cr.append(b.float().cpu().numpy())
            gl.append(c.float().cpu().numpy())
        qb = np.concatenate(qb) * y_std + y_mean
        cr = np.concatenate(cr) * y_std                     # corr is a z-space shift
        p = 1.0 / (1.0 + np.exp(-np.concatenate(gl)))
        qf = np.sort(qb + p[:, None] * cr, axis=1)          # deployed prediction
        return qb, cr, p, qf

    qb_cal, cr_cal, p_cal, qf_cal = predict_all(cal)
    qb_te, cr_te, p_te, qf_te = predict_all(te)
    # single split-CQR on the deployed q_final (no routing -> one distribution)
    q_cqr_te = np.sort(cqr_adjust(qf_cal, y[cal], qf_te), axis=1)
    yp = q_cqr_te[:, 2].copy()

    try:
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(young[te], p_te))
    except Exception:
        auc = float("nan")
    bulk_te = np.sort(qb_te, axis=1)[:, 2]                   # bulk-only median (diag)
    info = {"best_val_pinball": best, "stopped_epoch": ep, "gate_auc": auc,
            "young_thresh_gyr": float(young_thresh_gyr),
            "bulk_only_mae": float(np.mean(np.abs(bulk_te - y[te]))),
            "mean_gate_old": float(p_te[~young[te]].mean()),
            "mean_gate_young": float(p_te[young[te]].mean()),
            "mean_abs_corr_young": float(np.abs(cr_te[young[te], 2]).mean()),
            "mean_abs_corr_old": float(np.abs(cr_te[~young[te], 2]).mean()),
            "young_oversample": int(young_oversample),
            "cluster_oversample": int(cluster_oversample),
            "young_density_resample": bool(young_density_resample),
            "corr_l2": float(corr_l2), "gate_lambda": float(gate_lambda),
            "stopgrad_corr_trunk": bool(stopgrad_corr_trunk),
            "freeze_backbone": bool(freeze_backbone),
            "n_head_params": int(n_head_params),
            "n_trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad))}
    extras = {"model": model, "y_mean": y_mean, "y_std": y_std,
              "p_te": p_te, "qb_te": qb_te, "cr_te": cr_te, "qf_te": qf_te,
              "qb_cal": qb_cal, "cr_cal": cr_cal, "p_cal": p_cal, "qf_cal": qf_cal,
              "y_te": np.asarray(y[te], float).copy(),
              "y_cal": np.asarray(y[cal], float).copy()}
    return yp, q_cqr_te, info, extras


# --------------------------------------------------------------------------- #
# 4. one split end-to-end
# --------------------------------------------------------------------------- #
def run_split(store, module, run_dir, split, thr_z, pms_z, args, out_dir, device,
              cap=None):
    """cap = optional {d_model,n_layers,ffn,n_heads} capacity override (sweep);
    falls back to the CLI args. Returns the single-row metrics dict (+ params)."""
    d_model = cap["d_model"] if cap else args.d_model
    n_layers = cap["n_layers"] if cap else args.n_layers
    ffn = cap["ffn"] if cap else args.ffn
    n_heads = cap["n_heads"] if cap else args.n_heads
    cfg = json.load(open(run_dir / "config.json"))
    star_ids = store.star_ids
    age = load_age(star_ids)
    y = np.asarray(age["y"], dtype=float)
    clusters = np.asarray(age["meta"]["cluster_id"], dtype=object)
    is_member = np.array([len(str(c)) > 0 for c in clusters])

    fin = np.isfinite(y)
    eligible = np.flatnonzero(fin & (y >= pms_z))
    n_drop = int((fin & (y < pms_z)).sum())
    print(f"\n=== {split} split === dropped {n_drop} PMS stars "
          f"(< {10**pms_z*1e3:.0f} Myr); eligible={len(eligible)}")

    test_kids = R._load_split_kids(cfg["splits_dir"], "test")
    if split == "clean":
        tr, cal, te = R._split_clean_with_cal(eligible, star_ids, test_kids, 0.15, 42)
    else:
        tr, cal, te = R._split_full_with_cal(eligible, 0.2, 0.15, 42)
    print(f"  n_tr={len(tr)} n_cal={len(cal)} n_te={len(te)} "
          f"| boundary={10**thr_z*1e3:.0f} Myr "
          f"(young tr={int((y[tr]<thr_z).sum())}, te={int((y[te]<thr_z).sum())})")

    t = time.time()
    yp, q_cqr, info = train_predict(
        store, module, y, tr, cal, te,
        freeze_backbone=args.freeze_backbone,
        density_alpha=args.density_alpha, cluster_weight=args.cluster_weight,
        is_member=is_member,
        d_model=d_model, n_heads=n_heads, n_layers=n_layers,
        ffn=ffn, dropout=args.dropout,
        lr_head=args.lr_head, lr_backbone=args.lr_backbone,
        weight_decay=args.weight_decay, batch_size=args.batch_size,
        max_epochs=args.max_epochs, patience=args.patience,
        val_frac=0.1, seed=42, device=device)
    print(f"  trained in {time.time()-t:.0f}s ({info})")

    base_tag = "unfrozen" if not args.freeze_backbone else "frozen"
    pm = info["n_head_params"] / 1e6
    arm = (f"tx_{base_tag}_{d_model}d{n_layers}L_{pm:.1f}M" if cap
           else f"tx_{base_tag}")
    yt = y[te]; clu_te = clusters[te]
    res, tab = evaluate(arm, yt, yp, q_cqr, clu_te, thr_z, args.min_cluster_n)
    res.update(d_model=d_model, n_layers=n_layers, n_heads=n_heads, ffn=ffn,
               n_head_params=info["n_head_params"], n_trainable=info["n_trainable"],
               stopped_epoch=info["stopped_epoch"], frozen=args.freeze_backbone)
    summ = pd.DataFrame([res]).set_index("arm")
    print("\n--- summary (single transformer, no split) ---")
    pd.set_option("display.width", 220)
    print(summ.round(3).to_string())
    print("\n--- per-cluster |bias| (dex), youngest -> oldest ---")
    print(tab[["n", "age_myr", "absbias", "pred_std", "w95"]]
          .sort_values("age_myr").round(3).to_string())
    print("  (oracle two-head ceiling for reference: R2_young ~ +0.7-0.8, "
          "see age_regime_split arm_summary)")

    out_dir.mkdir(parents=True, exist_ok=True)
    summ.to_csv(out_dir / f"summary__{split}__{arm}.csv")
    tab.sort_values("age_myr").to_csv(out_dir / f"per_cluster__{split}__{arm}.csv")
    plot_truth_vs_pred({arm: (yp, q_cqr)}, yt, clu_te, thr_z,
                       out_dir / f"cluster_truth_vs_pred__{split}__{arm}.png",
                       split, args.min_cluster_n)

    if args.dump_predictions:
        w95 = q_cqr[:, 4] - q_cqr[:, 0]
        pd.DataFrame({
            "gaia_source_id": star_ids[te], "split": split, "version": arm,
            "y_true": yt, "y_pred": yp,
            "q025": q_cqr[:, 0], "q16": q_cqr[:, 1], "q50": q_cqr[:, 2],
            "q84": q_cqr[:, 3], "q975": q_cqr[:, 4], "w95": w95,
            "age_myr_true": 10 ** yt * 1e3, "age_myr_pred": 10 ** yp * 1e3,
            "cluster_id": clu_te,
            "age_source": np.asarray(age["meta"]["age_consensus_source"])[te],
        }).to_csv(out_dir / f"predictions__{split}__{arm}.csv", index=False)
        print(f"  dumped predictions -> predictions__{split}__{arm}.csv")
    print(f"\nartifacts -> {out_dir}")
    return res


# --------------------------------------------------------------------------- #
# 4b. capacity-sweep plot
# --------------------------------------------------------------------------- #
def plot_sweep(df: pd.DataFrame, split: str, out: Path):
    import matplotlib.pyplot as plt
    df = df.sort_values("n_head_params")
    x = df["n_head_params"] / 1e6
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    ax.plot(x, df["R2_all"], "o-", label="R² all", color="#1f77b4")
    ax.plot(x, df["R2_young"], "s-", label="R² young (<1 Gyr)", color="#d62728")
    ax.plot(x, df["R2_old"], "^-", label="R² old", color="#2ca02c")
    ax.axhline(0, color="grey", lw=0.7, ls=":")
    ax.set(xlabel="head params (M)", ylabel="R²",
           title=f"capacity sweep — R² ({split})")
    ax.legend(); ax.grid(alpha=0.3)
    ax = axes[1]
    ax.plot(x, df["MAE_young"], "s-", label="MAE young", color="#d62728")
    ax.plot(x, df["MAE_old"], "^-", label="MAE old", color="#2ca02c")
    ax.plot(x, df["scatter_young_cl"], "o--", label="young within-cluster σ",
            color="#ff7f0e")
    ax.set(xlabel="head params (M)", ylabel="dex",
           title=f"capacity sweep — error ({split})")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"  sweep plot -> {out}")


# --------------------------------------------------------------------------- #
# 5. main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--checkpoint", default="best_checkpoint.pt")
    ap.add_argument("--raw-cache", type=Path, default=None,
                    help="raw per-modality token cache (.npz); shared by both versions")
    ap.add_argument("--split", default="both", choices=["clean", "full", "both"])
    ap.add_argument("--boundary-gyr", type=float, default=1.0,
                    help="young/old boundary for REPORTING only (no split is used)")
    ap.add_argument("--min-age-myr", type=float, default=50.0,
                    help="drop stars younger than this (pre-MS, gyro-invalid)")
    # loss reweighting (the two root-cause fixes)
    ap.add_argument("--density-alpha", type=float, default=1.0,
                    help="young upsample: per-sample weight ~ density(age)^-alpha")
    ap.add_argument("--cluster-weight", type=float, default=10.0,
                    help="flat loss boost (x) for open-cluster members (cluster_id "
                         "set; already purity-gated at p>=0.7 upstream) — coeval "
                         "gyro-independent ground truth, trustworthy at any age")
    # the two versions
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--freeze-backbone", dest="freeze_backbone", action="store_true",
                     help="frozen perceiver backbone + transformer head (default)")
    grp.add_argument("--unfreeze-backbone", dest="freeze_backbone", action="store_false",
                     help="train the perceiver latent backbone end-to-end with the head")
    ap.set_defaults(freeze_backbone=True)
    # transformer head (NOT small)
    ap.add_argument("--d-model", dest="d_model", type=int, default=256)
    ap.add_argument("--n-heads", dest="n_heads", type=int, default=8)
    ap.add_argument("--n-layers", dest="n_layers", type=int, default=6)
    ap.add_argument("--ffn", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--capacity-sweep", action="store_true",
                    help="sweep the 8 CAPACITY_SWEEP heads (~2M->20M, nhead=8) "
                         "instead of a single fixed-size head")
    # optim
    ap.add_argument("--lr-head", dest="lr_head", type=float, default=5e-4)
    ap.add_argument("--lr-backbone", dest="lr_backbone", type=float, default=5e-5)
    ap.add_argument("--weight-decay", dest="weight_decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", dest="batch_size", type=int, default=1024)
    ap.add_argument("--max-epochs", dest="max_epochs", type=int, default=120)
    ap.add_argument("--patience", type=int, default=12)
    # extraction + io
    ap.add_argument("--extract-batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--min-cluster-n", type=int, default=5)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--dump-predictions", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    raw_cache = args.raw_cache or (args.run_dir / "age_raw_tokens.npz")
    raw = extract_raw(args.run_dir, args.checkpoint, raw_cache,
                      args.extract_batch_size, args.num_workers)
    store = RawStore(raw, device)

    # rebuild the module (need the live DualStreamBackbone for both versions).
    dataset_dims = {str(m): int(d) for m, d in zip(raw["mods"], raw["mod_dims"])}
    ckpt = torch.load(str(args.run_dir / args.checkpoint),
                      map_location="cpu", weights_only=False)
    # attach_v1_backbone_shim: byte-safe no-op on encoders that already have a real
    # DualStreamBackbone (astro_perceiver). On the backbone-free VANILLA encoders
    # (latent_backbone is None) it wraps the per-modality shared/residual heads in the
    # DualStreamBackbone (z,mask,aux)->(s_dict,r_dict) signature, so the deepcopy in
    # train_predict copies the alignment heads and --unfreeze-backbone trains the whole
    # alignment module end-to-end. Mirrors age_gyro_benchmark.py main-fit build.
    module = _build_module_from_checkpoint(ckpt, dataset_dims, device,
                                           attach_v1_backbone_shim=True)
    print(f"module {module.num_parameters():,} params | backbone "
          f"{'UNFROZEN (end-to-end)' if not args.freeze_backbone else 'FROZEN'}")

    pms_z = np.log10(args.min_age_myr / 1e3)
    thr_z = np.log10(args.boundary_gyr)
    tag = "unfrozen" if not args.freeze_backbone else "frozen"
    out_dir = args.out_dir or (args.run_dir / f"age_transformer_{tag}")

    splits = ["clean", "full"] if args.split == "both" else [args.split]
    for sp in splits:
        if args.capacity_sweep:
            rows = []
            for i, c in enumerate(CAPACITY_SWEEP):
                cap = dict(c, n_heads=SWEEP_N_HEADS)
                print(f"\n########## sweep [{i+1}/{len(CAPACITY_SWEEP)}] "
                      f"d_model={cap['d_model']} n_layers={cap['n_layers']} "
                      f"({tag}, {sp}) ##########")
                rows.append(run_split(store, module, args.run_dir, sp, thr_z,
                                      pms_z, args, out_dir, device, cap=cap))
            df = pd.DataFrame(rows).set_index("arm")
            out_dir.mkdir(parents=True, exist_ok=True)
            cols = ["n_head_params", "n_trainable", "d_model", "n_layers",
                    "R2_all", "R2_young", "R2_old", "MAE_young", "MAE_old",
                    "bias_young", "scatter_young_cl", "scatter_all_cl",
                    "w95_young", "stopped_epoch"]
            df = df[[c for c in cols if c in df.columns]]
            df.to_csv(out_dir / f"capacity_sweep__{sp}.csv")
            print(f"\n===== capacity sweep summary ({tag}, {sp}) =====")
            print(df.round(3).to_string())
            plot_sweep(df.reset_index(), sp, out_dir / f"capacity_sweep__{sp}.png")
        else:
            run_split(store, module, args.run_dir, sp, thr_z, pms_z, args,
                      out_dir, device)


if __name__ == "__main__":
    main()


# --------------------------------------------------------------------------- #
# MULTI-LABEL training (the no-gyro dataset): each star carries up to K labels
# (cluster / wdms / seismo / subgiant / turnoffiso) with per-(star,label)
# weights V baked by scripts/build_ages_nogyro_dataset.py (quality weights x
# cell caps -- the isochrone-imbalance control lives THERE, not here). The loss
# is the V-weighted sum of the CQR pinball against every present label; val
# early-stopping uses the same weighted objective; conformal calibration and
# the returned point predictions use the tier-priority PRIMARY label. A
# separate entry point (like train_predict_moe) so the legacy path stays
# byte-identical.
def cqr_adjust_grouped(q_cal, y_cal, g_cal, q_te, g_te, min_n=50):
    """Split-CQR calibrated SEPARATELY per group (e.g. the primary label
    source). Stars whose group has < min_n calibration stars (or is unknown)
    fall back to the pooled adjustment. Motivation: a pooled calibration on
    the no-gyro set is dominated by +-4% subgiant labels and under-covers
    clusters (NGC-752 1-sigma coverage 40% vs 89% for the rw05 head)."""
    q_cal = np.asarray(q_cal, float); y_cal = np.asarray(y_cal, float)
    g_cal = np.asarray(g_cal, dtype=object); g_te = np.asarray(g_te, dtype=object)
    out = cqr_adjust(q_cal, y_cal, q_te)
    used = {}
    for g in np.unique(g_te.astype(str)):
        mc = (g_cal.astype(str) == g)
        if g == '' or int(mc.sum()) < min_n:
            continue
        mt = (g_te.astype(str) == g)
        out[mt] = cqr_adjust(q_cal[mc], y_cal[mc], q_te[mt])
        used[str(g)] = int(mc.sum())
    return out, used


def inv_cdf(p, edges, qs=QUANTILES):
    """(B, n) cell probabilities (rows sum to 1), (n+1,) cell edges -> (B, len(qs)) inverse CDF, piecewise-uniform within cells"""
    cdf = p.cumsum(-1)
    qt = torch.tensor(qs, dtype=p.dtype, device=p.device).expand(len(p), -1).contiguous()
    j = torch.searchsorted(cdf, qt).clamp(max=p.shape[1] - 1)
    lo = cdf.gather(1, j) - p.gather(1, j)
    f = ((qt - lo) / p.gather(1, j).clamp(min=1e-12)).clamp(0, 1)
    return edges[j] + f * (edges[j + 1] - edges[j])


# Flow-head posterior grid, 0.005 dex from 0.8 Myr to 17.8 Gyr (labels span -3.0..1.64; the 74 train labels
# above 1.25 are seismic outliers older than the Universe and sit beyond the grid, as BinnedPrior caps at 14 Gyr)
LOGAGE_GRID = np.round(np.arange(-3.1, 1.25 + 1e-9, 0.005), 6)


def grid_cells(grid):
    """(G,) increasing grid points -> (G+1,) edges of the cells centred on them (for inv_cdf)"""
    h = (grid[1:] - grid[:-1]) / 2
    return torch.cat([grid[:1] - h[:1], grid[:-1] + h, grid[-1:] + h[-1:]])


def grid_modes(p, grid, frac=0.1):
    """(B, G) density on the grid -> mode (B,) and the number of local maxima above frac x the peak (B,): the bimodality flag"""
    pad = torch.nn.functional.pad(p, (1, 1), value=-1.0)
    c = pad[:, 1:-1]
    pk = (c > pad[:, :-2]) & (c >= pad[:, 2:]) & (c > frac * p.amax(1, keepdim=True))
    return grid[p.argmax(1)], pk.sum(1)


class FlowHead(nn.Module):
    """The AgeTransformer's last layer as a 1-D conditional normalizing flow over STANDARDISED log age
    (neural spline flow, Durkan+2019 arXiv:1906.04032, via zuko, Rozet+; a flow posterior for stellar ages: Van-Lane+2024
    ChronoFlow arXiv:2412.12244), context = the pooled CLS feature. A 1-D flow is a monotone map y -> u ~ N(0, 1), so the
    quantiles are exact, q_p = f^-1(Phi^-1(p)): forward returns the QUANTILES and every quantile-head consumer is unchanged."""

    def __init__(self, d_model, bins=8, transforms=3, hidden=(128, 128)):
        super().__init__()
        import zuko
        self.flow = zuko.flows.NSF(features=1, context=d_model, bins=bins, transforms=transforms, hidden_features=list(hidden))
        self.register_buffer("u", torch.special.ndtri(torch.tensor(QUANTILES, dtype=torch.float32)))

    def forward(self, ctx):
        with torch.autocast(ctx.device.type, enabled=False):   # splines in fp32, also under the trainer's bf16 autocast
            return self.flow(ctx.float()).transform.inv(self.u[:, None, None].expand(-1, len(ctx), 1))[..., 0].T

    def log_prob(self, ctx, y):
        """(B, d) context, (B, K) standardised log ages -> (B, K) log density"""
        with torch.autocast(ctx.device.type, enabled=False):
            return self.flow(ctx.float()).log_prob(y.float().T[..., None]).T


class NLE(nn.Module):
    """One neural likelihood p(t | log age [, BP-RP]) over k standardised PLS scores t (neural likelihood
    estimation, Papamakarios+2019 arXiv:1805.07226; NSF, Durkan+2019 arXiv:1906.04032; as encoTESS ext/encotess/encotess/age.py),
    mixed with a uniform outlier density over the padded fit box, so a star off the fit manifold falls back to the prior."""

    def __init__(self, k, n_ctx, lo, hi, ctx_mean, ctx_std, transforms=4, hidden=(64, 64)):
        super().__init__()
        import zuko
        self.flow = zuko.flows.NSF(features=k, context=n_ctx, transforms=transforms, hidden_features=list(hidden))
        self.logit_eps = nn.Parameter(torch.tensor(-4.6))   # ASSUMPTION: outlier fraction starts at 1%, then learned
        f32 = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)
        self.register_buffer("log_u", -torch.log(f32(hi) - f32(lo)).sum())
        self.register_buffer("cm", f32(ctx_mean)); self.register_buffer("cs", f32(ctx_std))

    def forward(self, t, ctx):
        """(..., k) scores, (..., n_ctx) raw context (log age [Gyr][, BP-RP]) -> (...) log likelihood"""
        e = torch.sigmoid(self.logit_eps)
        return torch.logaddexp(torch.log1p(-e) + self.flow((ctx - self.cm) / self.cs).log_prob(t), torch.log(e) + self.log_u)


def fit_nle(T, A, W, C=None, *, seed=0, device="cpu", max_epochs=400, patience=25, batch=4096, lr=1e-3):
    """T (n, k) scores per star, A (n, K) raw log-age labels, W (n, K) weights (0 = absent), C (n,) BP-RP or None -> (NLE, info).
    Fit on the W-weighted (star, label) pairs, so the implied age prior is the W-weighted label distribution; early stopping
    on the weighted NLL of 20% of the STARS (all their labels held out together)."""
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    va = rng.rand(len(T)) < 0.2
    r, kk = np.nonzero(W > 0)
    ctx = A[r, kk][:, None] if C is None else np.c_[A[r, kk], C[r]]
    pad = T.std(0)   # ASSUMPTION: outlier box = fit range padded by 1 sd per score
    nle = NLE(T.shape[1], ctx.shape[1], T.min(0) - pad, T.max(0) + pad, ctx[~va[r]].mean(0), ctx[~va[r]].std(0)).to(device)
    tt, cc, ww = (torch.as_tensor(np.asarray(a, np.float32), device=device) for a in (T[r], ctx, W[r, kk]))
    fi, vi = np.flatnonzero(~va[r]), np.flatnonzero(va[r])
    opt = torch.optim.Adam(nle.parameters(), lr=lr)
    nll = lambda i: -(ww[i] * nle(tt[i], cc[i])).sum() / ww[i].sum()
    best, best_state, bad = float("inf"), None, 0
    for ep in range(max_epochs):
        nle.train()
        o = rng.permutation(fi)
        for s in range(0, len(o), batch):
            opt.zero_grad(set_to_none=True)
            loss = nll(o[s:s + batch])
            loss.backward()
            opt.step()
        nle.eval()
        with torch.no_grad():
            v = float(nll(vi))
        if v < best - 1e-4:
            best, bad, best_state = v, 0, copy.deepcopy(nle.state_dict())
        else:
            bad += 1
        if bad >= patience:
            break
    nle.load_state_dict(best_state)
    return nle.eval(), {"best_val_nll": best, "stopped_epoch": ep, "n_pairs_fit": len(fi), "n_pairs_val": len(vi),
                        "outlier_frac": float(torch.sigmoid(nle.logit_eps))}


class NLEAge(nn.Module):
    """Arm 23b: likelihood x prior on LOGAGE_GRID from a trained flow-head AgeTransformer net: t = PLS-k scores of its pooled
    CLS feature; stars with a finite colour[idx] use the colour likelihood nle_c, the rest nle. forward(z, mask, aux, idx) -> raw
    log-age quantiles (extras y_mean=0, y_std=1)."""

    def __init__(self, net, x_mean, x_std, rot, t_mean, t_std, nle, nle_c, log_prior, colour):
        super().__init__()
        self.net, self.nle, self.nle_c = net, nle, nle_c
        for name, a in (("x_mean", x_mean), ("x_std", x_std), ("rot", rot), ("t_mean", t_mean), ("t_std", t_std),
                        ("log_prior", log_prior), ("grid", LOGAGE_GRID),
                        ("colour", np.full(1, np.nan) if colour is None else colour)):
            self.register_buffer(name, torch.as_tensor(np.asarray(a), dtype=torch.float32))
        self.register_buffer("edges", grid_cells(self.grid))

    def grid_logpost(self, z, mask, aux, idx, chunk=256):
        x = self.net._cls_feature(z, mask, aux).float()
        t = (((x - self.x_mean) / self.x_std) @ self.rot - self.t_mean) / self.t_std
        out = []
        for s in range(0, len(t), chunk):
            tb, G = t[s:s + chunk], len(self.grid)
            a = self.grid[:, None, None].expand(G, len(tb), 1)
            ll = self.nle(tb.expand(G, -1, -1), a)                                 # (G, B)
            if self.nle_c is not None:
                c = self.colour[idx[s:s + chunk]]
                llc = self.nle_c(tb.expand(G, -1, -1), torch.cat([a, torch.nan_to_num(c)[None, :, None].expand(G, -1, 1)], -1))
                ll = torch.where(torch.isfinite(c), llc, ll)
            out.append(torch.log_softmax(ll.T + self.log_prior, -1))
        return torch.cat(out)

    def forward(self, z, mask, aux, idx):
        return inv_cdf(self.grid_logpost(z, mask, aux, idx).exp(), self.edges)


def fit_nle_age(net, batch, fit, Y, V, y_primary, tr, *, k=6, prior="train", colour=None, seed=42, device="cpu", smooth=0.05):
    """Arm 23b on a trained flow-head AgeTransformer net. batch(idx) -> (z, mask, aux) of store rows; fit = rows the PLS
    projection and the likelihoods are fit on; tr = all train rows (the 'train' prior = their V-weighted label histogram on
    LOGAGE_GRID, Gaussian-smoothed by `smooth` dex, with the 1% uniform floor of BinnedPrior); colour = (N,) BP-RP (NaN =
    missing -> the no-colour likelihood) or None. -> (NLEAge, info)"""
    from sklearn.cross_decomposition import PLSRegression
    net.eval()
    with torch.no_grad():
        X = torch.cat([net._cls_feature(*batch(fit[s:s + 4096])).float() for s in range(0, len(fit), 4096)]).cpu().numpy()
    pls = PLSRegression(n_components=k, scale=True).fit(X, y_primary[fit])
    T = pls.transform(X)
    tm, ts = T.mean(0), T.std(0)
    T = (T - tm) / ts
    nle, info = fit_nle(T, Y[fit], V[fit], seed=seed, device=device)
    info = {"k": k, "prior": prior, "n_fit_stars": len(fit), "pls_r2_fit": float(pls.score(X, y_primary[fit])), "nle": info}
    nle_c = None
    if colour is not None:
        ok = np.isfinite(colour[fit])
        nle_c, info["nle_colour"] = fit_nle(T[ok], Y[fit][ok], V[fit][ok], colour[fit][ok], seed=seed, device=device)
    G = len(LOGAGE_GRID)
    if prior == "uniform":
        lp = np.zeros(G)
    else:
        lab = V[tr] > 0
        edges = grid_cells(torch.tensor(LOGAGE_GRID)).numpy()
        h, _ = np.histogram(np.clip(Y[tr][lab], edges[0], edges[-1] - 1e-9), edges, weights=V[tr][lab])
        ker = np.exp(-0.5 * (np.arange(-50, 51) * 0.005 / smooth) ** 2)   # ASSUMPTION: 0.05 dex smoothing, +-5 sigma kernel
        h = np.convolve(h, ker / ker.sum(), mode="same")
        lp = np.log(h / h.sum() + 0.01 / G)
    return NLEAge(net, pls._x_mean, pls._x_std, pls.x_rotations_, tm, ts, nle, nle_c, lp, colour).to(device), info


class BinnedPrior(nn.Module):
    """Fix 3 (plan doc 12.29): age as log-age bins with logit adjustment (Menon+2021, arXiv:2007.07314;
    label shift: Lipton+2018, arXiv:1802.03916). In training the star's (regime x modality) log prior is
    added to the head logits, so the head only learns the evidence; at inference the regime prior pooled
    over modalities is added instead, so the answer no longer depends on which instruments saw the star.
    Labels enter as a two-hot over bin centres (expectation = the label exactly).

    group: (N,) train-prior group per store row; infer_of_group: (G,) inference-prior group of each group.
    Priors are V-weighted label histograms of the train rows idx (the weights the loss sees)."""

    def __init__(self, Y, V, idx, group, infer_of_group, n_bins=48, alpha=0.01):
        super().__init__()
        lab = V[idx] > 0
        y = Y[idx][lab]
        # ASSUMPTION: top edge capped at 14 Gyr (a few seismic labels reach 44 Gyr); older labels sit in the top bin
        edges = np.linspace(y.min() - 0.05, min(y.max(), np.log10(14.0)) + 0.05, n_bins + 1)
        self.register_buffer("edges", torch.tensor(edges, dtype=torch.float32))
        self.register_buffer("centers", (self.edges[1:] + self.edges[:-1]) / 2)
        G, Gi = int(group.max()) + 1, int(infer_of_group.max()) + 1
        r, k = np.nonzero(lab)
        i, w = (t.numpy() for t in self.twohot(torch.tensor(Y[idx][r, k], dtype=torch.float32)))
        g, v = group[idx][r], V[idx][r, k]
        h = np.zeros((G, n_bins))
        np.add.at(h, (g, i), v * (1 - w)); np.add.at(h, (g, i + 1), v * w)
        hi = np.zeros((Gi, n_bins)); np.add.at(hi, infer_of_group, h)

        def logp(hh, fallback):
            # ASSUMPTION: alpha = 1% of a group's mass spread evenly (keeps empty bins finite); an empty group uses fallback
            m = hh.sum(axis=1, keepdims=True)
            p = np.where(m > 0, (hh + alpha * m / n_bins) / np.maximum((1 + alpha) * m, 1e-12), fallback)
            return np.log(p)
        pooled = (h.sum(0) + alpha * h.sum() / n_bins) / ((1 + alpha) * h.sum())
        lp_inf = logp(hi, pooled)
        self.register_buffer("lp_tr", torch.tensor(logp(h, np.exp(lp_inf[infer_of_group])), dtype=torch.float32))
        self.register_buffer("lp_inf", torch.tensor(lp_inf[infer_of_group], dtype=torch.float32))
        self.mass = h.sum(axis=1)

    def twohot(self, y):
        c = self.centers
        i = (torch.searchsorted(c, y.contiguous()) - 1).clamp(0, len(c) - 2)
        w = ((y - c[i]) / (c[i + 1] - c[i])).clamp(0, 1)
        return i, w

    def ce(self, logits, Y, g):
        """(B, nb) logits, (B, K) labels, (B,) groups -> (B, K) cross-entropy under the TRAIN prior."""
        logp = torch.log_softmax(logits + self.lp_tr[g], dim=-1)
        i, w = self.twohot(Y)
        return -((1 - w) * logp.gather(1, i) + w * logp.gather(1, i + 1))

    def probs(self, logits, g):
        return torch.softmax(logits + self.lp_inf[g], dim=-1)

    def expect(self, logits, g):
        return (self.probs(logits, g) * self.centers).sum(-1)

    def quantiles(self, logits, g, qs=QUANTILES):
        """inverse CDF of the inference posterior, piecewise-uniform within bins -> (B, len(qs)) log age"""
        return inv_cdf(self.probs(logits, g), self.edges, qs)


class BinnedAge(nn.Module):
    """AgeTransformer (bin logits) + BinnedPrior -> quantiles under the inference prior; idx = store rows."""

    def __init__(self, model, bp, group):
        super().__init__()
        self.model, self.bp = model, bp
        self.register_buffer("g", torch.as_tensor(np.asarray(group), dtype=torch.long))

    def forward(self, z_dict, mask_dict, aux, idx):
        return self.bp.quantiles(self.model(z_dict, mask_dict, aux).float(), self.g[idx])


def train_predict_multilabel(store, module, Y, V, y_primary, tr, cal, te, *,
                             freeze_backbone, d_model, n_heads, n_layers, ffn,
                             dropout, lr_head, lr_backbone, weight_decay,
                             batch_size, max_epochs, patience, val_frac, seed,
                             device, return_extras=False,
                             cluster_ids=None, p_member=None,
                             cluster_lambda=0.0, cluster_huber_delta=0.1,
                             cluster_pack_K=8, cluster_pack_k=8,
                             eq_form='huber', cal_groups=None, modality_dropout=0.0,
                             binned=None, xp_encoder=None, lr_xp_encoder=1e-5, flow=None):
    """flow: None or FlowHead kwargs -> the last layer is a conditional flow: the V-weighted NLL of the
    standardised labels replaces the pinball loss (early stopping on the weighted val NLL), coevality reads the flow median.
    xp_encoder: None, or the Gaia SpectralViT an XPStore (xp_encoder_finetune) runs on raw XP: it is attached to the
    model (state_dict, train/eval, best-state restore, save) and trained in its own param group at lr_xp_encoder.
    binned: None (quantile head) or dict(group=(N,) int, infer_of_group=(G,) int, n_bins) -> bin head
    with logit adjustment (BinnedPrior, fix 3); predictions/extras then come from a BinnedAge model.
    eq_form: 'huber' (plain within-group Huber) or 'icc' (variance-
    normalised, collapse-immune; see cluster_equality_loss_icc).
    cal_groups: (N,) object array (e.g. primary label source) -> CQR is
    calibrated per group (cqr_adjust_grouped) and extras carry g_cal.

    Y: (N, K) log10-Gyr targets (NaN where absent); V: (N, K) weights
    (0 = absent/filtered); y_primary: (N,) tier-priority label for
    standardization, CQR calibration and test metrics. tr/cal/te index stars
    with finite y_primary. Stars whose V row is all-zero may still ride in tr
    ONLY via the equality constraint (cluster_ids >= 0)."""
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)

    Y = np.asarray(Y, dtype=np.float32)
    V = np.asarray(V, dtype=np.float32)
    yP = np.asarray(y_primary, dtype=float)
    has_lab = (V > 0).any(axis=1)

    y_mean = float(np.nanmean(yP[tr]))
    y_std = float(np.nanstd(yP[tr]) + 1e-6)
    bp = None
    if binned is not None:   # bins live in raw log age: identity standardization keeps every caller's *y_std+y_mean valid
        y_mean, y_std = 0.0, 1.0
        bp = BinnedPrior(Y, V, tr, np.asarray(binned['group']), np.asarray(binned['infer_of_group']),
                         n_bins=binned.get('n_bins', 48)).to(device)
        G_t = torch.as_tensor(np.asarray(binned['group']), dtype=torch.long, device=device)
        print(f"  [binned] {bp.edges.numel() - 1} bins {bp.edges[0]:.2f}..{bp.edges[-1]:.2f} log Gyr; "
              f"{int((bp.mass > 0).sum())}/{len(bp.mass)} prior groups with labels")
    Yz = np.where(V > 0, (Y - y_mean) / y_std, 0.0).astype(np.float32)

    perm = rng.permutation(len(tr))
    n_val = max(256, int(len(tr) * val_frac))
    val_idx = tr[perm[:n_val]]
    fit_idx = tr[perm[n_val:]]

    backbone = copy.deepcopy(module.latent_backbone)
    model = AgeTransformer(
        backbone, store.mods, module.config.d_shared, module.config.d_res,
        d_model=d_model, n_heads=n_heads, n_layers=n_layers, ffn=ffn,
        dropout=dropout, n_quantiles=len(QUANTILES) if bp is None else bp.edges.numel() - 1,
        freeze_backbone=freeze_backbone).to(device)
    assert flow is None or bp is None, 'flow and binned heads are exclusive'
    if flow is not None:
        model.head = FlowHead(d_model, **flow).to(device)
    if xp_encoder is not None:
        model.xp_encoder = xp_encoder.requires_grad_(True)
    head_params = [p for n, p in model.named_parameters()
                   if not n.startswith(("backbone.", "xp_encoder.")) and p.requires_grad]
    n_head_params = sum(p.numel() for p in head_params)
    print(f"  [multilabel] head d_model={d_model} n_layers={n_layers} "
          f"-> {n_head_params/1e6:.2f}M head params; K={Y.shape[1]} labels; "
          f"labelled train={int(has_lab[tr].sum()):,}/{len(tr):,}")
    groups = [{"params": head_params, "lr": lr_head, "weight_decay": weight_decay}]
    if not freeze_backbone:
        bb = [p for n, p in model.named_parameters()
              if n.startswith("backbone.") and p.requires_grad]
        groups.append({"params": bb, "lr": lr_backbone,
                       "weight_decay": weight_decay})
    if xp_encoder is not None:
        groups.append({"params": list(xp_encoder.parameters()), "lr": lr_xp_encoder, "weight_decay": weight_decay})
        print(f"  [xp-ft] XP encoder trainable: {sum(p.numel() for p in xp_encoder.parameters())/1e6:.2f}M params, lr={lr_xp_encoder:g}")
    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    loss_fn = _cqr_loss()

    Yz_t = torch.from_numpy(Yz).to(device)              # (N, K)
    Y_t = torch.from_numpy(Y).to(device)                # raw log age, bin targets
    V_t = torch.from_numpy(V).to(device)                # (N, K)

    SURVEY_MODS = ('lamost', 'apogee', 'galah')   # spectra only: Kepler is a light curve, a real age signal, never hidden

    def mdrop(mask):
        """Modality dropout: old labels are ~95% survey-spectrum stars, so the model learned
        'no spectrum => young'. Hide all LAMOST/APOGEE/GALAH tokens of a training star with prob p, only if it keeps another modality."""
        if modality_dropout <= 0:
            return mask
        alt = [mask[m].bool() for m in mask if m not in SURVEY_MODS]
        if not alt:
            return mask
        has_alt = torch.stack(alt).any(0)
        drop = (torch.rand(has_alt.shape, device=has_alt.device) < modality_dropout) & has_alt
        return {m: ((v.bool() & ~drop).to(v.dtype) if m in SURVEY_MODS else v) for m, v in mask.items()}

    def run_loss(b_idx, train=False):
        z, mask, aux = store.batch(b_idx)
        if train:
            mask = mdrop(mask)
        bt = torch.from_numpy(np.ascontiguousarray(b_idx)).to(device)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda",
                                dtype=torch.bfloat16):
            pred = (model if flow is None else model._cls_feature)(z, mask, aux).float()   # [B, n_q] / [B, n_bins] logits / [B, d] flow context
            if flow is not None:
                per = -(model.head.log_prob(pred, Yz_t[bt]) * V_t[bt]).sum(dim=-1)
            elif bp is not None:
                per = (bp.ce(pred, Y_t[bt], G_t[bt]) * V_t[bt]).sum(dim=-1)
            else:
                per = loss_fn(pred.unsqueeze(1), Yz_t[bt])  # [B, K, n_q]
                per = (per.sum(dim=-1) * V_t[bt]).sum(dim=-1)   # [B]
        vw = V_t[bt].sum(dim=-1)
        return per.sum() / vw.sum().clamp(min=1e-6), float(vw.sum())

    use_cluster = (cluster_lambda > 0.0 and cluster_ids is not None)
    if use_cluster:
        c_arr = np.asarray(cluster_ids, dtype=np.int64)
        pm_arr = (np.ones(len(c_arr), np.float32) if p_member is None
                  else np.asarray(p_member, dtype=np.float32))
        forbidden = np.zeros(len(c_arr), dtype=bool)
        forbidden[np.concatenate([val_idx, cal, te])] = True
        group_to_members = {}
        for gid in np.unique(c_arr[c_arr >= 0]):
            members = np.flatnonzero((c_arr == gid) & (~forbidden) & (pm_arr > 0))
            if len(members) >= 2:
                group_to_members[int(gid)] = members
        n_groups = len(group_to_members)
        n_pairs = sum(1 for v in group_to_members.values() if len(v) == 2)
        delta_norm = float(cluster_huber_delta) / max(y_std, 1e-6)
        c_t = torch.from_numpy(c_arr).to(device)
        pm_t = torch.from_numpy(pm_arr).to(device)
        print(f"  [cluster_constraint] lambda={cluster_lambda:.3g} form={eq_form} "
              f"{n_groups:,} groups ({n_pairs:,} pairs)")

    def run_loss_cluster(b_idx):
        z, mask, aux = store.batch(b_idx)
        mask = mdrop(mask)   # training-only path
        bt = torch.from_numpy(np.ascontiguousarray(b_idx)).to(device)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda",
                                dtype=torch.bfloat16):
            pred = (model if flow is None else model._cls_feature)(z, mask, aux).float()
            if flow is not None:
                per = -(model.head.log_prob(pred, Yz_t[bt]) * V_t[bt]).sum(dim=-1)
                med = model.head(pred)[:, 2]
            elif bp is not None:
                per = (bp.ce(pred, Y_t[bt], G_t[bt]) * V_t[bt]).sum(dim=-1)
                med = bp.expect(pred, G_t[bt])   # coevality on the reported (inference-prior) age
            else:
                per = loss_fn(pred.unsqueeze(1), Yz_t[bt])
                per = (per.sum(dim=-1) * V_t[bt]).sum(dim=-1)
                med = pred[:, 2]
        sup = per.sum() / V_t[bt].sum().clamp(min=1e-6)
        if eq_form == 'icc':
            eq = cluster_equality_loss_icc(med, c_t[bt], pm_t[bt],
                                           delta_norm)
        else:
            eq = cluster_equality_loss(med, c_t[bt], pm_t[bt], delta_norm)
        return sup + cluster_lambda * eq, eq.detach()

    best, best_state, bad = float("inf"), None, 0
    eq_sum, eq_steps = 0.0, 0
    n_fit = len(fit_idx)
    for ep in range(max_epochs):
        model.train()
        if use_cluster:
            batches = build_cluster_aware_batches(
                group_to_members, fit_idx, batch_size, rng,
                pack_K=cluster_pack_K, pack_k=cluster_pack_k)
            eq_sum, eq_steps = 0.0, 0
            for b_idx in batches:
                opt.zero_grad(set_to_none=True)
                loss, eq = run_loss_cluster(b_idx)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                eq_sum += float(eq.item()); eq_steps += 1
        else:
            order = rng.permutation(n_fit)
            for s in range(0, n_fit, batch_size):
                b = fit_idx[order[s:s + batch_size]]
                opt.zero_grad(set_to_none=True)
                loss, _ = run_loss(b, train=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            num, den = 0.0, 0.0
            for s in range(0, len(val_idx), 4096):
                l, wsum = run_loss(val_idx[s:s + 4096])
                num += float(l) * wsum; den += wsum
            vloss = num / max(den, 1e-6)
        if vloss < best - 1e-5:
            best, bad = vloss, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            bad += 1
        if ep % 5 == 0 or bad >= patience:
            eq_msg = (f"  eq_loss={eq_sum / max(eq_steps, 1):.4f}"
                      if use_cluster else "")
            print(f"    ep {ep:3d}  val_ml_{'pinball' if flow is None else 'nll'}={vloss:.4f}  best={best:.4f}"
                  f"  bad={bad}{eq_msg}", flush=True)
        if bad >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    if bp is not None:
        model = BinnedAge(model, bp, binned['group']).to(device)

    @torch.no_grad()
    def predict_q(idx):
        model.eval()
        out = []
        for s in range(0, len(idx), 4096):
            z, mask, aux = store.batch(idx[s:s + 4096])
            extra = (torch.as_tensor(idx[s:s + 4096], device=device),) if bp is not None else ()
            with torch.amp.autocast("cuda", enabled=device.type == "cuda",
                                    dtype=torch.bfloat16):
                out.append(model(z, mask, aux, *extra).float().cpu().numpy())
        q = np.concatenate(out, axis=0) * y_std + y_mean
        return np.sort(q, axis=1)

    q_cal = predict_q(cal)
    q_te = predict_q(te)
    g_cal = g_te = None
    if cal_groups is not None:
        g_all = np.asarray(cal_groups, dtype=object)
        g_cal, g_te = g_all[cal], g_all[te]
        q_cqr, cqr_groups = cqr_adjust_grouped(q_cal, yP[cal], g_cal, q_te, g_te)
        print(f"  [cqr] per-group calibration: {cqr_groups}")
    else:
        q_cqr = cqr_adjust(q_cal, yP[cal], q_te)
        cqr_groups = {}
    yp = q_te[:, 2].copy()
    info = {"best_val_pinball": best, "stopped_epoch": ep,
            "n_train_fit": int(n_fit), "n_head_params": int(n_head_params),
            "eq_form": eq_form, "cqr_groups": cqr_groups}
    if use_cluster:
        info.update({"cluster_lambda": float(cluster_lambda),
                     "n_cluster_groups": int(n_groups),
                     "n_wide_binary_pairs": int(n_pairs),
                     "final_eq_loss": float(eq_sum / max(eq_steps, 1))})
    if return_extras:
        extras = {"model": model, "y_mean": y_mean, "y_std": y_std,
                  "q_cal": q_cal, "y_cal": np.asarray(yP[cal], dtype=float).copy(),
                  "g_cal": (None if g_cal is None else np.asarray(g_cal, dtype=object))}
        return yp, q_cqr, info, extras
    return yp, q_cqr, info
