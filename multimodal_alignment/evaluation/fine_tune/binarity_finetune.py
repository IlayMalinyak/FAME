"""Binarity fine-tune — bigger head + UNFREEZE the shared bottleneck + a z_i gate
+ XGBoost comparison, on the clean-negative / gold-single design.

Why this exists
---------------
The frozen binarity probe (`binarity_physical_gold.py`) caps eclipsing at
ROC~0.708 and is *byte-identical* across two very different alignment encoders
(v11 0.708 vs astro_perceiver 0.707) — because both sit on the SAME frozen
per-modality encoders (cached z_i); the alignment stage only reshapes what sits
above z_i. Also that probe's transformer head is tiny (d_model=128, 2 layers,
ffn=256) AND its depth/ffn/heads args are dead (hardcoded in probes.py:_build),
so "bigger head" was never actually tried.

This script attacks all three at once, mirroring the age fine-tune
(`age_transformer.py`) but for binary classification with the gold-single eval:

  ARMS (per physical class, eclipsing the focus; sb2/astrometric/wide for
  no-regression):
    * ``zi_xgb``      — XGBoost on FLAT raw z_i (the per-modality encoder
                        outputs, no bottleneck). THE GATE (trees).
    * ``zi_tx``       — transformer on raw z_i tokens. THE GATE (NN).
        z_i gate = the UPPER BOUND of anything that only reads z_i (frozen
        probe, unfrozen bottleneck, XGB all read z_i). If the gate ~ 0.71 the
        eclipse signal is simply NOT in z_i and nothing here can fix it (only
        the LC encoder could — and we are NOT unfreezing modality encoders). If
        the gate >> 0.71 the frozen alignment was discarding recoverable signal
        and unfreezing the bottleneck is the lever.
    * ``frozen_xgb``  — XGBoost on the frozen DualStreamBackbone features
                        (shared_mean + residual) — the XGB analogue of the
                        frozen transformer probe.
    * ``frozen_tx``   — transformer head on the FROZEN bottleneck output
                        (capacity-swept). "Is a bigger head enough?"
    * ``unfrozen_tx`` — transformer head + the DualStreamBackbone trained
                        END-TO-END (capacity-swept). The only thing we unfreeze
                        is the shared bottleneck (per-modality encoders stay
                        frozen — their outputs are the cached z_i). The age win.

  All NN arms use BCE; UQ = isotonic calibration + split-conformal sets, the
  same protocol + the same summary-row schema as binarity_physical_gold (so
  binarity_overview.py works on the output unchanged).

    python -m multimodal_alignment.evaluation.fine_tune.binarity_finetune \
        --run-dir multimodal_alignment/logs/align_astro_perceiver_total \
        --raw-cache .../binarity_raw_tokens.npz \
        --arms zi_xgb,zi_tx,frozen_xgb,frozen_tx,unfrozen_tx \
        --capacity-sweep --gaia-aux --kinematics-aux
"""
from __future__ import annotations

import argparse
import json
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
from multimodal_alignment.evaluation.fine_tune.datasets import (
    atomic_savez,
    load_binarity_merged, load_gaia_aux, load_kinematics_aux,
)
from multimodal_alignment.evaluation.fine_tune.probes import (
    classification_scores, bootstrap_ci, calibrate_probabilities,
    conformal_binary_sets, conformal_evaluate, _bin_calibration,
)
from multimodal_alignment.evaluation.fine_tune.binarity_physical_gold import (
    _load_confident_single_ids, _load_gold_single_ids, PHYS_CLASSES,
    DEFAULT_CONFORMAL_ALPHAS, GOLD_NSS,
)
from multimodal_alignment.evaluation.fine_tune.age_transformer import (
    AgeTransformer, RawStore, CAPACITY_SWEEP, SWEEP_N_HEADS,
)

# 🚨 `zi_tx` CHANGED MEANING ON 2026-08-10: it now carries the aux token (see
# ZiTransformer). `zi_tx_noaux` is the pre-2026-08-10 arm, kept so the published
# rows can be reproduced and so the aux effect is measurable rather than assumed.
# Every binarity `zi_tx` row written BEFORE that date is the no-aux variant.
ALL_ARMS = ["zi_xgb", "zi_tx", "zi_tx_noaux", "frozen_xgb", "frozen_tx",
            "unfrozen_tx"]

# Modality used to MATCH the train-negative (confident_single) availability to the
# GOLD test-neg distribution per channel — the gold singles come from the Kepler
# nss table, so they are ~99% kepler_lc while raw confident_single is only ~6%
# kepler_lc. Any feature encoding "has kepler_lc" then means "binary" in training
# and INVERTS on gold (ROC < 0.5). We must gate train-negs to the gold-dominant
# modality specifically (kepler_lc), NOT the LC union — union-gating still leaves
# train-neg kepler_lc at 8% vs gold 99% (verified). gaia is present for ~all stars
# so its gate is a near no-op (astrometric/wide were never leak-collapsed).
CHANNEL_PRIMARY_MODS = {
    "eclipsing":   ["kepler_lc"],
    "sb1":         ["apogee", "galah", "lamost"],
    "sb2":         ["apogee", "galah", "lamost"],
    "astrometric": ["gaia"],
    "wide":        ["gaia"],
}

# POSITIVE gating: some positives are only model-detectable through a modality we
# actually encode. The all-sky Gaia channels add binaries whose signal lives in a
# modality our encoders DON'T see (our `gaia` modality is XP spectra → Teff, NOT
# epoch photometry or RVS). A Gaia *photometric* EB is only usable if the star also
# has a Kepler/TESS LC; a Gaia/APOGEE SB1 RV binary needs a high-res spectrum. Drop
# positives lacking any required modality so we don't train on undetectable labels.
CHANNEL_POS_MODS = {
    "eclipsing": ["kepler_lc", "tess_lc"],
    "sb1":       ["apogee", "galah", "lamost"],
}


# --------------------------------------------------------------------------- #
# 1. raw per-modality z_i extraction restricted to the binarity star set
#    (positives ∪ confident_single ∪ gold). Cached once; serves every arm.
# --------------------------------------------------------------------------- #
@torch.no_grad()
def extract_raw_binarity(run_dir: Path, checkpoint: str, cache: Path,
                         needed_kids: set[int], batch_size: int, num_workers: int,
                         fallback_root):
    if cache.exists():
        print(f"[raw] cache hit: {cache}")
        return np.load(cache, allow_pickle=True)
    cfg = json.load(open(run_dir / "config.json"))
    dataset = MultimodalRecordDataset(
        cache_root=cfg["cache_root"], master_path=cfg["master_path"],
        anchor=cfg.get("anchor", "gaia_source_id"), mode="aligned",
        modalities=cfg.get("modalities"), cache_dirs=cfg.get("cache_dirs"),
        aux_enabled=bool(cfg.get("aux_enabled", False)),
        aux_stats_path=cfg.get("aux_stats_path"), fallback_root=fallback_root,
    )
    all_kids = np.array(dataset.kids, dtype=np.int64)
    kid_to_pos = {int(k): i for i, k in enumerate(all_kids)}
    idx = sorted(kid_to_pos[k] for k in needed_kids if k in kid_to_pos)
    print(f"[raw] extracting z_i for {len(idx):,} binarity stars (of {len(all_kids):,})")

    loader = DataLoader(Subset(dataset, idx), batch_size=batch_size, shuffle=False,
                        collate_fn=collate_records, num_workers=num_workers,
                        pin_memory=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(str(run_dir / checkpoint), map_location="cpu", weights_only=False)
    module = _build_module_from_checkpoint(ckpt, dataset.modality_dims, device)
    module.eval()
    mod_dims = module.config.modality_dims
    mods = [m for m in MODALITY_NAMES if m in mod_dims]

    z_buf = {m: [] for m in mods}; mask_buf = {m: [] for m in mods}
    aux_buf, star_ids = [], []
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
    print(f"[raw] extracted {len(star_ids):,} stars in {time.time()-t0:.1f}s; mods={mods}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    atomic_savez(cache, **out)
    print(f"[raw] cached -> {cache}")
    return np.load(cache, allow_pickle=True)


# --------------------------------------------------------------------------- #
# 2. flat-feature builders (for the XGB arms) + aux append
# --------------------------------------------------------------------------- #
def zi_flat(store: RawStore, aux_extra: np.ndarray | None):
    """Flatten raw z_i (masked) + aux into [N, D]. NB: deliberately NO per-modality
    presence bit — confident_single (train neg) and gold (test neg) have wildly
    different modality availability (kepler_lc 6% vs 99%), so any explicit presence
    feature is an anti-correlated shortcut that collapses the gold-single ROC."""
    cols = []
    for m in store.mods:
        mm = store.mask[m].float().numpy()[:, None]
        cols.append(store.z[m].float().numpy() * mm)
    cols.append(store.aux.float().numpy())
    if aux_extra is not None:
        cols.append(aux_extra)
    return np.concatenate(cols, axis=1).astype(np.float32)


@torch.no_grad()
def frozen_flat(store: RawStore, module, device, aux_extra, batch=8192):
    """Frozen DualStreamBackbone features (shared_mean + residual + presence +
    aux) — the same representation the frozen transformer head consumes."""
    bb = module.latent_backbone.eval()
    mods = store.mods; N = len(store.star_ids); feats = []
    for s in range(0, N, batch):
        idx = np.arange(s, min(s + batch, N))
        z, mask, aux = store.batch(idx)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16):
            sh, rd = bb(z, mask, aux)
        mstack = torch.stack([mask[m].float() for m in mods], dim=1)        # [b,M]
        denom = mstack.sum(1, keepdim=True).clamp(min=1.0)
        shared_mean = torch.stack([sh[m].float() for m in mods], dim=1)     # [b,M,ds]
        shared_mean = (shared_mean * mstack[:, :, None]).sum(1) / denom     # [b,ds]
        res = torch.cat([rd[m].float() * mask[m].float()[:, None] for m in mods], dim=1)
        # NB: mstack (presence bits) used ONLY for the shared_mean denominator,
        # NOT appended as features — see zi_flat (availability is a gold-single leak).
        feats.append(torch.cat([shared_mean, res, aux.float()], dim=1).cpu().numpy())
    X = np.concatenate(feats, 0).astype(np.float32)
    if aux_extra is not None:
        X = np.concatenate([X, aux_extra], axis=1).astype(np.float32)
    return X


# --------------------------------------------------------------------------- #
# 3. models — bottleneck (reuse AgeTransformer as a 1-logit head) and z_i tx
# --------------------------------------------------------------------------- #
class ZiTransformer(nn.Module):
    """Transformer directly over raw per-modality z_i tokens (NO bottleneck) —
    the NN z_i gate. Each modality's z_i (dim mod_dims[m]) is projected to
    d_model; absent modalities are padded out of attention.

    ``aux_dim`` — 🚨 THE AUX TOKEN, AND WHY IT IS NOT OPTIONAL IN PRACTICE.
    Every OTHER arm in this file sees the encoder's baked-in 13-d aux: ``zi_flat``
    concatenates ``store.aux`` for ``zi_xgb``, ``frozen_flat`` carries it for
    ``frozen_xgb``, and the ``DualStreamBackbone`` consumes it for
    ``frozen_tx``/``unfrozen_tx``. Built with ``aux_dim=None`` this class alone
    DROPS it — ``forward`` used ``aux`` only for the batch size — so a ``zi_tx``
    row was competing without the side-channel its comparison partners had. On
    binarity that is the worst possible thing to withhold: RUWE and parallax are
    2 of the 8 gaia_aux columns, and the astrometric/sb1/wide channels are
    astrometry-driven. The handicap and any "the alignment is neutral" reading
    push the SAME way, so the two cannot be separated from a no-aux run.
    `age_transformer.ZiTransformer` has always had this token, for exactly this
    reason; this class was written without it.

    Pass ``aux_dim`` to get the token (always present, never padded — aux is
    observed for every star). ``aux_dim=None`` reproduces the pre-2026-08-10
    behaviour BIT-IDENTICALLY: no ``aux_proj`` is constructed, so the parameter
    creation order — and therefore every ``torch.manual_seed`` draw after it — is
    unchanged. That is what the ``zi_tx_noaux`` arm re-runs.
    """

    def __init__(self, mod_dims: dict, d_model=256, n_heads=8, n_layers=2,
                 ffn=1024, dropout=0.1, aux_dim: int | None = None):
        super().__init__()
        self.mods = list(mod_dims.keys())
        self.projs = nn.ModuleDict({m: nn.Linear(mod_dims[m], d_model) for m in self.mods})
        self.aux_dim = aux_dim
        n_slots = len(self.mods) + (1 if aux_dim else 0)
        self.aux_proj = nn.Linear(int(aux_dim), d_model) if aux_dim else None
        self.slot_emb = nn.Parameter(torch.randn(n_slots, d_model) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads,
            dim_feedforward=ffn, dropout=dropout, activation="gelu",
            batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    @property
    def n_in_proj_params(self) -> int:
        """Input-projection cost, reported separately: per-modality Linears make
        this arm NOT parameter-matched to frozen_tx's shared projection."""
        return (sum(p.numel() for p in self.projs.parameters())
                + (sum(p.numel() for p in self.aux_proj.parameters())
                   if self.aux_proj is not None else 0))

    def forward(self, z_dict, mask_dict, aux):
        B = aux.shape[0]
        toks, pads = [], []
        for j, m in enumerate(self.mods):
            toks.append(self.projs[m](z_dict[m]) + self.slot_emb[j])
            pads.append(~mask_dict[m])
        if self.aux_proj is not None:
            # aux is observed for every star, so its token is never padded --
            # same convention as age_transformer.ZiTransformer.
            toks.append(self.aux_proj(aux) + self.slot_emb[len(self.mods)])
            pads.append(torch.zeros(B, dtype=torch.bool, device=aux.device))
        x = torch.stack(toks, dim=1)
        cls = self.cls.expand(B, -1).unsqueeze(1)
        x = torch.cat([cls, x], dim=1)
        pad = torch.stack(pads, dim=1)
        kpm = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), pad], dim=1)
        z = self.encoder(x, src_key_padding_mask=kpm)
        return self.head(self.norm(z[:, 0]))      # [B,1] logit


# --------------------------------------------------------------------------- #
# 4. trainers
# --------------------------------------------------------------------------- #
def _carve(rng, idx, frac, min_n):
    perm = rng.permutation(len(idx)); n = max(min_n, int(round(len(idx) * frac)))
    return idx[perm[n:]], idx[perm[:n]]    # (fit, held)


def train_tx_cls(make_model, store, module, y, fit, cal, te, *, freeze_backbone,
                 lr_head, lr_backbone, weight_decay, batch_size, max_epochs,
                 patience, seed, device, is_bottleneck):
    """Generic BCE trainer for a model with forward(z,mask,aux)->[B,1] logit.
    Early-stops on val ROC-AUC; predicts probabilities on cal+te."""
    from sklearn.metrics import roc_auc_score
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    tr_fit, tr_val = _carve(rng, fit, 0.1, 256)
    yt = torch.from_numpy(y.astype(np.float32)).to(device)
    n_pos = float((y[tr_fit] == 1).sum()); n_neg = float((y[tr_fit] == 0).sum())
    pos_weight = torch.tensor([max(n_neg / max(n_pos, 1.0), 1.0)], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model = make_model().to(device)
    head_params = [p for n, p in model.named_parameters()
                   if not n.startswith("backbone.") and p.requires_grad]
    groups = [{"params": head_params, "lr": lr_head, "weight_decay": weight_decay}]
    if is_bottleneck and not freeze_backbone:
        bb = [p for n, p in model.named_parameters()
              if n.startswith("backbone.") and p.requires_grad]
        groups.append({"params": bb, "lr": lr_backbone, "weight_decay": weight_decay})
    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)

    def logits(idx):
        z, mask, aux = store.batch(idx)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16):
            return model(z, mask, aux).float().squeeze(-1)

    best, best_state, bad = -1.0, None, 0
    for ep in range(max_epochs):
        model.train()
        order = rng.permutation(len(tr_fit))
        for s in range(0, len(tr_fit), batch_size):
            sl = tr_fit[order[s:s + batch_size]]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(logits(sl), yt[torch.from_numpy(np.ascontiguousarray(sl)).to(device)])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            pv = []
            for s in range(0, len(tr_val), 4096):
                pv.append(torch.sigmoid(logits(tr_val[s:s + 4096])).cpu().numpy())
        pv = np.concatenate(pv); yv = y[tr_val]
        auc = roc_auc_score(yv, pv) if len(np.unique(yv)) > 1 else 0.5
        if auc > best + 1e-5:
            best, bad = auc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if ep % 5 == 0 or bad >= patience:
            print(f"      ep {ep:3d}  val_auc={auc:.4f}  best={best:.4f}  bad={bad}")
        if bad >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)

    @torch.no_grad()
    def predict(idx):
        model.eval(); out = []
        for s in range(0, len(idx), 4096):
            out.append(torch.sigmoid(logits(idx[s:s + 4096])).cpu().numpy())
        return np.concatenate(out)
    return predict(cal), predict(te), {"stopped_epoch": ep, "best_val_auc": float(best)}


def fit_xgb_cls(X, y, fit, cal, te, *, max_depth, n_estimators, learning_rate,
                early_stopping_rounds, seed, device, return_model=False,
                sample_weight=None):
    """``sample_weight`` (optional): full-length array aligned with X rows. When
    given it is assumed to already encode any class balancing, so
    scale_pos_weight is neutralized."""
    import xgboost as xgb
    rng = np.random.RandomState(seed)
    tr_fit, tr_val = _carve(rng, fit, 0.1, 128)
    n_pos = float((y[tr_fit] == 1).sum()); n_neg = float((y[tr_fit] == 0).sum())
    spw = 1.0 if sample_weight is not None else max(n_neg / max(n_pos, 1.0), 1.0)
    common = dict(objective="binary:logistic", eval_metric="auc",
                  n_estimators=n_estimators, max_depth=max_depth,
                  learning_rate=learning_rate, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=5.0, reg_lambda=1.0, tree_method="hist",
                  scale_pos_weight=spw,
                  early_stopping_rounds=early_stopping_rounds, random_state=seed)
    fit_kw = dict(eval_set=[(X[tr_val], y[tr_val])], verbose=False)
    if sample_weight is not None:
        fit_kw["sample_weight"] = sample_weight[tr_fit]
        fit_kw["sample_weight_eval_set"] = [sample_weight[tr_val]]
    try:
        if device.type != "cuda":
            raise RuntimeError("no cuda")
        model = xgb.XGBClassifier(device="cuda", **common)
        model.fit(X[tr_fit], y[tr_fit], **fit_kw)
    except Exception as e:
        print(f"  [xgb] GPU fit failed ({type(e).__name__}: {str(e)[:70]}); CPU fallback")
        model = xgb.XGBClassifier(device="cpu", n_jobs=16, **common)
        model.fit(X[tr_fit], y[tr_fit], **fit_kw)
    best_it = int(getattr(model, "best_iteration", n_estimators) or n_estimators) + 1
    p = lambda idx: model.predict_proba(X[idx])[:, 1]
    if return_model:
        return p(cal), p(te), {"n_estimators_best": best_it, "max_depth": max_depth}, model
    return p(cal), p(te), {"n_estimators_best": best_it, "max_depth": max_depth}


# --------------------------------------------------------------------------- #
# 5. score + pack a row (same schema as binarity_physical_gold)
# --------------------------------------------------------------------------- #
DUMP_ARMS = ("zi_xgb", "frozen_xgb")  # arms whose per-star predictions we dump


def _join_phys(df: pd.DataFrame, master_path) -> pd.DataFrame:
    """Best-effort join of standard stellar parameters (Teff, logg, [Fe/H],
    RUWE, mags, parallax, bp_rp) from the master table by ``gaia_source_id``.
    Same column set as the age dump so the dashboard needs no special-casing."""
    phys_cols = ["teff", "logg", "feh", "ruwe", "teff_gspphot", "logg_gspphot",
                 "mh_gspphot", "phot_g_mean_mag", "phot_bp_mean_mag",
                 "phot_rp_mean_mag", "parallax"]
    try:
        import pyarrow.parquet as pq
        avail = set(pq.ParquetFile(master_path).schema.names)
        cols = [c for c in phys_cols if c in avail]
        m = (pd.read_parquet(master_path, columns=["gaia_source_id"] + cols)
             .drop_duplicates("gaia_source_id").set_index("gaia_source_id"))
        join = m.reindex(df["gaia_source_id"].values).reset_index(drop=True)
        if {"phot_bp_mean_mag", "phot_rp_mean_mag"}.issubset(join.columns):
            join["bp_rp"] = join["phot_bp_mean_mag"] - join["phot_rp_mean_mag"]
        df = pd.concat([df, join], axis=1)
    except Exception as exc:  # noqa: BLE001 - join is best-effort
        print(f"  [dump] master-table join skipped: {exc}")
    return df


def score_row(label, arm, space, p_cal, ycal, p_te, yte, n_pos, n_neg,
              info, conformal_alphas, preds_dir,
              te=None, star_ids=None, pred_rows=None, dump=False):
    from sklearn.metrics import roc_auc_score
    m = classification_scores(yte, p_te)
    lo, hi = bootstrap_ci(
        lambda yt, yp: roc_auc_score(yt, yp) if len(np.unique(yt)) > 1 else float("nan"),
        yte, p_te)
    m["roc_auc_ci_lo"], m["roc_auc_ci_hi"] = lo, hi
    p_te_cal = calibrate_probabilities(p_cal, ycal, p_te)
    p_cal_cal = calibrate_probabilities(p_cal, ycal, p_cal)
    rel_raw = _bin_calibration(yte, p_te); rel_cal = _bin_calibration(yte, p_te_cal)
    row = {"label": label, "arm": arm, "kind": "classification",
           "source": "binarity_gold", "space": space, "probe": arm,
           "split_mode": "gold", "n_test": int(len(yte)),
           "n_pos": int(n_pos), "n_neg": int(n_neg), **m,
           "ece_raw": rel_raw["ece"], "ece_cal": rel_cal["ece"],
           "brier_raw": float(np.mean((p_te - yte) ** 2)),
           "brier_cal": float(np.mean((p_te_cal - yte) ** 2)), **info}
    for a in conformal_alphas:
        conf = conformal_binary_sets(p_cal_cal, ycal, p_te_cal, alpha=a)
        ev = conformal_evaluate(conf, yte); tc = f"conformal_a{a:.2f}"
        row[f"{tc}_coverage"] = ev["empirical_coverage"]; row[f"{tc}_tau"] = ev["tau"]
        row[f"{tc}_frac_singleton"] = ev["frac_singleton"]
        row[f"{tc}_frac_both"] = ev["frac_both"]; row[f"{tc}_frac_empty"] = ev["frac_empty"]
    np.savez_compressed(preds_dir / f"{label}__{arm}__gold__uq.npz",
                        p_raw=p_te, p_cal=p_te_cal, y_true=yte)
    # per-star dashboard-ready prediction rows (xgb arms only; phys join later).
    # uni_* are the per-modality unimodal/matched-channel XGB arms (binarity_unified).
    if dump and pred_rows is not None and (arm in DUMP_ARMS or arm.startswith("uni_")) \
            and te is not None and star_ids is not None:
        sid = np.asarray(star_ids)[te].astype(np.int64)
        yte_i = np.asarray(yte).astype(int)
        for i in range(len(te)):
            pred_rows.append({
                "gaia_source_id": int(sid[i]),
                "channel": label,
                "arm": arm,
                "split": "test",
                "target_binary": int(yte_i[i]),
                "class_label": "binary" if yte_i[i] == 1 else "single",
                "pred_pbinary": float(p_te_cal[i]),
                "pred_pbinary_raw": float(p_te[i]),
            })
    return row


# --------------------------------------------------------------------------- #
# 5b. run every requested arm on one (fit, cal, te) split — shared by the
#     phys-class task and the nss hard binary/single task.
# --------------------------------------------------------------------------- #
def run_arms(label, store, module, X_zi, X_fr, y, fit, cal, te, yte, ycal, *,
             arms, tx_caps, mod_dims_t, args, conformal_alphas, preds_dir,
             all_rows, device, star_ids=None, pred_rows=None, dump=False):
    import copy
    n_pos = int((yte == 1).sum()); n_neg = int((yte == 0).sum())

    def add(arm, space, p_cal, p_te, info):
        r = score_row(label, arm, space, p_cal, ycal, p_te, yte, n_pos, n_neg,
                      info, conformal_alphas, preds_dir,
                      te=te, star_ids=star_ids, pred_rows=pred_rows, dump=dump)
        all_rows.append(r)
        print(f"  [{arm:18}] ROC={r['roc_auc']:.3f} PR={r['pr_auc']:.3f} "
              f"prec={r['precision']:.3f} rec={r['recall']:.3f} ECE={r['ece_raw']:.3f}")

    if "zi_xgb" in arms and X_zi is not None:
        pc, pt, info = fit_xgb_cls(X_zi, y, fit, cal, te, max_depth=args.xgb_depth,
            n_estimators=args.xgb_n_estimators, learning_rate=args.xgb_lr,
            early_stopping_rounds=50, seed=args.seed, device=device)
        add("zi_xgb", "z_i", pc, pt, info)
    if "frozen_xgb" in arms and X_fr is not None:
        pc, pt, info = fit_xgb_cls(X_fr, y, fit, cal, te, max_depth=args.xgb_depth,
            n_estimators=args.xgb_n_estimators, learning_rate=args.xgb_lr,
            early_stopping_rounds=50, seed=args.seed, device=device)
        add("frozen_xgb", "mean_full", pc, pt, info)
    # Mirrors binarity_unified.run_arms_unified deliberately: `zi_tx` must not
    # mean "with aux" in one entry point and "without" in the other.
    for _arm, _aux_dim in (("zi_tx", int(store.aux.shape[1])),
                           ("zi_tx_noaux", None)):
        if _arm not in arms:
            continue
        mk = (lambda ad=_aux_dim: ZiTransformer(mod_dims_t, d_model=args.d_model,
            n_heads=SWEEP_N_HEADS, n_layers=args.n_layers, ffn=args.ffn,
            dropout=args.dropout, aux_dim=ad))
        pc, pt, info = train_tx_cls(mk, store, module, y, fit, cal, te,
            freeze_backbone=True, lr_head=args.lr_head, lr_backbone=args.lr_backbone,
            weight_decay=args.weight_decay, batch_size=args.batch_size,
            max_epochs=args.max_epochs, patience=args.patience, seed=args.seed,
            device=device, is_bottleneck=False)
        _probe = mk()
        info = dict(info, d_model=args.d_model, n_layers=args.n_layers,
                    ffn=args.ffn, zi_aux=bool(_aux_dim),
                    n_in_proj_params=_probe.n_in_proj_params)
        del _probe
        add(_arm, "z_i", pc, pt, info)
    for cap in tx_caps:
        pm_tag = f"{cap['d_model']}d{cap['n_layers']}L"
        for arm, frz in [("frozen_tx", True), ("unfrozen_tx", False)]:
            if arm not in arms:
                continue
            def mk(cap=cap, frz=frz):
                bb = copy.deepcopy(module.latent_backbone)
                return AgeTransformer(bb, store.mods, module.config.d_shared,
                    module.config.d_res, d_model=cap["d_model"], n_heads=cap["n_heads"],
                    n_layers=cap["n_layers"], ffn=cap["ffn"], dropout=args.dropout,
                    n_quantiles=1, freeze_backbone=frz)
            pc, pt, info = train_tx_cls(mk, store, module, y, fit, cal, te,
                freeze_backbone=frz, lr_head=args.lr_head, lr_backbone=args.lr_backbone,
                weight_decay=args.weight_decay, batch_size=args.batch_size,
                max_epochs=args.max_epochs, patience=args.patience, seed=args.seed,
                device=device, is_bottleneck=True)
            info["d_model"] = cap["d_model"]; info["n_layers"] = cap["n_layers"]
            add(f"{arm}_{pm_tag}" if len(tx_caps) > 1 else arm, "mean_full", pc, pt, info)


# --------------------------------------------------------------------------- #
# 5c. nss hard binary/single task — a SELF-CONTAINED supervised label (both
#     classes from nss_dataset.csv via GaiaDR3), so it uses a standard stratified
#     split, NOT the confident-single / gold-negative design. Transform (user
#     spec): drop binarity_class==3, fold 4->3, hard = (class>0).
# --------------------------------------------------------------------------- #
def load_nss_hard() -> dict:
    g = pd.read_csv(GOLD_NSS, low_memory=False)
    g = g[g["binarity_class"].notna()].copy()
    g["binarity_class"] = g["binarity_class"].astype(int)
    g = g[g["binarity_class"] != 3]
    g.loc[g["binarity_class"] == 4, "binarity_class"] = 3
    g["hard"] = (g["binarity_class"] > 0).astype(int)
    gid = pd.to_numeric(g["GaiaDR3"], errors="coerce")
    ok = gid.notna()
    return dict(zip(gid[ok].astype("int64"), g.loc[ok, "hard"].astype(int)))


# --------------------------------------------------------------------------- #
# 5d. multi-label per-star dump — score a SHARED population through EVERY type
#     model so each star gets a per-type prediction + conformal set + a general
#     "binary = >=1 type positive". A single GLOBAL fit/cal/test split (a test
#     star is held out of every channel's train set) keeps the per-type columns
#     leakage-free and mutually comparable; the per-channel loop in main() uses
#     independent splits and is kept only for the headline ROC table.
# --------------------------------------------------------------------------- #
def _conf_set_labels(conf: dict) -> np.ndarray:
    """Per-star conformal-set label: '{1}' (confident binary), '{0}' (confident
    single), 'both' (uncertain), 'empty' (out-of-distribution)."""
    c0 = np.asarray(conf["contains_0"], bool); c1 = np.asarray(conf["contains_1"], bool)
    out = np.where(c0 & c1, "both",
          np.where(c1, "{1}", np.where(c0, "{0}", "empty")))
    return out.astype(object)


def dump_multilabel(*, arms, channels, store, module, X_zi, X_fr, pos_ids,
                    sid_to_row, star_ids, gold_rows, cs_pool, present,
                    conformal_alphas, args, device, out_dir, master_path):
    """One wide row per star in (held-out phys-positives U gold singles), each
    star scored by every phys-type model: per-type calibrated prob + raw prob +
    conformal set, then a general binary = OR over types (conformal-OR call +
    noisy-OR prob). Emits ``binarity_multilabel_<arm>.csv`` for each XGB arm."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.RandomState(args.seed)

    # per-channel gated positive membership (same gating as the per-channel loop)
    posmemb = {}
    for cl in channels:
        pr = np.array([sid_to_row[s] for s in pos_ids.get(cl, set()) if s in sid_to_row],
                      dtype=np.int64)
        posmods = [m for m in CHANNEL_POS_MODS.get(cl, []) if m in present]
        if posmods:
            hasm = np.zeros(len(star_ids), bool)
            for m in posmods:
                hasm |= present[m]
            pr = pr[hasm[pr]]
        posmemb[cl] = set(pr.tolist())
    chans = [cl for cl in channels if len(posmemb[cl]) >= 50]
    if not chans:
        print("[multilabel] no channel has >=50 gated positives; skip"); return
    if len(gold_rows) < 20:
        print(f"[multilabel] only {len(gold_rows)} gold singles (<20); skip"); return

    # GLOBAL positive split — a star's split is fixed across ALL channels, so a
    # test star never leaks into any channel's train set.
    pos_union = np.array(sorted(set().union(*[posmemb[cl] for cl in chans])), dtype=np.int64)
    perm = rng.permutation(len(pos_union))
    n_te = max(1, int(round(len(pos_union) * args.test_fraction)))
    test_pos = pos_union[perm[:n_te]]; train_pos = pos_union[perm[n_te:]]
    train_pos_set = set(train_pos.tolist())
    gold_set = set(gold_rows.tolist())
    # de-dup: a gold single that is ALSO a phys-positive stays a single row (its
    # is_gold_single flag wins); the per-type ROC excludes it from BOTH sides.
    seen = set(); _rows = []
    for r in (*test_pos.tolist(), *gold_rows.tolist()):
        if r not in seen:
            seen.add(r); _rows.append(r)
    test_rows = np.array(_rows, dtype=np.int64)                 # shared eval pop
    is_gold = np.array([r in gold_set for r in test_rows], bool)
    print(f"[multilabel] channels={chans}\n[multilabel] pos_union={len(pos_union):,} "
          f"(train {len(train_pos):,} / test {len(test_pos):,}) + gold {len(gold_rows):,} "
          f"-> shared test N={len(test_rows):,}")

    for arm, X in [("zi_xgb", X_zi), ("frozen_xgb", X_fr)]:
        if arm not in arms or X is None:
            continue
        cols = {}                                               # cl -> per-star dict
        for cl in chans:
            memb = posmemb[cl]
            tr_pos = np.array(sorted(train_pos_set & memb), dtype=np.int64)
            if len(tr_pos) < 20:
                print(f"  [multilabel:{arm}] skip {cl}: train_pos={len(tr_pos)}"); continue
            prim = [m for m in CHANNEL_PRIMARY_MODS.get(cl, []) if m in present]
            if prim:
                has = np.zeros(len(star_ids), bool)
                for m in prim:
                    has |= present[m]
                cs_cl = cs_pool[has[cs_pool]]
            else:
                cs_cl = cs_pool
            n_tr_neg = min(len(cs_cl), args.neg_ratio * len(tr_pos), args.max_train_neg)
            tr_neg = cs_cl[rng.permutation(len(cs_cl))[:n_tr_neg]]
            tr_idx = np.concatenate([tr_pos, tr_neg])
            y = np.zeros(len(star_ids), dtype=np.float32)
            y[list(memb)] = 1.0                                 # label every memb row
            cperm = rng.permutation(len(tr_idx))
            n_cal = max(50, int(round(len(tr_idx) * args.cal_fraction)))
            cal = tr_idx[cperm[:n_cal]]; fit = tr_idx[cperm[n_cal:]]
            ycal = y[cal].astype(np.int32)
            p_cal_raw, p_te_raw, _ = fit_xgb_cls(
                X, y, fit, cal, test_rows, max_depth=args.xgb_depth,
                n_estimators=args.xgb_n_estimators, learning_rate=args.xgb_lr,
                early_stopping_rounds=50, seed=args.seed, device=device)
            p_te_cal = calibrate_probabilities(p_cal_raw, ycal, p_te_raw)
            p_cal_cal = calibrate_probabilities(p_cal_raw, ycal, p_cal_raw)
            conf = {a: conformal_binary_sets(p_cal_cal, ycal, p_te_cal, alpha=a)
                    for a in conformal_alphas}
            gt = np.array([1 if r in memb else 0 for r in test_rows], dtype=int)
            cols[cl] = dict(p_cal=p_te_cal, p_raw=p_te_raw, conf=conf, gt=gt,
                            n_tr_pos=len(tr_pos), n_tr_neg=len(tr_neg))
            # HEADLINE per-type metric = pos (non-gold) vs GOLD singles only. Other
            # types' binaries are NOT singles, so they must NOT be negatives (using
            # them collapses every type's ROC toward chance — the gold-single design
            # exists precisely to avoid contaminated negatives).
            ev = (gt == 1) & ~is_gold                           # clean positives
            en = is_gold & (gt == 0)                            # clean gold negatives
            sel = ev | en; yv = gt[sel]
            try:
                auc = roc_auc_score(yv, p_te_cal[sel]) if len(np.unique(yv)) > 1 else float("nan")
            except Exception:  # noqa: BLE001
                auc = float("nan")
            print(f"  [multilabel:{arm}] {cl:12s} tr_pos={len(tr_pos):5d} "
                  f"tr_neg={len(tr_neg):6d} pos={int(ev.sum()):5d} gold_neg={int(en.sum()):5d} "
                  f"ROC(vs gold)={auc:.3f}")
        kept = [cl for cl in chans if cl in cols]
        if not kept:
            print(f"  [multilabel:{arm}] no channel trained; skip arm"); continue

        N = len(test_rows)
        out = {"gaia_source_id": np.asarray(star_ids)[test_rows].astype(np.int64),
               "arm": arm, "split": "test", "is_gold_single": is_gold.astype(int)}
        for cl in kept:
            c = cols[cl]
            out[f"gt_{cl}"] = c["gt"]
            out[f"p_{cl}"] = c["p_cal"]
            out[f"p_{cl}_raw"] = c["p_raw"]
            for a in conformal_alphas:
                out[f"set_{cl}_a{a:.2f}"] = _conf_set_labels(c["conf"][a])
        # ---- general binary = >=1 type positive --------------------------------
        gt_mat = np.stack([cols[cl]["gt"] for cl in kept], axis=1)
        out["gt_binary"] = gt_mat.max(axis=1).astype(int)
        out["gt_types"] = [",".join(cl for cl in kept if cols[cl]["gt"][i] == 1)
                           for i in range(N)]
        p_mat = np.clip(np.stack([cols[cl]["p_cal"] for cl in kept], axis=1), 0.0, 1.0)
        out["p_binary_noisyor"] = 1.0 - np.prod(1.0 - p_mat, axis=1)   # >=1 positive
        out["p_binary_max"] = p_mat.max(axis=1)
        for a in conformal_alphas:
            fired = np.stack([cols[cl]["conf"][a]["contains_1"] for cl in kept], axis=1)
            out[f"pred_binary_a{a:.2f}"] = fired.any(axis=1).astype(int)
            out[f"pred_types_a{a:.2f}"] = [
                ",".join(kept[j] for j in range(len(kept)) if fired[i, j]) for i in range(N)]

        df = _join_phys(pd.DataFrame(out), master_path)
        try:
            gauc = roc_auc_score(df["gt_binary"], df["p_binary_noisyor"]) \
                if df["gt_binary"].nunique() > 1 else float("nan")
        except Exception:  # noqa: BLE001
            gauc = float("nan")
        p = out_dir / f"binarity_multilabel_{arm}.csv"
        df.to_csv(p, index=False)
        print(f"[multilabel:{arm}] {len(df)} stars x {df.shape[1]} cols | types={kept} | "
              f"general-binary noisy-OR ROC={gauc:.3f} -> {p}")


# --------------------------------------------------------------------------- #
# 6. main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--checkpoint", default="best_checkpoint.pt")
    ap.add_argument("--raw-cache", type=Path, default=None)
    ap.add_argument("--fallback-root", default="multimodal_alignment/cache_fallback_relaxed")
    ap.add_argument("--arms", default=",".join(ALL_ARMS),
                    help="comma list from " + ",".join(ALL_ARMS))
    ap.add_argument("--channels", default=",".join(PHYS_CLASSES))
    ap.add_argument("--include-nss-hard", dest="include_nss_hard", action="store_true",
                    help="also fine-tune the nss hard binary/single task (self-contained "
                         "stratified split from nss_dataset.csv; drop class 3, fold 4->3, "
                         "hard = class>0)")
    ap.add_argument("--capacity-sweep", action="store_true",
                    help="sweep the 8 CAPACITY_SWEEP heads for frozen_tx/unfrozen_tx")
    ap.add_argument("--neg-ratio", type=int, default=20)
    ap.add_argument("--max-train-neg", dest="max_train_neg", type=int, default=30000,
                    help="cap on #train negatives (keeps unfrozen fits on the large "
                         "astrometric/wide channels tractable; eclipsing/sb2 are tiny)")
    ap.add_argument("--test-fraction", type=float, default=0.2)
    ap.add_argument("--cal-fraction", type=float, default=0.15)
    ap.add_argument("--gaia-aux", action="store_true")
    ap.add_argument("--kinematics-aux", action="store_true")
    # tx head
    ap.add_argument("--d-model", dest="d_model", type=int, default=256)
    ap.add_argument("--n-layers", dest="n_layers", type=int, default=4)
    ap.add_argument("--ffn", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr-head", dest="lr_head", type=float, default=5e-4)
    ap.add_argument("--lr-backbone", dest="lr_backbone", type=float, default=5e-5)
    ap.add_argument("--weight-decay", dest="weight_decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", dest="batch_size", type=int, default=512)
    ap.add_argument("--max-epochs", dest="max_epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=10)
    # xgb
    ap.add_argument("--xgb-depth", type=int, default=6)
    ap.add_argument("--xgb-n-estimators", type=int, default=2000)
    ap.add_argument("--xgb-lr", type=float, default=0.03)
    # io
    ap.add_argument("--extract-batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--dump-predictions", dest="dump_predictions", action="store_true",
                    help="write per-star dashboard-ready prediction CSVs (one per xgb "
                         "arm, all channels stacked) with standard stellar params joined")
    ap.add_argument("--dump-multilabel", dest="dump_multilabel", action="store_true",
                    help="write ONE wide row per star (held-out positives U gold singles) "
                         "scored by EVERY phys-type model: per-type calibrated prob + "
                         "conformal set + a general binary (>=1 type positive). Uses a "
                         "single global fit/cal/test split so the per-type columns are "
                         "leakage-free and comparable. XGB arms only.")
    args = ap.parse_args()
    arms = [a for a in args.arms.split(",") if a]
    channels = [c for c in args.channels.split(",") if c]
    conformal_alphas = DEFAULT_CONFORMAL_ALPHAS

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    cfg = json.load(open(args.run_dir / "config.json"))
    # --- label/membership construction (mirror binarity_physical_gold) --------
    ds = MultimodalRecordDataset(
        cache_root=cfg["cache_root"], master_path=cfg["master_path"],
        anchor=cfg.get("anchor", "gaia_source_id"), mode="aligned",
        modalities=cfg.get("modalities"), cache_dirs=cfg.get("cache_dirs"),
        aux_enabled=bool(cfg.get("aux_enabled", False)),
        aux_stats_path=cfg.get("aux_stats_path"), fallback_root=args.fallback_root)
    all_kids = np.array(ds.kids, dtype=np.int64)
    aligned_set = set(int(k) for k in all_kids)
    cs_ids = _load_confident_single_ids() & aligned_set
    gold_ids = _load_gold_single_ids() & aligned_set
    merged = {e["name"]: np.asarray(e["y"], dtype=np.float64)
              for e in load_binarity_merged(all_kids)}
    pos_ids = {cl: {int(all_kids[i]) for i in np.flatnonzero(merged.get(f"phys_{cl}",
               np.full(len(all_kids), np.nan)) == 1.0)} for cl in channels}
    # The raw-token cache is keyed by filename only, so extraction must always
    # cover the FULL superset (every phys class + nss + cs + gold), regardless of
    # which channels this particular pass trains — otherwise a later pass / flag
    # combination would miss its stars in a cache an earlier pass already built.
    pos_all = set().union(*[
        {int(all_kids[i]) for i in np.flatnonzero(
            merged.get(f"phys_{cl}", np.full(len(all_kids), np.nan)) == 1.0)}
        for cl in PHYS_CLASSES])
    nss_aligned = set(load_nss_hard().keys()) & aligned_set
    needed = pos_all | cs_ids | gold_ids | nss_aligned
    print(f"[binarity_ft] cs={len(cs_ids):,} gold={len(gold_ids):,} "
          f"pos_union(all phys)={len(pos_all):,} nss={len(nss_aligned):,} "
          f"needed={len(needed):,}")
    del ds

    raw_cache = args.raw_cache or (args.run_dir / "binarity_raw_tokens.npz")
    raw = extract_raw_binarity(args.run_dir, args.checkpoint, raw_cache, needed,
                               args.extract_batch_size, args.num_workers, args.fallback_root)
    store = RawStore(raw, device)
    star_ids = store.star_ids
    sid_to_row = {int(s): i for i, s in enumerate(star_ids)}

    dataset_dims = {str(m): int(d) for m, d in zip(raw["mods"], raw["mod_dims"])}
    ckpt = torch.load(str(args.run_dir / args.checkpoint), map_location="cpu", weights_only=False)
    module = _build_module_from_checkpoint(ckpt, dataset_dims, device,
                                           attach_v1_backbone_shim=True)
    mod_dims_t = {m: int(d) for m, d in zip(store.mods, [dataset_dims[m] for m in store.mods])}

    # --- optional eval-time aux (gaia + kinematics), aligned to store order ---
    aux_extra = None; aux_names = []
    if args.gaia_aux:
        gx = load_gaia_aux(star_ids, cfg["master_path"])
        aux_extra = gx["X"].astype(np.float32); aux_names += list(gx["feature_names"])
    if args.kinematics_aux:
        kx = load_kinematics_aux(star_ids)
        aux_extra = kx["X"].astype(np.float32) if aux_extra is None else \
            np.concatenate([aux_extra, kx["X"].astype(np.float32)], axis=1)
        aux_names += list(kx["feature_names"])
    if aux_extra is not None:
        print(f"[binarity_ft] eval-aux dim={aux_extra.shape[1]} ({len(aux_names)} names)")

    # --- precompute flat features only for the XGB arms that need them --------
    X_zi = zi_flat(store, aux_extra) if "zi_xgb" in arms else None
    X_fr = frozen_flat(store, module, device, aux_extra) if "frozen_xgb" in arms else None
    if X_zi is not None: print(f"[binarity_ft] X_zi {X_zi.shape}")
    if X_fr is not None: print(f"[binarity_ft] X_frozen {X_fr.shape}")

    gold_rows = np.array([sid_to_row[s] for s in gold_ids if s in sid_to_row], dtype=np.int64)
    cs_rows = np.array([sid_to_row[s] for s in cs_ids if s in sid_to_row], dtype=np.int64)
    cs_pool = np.array(sorted(set(cs_rows.tolist()) - set(gold_rows.tolist())), dtype=np.int64)
    present = {m: store.mask[m].numpy().astype(bool) for m in store.mods}
    rng = np.random.RandomState(args.seed)

    out_dir = args.out_dir or (args.run_dir / "binarity_finetune")
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_dir = out_dir / "predictions"; preds_dir.mkdir(exist_ok=True)
    tx_caps = ([dict(c, n_heads=SWEEP_N_HEADS) for c in CAPACITY_SWEEP] if args.capacity_sweep
               else [dict(d_model=args.d_model, n_layers=args.n_layers, ffn=args.ffn,
                          n_heads=SWEEP_N_HEADS)])

    all_rows = []
    pred_rows = [] if args.dump_predictions else None
    for cl in channels:
        label = f"phys_{cl}"
        pr = np.array([sid_to_row[s] for s in pos_ids.get(cl, set()) if s in sid_to_row],
                      dtype=np.int64)
        # gate positives to a required-modality presence (drops all-sky Gaia
        # binaries whose signal isn't in a modality we encode — see CHANNEL_POS_MODS).
        posmods = [m for m in CHANNEL_POS_MODS.get(cl, []) if m in present]
        if posmods:
            hasm = np.zeros(len(star_ids), bool)
            for m in posmods:
                hasm |= present[m]
            n0 = len(pr); pr = pr[hasm[pr]]
            print(f"  positives gated to {'/'.join(posmods)} present: {len(pr):,}/{n0:,}")
        if len(pr) < 50 or len(gold_rows) < 20:
            print(f"[binarity_ft] skip {label}: n_pos={len(pr)} n_gold={len(gold_rows)}")
            continue
        perm = rng.permutation(len(pr)); n_te = max(1, int(round(len(pr) * args.test_fraction)))
        te_pos, tr_pos = pr[perm[:n_te]], pr[perm[n_te:]]
        # match train-neg modality availability to the gold test-negs: only draw
        # confident_single negatives that HAVE the channel's primary modality
        # (else "has <modality>" is an anti-correlated shortcut — see the kepler_lc
        # 6%(train) vs 99%(gold) leak that inverts the eclipsing gold ROC).
        prim = [m for m in CHANNEL_PRIMARY_MODS.get(cl, []) if m in present]
        if prim:
            has = np.zeros(len(star_ids), bool)
            for m in prim:
                has |= present[m]
            cs_pool_cl = cs_pool[has[cs_pool]]
            print(f"  train-neg gated to {'/'.join(prim)} present: "
                  f"{len(cs_pool_cl):,}/{len(cs_pool):,} confident_single")
        else:
            cs_pool_cl = cs_pool
        n_tr_neg = min(len(cs_pool_cl), args.neg_ratio * len(tr_pos), args.max_train_neg)
        tr_neg = cs_pool_cl[rng.permutation(len(cs_pool_cl))[:n_tr_neg]]
        tr_idx = np.concatenate([tr_pos, tr_neg])
        y = np.zeros(len(star_ids), dtype=np.float32); y[tr_pos] = 1.0; y[te_pos] = 1.0
        # cal carve-out from the train pool (for isotonic + conformal)
        cperm = rng.permutation(len(tr_idx)); n_cal = max(50, int(round(len(tr_idx) * args.cal_fraction)))
        cal = tr_idx[cperm[:n_cal]]; fit = tr_idx[cperm[n_cal:]]
        te = np.concatenate([te_pos, gold_rows])
        yte = np.concatenate([np.ones(len(te_pos)), np.zeros(len(gold_rows))]).astype(np.int32)
        ycal = y[cal].astype(np.int32)
        print(f"\n===== {label} === n_pos={len(pr)} (te {len(te_pos)}) "
              f"tr_neg={len(tr_neg)} gold={len(gold_rows)} | fit={len(fit)} cal={len(cal)} =====")
        run_arms(label, store, module, X_zi, X_fr, y, fit, cal, te, yte, ycal,
                 arms=arms, tx_caps=tx_caps, mod_dims_t=mod_dims_t, args=args,
                 conformal_alphas=conformal_alphas, preds_dir=preds_dir,
                 all_rows=all_rows, device=device, star_ids=star_ids,
                 pred_rows=pred_rows, dump=args.dump_predictions)

    # --- nss hard binary/single task (self-contained, stratified split) -------
    if args.include_nss_hard:
        nss_map = load_nss_hard()
        nss_y = np.array([nss_map.get(int(s), np.nan) for s in star_ids], dtype=np.float64)
        nss_rows = np.flatnonzero(np.isfinite(nss_y))
        pos = nss_rows[nss_y[nss_rows] == 1]; neg = nss_rows[nss_y[nss_rows] == 0]
        def _split(a):
            p = rng.permutation(len(a)); k = max(1, int(round(len(a) * args.test_fraction)))
            return a[p[k:]], a[p[:k]]
        tr_pos, te_pos = _split(pos); tr_neg, te_neg = _split(neg)
        tr_idx = np.concatenate([tr_pos, tr_neg])
        te = np.concatenate([te_pos, te_neg])
        yte = np.concatenate([np.ones(len(te_pos)), np.zeros(len(te_neg))]).astype(np.int32)
        y = np.where(np.isfinite(nss_y), nss_y, 0.0).astype(np.float32)
        cperm = rng.permutation(len(tr_idx)); n_cal = max(50, int(round(len(tr_idx) * args.cal_fraction)))
        cal = tr_idx[cperm[:n_cal]]; fit = tr_idx[cperm[n_cal:]]
        ycal = y[cal].astype(np.int32)
        print(f"\n===== nss_hard === binary={len(pos)} single={len(neg)} "
              f"(te {len(te_pos)}+{len(te_neg)}) | fit={len(fit)} cal={len(cal)} =====")
        run_arms("nss_hard", store, module, X_zi, X_fr, y, fit, cal, te, yte, ycal,
                 arms=arms, tx_caps=tx_caps, mod_dims_t=mod_dims_t, args=args,
                 conformal_alphas=conformal_alphas, preds_dir=preds_dir,
                 all_rows=all_rows, device=device, star_ids=star_ids,
                 pred_rows=pred_rows, dump=args.dump_predictions)

    # --- wide per-star multi-label dump (per-type + general binary) -----------
    if args.dump_multilabel:
        dump_multilabel(arms=arms, channels=channels, store=store, module=module,
                        X_zi=X_zi, X_fr=X_fr, pos_ids=pos_ids, sid_to_row=sid_to_row,
                        star_ids=star_ids, gold_rows=gold_rows, cs_pool=cs_pool,
                        present=present, conformal_alphas=conformal_alphas, args=args,
                        device=device, out_dir=out_dir, master_path=cfg["master_path"])

    # --- per-star dashboard CSVs (one per xgb arm, all channels stacked) -------
    if pred_rows:
        pdf = _join_phys(pd.DataFrame(pred_rows), cfg["master_path"])
        for arm in sorted(set(pdf["arm"])):
            sub = pdf[pdf["arm"] == arm].reset_index(drop=True)
            p = preds_dir / f"predictions_{arm}.csv"
            sub.to_csv(p, index=False)
            print(f"[dump] {len(sub)} rows x {sub.shape[1]} cols -> {p}")

    df = pd.DataFrame(all_rows)
    df.to_csv(out_dir / "binarity_finetune_summary.csv", index=False)
    summary = {"run_dir": str(args.run_dir), "checkpoint": args.checkpoint,
               "arms": arms, "channels": channels, "capacity_sweep": args.capacity_sweep,
               "gaia_aux": args.gaia_aux, "kinematics_aux": args.kinematics_aux,
               "neg_ratio": args.neg_ratio, "conformal_alphas": list(conformal_alphas),
               "rows": all_rows}
    (out_dir / "binarity_finetune_summary.json").write_text(
        json.dumps(summary, indent=2, default=float))
    for focus in ["phys_eclipsing", "nss_hard"]:
        sub = df[df.label == focus][["arm", "roc_auc", "pr_auc", "precision", "recall"]]
        if len(sub):
            print(f"\n===== {focus} arm comparison (ROC | PR | prec | rec) =====")
            print(sub.round(3).to_string(index=False))
    print(f"\nartifacts -> {out_dir}")


if __name__ == "__main__":
    main()
