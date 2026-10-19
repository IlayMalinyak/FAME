"""Set-transformer probe over per-modality alignment tokens — a non-linear
counterpart to the linear RidgeCV / logistic concept probes.

The linear probe (``check_concept_recovery``) answers *"is the concept linearly
decodable from the pooled zero-filled concat?"*. This probe answers *"is it
decodable at all, by a small attention network that attends over the set of
per-modality tokens with a padding mask for absent modalities?"* — it does not
depend on the zero-fill concat layout and natively handles the variable
modality membership of each star.

It is reported ALONGSIDE the linear probe, never replacing it: the
shared/residual disentanglement deltas are only comparable across the v6-v9
sweeps in their linear form, since a high-capacity probe decodes concepts from
almost any representation and collapses the delta.

DIAGNOSTIC only. The probe is deliberately small and heavily regularised
(dropout 0.3, weight-decay 1e-3, early-stop on a held-out val split). At
n < ~2000 labelled stars (inclination) treat the transformer score as noisy.
"""
from __future__ import annotations

import numpy as np

# --- probe hyper-parameters (small + regularised on purpose) ----------------
_D_MODEL = 96
_N_LAYERS = 2
_N_HEADS = 3
_DROPOUT = 0.3
_MAX_TRAIN = 200_000      # cap probe-fit rows — a probe converges far below the
                          # ~770k logg stars; bounds eval runtime
_MAX_EPOCHS = 80
_PATIENCE = 10
_BATCH = 1024
_LR = 1e-3
_WEIGHT_DECAY = 1e-3
_VAL_FRACTION = 0.15


def _build_model(d_in: int, n_mod: int):
    """The set-transformer: per-modality token sequence + CLS → scalar head."""
    import torch
    from torch import nn

    class _SetTransformerProbe(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            d = _D_MODEL
            self.in_proj = nn.Linear(d_in, d)
            self.mod_emb = nn.Parameter(torch.zeros(n_mod, d))
            self.cls = nn.Parameter(torch.zeros(1, 1, d))
            nn.init.normal_(self.mod_emb, std=0.02)
            nn.init.normal_(self.cls, std=0.02)
            layer = nn.TransformerEncoderLayer(
                d_model=d, nhead=_N_HEADS, dim_feedforward=4 * d,
                dropout=_DROPOUT, activation="gelu",
                batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(
                layer, _N_LAYERS, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
            self.drop = nn.Dropout(_DROPOUT)
            self.head = nn.Linear(d, 1)

        def forward(self, x, valid):
            # x: (B, M, d_in)  valid: (B, M) bool (True = real modality)
            b = x.shape[0]
            h = self.in_proj(x) + self.mod_emb.unsqueeze(0)
            h = torch.cat([self.cls.expand(b, -1, -1), h], dim=1)
            cls_ok = torch.ones(b, 1, dtype=torch.bool, device=x.device)
            # src_key_padding_mask: True = IGNORE. CLS is always attendable, so
            # no query ever has every key masked → no NaN.
            pad = ~torch.cat([cls_ok, valid], dim=1)
            h = self.encoder(h, src_key_padding_mask=pad)
            return self.head(self.drop(self.norm(h[:, 0]))).squeeze(-1)

    return _SetTransformerProbe()


def fit_transformer_probe(seq: np.ndarray, valid: np.ndarray, y: np.ndarray,
                          tr_idx: np.ndarray, te_idx: np.ndarray, kind: str,
                          *, seed: int = 42) -> tuple[float, float]:
    """Fit the set-transformer probe on one (concept, feature-space) cell.

    Parameters
    ----------
    seq    : (N, M, d_in) per-modality tokens for one feature space.
    valid  : (N, M) bool — True where the modality is real for that star.
    y      : (N,) labels — continuous (regression) or 0/1 (classification).
    tr_idx, te_idx : row indices into ``seq`` for the deterministic 80/20 split
             chosen by the caller (shared with the linear probe).
    kind   : ``"regression"`` | ``"classification"``.

    Returns
    -------
    (score, balanced_acc) — ``score`` is R² (regression) or ROC-AUC
    (classification); ``balanced_acc`` is NaN for regression.
    """
    import torch
    from torch import nn
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score
    from multimodal_alignment.evaluation.checks.check_logg_recovery import (
        _r2_score)

    y = np.asarray(y, dtype=np.float64)
    tr_idx = np.asarray(tr_idx)
    te_idx = np.asarray(te_idx)

    if kind == "classification" and (
            len(np.unique(y[tr_idx])) < 2 or len(np.unique(y[te_idx])) < 2):
        return float("nan"), float("nan")

    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # cap training rows, then carve a val split for early stopping
    if len(tr_idx) > _MAX_TRAIN:
        tr_idx = tr_idx[rng.permutation(len(tr_idx))[:_MAX_TRAIN]]
    perm = rng.permutation(len(tr_idx))
    n_val = max(1, int(round(len(tr_idx) * _VAL_FRACTION)))
    va_idx = tr_idx[perm[:n_val]]
    tr_idx = tr_idx[perm[n_val:]]

    # standardise features on train statistics; re-zero absent-modality tokens
    mu = seq[tr_idx].mean(axis=0)
    sd = seq[tr_idx].std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)

    def _prep(idx):
        x = (seq[idx].astype(np.float32) - mu) / sd
        v = valid[idx].astype(bool)
        x[~v] = 0.0
        return torch.from_numpy(x), torch.from_numpy(v)

    Xtr, Vtr = _prep(tr_idx)
    Xva, Vva = _prep(va_idx)
    Xte, Vte = _prep(te_idx)

    if kind == "regression":
        ymu = float(y[tr_idx].mean())
        ysd = float(y[tr_idx].std())
        ysd = ysd if ysd > 1e-9 else 1.0
        ytr = torch.from_numpy(((y[tr_idx] - ymu) / ysd).astype(np.float32))
        yva = torch.from_numpy(((y[va_idx] - ymu) / ysd).astype(np.float32))
        loss_fn = nn.MSELoss()
    else:
        ytr = torch.from_numpy(y[tr_idx].astype(np.float32))
        yva = torch.from_numpy(y[va_idx].astype(np.float32))
        pos = float(ytr.sum())
        neg = float(len(ytr) - pos)
        pw = torch.tensor([neg / max(pos, 1.0)], device=dev)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
    val_loss_fn = nn.MSELoss() if kind == "regression" else nn.BCEWithLogitsLoss()

    model = _build_model(seq.shape[2], seq.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=_LR,
                            weight_decay=_WEIGHT_DECAY)

    def _predict(X, V):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X), _BATCH):
                out.append(model(X[i:i + _BATCH].to(dev),
                                 V[i:i + _BATCH].to(dev)).cpu())
        return torch.cat(out)

    best_val, best_state, bad = float("inf"), None, 0
    for _ in range(_MAX_EPOCHS):
        model.train()
        order = torch.randperm(len(Xtr), generator=gen)
        for i in range(0, len(order), _BATCH):
            b = order[i:i + _BATCH]
            opt.zero_grad()
            pred = model(Xtr[b].to(dev), Vtr[b].to(dev))
            loss_fn(pred, ytr[b].to(dev)).backward()
            opt.step()
        vl = float(val_loss_fn(_predict(Xva, Vva), yva))
        if vl < best_val - 1e-5:
            best_val, bad = vl, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= _PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)

    pred = _predict(Xte, Vte).numpy().astype(np.float64)
    if kind == "regression":
        pred = pred * ysd + ymu
        return float(_r2_score(y[te_idx], pred)), float("nan")
    prob = 1.0 / (1.0 + np.exp(-pred))
    auc = float(roc_auc_score(y[te_idx], prob))
    bacc = float(balanced_accuracy_score(y[te_idx], (prob >= 0.5).astype(int)))
    return auc, bacc
