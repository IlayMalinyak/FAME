"""Probe implementations — Ridge, Logistic, MLP, Transformer.

Each probe satisfies the same minimal interface so the runner can swap them
freely. Defaults mirror ``check_concept_recovery.py`` where applicable
(RidgeCV alpha grid, balanced logistic) so the linear baselines stay
directly comparable.

Regression probes can be configured with a list of ``quantiles`` (e.g.
``[0.025, 0.16, 0.5, 0.84, 0.975]``); when supplied the head outputs one
slot per quantile and ``QuantileLoss`` is used. ``predict_quantiles`` then
exposes the full quantile matrix for CQR calibration via
``cqr_calibrate_and_predict``. Classification probes expose
``calibrate_probabilities`` (isotonic) + ``conformal_sets`` (split
conformal) for downstream uncertainty quantification.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Optional

import numpy as np

# CQR + QuantileLoss live in nn/optim.py (top-level package). Add the repo
# root to sys.path lazily so this module remains importable from anywhere.
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


# ---------------------------------------------------------------------------
# Common helpers
# ---------------------------------------------------------------------------

def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(((y_true - y_pred) ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def regression_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """R² + RMSE + MAE + bias + Pearson r for a regression target."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err * err)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    if len(y_true) >= 2 and y_true.std() > 0 and y_pred.std() > 0:
        pearson_r = float(np.corrcoef(y_true, y_pred)[0, 1])
    else:
        pearson_r = float("nan")
    return {
        "R2": r2_score(y_true, y_pred),
        "RMSE": rmse, "MAE": mae, "bias": bias, "pearson_r": pearson_r,
    }


def classification_scores(y_true: np.ndarray, y_score: np.ndarray,
                          threshold: float = 0.5) -> dict:
    """ROC-AUC + PR-AUC + accuracy + balanced accuracy + precision/recall/F1
    for a binary task."""
    from sklearn.metrics import (
        roc_auc_score, accuracy_score, balanced_accuracy_score,
        precision_score, recall_score, f1_score, average_precision_score,
    )
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    y_pred = (y_score >= threshold).astype(np.int32)
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "threshold": float(threshold),
    }
    if len(np.unique(y_true)) > 1:
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
        out["pr_auc"] = float(average_precision_score(y_true, y_score))
    else:
        out["roc_auc"] = float("nan")
        out["pr_auc"] = float("nan")
    return out


def bootstrap_ci(metric_fn, y_true: np.ndarray, y_pred: np.ndarray,
                 n_resamples: int = 200, seed: int = 0) -> tuple[float, float]:
    """Symmetric percentile bootstrap (2.5%, 97.5%) for a scalar metric.

    Cheap — ``metric_fn(y_true, y_pred)`` is called n_resamples times.
    """
    rng = np.random.RandomState(seed)
    n = len(y_true)
    if n < 10:
        return float("nan"), float("nan")
    vals = []
    for _ in range(n_resamples):
        idx = rng.randint(0, n, size=n)
        try:
            vals.append(metric_fn(y_true[idx], y_pred[idx]))
        except Exception:
            continue
    if not vals:
        return float("nan"), float("nan")
    arr = np.asarray(vals)
    return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


# ---------------------------------------------------------------------------
# Probe base
# ---------------------------------------------------------------------------

@dataclass
class ProbeResult:
    name: str                # probe family
    kind: str                # "regression" | "classification"
    n_train: int
    n_test: int
    metrics: dict            # primary metric + bootstrap CI + auxiliary
    extra: dict              # probe-specific info (best alpha, val loss curve, ...)
    # Raw test-set outputs for downstream plotting (scatter/confusion/ROC/PR).
    # Regression: {'y_true': np.ndarray, 'y_pred': np.ndarray}
    # Classification: {'y_true': np.ndarray, 'y_score': np.ndarray}
    predictions: Optional[dict] = None


class Probe:
    name = "base"
    kind = "regression"

    def fit(self, X_tr: np.ndarray, y_tr: np.ndarray,
            sample_weights: Optional[np.ndarray] = None) -> None:
        raise NotImplementedError

    def predict(self, X_te: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def score(self, X_te: np.ndarray, y_te: np.ndarray) -> ProbeResult:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Linear probes — mirrors check_concept_recovery defaults
# ---------------------------------------------------------------------------

class RidgeProbe(Probe):
    name = "ridge"
    kind = "regression"

    def __init__(self, alphas: Optional[np.ndarray] = None):
        from sklearn.linear_model import RidgeCV
        if alphas is None:
            alphas = np.logspace(-2, 6, 17)
        self.model = RidgeCV(alphas=alphas)

    def fit(self, X_tr: np.ndarray, y_tr: np.ndarray,
            sample_weights: Optional[np.ndarray] = None) -> None:
        kwargs = {}
        if sample_weights is not None:
            kwargs["sample_weight"] = np.asarray(sample_weights, dtype=np.float64)
        self.model.fit(X_tr.astype(np.float32), y_tr.astype(np.float32), **kwargs)
        self._n_train = len(X_tr)

    def predict(self, X_te: np.ndarray) -> np.ndarray:
        return self.model.predict(X_te.astype(np.float32))

    def score(self, X_te: np.ndarray, y_te: np.ndarray) -> ProbeResult:
        y_pred = self.predict(X_te)
        m = regression_scores(y_te, y_pred)
        lo, hi = bootstrap_ci(r2_score, np.asarray(y_te), np.asarray(y_pred))
        m["R2_ci_lo"] = lo
        m["R2_ci_hi"] = hi
        return ProbeResult(
            name=self.name, kind=self.kind,
            n_train=self._n_train, n_test=len(X_te),
            metrics=m,
            extra={"best_alpha": float(self.model.alpha_)},
            predictions={"y_true": np.asarray(y_te, dtype=np.float64),
                          "y_pred": np.asarray(y_pred, dtype=np.float64)},
        )


class LogisticProbe(Probe):
    name = "logistic"
    kind = "classification"

    def __init__(self, C: float = 1.0, class_weight: str = "balanced"):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        self.scaler = StandardScaler()
        self.model = LogisticRegression(
            max_iter=1000, C=C, class_weight=class_weight,
        )

    def fit(self, X_tr: np.ndarray, y_tr: np.ndarray,
            sample_weights: Optional[np.ndarray] = None) -> None:
        Xs = self.scaler.fit_transform(X_tr.astype(np.float32))
        kwargs = {}
        if sample_weights is not None:
            kwargs["sample_weight"] = np.asarray(sample_weights, dtype=np.float64)
        self.model.fit(Xs, y_tr.astype(np.int32), **kwargs)
        self._n_train = len(X_tr)

    def predict(self, X_te: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X_te.astype(np.float32))
        return self.model.predict_proba(Xs)[:, 1]

    def score(self, X_te: np.ndarray, y_te: np.ndarray) -> ProbeResult:
        y_score = self.predict(X_te)
        m = classification_scores(y_te, y_score)
        from sklearn.metrics import roc_auc_score
        lo, hi = bootstrap_ci(
            lambda yt, yp: roc_auc_score(yt, yp) if len(np.unique(yt)) > 1 else float("nan"),
            np.asarray(y_te), y_score,
        )
        m["roc_auc_ci_lo"] = lo
        m["roc_auc_ci_hi"] = hi
        return ProbeResult(
            name=self.name, kind=self.kind,
            n_train=self._n_train, n_test=len(X_te),
            metrics=m, extra={"C": float(self.model.C)},
            predictions={"y_true": np.asarray(y_te, dtype=np.int32),
                          "y_score": np.asarray(y_score, dtype=np.float64)},
        )


# ---------------------------------------------------------------------------
# MLP probe — PyTorch, frozen alignment features in / scalar/probit out
# ---------------------------------------------------------------------------

class MLPProbe(Probe):
    """2-hidden-layer MLP with dropout, AdamW + cosine LR, val-loss early-stop.

    Mean/std-standardizes inputs and (for regression) targets so the loss is
    scale-invariant. Trains on CPU by default — moves to CUDA if available.

    Regression mode supports an optional ``quantiles`` list; when set the
    head emits one slot per quantile and ``QuantileLoss`` (pinball) replaces
    MSE. The median quantile is treated as the point estimate; the full
    matrix is accessible via ``predict_quantiles``.
    """
    name = "mlp"

    def __init__(self, kind: str = "regression",
                 hidden_dims: tuple[int, ...] = (512, 256),
                 dropout: float = 0.2, lr: float = 1e-3,
                 weight_decay: float = 1e-4, batch_size: int = 1024,
                 max_epochs: int = 200, patience: int = 15,
                 val_fraction: float = 0.1, seed: int = 0,
                 quantiles: Optional[list] = None,
                 modality_dropout: Optional[dict] = None):
        if kind not in ("regression", "classification"):
            raise ValueError(kind)
        if quantiles is not None and kind != "regression":
            raise ValueError("quantiles only supported for regression")
        self.kind = kind
        # Train-time modality dropout. dict with:
        #   "p"        : float — per-sample probability of dropping a modality.
        #   "groups"   : list[np.ndarray[int]] — flat-vector column indices of
        #                each droppable modality's block(s).
        #   "eligible" : list[int] — indices into ``groups`` that may be
        #                dropped (e.g. just LAMOST for the activity task; all
        #                for general augmentation).
        # Dropping a modality overwrites its columns with the normalized value
        # of a raw-zero feature (-mean/std), which is bit-identical to how a
        # NATURALLY-absent modality appears to the probe (absent tokens are
        # zero-filled pre-standardization). So dropout exactly simulates "this
        # modality was never observed."
        self.modality_dropout = modality_dropout
        self.hidden_dims = tuple(hidden_dims)
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.seed = seed
        self.quantiles = list(quantiles) if quantiles is not None else None
        self._model = None
        self._x_mean = self._x_std = self._y_mean = self._y_std = None

    @property
    def _out_dim(self) -> int:
        return len(self.quantiles) if self.quantiles else 1

    @property
    def _median_idx(self) -> int:
        if not self.quantiles:
            return 0
        diffs = [abs(q - 0.5) for q in self.quantiles]
        return int(np.argmin(diffs))

    def _build(self, d_in: int):
        import torch.nn as nn
        layers = []
        prev = d_in
        for h in self.hidden_dims:
            layers += [nn.Linear(prev, h), nn.GELU(), nn.Dropout(self.dropout)]
            prev = h
        layers.append(nn.Linear(prev, self._out_dim))
        return nn.Sequential(*layers)

    def _loss_fn(self):
        """Always returns a reduction='none' loss so the training loop can
        apply per-sample weights consistently (unweighted = mean over all)."""
        import torch.nn as nn
        if self.kind == "classification":
            return nn.BCEWithLogitsLoss(reduction='none')
        if self.quantiles is not None:
            # Use CQR (not QuantileLoss) — it handles the [B, n_labels, n_q] vs
            # [B, n_labels] shape contract correctly. QuantileLoss has a
            # broken broadcast (target.unsqueeze(-1) → (B,1,1) broadcasts with
            # preds[..., i] (B,1) to a (B,B,1) pairwise-error tensor, which
            # makes the gradient meaningless and the model collapses to the
            # constant predictor — observed in job 27083: age R² 0.89 → -0.02).
            from nn.optim import CQR
            return CQR(quantiles=self.quantiles, reduction='none')
        return nn.MSELoss(reduction='none')

    def _apply_modality_dropout(self, xb):
        """Per-sample, with prob p, overwrite one randomly-chosen eligible
        modality's columns with the absent-modality constant. No-op when
        dropout is disabled. Returns a (possibly cloned) tensor."""
        import torch
        rt = getattr(self, "_mdrop_rt", None)
        if rt is None:
            return xb
        B = xb.shape[0]
        do = torch.rand(B, device=xb.device) < rt["p"]
        if not bool(do.any()):
            return xb
        elig = rt["eligible"]
        # Random eligible group per sample (only used where do is True).
        pick = torch.tensor(elig, device=xb.device)[
            torch.randint(0, len(elig), (B,), device=xb.device)]
        xb = xb.clone()
        const = rt["drop_const"]
        for g_id in set(int(g) for g in torch.unique(pick).tolist()):
            sel = do & (pick == g_id)
            if not bool(sel.any()):
                continue
            cols = rt["groups"][g_id]
            rows = torch.nonzero(sel, as_tuple=True)[0]
            xb[rows.unsqueeze(1), cols.unsqueeze(0)] = const[cols].unsqueeze(0)
        return xb

    def _per_sample_loss(self, model, xb, yb, loss_fn):
        """Returns a [B] tensor of per-sample loss (the running loop applies
        weighted mean reduction on top)."""
        out = model(xb)  # always [B, out_dim]
        if self.kind == "regression" and self.quantiles is not None:
            # CQR expects preds [B, n_labels, n_q] and target [B, n_labels];
            # reduction='none' returns [B, n_labels, n_q]. Sum across the last
            # two dims to get a per-sample scalar (mean-reduce is equivalent
            # up to a constant, which the optimizer absorbs).
            pred = out.view(out.shape[0], 1, self._out_dim)
            target = yb.view(-1, 1)
            return loss_fn(pred, target).sum(dim=(-2, -1))  # [B]
        # MSE / BCE: [B] elementwise loss.
        return loss_fn(out.squeeze(-1), yb)

    @staticmethod
    def _weighted_mean(per_sample, wb):
        """Mean(per_sample) when wb is None; weighted-mean otherwise."""
        if wb is None:
            return per_sample.mean()
        # wb mean is normalized to 1 upstream, so the loss scale is preserved.
        return (per_sample * wb).sum() / wb.sum().clamp(min=1e-6)

    @staticmethod
    def _huber(x, delta: float):
        import torch
        abs_x = torch.abs(x)
        quadratic = 0.5 * x * x
        linear = delta * (abs_x - 0.5 * delta)
        return torch.where(abs_x < delta, quadratic, linear)

    def _cluster_loss(self, pred_norm, cluster_ids_b, p_member_b, delta_norm: float):
        """Within-cluster equality penalty in normalized prediction space.

        For each unique cluster in the batch with >= 2 members, compute the
        p_member-weighted mean prediction and accumulate the Huber residual.
        Returns a scalar tensor (sum across clusters / number of clusters
        contributing). pred_norm: [B], cluster_ids_b: [B] int (>=0 for OC),
        p_member_b: [B] in [0, 1]. Returns 0 if no in-cluster pairs.
        """
        import torch
        valid = (cluster_ids_b >= 0) & (p_member_b > 0)
        if not bool(valid.any()):
            return pred_norm.new_zeros(())
        cids = cluster_ids_b[valid]
        preds = pred_norm[valid]
        wts = p_member_b[valid]
        unique_ids = torch.unique(cids)
        total = pred_norm.new_zeros(())
        n_contributing = 0
        for c in unique_ids.tolist():
            mask = (cids == c)
            if int(mask.sum()) < 2:
                continue
            w = wts[mask]
            p = preds[mask]
            mu = (w * p).sum() / w.sum().clamp(min=1e-6)
            residual = p - mu
            loss_per = self._huber(residual, delta_norm)
            total = total + (w * loss_per).sum() / w.sum().clamp(min=1e-6)
            n_contributing += 1
        if n_contributing == 0:
            return pred_norm.new_zeros(())
        return total / float(n_contributing)

    def _build_cluster_aware_batches(
        self, tr_idx_local: np.ndarray, cluster_ids_tr: np.ndarray,
        rng: np.random.RandomState, *, pack_K: int, pack_k: int,
    ) -> list[np.ndarray]:
        """Construct per-epoch batches that always carry K cluster-packs of k
        members each. Remaining batch slots are filled by random shuffle from
        the full training pool. Indices returned are LOCAL into tr_idx (so
        downstream can `Xn_tr[batch]` etc.).

        Cluster packs guarantee within-cluster pairs are present in every
        batch (otherwise the constraint barely fires — 4,829 / 600k = 0.8%
        cluster fraction means random shuffle has ~0-1 in-cluster pairs).
        """
        n = len(tr_idx_local)
        # Group local indices by cluster id (>=0 only).
        cluster_to_local: dict[int, np.ndarray] = {}
        for c in np.unique(cluster_ids_tr):
            if c < 0:
                continue
            cluster_to_local[int(c)] = np.flatnonzero(cluster_ids_tr == c)
        cluster_keys = np.array(sorted(cluster_to_local.keys()), dtype=np.int64)
        if len(cluster_keys) == 0:
            # No clusters in training pool — fall back to plain shuffle.
            perm = rng.permutation(n)
            return [perm[i:i + self.batch_size]
                    for i in range(0, n, self.batch_size)]
        n_batches = max(1, (n + self.batch_size - 1) // self.batch_size)
        free_perm = rng.permutation(n)
        free_cursor = 0
        cluster_perm = rng.permutation(len(cluster_keys))
        cluster_cursor = 0

        batches: list[np.ndarray] = []
        for _ in range(n_batches):
            # Cluster-pack portion.
            pack_idxs: list[int] = []
            for _p in range(pack_K):
                if cluster_cursor >= len(cluster_perm):
                    cluster_perm = rng.permutation(len(cluster_keys))
                    cluster_cursor = 0
                cid = int(cluster_keys[cluster_perm[cluster_cursor]])
                cluster_cursor += 1
                members = cluster_to_local[cid]
                replace = bool(len(members) < pack_k)
                pick = rng.choice(members, size=pack_k, replace=replace)
                pack_idxs.extend(int(x) for x in pick)
            n_free = max(0, self.batch_size - len(pack_idxs))
            # Free portion (with wraparound on free_perm).
            free_idxs: list[int] = []
            while len(free_idxs) < n_free:
                if free_cursor >= n:
                    free_perm = rng.permutation(n)
                    free_cursor = 0
                take = min(n_free - len(free_idxs), n - free_cursor)
                free_idxs.extend(int(x) for x in
                                 free_perm[free_cursor:free_cursor + take])
                free_cursor += take
            batch = np.concatenate([
                np.asarray(pack_idxs, dtype=np.int64),
                np.asarray(free_idxs, dtype=np.int64),
            ])
            # Shuffle within batch so cluster packs aren't contiguous (cleaner
            # for any batchnorm-style behaviour; here it's defensive).
            rng.shuffle(batch)
            batches.append(batch)
        return batches

    def fit(self, X_tr: np.ndarray, y_tr: np.ndarray,
            sample_weights: Optional[np.ndarray] = None,
            cluster_ids: Optional[np.ndarray] = None,
            p_member: Optional[np.ndarray] = None,
            cluster_lambda: float = 0.0,
            cluster_huber_delta: float = 0.1,
            cluster_pack_K: int = 8,
            cluster_pack_k: int = 8) -> None:
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(self.seed)
        rng = np.random.RandomState(self.seed)

        X = np.asarray(X_tr, dtype=np.float32)
        y = np.asarray(y_tr, dtype=np.float32)
        n = len(X)

        # Internal train/val split for early stopping.
        idx = rng.permutation(n)
        n_val = max(1, int(n * self.val_fraction))
        val_idx, tr_idx = idx[:n_val], idx[n_val:]

        self._x_mean = X.mean(0, keepdims=True)
        self._x_std = X.std(0, keepdims=True) + 1e-6
        Xn = (X - self._x_mean) / self._x_std

        if self.kind == "regression":
            self._y_mean = float(y[tr_idx].mean())
            self._y_std = float(y[tr_idx].std() + 1e-6)
            y_t = (y - self._y_mean) / self._y_std
        else:
            self._y_mean = 0.0
            self._y_std = 1.0
            y_t = y  # 0/1 labels

        loss_fn = self._loss_fn()

        Xn_t = torch.from_numpy(Xn).to(device)
        y_t_t = torch.from_numpy(y_t.astype(np.float32)).to(device)

        # Train-time modality dropout setup (no-op if disabled). The drop value
        # is the normalized image of a raw-zero block (= -mean/std), which is
        # bit-identical to how a NATURALLY-absent modality appears to the probe
        # (absent tokens are zero-filled pre-standardization). So dropout
        # exactly simulates "this modality was never observed."
        self._mdrop_rt = None
        md = self.modality_dropout
        if md and float(md.get("p", 0.0)) > 0 and md.get("groups"):
            drop_const = (-(self._x_mean / self._x_std)).astype(np.float32).reshape(-1)
            self._mdrop_rt = {
                "p": float(md["p"]),
                "groups": [torch.from_numpy(np.asarray(g, dtype=np.int64)).to(device)
                           for g in md["groups"]],
                "eligible": list(md.get("eligible", range(len(md["groups"])))),
                "drop_const": torch.from_numpy(drop_const).to(device),
            }
            n_drop = sum(len(g) for g in md["groups"])
            print(f"  [modality_dropout] p={md['p']:.2f} over "
                  f"{len(self._mdrop_rt['eligible'])} eligible group(s), "
                  f"{n_drop} total cols")

        # Per-sample weights (density-balanced loss when supplied). Same
        # weights drive training AND val — keeps the early-stop objective
        # consistent with the training objective.
        if sample_weights is not None:
            w_arr = np.asarray(sample_weights, dtype=np.float32)
            if w_arr.shape[0] != n:
                raise ValueError(
                    f"sample_weights len {w_arr.shape[0]} != X len {n}")
            w_t = torch.from_numpy(w_arr).to(device)
            val_w = w_t[val_idx]
        else:
            w_t = None
            val_w = None

        # Cluster-equality constraint inputs. cluster_lambda > 0 enables
        # the cluster-aware batch sampler + per-batch within-cluster Huber
        # penalty. Both arrays must align to (X, y); -1 cluster id and 0
        # p_member mark unaffiliated stars.
        use_cluster = (cluster_lambda > 0.0 and cluster_ids is not None
                        and self.kind == "regression")
        if use_cluster:
            if p_member is None:
                p_member = np.ones(n, dtype=np.float32)
            c_arr = np.asarray(cluster_ids, dtype=np.int64)
            pm_arr = np.asarray(p_member, dtype=np.float32)
            if c_arr.shape[0] != n or pm_arr.shape[0] != n:
                raise ValueError(
                    f"cluster arrays len ({c_arr.shape[0]}, {pm_arr.shape[0]}) "
                    f"!= X len {n}")
            c_t = torch.from_numpy(c_arr).to(device)
            pm_t = torch.from_numpy(pm_arr).to(device)
            # Huber delta is in real (dex) units; translate to normalized
            # log-age space so the loss is comparable to the (z-scored) MSE/CQR.
            delta_norm = float(cluster_huber_delta) / max(self._y_std, 1e-6)
            n_train_in_oc = int((c_arr[tr_idx] >= 0).sum())
            n_clusters_in_tr = int(np.unique(
                c_arr[tr_idx][c_arr[tr_idx] >= 0]).size)
            print(f"  [cluster_constraint] enabled: lambda={cluster_lambda:.3g} "
                  f"delta={cluster_huber_delta:.3g}dex (={delta_norm:.3g} norm) "
                  f"pack K={cluster_pack_K} k={cluster_pack_k}; "
                  f"{n_train_in_oc:,} cluster stars / {n_clusters_in_tr:,} "
                  f"clusters in train pool")
        else:
            c_t = pm_t = None
            delta_norm = 0.0
        train_ds = (TensorDataset(Xn_t[tr_idx], y_t_t[tr_idx], w_t[tr_idx])
                    if sample_weights is not None
                    else TensorDataset(Xn_t[tr_idx], y_t_t[tr_idx]))
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)
        val_X, val_y = Xn_t[val_idx], y_t_t[val_idx]

        model = self._build(X.shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr,
                                weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.max_epochs)

        best_val = float("inf")
        best_state = None
        patience_ct = 0
        epoch = 0
        # Track cluster-loss trajectory for diagnostics.
        cluster_loss_per_epoch: list[float] = []
        for epoch in range(self.max_epochs):
            model.train()
            if use_cluster:
                # Manual batch loop with cluster-aware sampler. Index ops on
                # already-GPU tensors are cheap; this avoids needing a
                # custom torch Sampler.
                tr_local = np.arange(len(tr_idx), dtype=np.int64)
                batches = self._build_cluster_aware_batches(
                    tr_local, c_arr[tr_idx], rng,
                    pack_K=cluster_pack_K, pack_k=cluster_pack_k,
                )
                # Sub-pools indexed by local index space.
                tr_idx_t = torch.from_numpy(np.asarray(tr_idx, dtype=np.int64)).to(device)
                Xn_tr = Xn_t.index_select(0, tr_idx_t)
                y_tr = y_t_t.index_select(0, tr_idx_t)
                w_tr = w_t.index_select(0, tr_idx_t) if w_t is not None else None
                c_tr = c_t.index_select(0, tr_idx_t)
                pm_tr = pm_t.index_select(0, tr_idx_t)
                epoch_cluster_sum = 0.0
                epoch_cluster_steps = 0
                for batch_idx_np in batches:
                    bi = torch.from_numpy(batch_idx_np).to(device)
                    xb = self._apply_modality_dropout(Xn_tr.index_select(0, bi))
                    yb = y_tr.index_select(0, bi)
                    wb = w_tr.index_select(0, bi) if w_tr is not None else None
                    cb = c_tr.index_select(0, bi)
                    pmb = pm_tr.index_select(0, bi)
                    opt.zero_grad()
                    per_sample = self._per_sample_loss(model, xb, yb, loss_fn)
                    main_loss = self._weighted_mean(per_sample, wb)
                    # Cluster penalty operates on normalized predictions; we
                    # re-derive pred_norm here so we don't change the existing
                    # per-sample loss path.
                    out = model(xb)
                    if self.quantiles is not None:
                        pred_norm = out[:, self._median_idx]
                    else:
                        pred_norm = out.squeeze(-1)
                    cluster_loss = self._cluster_loss(
                        pred_norm, cb, pmb, delta_norm)
                    loss = main_loss + cluster_lambda * cluster_loss
                    loss.backward()
                    opt.step()
                    epoch_cluster_sum += float(cluster_loss.detach().item())
                    epoch_cluster_steps += 1
                cluster_loss_per_epoch.append(
                    epoch_cluster_sum / max(epoch_cluster_steps, 1))
            else:
                for batch in train_loader:
                    if len(batch) == 3:
                        xb, yb, wb = batch
                    else:
                        xb, yb = batch; wb = None
                    xb = self._apply_modality_dropout(xb)
                    opt.zero_grad()
                    per_sample = self._per_sample_loss(model, xb, yb, loss_fn)
                    loss = self._weighted_mean(per_sample, wb)
                    loss.backward()
                    opt.step()
            sched.step()
            model.eval()
            with torch.no_grad():
                per_sample_val = self._per_sample_loss(model, val_X, val_y, loss_fn)
                val_loss = float(self._weighted_mean(per_sample_val, val_w).item())
            if val_loss < best_val - 1e-5:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                patience_ct = 0
            else:
                patience_ct += 1
                if patience_ct >= self.patience:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        self._model = model
        self._device = device
        self._n_train = len(tr_idx)
        self._best_val_loss = best_val
        self._stopped_epoch = epoch
        self._weighted_loss = sample_weights is not None
        self._cluster_constraint_enabled = bool(use_cluster)
        self._cluster_loss_per_epoch = cluster_loss_per_epoch
        self._cluster_lambda = float(cluster_lambda) if use_cluster else 0.0
        self._cluster_huber_delta = float(cluster_huber_delta) if use_cluster else 0.0

    def _raw_predict(self, X_te: np.ndarray) -> np.ndarray:
        """Returns the de-standardized network output. Shape:
        - regression scalar : [N]
        - regression quantile: [N, n_q]
        - classification    : [N]  (sigmoid-probability)
        """
        import torch
        assert self._model is not None, "fit() before predict()"
        Xn = (np.asarray(X_te, dtype=np.float32) - self._x_mean) / self._x_std
        self._model.eval()
        with torch.no_grad():
            X_t = torch.from_numpy(Xn).to(self._device)
            out = self._model(X_t).cpu().numpy()
        if self.kind == "regression":
            if self.quantiles is not None:
                return out.reshape(-1, self._out_dim) * self._y_std + self._y_mean
            return out.squeeze(-1) * self._y_std + self._y_mean
        return 1.0 / (1.0 + np.exp(-out.squeeze(-1)))

    def predict(self, X_te: np.ndarray) -> np.ndarray:
        out = self._raw_predict(X_te)
        if self.kind == "regression" and self.quantiles is not None:
            return out[:, self._median_idx]  # point estimate = median
        return out

    def predict_quantiles(self, X_te: np.ndarray) -> np.ndarray:
        """Regression-only; returns [N, n_q]."""
        if self.kind != "regression" or self.quantiles is None:
            raise RuntimeError("predict_quantiles requires a quantile-MLP")
        return self._raw_predict(X_te)

    def score(self, X_te: np.ndarray, y_te: np.ndarray) -> ProbeResult:
        y_pred = self.predict(X_te)
        extra = {
            "best_val_loss": float(self._best_val_loss),
            "stopped_epoch": int(self._stopped_epoch),
            "hidden_dims": list(self.hidden_dims),
        }
        if self.kind == "regression":
            m = regression_scores(y_te, y_pred)
            lo, hi = bootstrap_ci(r2_score, np.asarray(y_te), np.asarray(y_pred))
            m["R2_ci_lo"] = lo
            m["R2_ci_hi"] = hi
            return ProbeResult(
                name=self.name, kind=self.kind,
                n_train=self._n_train, n_test=len(X_te),
                metrics=m, extra=extra,
                predictions={"y_true": np.asarray(y_te, dtype=np.float64),
                              "y_pred": np.asarray(y_pred, dtype=np.float64)},
            )
        else:
            m = classification_scores(y_te, y_pred)
            from sklearn.metrics import roc_auc_score
            lo, hi = bootstrap_ci(
                lambda yt, yp: roc_auc_score(yt, yp) if len(np.unique(yt)) > 1 else float("nan"),
                np.asarray(y_te), y_pred,
            )
            m["roc_auc_ci_lo"] = lo
            m["roc_auc_ci_hi"] = hi
            return ProbeResult(
                name=self.name, kind=self.kind,
                n_train=self._n_train, n_test=len(X_te),
                metrics=m, extra=extra,
                predictions={"y_true": np.asarray(y_te, dtype=np.int32),
                              "y_score": np.asarray(y_pred, dtype=np.float64)},
            )


# ---------------------------------------------------------------------------
# Transformer probe — cross-modality attention over per-modality token slots
# ---------------------------------------------------------------------------

class TransformerProbe(Probe):
    """Small transformer over per-modality token slots.

    ``space_meta`` is a list of ``(chunk_dim, count)`` groups that describe
    the layout of the flat input vector. Each group is reshaped to
    ``[B, count, chunk_dim]`` and per-dim-linearly projected to ``d_model``.
    Positional embedding is added across the concatenated token sequence
    (length = sum of group counts), a small transformer encoder mixes them,
    mean-pool → scalar/probit head.

    For single-token spaces (e.g. shared_mean) the attention degenerates and
    the model is effectively a deeper MLP — that's intentional, so the same
    architecture is comparable across all feature spaces.
    """
    name = "transformer"

    def __init__(self, kind: str, space_meta: list[tuple[int, int]],
                 d_model: int = 128, nhead: int = 4, num_layers: int = 2,
                 ffn_dim: int = 256, dropout: float = 0.2,
                 lr: float = 1e-3, weight_decay: float = 1e-4,
                 batch_size: int = 1024, max_epochs: int = 200,
                 patience: int = 15, val_fraction: float = 0.1, seed: int = 0,
                 quantiles: Optional[list] = None):
        if kind not in ("regression", "classification"):
            raise ValueError(kind)
        if not space_meta:
            raise ValueError("TransformerProbe requires non-empty space_meta")
        if quantiles is not None and kind != "regression":
            raise ValueError("quantiles only supported for regression")
        self.kind = kind
        self.space_meta = [(int(d), int(n)) for d, n in space_meta]
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.ffn_dim = ffn_dim
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.seed = seed
        self.quantiles = list(quantiles) if quantiles is not None else None
        self._model = None
        self._x_mean = self._x_std = self._y_mean = self._y_std = None

    @property
    def _out_dim(self) -> int:
        return len(self.quantiles) if self.quantiles else 1

    @property
    def _median_idx(self) -> int:
        if not self.quantiles:
            return 0
        return int(np.argmin([abs(q - 0.5) for q in self.quantiles]))

    def _build(self, d_in: int):
        import torch
        import torch.nn as nn

        expected = sum(d * n for d, n in self.space_meta)
        if expected != d_in:
            raise ValueError(
                f"space_meta total {expected} != input dim {d_in}")

        n_tokens = sum(n for _, n in self.space_meta)
        unique_dims = sorted({d for d, _ in self.space_meta})
        groups = list(self.space_meta)
        d_model = self.d_model
        dropout = self.dropout
        out_dim = self._out_dim

        class TxModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.projs = nn.ModuleDict(
                    {str(d): nn.Linear(d, d_model) for d in unique_dims})
                self.pos_emb = nn.Parameter(torch.randn(n_tokens, d_model) * 0.02)
                enc_layer = nn.TransformerEncoderLayer(
                    d_model=d_model, nhead=4 if d_model % 4 == 0 else 2,
                    dim_feedforward=256, dropout=dropout,
                    activation="gelu", batch_first=True, norm_first=True,
                )
                self.encoder = nn.TransformerEncoder(
                    enc_layer, num_layers=2, enable_nested_tensor=False)
                self.head = nn.Sequential(
                    nn.LayerNorm(d_model), nn.Linear(d_model, out_dim))
                self._groups = groups
                self._d_model = d_model
                self._out_dim = out_dim

            def forward(self, x):  # x: [B, sum(d*n)] → [B, out_dim]
                B = x.shape[0]
                tokens = []
                offset = 0
                for (d, n) in self._groups:
                    chunk = x[:, offset:offset + d * n].view(B, n, d)
                    tokens.append(self.projs[str(d)](chunk))  # [B, n, d_model]
                    offset += d * n
                x_tok = torch.cat(tokens, dim=1)  # [B, M, d_model]
                x_tok = x_tok + self.pos_emb.unsqueeze(0)
                z = self.encoder(x_tok)  # [B, M, d_model]
                return self.head(z.mean(dim=1))  # [B, out_dim]

        return TxModel()

    def _loss_fn(self):
        """reduction='none' loss; the training loop applies the (weighted)
        mean. See MLPProbe._loss_fn for the same pattern + the CQR-vs-
        QuantileLoss bug detail."""
        import torch.nn as nn
        if self.kind == "classification":
            return nn.BCEWithLogitsLoss(reduction='none')
        if self.quantiles is not None:
            from nn.optim import CQR
            return CQR(quantiles=self.quantiles, reduction='none')
        return nn.MSELoss(reduction='none')

    def _per_sample_loss(self, model, xb, yb, loss_fn):
        out = model(xb)  # always [B, out_dim]
        if self.kind == "regression" and self.quantiles is not None:
            pred = out.view(out.shape[0], 1, self._out_dim)
            target = yb.view(-1, 1)
            return loss_fn(pred, target).sum(dim=(-2, -1))  # [B]
        return loss_fn(out.squeeze(-1), yb)

    @staticmethod
    def _weighted_mean(per_sample, wb):
        if wb is None:
            return per_sample.mean()
        return (per_sample * wb).sum() / wb.sum().clamp(min=1e-6)

    def fit(self, X_tr: np.ndarray, y_tr: np.ndarray,
            sample_weights: Optional[np.ndarray] = None) -> None:
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(self.seed)
        rng = np.random.RandomState(self.seed)

        X = np.asarray(X_tr, dtype=np.float32)
        y = np.asarray(y_tr, dtype=np.float32)
        n = len(X)

        idx = rng.permutation(n)
        n_val = max(1, int(n * self.val_fraction))
        val_idx, tr_idx = idx[:n_val], idx[n_val:]

        self._x_mean = X.mean(0, keepdims=True)
        self._x_std = X.std(0, keepdims=True) + 1e-6
        Xn = (X - self._x_mean) / self._x_std

        if self.kind == "regression":
            self._y_mean = float(y[tr_idx].mean())
            self._y_std = float(y[tr_idx].std() + 1e-6)
            y_t = (y - self._y_mean) / self._y_std
        else:
            self._y_mean = 0.0
            self._y_std = 1.0
            y_t = y

        loss_fn = self._loss_fn()

        Xn_t = torch.from_numpy(Xn).to(device)
        y_t_t = torch.from_numpy(y_t.astype(np.float32)).to(device)

        if sample_weights is not None:
            w_arr = np.asarray(sample_weights, dtype=np.float32)
            if w_arr.shape[0] != n:
                raise ValueError(
                    f"sample_weights len {w_arr.shape[0]} != X len {n}")
            w_t = torch.from_numpy(w_arr).to(device)
            train_ds = TensorDataset(Xn_t[tr_idx], y_t_t[tr_idx], w_t[tr_idx])
            val_w = w_t[val_idx]
        else:
            train_ds = TensorDataset(Xn_t[tr_idx], y_t_t[tr_idx])
            val_w = None
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)
        val_X, val_y = Xn_t[val_idx], y_t_t[val_idx]

        model = self._build(X.shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr,
                                weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.max_epochs)

        best_val = float("inf")
        best_state = None
        patience_ct = 0
        for epoch in range(self.max_epochs):
            model.train()
            for batch in train_loader:
                if len(batch) == 3:
                    xb, yb, wb = batch
                else:
                    xb, yb = batch; wb = None
                opt.zero_grad()
                per_sample = self._per_sample_loss(model, xb, yb, loss_fn)
                loss = self._weighted_mean(per_sample, wb)
                loss.backward()
                opt.step()
            sched.step()
            model.eval()
            with torch.no_grad():
                per_sample_val = self._per_sample_loss(model, val_X, val_y, loss_fn)
                val_loss = float(self._weighted_mean(per_sample_val, val_w).item())
            if val_loss < best_val - 1e-5:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                patience_ct = 0
            else:
                patience_ct += 1
                if patience_ct >= self.patience:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        self._model = model
        self._device = device
        self._n_train = len(tr_idx)
        self._best_val_loss = best_val
        self._stopped_epoch = epoch
        self._weighted_loss = sample_weights is not None

    def _raw_predict(self, X_te: np.ndarray) -> np.ndarray:
        import torch
        assert self._model is not None, "fit() before predict()"
        Xn = (np.asarray(X_te, dtype=np.float32) - self._x_mean) / self._x_std
        self._model.eval()
        with torch.no_grad():
            X_t = torch.from_numpy(Xn).to(self._device)
            out = self._model(X_t).cpu().numpy()
        if self.kind == "regression":
            if self.quantiles is not None:
                return out.reshape(-1, self._out_dim) * self._y_std + self._y_mean
            return out.squeeze(-1) * self._y_std + self._y_mean
        return 1.0 / (1.0 + np.exp(-out.squeeze(-1)))

    def predict(self, X_te: np.ndarray) -> np.ndarray:
        out = self._raw_predict(X_te)
        if self.kind == "regression" and self.quantiles is not None:
            return out[:, self._median_idx]
        return out

    def predict_quantiles(self, X_te: np.ndarray) -> np.ndarray:
        if self.kind != "regression" or self.quantiles is None:
            raise RuntimeError("predict_quantiles requires a quantile-Transformer")
        return self._raw_predict(X_te)

    def score(self, X_te: np.ndarray, y_te: np.ndarray) -> ProbeResult:
        y_pred = self.predict(X_te)
        extra = {
            "best_val_loss": float(self._best_val_loss),
            "stopped_epoch": int(self._stopped_epoch),
            "n_tokens": int(sum(n for _, n in self.space_meta)),
            "d_model": int(self.d_model),
        }
        if self.kind == "regression":
            m = regression_scores(y_te, y_pred)
            lo, hi = bootstrap_ci(r2_score, np.asarray(y_te), np.asarray(y_pred))
            m["R2_ci_lo"] = lo; m["R2_ci_hi"] = hi
            return ProbeResult(
                name=self.name, kind=self.kind,
                n_train=self._n_train, n_test=len(X_te),
                metrics=m, extra=extra,
                predictions={"y_true": np.asarray(y_te, dtype=np.float64),
                              "y_pred": np.asarray(y_pred, dtype=np.float64)},
            )
        else:
            m = classification_scores(y_te, y_pred)
            from sklearn.metrics import roc_auc_score
            lo, hi = bootstrap_ci(
                lambda yt, yp: roc_auc_score(yt, yp) if len(np.unique(yt)) > 1 else float("nan"),
                np.asarray(y_te), y_pred,
            )
            m["roc_auc_ci_lo"] = lo; m["roc_auc_ci_hi"] = hi
            return ProbeResult(
                name=self.name, kind=self.kind,
                n_train=self._n_train, n_test=len(X_te),
                metrics=m, extra=extra,
                predictions={"y_true": np.asarray(y_te, dtype=np.int32),
                              "y_score": np.asarray(y_pred, dtype=np.float64)},
            )


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

REGRESSION_PROBES: dict[str, type[Probe]] = {
    "ridge":       RidgeProbe,
    "mlp":         MLPProbe,
    "transformer": TransformerProbe,
}

CLASSIFICATION_PROBES: dict[str, type[Probe]] = {
    "logistic":    LogisticProbe,
    "mlp":         MLPProbe,
    "transformer": TransformerProbe,
}


def make_probe(name: str, kind: str,
               space_meta: list[tuple[int, int]] | None = None,
               quantiles: Optional[list] = None,
               modality_dropout: Optional[dict] = None) -> Probe:
    if kind == "regression":
        if name not in REGRESSION_PROBES:
            raise KeyError(f"unknown regression probe {name!r}")
        cls = REGRESSION_PROBES[name]
        if cls is TransformerProbe:
            return cls(kind="regression", space_meta=space_meta,
                       quantiles=quantiles)
        if cls is MLPProbe:
            return cls(kind="regression", quantiles=quantiles,
                       modality_dropout=modality_dropout)
        # Ridge cannot do quantiles — caller falls back to point estimate.
        return cls()
    if kind == "classification":
        if name not in CLASSIFICATION_PROBES:
            raise KeyError(f"unknown classification probe {name!r}")
        cls = CLASSIFICATION_PROBES[name]
        if cls is TransformerProbe:
            return cls(kind="classification", space_meta=space_meta)
        if cls is MLPProbe:
            return cls(kind="classification")
        return cls()
    raise ValueError(kind)


# ---------------------------------------------------------------------------
# Uncertainty quantification — CQR (regression), isotonic + conformal (cls)
# ---------------------------------------------------------------------------

def cqr_calibrate_and_predict(probe, X_cal: np.ndarray, y_cal: np.ndarray,
                              X_te: np.ndarray,
                              quantiles: list) -> dict:
    """Apply split CQR to a fitted quantile probe.

    Returns a dict with raw quantile predictions, conformity scores, the
    conformalized quantile predictions, and the per-pair pre/post coverage
    + mean width on the held-out test set (the test set is also returned so
    the caller can pair it with the calibrated bands for plotting).
    """
    from nn.optim import CQR
    cqr = CQR(quantiles=quantiles, reduction='none')

    preds_cal = probe.predict_quantiles(X_cal)            # [n_cal, n_q]
    preds_te = probe.predict_quantiles(X_te)              # [n_te, n_q]
    preds_cal3 = preds_cal[:, None, :]                    # [n_cal, 1, n_q]
    preds_te3 = preds_te[:, None, :]
    y_cal2 = np.asarray(y_cal, dtype=np.float64)[:, None]

    conformity = cqr.calc_conformity_scores(preds_cal3, y_cal2)  # [n_cal,1,n_pairs]
    preds_te_cqr3 = cqr.predict(preds_te3, conformity)
    preds_te_cqr = preds_te_cqr3[:, 0, :]                 # [n_te, n_q]

    return {
        "quantiles": list(quantiles),
        "preds_test_raw": preds_te,        # [n_te, n_q]
        "preds_test_cqr": preds_te_cqr,    # [n_te, n_q]
        "conformity": conformity[:, 0, :], # [n_cal, n_pairs]
    }


def cqr_evaluate(preds_q: np.ndarray, y_te: np.ndarray,
                 quantiles: list) -> dict:
    """Empirical coverage + mean width for each (low, high) quantile pair."""
    y_te = np.asarray(y_te, dtype=np.float64)
    n_q = preds_q.shape[1]
    n_pairs = n_q // 2
    pairs = []
    for i in range(n_pairs):
        q_lo = quantiles[i]
        q_hi = quantiles[-(i + 1)]
        lo = preds_q[:, i]
        hi = preds_q[:, -(i + 1)]
        cov = float(np.mean((y_te >= lo) & (y_te <= hi)))
        width = float(np.mean(np.clip(hi - lo, 0, None)))
        pairs.append({
            "q_lo": float(q_lo), "q_hi": float(q_hi),
            "nominal": float(q_hi - q_lo),
            "coverage": cov, "mean_width": width,
        })
    return {"pairs": pairs}


def _bin_calibration(y_true: np.ndarray, y_prob: np.ndarray,
                     n_bins: int = 15) -> dict:
    """Equal-width reliability bins + ECE."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers, bin_acc, bin_conf, bin_count = [], [], [], []
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        m = int(mask.sum())
        if m == 0:
            continue
        acc = float(y_true[mask].mean())
        conf = float(y_prob[mask].mean())
        bin_centers.append(0.5 * (lo + hi))
        bin_acc.append(acc); bin_conf.append(conf); bin_count.append(m)
        ece += (m / n) * abs(acc - conf)
    return {
        "ece": float(ece),
        "bin_centers": np.asarray(bin_centers, dtype=np.float64),
        "bin_acc": np.asarray(bin_acc, dtype=np.float64),
        "bin_conf": np.asarray(bin_conf, dtype=np.float64),
        "bin_count": np.asarray(bin_count, dtype=np.int64),
    }


def calibrate_probabilities(p_cal: np.ndarray, y_cal: np.ndarray,
                            p_te: np.ndarray) -> np.ndarray:
    """Isotonic recalibration. Fit on cal, apply to test."""
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(out_of_bounds='clip', y_min=0.0, y_max=1.0)
    iso.fit(np.asarray(p_cal, dtype=np.float64),
            np.asarray(y_cal, dtype=np.float64))
    return iso.predict(np.asarray(p_te, dtype=np.float64))


def conformal_binary_sets(p_cal_calibrated: np.ndarray,
                          y_cal: np.ndarray,
                          p_te_calibrated: np.ndarray,
                          alpha: float = 0.1) -> dict:
    """Split-conformal prediction sets for binary classification.

    Non-conformity score for class c at x: ``s(x, c) = 1 - p̂(c | x)``.
    The threshold τ is the ``ceil((n_cal+1)(1-α)) / n_cal``-quantile of
    cal-set non-conformities for the true label, giving a finite-sample-
    valid (1-α) coverage guarantee. Test set membership: include class c
    iff ``1 - p̂(c | x) ≤ τ``.

    Returns
    -------
    dict with keys ``tau``, ``contains_0``, ``contains_1`` (bool arrays
    over the test set), ``set_size`` (int array in {0,1,2}),
    ``empirical_coverage`` (computed against the test labels when supplied
    later — left to the caller via ``conformal_evaluate``).
    """
    p_cal = np.asarray(p_cal_calibrated, dtype=np.float64)
    p_te = np.asarray(p_te_calibrated, dtype=np.float64)
    y_cal = np.asarray(y_cal, dtype=np.int32)
    n_cal = len(p_cal)

    # Non-conformity on cal: 1 - p̂(y_cal | x_cal). p̂(0|x)=1-p, p̂(1|x)=p.
    p_true = np.where(y_cal == 1, p_cal, 1.0 - p_cal)
    s_cal = 1.0 - p_true

    # Finite-sample-corrected quantile.
    q_level = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
    tau = float(np.quantile(s_cal, q_level, method='higher'))

    contains_0 = (1.0 - (1.0 - p_te) <= tau)   # p_te ≤ tau
    contains_1 = (1.0 - p_te <= tau)            # p_te ≥ 1 - tau
    set_size = contains_0.astype(np.int32) + contains_1.astype(np.int32)
    return {
        "alpha": float(alpha),
        "tau": tau,
        "contains_0": contains_0,
        "contains_1": contains_1,
        "set_size": set_size,
    }


def conformal_evaluate(conf: dict, y_te: np.ndarray) -> dict:
    """Coverage + set-size distribution for a conformal-set result."""
    y_te = np.asarray(y_te, dtype=np.int32)
    contains_y = np.where(y_te == 1, conf["contains_1"], conf["contains_0"])
    size = conf["set_size"]
    n = len(y_te)
    return {
        "alpha": conf["alpha"],
        "tau": conf["tau"],
        "empirical_coverage": float(contains_y.mean()),
        "frac_empty":     float((size == 0).mean()),
        "frac_singleton": float((size == 1).mean()),
        "frac_both":      float((size == 2).mean()),
        "n_test": int(n),
    }
