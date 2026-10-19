"""Shared flexible ("mode-mixture") modality dropout — train like you test.

Extracted from abundance_multitask.train_multitask.drop_masks (the recipe that
took single-modality N R² 0.075 -> 0.40 by making reduced-modality inputs
in-distribution). Used by the catalog-head retrains so every head is valid on
the n>=1 population, where 90% of stars are single-modality.

Modes (mixture over the batch, u ~ U(0,1)):
  p_none    keep all present modalities (the >=2-mod training default)
  p_hr      drop {apogee, galah}            (high-res spectroscopy absent)
  p_all     drop {apogee, galah, lamost}    (no spectroscopy at all)
  p_single  keep exactly ONE present modality (unimodal stars' regime)
  remainder random independent subset (per-modality drop prob q_rand, >=1 kept)

Two interfaces:
  * FlexDropout.torch_masks(mask, device)  -- mutates the RawStore torch mask
    dict in place (transformer trainers: age/activity/inclination trunks).
  * FlexDropout.numpy_keep(pres, rng)      -- [B, M] bool keep matrix from a
    [B, M] presence matrix (XGB heads: augment training rows by zeroing the
    dropped modalities' feature blocks + presence bits).
"""
from __future__ import annotations

import numpy as np

SPECTRO_HR = ["apogee", "galah"]
SPECTRO_ALL = ["apogee", "galah", "lamost"]


class FlexDropout:
    def __init__(self, mods, *, p_none=0.20, p_hr=0.20, p_all=0.25,
                 p_single=0.20, q_rand=0.5):
        assert p_none + p_hr + p_all + p_single <= 1.0 + 1e-9
        self.mods = list(mods)
        self.p_none, self.p_hr = float(p_none), float(p_hr)
        self.p_all, self.p_single = float(p_all), float(p_single)
        self.q_rand = float(q_rand)
        self.mi = {m: i for i, m in enumerate(self.mods)}

    # ------------------------------------------------------------- torch path
    def torch_masks(self, mask: dict, device) -> None:
        """In-place mode-mixture drop on a {mod: BoolTensor[B]} mask dict."""
        import torch
        mods = self.mods
        pres = torch.stack([mask[m] for m in mods], dim=1)      # [B, M]
        B = pres.shape[0]
        keep = pres.clone()
        u = torch.rand(B, device=device)
        c1 = self.p_none; c2 = c1 + self.p_hr
        c3 = c2 + self.p_all; c4 = c3 + self.p_single

        sel_hr = (u >= c1) & (u < c2)
        for m in SPECTRO_HR:
            if m in self.mi:
                keep[sel_hr, self.mi[m]] = False
        sel_all = (u >= c2) & (u < c3)
        for m in SPECTRO_ALL:
            if m in self.mi:
                keep[sel_all, self.mi[m]] = False

        noise = torch.rand(B, len(mods), device=device)
        noise[~pres] = -1.0
        onehot = torch.zeros_like(pres).scatter_(
            1, noise.argmax(dim=1)[:, None], True) & pres

        sel_single = (u >= c3) & (u < c4)
        keep[sel_single] = onehot[sel_single]

        sel_rand = u >= c4
        if bool(sel_rand.any()):
            drop = torch.rand(B, len(mods), device=device) < self.q_rand
            keep[sel_rand] = keep[sel_rand] & ~drop[sel_rand]
        # never empty a star that had something
        empty = (keep.sum(1) == 0) & (pres.sum(1) > 0)
        keep[empty] = onehot[empty]

        for m in mods:
            mask[m] = keep[:, self.mi[m]]

    # ------------------------------------------------------------- numpy path
    def numpy_keep(self, pres: np.ndarray, rng: np.random.RandomState
                   ) -> np.ndarray:
        """[B, M] presence -> [B, M] keep, same mixture. For XGB augmentation."""
        pres = np.asarray(pres, bool)
        B, M = pres.shape
        assert M == len(self.mods)
        keep = pres.copy()
        u = rng.rand(B)
        c1 = self.p_none; c2 = c1 + self.p_hr
        c3 = c2 + self.p_all; c4 = c3 + self.p_single

        sel_hr = (u >= c1) & (u < c2)
        for m in SPECTRO_HR:
            if m in self.mi:
                keep[sel_hr, self.mi[m]] = False
        sel_all = (u >= c2) & (u < c3)
        for m in SPECTRO_ALL:
            if m in self.mi:
                keep[sel_all, self.mi[m]] = False

        noise = rng.rand(B, M)
        noise[~pres] = -1.0
        onehot = np.zeros_like(pres)
        onehot[np.arange(B), noise.argmax(axis=1)] = True
        onehot &= pres

        sel_single = (u >= c3) & (u < c4)
        keep[sel_single] = onehot[sel_single]

        sel_rand = u >= c4
        if sel_rand.any():
            drop = rng.rand(B, M) < self.q_rand
            keep[sel_rand] = keep[sel_rand] & ~drop[sel_rand]
        empty = (keep.sum(1) == 0) & (pres.sum(1) > 0)
        keep[empty] = onehot[empty]
        return keep


def augment_rows_zero_blocks(X, y, fit, pres_fit, block_dims, fd, rng,
                             n_copies=1, presence_cols=None):
    """XGB-head flex augmentation: append ``n_copies`` mode-mixture-dropped
    copies of the fit rows to ``X``/``y`` and return (X_aug, y_aug, fit_aug).

    The first ``sum(block_dims)`` columns of X must be the per-modality z_i
    blocks in ``fd.mods`` order (the zi_flat convention); a dropped modality's
    block is zeroed — bit-identical to natural absence. ``presence_cols``
    (optional, [M] col indices) are overwritten with the keep bits for feature
    layouts that carry explicit presence flags (age zi_flat). cal/te indices
    stay valid because augmented rows are appended at the END."""
    X = np.asarray(X)
    offs = np.concatenate([[0], np.cumsum(block_dims)]).astype(int)
    chunks_X, chunks_y = [], []
    for _ in range(int(n_copies)):
        keep = fd.numpy_keep(pres_fit, rng)
        Xa = X[fit].copy()
        for j in range(len(block_dims)):
            Xa[~keep[:, j], offs[j]:offs[j + 1]] = 0.0
        if presence_cols is not None:
            Xa[:, np.asarray(presence_cols, int)] = keep.astype(X.dtype)
        chunks_X.append(Xa)
        chunks_y.append(np.asarray(y)[fit])
    X_aug = np.concatenate([X] + chunks_X, axis=0)
    y_aug = np.concatenate([np.asarray(y)] + chunks_y, axis=0)
    fit_aug = np.concatenate(
        [np.asarray(fit, dtype=np.int64),
         len(X) + np.arange(len(fit) * int(n_copies), dtype=np.int64)])
    return X_aug, y_aug, fit_aug


def add_flex_args(ap):
    """Attach the standard mixture knobs to an argparse parser."""
    ap.add_argument("--flex-dropout", action="store_true",
                    help="Enable mode-mixture modality dropout during training "
                         "(none/drop-HR/drop-all-spectro/keep-one/random-subset) "
                         "so the head is valid on any modality subset incl. "
                         "unimodal n>=1 stars.")
    ap.add_argument("--p-none", type=float, default=0.20)
    ap.add_argument("--p-hr", type=float, default=0.20)
    ap.add_argument("--p-all", type=float, default=0.25)
    ap.add_argument("--p-single", type=float, default=0.20)
    ap.add_argument("--q-rand", type=float, default=0.5)
    ap.add_argument("--flex-copies", type=int, default=1,
                    help="XGB heads only: how many dropped copies of each "
                         "training row to append (augmentation).")


def from_args(args, mods):
    if not getattr(args, "flex_dropout", False):
        return None
    return FlexDropout(mods, p_none=args.p_none, p_hr=args.p_hr,
                       p_all=args.p_all, p_single=args.p_single,
                       q_rand=args.q_rand)
