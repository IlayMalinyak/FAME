"""Loader for the precomputed sampling density q used by the alpha=1
smoothness prior and the uniform-measure VICReg statistics.

The artifact is written by `scripts/precompute_smooth_density.py`. q is a
FIXED input: this module only ever builds plain tensors (requires_grad=False)
and never participates in autograd.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class SmoothDensityTable:
    """{gaia_source_id -> q} with a neutral fallback for unknown / label-less
    stars (q = 1.0, i.e. the weighted mean). Counts every fallback so the
    training log can report the fraction."""

    def __init__(self, path: str | Path):
        path = Path(path)
        d = np.load(path)
        ids = d["star_ids"].astype(np.int64)
        q = d["q"].astype(np.float32)
        self.eps = float(d["eps"])
        self.path = str(path)
        finite = np.isfinite(q)
        self._q = {int(i): float(v) for i, v in zip(ids[finite], q[finite])}
        self.n_table = int(finite.sum())
        self.n_nan = int((~finite).sum())
        self.n_lookups = 0
        self.n_fallback = 0

    def lookup(self, star_ids, device=None) -> torch.Tensor:
        """q for a batch of star ids; 1.0 where unknown. Plain float32
        tensor, no grad."""
        out = np.ones(len(star_ids), np.float32)
        miss = 0
        for i, sid in enumerate(star_ids):
            v = self._q.get(int(sid))
            if v is None:
                miss += 1
            else:
                out[i] = v
        self.n_lookups += len(star_ids)
        self.n_fallback += miss
        t = torch.from_numpy(out)
        if device is not None:
            t = t.to(device, non_blocking=True)
        return t.detach().requires_grad_(False)

    @property
    def fallback_fraction(self) -> float:
        return self.n_fallback / max(self.n_lookups, 1)

    def __repr__(self) -> str:
        return (f"SmoothDensityTable({self.path}: {self.n_table:,} stars, "
                f"{self.n_nan:,} NaN, eps={self.eps:.5f})")


class SmoothGraphTable:
    """Per-star graph coordinates for the label-free smoothness controls
    (smooth_graph == "table_alpha1"), written by
    `scripts/precompute_graph_tables.py`.

    The artifact holds one or more BLOCKS. Block b carries, for every star of
    the training draw (train + val):
        c_<b>  [N, d_b] float32  graph coordinates (NaN row = star not in b)
        q_<b>  [N]      float32  sampler-measure density of block b at eps_b,
                                 normalised to measure-weighted mean 1
        eps_<b> scalar           the block's fixed Gaussian bandwidth
    Two stars are joined by block b only if BOTH have finite c_<b>; the loss
    sums the alpha=1 kernels of all blocks the pair shares.

        "perm"  : one block = FAME's (teff, logg) coordinates PERMUTED across
                  stars (q recomputed on the permuted cloud, eps = FAME's)
        "zi_*"  : one block per modality = PCA of the frozen unimodal encoder
                  token z_i (the model's own input), per-block eps / q

    Everything is a fixed input (no grad). Stars absent from the table get a
    NaN row in every block, i.e. no edges (counted as a fallback).
    """

    def __init__(self, path: str | Path):
        path = Path(path)
        d = np.load(path, allow_pickle=False)
        self.path = str(path)
        self.kind = str(d["kind"])
        self.blocks = [str(b) for b in d["blocks"]]
        ids = d["star_ids"].astype(np.int64)
        self._row = {int(s): i for i, s in enumerate(ids)}
        self.c = {b: torch.from_numpy(d[f"c_{b}"].astype(np.float32))
                  for b in self.blocks}
        self.q = {b: torch.from_numpy(d[f"q_{b}"].astype(np.float32))
                  for b in self.blocks}
        self.eps = {b: float(d[f"eps_{b}"]) for b in self.blocks}
        self.n_lookups = 0
        self.n_fallback = 0

    def lookup(self, star_ids, device=None) -> dict:
        """{block: (c [B,d_b], q [B], eps)}; NaN rows for unknown stars."""
        rows = np.array([self._row.get(int(s), -1) for s in star_ids])
        miss = rows < 0
        self.n_lookups += len(rows)
        self.n_fallback += int(miss.sum())
        idx = torch.from_numpy(np.where(miss, 0, rows))
        missing = torch.from_numpy(miss)
        out = {}
        for b in self.blocks:
            c = self.c[b][idx].clone()
            q = self.q[b][idx].clone()
            c[missing] = float("nan")
            q[missing] = float("nan")
            if device is not None:
                c = c.to(device, non_blocking=True)
                q = q.to(device, non_blocking=True)
            out[b] = (c, q, self.eps[b])
        return out

    @property
    def fallback_fraction(self) -> float:
        return self.n_fallback / max(self.n_lookups, 1)

    def __repr__(self) -> str:
        eps = ", ".join(f"{b}:{e:.4g}" for b, e in self.eps.items())
        return (f"SmoothGraphTable({self.path}: kind={self.kind}, "
                f"{len(self._row):,} stars, blocks/eps {{{eps}}})")
