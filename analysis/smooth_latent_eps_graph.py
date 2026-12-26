"""Training-graph Dirichlet energy on the sky-test dumps: did the no-smooth runs build the
(Teff, logg) graph of L_smooth on their own?

Per run: the exact training loss `_eps_kernel_smoothness` (alignment/options/option_c.py, eps_alpha1), copied to
numpy, on batches of 256 test stars. eps, the min-max coordinates c and the density q are read from the density
artifact the runs were trained with. z = mean of the shared tokens over the present slots, as in the loss.
Reported: E (the loss value), E on the same batches with (c, q) permuted across stars, and their ratio. The
ratio is the scale-free number; E alone depends on the token scale of the arm.

Batches are uniform random draws of test stars with finite c and q, not the training
sampler's measure. N_BATCH batches, same draws for every run.

    python analysis/smooth_latent_eps_graph.py --out DIR --run arm:seed:RUN ...
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from analysis.smooth_latent_compare import SLOTS, load   # noqa: E402
from util.paths import FAME_OUT  # noqa: E402

DENSITY = Path(FAME_OUT) / "multimodal_alignment/labeled_datasets/smooth_density_fame_count10eps.npz"
B, N_BATCH = 256, 2000


def energy(s, c, q, eps):
    D2 = ((c[:, None] - c[None]) ** 2).sum(-1)
    K = np.exp(-D2 / (2 * eps * eps)) * (D2 < (3 * eps) ** 2)
    np.fill_diagonal(K, 0.0)
    nbr = (K > 0).sum(1)
    K = K / (q[:, None] * q[None])
    S2 = ((s[:, None] - s[None]) ** 2).sum(-1)
    return (K * S2).sum() / (s.shape[1] * max(K.sum(), 1e-8)), nbr.mean(), (nbr == 0).mean()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d = np.load(DENSITY)
    eps = float(d["eps"]); order = np.argsort(d["star_ids"]); tid = d["star_ids"][order]
    rows, batches = [], None
    for spec in a.run:
        arm, seed, run = spec.split(":", 2)
        fe = load(run)
        if batches is None:
            ids = fe["ids"]
            pos = np.clip(np.searchsorted(tid, ids), 0, len(tid) - 1)
            hit = tid[pos] == ids
            c = np.where(hit[:, None], d["c"][order][pos], np.nan).astype(np.float64)
            q = np.where(hit, d["q"][order][pos], np.nan).astype(np.float64)
            ok = np.where(np.isfinite(c).all(1) & np.isfinite(q))[0]
            rng = np.random.default_rng(0)
            batches = [rng.choice(ok, B, replace=False) for _ in range(N_BATCH)]
            perms = [rng.permutation(B) for _ in range(N_BATCH)]
            print(f"eps {eps:.6f}; test stars {len(ids):,}, in density table {int(hit.sum()):,}, usable {len(ok):,}", flush=True)
        assert np.array_equal(fe["ids"], ids)
        cnt = sum(fe["M"][m] for m in SLOTS)[:, None]
        z = (sum(np.where(fe["M"][m][:, None], fe["S"][m], 0.0) for m in SLOTS) / np.maximum(cnt, 1)).astype(np.float64)
        dev = float(np.abs(z - fe["shared"]).max())
        E, Ep, nb, zf = [], [], [], []
        for b, p in zip(batches, perms):
            e, n, f = energy(z[b], c[b], q[b], eps)
            E.append(e); nb.append(n); zf.append(f)
            Ep.append(energy(z[b], c[b][p], q[b][p], eps)[0])
        rows.append(dict(arm=arm, seed=seed, E=np.mean(E), E_perm=np.mean(Ep), ratio=np.mean(E) / np.mean(Ep),
                         mean_nbr=np.mean(nb), zero_nbr_frac=np.mean(zf), pooled_vs_dump_maxdiff=dev))
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(out / "eps_graph.csv", index=False)
    T = pd.DataFrame(rows)
    print(T.to_string(), "\n\n", T.groupby("arm")[["E", "E_perm", "ratio"]].agg(["mean", "min", "max"]).to_string(), flush=True)


if __name__ == "__main__":
    main()
