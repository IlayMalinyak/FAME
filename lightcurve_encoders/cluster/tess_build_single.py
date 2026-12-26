"""Single-sector TESS stars for search_tess.py, from the TESS cache extras
(data_tess/spectra_hf/neural_processes/data_real/tess/cache_extras/single): Tmag < 16 stars with one sector, in the cache's format.
Kept: the train side and the val half that the leak-free CausalFM runs validate on (seed-1234 permutation of the
Tmag < 16 val frame, as cluster/tess_build.py; the other val half is not written). Dropped: status != 1, all-zero
rows (no usable flux), non-positive median, stars already in data_tess/meta.csv.

  data_tess/single_flux.npy   float16 [n, 1000]  channel 0 (unit std)
  data_tess/single_stats.npy  float32 [n, 2]     mean and std of flux / median - 1: relative flux = flux * std + mean
  data_tess/single_mask.npy   uint8 [n, 125]     bit-packed, True = not a measured cadence (np.unpackbits(axis=1))
  data_tess/single_meta.csv   TIC, side, sector, Tmag
"""
import os, sys, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{HERE}/data_tess"
sys.path.insert(0, os.path.dirname(HERE))
from util.paths import FAME_DATA, FAME_OUT  # noqa: E402
SRC = f"{OUT}/spectra_hf/neural_processes/data_real/tess/cache_extras/single"
DFS = os.environ.get("TESS_DFS_CACHE", f"{FAME_DATA}/tess_dfs_cache") + "/dfs_seed1234_filter0_nall_sky_v1_"
SKY = os.environ.get("FAME_SKY_SPLIT", f"{FAME_OUT}/cache_splits/sky_v1") + "/tess.parquet"
t0 = time.time()
assert not os.path.exists(f"{OUT}/single_flux.npy")
ix = pd.read_parquet(f"{SRC}/index.parquet")
stt = pd.read_parquet(f"{SRC}/stats.parquet")
D = np.load(f"{SRC}/data_ch0.npy", mmap_mode="r")
M = np.load(f"{SRC}/mask_packed.npy", mmap_mode="r")
assert len(ix) == len(stt) == len(D) == len(M) == 1477992 and D.shape[1] == 1000 and M.shape[1] == 125
assert (ix.row.to_numpy() == np.arange(len(ix))).all() and (stt.row.to_numpy() == np.arange(len(ix))).all()
print(f"[rows] file: {ix.side.value_counts().to_dict()}, status {stt.status.value_counts().to_dict()}", flush=True)

va = pd.read_parquet(DFS + "val.parquet", columns=["TIC", "Tmag"])
va = va[va.Tmag < 16.0]
perm = np.random.RandomState(1234).permutation(len(va))
assert len(va) == 167925 and len(perm) // 2 == 83962
half = set(va.TIC.iloc[np.sort(perm[len(va) // 2:])].astype(np.int64))
other = set(va.TIC.iloc[np.sort(perm[:len(va) // 2])].astype(np.int64))
tic = ix.TIC.astype(np.int64).to_numpy()
in_half, in_other = np.isin(tic, list(half)), np.isin(tic, list(other))
sky = pd.read_parquet(SKY, columns=["id", "side"])
side = pd.Series(sky.side.to_numpy(), index=sky.id.to_numpy()).reindex(tic).fillna("not_in_table").to_numpy()
assert (side == ix.side.to_numpy()).all(), pd.crosstab(ix.side, side).to_dict()
keep = (ix.side.to_numpy() == "train") | ((ix.side.to_numpy() == "val") & in_half & ~in_other)
print(f"[rows] val stars: {int((ix.side == 'val').sum())}, in the val half {int(((ix.side == 'val') & in_half & ~in_other).sum())} (the rest are not written)", flush=True)
multi = pd.read_csv(f"{OUT}/meta.csv", usecols=["TIC"]).TIC.to_numpy()
dupm = np.isin(tic, multi)
dup = pd.Series(tic).duplicated().to_numpy()
med, mean, std = (stt[c].to_numpy(np.float64) for c in ("median", "mean", "std"))
good = (stt.status.to_numpy() == 1) & np.isfinite(med) & (med > 0) & np.isfinite(mean) & np.isfinite(std) & (std > 0)
print(f"[rows] of the kept sides: in the multi-sector set {int((keep & dupm).sum())}, repeated TIC {int((keep & dup).sum())}, bad status / median / std {int((keep & ~good).sum())}", flush=True)
keep &= ~dupm & ~dup & good
rows = np.flatnonzero(keep)
X = np.empty((len(rows), 1000), np.float16)
zero = np.zeros(len(rows), bool)
for s in range(0, len(rows), 50000):
    x = np.asarray(D[rows[s:s + 50000]])
    zero[s:s + 50000] = ~np.isfinite(x).all(1) | (np.abs(x).sum(1) == 0)
    X[s:s + 50000] = x
    if s % 400000 == 0:
        print(f"[read] {s} / {len(rows)} ({time.time() - t0:.0f}s)", flush=True)
mk = np.asarray(M[rows])
frac = np.unpackbits(mk[:20000], axis=1).mean(1)
print(f"[rows] all-zero or non-finite flux: {int(zero.sum())}; masked fraction (first 20000 kept): mean {frac.mean():.3f}, > 0.5: {(frac > 0.5).mean():.4f}", flush=True)
ok = ~zero
rows, X, mk = rows[ok], X[ok], mk[ok]
S = np.stack([mean[rows] / med[rows] - 1, std[rows] / med[rows]], 1).astype(np.float32)
assert np.isfinite(S).all()
meta = ix.iloc[rows][["TIC", "side", "sector", "Tmag"]].reset_index(drop=True)
np.save(f"{OUT}/single_stats.npy", S); np.save(f"{OUT}/single_mask.npy", mk)
meta.to_csv(f"{OUT}/single_meta.csv", index=False)
np.save(f"{OUT}/single_flux.tmp.npy", X); os.replace(f"{OUT}/single_flux.tmp.npy", f"{OUT}/single_flux.npy")
print(f"[stats] std_rel percentiles 1/50/99: {np.percentile(S[:, 1], [1, 50, 99])}", flush=True)
print(f"[done] {len(meta)} single-sector stars: {meta.side.value_counts().to_dict()}, {time.time() - t0:.0f}s", flush=True)
