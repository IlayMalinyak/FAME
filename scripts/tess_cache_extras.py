"""Per-row flux statistics and synthetic-cadence masks for the TESS transform cache.

Two modes, both writing into --out:

  stats   every row of the existing cache (index.parquet order). Writes
            stats.parquet  row, mean, std, median, status
            mask_packed.npy  uint8 [N, 125] = np.packbits(mask, axis=1); True = synthetic cadence
  single  single-sector stars with Tmag < 16 from the sky_v1 train and val frames. Writes the same two files plus
            index.parquet  row, TIC, side, sector, path, idx, Tmag
            data_ch0.npy   float32 [N, 1000] = cache channel 0, i.e. (x - mean) / std

mean / std / median are taken from the 1,000-cadence flux right before Normalize, exactly as Normalize computes
them (nanmean, nanstd with std < 1e-8 -> 1, nanmedian with |median| < 1e-8 -> 1). Cache channel 0 = (x - mean) / std,
channel 1 = x / median - 1.

Mask = cadences that are not a measured flux value:
  - padding (series shorter than 1,000 after resampling, filled with its median)
  - sigma-clip replacements (replaced by the median)
  - NaN set to 0 after resampling
  - resample grid points in a data gap.
    "In a gap" = the nearest kept (quality-passed) timestamp is more than one resample step (30 min)
    away; np.interp fills those linearly.

status: 1 ok, 2 read or processing failed (also too few cadences), 3 own replica != dataset._process (should never happen),
        4 (stats mode) recomputed channel 0 != cached channel 0 (max abs diff > 1e-3).
Resumable: rows with status != 0 are skipped on rerun.

    python scripts/tess_cache_extras.py stats  --out <dir> --init                      # create the files once
    python scripts/tess_cache_extras.py stats  --out <dir> --workers 58                 # one job, one node
    python scripts/tess_cache_extras.py single --out <dir> --workers 30
    python scripts/tess_cache_extras.py stats  --out <dir> --selftest 200     # no writes to <dir>; checks 200 rows
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import h5py
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset.tess_triplet import SELECTIVE_QUALITY_MASK, TessTripletDataset  # noqa: E402
from util.paths import FAME_DATA

CACHE = f"{FAME_DATA}/tess_transform_cache"
FRAMES = f"{FAME_DATA}/tess_dfs_cache/dfs_seed1234_filter0_nall_sky_v1_{{}}.parquet"
L, DT_MIN, EPS = 1000, 30.0, 1e-8
_DS = None


def read(path, idx):
    """TessTripletDataset._get_flux without its silent zeros fallback."""
    with h5py.File(path, "r") as f:
        t = np.asarray(f["time"][idx], dtype=np.float64)
        key = next(k for k in TessTripletDataset.FLUX_KEYS if k in f)
        x = np.asarray(f[key][idx], dtype=np.float32)
        q = np.asarray(f["quality"][idx], dtype=np.int32) if "quality" in f else None
    v = t > 0
    return x[v], t[v], (q[v] if q is not None else None)


def process(x, t, q):
    """Steps 1-6 of TessTripletDataset._process, tracking which cadences are synthetic."""
    ds = _DS
    if q is not None:
        k = (q & SELECTIVE_QUALITY_MASK) == 0
        x, t = x[k], t[k]
    x, _, info = ds.resampler(x, info={"time": t})
    grid = info["time"]
    pos = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    near = np.minimum(np.abs(grid - t[pos - 1]), np.abs(t[pos] - grid))
    gap = near * 24 * 60 > DT_MIN
    nan = np.isnan(x)
    x = np.nan_to_num(x, nan=0.0).astype(np.float32)
    pre = x.copy()
    x, _, _ = ds.sigma_clipper(x)
    x = np.asarray(x).flatten()
    m = gap | nan | (x != pre)
    if len(grid) != len(x):  # step 5 syncs flux with the (resampled) time array
        n = min(len(grid), len(x))
        x, m = x[:n], m[:n]
    if len(x) > L:
        best, best_v, step = 0, -1, max(1, (len(x) - L) // 20)
        for s in range(0, len(x) - L + 1, step):
            v = np.sum((~np.isnan(x[s:s + L])) & (x[s:s + L] != 0))
            if v > best_v:
                best_v, best = v, s
        x, m = x[best:best + L], m[best:best + L]
    elif len(x) < L:
        n = len(x)
        x = np.concatenate([x, np.full(L - n, np.median(x) if n else 0.0, dtype=np.float32)])
        m = np.concatenate([m, np.ones(L - n, bool)])
    return x, m


def stats(x):
    mean, std, med = np.nanmean(x), np.nanstd(x), np.nanmedian(x)
    return mean, (1.0 if std < EPS else std), (1.0 if abs(med) < EPS else med)


def one(path, idx, sector):
    """-> (status, flux_pre_normalize[L], mask[L])"""
    try:
        x, t, q = read(path, int(idx))
        own, m = process(x, t, q)
        ref, _ = _DS._process(x, t, q, {"sector": sector})  # transforms=None -> flux right before Normalize
    except Exception as e:  # noqa: BLE001 - record and continue
        sys.stderr.write(f"fail {path} {idx}: {type(e).__name__}: {e}\n")
        return 2, np.zeros(L, np.float32), np.ones(L, bool)
    ref = np.asarray(ref, np.float32).reshape(-1)
    return (1 if np.array_equal(own, ref) else 3), ref, m


def init():
    global _DS
    # The cache was built with sigma_lower=3, max_iters=5 (40/40 random rows bit-identical; the 10/3 defaults of
    # TessTripletDataset match 4/40), although its meta.json and the docs say 10/3.
    _DS = TessTripletDataset.bare_processor(seq_len=L, resample_cadence=DT_MIN, sigma_upper=3.0, sigma_lower=3.0,
                                            sigma_max_iters=5, transforms=None)


def work(args):
    out, mode, rows, entries = args
    st = np.load(f"{out}/stats.npy", mmap_mode="r+")
    mk = np.load(f"{out}/mask_packed.npy", mmap_mode="r+")
    cache = np.load(f"{CACHE}/data.npy", mmap_mode="r") if mode == "stats" else None
    d0 = np.load(f"{out}/data_ch0.npy", mmap_mode="r+") if mode == "single" else None
    for r, (path, idx, sector) in zip(rows, entries):
        if st[r, 3]:
            continue
        s, x, m = one(path, idx, sector)
        mean, std, med = stats(x)
        ch0 = ((x - mean) / std).astype(np.float32)
        if mode == "stats" and s == 1 and np.max(np.abs(ch0 - cache[r, 0])) > 1e-3:
            s = 4
        if d0 is not None:
            d0[r] = ch0
        mk[r] = np.packbits(m)
        st[r] = (mean, std, med, s)
    st.flush(); mk.flush()
    if d0 is not None:
        d0.flush()
    return len(rows)


def entries_for(mode):
    if mode == "stats":
        ix = pd.read_parquet(f"{CACHE}/index.parquet")
        assert (ix.row.values == np.arange(len(ix))).all()
        return ix[["path", "idx", "sector"]], None
    parts = []
    for side in ("train", "val"):
        d = pd.read_parquet(FRAMES.format(side), columns=["TIC", "tess_paths", "Tmag"])
        p = d.tess_paths.map(json.loads)
        d = d[(p.map(len) == 1) & (d.Tmag < 16)].copy()
        e = p[d.index].map(lambda z: z[0])
        d["path"], d["idx"], d["sector"] = e.map(lambda z: z["path"]), e.map(lambda z: int(z.get("idx", 0))), e.map(lambda z: z.get("sector"))
        d["side"] = side
        parts.append(d.drop(columns="tess_paths"))
    meta = pd.concat(parts, ignore_index=True)
    meta.insert(0, "row", np.arange(len(meta)))
    return meta[["path", "idx", "sector"]], meta[["row", "TIC", "side", "sector", "path", "idx", "Tmag"]]


def selftest(mode, n):
    """Replica == dataset._process and (stats mode) recomputed channel 0 == cache, on n random rows."""
    init()
    ent, _ = entries_for(mode)
    cache = np.load(f"{CACHE}/data.npy", mmap_mode="r")
    rows = np.random.default_rng(0).choice(len(ent), n, replace=False)
    counts, frac = {}, []
    for r in rows:
        path, idx, sector = ent.iloc[r]
        s, x, m = one(path, idx, sector)
        mean, std, med = stats(x)
        if mode == "stats" and s == 1:
            diff = np.max(np.abs((x - mean) / std - cache[r, 0]))
            d1 = np.max(np.abs(x / med - 1 - cache[r, 1]))
            if max(diff, d1) > 1e-3:
                s = 4
        counts[s] = counts.get(s, 0) + 1
        frac.append(m.mean())
    print(f"[selftest {mode}] status counts {counts}; masked fraction median {np.median(frac):.3f}, "
          f"p90 {np.quantile(frac, 0.9):.3f}")
    assert counts.get(3, 0) == 0 and counts.get(4, 0) == 0, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["stats", "single"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--chunk", type=int, default=2000)
    ap.add_argument("--selftest", type=int, default=0)
    ap.add_argument("--init", action="store_true", help="only create the output files, then exit")
    a = ap.parse_args()
    if a.selftest:
        return selftest(a.mode, a.selftest)
    os.makedirs(a.out, exist_ok=True)
    ent, meta = entries_for(a.mode)
    n = len(ent)
    if not os.path.exists(f"{a.out}/stats.npy"):  # columns mean, std, median, status. Create before an array starts.
        np.lib.format.open_memmap(f"{a.out}/stats.npy", "w+", np.float64, (n, 4)).flush()
        np.lib.format.open_memmap(f"{a.out}/mask_packed.npy", "w+", np.uint8, (n, L // 8)).flush()
        if a.mode == "single":
            np.lib.format.open_memmap(f"{a.out}/data_ch0.npy", "w+", np.float32, (n, L)).flush()
            meta.to_parquet(f"{a.out}/index.parquet", index=False)
    if a.init:
        return print(f"[{a.mode}] created {a.out} for {n:,} rows")
    # One process tree on one node only: memmap pages written from two nodes clobber each other (an
    # 8-shard array across nodes lost ~65% of its rows), so there is no sharding across jobs.
    todo = np.flatnonzero(np.load(f"{a.out}/stats.npy", mmap_mode="r")[:, 3] == 0)
    print(f"[{a.mode}] {n:,} rows, {len(todo):,} to do, {a.workers} workers", flush=True)
    recs = list(ent.itertuples(index=False, name=None))
    jobs = [(a.out, a.mode, todo[i:i + a.chunk], [recs[r] for r in todo[i:i + a.chunk]])
            for i in range(0, len(todo), a.chunk)]
    t0, done = time.time(), 0
    with mp.Pool(a.workers, initializer=init) as pool:
        for k in pool.imap_unordered(work, jobs):
            done += k
            if done % (a.chunk * 50) < a.chunk:
                el = time.time() - t0
                print(f"  {done:,}/{len(todo):,}  {el/3600:.2f} h  eta {el/done*(len(todo)-done)/3600:.1f} h", flush=True)
    st = np.load(f"{a.out}/stats.npy")
    assert not (st[:, 3] == 0).any(), f"{(st[:, 3] == 0).sum():,} rows not written"
    df = pd.DataFrame({"row": np.arange(n), "mean": st[:, 0], "std": st[:, 1], "median": st[:, 2],
                       "status": st[:, 3].astype(np.uint8)})
    df.to_parquet(f"{a.out}/stats.parquet", index=False)
    print(f"[{a.mode}] status counts {df.status.value_counts().to_dict()}", flush=True)


if __name__ == "__main__":
    main()
