"""TESS data for search.py: data_tess/ from the leak-free transform cache.

Stars: the train side and the "val half" of the val side of FAME's sky split, as the leak-free TESS CausalFM runs use
them (materialised split $TESS_DFS_CACHE, Tmag < 16, val half = second half of the seed-1234 permutation as in
src/tess_causal.py; the other val half and the test side are not read), with at least 2 sectors in the transform cache.
Flux: channel 0 of the cache = one sector, QLP sap_flux at 30 min, sigma-clipped, cropped / padded to 1000 cadences,
median-centred and scaled to unit std PER SECTOR (so the amplitude is not in these files; padded and clipped cadences
are not marked).

  data_tess/flux.npy        float16 [n_sector, 1000]   sectors of one star are consecutive rows
  data_tess/sectors.parquet row -> star (index into meta.csv), TIC, sector, cache_row
  data_tess/meta.csv        TIC, side, first (first row in flux.npy), n_sec, GaiaDR3, Tmag
  data_tess/labels.parquet  TIC, logP, logg, Tmag_abs (TESS CausalFM's targets), Teff, FeH (Gaia gspphot)

  python cluster/tess_build.py [limit]
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{HERE}/data_tess"
sys.path.insert(0, os.path.dirname(HERE))
from util.paths import FAME_DATA, FAME_OUT  # noqa: E402
DFS = os.environ.get("TESS_DFS_CACHE", f"{FAME_DATA}/tess_dfs_cache") + "/dfs_seed1234_filter0_nall_sky_v1_"
CACHE = os.environ.get("TESS_TRANSFORM_CACHE", f"{FAME_DATA}/tess_transform_cache")
SKY = os.environ.get("FAME_SKY_SPLIT", f"{FAME_OUT}/cache_splits/sky_v1") + "/tess.parquet"
COLS = ["TIC", "tess_paths", "GaiaDR3", "Tmag", "Prot", "logg_gspphot", "Tmag_abs", "teff_gspphot", "mh_gspphot"]
TMAG, SEED = 16.0, 1234


def main(limit=0):
    t0 = time.time()
    assert not os.path.exists(f"{OUT}/flux.npy"), f"{OUT}/flux.npy exists"
    tr = pd.read_parquet(DFS + "train.parquet", columns=COLS)
    va = pd.read_parquet(DFS + "val.parquet", columns=COLS)
    print(f"[rows] split table: train {len(tr)}, val {len(va)}", flush=True)
    assert (len(tr), len(va)) == (2580809, 167925), "counts differ from HANDOFF.md"
    tr, va = tr[tr.Tmag < TMAG], va[va.Tmag < TMAG]
    perm = np.random.RandomState(SEED).permutation(len(va))
    va = va.iloc[np.sort(perm[len(va) // 2:])]
    print(f"[rows] Tmag < {TMAG}: train {len(tr)}, val half {len(va)} (the other val half and the test side are not read)", flush=True)
    assert (len(tr), len(va)) == (2580800, 83963)
    df = pd.concat([tr.assign(side="train"), va.assign(side="val")], ignore_index=True)
    dup = df.TIC.duplicated().to_numpy()
    print(f"[rows] repeated TIC rows dropped (first kept): {int(dup.sum())}", flush=True)
    df = df[~dup].reset_index(drop=True)
    sky = pd.read_parquet(SKY, columns=["id", "side"])
    side = pd.Series(sky.side.to_numpy(), index=sky.id.to_numpy()).reindex(df.TIC.astype(np.int64).to_numpy()).fillna("not_in_table").to_numpy()
    assert (side == df.side.to_numpy()).all(), pd.crosstab(df.side, side).to_dict()
    if limit:
        df = df.groupby("side", group_keys=False).apply(lambda g: g.sample(min(limit, len(g)), random_state=0)).reset_index(drop=True)

    ix = pd.read_parquet(f"{CACHE}/index.parquet")
    done = np.fromfile(f"{CACHE}/done.npy", dtype=np.uint8)  # a raw byte file, read as dataset/tess_triplet.py does
    assert len(done) == len(ix)
    ix = ix[done[ix.row.to_numpy()] == 1]
    pos = pd.Series(ix.row.to_numpy(), index=pd.MultiIndex.from_arrays([ix.path, ix.idx]))
    assert pos.index.is_unique
    star, sector, key = [], [], []
    for i, s in enumerate(df.tess_paths):
        for e in (json.loads(s) if isinstance(s, str) else s):
            star.append(i); sector.append(int(e.get("sector", -1))); key.append((e["path"], int(e.get("idx", 0))))
    sec = pd.DataFrame({"star": star, "sector": sector})
    sec["cache_row"] = pos.reindex(pd.MultiIndex.from_tuples(key)).to_numpy()
    print(f"[sectors] {len(sec)} listed, {int(sec.cache_row.notna().sum())} in the transform cache ({time.time() - t0:.0f}s)", flush=True)
    sec = sec[sec.cache_row.notna()].astype({"cache_row": np.int64})

    D = np.load(f"{CACHE}/data.npy", mmap_mode="r")
    assert D.shape[1:] == (4, 1000)
    rows = np.sort(sec.cache_row.to_numpy())
    X = np.empty((len(rows), 1000), np.float16)
    for s in range(0, len(rows), 20000):  # ascending rows: one sequential pass over the 105 GB file
        X[s:s + 20000] = D[rows[s:s + 20000], 0]
        if s % 400000 == 0:
            print(f"[read] {s} / {len(rows)} ({time.time() - t0:.0f}s)", flush=True)
    ok = np.isfinite(X).all(1) & (np.abs(X).sum(1) > 0)
    sec["ok"] = pd.Series(ok, index=rows).reindex(sec.cache_row.to_numpy()).to_numpy()
    print(f"[sectors] all-zero or non-finite: {int((~ok).sum())}", flush=True)
    sec = sec[sec.ok].drop_duplicates(["star", "sector"])
    n_sec = sec.groupby("star").size()
    keep = n_sec.index[n_sec >= 2].to_numpy()
    sec = sec[sec.star.isin(keep)].sort_values(["star", "sector"]).reset_index(drop=True)
    new = pd.Series(np.arange(len(keep)), index=keep)
    meta = df.loc[keep, ["TIC", "side", "GaiaDR3", "Tmag"]].reset_index(drop=True)
    sec["star"] = new.loc[sec.star.to_numpy()].to_numpy()
    meta["first"] = np.searchsorted(sec.star.to_numpy(), np.arange(len(meta)))
    meta["n_sec"] = np.bincount(sec.star.to_numpy(), minlength=len(meta))
    sec["TIC"] = meta.TIC.to_numpy()[sec.star.to_numpy()]
    print(f"[stars] with >= 2 sectors: {meta.side.value_counts().to_dict()}; sectors {len(sec)}; "
          f"sectors per star {meta.n_sec.clip(upper=6).value_counts().sort_index().to_dict()}", flush=True)

    os.makedirs(OUT, exist_ok=True)
    flux = np.lib.format.open_memmap(f"{OUT}/flux.tmp.npy", "w+", np.float16, (len(sec), 1000))
    src = np.searchsorted(rows, sec.cache_row.to_numpy())
    for s in range(0, len(sec), 200000):
        flux[s:s + 200000] = X[src[s:s + 200000]]
    flux.flush()
    lab = df.loc[keep].reset_index(drop=True)
    P = pd.to_numeric(lab.Prot, errors="coerce")
    pd.DataFrame({"TIC": lab.TIC, "logP": np.log10(P.where(P > 0)), "logg": lab.logg_gspphot, "Tmag_abs": lab.Tmag_abs,
                  "Teff": lab.teff_gspphot, "FeH": lab.mh_gspphot}).to_parquet(f"{OUT}/labels.parquet", index=False)
    sec[["star", "TIC", "sector", "cache_row"]].to_parquet(f"{OUT}/sectors.parquet", index=False)
    meta[["TIC", "side", "first", "n_sec", "GaiaDR3", "Tmag"]].to_csv(f"{OUT}/meta.csv", index=False)
    os.replace(f"{OUT}/flux.tmp.npy", f"{OUT}/flux.npy")
    for sd, g in lab.groupby(meta.side.to_numpy()):
        print(f"[labels] {sd}: " + ", ".join(f"{k} {int(v.notna().sum())}" for k, v in (("Prot", g.Prot), ("logg", g.logg_gspphot), ("Tmag_abs", g.Tmag_abs),
                                                                                         ("Teff", g.teff_gspphot), ("FeH", g.mh_gspphot))), flush=True)
    print(f"[done] {OUT}: {len(meta)} stars, {len(sec)} sectors, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
