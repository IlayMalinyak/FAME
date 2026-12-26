"""Real Kepler data for search.py --data real (the simulated-data paths of search.py are not used for FAME).

Stars: every lightPred raw_npy light curve with at least N_T = 48,000 cadences (first 1000 d kept, as the simulations),
on the train / val / test side of FAME's leak-free sky split (MultiDESA cache_splits/sky_v1/kepler.parquet; buffer and
conflict stars dropped). Flux: flux / median - 1; gaps = cadences raw_npy filled by linear interpolation (real.gap_mask)
and cadences beyond 20 robust sigma, which are refilled linearly the same way.

python realdata.py build      # data_real/{flux.npy float32 [n, 48000], gaps.npy bool, meta.csv}; needs RAW and SKY
python realdata.py extras     # data_real/{labels.parquet, spec_lamost_vit.npz, spec_apogee_vit.npz, fame_kepler.npz} (needs the label catalogue and encoder caches)
python realdata.py check      # counts, label and spectra coverage per side
"""
import os
import sys
import numpy as np
import pandas as pd
from data import N_T
from util.paths import FAME_DATA, FAME_OUT

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{HERE}/data_real"
W = os.environ.get("WORK", FAME_DATA)  # the folder that holds lightPred/ and MultiLLM/
RAW = f"{W}/lightPred/data/raw_npy"
SKY = f"{FAME_OUT}/cache_splits/sky_v1/kepler.parquet"
CAT = f"{FAME_OUT}/logs/kepler/catalog/kepler_catalog_full.csv"  # FAME's Kepler label catalogue
XM = f"{W}/multimodal/multimodal_df_min2.parquet"  # Gaia-anchored crossmatch: KID <-> lamost_obsid / apogee_id
CACHE = f"{W}/MultiLLM/data/encoder_cache"
SPEC = {"lamost_vit": ("lamost_full_ec1c9b3b2bef", "lamost_obsid", "obsid"), "apogee_vit": ("apogee_full_69305c216b01", "apogee_id", "APOGEE_ID")}
FAME_KEPLER = "kepler_activity_v2_newprot_0286f8d1f0fa"
LABELS = ["logP", "Teff", "logg", "FeH", "kmag_abs"]


def gap_mask(x):
    """real.gap_mask: cadences where the stored flux is exactly linear (raw_npy's interpolated fill)."""
    x = x.astype(np.float64)
    d2 = np.abs(x[2:] - 2 * x[1:-1] + x[:-2])
    m = np.zeros(len(x), bool)
    m[1:-1] = d2 <= 8 * np.finfo(np.float32).eps * np.abs(x[1:-1])
    return m


def build(limit=0):
    sky = pd.read_parquet(SKY)
    sky = sky[sky.side.isin(["train", "val", "test"])].rename(columns={"id": "KID"})
    sky["KID"] = sky.KID.astype(int)
    have = {int(f[:-4]) for f in os.listdir(RAW) if f[:-4].isdigit()}
    sky = sky[sky.KID.isin(have)].sort_values("KID")
    if limit:  # smoke builds: a fixed random subset
        sky = sky.sample(limit, random_state=0).sort_values("KID")
    keep = np.array([np.load(f"{RAW}/{k}.npy", mmap_mode="r").shape[0] >= N_T for k in sky.KID])
    sky = sky[keep].reset_index(drop=True)
    os.makedirs(OUT, exist_ok=True)
    flux = np.lib.format.open_memmap(f"{OUT}/flux.npy", "w+", np.float32, (len(sky), N_T))
    gaps = np.lib.format.open_memmap(f"{OUT}/gaps.npy", "w+", bool, (len(sky), N_T))
    for i, k in enumerate(sky.KID):
        x = np.load(f"{RAW}/{k}.npy")[:N_T].astype(np.float64)
        g = gap_mask(x) | ~np.isfinite(x)
        x = np.where(np.isfinite(x), x, np.nan)
        x = x / np.nanmedian(x[~g]) - 1
        mad = 1.4826 * np.nanmedian(np.abs(x[~g] - np.nanmedian(x[~g])))
        g |= ~(np.abs(x) <= 20 * mad)  # cosmic rays, flares and bad quarters: > 20 robust sigma becomes a gap, refilled linearly as raw_npy fills its own
        idx = np.arange(N_T)
        x[g] = np.interp(idx[g], idx[~g], x[~g])
        flux[i], gaps[i] = x.astype(np.float32), g
        if i % 10000 == 0:
            print(f"{i} / {len(sky)}", flush=True)
    flux.flush(); gaps.flush()
    sky[["KID", "side", "ra", "dec"]].to_csv(f"{OUT}/meta.csv", index=False)
    print(f"built {len(sky)} stars: {sky.side.value_counts().to_dict()}", flush=True)


def extras():
    """Labels and the spectra / FAME embeddings of the Kepler stars, from the label and encoder-cache tables."""
    sky = pd.read_parquet(SKY)
    kids = set(sky.id[sky.side.isin(["train", "val", "test"])].astype(int))
    os.makedirs(OUT, exist_ok=True)
    c = pd.read_csv(CAT, usecols=["KID", "Prot", "Teff", "logg", "FeH", "kmag_abs"]).drop_duplicates("KID")
    c = c[c.KID.isin(kids)]
    c["logP"] = np.log10(c.Prot.where(c.Prot > 0))
    c[["KID"] + LABELS].to_parquet(f"{OUT}/labels.parquet", index=False)
    print("labels:", {k: int(c[k].notna().sum()) for k in LABELS}, flush=True)
    xm = pd.read_parquet(XM, columns=["KID", "lamost_obsid", "apogee_id", "lamost_snr", "apogee_snr"])
    xm = xm[xm.KID.notna()]
    xm["KID"] = xm.KID.astype(int)
    xm = xm[xm.KID.isin(kids)]
    for name, (cache, col, idcol) in SPEC.items():
        ids = pd.read_parquet(f"{CACHE}/{cache}/ids.parquet")[idcol]
        pos = pd.Series(np.arange(len(ids)), index=ids.astype(str).to_numpy())
        x = xm[xm[col].notna()].copy()
        x["key"] = x[col].astype(str).str.replace(r"\.0$", "", regex=True)
        x = x[x.key.isin(pos.index)]
        x = x.sort_values(f"{name.split('_')[0]}_snr", ascending=False).drop_duplicates("KID")  # one spectrum per star: highest S/N
        F = np.load(f"{CACHE}/{cache}/features.npy", mmap_mode="r")
        rows = pos.loc[x.key].to_numpy()
        order = np.argsort(rows)
        feats = np.empty((len(rows), F.shape[1]), np.float32)
        feats[order] = F[rows[order]]
        np.savez(f"{OUT}/spec_{name}.npz", KID=x.KID.to_numpy(), feats=feats)
        print(f"{name}: {len(x)} Kepler stars", flush=True)
    ids = pd.read_parquet(f"{CACHE}/{FAME_KEPLER}/ids.parquet").KID.astype(int).to_numpy()
    sel = np.flatnonzero(np.isin(ids, list(kids)))
    F = np.load(f"{CACHE}/{FAME_KEPLER}/features.npy", mmap_mode="r")
    np.savez(f"{OUT}/fame_kepler.npz", KID=ids[sel], feats=np.asarray(F[sel], np.float32))
    print(f"fame_kepler: {len(sel)} stars (published FAME Kepler encoder; trained on a random split, so not leak-free)", flush=True)


def check():
    meta = pd.read_csv(f"{OUT}/meta.csv")
    flux = np.load(f"{OUT}/flux.npy", mmap_mode="r")
    assert flux.shape == (len(meta), N_T)
    print("stars per side:", meta.side.value_counts().to_dict())
    if os.path.exists(f"{OUT}/labels.parquet"):
        lab = pd.read_parquet(f"{OUT}/labels.parquet").set_index("KID")
        for side, g in meta.groupby("side"):
            l = lab.reindex(g.KID)
            print(f"  {side}: labels", {k: int(l[k].notna().sum()) for k in LABELS},
                  {n: int(np.isin(g.KID, np.load(f"{OUT}/spec_{n}.npz")["KID"]).sum()) for n in SPEC})
    x = np.asarray(flux[:200])
    print("flux sample: median |x| %.2e, max |x| %.2e, finite %s" % (np.median(np.abs(x)), np.abs(x).max(), np.isfinite(x).all()))


if __name__ == "__main__":
    {"build": lambda: build(int(sys.argv[2]) if len(sys.argv) > 2 else 0), "extras": extras, "check": check}[sys.argv[1]]()
