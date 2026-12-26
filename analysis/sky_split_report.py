#!/usr/bin/env python3
"""Readout of cache_splits/sky_v1: TEST label counts per probe target,
TEST-vs-all label shifts, and the sky map ($FAME_OUT/figs/sky_split_map.png)."""
import os, sys
import numpy as np, pandas as pd, healpy as hp
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

M = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, M)
from util import sky_split as S
from util.paths import FAME_DATA, FAME_OUT
W = FAME_DATA; D = f"{FAME_OUT}/cache_splits/sky_v1"; LD = f"{FAME_OUT}/multimodal_alignment/labeled_datasets"
A = pd.read_parquet(f"{D}/align_stars.parquet").dropna(subset=["gaia_source_id"])
star = A.groupby("gaia_source_id").side.first()              # audit shows master rows of one star never disagree
mm = pd.read_parquet(f"{W}/multimodal/multimodal_df_min1.parquet", columns=["gaia_source_id", "teff", "logg", "feh", "kmag"]).dropna(subset=["gaia_source_id"]).drop_duplicates("gaia_source_id").set_index("gaia_source_id")
ages = pd.read_parquet(f"{LD}/aircc/ages_dataset.parquet", columns=["gaia_source_id", "rotation_period"]).set_index("gaia_source_id")
rel = pd.read_parquet(f"{LD}/aircc/ages_dataset_reliable.parquet", columns=["gaia_source_id", "age_consensus"]).set_index("gaia_source_id")
act = pd.read_parquet(f"{LD}/activity_dataset.parquet").set_index("gaia_source_id")
vs = pd.read_parquet(f"{LD}/vsini_dataset.parquet").set_index("gaia_source_id")
lab = {"activity": act["logRpHKcl"], "log P_rot": np.log10(ages.rotation_period.where(ages.rotation_period > 0)),
       "v sin i": vs[[c for c in vs.columns if "vsini" in c.lower()][0]], "[Fe/H]": mm.feh, "age": rel.age_consensus,
       "Teff": mm.teff, "log g": mm.logg}
rows = []
for t, y in lab.items():
    y = y[np.isfinite(y.astype(float))]; y = y[~y.index.duplicated()]
    s = star.reindex(y.index)
    te = y[(s == "test").values].astype(float)
    rows.append(dict(target=t, labelled_with_a_side=int(s.notna().sum()), TEST=len(te), TRAIN=int((s == "train").sum()), VAL=int((s == "val").sum()),
                     unused=int(s.isin(["buffer", "conflict", "mixed", "no_side"]).sum()),
                     shift_sd=round(float((te.mean() - y.astype(float).mean()) / y.astype(float).std()), 3)))
R = pd.DataFrame(rows); R.to_csv(f"{D}/test_label_counts.csv", index=False); print(R.to_string())

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 11})
col = {"train": "#6c757d", "val": "#E76F51", "test": "#264653"}
fig = plt.figure(figsize=(11, 4.2))
ax = fig.add_subplot(121, projection="mollweide")
pix = np.arange(hp.nside2npix(S.NSIDE)); b = S.bucket(pix)
lon, lat = hp.pix2ang(S.NSIDE, pix, nest=True, lonlat=True)
sd = np.where(b < S.TEST_PCT, "test", np.where(b < S.TEST_PCT + S.VAL_PCT, "val", "train"))
for k in ("train", "val", "test"):
    m = sd == k
    ax.scatter(np.radians(((lon[m] + 180) % 360) - 180), np.radians(lat[m]), s=1.2, c=col[k], lw=0, label=f"{k} ({m.mean():.1%} of sky)", rasterized=True)
ax.set_xticklabels([]); ax.grid(alpha=.3); ax.set_title(f"HEALPix nside {S.NSIDE} pixels, salt {S.SALT}")
ax.legend(loc="lower center", bbox_to_anchor=(.5, -.28), ncol=3, frameon=False, markerscale=6, fontsize=9)
ax = fig.add_subplot(122)
k = pd.read_parquet(f"{D}/kepler.parquet")
for s_, c_ in (("train", "#6c757d"), ("val", "#E76F51"), ("test", "#264653"), ("buffer", "#e9c46a"), ("conflict", "#d62828")):
    q = k[k.side == s_]
    ax.scatter(q.ra, q.dec, s=.15 if s_ in col else 1.5, c=c_, lw=0, label=f"{s_} ({len(q):,})", rasterized=True)
ax.invert_xaxis(); ax.set_xlabel("RA [deg]"); ax.set_ylabel("Dec [deg]"); ax.set_title("Kepler stars by side")
ax.legend(frameon=False, markerscale=12, fontsize=8, loc="upper right")
os.makedirs(f"{FAME_OUT}/figs", exist_ok=True)
fig.tight_layout(); fig.savefig(f"{FAME_OUT}/figs/sky_split_map.png", dpi=200)
