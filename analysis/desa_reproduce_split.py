#!/usr/bin/env python3
"""Reproduce DESA's train/val split so we can tell which of OUR stars it trained on.

WHY
---
`src/lightspec.py::create_train_test_dfs` ends with

    train_df, val_df = train_test_split(full_df, test_size=0.2, random_state=42)

a RANDOM 80/20 over the whole Kepler x LAMOST main-sequence sample — which is
exactly the population our DESA-usable stars come from. So ~80% of them were in
DESA's training set, and DESA is SUPERVISED on Prot there
(`prediction_labels_lightspec: [Teff, logg, Prot, FeH, Rstar, RUWE]`).

The split is deterministic given `full_df`, and every catalog it needs is on
this machine.
So we can reconstruct it and report the comparison BOTH ways:
    * DESA-held-out 20%  -> clean, small
    * all DESA-usable    -> in-sample upper bound for DESA

⚠️ Reconstruction is only as exact as `full_df`'s row ORDER, which
train_test_split permutes with a fixed seed. Any difference in row order or row
count vs the author's run changes which stars land in which side. Treat the
result as a GOOD ESTIMATE of the split, not a guarantee — and say so. The
row-count print below is the check: if it does not match the author's
"lamost-kepler : N" log line, the split is not the same one.

🔑 The leak is on the DATA, not necessarily the LABEL: DESA
priority-merges its own Prot sources, our age chain is separate. So in-sample
here means "saw these light curves and spectra", not "saw these age labels".
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from util.paths import FAME_DATA

TAB = f"{FAME_DATA}/lightPred/tables"
LAMOST_XM = f"{FAME_DATA}/lamost/lamost_dr8_gaia_dr3_kepler_ids.csv"
META_COLUMNS = ["KID", "Teff", "logg", "FeH", "Rstar", "Mstar", "Lstar",
                "Dist", "kmag_abs", "RUWE", "Prot"]


def giant_cond(logg, teff):
    """Ciardi+2011 red-giant criterion, as in DESA util/utils.py::giant_cond.
    Returns True for MAIN SEQUENCE (i.e. NOT a giant)."""
    out = np.ones(len(teff), bool)
    hot = teff >= 6000
    mid = (teff <= 4250)
    out[hot] = logg[hot] > 3.5
    out[mid] = logg[mid] > 4.0
    other = ~hot & ~mid
    out[other] = logg[other] > (5.2 - (2.8e-4 * teff[other]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--our-ids", required=True, help=".npy of our DESA-usable gaia ids")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from sklearn.model_selection import train_test_split

    berger = pd.read_csv(f"{TAB}/berger_catalog_full.csv")
    kmag = pd.read_csv(f"{TAB}/kepler_dr25_meta_data.csv")[["KID", "KMAG"]]
    kep = berger.merge(kmag, on="KID", how="left")
    kep["kmag_abs"] = kep["KMAG"] - 5 * np.log10(kep["Dist"]) + 5
    for c in META_COLUMNS:
        if c not in kep.columns:
            kep[c] = np.nan

    xm = pd.read_csv(LAMOST_XM)
    xm = xm[~xm["KID"].isna()].copy()
    xm["KID"] = xm["KID"].astype(int)
    full = kep[META_COLUMNS].merge(xm, on="KID", how="left")
    full["ObsID"] = full["ObsID"].fillna("-1")
    ms = giant_cond(full["logg"].to_numpy(float), full["Teff"].to_numpy(float))
    full = full[ms]
    print(f"[split] full_df after main-seq cut: {len(full)} rows, "
          f"{full.KID.nunique()} unique KID", flush=True)
    print("        ^ compare with the author's log line "
          "'lamost-kepler : N'; a mismatch means a different split", flush=True)

    tr, va = train_test_split(full, test_size=0.2, random_state=42)
    tr_kid, va_kid = set(tr.KID.astype(int)), set(va.KID.astype(int))
    print(f"[split] train {len(tr)} rows / {len(tr_kid)} KID | "
          f"val {len(va)} rows / {len(va_kid)} KID", flush=True)

    ours = np.load(args.our_ids).astype("int64")
    M = f"{FAME_DATA}/multimodal/multimodal_df_min1_starlevel_gaiaaux.parquet"
    mp = pd.read_parquet(M, columns=["gaia_source_id", "KID"])
    mp = mp[mp.gaia_source_id.astype("int64").isin(set(ours.tolist()))
            & mp.KID.notna()]
    mp["KID"] = mp.KID.astype("int64")
    mp["desa_train"] = mp.KID.isin(tr_kid)
    mp["desa_val"] = mp.KID.isin(va_kid)
    mp["desa_unseen"] = ~(mp.desa_train | mp.desa_val)

    np.savez_compressed(
        args.out,
        gaia_source_id=mp.gaia_source_id.astype("int64").to_numpy(),
        KID=mp.KID.to_numpy(),
        desa_train=mp.desa_train.to_numpy(),
        desa_val=mp.desa_val.to_numpy(),
        desa_unseen=mp.desa_unseen.to_numpy(),
    )
    n = len(mp)
    print(f"\n[out] {args.out}")
    print(f"  our DESA-usable stars matched to a KID : {n}")
    print(f"    in DESA TRAIN  (in-sample)           : {mp.desa_train.sum():6d} "
          f"({100*mp.desa_train.mean():.1f}%)")
    print(f"    in DESA VAL    (held out) 🔑          : {mp.desa_val.sum():6d} "
          f"({100*mp.desa_val.mean():.1f}%)")
    print(f"    in neither (not in their full_df)     : {mp.desa_unseen.sum():6d} "
          f"({100*mp.desa_unseen.mean():.1f}%)")


if __name__ == "__main__":
    main()
