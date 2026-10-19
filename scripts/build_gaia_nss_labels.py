#!/usr/bin/env python3
"""Pull the FULL all-sky Gaia DR3 NSS + eclipsing-binary catalogs and cross-match
locally (by gaia_source_id) to the 1.38M master → per-star Gaia binarity channels.

Why
---
The existing binarity labels (binaries_dataset.parquet / nss_dataset.csv) are the
Godoy-Rivera & Chaplin (2021) KEPLER-field multiplicity catalog — it covers only
~2.5% of our aligned stars, and its "Gaia EB" flags are just the Gaia EBs that fell
into that Kepler sample. The full Gaia DR3 catalogs are all-sky and untouched here.
This pulls them directly and labels EVERY master star by gaia_source_id:

  * gaiadr3.nss_two_body_orbit  (~813k) — nss_solution_type ∈ {EclipsingBinary,
    EclipsingSpectro, SB1, SB2, AstroSpectroSB1, Orbital, ...} + period/ecc.
  * gaiadr3.vari_eclipsing_binary (~2.18M, Mowlavi+2023) — photometric EB candidates.

Output channels (per master star, {0,1}; every master star is a Gaia source so all
are "tested" → 0 = not flagged, 1 = flagged):
  channel_eclipsing_gaia  = in vari_eclipsing_binary OR nss_solution_type ⊇ 'Eclips'
  channel_sb1_gaia        = nss_solution_type ⊇ 'SB1' (incl. AstroSpectroSB1), not SB2
  channel_sb2_gaia        = nss_solution_type ⊇ 'SB2'
  channel_orbital_gaia    = nss_solution_type ⊇ 'Orbital' (astrometric orbits)

CAVEAT (eclipsing): a *photometric* Gaia EB is only model-detectable if the star
ALSO has a Kepler/TESS LC — our `gaia` modality is XP spectra, not epoch photometry.
So when unioning channel_eclipsing_gaia into phys_eclipsing, gate POSITIVES to
LC-present. The NSS SB/orbital types carry RV/astrometric signatures and need no LC.

Raw archive pulls are cached under labeled_datasets/gaia_nss_raw/ so re-runs are
instant and the slow network query happens once.

    python scripts/build_gaia_nss_labels.py            # full pull + join
    python scripts/build_gaia_nss_labels.py --test     # LIMIT 10 connectivity probe
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/ilay.kamai/work/MultiDESA")
MASTER = "/home/ilay.kamai/work/multimodal/multimodal_df_min2.parquet"
LBL = ROOT / "multimodal_alignment/labeled_datasets"
RAW_DIR = LBL / "gaia_nss_raw"
OUT = LBL / "gaia_nss_labels.parquet"

NSS_COLS = "source_id, nss_solution_type, period, eccentricity"
NSS_TABLE = "gaiadr3.nss_two_body_orbit"
EB_TABLE = "gaiadr3.vari_eclipsing_binary"


def fetch(select: str, table: str, cache: Path, label: str, test: bool):
    if cache.exists() and not test:
        print(f"[gaia] cache hit {label}: {cache}")
        return pd.read_parquet(cache)
    from astroquery.gaia import Gaia
    q = f"SELECT {'TOP 10 ' if test else ''}{select} FROM {table}"
    print(f"[gaia] {'TEST ' if test else ''}query {label}: {q}")
    t0 = time.time()
    job = Gaia.launch_job_async(q)
    df = job.get_results().to_pandas()
    print(f"[gaia] {label}: {len(df):,} rows in {time.time()-t0:.0f}s")
    if not test:
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache)
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--master", default=MASTER)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--test", action="store_true",
                    help="LIMIT 10 probe (validate connectivity + columns, no cache, no write)")
    args = ap.parse_args()

    nss = fetch(NSS_COLS, NSS_TABLE, RAW_DIR / "nss_two_body_orbit.parquet",
                "nss_two_body_orbit", args.test)
    eb = fetch("source_id", EB_TABLE, RAW_DIR / "vari_eclipsing_binary.parquet",
               "vari_eclipsing_binary", args.test)

    nss["source_id"] = nss["source_id"].astype("int64")
    eb["source_id"] = eb["source_id"].astype("int64")
    st = nss["nss_solution_type"].astype(str)
    print("\n[gaia] nss_solution_type distribution:")
    print(st.value_counts().to_string())

    is_sb2 = st.str.contains("SB2", case=False)
    is_sb1 = st.str.contains("SB1", case=False) & ~is_sb2
    ecl_ids = set(nss.loc[st.str.contains("Eclips", case=False), "source_id"]) | set(eb["source_id"])
    sb1_ids = set(nss.loc[is_sb1, "source_id"])
    sb2_ids = set(nss.loc[is_sb2, "source_id"])
    orb_ids = set(nss.loc[st.str.contains("Orbital", case=False), "source_id"])

    if args.test:
        print(f"\n[gaia] TEST OK — nss {len(nss)} rows, eb {len(eb)} rows, "
              f"columns resolve. Re-run without --test for the full pull.")
        return

    m = pd.read_parquet(args.master, columns=["gaia_source_id"]).drop_duplicates()
    g = pd.to_numeric(m["gaia_source_id"], errors="coerce").dropna().astype("int64")
    out = pd.DataFrame({"gaia_source_id": g.values})
    out["channel_eclipsing_gaia"] = out["gaia_source_id"].isin(ecl_ids).astype(np.int8)
    out["channel_sb1_gaia"] = out["gaia_source_id"].isin(sb1_ids).astype(np.int8)
    out["channel_sb2_gaia"] = out["gaia_source_id"].isin(sb2_ids).astype(np.int8)
    out["channel_orbital_gaia"] = out["gaia_source_id"].isin(orb_ids).astype(np.int8)

    print(f"\n[gaia] master stars: {len(out):,}")
    for c in ["channel_eclipsing_gaia", "channel_sb1_gaia", "channel_sb2_gaia",
              "channel_orbital_gaia"]:
        print(f"  {c:26} positives in master: {int(out[c].sum()):,}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    print(f"\n[gaia] wrote -> {args.out}")
    print("Next: union channel_eclipsing_gaia into phys_eclipsing (gate positives to "
          "LC-present), channel_sb1/sb2_gaia into phys_sb2, channel_orbital_gaia into "
          "phys_astrometric — in datasets.py load_binarity_merged.")


if __name__ == "__main__":
    main()
