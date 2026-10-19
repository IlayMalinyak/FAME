"""Rebuild the multimodal master crossmatch dataframe with the TESS Gaia-ID fix.

Regenerates /home/ilay.kamai/work/multimodal/multimodal_df_min2.parquet
from the survey catalogs. The stale 2026-03 master was built by an older
``_load_tess_df`` that read ``tess_hdf5_index_enriched.csv``'s ``gaia_dr3_id``
as float64, silently rounding ~40% of the 19-digit Gaia source_ids — the merge
then split / mis-joined those TESS stars. ``_load_tess_df`` now reads the column
as ``Int64`` (dataset/multimodal_dataframe.py), so a full rebuild produces
correct TESS crossmatches. The rebuild also bakes in the cluster-migration path
fix (/home/ilay.kamai -> /home/ilay.kamai) across every survey loader.

CPU-only (pandas / astropy). The existing master is backed up before it is
overwritten. Run via cluster/rebuild_multimodal_master.sbatch.
"""
import os
import sys
import shutil
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

WORK = "/home/ilay.kamai/work"
CACHE_DIR = os.path.join(WORK, "multimodal")
MASTER = os.path.join(CACHE_DIR, "multimodal_df_min2.parquet")

# Build-critical inputs — every file get_dfs() opens. Fail loudly up front
# rather than crash mid-build with a cryptic FileNotFoundError.
REQUIRED = [
    "lightPred/tables/all_kepler_samples.csv",
    "lightPred/tables/berger_catalog_full.csv",
    "lightPred/tables/GodoyRivera25_TableA1.csv",
    "lightPred/tables/kepler_dr25_meta_data.csv",
    "lightPred/tables/kepler_predictions_clean_seg_0_1_2_median.csv",
    "lightPred/tables/santos_periods_19_21.csv",
    "lightPred/tables/Table_1_Periodic.txt",
    "lightPred/tables/reinhold2023.csv",
    "tess/catalogs/tess_hdf5_index_enriched.csv",
    "lamost/lamost_afgkm_teff_3000_7500_catalog_updated_twins.parquet",
    "lamost/lamost_dr8_afgkm_teff_3000_7500_gaia_dr3.csv",
    "apogee/allStar-dr17-synspec_rev1.csv",
    "galah/data/galah_dr4_allstar_240705.fits",
]
missing = [p for p in REQUIRED if not os.path.exists(os.path.join(WORK, p))]
if missing:
    print("ERROR: missing build inputs:")
    for p in missing:
        print("  ", os.path.join(WORK, p))
    sys.exit(1)

# Heavy-build deps not needed for training — fail fast if the container lacks
# them rather than crashing deep inside a survey loader.
try:
    import astropy.io.fits  # noqa: F401
    import h5py  # noqa: F401
except ImportError as e:
    print(f"ERROR: missing build dependency ({e}). The rebuild needs astropy + "
          f"h5py — install them in the container/job environment.")
    sys.exit(1)

# The GALAH hdf5 spectra dir is optional: if absent, _load_galah_df skips the
# "locally-available spectra" filter and the GALAH set becomes the full DR4
# catalog rather than the spectra-filtered subset.
if not os.path.isdir(os.path.join(WORK, "galah/data/hdf5")):
    print("[note] galah/data/hdf5 absent -> GALAH spectra-availability filter "
          "skipped; GALAH set will be the full DR4 catalog.")

from dataset.multimodal_dataframe import get_dfs

# Back up the stale (TESS-corrupted) master before get_dfs overwrites it.
if os.path.exists(MASTER):
    bak = MASTER + ".pre_tess_fix.bak"
    if not os.path.exists(bak):
        shutil.copy2(MASTER, bak)
        print(f"[backup] {os.path.basename(MASTER)} -> {os.path.basename(bak)}")

print("=== rebuilding multimodal_df_min2.parquet (min_modalities=2) ===", flush=True)
t0 = time.time()
df = get_dfs(min_modalities=2, cache_dir=CACHE_DIR, use_cache=False)
print(f"\n=== done in {(time.time() - t0) / 60:.1f} min ===")
print(f"  written : {MASTER}")
print(f"  rows={len(df)}  distinct stars={df['gaia_source_id'].nunique()}")
print(f"  gaia_source_id dtype: {df['gaia_source_id'].dtype}")
if "TIC" in df.columns:
    n_tic_rows = int(df["TIC"].notna().sum())
    n_tic = int(df.loc[df["TIC"].notna(), "TIC"].nunique())
    print(f"  TESS: {n_tic_rows} rows / {n_tic} distinct TIC")
print("\nNext: rebuild the alignment splits (scripts/build_alignment_splits.py) "
      "so they reflect the corrected master.")
