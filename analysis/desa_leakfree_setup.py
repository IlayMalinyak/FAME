#!/usr/bin/env python3
"""DESA on the leak-free (sky_v1) FAME test set: inputs, config and launcher.

The star list: every test star with a Kepler light curve AND a LAMOST spectrum (9,943), not the old-test-split 4,969.

    python3 analysis/desa_leakfree_setup.py                                   # keys, obsids, RV, config, launcher
    python3 analysis/lamost_h5_to_fits.py --index multimodal_alignment/logs/aion_inputs/lamost_h5_index.npz \
        --obsids $D/desa_obsids.npy --out-dir $D/lamost_fits --rv-npz $D/desa_rv.npz --manifest $D/desa_fits_manifest.npy
    python3 analysis/desa_reproduce_split.py --our-ids $D/desa_usable_ids.npy --out $D/desa_split.npz
    (cd $FAME_DATA/DESA && torchrun --nproc_per_node=1 src/lightspec_leakfree.py)   # ~8 min on one A100
    python3 analysis/probe_desa_vs_fame.py --desa-dir $D/out/lightspec_<date> --fame $FAME --keys $D/desa_meta_keys.csv \
        --split $D/desa_split.npz --seed {0,1,2} --out .../probe_leakfree/external/desa_vs_fame_seed<S>.csv

Checkpoints: the three public files of huggingface.co/Ilayk/{DESA,spectra_encoder,lc_encoder} in $D/ckpt. All three load with 0 missing / 0 unexpected keys.
"""
import re

import numpy as np
import pandas as pd

from util.paths import FAME_DATA, FAME_OUT

D = f"{FAME_DATA}/fame_external_leakfree/desa"
DESA = f"{FAME_DATA}/DESA"
FAME = f"{FAME_OUT}/multimodal_alignment/logs/align_views_jepa_sharedpred_astro_M_leakfree_tgtpred/features_permod/features_test.npz"

F = np.load(FAME, allow_pickle=True)
ids = F["star_ids"].astype("int64")[F["mask__kepler_lc"] & F["mask__lamost"]]
M = pd.read_parquet(f"{FAME_DATA}/multimodal/multimodal_df_min2.parquet", columns=["gaia_source_id", "KID", "lamost_obsid"])
# one spectrum per star = the FIRST master row, the convention of the original DESA comparison keys
k = (M[M.gaia_source_id.isin(ids)].dropna(subset=["KID", "lamost_obsid"])
     .drop_duplicates("gaia_source_id").drop_duplicates("KID").astype({"KID": "int64", "lamost_obsid": "int64"}))
assert len(k) == len(ids), (len(k), len(ids))
k.to_csv(f"{D}/desa_meta_keys.csv", index=False)
np.save(f"{D}/desa_obsids.npy", k.lamost_obsid.to_numpy())
np.save(f"{D}/desa_usable_ids.npy", k.gaia_source_id.to_numpy())

# HELIO_RV: same catalogue as the old desa_rv.npz (identical on the 734 shared obsids)
c = pd.read_csv(f"{FAME_DATA}/lamost/lamost_afgkm_teff_3000_7500_catalog_updated.csv",
                usecols=["combined_obsid", "combined_rv"]).dropna()
rv = k.lamost_obsid.map(dict(zip(c.combined_obsid.astype("int64"), c.combined_rv)))
assert rv.notna().all(), "a star without RV gets a silent no-op RV correction"
np.savez(f"{D}/desa_rv.npz", obsid=k.lamost_obsid.to_numpy(), rv=rv.to_numpy())


def sub(text, pairs):
    """Literal (a, b) substitutions, each matching exactly once."""
    for a, b in pairs:
        assert text.count(a) == 1, (a, text.count(a))
        text = text.replace(a, b)
    return text


def resub(text, pairs):
    """Regex (pattern, replacement) substitutions, each matching exactly once (DESA's own paths vary by install)."""
    for a, b in pairs:
        text, n = re.subn(a, lambda _m: b, text)
        assert n == 1, (a, n)
    return text


open(f"{DESA}/nn/full_config_leakfree.yaml", "w").write(resub(open(f"{DESA}/nn/full_config.yaml").read(), [
    (r"log_dir: '[^']*/DESA/logs'", f"log_dir: '{D}/out'"),
    (r"spectra_dir: '[^']*/lamost/data'", f"spectra_dir: '{D}/lamost_fits'"),
    (r"checkpoint_path: '[^']*/DESA/logs/lightspec_2025-05-16/", f"checkpoint_path: '{D}/ckpt/"),
    (r"checkpoint_path: '[^']*/DESA/logs/light_2025-03-19/", f"checkpoint_path: '{D}/ckpt/"),
    (r'checkpoint_path: "[^"]*/lightSpec/logs/spec_decode2_2025-02-16/', f'checkpoint_path: "{D}/ckpt/')]))

s = sub(open(f"{DESA}/src/lightspec.py").read(), [
    ("import generator\n", "import generator\n"
     "# FAME leak-free comparison: src/lightspec.py with the substitutions below and nothing else.\n"
     "# Star list = the sky_v1 test stars with Kepler and LAMOST; metadata from DESA's own catalogues\n"
     "# (src/multidesa_data.py); drop_last off so no star is dropped.\n"
     "import multidesa_data\n"
     f"multidesa_data.OUR_KEYS = '{D}/desa_meta_keys.csv'\n"
     f"multidesa_data.TAB = '{FAME_DATA}/lightPred/tables'\n"
     f"multidesa_data.LAMOST = '{FAME_DATA}/lamost'\n"
     "# generator.py hard-codes npy_path=/data/lightPred/data/raw_npy\n"
     "generator.LightSpecDataset = lambda **kw: LightSpecDataset(**{**kw, 'npy_path': "
     f"'{FAME_DATA}/lightPred/data/raw_npy'" "})\n"),
    ("data_generation_fn=create_train_test_dfs,", "data_generation_fn=multidesa_data.create_train_test_dfs,")])
s = resub(s, [(r"args_dir = '[^']*/nn/full_config\.yaml'", f"args_dir = '{DESA}/nn/full_config_leakfree.yaml'")])
open(f"{DESA}/src/lightspec_leakfree.py", "w").write(s.replace("drop_last=True", "drop_last=False"))
print(f"{len(k)} stars -> {D}")
