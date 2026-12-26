#!/usr/bin/env python3
"""The extra inputs Leung & Bovy's model can take, for the FAME probe stars.

One Gaia-archive query per call: Gaia G/BP/RP magnitudes, parallax and the columns the parallax zero-point
needs, and 2MASS J/H/Ks through the archive's precomputed best-neighbour crossmatch.
Derived as in their Dataset_Reduction.ipynb:
  bprp      = phot_bp_mean_mag - phot_rp_mean_mag
  jh, jk    = J - H, J - Ks (2MASS)
  g_fakemag = astroNN.gaia.mag_to_fakemag(G, parallax_zp_corrected) = parallax[mas] * 10**(0.2 * G)
              (Leung & Bovy 2019, MNRAS 489, 2079, eq. 1); zero point from Lindegren et al. 2021 (A&A 649, A4)
E(B-V) (their logebv, mwdust Combined19) is NOT produced here.

    python3 analysis/fetch_lb_native_inputs.py --table <aion_gaia_table.npz> --out <lb_native_inputs.npz>
"""
import argparse
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--table", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()

from astropy.table import Table  # noqa: E402
from astroquery.gaia import Gaia  # noqa: E402

sid = np.load(a.table)["star_ids"].astype("int64")
q_ids = sid[: a.limit] if a.limit else sid
# Two queries: one left-join chain through gaiadr1.tmass_original_valid returns HTTP 500 from the archive
# inner joins through the join table work.
QG = """SELECT g.source_id, g.parallax, g.phot_g_mean_mag, g.phot_bp_mean_mag, g.phot_rp_mean_mag,
       g.nu_eff_used_in_astrometry, g.pseudocolour, g.ecl_lat, g.astrometric_params_solved
FROM tap_upload.ids AS u JOIN gaiadr3.gaia_source AS g ON g.source_id = u.source_id"""
QT = """SELECT x.source_id, t.j_m, t.h_m, t.ks_m, t.ph_qual
FROM tap_upload.ids AS u
JOIN gaiadr3.tmass_psc_xsc_best_neighbour AS x ON x.source_id = u.source_id
JOIN gaiadr3.tmass_psc_xsc_join AS j ON j.clean_tmass_psc_xsc_oid = x.clean_tmass_psc_xsc_oid
JOIN gaiadr1.tmass_original_valid AS t ON t.designation = j.original_psc_source_id"""


def run(q):
    # the archive returned exactly 50,000 rows for a 144,974-id upload (anonymous cap), so upload in chunks
    parts = []
    for i in range(0, len(q_ids), 40000):
        chunk = Table({"source_id": q_ids[i:i + 40000]})
        d = Gaia.launch_job_async(q, upload_resource=chunk, upload_table_name="ids").get_results().to_pandas()
        assert len(d) < 50000, "row cap hit, lower the chunk size"
        parts.append(d)
    d = pd.concat(parts)
    d.columns = [c.lower() for c in d.columns]
    return d.drop_duplicates("source_id").set_index("source_id")


r = run(QG).reindex(sid).join(run(QT))
print(f"[tap] {r.parallax.notna().sum()} of {len(sid)} ids returned; 2MASS J/H/Ks for {(r.j_m.notna() & r.h_m.notna() & r.ks_m.notna()).sum()}")

plx = r.parallax.to_numpy(float)
zp_applied = False
try:
    from zero_point import zpt
    zpt.load_tables()
    ok = r.astrometric_params_solved.isin([31, 95]).to_numpy() & np.isfinite(plx)
    zp = np.full(len(r), np.nan)
    zp[ok] = zpt.get_zpt(r.phot_g_mean_mag.to_numpy(float)[ok], r.nu_eff_used_in_astrometry.to_numpy(float)[ok],
                         r.pseudocolour.to_numpy(float)[ok], r.ecl_lat.to_numpy(float)[ok],
                         r.astrometric_params_solved.to_numpy(float)[ok], _warnings=False)
    plx = plx - np.nan_to_num(zp)
    zp_applied = True
    print(f"[zp ] Lindegren zero point applied to {np.isfinite(zp).sum()} stars, median {np.nanmedian(zp):+.4f} mas")
except ImportError:
    print("[zp ] ASSUMPTION: zero_point package missing, parallax NOT zero-point corrected")
G = r.phot_g_mean_mag.to_numpy(float)
fakemag = np.where(plx > 0, plx * 10 ** (0.2 * G), np.nan)       # non-positive parallax -> missing, as in their cuts
out = dict(star_ids=sid, bprp=(r.phot_bp_mean_mag - r.phot_rp_mean_mag).to_numpy(float),
           jh=(r.j_m - r.h_m).to_numpy(float), jk=(r.j_m - r.ks_m).to_numpy(float), g_fakemag=fakemag,
           ph_qual=r.ph_qual.fillna("").astype(str).to_numpy(), zp_applied=zp_applied)
for k in ("bprp", "jh", "jk", "g_fakemag"):
    print(f"[out] {k}: finite {np.isfinite(out[k]).sum()}, median {np.nanmedian(out[k]):.3f}")
tmp = a.out + f".tmp{os.getpid()}.npz"
np.savez(tmp, **out)
os.replace(tmp, a.out)
print("[done]", a.out)
