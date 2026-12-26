#!/usr/bin/env python3
"""Leung & Bovy's extinction input (`logebv`) for the FAME probe stars.

Reproduces Dataset_Reduction.ipynb (astroNN_stars_foundation) step by step:
  distance samples  = 1 / N(parallax_zp_corrected, parallax_error), `--samples` draws per star
  parallax is bad   -> NaN  if parallax_error > 0.1 mas or RUWE > 1.4
  parallax <= 0 with good astrometry -> 99 kpc (far away); other negative draws -> NaN
  E(B-V)            = mwdust.Combined19(l, b, d) per draw; > 10 -> NaN; <= 0 -> exp(-7)
  logebv            = nanmedian over draws of ln E(B-V)   (natural log, as in their notebook)
Gaia columns come from the archive (TAP upload, 40k-id chunks), l and b from gaiadr3.gaia_source.
The parallax zero point is Lindegren et al. 2021 only, the same convention as g_fakemag in
fetch_lb_native_inputs.py; the notebook adds their +0.005 (G-13) mas term, at most 0.02 mas, which moves
the distance of these G < 17 stars by < 2 %.

    DUST_DIR=$FAME_DATA/dust_maps python3 analysis/fetch_lb_ebv.py --table <aion_gaia_table.npz> --out <lb_ebv.npz>
"""
import argparse
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--table", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--samples", type=int, default=1000, help="parallax draws per star (notebook: 1000)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()

sid = np.load(a.table)["star_ids"].astype("int64")
q_ids = sid[: a.limit] if a.limit else sid
gaia_cache = a.out + ".gaia.parquet"
if os.path.isfile(gaia_cache):
    r = pd.read_parquet(gaia_cache).set_index("source_id").reindex(sid)
else:
    from astropy.table import Table
    from astroquery.gaia import Gaia
    Q = """SELECT g.source_id, g.parallax, g.parallax_error, g.ruwe, g.l, g.b, g.phot_g_mean_mag,
           g.nu_eff_used_in_astrometry, g.pseudocolour, g.ecl_lat, g.astrometric_params_solved
    FROM tap_upload.ids AS u JOIN gaiadr3.gaia_source AS g ON g.source_id = u.source_id"""
    parts = []
    for i in range(0, len(q_ids), 40000):   # anonymous archive cap is 50,000 rows per query
        chunk = Table({"source_id": q_ids[i:i + 40000]})
        d = Gaia.launch_job_async(Q, upload_resource=chunk, upload_table_name="ids").get_results().to_pandas()
        assert len(d) < 50000, "row cap hit, lower the chunk size"
        parts.append(d)
    r = pd.concat(parts)
    r.columns = [c.lower() for c in r.columns]
    r = r.drop_duplicates("source_id")
    r.to_parquet(gaia_cache, index=False)
    r = r.set_index("source_id").reindex(sid)
print(f"[tap] {r.parallax.notna().sum()} of {len(sid)} ids returned", flush=True)

from zero_point import zpt  # noqa: E402
zpt.load_tables()
plx = r.parallax.to_numpy(float)
ok = r.astrometric_params_solved.isin([31, 95]).to_numpy() & np.isfinite(plx)
zp = np.full(len(r), np.nan)
zp[ok] = zpt.get_zpt(r.phot_g_mean_mag.to_numpy(float)[ok], r.nu_eff_used_in_astrometry.to_numpy(float)[ok],
                     r.pseudocolour.to_numpy(float)[ok], r.ecl_lat.to_numpy(float)[ok],
                     r.astrometric_params_solved.to_numpy(float)[ok], _warnings=False)
plx_c = plx - np.nan_to_num(zp)
perr = r.parallax_error.to_numpy(float)
ruwe = r.ruwe.to_numpy(float)
plx_c[(perr > 0.1) | (ruwe > 1.4)] = np.nan
good = np.isfinite(plx_c) & np.isfinite(perr)
print(f"[plx] usable parallax (err <= 0.1 mas, RUWE <= 1.4): {good.sum()}", flush=True)

import mwdust  # noqa: E402
from scipy import interpolate  # noqa: E402
c19 = mwdust.Combined19()
rng = np.random.default_rng(a.seed)
l, b = r.l.to_numpy(float), r.b.to_numpy(float)
logebv = np.full(len(sid), np.nan)
logebv_err = np.full(len(sid), np.nan)
idx = np.flatnonzero(good)
# Combined19.__call__ costs 0.23 s per sightline in the pixel lookup; one vectorised lookup plus the same
# k=1 spline over the map's 120 distance moduli reproduces it exactly (checked, max |diff| = 0).
pix = c19._lbIndx(l[idx], b[idx])
for k, i in enumerate(idx):
    if pix[k] == -1:
        continue
    d = 1.0 / rng.normal(plx_c[i], perr[i], a.samples)
    if plx[i] <= 0:
        d[:] = 99.0
    d[d < 0] = np.nan
    fin = np.isfinite(d)
    if not fin.any():
        continue
    e = np.full(a.samples, np.nan)
    spline = interpolate.InterpolatedUnivariateSpline(c19._distmods, c19._best_fit[pix[k]], k=c19._interpk)
    e[fin] = spline(5.0 * np.log10(d[fin]) + 10.0)
    e[e > 10.0] = np.nan
    e[e <= 0.0] = np.exp(-7.0)
    le = np.log(e)
    if np.isfinite(le).any():
        logebv[i] = np.nanmedian(le)
        logebv_err[i] = 1.4826 * np.nanmedian(np.abs(le - logebv[i]))
    if k % 10000 == 0:
        print(f"[c19] {k}/{len(idx)}", flush=True)
print(f"[out] logebv finite {np.isfinite(logebv).sum()}, percentiles 5/50/95: "
      f"{np.nanpercentile(logebv, [5, 50, 95]).round(2)}", flush=True)
tmp = a.out + f".tmp{os.getpid()}.npz"
np.savez(tmp, star_ids=sid, logebv=logebv, logebv_err=logebv_err, samples=a.samples)
os.replace(tmp, a.out)
print(f"[out] {a.out}")
