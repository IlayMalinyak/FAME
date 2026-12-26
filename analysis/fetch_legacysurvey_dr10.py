#!/usr/bin/env python3
"""Cross-match our stars against the Legacy Survey DR10 tractor catalogue and
pull every AION `LegacySurvey*` SCALAR modality.

WHY THIS EXISTS — the "AION is Gaia-only" premise was wrong
-----------------------------------------------------------
The decision to run AION on Gaia alone rested on an SDSS cross-match of
42/144,974 (0.03%). That number is real but it does NOT generalise, for two
reasons:

  1. SDSS is a SPECTROSCOPIC survey — a sparse, colour-selected target list. The
     Legacy Survey is an IMAGING survey: it catalogues everything it detects in
     its footprint. Generalising a spectroscopic hit rate to an imaging
     catalogue is the same class of error as quoting a sky-CELL bound as
     coverage.
  2. The notes justified skipping Legacy-south with "our Kepler field is
     NORTH". Only 5.0% of this sample is in the Kepler field — it is all-sky
     TESS, median dec +34.7 deg, and 46% of it sits below dec +32, squarely
     inside DECaLS/DES.

Measured here (random 1,000-star sample, 1" radius): **51.5%** match, median
separation 0.207". Non-matches are footprint-driven, not saturation — bright
G<12 stars match at 60-71%. Of the matches, >=97% carry every flux plus ebv.
`shape_*` are ~0 for 99% of them, which is correct: these are point sources
(type PSF), and that is exactly what those columns should say about a star.

WHAT IT WRITES
--------------
One npz keyed on our `star_ids`, carrying `has_ls` plus the 12 scalars AION
accepts (`LegacySurveyFluxG/R/I/Z/W1/W2/W3/W4`, `LegacySurveyEBV`,
`LegacySurveyShapeE1/E2/R`) and the MATCHED tractor ra/dec, which
`fetch_ls_cutouts.py` then uses as cutout centres.

🔑 Fluxes are passed to AION RAW, in tractor nanomaggies — the scalar codec's
`_encode()` is the identity and its quantiser statistics ship pretrained. Do not
normalise. Same rule as the Gaia fluxes in `build_aion_gaia_inputs.py`.

🚩 `flux_i` is DR10-only (DECam). It is nonzero for ~76% of matches vs ~98% for
g/r/z, because the i-band is DECam-south. Left as-is; AION sees a real zero.

Resumable: one npz shard per chunk under --out-dir, skipped if present, so a
preempted run resubmits cleanly.
"""
from __future__ import annotations

import argparse
import io
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree

TAP = "https://datalab.noirlab.edu/tap/sync"
# The 12 AION LegacySurvey scalar modalities, plus what we need to match/inspect.
COLS = ["ra", "dec", "flux_g", "flux_r", "flux_i", "flux_z",
        "flux_w1", "flux_w2", "flux_w3", "flux_w4", "ebv",
        "shape_e1", "shape_e2", "shape_r", "type"]
SCALARS = [c for c in COLS if c not in ("ra", "dec", "type")]


def unit(r, d):
    r, d = np.radians(np.asarray(r, float)), np.radians(np.asarray(d, float))
    return np.stack([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)], 1)


def query(rr, dd, table, radius, retries, timeout):
    """One ADQL call covering a chunk of stars, as an OR of tiny ra/dec boxes.

    A box-OR beats one CONTAINS/CIRCLE per star because it stays on the plain
    ra/dec btree index, and beats a full-table cone-join because the planner
    never sees the whole catalogue.
    """
    rad = radius / 3600.0
    terms = []
    for r, d in zip(rr, dd):
        dr = rad / max(np.cos(np.radians(d)), 1e-3)
        terms.append(f"(ra BETWEEN {r - dr:.8f} AND {r + dr:.8f} AND "
                     f"dec BETWEEN {d - rad:.8f} AND {d + rad:.8f})")
    sql = f"SELECT {','.join(COLS)} FROM {table} WHERE " + " OR ".join(terms)
    delay, err = 5.0, "?"
    for _ in range(retries):
        try:
            resp = requests.post(TAP, data={"REQUEST": "doQuery", "LANG": "ADQL",
                                            "FORMAT": "csv", "QUERY": sql},
                                 timeout=timeout)
            if resp.status_code == 200:
                return pd.read_csv(io.StringIO(resp.text))
            err = f"HTTP {resp.status_code}: {resp.text[:160]}"
        except Exception as e:  # noqa: BLE001
            err = str(e)[:160]
        time.sleep(delay)
        delay = min(delay * 2, 120.0)
    raise RuntimeError(err)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", default="multimodal_alignment/logs/aion_inputs/"
                                       "aion_gaia_table.npz",
                    help="npz with star_ids/ra/dec")
    ap.add_argument("--out-dir", default="multimodal_alignment/logs/aion_inputs/"
                                         "ls_dr10_shards")
    ap.add_argument("--out", default="multimodal_alignment/logs/aion_inputs/"
                                     "ls_dr10_match.npz")
    ap.add_argument("--survey-table", default="ls_dr10.tractor")
    ap.add_argument("--radius-arcsec", type=float, default=1.0)
    ap.add_argument("--chunk", type=int, default=60, help="stars per ADQL call")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--limit", type=int, default=0, help="debug: first N stars")
    args = ap.parse_args()

    z = np.load(args.table)
    sids, ra, dec = z["star_ids"], z["ra"].astype(float), z["dec"].astype(float)
    if args.limit:
        sids, ra, dec = sids[:args.limit], ra[:args.limit], dec[:args.limit]
    ok = np.isfinite(ra) & np.isfinite(dec)
    idx_ok = np.flatnonzero(ok)
    print(f"[ids] {len(sids)} stars, {ok.sum()} with ra/dec", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks = [idx_ok[i:i + args.chunk]
              for i in range(0, len(idx_ok), args.chunk)]
    todo = [(c, out_dir / f"chunk_{i:06d}.npz")
            for i, c in enumerate(chunks) if not (out_dir / f"chunk_{i:06d}.npz").exists()]
    print(f"[plan] {len(chunks)} chunks of {args.chunk}; {len(todo)} to fetch",
          flush=True)

    chord = 2 * np.sin(np.radians(args.radius_arcsec / 3600.0) / 2)

    def work(job):
        rows, path = job
        df = query(ra[rows], dec[rows], args.survey_table,
                   args.radius_arcsec, args.retries, args.timeout)
        n = len(rows)
        out = {"rows": rows, "matched": np.zeros(n, bool),
               "m_ra": np.full(n, np.nan), "m_dec": np.full(n, np.nan)}
        for c in SCALARS:
            out[c] = np.full(n, np.nan, np.float64)
        if len(df):
            tree = cKDTree(unit(df.ra.values, df.dec.values))
            dist, j = tree.query(unit(ra[rows], dec[rows]), k=1,
                                 distance_upper_bound=chord)
            m = np.isfinite(dist)
            out["matched"] = m
            if m.any():
                sub = df.iloc[j[m]]
                out["m_ra"][m] = sub.ra.values
                out["m_dec"][m] = sub.dec.values
                for c in SCALARS:
                    out[c][m] = pd.to_numeric(sub[c], errors="coerce").values
        np.savez_compressed(path, **out)
        return int(out["matched"].sum()), n

    t0, done, hit, seen = time.time(), 0, 0, 0
    if todo:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for h, n in ex.map(work, todo):
                done += 1
                hit += h
                seen += n
                if done % 25 == 0 or done == len(todo):
                    el = time.time() - t0
                    rate = done / max(el, 1e-9)
                    print(f"  [q] {done}/{len(todo)} chunks  match "
                          f"{100 * hit / max(seen, 1):.1f}%  {el:.0f}s  "
                          f"eta {(len(todo) - done) / max(rate, 1e-9) / 60:.1f} min",
                          flush=True)

    # ---- merge every shard back onto the original star order ----------------
    N = len(sids)
    has = np.zeros(N, bool)
    m_ra, m_dec = np.full(N, np.nan), np.full(N, np.nan)
    sc = {c: np.full(N, np.nan, np.float64) for c in SCALARS}
    nsh = 0
    for i in range(len(chunks)):
        p = out_dir / f"chunk_{i:06d}.npz"
        if not p.exists():
            continue
        d = np.load(p)
        r = d["rows"]
        has[r] = d["matched"]
        m_ra[r], m_dec[r] = d["m_ra"], d["m_dec"]
        for c in SCALARS:
            sc[c][r] = d[c]
        nsh += 1
    if nsh < len(chunks):
        print(f"[warn] {len(chunks) - nsh} shards missing — rerun to fill",
              flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, star_ids=sids, has_ls=has,
                        ls_ra=m_ra, ls_dec=m_dec, **sc)
    print(f"\n[out] {args.out}")
    print(f"[MATCH] {has.sum()}/{N} = {100 * has.mean():.2f}% within "
          f"{args.radius_arcsec}\"")
    for c in SCALARS:
        v = sc[c][has]
        print(f"   {c:9s} finite {100 * np.isfinite(v).mean():5.1f}%  "
              f"nonzero {100 * (np.isfinite(v) & (v != 0)).mean():5.1f}%")


if __name__ == "__main__":
    main()
