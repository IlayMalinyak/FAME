#!/usr/bin/env python3
"""Fetch DESI DR1 / SDSS DR17 spectra for AION's `DESISpectrum` / `SDSSSpectrum`.

WHY BOTHER AT 2%
----------------
Coverage is small — measured on a random sample: DESI DR1 **1.83%** (~2,460
stars), SDSS DR17 **0.33%** (~440). Neither carries the headline. They are here
because the question being answered is "what does AION look like at its true
maximum on OUR stars", and ~2,460 stars clears the 300-star probe floor
comfortably, so the DESI subset supports its own paired comparison.

🚩 SDSS at ~440 is BELOW the floor used elsewhere in this project for a
standalone arm. Fetch it, feed it, but do not report an SDSS-only regression.

WHERE THE DATA COMES FROM
-------------------------
Two steps, because the spectra and their sky positions live in different
services:
  1. NOIRLab Data Lab TAP gives the positional match and the spectrum id
     (`desi_dr1.zpix.targetid`, `sdss_dr17.specobj.specobjid`). Same box-OR
     chunking as `fetch_legacysurvey_dr10.py`.
  2. SPARCL `retrieve_by_specid` returns flux / ivar / mask / wavelength, which
     is exactly the four-array signature `DESISpectrum` wants.

🔑 Spectra have RAGGED lengths, so they are padded to a common length per survey
and the pad region is marked in `mask`. That is what AION's mask argument is
for — `SpectrumCodec` computes a masked-mean normalisation, so a padded tail
that is correctly masked does not shift the normalisation.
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
# 🐞 `sdss_dr17.specobj.specobjid` is NOT the id SPARCL keys SDSS on — retrieving
# by it returns "no records available". DESI's `targetid` IS SPARCL's specid, so
# only SDSS needs the extra hop: TAP tells us WHICH stars have a spectrum (else
# we would run 134k find() calls), then SPARCL's own positional find() resolves
# each of those few hundred to a real specid.
SURVEYS = {
    "desi": dict(table="desi_dr1.zpix", ra="mean_fiber_ra", dec="mean_fiber_dec",
                 sid="targetid", dataset="DESI-DR1", resolve=False),
    "sdss": dict(table="sdss_dr17.specobj", ra="ra", dec="dec",
                 sid="specobjid", dataset="SDSS-DR17", resolve=True),
}


def unit(r, d):
    r, d = np.radians(np.asarray(r, float)), np.radians(np.asarray(d, float))
    return np.stack([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)], 1)


def tap_chunk(args):
    rr, dd, cfg, radius, timeout = args
    rad = radius / 3600.0
    terms = []
    for r, d in zip(rr, dd):
        dr = rad / max(np.cos(np.radians(d)), 1e-3)
        terms.append(f"({cfg['ra']} BETWEEN {r - dr:.8f} AND {r + dr:.8f} AND "
                     f"{cfg['dec']} BETWEEN {d - rad:.8f} AND {d + rad:.8f})")
    sql = (f"SELECT {cfg['ra']},{cfg['dec']},{cfg['sid']} "
           f"FROM {cfg['table']} WHERE " + " OR ".join(terms))
    for _ in range(4):
        try:
            resp = requests.post(TAP, data={"REQUEST": "doQuery", "LANG": "ADQL",
                                            "FORMAT": "csv", "QUERY": sql},
                                 timeout=timeout)
            if resp.status_code == 200:
                return pd.read_csv(io.StringIO(resp.text))
        except Exception:  # noqa: BLE001
            pass
        time.sleep(5.0)
    return None


def crossmatch(ra, dec, cfg, radius, chunk, workers, timeout, cache=None):
    """Return (matched bool[N], specid int64[N]) against one survey.

    cache: path prefix. Every 200 chunks are written to <cache>_<k>.csv and read back on a rerun, so a job
    killed by a time limit resumes (the full test set needs ~8 h per survey; CPU jobs here get 4 h)."""
    n = len(ra)
    ok = np.flatnonzero(np.isfinite(ra) & np.isfinite(dec))
    jobs = [(ra[ok[i:i + chunk]], dec[ok[i:i + chunk]], cfg, radius, timeout)
            for i in range(0, len(ok), chunk)]
    frames = []
    cols = [cfg["ra"], cfg["dec"], cfg["sid"]]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for b in range(0, len(jobs), 200):
            f = Path(f"{cache}_{b // 200:04d}.csv") if cache else None
            if f is not None and f.exists():
                blk = pd.read_csv(f)
            else:
                got = [df for df in ex.map(tap_chunk, jobs[b:b + 200]) if df is not None and len(df)]
                blk = pd.concat(got, ignore_index=True) if got else pd.DataFrame(columns=cols)
                if f is not None:
                    blk.to_csv(f.with_suffix(".tmp"), index=False)
                    f.with_suffix(".tmp").replace(f)
            if len(blk):
                frames.append(blk)
            print(f"    [tap] {min(b + 200, len(jobs))}/{len(jobs)} chunks", flush=True)
    matched = np.zeros(n, bool)
    sid = np.zeros(n, np.int64)
    if not frames:
        return matched, sid
    cat = pd.concat(frames, ignore_index=True).drop_duplicates(subset=cfg["sid"])
    tree = cKDTree(unit(cat[cfg["ra"]].values, cat[cfg["dec"]].values))
    chord = 2 * np.sin(np.radians(radius / 3600.0) / 2)
    dist, j = tree.query(unit(ra[ok], dec[ok]), k=1, distance_upper_bound=chord)
    m = np.isfinite(dist)
    matched[ok[m]] = True
    sid[ok[m]] = cat[cfg["sid"]].values[j[m]].astype(np.int64)
    return matched, sid


def resolve_specids(ra, dec, rows, dataset, radius, workers):
    """Ask SPARCL itself for the specid nearest each already-matched star.

    Only called for surveys whose catalogue id is not SPARCL's specid, and only
    on rows TAP already flagged, so this is a few hundred calls, not 134k.
    """
    from sparcl.client import SparclClient
    cl = SparclClient()
    rad = radius / 3600.0
    out = np.zeros(len(rows), np.int64)

    def one(k):
        i = rows[k]
        d = rad
        dr = rad / max(np.cos(np.radians(dec[i])), 1e-3)
        try:
            r = cl.find(outfields=["specid", "ra", "dec"],
                        constraints={"data_release": [dataset],
                                     "ra": [ra[i] - dr, ra[i] + dr],
                                     "dec": [dec[i] - d, dec[i] + d]}, limit=5)
        except Exception:  # noqa: BLE001
            return
        recs = [x for x in r.records if x.get("specid") is not None]
        if not recs:
            return
        p = unit([x["ra"] for x in recs], [x["dec"] for x in recs])
        q = unit([ra[i]], [dec[i]])[0]
        out[k] = int(recs[int(np.argmin(((p - q) ** 2).sum(1)))]["specid"])

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, range(len(rows))))
    print(f"    [resolve] {(out != 0).sum()}/{len(rows)} specids resolved",
          flush=True)
    return out


def retrieve(specids, dataset, batch):
    """SPARCL retrieval -> dict specid -> (flux, ivar, mask, wavelength)."""
    from sparcl.client import SparclClient
    cl = SparclClient()
    out = {}
    for i in range(0, len(specids), batch):
        blk = [int(s) for s in specids[i:i + batch]]
        res = None
        for _ in range(6):   # SPARCL throttles ("available in 34 seconds"); one failed batch would lose all its stars
            try:
                res = cl.retrieve_by_specid(
                    blk, dataset_list=[dataset],
                    include=["specid", "flux", "ivar", "mask", "wavelength"])
                break
            except Exception as e:  # noqa: BLE001
                print(f"    [warn] batch {i}: {str(e)[:160]}", flush=True)
                time.sleep(60.0)
        if res is None:
            continue
        for r in res.records:
            try:
                out[int(r.specid)] = (np.asarray(r.flux, np.float32),
                                      np.asarray(r.ivar, np.float32),
                                      np.asarray(r.mask).astype(bool),
                                      np.asarray(r.wavelength, np.float32))
            except Exception:  # noqa: BLE001
                continue
        print(f"    [sparcl] {min(i + batch, len(specids))}/{len(specids)} "
              f"requested, {len(out)} retrieved", flush=True)
    return out


def pack(order, got):
    """Ragged spectra -> padded (n, L) arrays; pad region marked in `mask`.

    AION's SpectrumCodec normalises by a MASKED mean, so a masked pad tail does
    not move the normalisation — this is why padding is safe here.
    """
    keep = [k for k, s in enumerate(order) if int(s) in got]
    if not keep:
        return None
    L = max(len(got[int(order[k])][0]) for k in keep)
    n = len(keep)
    flux = np.zeros((n, L), np.float32)
    ivar = np.zeros((n, L), np.float32)
    mask = np.ones((n, L), bool)          # True = invalid, filled in below
    wave = np.zeros((n, L), np.float32)
    for a, k in enumerate(keep):
        f, iv, mk, wl = got[int(order[k])]
        m = len(f)
        flux[a, :m], ivar[a, :m], wave[a, :m] = f, iv, wl
        mask[a, :m] = mk
    return np.asarray(keep), flux, ivar, mask, wave


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", default="multimodal_alignment/logs/aion_inputs/"
                                       "aion_gaia_table.npz")
    ap.add_argument("--out", default="multimodal_alignment/logs/aion_inputs/"
                                     "aion_spectra.npz")
    ap.add_argument("--surveys", nargs="+", default=["desi", "sdss"],
                    choices=list(SURVEYS))
    ap.add_argument("--radius-arcsec", type=float, default=1.0)
    ap.add_argument("--chunk", type=int, default=60)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--batch", type=int, default=200, help="SPARCL batch size")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    z = np.load(args.table)
    sids, ra, dec = z["star_ids"], z["ra"].astype(float), z["dec"].astype(float)
    if args.limit:
        sids, ra, dec = sids[:args.limit], ra[:args.limit], dec[:args.limit]
    print(f"[ids] {len(sids)} stars", flush=True)

    blob = {"star_ids": sids}
    for name in args.surveys:
        cfg = SURVEYS[name]
        print(f"\n[{name}] cross-matching {cfg['table']}", flush=True)
        t0 = time.time()
        matched, sid = crossmatch(ra, dec, cfg, args.radius_arcsec, args.chunk,
                                  args.workers, args.timeout,
                                  cache=None if args.limit else f"{args.out}.tap_{name}")
        print(f"[{name}] {matched.sum()}/{len(sids)} = "
              f"{100 * matched.mean():.2f}% in {time.time() - t0:.0f}s",
              flush=True)
        blob[f"has_{name}"] = matched
        blob[f"specid_{name}"] = sid
        rows = np.flatnonzero(matched)
        if not len(rows):
            continue
        if cfg["resolve"]:
            sid[rows] = resolve_specids(ra, dec, rows, cfg["dataset"],
                                        args.radius_arcsec, args.workers)
            rows = rows[sid[rows] != 0]
            if not len(rows):
                print(f"[{name}] no specids resolved", flush=True)
                blob[f"has_{name}"] = np.zeros(len(sids), bool)
                continue
        got = retrieve(sid[rows], cfg["dataset"], args.batch)
        packed = pack(sid[rows], got)
        if packed is None:
            print(f"[{name}] no spectra retrieved", flush=True)
            blob[f"has_{name}"] = np.zeros(len(sids), bool)
            continue
        keep, flux, ivar, mask, wave = packed
        blob[f"rows_{name}"] = rows[keep]
        blob[f"flux_{name}"] = flux
        blob[f"ivar_{name}"] = ivar
        blob[f"mask_{name}"] = mask
        blob[f"wave_{name}"] = wave
        final = np.zeros(len(sids), bool)
        final[rows[keep]] = True
        blob[f"has_{name}"] = final
        print(f"[{name}] packed {flux.shape} — {final.sum()} stars with a "
              f"usable spectrum", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **blob)
    print(f"\n[out] {args.out}")


if __name__ == "__main__":
    main()
