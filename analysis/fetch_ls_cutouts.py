#!/usr/bin/env python3
"""Pull Legacy Survey DR10 image cutouts for AION's `LegacySurveyImage` modality.

WHY
---
`tok_image` is AION's richest modality and its native training domain — 576 of
its tokens, against 116 for the whole Gaia block. Running AION without it on
stars that HAVE Legacy Survey coverage understates the model. See
`fetch_legacysurvey_dr10.py` for why the "Gaia-only" premise was wrong.

FORMAT — taken from AION's own Tutorial.ipynb, not guessed
----------------------------------------------------------
    fits.getdata("https://www.legacysurvey.org/viewer/cutout.fits"
                 "?ra=..&dec=..&layer=ls-dr10&pixscale=0.262")   -> (4, H, W)
    LegacySurveyImage(flux=..., bands=["DES-G","DES-R","DES-I","DES-Z"])

The tokenizer operates on the CENTRAL 96x96 and crops/pads anything else, so we
request size=96 directly and move ~7x less data than the 256 default.

🚩 BANDS. `aion/codecs/preprocessing/band_to_index.py` knows only HSC-* and
DES-* bands, so a stamp is typed as DECam. DECam *i* exists only over the DES
footprint: measured here, the 4-band rate swings from 0/500 to 500/500 between
consecutive blocks depending on sky region, averaging far below half.
🔑 That is NOT a reason to drop 3-band stamps. `ImagePadder` places the bands you
name at their BAND_TO_INDEX slots and MASKS the rest, so grz is passed as three
bands and the absent i channel is masked — whereas passing grz as griz would
tell the model it measured an i-band flux of exactly zero. We therefore fetch
everything and let `run_aion_embeddings.py` group by the band set it finds in the
pixels (`--min-bands`, default 3).

🚩 POLITENESS. legacysurvey.org is a shared community service and a cutout costs
~8 s. `--workers` defaults to 12, backs off on 429/503, and does NOT retry a
500 — in this service a 500 overwhelmingly means "no coverage here", so retrying
it burns the service's time to rediscover a permanent answer.

Resumable by design: one npz shard per block under --out-dir, skipped when
present, so a preempted or interrupted run resumes for free.
"""
from __future__ import annotations

import argparse
import io
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

URL = ("https://www.legacysurvey.org/viewer/cutout.fits"
       "?ra={ra:.7f}&dec={dec:.7f}&layer={layer}&pixscale={ps}&size={n}&bands=griz")
BANDS = ["DES-G", "DES-R", "DES-I", "DES-Z"]


def fetch_one(ra, dec, layer, ps, n, retries, timeout):
    """Return (4,n,n) float32 or None. None means 'no image', not 'try later'."""
    from astropy.io import fits
    url = URL.format(ra=ra, dec=dec, layer=layer, ps=ps, n=n)
    delay = 4.0
    for a in range(retries):
        try:
            r = requests.get(url, timeout=timeout)
            if r.status_code == 200 and len(r.content) > 1000:
                d = fits.getdata(io.BytesIO(r.content))
                d = np.asarray(d, dtype=np.float32)
                if d.ndim != 3 or d.shape[0] != 4:
                    return None
                return d
            if r.status_code in (500, 404):
                return None          # permanent: outside footprint
            if r.status_code not in (429, 502, 503, 504):
                return None
        except Exception:  # noqa: BLE001
            pass
        if a < retries - 1:
            time.sleep(delay)
            delay = min(delay * 2, 90.0)
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--match", default="multimodal_alignment/logs/aion_inputs/"
                                       "ls_dr10_match.npz")
    ap.add_argument("--out-dir", default="multimodal_alignment/logs/aion_inputs/"
                                         "ls_cutouts")
    ap.add_argument("--layer", default="ls-dr10")
    ap.add_argument("--pixscale", type=float, default=0.262)
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--block", type=int, default=500, help="stars per npz shard")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--min-bands", type=int, default=1,
                    help="drop a cutout with fewer than this many non-empty planes")
    ap.add_argument("--limit", type=int, default=0, help="debug: first N matched")
    # 🔑 Two workers (a local run + the sbatch resuming) both walk the todo list
    # in the same order, so they collide on almost every block and the second one
    # buys nothing. Point one of them at the other end with --reverse and they
    # meet in the middle, roughly halving wall-clock. Correctness does not depend
    # on this — the atomic write and the start-of-block re-check handle overlap —
    # it is purely about not doing the same work twice.
    ap.add_argument("--reverse", action="store_true",
                    help="walk blocks last-to-first (use on the SECOND worker)")
    args = ap.parse_args()

    z = np.load(args.match)
    sids, has = z["star_ids"], z["has_ls"]
    ra, dec = z["ls_ra"], z["ls_dec"]
    sel = np.flatnonzero(has & np.isfinite(ra) & np.isfinite(dec))
    if args.limit:
        sel = sel[:args.limit]
    print(f"[ids] {len(sel)} LS-matched stars to cut out "
          f"(of {len(sids)} total)", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    blocks = [sel[i:i + args.block] for i in range(0, len(sel), args.block)]
    todo = [(i, b) for i, b in enumerate(blocks)
            if not (out_dir / f"cut_{i:05d}.npz").exists()]
    if args.reverse:
        todo.reverse()
    print(f"[plan] {len(blocks)} blocks of {args.block}; {len(todo)} to fetch"
          f"{' (REVERSE order)' if args.reverse else ''}", flush=True)

    t0 = [time.time()]
    ndone = [0]

    def do_block(job):
        bi, rows = job
        # 🚩 Re-check at block START, not only at startup. A second worker (the
        # sbatch resuming while a local run is still going) computed its todo
        # list minutes ago; without this both would refetch the same 500 stamps.
        if (out_dir / f"cut_{bi:05d}.npz").exists():
            print(f"  [cut] block {bi} finished by another worker - skip",
                  flush=True)
            return 0, 0
        img = np.zeros((len(rows), 4, args.size, args.size), np.float32)
        ok = np.zeros(len(rows), bool)
        # 🔑 Per-band emptiness is recorded, not acted on here. The i band is
        # DECam-only, so "all 4 bands non-empty" is the test for a genuine
        # DES-griz stamp; a northern BASS/MzLS stamp comes back grz with an
        # empty i plane and must NOT be typed as DES-G/R/I/Z. Storing the count
        # lets run_aion_embeddings.py apply that cut without a refetch.
        nband = np.zeros(len(rows), np.int8)

        def one(k):
            d = fetch_one(float(ra[rows[k]]), float(dec[rows[k]]), args.layer,
                          args.pixscale, args.size, args.retries, args.timeout)
            if d is None or d.shape[1:] != (args.size, args.size):
                return
            nb = int((np.abs(d).sum(axis=(1, 2)) > 0).sum())
            if nb < args.min_bands:
                return
            img[k] = d
            nband[k] = nb
            ok[k] = True

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            list(ex.map(one, range(len(rows))))
        # 🚩 ATOMIC. Two processes writing one npz path concurrently produces a
        # TRUNCATED archive that only fails at read time, hours later. Write to a
        # pid-unique temp and os.replace, which is atomic on POSIX: the loser of
        # a race overwrites cleanly instead of interleaving.
        tmp = out_dir / f".cut_{bi:05d}.{os.getpid()}.tmp.npz"
        np.savez_compressed(tmp, rows=rows, star_ids=sids[rows], image=img,
                            ok=ok, nband=nband)
        os.replace(tmp, out_dir / f"cut_{bi:05d}.npz")
        ndone[0] += 1
        el = time.time() - t0[0]
        rate = ndone[0] / max(el, 1e-9)
        print(f"  [cut] block {ndone[0]}/{len(todo)}  ok {ok.sum()}/{len(rows)}"
              f" (4-band {int((nband == 4).sum())})"
              f"  {el / 60:.1f} min  eta "
              f"{(len(todo) - ndone[0]) / max(rate, 1e-9) / 3600:.1f} h",
              flush=True)
        return int(ok.sum()), len(rows)

    tot_ok = tot = 0
    for job in todo:                       # blocks serial, stars parallel inside
        a, b = do_block(job)
        tot_ok += a
        tot += b
    if tot:
        print(f"\n[done] {tot_ok}/{tot} cutouts retrieved "
              f"({100 * tot_ok / tot:.1f}%)", flush=True)
    print(f"[out] shards in {out_dir}")


if __name__ == "__main__":
    main()
