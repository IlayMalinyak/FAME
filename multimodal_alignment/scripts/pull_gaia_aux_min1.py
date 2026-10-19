"""Pull Gaia DR3 astrometry/photometry for the n>=1 (~8.28M) master so the aux
side-channel works on the full-cache run.

`multimodal_df_min1_starlevel.parquet` (8.28M unique gaia_source_id) lacks the
Gaia columns the 13-d aux side-channel (`load_gaia_aux`) needs. `load_gaia_aux`
uses exactly 7 raw columns: ruwe, astrometric_excess_noise, parallax,
parallax_error, pmra, pmdec, phot_g_mean_mag. We fetch those (+ a few extras for
parity) by uploaded source_id chunks (resumable async TAP), then merge onto the
min1 master → multimodal_df_min1_starlevel_gaiaaux.parquet.

Two backends (the Gaia archives are 'in evolution' / intermittently flaky during
DR4 prep, so having both helps):
  * vizier (DEFAULT): TAPVizieR `I/355/gaiadr3` (CDS) — Gaia DR3 mirror, columns
    renamed VizieR->gaia_source. astrometric_excess_noise == VizieR `epsi`.
  * esa: gaiadr3.gaia_source on the ESA archive (native column names).

Resumable: each 100k chunk writes <stage>/chunk_*.parquet and is skipped on
resume; a multi-pass loop retries failed chunks with exponential backoff.

Usage:
    python -m multimodal_alignment.scripts.pull_gaia_aux_min1 --test
    python -m multimodal_alignment.scripts.pull_gaia_aux_min1                 # vizier, full + merge
    python -m multimodal_alignment.scripts.pull_gaia_aux_min1 --backend esa
    python -m multimodal_alignment.scripts.pull_gaia_aux_min1 --merge-only
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

MASTER = "/home/ilay.kamai/work/multimodal/multimodal_df_min1_starlevel.parquet"
STAGE = "/home/ilay.kamai/work/multimodal/gaia_aux_min1_chunks"
OUT = "/home/ilay.kamai/work/multimodal/multimodal_df_min1_starlevel_gaiaaux.parquet"

# Sync TAP hard-caps results at MAXREC=2000 rows (async would allow more but is
# unusable here — this node's rotating-NAT egress 403s async result fetches). So
# chunks MUST stay under 2000 ids, and any chunk that comes back AT the cap is
# assumed silently truncated and rejected (the bug that produced 2000-row chunks
# from 50k-id queries). Threads parallelize the ~4200 small sync queries.
SYNC_CAP = 2000

# The 7 columns load_gaia_aux actually needs (first), + parity extras.
# Each backend defines (select_expr, rename_to_gaia_source_name).
_VIZIER = {
    "url": "https://tapvizier.cds.unistra.fr/TAPVizieR/tap",
    "table": '"I/355/gaiadr3"',
    "id": '"Source"',
    "cols": [
        ("RUWE", "ruwe"),
        ("epsi", "astrometric_excess_noise"),
        ("Plx", "parallax"),
        ("e_Plx", "parallax_error"),
        ("pmRA", "pmra"),
        ("pmDE", "pmdec"),
        ("Gmag", "phot_g_mean_mag"),
        ("BPmag", "phot_bp_mean_mag"),
        ("RPmag", "phot_rp_mean_mag"),
        ("RV", "radial_velocity"),
        ("e_RV", "radial_velocity_error"),
        ("Teff", "teff_gspphot"),
        ("logg", "logg_gspphot"),
        ("Dist", "distance_gspphot"),
    ],
}
_ESA = {
    "url": None,  # uses astroquery.gaia.Gaia
    "table": "gaiadr3.gaia_source",
    "id": "source_id",
    "cols": [(c, c) for c in [
        "ruwe", "astrometric_excess_noise", "parallax", "parallax_error",
        "pmra", "pmdec", "phot_g_mean_mag", "phot_bp_mean_mag",
        "phot_rp_mean_mag", "radial_velocity", "radial_velocity_error",
        "teff_gspphot", "logg_gspphot", "mh_gspphot", "distance_gspphot",
    ]],
}


def _adql(backend: dict) -> str:
    sel = ", ".join(f"g.{src} AS {dst}" for src, dst in backend["cols"])
    return (f"SELECT u.source_id, {sel} "
            f"FROM tap_upload.up AS u "
            f'JOIN {backend["table"]} AS g ON g.{backend["id"]} = u.source_id')


def _tap(backend: dict):
    if backend is _ESA:
        from astroquery.gaia import Gaia
        Gaia.ROW_LIMIT = -1
        return Gaia
    from astroquery.utils.tap.core import TapPlus
    return TapPlus(url=backend["url"])


def _run_chunk(tap, backend, ids, out, max_retries, base_sleep):
    from astropy.table import Table
    up_path = out.with_suffix(".xml")
    Table.from_pandas(pd.DataFrame({"source_id": ids})).write(
        str(up_path), format="votable", overwrite=True)
    for attempt in range(1, max_retries + 1):
        try:
            # SYNCHRONOUS (launch_job, not _async): submit+upload+result in ONE
            # request. This node is behind a rotating-NAT egress pool, so an
            # async job created from one IP gets a 403 when its result is fetched
            # from a different IP. Sync avoids the submit/poll IP split entirely.
            job = tap.launch_job(
                _adql(backend), upload_resource=str(up_path),
                upload_table_name="up", maxrec=SYNC_CAP)
            res = job.get_results().to_pandas()
            # Truncation guard: a result AT the sync cap means rows were silently
            # dropped. Chunks are sized < cap, so this must never trip normally.
            if len(res) >= SYNC_CAP:
                raise RuntimeError(
                    f"chunk returned {len(res)} rows >= MAXREC cap {SYNC_CAP} "
                    f"— silently truncated; reduce --chunk-size")
            res = res.rename(columns={"source_id": "gaia_source_id"})
            res.to_parquet(out, index=False)
            os.remove(up_path)
            print(f"    -> {len(res):,} matched, saved {out.name}", flush=True)
            return True
        except Exception as e:
            sleep = base_sleep * (2 ** (attempt - 1))
            print(f"    attempt {attempt}/{max_retries} FAILED "
                  f"({repr(e)[:90]}); sleep {sleep}s", flush=True)
            time.sleep(sleep)
    if up_path.exists():
        os.remove(up_path)
    return False


def pull(backend, chunk_size, test, workers=4, max_retries=6, base_sleep=20,
         max_passes=10):
    from concurrent.futures import ThreadPoolExecutor
    Path(STAGE).mkdir(parents=True, exist_ok=True)
    sids = pd.read_parquet(MASTER, columns=["gaia_source_id"])["gaia_source_id"]
    sids = sids.dropna().astype("int64").unique()
    print(f"{len(sids):,} unique source_ids from {Path(MASTER).name}", flush=True)

    if test:
        ok = _run_chunk(_tap(backend), backend, sids[:200],
                        Path(STAGE) / "chunk_test.parquet", max_retries, base_sleep)
        if ok:
            r = pd.read_parquet(Path(STAGE) / "chunk_test.parquet")
            print("TEST OK — columns:", list(r.columns))
            print(r.head(3).to_string())
        return

    n_chunks = int(np.ceil(len(sids) / chunk_size))

    def task(i):
        out = Path(STAGE) / f"chunk_{i:04d}.parquet"
        if out.exists():
            return
        lo, hi = i * chunk_size, min((i + 1) * chunk_size, len(sids))
        # One TapPlus per thread (requests sessions aren't shared safely).
        _run_chunk(_tap(backend), backend, sids[lo:hi], out,
                   max_retries, base_sleep)

    for p in range(1, max_passes + 1):
        todo = [i for i in range(n_chunks)
                if not (Path(STAGE) / f"chunk_{i:04d}.parquet").exists()]
        if not todo:
            print(f"all {n_chunks} chunks done.", flush=True)
            break
        print(f"=== pass {p}/{max_passes}: {len(todo)}/{n_chunks} remaining "
              f"(workers={workers}) ===", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(task, todo))


def merge():
    chunks = sorted(p for p in Path(STAGE).glob("chunk_*.parquet")
                    if p.name != "chunk_test.parquet")
    if not chunks:
        raise SystemExit("no chunks to merge")
    aux = pd.concat([pd.read_parquet(c) for c in chunks], ignore_index=True)
    aux = aux.drop_duplicates("gaia_source_id")
    print(f"pulled aux rows: {len(aux):,} over {len(chunks)} chunks")
    m = pd.read_parquet(MASTER)
    before = set(m.columns)
    m = m.merge(aux, on="gaia_source_id", how="left")
    matched = m["parallax"].notna().sum()
    print(f"master {len(m):,} rows; gaia-aux matched {matched:,} "
          f"({matched/len(m):.1%}); new cols {sorted(set(m.columns)-before)}")
    m.to_parquet(OUT, index=False)
    print(f"wrote {OUT}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["vizier", "esa"], default="vizier")
    ap.add_argument("--chunk-size", type=int, default=1950)  # < SYNC_CAP (2000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--merge-only", action="store_true")
    args = ap.parse_args()
    if args.merge_only:
        merge(); return
    if args.chunk_size >= SYNC_CAP:
        raise SystemExit(f"--chunk-size must be < SYNC_CAP {SYNC_CAP} "
                         f"(sync TAP truncates at the cap)")
    backend = _ESA if args.backend == "esa" else _VIZIER
    print(f"backend={args.backend} chunk_size={args.chunk_size} "
          f"workers={args.workers}", flush=True)
    pull(backend, args.chunk_size, args.test, workers=args.workers)
    if not args.test:
        merge()


if __name__ == "__main__":
    main()
