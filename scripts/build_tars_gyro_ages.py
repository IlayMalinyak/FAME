#!/usr/bin/env python3
"""Compute gyrochronology ages (Bouma+2023 ``gyro-interp``) for the TESS
rotators in the TARS catalog that are present in the multimodal dataset.

WHY: the field-gyro catalogs already in ``ages_dataset.parquet`` (angus_2023,
gyrointerp_mcq14 = McQuillan-Q14 Kepler) are Kepler-dominated and ~87% older
than 1 Gyr, so they do NOT relieve the young-star scarcity that breaks the age
regime-split gate (see memory age_regime_split). TARS is TESS rotation, much of
it short-period / young; running gyro-interp on the TARS∩multimodal stars mints
a genuinely young, posterior-equipped age catalog.

TARS ships ``dr3_source_id`` natively, so the master join is DIRECT (no KID/TIC
bridge) and every output row is already in the >=2-modality master.

OUTPUT: a CSV keyed on ``dr3_source_id`` with the same age columns as the
existing gyro tables (age + asymmetric errors, in **Myr**) so a
``load_gyrointerp_tars`` loader can ingest it as a dedicated catalog. Columns:
  dr3_source_id, TICID, Prot, Prot_err, Teff, Teff_err,
  age, e_age_up, e_age_low,                       # Myr (median + 1-sigma band)
  ruwe, non_single_star, flag_possible_binary,
  flag_multiple_periods, flag_doubled_period       # carried for downstream cuts

gyro-interp is calibrated to ~4 Gyr and ~3800-6200 K. Stars outside the Teff
window are skipped (age = NaN) — running them just wastes the ~30 s/star.

CLUSTER CONTRACT: atomic periodic checkpoint, SIGTERM-safe flush, ``--resume``
skips already-computed ids. Parallel via multiprocessing.Pool.

Usage:
  python scripts/build_tars_gyro_ages.py --out <csv> --workers 64 [--resume] \
      [--teff-lo 3800 --teff-hi 6200 --teff-err 100 --age-max 4000 --age-n 500]
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from util.paths import FAME_DATA

TARS_PATH   = f"{FAME_DATA}/tess/catalogs/TARS.feather"
MASTER_PATH = f"{FAME_DATA}/multimodal/multimodal_df_min2.parquet"

# --------------------------------------------------------------- worker globals
_AGE_GRID: np.ndarray | None = None
_TEFF_ERR: float = 100.0
_NO_ERR: bool = False


def _init_worker(age_max: float, age_n: int, teff_err: float, no_err: bool):
    """Per-process setup: build the (shared) age grid and warm the import so the
    expensive first-call reference-model build happens once per worker."""
    global _AGE_GRID, _TEFF_ERR, _NO_ERR
    _AGE_GRID = np.linspace(0.0, age_max, age_n)
    _TEFF_ERR = teff_err
    _NO_ERR = no_err
    # Single-thread the math libs — we parallelize across stars, not within one.
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    import gyrointerp  # noqa: F401  (warm the import)


def _one(task):
    """task = (gid, Prot, Prot_err, Teff). Returns (gid, age, e_up, e_low) Myr.

    With ``_NO_ERR`` the measurement-error convolution (Prot_err, Teff_err) is
    skipped — ~30x faster, and the returned posterior still has a physical
    asymmetric width from the gyro model's intrinsic cluster scatter.
    """
    gid, prot, prot_err, teff = task
    from gyrointerp import gyro_age_posterior, get_summary_statistics
    try:
        if _NO_ERR:
            post = gyro_age_posterior(float(prot), float(teff),
                                      age_grid=_AGE_GRID, bounds_error="4gyrextrap")
        else:
            post = gyro_age_posterior(
                float(prot), float(teff),
                Prot_err=float(prot_err) if np.isfinite(prot_err) else None,
                Teff_err=_TEFF_ERR, age_grid=_AGE_GRID, bounds_error="4gyrextrap",
            )
        s = get_summary_statistics(_AGE_GRID, post)
        return (gid, float(s["median"]), float(s["+1sigma"]), float(s["-1sigma"]))
    except Exception:
        return (gid, np.nan, np.nan, np.nan)


# ------------------------------------------------------------------- selection
def build_targets(teff_lo: float, teff_hi: float) -> pd.DataFrame:
    """TARS rows that are in the master and gyro-applicable (finite P + Teff in
    window). dr3_source_id is the join + output key."""
    t = pd.read_feather(TARS_PATH)
    t["dr3_source_id"] = pd.to_numeric(t["dr3_source_id"], errors="coerce").astype("Int64")
    m = pd.read_parquet(MASTER_PATH, columns=["gaia_source_id"])
    mids = pd.to_numeric(m["gaia_source_id"], errors="coerce").astype("Int64")
    in_master = t["dr3_source_id"].isin(set(mids.dropna()))
    p = pd.to_numeric(t["adopted_period"], errors="coerce")
    teff = pd.to_numeric(t["teff"], errors="coerce")
    ok = (in_master & t["dr3_source_id"].notna()
          & np.isfinite(p) & (p > 0)
          & np.isfinite(teff) & (teff >= teff_lo) & (teff <= teff_hi))
    cols = ["dr3_source_id", "TICID", "adopted_period", "adopted_period_unc",
            "teff", "ruwe", "non_single_star", "flag_possible_binary",
            "flag_multiple_periods", "flag_doubled_period"]
    sub = t.loc[ok, cols].drop_duplicates("dr3_source_id").reset_index(drop=True)
    print(f"[targets] TARS={len(t):,}  in_master={int(in_master.sum()):,}  "
          f"gyro-applicable (P>0, {teff_lo:.0f}<=Teff<={teff_hi:.0f}) = {len(sub):,}",
          flush=True)
    return sub


# ------------------------------------------------------------------ checkpoint
def _atomic_write(df: pd.DataFrame, out: Path):
    tmp = out.with_suffix(out.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 8) - 2))
    ap.add_argument("--teff-lo", type=float, default=3800.0)
    ap.add_argument("--teff-hi", type=float, default=6200.0)
    ap.add_argument("--teff-err", type=float, default=100.0,
                    help="constant Teff uncertainty (K); TARS has no per-star value")
    ap.add_argument("--age-max", type=float, default=4000.0, help="age grid max (Myr)")
    ap.add_argument("--age-n", type=int, default=500, help="age grid points")
    ap.add_argument("--resume", action="store_true",
                    help="skip dr3_source_id already present in --out")
    ap.add_argument("--checkpoint-every", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=0, help="debug: cap N targets")
    ap.add_argument("--no-error", action="store_true",
                    help="skip Prot_err/Teff_err convolution (~30x faster; "
                         "posterior keeps model-scatter width)")
    ap.add_argument("--shard", type=int, default=0, help="this shard index [0,nshards)")
    ap.add_argument("--nshards", type=int, default=1, help="total shards (job array)")
    ap.add_argument("--merge-glob", type=str, default="",
                    help="merge mode: concat all shard CSVs matching this glob "
                         "into --out and exit (no compute)")
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)

    if args.merge_glob:
        import glob
        files = sorted(glob.glob(args.merge_glob))
        if not files:
            sys.exit(f"[merge] no files match {args.merge_glob}")
        parts = [pd.read_csv(f) for f in files]
        merged = pd.concat(parts, ignore_index=True).drop_duplicates(
            "dr3_source_id", keep="last")
        _atomic_write(merged, args.out)
        fin = int(np.isfinite(pd.to_numeric(merged["age"], errors="coerce")).sum())
        yng = int((pd.to_numeric(merged["age"], errors="coerce") < 1000).sum())
        print(f"[merge] {len(files)} shards -> {len(merged):,} rows "
              f"({fin:,} finite age, {yng:,} younger than 1 Gyr) -> {args.out}",
              flush=True)
        return
    targets = build_targets(args.teff_lo, args.teff_hi)
    if args.limit:
        targets = targets.head(args.limit)
    if args.nshards > 1:
        # Strided slice — balances period/Teff regimes across shards.
        targets = targets.iloc[args.shard::args.nshards].reset_index(drop=True)
        print(f"[shard] {args.shard}/{args.nshards} -> {len(targets):,} targets", flush=True)

    # ---- resume: keep prior age rows, only compute the missing ids
    done_ids: set = set()
    prior_ages: pd.DataFrame | None = None
    if args.resume and args.out.exists():
        prior_ages = pd.read_csv(args.out)
        done_ids = set(pd.to_numeric(prior_ages["dr3_source_id"], errors="coerce")
                       .dropna().astype("int64"))
        print(f"[resume] {len(done_ids):,} ids already in {args.out}", flush=True)

    todo = targets[~targets["dr3_source_id"].astype("int64").isin(done_ids)].reset_index(drop=True)
    print(f"[run] {len(todo):,} to compute with {args.workers} workers", flush=True)
    if todo.empty:
        print("[run] nothing to do.", flush=True)
        return

    tasks = list(zip(todo["dr3_source_id"].astype("int64").tolist(),
                     todo["adopted_period"].astype(float).tolist(),
                     todo["adopted_period_unc"].astype(float).tolist(),
                     todo["teff"].astype(float).tolist()))

    # Prewarm the shared on-disk slow-sequence model cache (gyrointerp builds
    # per-cluster reference grids on first call, ~140 s, then reuses from disk).
    # Doing it once serially here stops 64 pool workers from racing to build it.
    try:
        from gyrointerp import gyro_age_posterior
        _ = gyro_age_posterior(10.0, 5000.0,
                               age_grid=np.linspace(0.0, args.age_max, args.age_n),
                               bounds_error="4gyrextrap")
        print("[prewarm] gyro model cache ready", flush=True)
    except Exception as e:
        print(f"[prewarm] skipped ({e})", flush=True)

    import multiprocessing as mp
    results: dict[int, tuple] = {}
    stop = {"flag": False}

    def _save():
        if not results:
            return
        age_df = pd.DataFrame(
            [(g, a, u, l) for g, (a, u, l) in results.items()],
            columns=["dr3_source_id", "age", "e_age_up", "e_age_low"])
        if prior_ages is not None:
            age_df = pd.concat([prior_ages[["dr3_source_id", "age", "e_age_up", "e_age_low"]],
                                age_df], ignore_index=True).drop_duplicates(
                                    "dr3_source_id", keep="last")
        # attach metadata
        meta = targets.rename(columns={"adopted_period": "Prot",
                                       "adopted_period_unc": "Prot_err",
                                       "teff": "Teff"})
        meta["Teff_err"] = args.teff_err
        out_df = meta.merge(age_df, on="dr3_source_id", how="inner")
        _atomic_write(out_df, args.out)

    def _on_term(signum, frame):
        print(f"[signal] caught {signum} -> flushing {len(results):,} results", flush=True)
        stop["flag"] = True
    signal.signal(signal.SIGTERM, _on_term)

    t0 = time.time()
    with mp.Pool(args.workers, initializer=_init_worker,
                 initargs=(args.age_max, args.age_n, args.teff_err, args.no_error)) as pool:
        it = pool.imap_unordered(_one, tasks, chunksize=4)
        n = 0
        for gid, age, up, low in it:
            results[gid] = (age, up, low)
            n += 1
            if n % args.checkpoint_every == 0:
                _save()
                rate = n / (time.time() - t0)
                eta = (len(tasks) - n) / max(rate, 1e-9)
                print(f"[ckpt] {n:,}/{len(tasks):,}  {rate:.1f}/s  "
                      f"eta {eta/3600:.2f}h  saved {args.out.name}", flush=True)
            if stop["flag"]:
                pool.terminate()
                break

    _save()
    valid = sum(1 for a, _, _ in results.values() if np.isfinite(a))
    print(f"[done] computed {len(results):,} ({valid:,} finite age) in "
          f"{(time.time()-t0)/3600:.2f}h -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
