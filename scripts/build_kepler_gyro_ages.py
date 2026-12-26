#!/usr/bin/env python3
"""Compute gyrochronology ages (Bouma+2023 ``gyro-interp``) for the Kepler
rotators in the WINDOWED rotation catalog that are present in the multimodal
dataset.

WHY: ``age_gyrointerp_mcq14`` is gyro-interp run on McQuillan+2014 Q14 — 28,759
stars, 26,867 valid ages, of which only **9,635** survive the >=2-modality
master cut. The windowed catalog (``adopted_Prot``, gated ``CI80_rel < 0.4``)
carries 119,428 labelled KIDs, **51,560** of them in the min2 master, and it
fixes the 2x-alias failures that the old consensus merge inherited. Re-running
gyro-interp on it mints ~3.4x more Kepler gyro ages on better periods.

This is the Kepler twin of ``build_tars_gyro_ages.py`` (TESS/TARS) and shares
its cluster contract verbatim. It writes a SEPARATE catalog — it does not
overwrite ``gyrointerp_mcQ14_4.csv`` — so the old column survives for A/B.

KEY DIFFERENCES vs the TARS script:
  - keyed on **KID** (the windowed catalog is Kepler-native); ``dr3_source_id``
    is carried alongside via the master KID->gaia bridge, for loaders that want
    it. The TARS catalog ships ``dr3_source_id`` natively and needs no bridge.
  - ``Prot_err`` is REAL, not a synthetic floor: the catalog ships an 80%
    credible interval (q10, q90), so sigma = (q90 - q10) / (2 * 1.2816) under a
    Gaussian. McQuillan has no per-star posterior at all.
  - Teff comes from the master parquet (the source the rest of the age pipeline
    uses), falling back to the catalog's own ``Teff`` where the master is null.
    The two agree to ~84 K median, and the fallback buys ~1.2k extra stars.

OUTPUT: a CSV keyed on ``KID`` with the same age columns as the existing gyro
tables (age + asymmetric errors, in **Myr**) so a ``load_gyrointerp_kepler``
loader can ingest it as a dedicated catalog. Columns:
  KID, dr3_source_id, Prot, Prot_err, Teff, Teff_err, teff_source,
  CI80_rel, adopted_q10, adopted_q90,
  age, e_age_up, e_age_low,                        # Myr (median + 1-sigma band)
  is_dwarf, is_binary, evol, mode_ambiguous,
  split_type, period_source                        # carried for downstream cuts

gyro-interp is calibrated to ~4 Gyr and ~3800-6200 K. Stars outside the Teff
window are skipped (age = NaN) — running them just wastes the ~100 s/star.

CLUSTER CONTRACT: atomic periodic checkpoint, SIGTERM-safe flush, ``--resume``
skips already-computed ids. Parallel via multiprocessing.Pool.

Usage:
  python scripts/build_kepler_gyro_ages.py --out <csv> --workers 64 [--resume] \
      [--max-ci 0.4 --teff-lo 3800 --teff-hi 6200 --teff-err 100 \
       --age-max 4000 --age-n 500]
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
from util.paths import FAME_DATA, FAME_OUT

CATALOG_PATH = (f"{FAME_OUT}/logs/kepler/"
                "catalog_activity_v2_ms_windowed/rotation_catalog_master.parquet")
MASTER_PATH = f"{FAME_DATA}/multimodal/multimodal_df_min2.parquet"

# 80% credible interval -> 1-sigma, Gaussian: P(|z| < 1.2816) = 0.80.
CI80_TO_SIGMA = 2.0 * 1.2815515655446004

# Metadata carried through to the output for downstream cuts.
FLAG_COLS = ["is_dwarf", "is_binary", "evol", "mode_ambiguous",
             "split_type", "period_source"]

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
    """task = (kid, Prot, Prot_err, Teff). Returns (kid, age, e_up, e_low) Myr.

    With ``_NO_ERR`` the measurement-error convolution (Prot_err, Teff_err) is
    skipped — ~30x faster, and the returned posterior still has a physical
    asymmetric width from the gyro model's intrinsic cluster scatter.
    """
    kid, prot, prot_err, teff = task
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
        return (kid, float(s["median"]), float(s["+1sigma"]), float(s["-1sigma"]))
    except Exception:
        return (kid, np.nan, np.nan, np.nan)


# ------------------------------------------------------------------- selection
def build_targets(max_ci: float, teff_lo: float, teff_hi: float,
                  no_master_gate: bool, prot_err_mode: str) -> pd.DataFrame:
    """Windowed-catalog rows that pass the CI gate, are in the master, and are
    gyro-applicable (finite P + Teff in window). KID is the join + output key.

    Teff preference: master ``teff`` (what the rest of the age pipeline uses),
    falling back to the catalog's own ``Teff``. ``teff_source`` records which.
    """
    cat = pd.read_parquet(CATALOG_PATH)
    cat["KID"] = pd.to_numeric(cat["KID"], errors="coerce").astype("Int64")
    n_all = len(cat)

    ci = pd.to_numeric(cat["CI80_rel"], errors="coerce")
    cat = cat[cat["KID"].notna() & np.isfinite(ci) & (ci < max_ci)].copy()
    n_gated = len(cat)

    # --- KID -> gaia bridge + master Teff ------------------------------------
    m = pd.read_parquet(MASTER_PATH, columns=["gaia_source_id", "KID", "teff"])
    m["KID"] = pd.to_numeric(m["KID"], errors="coerce").astype("Int64")
    m = m[m["KID"].notna()].drop_duplicates("KID")
    cat = cat.merge(m.rename(columns={"teff": "teff_master"}), on="KID", how="left")
    in_master = cat["gaia_source_id"].notna()

    # --- Teff: master first, catalog as fallback -----------------------------
    tm = pd.to_numeric(cat["teff_master"], errors="coerce")
    tc = pd.to_numeric(cat["Teff"], errors="coerce")
    cat["Teff"] = tm.where(tm.notna(), tc)
    cat["teff_source"] = np.where(tm.notna(), "master",
                                  np.where(tc.notna(), "catalog", "none"))

    # --- Prot + its real uncertainty from the 80% interval -------------------
    p = pd.to_numeric(cat["adopted_Prot"], errors="coerce")
    q10 = pd.to_numeric(cat["adopted_q10"], errors="coerce")
    q90 = pd.to_numeric(cat["adopted_q90"], errors="coerce")
    if prot_err_mode == "ci80":
        cat["Prot_err"] = (q90 - q10).abs() / CI80_TO_SIGMA
    else:
        cat["Prot_err"] = np.nan

    teff = pd.to_numeric(cat["Teff"], errors="coerce")
    ok = (np.isfinite(p) & (p > 0)
          & np.isfinite(teff) & (teff >= teff_lo) & (teff <= teff_hi))
    if not no_master_gate:
        ok &= in_master

    cols = (["KID", "gaia_source_id", "adopted_Prot", "Prot_err", "Teff",
             "teff_source", "CI80_rel", "adopted_q10", "adopted_q90"]
            + [c for c in FLAG_COLS if c in cat.columns])
    sub = cat.loc[ok, cols].drop_duplicates("KID").reset_index(drop=True)

    print(f"[targets] catalog={n_all:,}  CI80_rel<{max_ci} -> {n_gated:,}  "
          f"in_master={int(in_master.sum()):,}", flush=True)
    print(f"[targets] gyro-applicable (P>0, {teff_lo:.0f}<=Teff<={teff_hi:.0f}"
          f"{'' if no_master_gate else ', in master'}) = {len(sub):,}", flush=True)
    if len(sub):
        pe = pd.to_numeric(sub["Prot_err"], errors="coerce")
        print(f"[targets] Prot {sub['adopted_Prot'].min():.2f}-"
              f"{sub['adopted_Prot'].max():.2f} d;  Prot_err ({prot_err_mode}) "
              f"median {np.nanmedian(pe):.3f} d "
              f"({100*np.nanmedian(pe/sub['adopted_Prot']):.1f}% rel);  "
              f"teff_source {sub['teff_source'].value_counts().to_dict()}", flush=True)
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
    ap.add_argument("--max-ci", type=float, default=0.4,
                    help="keep KIDs with CI80_rel < this (catalog col is ALREADY "
                         "relative — do not divide by Prot again)")
    ap.add_argument("--teff-lo", type=float, default=3800.0)
    ap.add_argument("--teff-hi", type=float, default=6200.0)
    ap.add_argument("--teff-err", type=float, default=100.0,
                    help="constant Teff uncertainty (K); no per-star value available")
    ap.add_argument("--prot-err", choices=["ci80", "none"], default="ci80",
                    help="ci80: sigma = (q90-q10)/2.563 from the catalog's own "
                         "80%% interval; none: no Prot_err convolution")
    ap.add_argument("--no-master-gate", action="store_true",
                    help="compute for every gated KID, not just those in the "
                         ">=2-modality master (~2.3x more stars)")
    ap.add_argument("--age-max", type=float, default=4000.0, help="age grid max (Myr)")
    ap.add_argument("--age-n", type=int, default=500, help="age grid points")
    ap.add_argument("--resume", action="store_true",
                    help="skip KID already present in --out")
    ap.add_argument("--checkpoint-every", type=int, default=500)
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
        merged = pd.concat(parts, ignore_index=True).drop_duplicates("KID", keep="last")
        _atomic_write(merged, args.out)
        age = pd.to_numeric(merged["age"], errors="coerce")
        print(f"[merge] {len(files)} shards -> {len(merged):,} rows "
              f"({int(np.isfinite(age).sum()):,} finite age, "
              f"{int((age < 1000).sum()):,} younger than 1 Gyr) -> {args.out}",
              flush=True)
        return

    targets = build_targets(args.max_ci, args.teff_lo, args.teff_hi,
                            args.no_master_gate, args.prot_err)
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
        done_ids = set(pd.to_numeric(prior_ages["KID"], errors="coerce")
                       .dropna().astype("int64"))
        print(f"[resume] {len(done_ids):,} ids already in {args.out}", flush=True)

    todo = targets[~targets["KID"].astype("int64").isin(done_ids)].reset_index(drop=True)
    print(f"[run] {len(todo):,} to compute with {args.workers} workers", flush=True)
    if todo.empty:
        print("[run] nothing to do.", flush=True)
        return

    tasks = list(zip(todo["KID"].astype("int64").tolist(),
                     todo["adopted_Prot"].astype(float).tolist(),
                     todo["Prot_err"].astype(float).tolist(),
                     todo["Teff"].astype(float).tolist()))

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
            [(k, a, u, l) for k, (a, u, l) in results.items()],
            columns=["KID", "age", "e_age_up", "e_age_low"])
        if prior_ages is not None:
            age_df = pd.concat([prior_ages[["KID", "age", "e_age_up", "e_age_low"]],
                                age_df], ignore_index=True).drop_duplicates(
                                    "KID", keep="last")
        # attach metadata
        meta = targets.rename(columns={"adopted_Prot": "Prot"})
        meta["Teff_err"] = args.teff_err
        out_df = meta.merge(age_df, on="KID", how="inner")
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
        for kid, age, up, low in it:
            results[kid] = (age, up, low)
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
