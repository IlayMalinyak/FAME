"""Precompute the deterministic per-light-curve processing for TessTripletDataset.

Why: training is DataLoader-bound. `TessTripletDataset.__getitem__` runs
`_get_flux` (h5py read on virtiofs) + `_process` (quality mask, uniform
resample, sigma-clip, crop/pad, ACF, FFT, Normalize) on THREE light curves per
item — and the training transform Compose has no random augmentations, so
`_get_flux + _process` is a *pure function* of the entry `{path, idx}`.  Across
~50 epochs the same light curve is reprocessed ~50x. This script does it once.

What it does NOT change: the triplet randomness. `__getitem__` still randomly
picks which sector is anchor / positive / negative every step — it just reads
the precomputed `[C, seq_len]` tensor for the chosen entry instead of
recomputing it. (See `TessTripletDataset` with `precomputed_cache=...`.)

Output (in --output_dir):
    data.npy        memmap [N_entries, C, seq_len] float32  (the processed LCs)
    index.parquet   columns: path, idx, sector, row         (entry -> memmap row)
    done.npy        memmap [N_entries] uint8  0=todo 1=done 2=failed (resume aid)
    meta.json       {n_entries, n_channels, seq_len, resample_cadence, ...}

Resumable: rerun after a crash — rows already marked done/failed are skipped.

Usage:
    python scripts/precompute_tess_transforms.py \
        --output_dir $FAME_DATA/tess_transform_cache \
        --num_workers 60
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
import multiprocessing as mp

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)

from src.tess import get_dfs
from dataset.tess_triplet import TessTripletDataset
from transforms.transforms import ACF, Compose, FFT, Normalize, ToTensor

# ── module globals (fork-inherited by Pool workers; never pickled) ──
_COMBINED_DF = None      # the concatenated train+val+test df (big — must be forked)
_WORKER_DS = None        # per-worker TessTripletDataset (built in _worker_init)
_DATA_MM = None          # per-worker r+ memmap into data.npy
_DONE_MM = None          # per-worker r+ memmap into done.npy


def build_ds(df, seq_len, resample_cadence):
    """Build a TessTripletDataset that mirrors training's processing exactly.

    mode='anchor' skips the (unused-here) negative-sampling sector_lookup;
    `_get_flux` / `_process` are independent of mode.
    """
    transforms = Compose([
        ACF(max_lag_day=None, max_len=seq_len, normalize=False),
        FFT(seq_len=seq_len, normalize=False),
        Normalize(['std', 'median_centered']),
        ToTensor(),
    ])
    return TessTripletDataset(
        df, transforms=transforms, seq_len=seq_len,
        mode='anchor', resample_cadence=resample_cadence,
    )


def process_entry(ds, path, idx, sector):
    """Run the exact `_get_flux + _process` chain for one LC entry."""
    flux, time_arr, qual = ds._get_flux({'path': path, 'idx': idx, 'sector': sector})
    vec, _ = ds._process(flux, time_arr, qual, {'sector': sector})
    arr = vec.detach().cpu().numpy() if hasattr(vec, 'detach') else np.asarray(vec)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _alarm_handler(signum, frame):
    # SIGALRM fires from signal.alarm() when a single entry exceeds its budget;
    # raising lets the per-entry try/except in _process_chunk record it as failed
    # instead of letting a hung h5py/wotan call wedge the whole Pool.
    raise TimeoutError('process_entry exceeded per-entry budget')


def _worker_init(data_path, done_path, n_entries, seq_len, resample_cadence):
    global _WORKER_DS, _DATA_MM, _DONE_MM
    # Per-worker dataset — fresh transform objects, no shared mutable state.
    _WORKER_DS = build_ds(_COMBINED_DF, seq_len, resample_cadence)
    _DATA_MM = np.lib.format.open_memmap(data_path, mode='r+')
    _DONE_MM = np.memmap(done_path, dtype=np.uint8, mode='r+', shape=(n_entries,))
    signal.signal(signal.SIGALRM, _alarm_handler)


def _process_chunk(chunk):
    """chunk: list of (row, path, idx, sector). Writes results into the memmaps."""
    n_done = n_fail = n_skip = 0
    for row, path, idx, sector in chunk:
        if _DONE_MM[row]:          # 1=done or 2=failed — already attempted
            n_skip += 1
            continue
        try:
            signal.alarm(60)       # per-entry timeout — catches C-level hangs
            _DATA_MM[row] = process_entry(_WORKER_DS, path, idx, sector)
            _DONE_MM[row] = 1
            n_done += 1
        except Exception as e:     # noqa: BLE001 — record & continue, one-time job
            _DONE_MM[row] = 2
            n_fail += 1
            sys.stderr.write(
                f'[precompute] fail row={row} path={path} idx={idx} sector={sector}: '
                f'{type(e).__name__}: {e}\n'
            )
        finally:
            signal.alarm(0)
    _DATA_MM.flush()
    _DONE_MM.flush()
    return n_done, n_fail, n_skip


def enumerate_entries(ds):
    """Unique (path, idx) -> row, with a representative sector. Stable order."""
    seen = {}
    rows = []
    for parsed in ds.stars['parsed_paths']:
        for p in parsed:
            key = (p['path'], int(p.get('idx', 0)))
            if key in seen:
                continue
            seen[key] = len(rows)
            rows.append((p['path'], int(p.get('idx', 0)), p.get('sector')))
    return rows  # list of (path, idx, sector); row == list index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output_dir', required=True)
    ap.add_argument('--num_workers', type=int, default=max(1, mp.cpu_count() - 2))
    ap.add_argument('--chunk_size', type=int, default=512)
    ap.add_argument('--seq_len', type=int, default=1000)
    ap.add_argument('--resample_cadence', type=float, default=30.0)
    ap.add_argument('--limit', type=int, default=0,
                    help='Debug: only process the first N entries (0 = all).')
    ap.add_argument('--verify', type=int, default=20,
                    help='Spot-check this many rows against a fresh on-the-fly compute.')
    args = ap.parse_args()

    global _COMBINED_DF
    os.makedirs(args.output_dir, exist_ok=True)
    data_path = os.path.join(args.output_dir, 'data.npy')
    done_path = os.path.join(args.output_dir, 'done.npy')
    index_path = os.path.join(args.output_dir, 'index.parquet')
    meta_path = os.path.join(args.output_dir, 'meta.json')

    t0 = time.time()
    print('[precompute] loading dataframes via get_dfs(filter_df=False)...', flush=True)
    train_df, val_df, test_df, _cls = get_dfs(filter_df=False)
    _COMBINED_DF = pd.concat([train_df, val_df, test_df], ignore_index=True)
    print(f'[precompute] combined df: {len(_COMBINED_DF)} rows', flush=True)

    ds_main = build_ds(_COMBINED_DF, args.seq_len, args.resample_cadence)
    entries = enumerate_entries(ds_main)
    if args.limit:
        entries = entries[:args.limit]
    n_entries = len(entries)
    print(f'[precompute] {n_entries} unique (path, idx) light-curve entries', flush=True)

    # Channel count: process the first entry to learn C (don't hardcode 4).
    probe = process_entry(ds_main, *entries[0])
    n_channels, seq_len = int(probe.shape[0]), int(probe.shape[1])
    assert seq_len == args.seq_len, f'seq_len mismatch: {seq_len} vs {args.seq_len}'
    shape = (n_entries, n_channels, seq_len)
    print(f'[precompute] tensor shape per entry: ({n_channels}, {seq_len})  '
          f'-> memmap {shape}, ~{np.prod(shape) * 4 / 1e9:.1f} GB', flush=True)

    # Allocate (or reuse, for resume) the data + done memmaps.
    resuming = os.path.exists(data_path) and os.path.exists(done_path)
    if resuming:
        existing = np.lib.format.open_memmap(data_path, mode='r')
        if existing.shape != shape:
            raise SystemExit(
                f'[precompute] existing {data_path} shape {existing.shape} != {shape}; '
                f'delete --output_dir to rebuild from scratch.')
        del existing
        done_mm = np.memmap(done_path, dtype=np.uint8, mode='r+', shape=(n_entries,))
        print(f'[precompute] resuming: {int((done_mm != 0).sum())}/{n_entries} already attempted',
              flush=True)
        del done_mm
    else:
        np.lib.format.open_memmap(data_path, mode='w+', dtype=np.float32, shape=shape)
        np.memmap(done_path, dtype=np.uint8, mode='w+', shape=(n_entries,))[:] = 0
        print('[precompute] allocated fresh memmaps', flush=True)

    work = [(row, p, i, s) for row, (p, i, s) in enumerate(entries)]
    chunks = [work[i:i + args.chunk_size] for i in range(0, len(work), args.chunk_size)]
    print(f'[precompute] {len(chunks)} chunks x {args.chunk_size}, '
          f'{args.num_workers} workers', flush=True)

    total_done = total_fail = total_skip = 0
    t_proc = time.time()
    with mp.Pool(
        processes=args.num_workers,
        initializer=_worker_init,
        initargs=(data_path, done_path, n_entries, args.seq_len, args.resample_cadence),
        maxtasksperchild=1000,  # recycle workers periodically; segfaults won't accumulate
    ) as pool:
        for ci, (nd, nf, ns) in enumerate(pool.imap_unordered(_process_chunk, chunks)):
            total_done += nd
            total_fail += nf
            total_skip += ns
            if (ci + 1) % 50 == 0 or ci + 1 == len(chunks):
                seen = total_done + total_fail + total_skip
                rate = seen / max(time.time() - t_proc, 1e-6)
                eta = (n_entries - seen) / max(rate, 1e-6) / 60
                print(f'  chunk {ci+1}/{len(chunks)}  done={total_done} fail={total_fail} '
                      f'skip={total_skip}  {rate:.0f}/s  ETA {eta:.1f} min', flush=True)

    # ── index + meta ──
    idx_df = pd.DataFrame(
        [(p, i, s, row) for row, (p, i, s) in enumerate(entries)],
        columns=['path', 'idx', 'sector', 'row'],
    )
    idx_df.to_parquet(index_path)

    done_mm = np.memmap(done_path, dtype=np.uint8, mode='r', shape=(n_entries,))
    n_ok = int((done_mm == 1).sum())
    n_bad = int((done_mm == 2).sum())
    n_todo = int((done_mm == 0).sum())
    del done_mm

    meta = {
        'n_entries': n_entries,
        'n_channels': n_channels,
        'seq_len': seq_len,
        'resample_cadence': args.resample_cadence,
        'n_ok': n_ok,
        'n_failed': n_bad,
        'n_todo': n_todo,
        'source': 'get_dfs(filter_df=False) train+val+test, multi-sector stars',
        'created': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)

    print(f'\n[precompute] {n_ok} ok / {n_bad} failed / {n_todo} not-done', flush=True)
    if n_todo:
        print('[precompute] WARNING: some entries not processed — rerun to resume.', flush=True)

    # ── verification: a few rows must match a fresh on-the-fly compute ──
    if args.verify and n_ok:
        data_mm = np.lib.format.open_memmap(data_path, mode='r')
        done_mm = np.memmap(done_path, dtype=np.uint8, mode='r', shape=(n_entries,))
        ok_rows = np.where(done_mm == 1)[0]
        rng = np.random.RandomState(0)
        pick = rng.choice(ok_rows, size=min(args.verify, len(ok_rows)), replace=False)
        fresh = build_ds(_COMBINED_DF, args.seq_len, args.resample_cadence)
        mism = 0
        for row in pick:
            p, i, s = entries[row]
            ref = process_entry(fresh, p, i, s)
            if not np.allclose(ref, data_mm[row], atol=1e-5, rtol=1e-4, equal_nan=True):
                mism += 1
                print(f'  MISMATCH row {row}  ({p}, {i})  '
                      f'max|d|={np.nanmax(np.abs(ref - data_mm[row])):.2e}', flush=True)
        print(f'[precompute] verify: {len(pick) - mism}/{len(pick)} rows match on-the-fly',
              flush=True)
        if mism:
            print('[precompute] WARNING: verification mismatch — processing is NOT '
                  'deterministic; do not use this cache until investigated.', flush=True)

    print(f'[precompute] done in {(time.time() - t0) / 60:.1f} min -> {args.output_dir}',
          flush=True)


if __name__ == '__main__':
    main()
