#!/usr/bin/env python3
"""Stream Gaia DR3 XP continuous coefficients from the ESA bulk archive.

WHY THE BULK ARCHIVE AND NOT THE EASY SOURCES
---------------------------------------------
AION-1's Gaia block wants `tok_xp_bp` / `tok_xp_rp` = 55 Gauss-Hermite
coefficients each. Measured alternatives, all rejected:

  local disk           work/gaia/*.hdf5 keeps only the CALIBRATED `flux (N,343)`;
                       the coefficients were consumed during calibration and
                       discarded. Do NOT refit them from the sampled spectrum --
                       lossy, non-standard, and indefensible in a paper.
  Gaia archive datalink  ~2.6-3.0 s PER SOURCE, flat across batch sizes
                       20/50/100/200 (per-source cost, so batching buys
                       nothing) => ~104 h for 145k stars.
  HF UniverseTBD/mmu_gaia_gaia   HATS catalog, but the PRIMARY partition set
                       tiles only 48.2% of the sky => 50.3% of our stars.
  Flatiron MMU v1      61.3% of nside=16 pixels => 67.3% of our stars at pixel
                       level, but only ~75% of those are actually in the file
                       => ~51% net. A strict superset of the HATS set, and
                       still half.

The ESA bulk product is the mission-native one and is COMPLETE. 3,386 files,
3.61 TB total; our stars need 1,528 of them = 1.94 TB.

🔑 NOTHING IS STAGED. Each .csv.gz is decompressed straight off the socket and
scanned line by line; only matching rows are kept. Peak disk is the output
(~582 MB for the 1.3M master), not the 1.94 TB that flows through.

MEASURED THROUGHPUT (from a container on this cluster; re-measure on a compute
node, egress may differ): 16 MB/s on 1 stream, 98 at 4, 126 at 8 -- so ~4.3 h
of download at 8 workers, against 93 MB-compressed/s/core of decompress+scan.
Network-bound at 8+ workers => ~5-7 h wall.

WHY THE SCAN IS CHEAP DESPITE 40 KB ROWS
----------------------------------------
XP continuous carries the full coefficient CORRELATION matrices (55*54/2 = 1485
numbers per band) which we do not want. Rows average ~40 KB of text. But
`source_id` is the FIRST column, so a row is rejected on one `split(b',', 1)`
without ever touching the ~3,000 numbers behind it. Only the ~0.15% that match
are handed to a real CSV parser -- necessary because the coefficient fields are
QUOTED arrays containing commas, which naive splitting would corrupt.

RESUMABILITY IS NOT OPTIONAL
----------------------------
This is 5-7 h on a preemptible QoS whose exempt window is 4 h, so it WILL be
preempted at least once. Each input file writes its own shard plus a `.done`
marker; a requeued job skips finished files. Worst case a preemption loses one
in-flight file (~1.3 GB of transfer), never the whole run.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import os
import re
import signal
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

S3 = "https://gaia.eu-1.cdn77-storage.com/"
CDN = "http://cdn.gea.esac.esa.int/"
PREFIX = "Gaia/gdr3/Spectroscopy/xp_continuous_mean_spectrum/"
# Filenames encode a range of LEVEL-8 healpix indices: source_id // 2**43.
# Verified: the ranges span exactly 0..786431 == 12 * 4**8 - 1.
NAME_RE = re.compile(r"_(\d+)-(\d+)\.csv\.gz$")
HPX_SHIFT = 43

_STOP = False


def _on_term(signum, frame):  # noqa: ARG001
    global _STOP
    _STOP = True
    print(f"[{time.strftime('%H:%M:%S')}] SIGTERM -> finishing current files, "
          "shards already written are kept", flush=True)


def list_bulk_files() -> list[tuple[int, int, int, str]]:
    """(lo, hi, size, key) for every bulk file, sorted by lo."""
    # the S3 listing endpoint answers 403; the CDN checksum file names every bulk file.
    # Size is unknown here (0); it only feeds the "TB streamed" print.
    x = urllib.request.urlopen(CDN + PREFIX + "_MD5SUM.txt", timeout=120).read().decode()
    out = [(int(m.group(1)), int(m.group(2)), 0, PREFIX + n)
           for n in x.split() for m in [NAME_RE.search(n)] if m]
    assert len(out) > 3000 and min(o[0] for o in out) == 0 and max(o[1] for o in out) == 786431, len(out)
    return sorted(out)


def files_for(star_ids: np.ndarray, files) -> list[tuple[int, int, int, str]]:
    lo = np.array([f[0] for f in files])
    hi = np.array([f[1] for f in files])
    idx = np.unique((star_ids // (2 ** HPX_SHIFT)).astype("int64"))
    pos = np.clip(np.searchsorted(lo, idx, side="right") - 1, 0, len(files) - 1)
    keep = (idx >= lo[pos]) & (idx <= hi[pos])
    if not keep.all():
        print(f"[map] {(~keep).sum()} healpix-8 cells fell outside every file "
              "range (should be 0)", flush=True)
    return [files[i] for i in np.unique(pos[keep])]


def scan_one(key: str, want: set[int], out_dir: Path, retries: int) -> tuple[str, int]:
    """Stream+scan one bulk file, write a shard, return (key, n_rows)."""
    stem = key.rsplit("/", 1)[-1].replace(".csv.gz", "")
    shard, done = out_dir / f"{stem}.npz", out_dir / f"{stem}.done"
    if done.exists():
        return key, -1

    delay = 5.0
    for attempt in range(retries):
        ids: list[int] = []
        bp: list[np.ndarray] = []
        rp: list[np.ndarray] = []
        try:
            r = urllib.request.urlopen(CDN + key, timeout=300)
            gz = gzip.GzipFile(fileobj=r)
            i_sid = i_bp = i_rp = None
            for raw in gz:
                if raw.startswith(b"#"):
                    continue
                if i_sid is None:
                    cols = next(csv.reader([raw.decode("utf8", "ignore")]))
                    if "source_id" not in cols:
                        continue
                    i_sid = cols.index("source_id")
                    i_bp = cols.index("bp_coefficients")
                    i_rp = cols.index("rp_coefficients")
                    continue
                # FAST REJECT: source_id is column 0 and unquoted, so this
                # avoids parsing ~3,000 numbers for 99.85% of rows.
                head = raw.split(b",", 1)[0]
                try:
                    sid = int(head)
                except ValueError:
                    continue
                if sid not in want:
                    continue
                row = next(csv.reader([raw.decode("utf8", "ignore")]))
                b = np.fromstring(row[i_bp].strip("()[] "), sep=",")
                p = np.fromstring(row[i_rp].strip("()[] "), sep=",")
                if b.size != 55 or p.size != 55:
                    continue
                ids.append(sid)
                bp.append(b.astype(np.float32))
                rp.append(p.astype(np.float32))
            np.savez_compressed(
                shard,
                source_id=np.array(ids, dtype="int64"),
                bp_coeff=(np.stack(bp) if bp else np.zeros((0, 55), np.float32)),
                rp_coeff=(np.stack(rp) if rp else np.zeros((0, 55), np.float32)),
            )
            done.write_text(str(len(ids)))
            return key, len(ids)
        except Exception as e:  # noqa: BLE001 -- transfers drop; retry the file
            if attempt == retries - 1:
                print(f"  [fail] {stem}: {type(e).__name__}: {e}", flush=True)
                return key, -2
            time.sleep(delay)
            delay = min(delay * 2, 120.0)
    return key, -2


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--star-ids", required=True,
                    help=".npy of int64 Gaia source_ids, or a features npz with star_ids")
    ap.add_argument("--out-dir", required=True, help="shard directory (resume state)")
    ap.add_argument("--merged", default=None, help="also write a single merged npz here")
    ap.add_argument("--workers", type=int, default=8,
                    help="8 measured 126 MB/s; 1 gave 16. Bandwidth scales, the "
                         "scan does not need more.")
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--limit-files", type=int, default=0, help="debug")
    args = ap.parse_args()

    signal.signal(signal.SIGTERM, _on_term)

    p = Path(args.star_ids)
    if p.suffix == ".npz":
        star_ids = np.asarray(np.load(p, allow_pickle=True)["star_ids"]).astype("int64")
    else:
        star_ids = np.load(p).astype("int64")
    want = set(star_ids.tolist())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[ids] {len(star_ids)} stars", flush=True)

    files = list_bulk_files()
    need = files_for(star_ids, files)
    if args.limit_files:
        need = need[: args.limit_files]
    tot_b = sum(f[2] for f in need)
    already = sum(1 for f in need if (out_dir / (f[3].rsplit('/', 1)[-1]
                                                 .replace('.csv.gz', '') + '.done')).exists())
    print(f"[map] {len(need)}/{len(files)} bulk files = {tot_b / 1e12:.2f} TB "
          f"streamed; {already} already done", flush=True)

    t0 = time.time()
    n_rows = done_n = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(scan_one, f[3], want, out_dir, args.retries): f for f in need}
        for fu in as_completed(futs):
            _, n = fu.result()
            done_n += 1
            if n >= 0:
                n_rows += n
            if done_n % 25 == 0:
                el = time.time() - t0
                rate = done_n / max(el, 1e-9)
                print(f"  [scan] {done_n}/{len(need)} files  {n_rows} rows  "
                      f"{el / 60:.0f}m  eta {(len(need) - done_n) / max(rate, 1e-9) / 60:.0f}m",
                      flush=True)
            if _STOP:
                break
    print(f"[scan] {done_n}/{len(need)} files, {n_rows} new rows, "
          f"{(time.time() - t0) / 60:.0f}m", flush=True)

    if args.merged:
        ids, bps, rps = [], [], []
        for f in sorted(out_dir.glob("*.npz")):
            z = np.load(f)
            if len(z["source_id"]):
                ids.append(z["source_id"]); bps.append(z["bp_coeff"]); rps.append(z["rp_coeff"])
        if ids:
            sid = np.concatenate(ids)
            bp = np.concatenate(bps)
            rp = np.concatenate(rps)
            _, uniq = np.unique(sid, return_index=True)
            sid, bp, rp = sid[uniq], bp[uniq], rp[uniq]
            m = Path(args.merged)
            m.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(m, source_id=sid, bp_coeff=bp, rp_coeff=rp)
            print(f"[merged] {len(sid)}/{len(star_ids)} stars "
                  f"({100 * len(sid) / len(star_ids):.1f}%) -> {m} "
                  f"({m.stat().st_size / 1e6:.0f} MB)", flush=True)
        else:
            print("[merged] no shards with rows yet", flush=True)


if __name__ == "__main__":
    main()
