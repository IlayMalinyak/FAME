#!/usr/bin/env python3
"""Export LAMOST spectra from our healpix HDF5 into the FITS layout DESA reads.

WHY EXPORT RATHER THAN PATCH DESA
---------------------------------
DESA's `dataset/dataset.py` reads `<spectra_dir>/<first4(obsid)>/<obsid>.fits`,
pulls `FLUX` + `WAVELENGTH` from HDU 1 and `HELIO_RV` from the header, then runs
`LAMOSTSpectrumPreprocessor` (continuum norm + RV correction). Patching that
reader would put OUR code inside the model's preprocessing path — the one thing
that has to stay identical to the author's run for the comparison to mean
anything. Writing the files it expects keeps DESA byte-untouched.

WHAT WE HAVE
------------
`~/work/lamost/hdf5_data/healpix_*.h5`, 1,582 files / 7,255,270 spectra, each
with `designation`, `flux (N,3902)`, `wavelength (N,3902)`, `ivar`, `ra`, `dec`.

🔑 `designation` IS the LAMOST obsid — verified, not assumed: all 140,039 ObsIDs
in `lamost_dr8_gaia_dr3_kepler_ids.csv` are present in the index (140039/140039).
(A 40-file sample showed ZERO overlap and looked like a key mismatch; that was
sky geometry — Kepler covers ~0.25% of the sky and the sample was 2.7% of it.
Always index everything before concluding a key is wrong.)

🚩 HELIO_RV is NOT in the HDF5. It comes from `crossmatched_catalog.csv`
(`combined_obsid` -> `combined_rv`). Stars missing an RV get 0.0 and are FLAGGED
in the manifest — DESA will still run on them but the RV correction is a no-op,
so exclude them or report them separately.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from util.paths import FAME_DATA


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", required=True, help="lamost_h5_index.npz")
    ap.add_argument("--obsids", required=True, help=".npy of int64 obsids to export")
    ap.add_argument("--out-dir", required=True)
    # 🚩 NOT crossmatched_catalog.csv — it covers only 20% of our obsids.
    # desa_rv.npz is the UNION over the local LAMOST catalogues and reaches
    # 100% (4969/4969). With RV missing, DESA's RV correction silently becomes
    # a no-op and the spectrum reaches the encoder shifted by up to a few
    # hundred km/s — degrading its input for a reason that has nothing to do
    # with its representation.
    ap.add_argument("--rv-npz", default=None,
                    help="npz with obsid/rv arrays (preferred)")
    ap.add_argument("--rv-catalog",
                    default=f"{FAME_DATA}/lamost/crossmatched_catalog.csv")
    ap.add_argument("--h5-root", default=f"{FAME_DATA}/lamost",
                    help="the index stores RELATIVE file paths; resolve against this")
    ap.add_argument("--manifest", default=None)
    args = ap.parse_args()

    import h5py
    import pandas as pd
    from astropy.io import fits

    idx = np.load(args.index, allow_pickle=True)
    des, fidx, files = idx["designation"], idx["file_idx"], idx["files"]
    want = np.unique(np.load(args.obsids).astype("int64"))
    print(f"[in ] {len(want)} obsids requested; index holds {len(des)} spectra",
          flush=True)

    order = np.argsort(des)
    pos = np.searchsorted(des[order], want)
    pos = np.clip(pos, 0, len(des) - 1)
    hit = des[order][pos] == want
    rows = order[pos[hit]]
    found = want[hit]
    print(f"[map] {hit.sum()}/{len(want)} obsids located in the HDF5", flush=True)

    if args.rv_npz:
        z = np.load(args.rv_npz)
        rv = dict(zip(z["obsid"].astype("int64").tolist(), z["rv"].tolist()))
    else:
        t = pd.read_csv(args.rv_catalog, usecols=["combined_obsid", "combined_rv"])
        rv = dict(zip(t.combined_obsid.astype("int64"), t.combined_rv))
    n_rv = sum(1 for o in found if np.isfinite(rv.get(int(o), np.nan)))
    print(f"[rv ] {n_rv}/{len(found)} have a HELIO_RV "
          f"({len(found) - n_rv} will get 0.0 and be flagged)", flush=True)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    by_file: dict[int, list[int]] = {}
    for r, o in zip(rows, found):
        by_file.setdefault(int(fidx[r]), []).append(int(o))

    t0, done, man = time.time(), 0, []
    for fi, obs in by_file.items():
        # index stores RELATIVE paths; resolve or h5py fails on a bare
        # "hdf5_data/healpix_N.h5" whenever cwd is not the lamost root.
        path = Path(args.h5_root) / str(files[fi])
        with h5py.File(path, "r") as h:
            d = np.array([int(x.decode() if isinstance(x, bytes) else x)
                          for x in h["designation"][:]], dtype="int64")
            loc = {int(v): i for i, v in enumerate(d)}
            for o in obs:
                i = loc.get(o)
                if i is None:
                    continue
                fl = np.asarray(h["flux"][i], dtype=np.float32)
                wv = np.asarray(h["wavelength"][i], dtype=np.float32)
                v = rv.get(o, np.nan)
                has_rv = bool(np.isfinite(v))
                sub = out / f"{str(o)[:4]}"
                sub.mkdir(exist_ok=True)
                cols = fits.ColDefs([
                    fits.Column(name="FLUX", format="E", array=fl),
                    fits.Column(name="WAVELENGTH", format="E", array=wv),
                ])
                hdu = fits.BinTableHDU.from_columns(cols)
                # 🔑 DESA reads DATA from hdulist[1] but the HEADER from
                # hdulist[0] (dataset.py:759-763). HELIO_RV must therefore live
                # on the PRIMARY header; putting it on the table HDU raises
                # KeyError inside read_spectra, which the caller's
                # `except OSError` does NOT catch.
                pri = fits.PrimaryHDU()
                pri.header["HELIO_RV"] = (float(v) if has_rv else 0.0,
                                          "km/s; 0.0 => MISSING, RV corr is a no-op")
                pri.header["OBSID"] = o
                fits.HDUList([pri, hdu]).writeto(sub / f"{o}.fits", overwrite=True)
                man.append((o, has_rv))
                done += 1
        if done and done % 1000 < len(obs):
            print(f"  [w] {done}/{len(found)}  {time.time()-t0:.0f}s", flush=True)

    print(f"[out] wrote {done} FITS to {out} in {time.time()-t0:.0f}s")
    if args.manifest:
        m = np.array(man, dtype=[("obsid", "i8"), ("has_rv", "?")])
        np.save(args.manifest, m)
        print(f"[out] manifest -> {args.manifest} "
              f"({(~m['has_rv']).sum()} without RV)")


if __name__ == "__main__":
    main()
