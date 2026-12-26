"""
Kepler quarter-as-instrument triplet dataset (analog of the TESS-sector triplet).

The nuisance ("instrument") axis is the Kepler QUARTER instead of a TESS sector:

  - Anchor:   (Star A, quarter-chunk i)
  - Positive: (Star A, quarter-chunk j != i)      same star, different quarter
  - Negative: (Star B, quarter-chunk i)            different star, SAME quarter-chunk

Each star's stitched long-cadence light curve (lightPred/data/raw_npy/{KID}.npy) was
gap-filled onto a fixed regular grid: stars covering the full quarter set Q3-Q16 are
ALL exactly 61726 = 14 x 4409 points, so slicing into 14 fixed 4409-point (~90-day)
chunks yields the SAME real observing window (same quarter systematics) for chunk i of
every star. Chunk index 0..13 is therefore a valid, consistent instrument label — that
is all the causal factorization needs (we do not need the literal Kepler quarter number;
the real quarter boundaries are not exactly at 4409-multiples, but the grid is identical
across full-grid stars so same-index chunks share the same window).

Only the flux reader is Kepler-specific; _process / transforms / triplet sampling /
sector_lookup are inherited verbatim from TessTripletDataset. The df's `tess_paths`
column holds one entry per chunk: {path: raw_npy/{KID}.npy, idx: chunk, sector: chunk},
so the inherited __getitem__ produces anchor_instrument = chunk index.

Built by scripts/build_kepler_quarter_dataset.py (restricted to the 61726-length
full-grid stars; consensus Prot attached where available, NaN otherwise — SSL needs no
labels, they are for downstream probing only).
"""
import os

import numpy as np

from dataset.tess_triplet import TessTripletDataset

KEPLER_CADENCE_MIN = 29.4244   # Kepler long cadence
QUARTER_PTS = 4409             # 61726 / 14 ; ~90.1 days at the native cadence


class KeplerQuarterDataset(TessTripletDataset):
    """Kepler-quarter triplets. Reuses the entire TessTripletDataset pipeline;
    overrides only _get_flux to slice a fixed 4409-point quarter chunk out of the
    star's stitched raw_npy light curve."""

    def __init__(self, df, quarter_pts=QUARTER_PTS,
                 kepler_cadence_min=KEPLER_CADENCE_MIN, npy_dir=None, **kwargs):
        self.npy_dir = npy_dir   # root for relative entry paths (scripts/build_kepler_window_dataset.py)
        self.quarter_pts = int(quarter_pts)
        self.kepler_cadence_min = float(kepler_cadence_min)
        super().__init__(df, **kwargs)

    def _get_flux(self, entry):
        """Slice quarter chunk `idx` from raw_npy/{KID}.npy and synthesize a uniform
        time grid at the native Kepler cadence. Returns (flux, time, quality=None).
        Fails LOUD-ish via the same zero-fallback as the parent (a collapse guard in
        inference/smoke catches all-zero inputs — see [[silent_zero_fallback]])."""
        path = entry['path']
        k = int(entry.get('idx', 0))
        try:
            if self.npy_dir and not os.path.isabs(path):
                path = os.path.join(self.npy_dir, path)
            arr = np.load(path, mmap_mode='r')
            lo = int(entry.get('off', k * self.quarter_pts))   # 'off': window start in a star with missing quarters
            seg = np.array(arr[lo:lo + self.quarter_pts], dtype=np.float32).ravel()
            if seg.size == 0:
                raise ValueError(f'empty chunk {k} of {path} (len {len(arr)})')
            if seg.size < self.quarter_pts:   # ragged final chunk -> median-pad
                pad = np.full(self.quarter_pts - seg.size,
                              float(np.median(seg)), dtype=np.float32)
                seg = np.concatenate([seg, pad])
            time = np.arange(seg.size, dtype=np.float64) * (self.kepler_cadence_min / 1440.0)
            return seg, time, None
        except Exception:
            z = np.zeros(self.seq_len, dtype=np.float32)
            return z, np.linspace(0, self.seq_len / 48, self.seq_len), None
