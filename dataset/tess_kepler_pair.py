"""
TESS<->Kepler paired dataset for telescope-as-instrument causal disentanglement.

Same contrastive geometry as TessTripletDataset, but the nuisance ("instrument")
axis is the TELESCOPE instead of the TESS sector:

  - Anchor:   (Star A, telescope T)            T in {tess, kepler}
  - Positive: (Star A, OTHER telescope)        same star, other telescope
  - Negative: (Star B, telescope T)            different star, SAME telescope

=> physics branch (anchor<->positive) becomes TELESCOPE-INVARIANT star identity;
   instrument branch (anchor<->negative) becomes TELESCOPE identity (binary).

This is the clean test of whether the dual-branch model's period-specialization
is intrinsic to the architecture (it persists even when the nuisance is a trivial
binary telescope label) or an artifact of "instrument = sector".

Kepler light curves are sliced into MATCHED ~27-day chunks at native long
cadence (29.4 min ~= TESS QLP 30 min) and run through the SAME _process pipeline
as TESS, so anchor/positive differ only by telescope (bandpass / noise /
systematics), not by observation type. The shared Normalize(['std',
'median_centered']) removes the absolute-flux scale difference.

Labels come from cache/tess_kepler_pairs.parquet (built by
scripts/build_tess_kepler_pairs.py): Prot (raw days; log10'd per-sample),
logg_gspphot / teff_gspphot (BOUNDS-normalized).
"""
import os
import json
import random
import numpy as np
import pandas as pd
import torch

from transforms.transforms import SigmaClip, UniformResample
from dataset.tess_triplet import TessTripletDataset

# Kepler long-cadence sampling (minutes) and matched chunk span (days).
KEPLER_CADENCE_MIN = 29.4244
KEPLER_CHUNK_DAYS = 27.4
TESS_TEL, KEPLER_TEL = 0, 1


class TessKeplerPairDataset(TessTripletDataset):
    """Cross-telescope contrastive triplets. Reuses TessTripletDataset's
    _process / _concat_channels / _get_flux / _get_processed for the TESS arm
    and adds a matched-chunk Kepler reader."""

    def __init__(
        self,
        df: pd.DataFrame,
        transforms=None,
        seq_len: int = 1000,
        prediction_labels=None,
        physics_label: str = 'prot',
        resample_cadence=None,
        precomputed_cache=None,
        sigma_upper: float = 3.0,
        sigma_lower: float = 10.0,
        sigma_max_iters: int = 3,
        kepler_chunk_days: float = KEPLER_CHUNK_DAYS,
        seed: int = 42,
        **_ignore,
    ):
        # NB: we deliberately do NOT call super().__init__ (it filters for
        # >=2 TESS sectors and builds a sector_lookup we don't use). Set up the
        # processing primitives the inherited methods need, then do pair setup.
        self.seq_len = seq_len
        self.transforms = transforms
        self.seed = seed
        self.prediction_labels = prediction_labels or [physics_label]
        self.mode = 'triplet'
        self.kepler_chunk_pts = int(round(kepler_chunk_days * 1440.0 / KEPLER_CADENCE_MIN))

        np.random.seed(seed)
        random.seed(seed)

        self.sigma_clipper = SigmaClip(sigma_upper=sigma_upper,
                                       sigma_lower=sigma_lower,
                                       max_iters=sigma_max_iters,
                                       replace_with='median')
        self.resampler = (
            UniformResample(target_dt_minutes=resample_cadence,
                            timestamp_key='time', time_unit='days')
            if resample_cadence else None
        )

        # ── parse / remap tess paths; require >=1 tess sector + a kepler path ──
        def _parse(x):
            entries = json.loads(x) if isinstance(x, str) else x
            out = []
            for e in (entries or []):
                if isinstance(e, dict) and 'path' in e:
                    p = e['path']
                    if isinstance(p, str) and p.startswith('/home/ilay.kamai/'):
                        e = dict(e); e['path'] = '/home/ilay.kamai/' + p[len('/home/ilay.kamai/'):]
                    out.append(e)
            return out

        df = df.copy()
        df['parsed_paths'] = df['tess_paths'].apply(_parse)
        mask = df['parsed_paths'].apply(lambda l: len(l) >= 1) & df['kepler_path'].notna()
        self.stars = df[mask].reset_index(drop=True)
        print(f"TESS-Kepler pair stars: {len(self.stars)} / {len(df)}")

        for lbl in self.prediction_labels:
            col = self.COLUMN_MAP.get(lbl.lower(), lbl)
            n = self.stars[col].notna().sum() if col in self.stars.columns else 0
            print(f"  Label '{lbl}' (col={col}): {n} / {len(self.stars)} valid")

        # ── optional precomputed transform cache (TESS entries only) ──
        self._cache_index = None
        self._cache_data = None
        self._cache_data_path = None
        if precomputed_cache:
            self._load_cache_index(precomputed_cache)

    # ── Kepler arm ──────────────────────────────────────────────────────────
    def _get_kepler_processed(self, kepler_path):
        """Random matched ~27-day Kepler chunk -> [C, seq_len] via the shared
        _process pipeline (same channels/normalization as TESS)."""
        try:
            flux = np.load(kepler_path, allow_pickle=True).astype(np.float32).ravel()
        except Exception:
            flux = np.zeros(self.kepler_chunk_pts, dtype=np.float32)
        n = len(flux)
        w = self.kepler_chunk_pts
        if n > w:
            start = np.random.randint(0, n - w + 1)
            flux = flux[start:start + w]
        # uniform time grid in days at native Kepler cadence
        time = np.arange(len(flux), dtype=np.float64) * (KEPLER_CADENCE_MIN / 1440.0)
        vec, _ = self._process(flux, time, None, {'sector': -1})
        return vec

    def _get_tess_processed(self, row):
        """Random TESS sector of this star -> [C, seq_len] (uses inherited
        precompute-cache-aware reader)."""
        paths = row['parsed_paths']
        entry = paths[np.random.randint(len(paths))]
        return self._get_processed(entry)

    def _get_by_telescope(self, row, telescope):
        if telescope == KEPLER_TEL:
            return self._get_kepler_processed(row['kepler_path'])
        return self._get_tess_processed(row)

    # ── item ─────────────────────────────────────────────────────────────────
    def __getitem__(self, idx):
        row = self.stars.iloc[idx]

        anchor_tel = TESS_TEL if np.random.rand() < 0.5 else KEPLER_TEL
        positive_tel = KEPLER_TEL if anchor_tel == TESS_TEL else TESS_TEL

        # negative: different star, SAME telescope as anchor
        neg_idx = np.random.randint(len(self.stars))
        while neg_idx == idx:
            neg_idx = np.random.randint(len(self.stars))
        neg_row = self.stars.iloc[neg_idx]

        anchor_vec = self._get_by_telescope(row, anchor_tel)
        positive_vec = self._get_by_telescope(row, positive_tel)
        negative_vec = self._get_by_telescope(neg_row, anchor_tel)

        targets = []
        for lbl in self.prediction_labels:
            col = self.COLUMN_MAP.get(lbl.lower(), lbl)
            val = float(row.get(col, float('nan')))
            if lbl.lower() == 'prot':
                val = np.log10(val) if (np.isfinite(val) and val > 0) else float('nan')
            targets.append(val)
        targets = torch.tensor(targets, dtype=torch.float32)

        return {
            'anchor': anchor_vec,
            'positive': positive_vec,
            'negative': negative_vec,
            'star_id': int(row.get('star_id', idx)),
            'anchor_meta': {'tic': row.get('TIC', 0), 'kid': row.get('KID', 0),
                            'telescope': int(anchor_tel)},
            'physics_param': targets,
            'anchor_instrument': torch.tensor(int(anchor_tel), dtype=torch.long),
        }
