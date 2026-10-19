"""
TESS multi-sector STITCHED-baseline dataset (the Tier-2 observing-window fix).

Motivation (see causalFM/final_figs/sector_confound_diagnostics.md):
  A single TESS sector is a ~21-27 d window and physically cannot resolve Prot > ~10 d,
  so on the TESS-*sector* causal experiment z_physics -> Prot recovery HALVES (0.81 -> 0.35)
  for long periods and the signal<->sector disentanglement is non-definite. The clean
  Kepler-*quarter* analog works because a quarter is 90 d continuous. This dataset
  recreates that regime on TESS by STITCHING each star's run of CONSECUTIVE sectors into a
  long, continuous baseline (~82 d for a 3-sector run) at TRUE BJD times, so the physics
  encoder sees a window in which long Prot is recoverable.

Design (mirrors dataset/kepler_quarter.py; approved handoff STITCH_EXPERIMENT_HANDOFF.md):
  - Each df row is ONE star; its `tess_paths` holds the {path, idx, sector} entries of the
    CONSECUTIVE run to stitch (built by scripts/build_tess_stitch_dataset.py).
  - `_stitch` reads every run sector's (flux, time, quality) from the QLP HDF5 and
    concatenates them on the real BJD axis (true ~1-2 d inter-sector gaps preserved; NOT
    index-wise). The inherited `_process` then quality-masks, UniformResamples to 30 min
    (gaps -> 0), sigma-clips, crops/pads to seq_len and builds the 4 channels
    [std flux, median flux, ACF, FFT] over the FULL stitched baseline.
  - Views for the causal contrastive:
      anchor    = the full stitched baseline (this is what fixes Tier 2).
      positive  = an augmentation of the same star's baseline (feature-space jitter +
                  contiguous gap-mask). Most >=3 stars have exactly ONE ~82 d run, so the
                  Kepler-quarter "two different long chunks per star" pairing is not
                  available for the majority -> augmentation positive (SimCLR-style).
      negative  = a DIFFERENT star sharing the same INSTRUMENT (= cadence era), so the
                  instrument branch absorbs the named Tier-1 confound and z_physics is
                  pushed invariant to it.
  - Instrument label (`anchor_instrument`) = CADENCE ERA in {0,1,2}
    (Year1-2 30-min FFI / Year3-4 10-min / Year5+ 200-s), num_cls=3 — the concrete
    Tier-1 axis, replacing the raw categorical TESS sector.

Only the stitching/view logic is TESS-stitch-specific; `_process`, transforms and the
supervised-label handling are inherited from TessTripletDataset. A precomputed transform
cache (scripts/precompute_tess_stitch_transforms.py) keyed by TIC is used when available.
"""
import json
import random
import numpy as np
import pandas as pd
import torch

from dataset.tess_triplet import TessTripletDataset


def cadence_era(sector) -> int:
    """TESS FFI cadence era: Year1-2 (<=26) 30-min, Year3-4 (<=55) 10-min, Year5+ 200-s."""
    s = int(sector)
    if s <= 26:
        return 0
    if s <= 55:
        return 1
    return 2


class TessStitchDataset(TessTripletDataset):
    """Stitched-baseline TESS triplets. Reuses the whole TessTripletDataset pipeline;
    overrides stitching + view construction. anchor=full stitched baseline,
    positive=augmentation of same star, negative=different star, same cadence era."""

    def __init__(self, df, aug_noise=0.1, aug_mask_frac=0.12, **kwargs):
        self.aug_noise = float(aug_noise)          # per-channel jitter std (x channel std)
        self.aug_mask_frac = float(aug_mask_frac)  # max contiguous fraction masked out
        # Default before super() so it exists even without a cache; super().__init__ ->
        # _load_cache_index (our override) sets it when precomputed_cache is given.
        self._stitch_cache_by_tic = None
        # Parent parses `tess_paths`, remaps the old-cluster home prefix, filters by
        # sector count and (for mode='triplet') builds a per-sector lookup. For stitch
        # every star's run has >=1 entry; keep them all regardless of mode.
        kwargs.setdefault('require_multi_sector', False)
        super().__init__(df, **kwargs)

        # Per-star cadence era (mode over the run's sectors) + era lookup for negatives.
        self.stars['cadence_era'] = self.stars['parsed_paths'].apply(
            lambda ps: int(pd.Series([cadence_era(p['sector']) for p in ps
                                      if p.get('sector') is not None]).mode().iloc[0])
            if any(p.get('sector') is not None for p in ps) else 0)
        self.era_lookup = {}
        for i, era in enumerate(self.stars['cadence_era'].values):
            self.era_lookup.setdefault(int(era), []).append(i)
        _counts = {k: len(v) for k, v in sorted(self.era_lookup.items())}
        print(f"Stitch cadence-era counts (0=30m,1=10m,2=200s): {_counts}")

    # ── cache (keyed by TIC) ──
    def _load_cache_index(self, cache_dir):
        """Stitch cache: index.parquet has columns [TIC, row]; data.npy is [N, C, seq_len].
        Keyed by TIC (one stitched vector per star)."""
        import os
        idx_path = os.path.join(cache_dir, 'index.parquet')
        data_path = os.path.join(cache_dir, 'data.npy')
        done_path = os.path.join(cache_dir, 'done.npy')
        if not (os.path.exists(idx_path) and os.path.exists(data_path)):
            print(f"[stitch-cache] '{cache_dir}' incomplete — on-the-fly stitching")
            self._stitch_cache_by_tic = None
            return
        idx_df = pd.read_parquet(idx_path)
        valid = None
        if os.path.exists(done_path):
            done = np.array(np.memmap(done_path, dtype=np.uint8, mode='r'))
            valid = set(np.where(done == 1)[0].tolist())
        if 'TIC' not in idx_df.columns:
            print("[stitch-cache] index.parquet lacks TIC column — on-the-fly stitching")
            self._stitch_cache_by_tic = None
            return
        self._stitch_cache_by_tic = {
            int(t): int(r) for t, r in zip(idx_df['TIC'], idx_df['row'])
            if valid is None or int(r) in valid
        }
        self._cache_data_path = data_path
        self._cache_data = None
        print(f"[stitch-cache] {len(self._stitch_cache_by_tic)} stitched vectors loaded "
              f"from {cache_dir}")

    # ── stitching ──
    def _stitch(self, parsed_paths):
        """Read every run sector's (flux, time, quality) and concatenate on the true BJD
        axis (sorted by time; real inter-sector gaps preserved). Returns (flux, time, qual).
        Fails to zeros (loud-caught downstream) only if EVERY sector read fails."""
        fl, tm, ql = [], [], []
        any_qual = False
        for e in parsed_paths:
            flux, time_arr, qual = self._get_flux(e)   # parent HDF5 reader (BJD `time`)
            if flux is None or len(flux) == 0:
                continue
            fl.append(np.asarray(flux, dtype=np.float32))
            tm.append(np.asarray(time_arr, dtype=np.float64))
            if qual is not None:
                ql.append(np.asarray(qual, dtype=np.int32)); any_qual = True
            else:
                ql.append(np.zeros(len(flux), dtype=np.int32))
        if not fl:
            z = np.zeros(self.seq_len, dtype=np.float32)
            return z, np.linspace(0, self.seq_len / 48, self.seq_len), None
        flux = np.concatenate(fl); time = np.concatenate(tm)
        qual = np.concatenate(ql) if any_qual else None
        order = np.argsort(time)
        flux, time = flux[order], time[order]
        if qual is not None:
            qual = qual[order]
        return flux, time, qual

    def _processed_star(self, row_idx):
        """Full stitched processed [C, seq_len] tensor for star `row_idx` — from the
        TIC-keyed precompute cache when available, else stitched + processed on the fly."""
        row = self.stars.iloc[row_idx]
        if self._stitch_cache_by_tic is not None:
            r = self._stitch_cache_by_tic.get(int(row.get('TIC', -1)))
            if r is not None:
                if self._cache_data is None:
                    self._cache_data = np.lib.format.open_memmap(
                        self._cache_data_path, mode='r')
                return torch.from_numpy(np.array(self._cache_data[r], dtype=np.float32))
        flux, time, qual = self._stitch(row['parsed_paths'])
        vec, _ = self._process(flux, time, qual, {'sector': int(row.get('cadence_era', 0))})
        return vec

    def _augment(self, vec):
        """Feature-space augmentation for the positive view: per-channel Gaussian jitter +
        one contiguous time-mask (simulated downlink gap). Non-deterministic (SSL views)."""
        v = vec.clone() if isinstance(vec, torch.Tensor) else torch.as_tensor(vec).clone()
        C, L = v.shape
        if self.aug_noise > 0:
            std = v.std(dim=1, keepdim=True).clamp(min=1e-6)
            v = v + torch.randn_like(v) * (self.aug_noise * std)
        if self.aug_mask_frac > 0:
            w = int(L * random.uniform(0.0, self.aug_mask_frac))
            if w > 0:
                s = random.randint(0, max(0, L - w))
                v[:, s:s + w] = 0.0
        return v

    # ── __getitem__ (anchor=full stitched, positive=aug, negative=same-era star) ──
    def __getitem__(self, idx):
        row = self.stars.iloc[idx]
        anchor_vec = self._processed_star(idx)
        era = int(row.get('cadence_era', 0))

        # physics labels (Prot -> log10; others pass through), same as parent
        targets = []
        for lbl in self.prediction_labels:
            col = self.COLUMN_MAP.get(lbl.lower(), lbl)
            val = float(row.get(col, float('nan')))
            if lbl.lower() == 'prot':
                val = np.log10(val) if (np.isfinite(val) and val > 0) else float('nan')
            targets.append(val)
        result = {
            'anchor': anchor_vec,
            'star_id': row.get('TIC', idx),
            'anchor_meta': {'tic': row.get('TIC', 0), 'sector': era},
            'physics_param': torch.tensor(targets, dtype=torch.float32),
            'anchor_instrument': torch.tensor(era, dtype=torch.long),
        }

        if self.mode in ('triplet', 'pair'):
            result['positive'] = self._augment(anchor_vec)   # same star, augmented view

        if self.mode == 'triplet':
            # negative = different star, SAME cadence era (shared instrument)
            pool = self.era_lookup.get(era, [])
            neg_idx = idx
            if len(pool) > 1:
                for _ in range(8):
                    neg_idx = int(np.random.choice(pool))
                    if neg_idx != idx:
                        break
            if neg_idx == idx:
                neg_idx = int(np.random.randint(len(self.stars)))
            result['negative'] = self._processed_star(neg_idx)

        return result
