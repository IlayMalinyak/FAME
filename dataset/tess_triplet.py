"""
TESS triplet dataset for causal disentanglement.

Generates triplets:
  - Anchor:   (Star A, Sector X)
  - Positive: (Star A, Sector Y)  -- same star, different sector
  - Negative: (Star B, Sector X)  -- different star, same sector
"""

import os
import re
import sys
import json
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from typing import Optional, List
import h5py

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from transforms.transforms import SigmaClip, UniformResample
from transforms.noise_aug import CH_MC


# ── TESS Quality Flags (matching CausalFM/tess-foundation) ──────────────
# Selective bitmask: exclude only the most problematic quality flags,
# matching the original CausalFM preprocessing exactly.
TESS_QUALITY_ATTITUDE_TWEAK = 1
TESS_QUALITY_COARSE_POINT = 4
TESS_QUALITY_EARTH_POINT = 8
TESS_QUALITY_ZERO_CROSSING = 16   # Argabrightening
TESS_QUALITY_DESAT = 32           # Reaction wheel desaturation

SELECTIVE_QUALITY_MASK = (
    TESS_QUALITY_ATTITUDE_TWEAK |
    TESS_QUALITY_COARSE_POINT |
    TESS_QUALITY_EARTH_POINT |
    TESS_QUALITY_ZERO_CROSSING |
    TESS_QUALITY_DESAT
)  # = 61


def _resolve_cache_dir(cache_dir: str) -> str:
    """Return a transform-cache dir that actually exists.

    Order: $TESS_TRANSFORM_CACHE, then cache_dir, then the cycle1<->cycle2 twin
    (AIRCC-only, harmless elsewhere). A missing cache is NOT an error
    downstream - the dataset silently falls back to on-the-fly transforms,
    ~10x slower for no visible reason - so say so loudly.
    """
    marker = 'index.parquet'

    env = os.environ.get('TESS_TRANSFORM_CACHE')
    if env:
        if os.path.exists(os.path.join(env, marker)):
            if env != cache_dir:
                print(f"[cache] TESS_TRANSFORM_CACHE overrides config: {env}", flush=True)
            return env
        print(f"[cache] !! TESS_TRANSFORM_CACHE={env} has no {marker} - ignoring", flush=True)

    if os.path.exists(os.path.join(cache_dir, marker)):
        return cache_dir

    for a, b in (('cycle1_iit_perets_prj', 'cycle2_iit_perets_prj'),
                 ('cycle2_iit_perets_prj', 'cycle1_iit_perets_prj')):
        if a in cache_dir:
            alt = cache_dir.replace(a, b)
            if os.path.exists(os.path.join(alt, marker)):
                print(f"[cache] '{cache_dir}' not mounted; using the twin path "
                      f"'{alt}' (same storage)", flush=True)
                return alt

    print(f"[cache] !! NO PRECOMPUTED CACHE at '{cache_dir}' (no {marker}). "
          f"Falling back to ON-THE-FLY transforms, ~10x slower. "
          f"Set TESS_TRANSFORM_CACHE to the cache root to fix this.", flush=True)
    return cache_dir



class TessTripletDataset(Dataset):
    """
    Triplet dataset for CausalFM-style causal disentanglement on TESS data.

    Each sample returns anchor / positive / negative light curves and metadata.
    Positive = same star, different TESS sector.
    Negative = different star, same TESS sector as anchor.
    """

    # Column-name aliases so prediction_labels like 'logg' map to real df columns
    COLUMN_MAP = {
        'prot': 'Prot',
        'logg': 'logg_gspphot',
        'teff': 'teff_gspphot',
        'feh':  'mh_gspphot',
    }

    def __init__(
        self,
        df: pd.DataFrame,
        transforms=None,
        seq_len: int = 1000,
        sample_size: Optional[int] = None,
        seed: int = 42,
        prediction_labels: Optional[List[str]] = None,
        physics_label: str = 'prot',
        mode: str = 'triplet',
        resample_cadence: Optional[float] = 30.0,
        precomputed_cache: Optional[str] = None,
        sigma_upper: float = 3.0,
        sigma_lower: float = 10.0,
        sigma_max_iters: int = 3,
        require_multi_sector: Optional[bool] = None,
        noise_aug=None,
        aug_variant: str = 'v1',
        mag_col: str = 'Tmag',
        witness_templates: Optional[str] = None,
        noise_pairs: bool = False,
        smooth_ref_spec: Optional[List[dict]] = None,
        contaminant_aug=None,
    ):
        """
        Args:
            df: DataFrame with columns including 'tess_paths' (JSON list of
                {path, idx, sector} dicts), 'TIC', 'Prot', etc.
            transforms: Compose of transforms applied *after* sigma-clip & resample.
            seq_len: Target sequence length.
            sample_size: Subsample multi-sector stars (None = use all).
            seed: Random seed.
            prediction_labels: List of target columns (e.g. ['Prot','logg','Tmag_abs']).
                If None, falls back to single physics_label.
            physics_label: (legacy) single target column name.
            mode: 'triplet' | 'pair' | 'anchor'.
            resample_cadence: Resample cadence in minutes (None to skip).
            precomputed_cache: Optional dir from scripts/precompute_tess_transforms.py.
                When set, __getitem__ reads each chosen entry's deterministic
                [C, seq_len] tensor from a memmap instead of running
                _get_flux + _process. The triplet RANDOMNESS is unchanged — only
                the per-entry recompute is cached. Falls back to on-the-fly for
                any entry not in the cache.
        """
        assert mode in ('triplet', 'pair', 'anchor')
        self.seq_len = seq_len
        self.transforms = transforms
        self.seed = seed
        self.prediction_labels = prediction_labels or [physics_label]
        self.mode = mode
        # Task 2 brightness-degradation augmentation (None = baseline behaviour)
        self.noise_aug = noise_aug
        self.aug_variant = aug_variant
        self.mag_col = mag_col
        # Contaminant injection (transforms/contaminant_aug.py): in-place on
        # anchor / positive / negative, so BOTH branches and the supervised
        # heads see the blended views (None = baseline behaviour).
        self.contaminant_aug = contaminant_aug
        assert not (contaminant_aug is not None and noise_aug is not None), \
            'contaminant_aug and noise_aug are separate arms; enable one'
        # Smoothness reference coordinates (weak manifold regularization).
        # list of {col, log10, center, scale} fitted on the TRAIN split by
        # src/tess_causal._build_smooth_ref_spec, or None = key absent.
        self.smooth_ref_spec = smooth_ref_spec

        np.random.seed(seed)
        random.seed(seed)

        # ── Sigma-clip & resample (applied before user transforms) ──
        # Defaults (sigma_lower=10, max_iters=3) match causalFM/causal_tess.py:66 —
        # keep the dimming side wide so rotation modulation is preserved for
        # ACF/FFT. Config-overridable: run 5304 (tess_causal_faithful_3labels_full)
        # trained with (sigma_lower=3, max_iters=5); resuming it needs those.
        self.sigma_clipper = SigmaClip(sigma_upper=sigma_upper,
                                       sigma_lower=sigma_lower,
                                       max_iters=sigma_max_iters,
                                       replace_with='median')
        self.resampler = (
            UniformResample(target_dt_minutes=resample_cadence,
                            timestamp_key='time', time_unit='days')
            if resample_cadence else None
        )

        # ── Filter for stars with >= 2 sectors ──
        # Path-root remap: some index frames (e.g. cache/inference/v2_test_50k.pkl)
        # store the login-node spelling /home/users/ilay.kamai/... while the frozen
        # precompute cache keys use /home/ilay.kamai/... . Without this every
        # (path, idx) misses the cache AND the on-the-fly _get_flux fallback fails
        # open on the deleted raw HDF5 → np.zeros input → silent model collapse.
        # Mirrors _fix() in analysis/extract_sector_multiview_z.py. No-op for frames
        # already written with the /home/ilay.kamai/ root (e.g. tess_df_cached.pkl).
        def _remap(p):
            if isinstance(p, str) and p.startswith('/home/users/ilay.kamai/'):
                return '/home/ilay.kamai/' + p[len('/home/users/ilay.kamai/'):]
            return p

        def _parse(x):
            entries = json.loads(x) if isinstance(x, str) else x
            for e in entries:
                if isinstance(e, dict) and 'path' in e:
                    e['path'] = _remap(e['path'])
            return entries

        # The two-view objective (triplet/pair) needs a DISTINCT second sector,
        # so training requires >= 2 sectors. Feature extraction / inference
        # ('anchor' mode) uses a single view, so single-sector stars are fully
        # encodable — keep them (>= 1 sector) to cover the whole catalog. Default
        # follows the mode; pass `require_multi_sector` to force either way.
        if require_multi_sector is None:
            require_multi_sector = (self.mode != 'anchor')
        min_sectors = 2 if require_multi_sector else 1
        mask = df['tess_paths'].apply(lambda x: len(_parse(x)) >= min_sectors)
        self.stars = df[mask].copy().reset_index(drop=True)
        self.stars['parsed_paths'] = self.stars['tess_paths'].apply(_parse)
        _tag = "Multi-sector" if require_multi_sector else "All-sector (>=1)"
        print(f"{_tag} stars: {len(self.stars)} / {len(df)}")

        if sample_size and sample_size < len(self.stars):
            self.stars = self.stars.sample(n=sample_size, random_state=seed).reset_index(drop=True)
            print(f"Subsampled to {len(self.stars)} stars")

        # ── Sector lookup (for negative sampling) ──
        self.sector_lookup = {}
        if self.mode == 'triplet':
            for idx, row in self.stars.iterrows():
                for p in row['parsed_paths']:
                    sec = p.get('sector')
                    if sec is not None:
                        self.sector_lookup.setdefault(sec, []).append(idx)

        # Stats per label
        for lbl in self.prediction_labels:
            col = self.COLUMN_MAP.get(lbl.lower(), lbl)
            if col in self.stars.columns:
                n_valid = self.stars[col].notna().sum()
            else:
                n_valid = 0
            print(f"  Label '{lbl}' (col={col}): {n_valid} / {len(self.stars)} valid")

        # ── NoiseJEPA nuisance-pair sampler (docs/noisejepa_arm.md) ──
        # Partner = DIFFERENT star, SAME sector as the anchor, healpix-pixel
        # separation > 24 deg under BOTH ring and nested orderings (QLP's
        # ordering convention is ambiguous — same double test as
        # analysis/noisejepa_stage0.py), Tmag-matched with the stage-0
        # relaxation ladder (|dTmag| < 0.5 -> < 1.0 -> any). The pair shares
        # ONLY the sector-global common mode: the far/other-camera constraint
        # kills local-neighbor and blend correlations, the Tmag match kills
        # partner-heterogeneity leakage into the prediction head. Emitted as
        # 'noise_partner' at train AND val (an input pairing, not an aug).
        self.noise_pairs = bool(noise_pairs)
        self._np_fallbacks = 0
        self._np_samples = 0
        if self.noise_pairs:
            vec_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    'healpix16_vecs.npz')
            if not os.path.exists(vec_path):
                raise FileNotFoundError(
                    f'noise_pairs=True needs the baked healpix table {vec_path} '
                    f'(regenerate with healpy: pix2vec nside=16 ring+nested)')
            _vecs = np.load(vec_path)
            self._np_ring = _vecs['ring']            # [3072, 3]
            self._np_nest = _vecs['nest']
            self._np_cos_thr = float(np.cos(np.deg2rad(24.0)))
            npix = self._np_ring.shape[0]
            # per-sector view pools: parallel arrays over all (star, entry) views
            self._np_by_sector = {}
            for sidx, row in self.stars.iterrows():
                tmag = float(row.get('Tmag', float('nan')))
                for pidx, e in enumerate(row['parsed_paths']):
                    key = self._entry_key(e)
                    if key is None or not (0 <= key[1] < npix):
                        continue
                    pool = self._np_by_sector.setdefault(
                        key[0], {'star': [], 'pidx': [], 'pix': [], 'tmag': []})
                    pool['star'].append(sidx)
                    pool['pidx'].append(pidx)
                    pool['pix'].append(key[1])
                    pool['tmag'].append(tmag)
            for pool in self._np_by_sector.values():
                for k in list(pool):
                    pool[k] = np.asarray(
                        pool[k], dtype=np.float32 if k == 'tmag' else np.int64)
                # per-pixel view-row groups: candidate lookup is (far pixels ->
                # concat of small groups) per draw, so the lazy cache below only
                # ever stores PIXEL arrays (tiny), never view-level pools (which
                # would be ~GB/worker at the 500k-star training scale).
                order = np.argsort(pool['pix'], kind='stable')
                pix_sorted = pool['pix'][order]
                pix_u, starts = np.unique(pix_sorted, return_index=True)
                groups = np.split(order.astype(np.int32), starts[1:])
                pool['by_pix'] = dict(zip(pix_u.tolist(), groups))
            self._np_far_cache = {}   # (sector, pix) -> far PIXELS in-sector, lazy
            # Fail-loud coverage check (witness-store convention): fraction of
            # views whose pixel has at least one >24deg-far pixel in-sector. A
            # low fraction would silently degrade the certificate to near-pair
            # sampling via the runtime fallback.
            n_ok = n_all = 0
            for sec, pool in self._np_by_sector.items():
                pix_u, counts = np.unique(pool['pix'], return_counts=True)
                vr, vn = self._np_ring[pix_u], self._np_nest[pix_u]
                far = (((vr @ vr.T) < self._np_cos_thr)
                       & ((vn @ vn.T) < self._np_cos_thr))
                has_far = far.any(axis=1)
                n_ok += int(counts[has_far].sum())
                n_all += int(counts.sum())
            frac = n_ok / max(n_all, 1)
            print(f'[noise-pairs] {n_all} views over {len(self._np_by_sector)} '
                  f'sectors; far-partner coverage {100 * frac:.1f}%', flush=True)
            if frac < 0.90:
                raise RuntimeError(
                    f'[noise-pairs] only {100 * frac:.1f}% of views have a '
                    f'>24deg in-sector partner — certificate would degenerate')

        # ── Optional precomputed transform cache ──
        self._cache_index = None        # {(path, idx): row}
        self._cache_data = None         # memmap, opened lazily per worker
        self._cache_data_path = None
        if precomputed_cache:
            self._load_cache_index(precomputed_cache)

        # ── Optional witness-template store (scripts/build_witness_templates.py) ──
        # Per-(sector, healpix) common-mode templates for the instrument branch
        # (docs/tess_witness_instrument_step0.md). Emitted as 'anchor_witness' /
        # 'negative_witness' [C, seq_len] tensors; a missing template falls back
        # to zeros, so coverage is checked LOUDLY here (a silent all-zeros witness
        # would train a no-op — same failure family as the silent-zeros cache bug).
        self._witness_index = None
        self._witness_data = None       # memmap, opened lazily per worker
        self._witness_data_path = None
        if witness_templates:
            self._load_witness_templates(witness_templates)

    @classmethod
    def bare_processor(cls, seq_len=1000, resample_cadence=30.0, sigma_upper=3.0,
                       sigma_lower=10.0, sigma_max_iters=3, transforms=None):
        """A processing-only instance (no df/paths): exposes the exact `_process`
        pipeline for out-of-dataset callers (e.g. the witness-template builder,
        scripts/build_witness_templates.py) so any series they process goes
        through byte-identical code to the training anchors."""
        ds = object.__new__(cls)
        ds.seq_len = int(seq_len)
        ds.transforms = transforms
        ds.sigma_clipper = SigmaClip(sigma_upper=sigma_upper,
                                     sigma_lower=sigma_lower,
                                     max_iters=sigma_max_iters,
                                     replace_with='median')
        ds.resampler = (
            UniformResample(target_dt_minutes=resample_cadence,
                            timestamp_key='time', time_unit='days')
            if resample_cadence else None
        )
        return ds

    def _load_cache_index(self, cache_dir):
        """Load the entry->row index from a precompute_tess_transforms.py output dir.

        Only rows marked done==1 in done.npy are registered, so failed entries
        transparently fall back to on-the-fly processing.
        """
        cache_dir = _resolve_cache_dir(cache_dir)
        idx_path = os.path.join(cache_dir, 'index.parquet')
        data_path = os.path.join(cache_dir, 'data.npy')
        done_path = os.path.join(cache_dir, 'done.npy')
        if not (os.path.exists(idx_path) and os.path.exists(data_path)):
            print(f"[cache] WARNING precomputed_cache '{cache_dir}' incomplete "
                  f"(missing index.parquet/data.npy) — using on-the-fly "
                  f"processing. This is ~an order of magnitude slower per epoch; "
                  f"if you expected the cache, the path is wrong.", flush=True)
            return
        idx_df = pd.read_parquet(idx_path)
        valid_rows = None
        if os.path.exists(done_path):
            done = np.array(np.memmap(done_path, dtype=np.uint8, mode='r'))
            valid_rows = set(np.where(done == 1)[0].tolist())
        self._cache_index = {
            (p, int(i)): int(r)
            for p, i, r in zip(idx_df['path'], idx_df['idx'], idx_df['row'])
            if valid_rows is None or int(r) in valid_rows
        }
        self._cache_data_path = data_path
        print(f"[cache] {len(self._cache_index)} precomputed entries loaded "
              f"from {cache_dir}")

    @staticmethod
    def _entry_key(entry):
        """(sector, healpix) witness key for an LC entry dict."""
        m = re.search(r'healpix=(\d+)', entry.get('path', '') or '')
        sec = entry.get('sector')
        if m is None or sec is None:
            return None
        return int(sec), int(m.group(1))

    def _load_witness_templates(self, store_dir):
        idx_path = os.path.join(store_dir, 'index.parquet')
        data_path = os.path.join(store_dir, 'data.npy')
        if not (os.path.exists(idx_path) and os.path.exists(data_path)):
            raise FileNotFoundError(
                f"witness_templates '{store_dir}' incomplete (need index.parquet "
                f"+ data.npy — run scripts/build_witness_templates.py --finalize)")
        idx_df = pd.read_parquet(idx_path)
        self._witness_index = {
            (int(s), int(h)): int(r)
            for s, h, r in zip(idx_df['sector'], idx_df['healpix'], idx_df['row'])
        }
        self._witness_data_path = data_path
        # coverage over THIS dataset's entries — fail loudly on a silent no-op
        keys = [self._entry_key(p) for row in self.stars['parsed_paths'] for p in row]
        keys = [k for k in keys if k is not None]
        hit = sum(k in self._witness_index for k in keys)
        frac = hit / max(len(keys), 1)
        print(f"[witness] {len(self._witness_index)} templates loaded from "
              f"{store_dir}; coverage {hit}/{len(keys)} entries ({100*frac:.1f}%)",
              flush=True)
        if frac < 0.90:
            raise RuntimeError(
                f"[witness] only {100*frac:.1f}% of LC entries have a template — "
                f"the witness feed would be mostly zeros. Rebuild the store.")

    def _get_witness(self, entry):
        """Witness template [C, seq_len] for an entry, zeros when missing."""
        key = self._entry_key(entry)
        row = self._witness_index.get(key) if key is not None else None
        if row is None:
            return torch.zeros(4, self.seq_len, dtype=torch.float32)
        if self._witness_data is None:      # lazy open: one memmap per worker
            self._witness_data = np.lib.format.open_memmap(
                self._witness_data_path, mode='r')
        return torch.from_numpy(np.ascontiguousarray(self._witness_data[row]))

    def _np_far_pool(self, sector, pix):
        """View-row indices (into the sector pool arrays) whose pixel is >24 deg
        from `pix` under BOTH healpix orderings. The cache holds only the far
        PIXEL list per (sector, pixel); the view rows are concatenated per draw
        from the per-pixel groups (cheap: ~hundreds of small arrays)."""
        key = (sector, pix)
        far_pix = self._np_far_cache.get(key)
        pool = self._np_by_sector[sector]
        if far_pix is None:
            vr, vn = self._np_ring[pix], self._np_nest[pix]
            pix_u = np.fromiter(pool['by_pix'].keys(), dtype=np.int64)
            ok = (((self._np_ring[pix_u] @ vr) < self._np_cos_thr)
                  & ((self._np_nest[pix_u] @ vn) < self._np_cos_thr))
            far_pix = pix_u[ok]
            self._np_far_cache[key] = far_pix
        if far_pix.size == 0:
            return np.empty(0, dtype=np.int64)
        return np.concatenate([pool['by_pix'][int(q)] for q in far_pix]).astype(np.int64)

    def _sample_noise_partner(self, star_idx, anchor_info):
        """Nuisance partner entry for an anchor view: different star, same
        sector, >24 deg away, Tmag-matched (0.5 -> 1.0 -> any ladder). Falls
        back to a same-sector different-star view without the far constraint
        (counted; the init coverage gate keeps this rare)."""
        self._np_samples += 1
        key = self._entry_key(anchor_info)
        pool = self._np_by_sector.get(key[0]) if key is not None else None
        if pool is None:
            self._np_fallbacks += 1
            return None
        cand = self._np_far_pool(key[0], key[1])
        cand = cand[pool['star'][cand] != star_idx]
        if cand.size == 0:                       # sector confined within 24 deg
            self._np_fallbacks += 1
            if self._np_fallbacks == 1:
                print('[noise-pairs] WARNING: far-partner pool empty for '
                      f'sector {key[0]} pix {key[1]} — relaxing the >24deg '
                      'constraint for such views', flush=True)
            cand = np.where(pool['star'] != star_idx)[0]
            if cand.size == 0:
                return None
        a_tmag = float(self.stars.iloc[star_idx].get('Tmag', float('nan')))
        choice = None
        if np.isfinite(a_tmag):
            dt = np.abs(pool['tmag'][cand] - a_tmag)
            for tol in (0.5, 1.0):
                sub = cand[dt < tol]
                if sub.size:
                    choice = int(sub[np.random.randint(sub.size)])
                    break
        if choice is None:
            choice = int(cand[np.random.randint(cand.size)])
        s_idx, p_idx = int(pool['star'][choice]), int(pool['pidx'][choice])
        return self.stars.iloc[s_idx]['parsed_paths'][p_idx]

    def _get_processed(self, entry):
        """Processed [C, seq_len] tensor for one LC entry — from the precomputed
        cache when available, else computed on the fly. Deterministic either way,
        so the two paths are interchangeable."""
        if self._cache_index is not None:
            row = self._cache_index.get((entry['path'], int(entry.get('idx', 0))))
            if row is not None:
                if self._cache_data is None:   # lazy open: one memmap per worker
                    self._cache_data = np.lib.format.open_memmap(
                        self._cache_data_path, mode='r')
                return torch.from_numpy(np.ascontiguousarray(self._cache_data[row]))
        flux, time_arr, qual = self._get_flux(entry)
        vec, _ = self._process(flux, time_arr, qual, {'sector': entry.get('sector')})
        return vec

    def __len__(self):
        return len(self.stars)

    # ── I/O ──

    def _get_flux(self, entry):
        """Read flux + time from HDF5 entry dict {path, idx, sector}."""
        path = entry['path']
        row_idx = entry.get('idx', 0)
        try:
            with h5py.File(path, 'r') as f:
                time_arr = np.asarray(f['time'][row_idx], dtype=np.float64)
                for key in ('sap_flux', 'kspsap_flux', 'flux'):
                    if key in f:
                        flux_arr = np.asarray(f[key][row_idx], dtype=np.float32)
                        break
                else:
                    flux_arr = np.zeros_like(time_arr, dtype=np.float32)
                quality = np.asarray(f['quality'][row_idx], dtype=np.int32) if 'quality' in f else None

            valid = time_arr > 0
            flux_arr, time_arr = flux_arr[valid], time_arr[valid]
            if quality is not None:
                quality = quality[valid]
            return flux_arr, time_arr, quality
        except Exception:
            z = np.zeros(self.seq_len, dtype=np.float32)
            return z, np.linspace(0, self.seq_len / 48, self.seq_len), None

    # ── Processing ──

    def _process(self, flux, time, quality, info):
        """Clean, resample, crop/pad, and apply transforms.

        Processing order matches the original CausalFM pipeline exactly:
        1. Selective quality-flag filtering (bitmask, not quality==0)
        2. Resample to uniform 30-min cadence
        3. NaN → 0
        4. Sigma clip
        5. Flatten / sync lengths
        6. Crop or pad to seq_len
        7. Apply user transforms (ACF, FFT, Normalize, ToTensor)
        """
        # 1. Selective quality filtering (original CausalFM bitmask)
        if quality is not None:
            q_mask = (quality & SELECTIVE_QUALITY_MASK) == 0
            flux, time = flux[q_mask], time[q_mask]

        # 2. Resample to uniform grid (before any cleaning)
        if self.resampler is not None:
            sample_info = {'time': time}
            flux, _, sample_info = self.resampler(flux, info=sample_info)
            time = sample_info.get('time', time)

        # 3. NaN handling
        flux = np.nan_to_num(flux, nan=0.0).astype(np.float32)

        # 4. Sigma clip
        flux, _, _ = self.sigma_clipper(flux)

        # 5. Flatten / ensure 1-D, sync lengths
        if hasattr(flux, 'ndim') and flux.ndim > 1:
            flux = flux.flatten()
        if len(time) != len(flux):
            min_len = min(len(time), len(flux))
            flux, time = flux[:min_len], time[:min_len]

        # 6. Crop / pad to seq_len
        if len(flux) > self.seq_len:
            best, best_v = 0, -1
            step = max(1, (len(flux) - self.seq_len) // 20)
            for s in range(0, len(flux) - self.seq_len + 1, step):
                v = np.sum((~np.isnan(flux[s:s + self.seq_len])) & (flux[s:s + self.seq_len] != 0))
                if v > best_v:
                    best_v, best = v, s
            flux = flux[best:best + self.seq_len]
            time = time[best:best + self.seq_len]
        elif len(flux) < self.seq_len:
            pad_val = np.median(flux) if len(flux) > 0 else 0.0
            flux = np.concatenate([flux, np.full(self.seq_len - len(flux), pad_val, dtype=np.float32)])
            time = np.concatenate([time, np.full(self.seq_len - len(time), np.nan)])

        # 7. Apply user transforms (Normalize, ACF, FFT, ToTensor …)
        if self.transforms:
            info['time'] = time
            flux, _, info = self.transforms(flux, mask=None, info=info)

        # Concatenate extra channels (ACF / FFT stored in info by transforms)
        flux = self._concat_channels(flux, info)
        return flux, time

    @staticmethod
    def _concat_channels(flux, info):
        """Stack ACF/FFT channels onto flux tensor."""
        def _to_2d(arr):
            if isinstance(arr, np.ndarray):
                return arr[np.newaxis, :] if arr.ndim == 1 else arr
            if isinstance(arr, torch.Tensor):
                return arr.unsqueeze(0) if arr.dim() == 1 else arr
            return arr

        if isinstance(flux, np.ndarray):
            flux = _to_2d(flux)
            extras = []
            for key in ('acf', 'fft'):
                if key in info:
                    ch = np.nan_to_num(np.asarray(info[key], dtype=np.float32))
                    ch = _to_2d(ch)
                    if ch.shape[-1] != flux.shape[-1]:
                        ch = np.pad(ch, ((0, 0), (0, max(0, flux.shape[-1] - ch.shape[-1]))))[:, :flux.shape[-1]]
                    extras.append(ch)
            if extras:
                flux = np.concatenate([flux] + extras, axis=0)
            flux = torch.tensor(flux, dtype=torch.float32)
        elif isinstance(flux, torch.Tensor):
            flux = _to_2d(flux)
            extras = []
            for key in ('acf', 'fft'):
                if key in info:
                    ch = torch.as_tensor(info[key], dtype=torch.float32).nan_to_num(0)
                    ch = _to_2d(ch)
                    if ch.shape[-1] != flux.shape[-1]:
                        ch = torch.nn.functional.pad(ch, (0, max(0, flux.shape[-1] - ch.shape[-1])))[:, :flux.shape[-1]]
                    extras.append(ch)
            if extras:
                flux = torch.cat([flux] + extras, dim=0)
        return flux

    def _sample_contaminant(self, sector, exclude, rng):
        """Entry dict of a DIFFERENT star's view in `sector` (contaminant for
        injection), or None if the sector has no other star in this dataset."""
        cands = self.sector_lookup.get(sector, [])
        for _ in range(8):
            if not cands:
                return None
            j = int(cands[rng.integers(len(cands))])
            if j in exclude:
                continue
            for p in self.stars.iloc[j]['parsed_paths']:
                if p.get('sector') == sector:
                    return p
        return None

    # ── __getitem__ ──

    def __getitem__(self, idx):
        # (star_idx, sector) from dataset/sector_block_sampler.py forces the
        # anchor sector (sector-homogeneous batches); a plain int keeps the
        # baseline behaviour bit-for-bit (random sector).
        forced_sector = None
        if isinstance(idx, (tuple, list)):
            idx, forced_sector = int(idx[0]), int(idx[1])
        row = self.stars.iloc[idx]
        paths = row['parsed_paths']

        # Anchor: random sector (or the forced one)
        if forced_sector is None:
            a_pidx = np.random.randint(len(paths))
        else:
            cands = [i for i, p in enumerate(paths) if p.get('sector') == forced_sector]
            assert cands, f'star {idx} has no view in forced sector {forced_sector}'
            a_pidx = cands[np.random.randint(len(cands))]
        anchor_info = paths[a_pidx]
        anchor_sector = anchor_info['sector']

        # Positive: same star, different sector
        positive_info = None
        if self.mode in ('triplet', 'pair'):
            others = [i for i in range(len(paths)) if i != a_pidx]
            positive_info = paths[np.random.choice(others)] if others else anchor_info

        # Negative: different star, same sector
        neg_info = None
        if self.mode == 'triplet':
            candidates = [c for c in self.sector_lookup.get(anchor_sector, []) if c != idx]
            if not candidates:
                neg_idx = np.random.randint(len(self.stars))
                while neg_idx == idx:
                    neg_idx = np.random.randint(len(self.stars))
            else:
                neg_idx = np.random.choice(candidates)
            neg_row = self.stars.iloc[neg_idx]
            neg_paths = neg_row['parsed_paths']
            matches = [p for p in neg_paths if p.get('sector') == anchor_sector]
            neg_info = matches[0] if matches else random.choice(neg_paths)

        # Load & process (precomputed cache if available, else on the fly)
        anchor_vec = self._get_processed(anchor_info)

        # Multi-target physics labels. Prot is log10-transformed (matches
        # causalFM data/dataset_tess.py:531-536); other labels are passed
        # through (BOUNDS normalization for logg/Tmag_abs is done upstream).
        targets = []
        for lbl in self.prediction_labels:
            col = self.COLUMN_MAP.get(lbl.lower(), lbl)
            val = float(row.get(col, float('nan')))
            if lbl.lower() == 'prot':
                val = np.log10(val) if (np.isfinite(val) and val > 0) else float('nan')
            targets.append(val)
        targets = torch.tensor(targets, dtype=torch.float32)

        result = {
            'anchor': anchor_vec,
            'star_id': row.get('TIC', idx),
            'anchor_meta': {'tic': row.get('TIC', 0), 'sector': anchor_sector},
            'physics_param': targets,
            'anchor_instrument': torch.tensor(
                int(anchor_sector) if str(anchor_sector).isdigit() else 0,
                dtype=torch.long,
            ),
        }

        if self.mode in ('triplet', 'pair') and positive_info is not None:
            result['positive'] = self._get_processed(positive_info)

        if self.mode == 'triplet' and neg_info is not None:
            result['negative'] = self._get_processed(neg_info)

        # ── Smoothness reference coordinates (weak manifold regularization).
        # NaN is PRESERVED, never filled: a missing coordinate is the signal
        # that this star does not participate in that axis; an imputed value
        # would invent a neighbourhood, which a manifold prior must not do.
        if self.smooth_ref_spec is not None:
            ref = []
            for spec in self.smooth_ref_spec:
                v = float(row.get(spec['col'], float('nan')))
                if spec.get('log10'):
                    v = np.log10(v) if (np.isfinite(v) and v > 0) else float('nan')
                ref.append((v - spec['center']) / spec['scale'])
            result['smooth_ref'] = torch.tensor(ref, dtype=torch.float32)

        # ── NoiseJEPA nuisance partner: different star, same sector, >24 deg,
        # Tmag-matched. Ultimate fallback (no other star in sector at all) =
        # a random other star's random view, so the batch key is always present.
        if self.noise_pairs:
            partner_info = self._sample_noise_partner(idx, anchor_info)
            if partner_info is None:
                j = np.random.randint(len(self.stars))
                while j == idx and len(self.stars) > 1:
                    j = np.random.randint(len(self.stars))
                p_row = self.stars.iloc[j]['parsed_paths']
                partner_info = p_row[np.random.randint(len(p_row))]
            result['noise_partner'] = self._get_processed(partner_info)

        # ── Witness templates for the instrument-branch views (anchor + negative;
        # the physics branch never sees them). Emitted at train AND eval — the
        # witness is an INPUT of the instrument branch, not an augmentation.
        if self._witness_index is not None:
            result['anchor_witness'] = self._get_witness(anchor_info)
            # TraitJEPA needs the POSITIVE's template too (T_B for the
            # cross-sector trait certificate); harmless extra key for the
            # witness-triplet arms (their trainer keymap ignores it).
            if self.mode in ('triplet', 'pair') and positive_info is not None:
                result['positive_witness'] = self._get_witness(positive_info)
            if self.mode == 'triplet' and neg_info is not None:
                result['negative_witness'] = self._get_witness(neg_info)

        # ── Contaminant injection (star-bound crowding made a pair nuisance) ──
        # anchor + negative share ONE contaminant view at ONE D (instrument
        # pair shares sector + contaminant); positive gets an INDEPENDENT
        # contaminant from its own sector (physics pair shares only the star).
        # Contaminants are other training stars' cached views of that sector.
        if self.contaminant_aug is not None:
            rng = np.random.default_rng(np.random.randint(0, 2 ** 31 - 1))
            D_a = self.contaminant_aug.sample_D(rng)
            if D_a > 0:
                # never the anchor star nor the negative star (else the
                # instrument pair would share the negative's own signal)
                excl = (idx, neg_idx) if neg_info is not None else (idx,)
                c_info = self._sample_contaminant(anchor_sector, excl, rng)
                if c_info is not None:
                    c_vec = self._get_processed(c_info)
                    result['anchor'] = self.contaminant_aug(result['anchor'], c_vec, D_a)
                    if 'negative' in result:
                        result['negative'] = self.contaminant_aug(
                            result['negative'], c_vec, D_a)
            if 'positive' in result and positive_info is not None:
                D_p = self.contaminant_aug.sample_D(rng)
                if D_p > 0:
                    p_info = self._sample_contaminant(
                        positive_info['sector'], (idx,), rng)
                    if p_info is not None:
                        result['positive'] = self.contaminant_aug(
                            result['positive'], self._get_processed(p_info), D_p)

        # ── Task 2: brightness-degraded copies for the physics branch ──
        # Every degraded view draws its OWN dm (tests/test_noise_aug.py::
        # test_dmag_is_independent_per_view). A shared draw would silently
        # remove the level-invariance constraint.
        if self.noise_aug is not None:
            mag = float(row.get(self.mag_col, float('nan')))
            if np.isfinite(mag):
                rng = np.random.default_rng(
                    np.random.randint(0, 2 ** 31 - 1))
                def _deg(v):
                    return torch.from_numpy(
                        self.noise_aug(v[CH_MC].numpy(), mag, rng)).float()
                if self.aug_variant == 'companion':
                    # ablation: anchor + negatives stay clean by construction
                    result['anchor_phys'] = result['anchor']
                    if 'positive' in result:
                        result['positive_phys'] = _deg(result['positive'])
                elif self.aug_variant == 'both_branch':
                    # asymmetry control: input-level, so BOTH branches see it
                    result['anchor'] = _deg(result['anchor'])
                    if 'positive' in result:
                        result['positive'] = _deg(result['positive'])
                    if 'negative' in result:
                        result['negative'] = _deg(result['negative'])
                else:                                  # 'v1' (primary)
                    result['anchor_phys'] = _deg(result['anchor'])
                    if 'positive' in result:
                        result['positive_phys'] = _deg(result['positive'])

        return result


def triplet_collate_fn(batch):
    """Custom collate that stacks triplet tensors and handles metadata lists."""
    keys = batch[0].keys()
    collated = {}
    for k in keys:
        vals = [b[k] for b in batch]
        if isinstance(vals[0], torch.Tensor):
            collated[k] = torch.stack(vals)
        elif isinstance(vals[0], dict):
            collated[k] = vals  # list of dicts
        else:
            collated[k] = vals
    return collated
