"""
TESS REVISIT dataset — the stitch design with a REAL contrastive positive.

What this changes vs dataset/tess_stitch.py
-------------------------------------------
TessStitchDataset builds the positive as `_augment(anchor_vec)`: jitter (0.1 sigma) + one
contiguous mask (<=12%) on the *identical* stitched vector. The pair is ~88% byte-identical,
so physics-invariance is satisfiable by low-pass filtering and the causal contrastive
objective is never really exercised. (Chosen deliberately because 85.4% of the >=3-run
cohort has exactly 3 sectors, so a disjoint 3+3 split was unavailable — but only the
>=6-CONSECUTIVE variant was considered; NON-consecutive revisits were never counted.)

Here:
    anchor   = the star's longest consecutive run   (>= 3 sectors, ~82 d)
    positive = a DIFFERENT, DISJOINT run of the SAME star (>= 2 sectors, ~55 d),
               typically ~27 sectors (~2 yr) later and — for 91.6% of stars — in a
               DIFFERENT CADENCE ERA (30-min FFI / 10-min / 200-s)
    negative = a different star sharing the anchor's cadence era

So the positive is a genuinely different observation, exactly as in
dataset/kepler_quarter.py (anchor chunk i, positive chunk j != i), and the instrument shift
it spans is STRONGER than Kepler-quarter's: a different mission configuration rather than a
different quarter of the same one. That makes "z_physics invariant to instrument" a claim
with real content on TESS for the first time.

Cohort: 57,239 stars (build_tess_revisit_dataset.py --pos-min 2), vs kepler_quarter 91,919.
Prot 14,801 (25.9%), logg 26,660 (46.6%), and 2,517 of the 2,529 Kepler-consensus long-Prot
stars are retained — the go/no-go eval set survives the cohort cut nearly intact.

⚠️ SELECTION CAVEAT (must be stated in any writeup): revisited stars sit preferentially near
the ecliptic poles, i.e. the |ecl_lat| axis already known to leak into z_physics (R^2 ~0.55,
project_sector_confound_diagnostics). This cohort's sky distribution is narrower than the
228,689-star stitch cohort. `pos_is_real` is emitted per sample so augmentation-fallback
stars (when built with --all-anchors) can be analysed separately rather than silently blended.

Cache: TWO stitched vectors per star, keyed by (TIC, view) with view 0=anchor, 1=positive
(scripts/precompute_tess_revisit_transforms.py). Everything else — _process, transforms,
supervised labels, cadence_era — is inherited from TessStitchDataset / TessTripletDataset.
"""
import json
import os

import numpy as np
import pandas as pd
import torch

from dataset.tess_stitch import TessStitchDataset, cadence_era  # noqa: F401 (re-export)


class TessRevisitDataset(TessStitchDataset):
    """Stitched-baseline TESS triplets whose positive view is a SECOND, DISJOINT observing
    run of the same star (falling back to augmentation only when none exists)."""

    def __init__(self, df, **kwargs):
        super().__init__(df, **kwargs)

        # Parse the positive run's HDF5 entries the same way the parent parses `tess_paths`.
        # Stars without a second run keep an empty list -> augmentation fallback.
        def _parse_pos(x):
            if x is None or (isinstance(x, float) and np.isnan(x)):
                return []
            entries = json.loads(x) if isinstance(x, str) else x
            for e in entries:
                if isinstance(e, dict) and 'path' in e and \
                        isinstance(e['path'], str) and e['path'].startswith('/home/users/ilay.kamai/'):
                    # AIRCC login-node spelling -> Athena spelling (same direction as
                    # TessTripletDataset's remap of `tess_paths`).
                    e['path'] = '/home/ilay.kamai/' + e['path'][len('/home/users/ilay.kamai/'):]
            return entries

        if 'tess_paths_pos' in self.stars.columns:
            self.stars['parsed_paths_pos'] = self.stars['tess_paths_pos'].apply(_parse_pos)
        else:
            self.stars['parsed_paths_pos'] = [[] for _ in range(len(self.stars))]

        self._has_pos = self.stars['parsed_paths_pos'].apply(len).values >= 1
        n_pos = int(self._has_pos.sum())
        print(f"[revisit] real-positive stars: {n_pos}/{len(self.stars)} "
              f"({100*n_pos/max(len(self.stars),1):.1f}%); "
              f"{len(self.stars)-n_pos} fall back to augmentation")
        if 'cadence_era_pos' in self.stars.columns and n_pos:
            sub = self.stars[self._has_pos]
            cross = (sub['cadence_era'] != sub['cadence_era_pos']).mean()
            print(f"[revisit] cross-cadence-era positive pairs: {100*cross:.1f}%")

    # ── cache: keyed by (TIC, view) instead of TIC ──
    def _load_cache_index(self, cache_dir):
        """Revisit cache: index.parquet has [TIC, view, row]; data.npy is [N_units, C, L].
        view 0 = anchor run, view 1 = positive run."""
        idx_path = os.path.join(cache_dir, 'index.parquet')
        data_path = os.path.join(cache_dir, 'data.npy')
        done_path = os.path.join(cache_dir, 'done.npy')
        if not (os.path.exists(idx_path) and os.path.exists(data_path)):
            print(f"[revisit-cache] '{cache_dir}' incomplete — on-the-fly stitching")
            self._stitch_cache_by_tic = None
            return
        idx_df = pd.read_parquet(idx_path)
        if 'TIC' not in idx_df.columns or 'view' not in idx_df.columns:
            print("[revisit-cache] index.parquet lacks TIC/view — on-the-fly stitching")
            self._stitch_cache_by_tic = None
            return
        valid = None
        if os.path.exists(done_path):
            done = np.array(np.memmap(done_path, dtype=np.uint8, mode='r'))
            valid = set(np.where(done == 1)[0].tolist())
        self._stitch_cache_by_tic = {
            (int(t), int(v)): int(r)
            for t, v, r in zip(idx_df['TIC'], idx_df['view'], idx_df['row'])
            if valid is None or int(r) in valid
        }
        self._cache_data_path = data_path
        self._cache_data = None
        n_a = sum(1 for k in self._stitch_cache_by_tic if k[1] == 0)
        n_p = sum(1 for k in self._stitch_cache_by_tic if k[1] == 1)
        print(f"[revisit-cache] {n_a} anchor + {n_p} positive vectors from {cache_dir}")

    def _processed_view(self, row_idx, view=0):
        """Processed [C, seq_len] tensor for star `row_idx`, view 0=anchor / 1=positive.
        Cache first (keyed by (TIC, view)), else stitch+process on the fly."""
        row = self.stars.iloc[row_idx]
        if self._stitch_cache_by_tic is not None:
            r = self._stitch_cache_by_tic.get((int(row.get('TIC', -1)), int(view)))
            if r is not None:
                if self._cache_data is None:
                    self._cache_data = np.lib.format.open_memmap(
                        self._cache_data_path, mode='r')
                return torch.from_numpy(np.array(self._cache_data[r], dtype=np.float32))
        paths = row['parsed_paths'] if view == 0 else row['parsed_paths_pos']
        era = int(row.get('cadence_era', 0) if view == 0 else row.get('cadence_era_pos', 0))
        flux, time, qual = self._stitch(paths)
        vec, _ = self._process(flux, time, qual, {'sector': max(era, 0)})
        return vec

    # parent (_processed_star) is used by TessStitchDataset for negatives — keep it working
    # against the (TIC, view) cache by routing it to the anchor view.
    def _processed_star(self, row_idx):
        return self._processed_view(row_idx, view=0)

    def __getitem__(self, idx):
        row = self.stars.iloc[idx]
        anchor_vec = self._processed_view(idx, view=0)
        era = int(row.get('cadence_era', 0))

        targets = []
        for lbl in self.prediction_labels:
            col = self.COLUMN_MAP.get(lbl.lower(), lbl)
            val = float(row.get(col, float('nan')))
            if lbl.lower() == 'prot':
                val = np.log10(val) if (np.isfinite(val) and val > 0) else float('nan')
            targets.append(val)

        pos_real = bool(self._has_pos[idx])
        result = {
            'anchor': anchor_vec,
            'star_id': row.get('TIC', idx),
            'anchor_meta': {'tic': row.get('TIC', 0), 'sector': era},
            'physics_param': torch.tensor(targets, dtype=torch.float32),
            'anchor_instrument': torch.tensor(era, dtype=torch.long),
            # so a run can be split by whether the positive was a real second observation
            'pos_is_real': torch.tensor(int(pos_real), dtype=torch.long),
            # the instrument era the positive came from (-1 when augmentation-fallback):
            # anchor_era != positive_era is the instrument shift the physics branch must
            # become invariant to — the whole point of this dataset.
            'positive_instrument': torch.tensor(
                int(row.get('cadence_era_pos', -1)) if pos_real else -1, dtype=torch.long),
        }

        if self.mode in ('triplet', 'pair'):
            result['positive'] = (self._processed_view(idx, view=1) if pos_real
                                  else self._augment(anchor_vec))

        if self.mode == 'triplet':
            pool = self.era_lookup.get(era, [])
            neg_idx = idx
            if len(pool) > 1:
                for _ in range(8):
                    neg_idx = int(np.random.choice(pool))
                    if neg_idx != idx:
                        break
            if neg_idx == idx:
                neg_idx = int(np.random.randint(len(self.stars)))
            result['negative'] = self._processed_view(neg_idx, view=0)

        return result
