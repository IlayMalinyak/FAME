"""Raw multimodal dataset for the vanilla-supervised baseline.

``dataset.MultimodalPairDataset`` already resolves RAW files per star (light
curves via ``kepler_path``/``tess_paths``, spectra via ``lamost_path``/
``apogee_path``) and carries the per-modality load + transform helpers. It is
built for contrastive training though, so ``__getitem__`` returns a random PAIR
of modalities (``_get_deterministic_pair``). A supervised model needs every
present modality at once plus a presence mask -- the same contract the alignment
backbone consumes -- which is what this subclass provides.

Two behaviours here are deliberate and load-bearing:

* **A star is never dropped.** ``MultimodalPairDataset`` raises ``SkipSample``
  when a file is missing or unreadable; here a failed modality is marked ABSENT
  and the star survives. Dropping stars would silently shrink the test fold and
  break the apples-to-apples comparison with the pipeline arms, which score every
  star in the frozen fold. Failures are counted and reported via ``load_stats``.
* **Absent modalities are zero-filled + masked**, exactly as the alignment
  backbone treats a missing modality (``latent_backbone.forward``), so the
  supervised model sees the same missing-data semantics.

All SIX of the pipeline's modalities are reachable, but by four different
routes, none of which is the master's ``*_path`` column alone:
  kepler  <npy_path>/<ID>.npy          (read_row; kepler_path is unparseable)
  tess    tess_paths JSON              (after repairing a stale home prefix)
  lamost  HEALPix HDF5 by obsid        (the FITS layout was deleted)
  apogee  HEALPix HDF5 by FITS name    (ditto; the dead path is still the ID)
  galah   per-sobject_id group         (measured shard index)
  gaia    XP flux row                  (measured shard index)
Run ``baselines.sweep_load_coverage`` for the current LOADABLE coverage -- the
master's ``has_*`` flags only record that an identifier exists.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dataset.dataset import (LightCurveDataset, MultimodalPairDataset,
                             SkipSample)

# Modalities this dataset can resolve from raw files, and their path columns.
SUPPORTED = ("kepler", "tess", "lamost", "apogee", "galah", "gaia")

# GALAH and Gaia XP are reached through a MEASURED id -> shard index rather than
# a computed HEALPix address: GALAH stores one group per sobject_id, and the
# Gaia directory numbers do not reproduce from coordinates at any nside. Build
# with `baselines.build_spectra_index`.
INDEX_DIR = Path(__file__).parent / "indices"
GALAH_INDEX = INDEX_DIR / "galah_index.parquet"
GAIA_INDEX = INDEX_DIR / "gaia_index.parquet"
PATH_COLS = {
    "kepler": "kepler_path",
    "tess": "tess_paths",
    "lamost": "lamost_path",
    "apogee": "apogee_path",
}
# LAMOST columns needed by the HDF5 loader (the per-file FITS layout that
# `lamost_path` points at no longer exists -- see LAMOST_HDF5_DIR below).
LAMOST_COLS = ("lamost_obsid", "ra", "dec", "KID", "galah_sobject_id")

# Kepler light curves are NOT read through `kepler_path`: `read_row` only honours
# that column via `_parse_paths`, which does not understand a bare path string
# and silently returns np.zeros((seq_len, 1)) -- an all-zero crop that then
# normalizes to NaN. The encoder itself (src/kepler.py) reads
# `<npy_path>/<ID>.npy`, so the baseline uses that same route, with ID = KID.
KEPLER_NPY_DIR = "/home/ilay.kamai/work/lightPred/data/raw_npy"

# The master was written when home was mounted without the `users/` component.
# h5py/astropy then fail to open, and the light-curve loader's except-branch
# returns ZEROS with the modality still flagged present -- a silent corruption
# that looks like a healthy batch. Rewritten at master-build time AND guarded
# at load time (`_is_degenerate`), because a path convention is not a contract.
STALE_PREFIX = "/home/ilay.kamai/"
LIVE_PREFIX = "/home/ilay.kamai/"

# LAMOST spectra now live in HEALPix-sharded HDF5 (nside=16, ring), indexed by
# obsid through each shard's `designation` map. Loader mirrors
# `src/cross_modal.py:_load_lamost`, which is the current working reader.
LAMOST_HDF5_DIR = "/home/ilay.kamai/work/lamost/hdf5_data"
LAMOST_NSIDE = 16

# APOGEE went the same way: the aspcapStar-dr17-*.fits layout `apogee_path`
# points at is gone, and the spectra now sit in HEALPix shards with an identical
# schema (designation/flux/error/ra/dec), so both share one reader.
# `key`: how to derive a shard's `designation` from a master row. LAMOST keys on
# the numeric obsid; APOGEE shards store the original FITS FILENAME, which is
# exactly the basename of the (now-dead) apogee_path -- so the stale path column
# is still useful as an identifier even though the file it names is gone.
SPECTRA_HDF5 = {
    "lamost": {"dir": LAMOST_HDF5_DIR, "nside": 16,
               "key": lambda r: str(int(r["lamost_obsid"]))},
    "apogee": {"dir": "/home/ilay.kamai/work/apogee/hdf5_data", "nside": 16,
               "key": lambda r: Path(str(r["apogee_path"])).name},
}

SPECTRA_MODALITIES = ("lamost", "apogee", "galah", "gaia")

# APOGEE shards carry no wavelength array; DR17 aspcapStar spectra live on the
# standard fixed log-linear grid, so it is reconstructed rather than stored.
APOGEE_N_PIX = 8575
APOGEE_LOGW0, APOGEE_DLOGW = 4.179, 6e-6


def build_master(split_parquet: str | Path, master_raw: str | Path,
                 out: str | Path, fold_col: str = "fold_full") -> Path:
    """Join the frozen split onto the raw master, one row per star.

    The multimodal master is OBSERVATION-level (multiple rows per star); the
    frozen split is star-level. Collapse to the first non-null path per star per
    modality, then inner-join on the eligible stars. Emits a training-ready
    star-level parquet.
    """
    split = pd.read_parquet(split_parquet)
    split = split[split[fold_col] != ""].copy()

    cols = (["gaia_source_id"] + list(PATH_COLS.values()) + list(LAMOST_COLS))
    mm = pd.read_parquet(master_raw, columns=cols)
    # first() skips NaN, so this is "first non-null path per star".
    star_level = mm.groupby("gaia_source_id", as_index=False).first()

    df = split.merge(star_level, on="gaia_source_id", how="left")
    # Repair the stale home prefix on every path-bearing column (tess_paths is a
    # JSON blob, so a plain string replace covers it too).
    # NB: no dtype gate here. pandas >=3 stores these as `str`, not `object`, so
    # a `dtype == object` check silently skips every column and leaves the stale
    # prefix in place -- which is how the TESS repair no-op'd the first time.
    for col in PATH_COLS.values():
        df[col] = df[col].map(
            lambda v: v.replace(STALE_PREFIX, LIVE_PREFIX)
            if isinstance(v, str) else v)
    for mod, col in PATH_COLS.items():
        df[f"has_{mod}"] = df[col].notna()
    # LAMOST/APOGEE availability is identifier+coords, NOT the `*_path` columns:
    # both FITS layouts are gone and the spectra are reached through HEALPix
    # shards. APOGEE still keys off the path STRING (its basename is the shard
    # designation), so the column must be present even though the file is not.
    coords = df["ra"].notna() & df["dec"].notna()
    df["has_lamost"] = df["lamost_obsid"].notna() & coords
    df["has_apogee"] = df["apogee_path"].notna() & coords
    # GALAH/Gaia resolve through the measured shard index, so
    # availability is "the identifier is present AND indexed".
    for mod, col, idx_path in (("galah", "galah_sobject_id", GALAH_INDEX),
                               ("gaia", "gaia_source_id", GAIA_INDEX)):
        if col not in df.columns or not idx_path.exists():
            df[f"has_{mod}"] = False
            print(f"[build_master] {mod}: no {col} column or index -> absent")
            continue
        key = "sobject_id" if mod == "galah" else "gaia_source_id"
        known = set(pd.read_parquet(idx_path, columns=[key])[key].tolist())
        df[f"has_{mod}"] = df[col].map(
            lambda v: bool(pd.notna(v) and int(v) in known))
    # `ID` is what read_row joins onto npy_path; Kepler availability is that id
    # having a file on disk, not the dead `kepler_path` column.
    df["ID"] = df["KID"]
    kep_ids = df["KID"].dropna().astype("int64").unique()
    on_disk = {i for i in kep_ids
               if (Path(KEPLER_NPY_DIR) / f"{int(i)}.npy").exists()}
    df["has_kepler"] = df["KID"].map(
        lambda v: bool(pd.notna(v) and int(v) in on_disk))
    print(f"[build_master] kepler npy on disk: {len(on_disk):,}/{len(kep_ids):,} ids")
    df = df[df[[f"has_{m}" for m in SUPPORTED]].any(axis=1)].reset_index(drop=True)

    out = Path(out)
    df.to_parquet(out, index=False)
    print(f"[build_master] wrote {out} ({len(df):,} stars)")
    for m in SUPPORTED:
        print(f"    {m:8s} {int(df[f'has_{m}'].sum()):8,d} "
              f"({100 * df[f'has_{m}'].mean():5.1f}%)")
    return out


class MultimodalSupervisedDataset(MultimodalPairDataset):
    """All present modalities per star + presence mask + a scalar label.

    Returns
    -------
    ``{"modalities": {name: FloatTensor}, "mask": {name: bool},
       "y": float32, "star_id": int64}``
    with absent/failed modalities zero-filled and ``mask=False``.
    """

    def __init__(self, master_parquet: str | Path, *, label_col: str,
                 fold_col: str = "fold_full", folds: tuple[str, ...] = ("train",),
                 modalities: tuple[str, ...] = SUPPORTED,
                 label_fraction: float = 1.0, label_fraction_seed: int = 42,
                 drop_modalities: tuple[str, ...] = (), **kwargs):
        df = pd.read_parquet(master_parquet)
        df = df[df[fold_col].isin(folds)].reset_index(drop=True)

        # LEAKAGE GUARD for the probe comparison. When this supervised model is
        # going to be frozen and probed against the alignment encoders, the
        # probe's TEST stars must never have been trained on -- otherwise the
        # supervised curve is scored on its own training labels and wins by
        # construction. `exclude_star_ids` is applied to EVERY fold this dataset
        # is asked for, so a train/cal loader physically cannot see them.
        ex = kwargs.pop("exclude_star_ids", None)
        if ex is not None and len(ex):
            before = len(df)
            df = df[~df["gaia_source_id"].isin(set(np.asarray(ex).tolist()))]
            df = df.reset_index(drop=True)
            print(f"[dataset] exclude_star_ids: dropped {before - len(df):,} of "
                  f"{before:,} rows in folds={folds}")

        # Label-efficiency knob: subsample the TRAINING stars only. This MASKS
        # nothing else -- the fold, the test set and the star population are
        # untouched, so the curve varies label count alone (contrast with the
        # TESS `label_fraction`, which resamples the population).
        if label_fraction < 1.0:
            rng = np.random.RandomState(label_fraction_seed)
            n_keep = max(1, int(round(len(df) * label_fraction)))
            keep = rng.permutation(len(df))[:n_keep]
            df = df.iloc[np.sort(keep)].reset_index(drop=True)

        self.modalities = tuple(m for m in modalities if m not in drop_modalities)
        self.label_col = label_col
        self._y = df[label_col].to_numpy(dtype=np.float32)
        self._star_ids = df["gaia_source_id"].to_numpy(dtype=np.int64)
        # {modality: n_failed_loads} -- surfaced so a silent file-permission or
        # path-drift problem shows up as a coverage collapse, not as bad metrics.
        self.load_stats: dict[str, int] = {m: 0 for m in self.modalities}
        # LAMOST HDF5 shard handles, opened lazily per worker.
        self._h5_handles: dict = {}
        self._h5_index: dict = {}
        self._indices: dict = {}

        # Bypass MultimodalPairDataset.__init__: it round-trips a parquet and
        # precomputes availability with a per-row `.iloc` loop (302k iterations,
        # re-paid in every DataLoader worker). We hold the frame directly and
        # vectorize availability instead. Everything else it sets up is
        # replicated below, then LightCurveDataset does the real work.
        from multimodal_alignment.baselines.transforms import DEFAULT_SEQ_LENS
        self.seq_lens = dict(DEFAULT_SEQ_LENS)
        self.seq_lens.update(kwargs.pop("seq_lens", None) or {})
        self.max_seq_len = max(self.seq_lens.values())
        crop_type = kwargs.pop("crop_type", None) or {
            "kepler": "random", "tess": "tess_sectors",
            "lamost": None, "apogee": None,
        }
        # Default to each encoder's OWN pipeline. Without transforms the
        # light-curve path returns all-zero tensors that pass every shape check,
        # so an empty dict is never a safe default here.
        transforms = kwargs.pop("transforms", None)
        if transforms is None:
            from multimodal_alignment.baselines.transforms import build_transforms
            transforms = build_transforms(self.seq_lens)
        preprocess_transforms = kwargs.pop("preprocess_transforms", None) or {}

        # npy_path routes read_row to <npy_path>/<ID>.npy (the Kepler branch).
        # TESS never reaches read_row -- get_single_crop takes the sector branch
        # first, since crop_type_dict['tess'] == 'tess_sectors'.
        # use_acf/use_fft must be ON: the LC branch drops the ACF and FFT
        # channels unless flagged, leaving 2 channels where the encoders expect
        # 4 (flux_std, flux_med, ACF, FFT).
        LightCurveDataset.__init__(
            self, df=df, transforms=transforms, seq_len=self.max_seq_len,
            npy_path=kwargs.pop("npy_path", KEPLER_NPY_DIR),
            use_acf=kwargs.pop("use_acf", True), use_fft=kwargs.pop("use_fft", True),
            # Gates the proxy_long/proxy_mid channel append (dataset.py:2199).
            # Per-key guarded, so it only fires for a modality whose pipeline
            # actually produced proxies: Kepler 4->6 channels, TESS untouched.
            use_activity_proxy=kwargs.pop("use_activity_proxy", True),
            # ...but NOT the three Prot-source flag scalars it also appends.
            # kepler_activity_v2 is 6 channels = AstroConformer 4 (flux_std,
            # flux_med, proxy_long, proxy_mid) + CNN 2 (ACF, LS); the flags are
            # not part of that layout and would make it 9 (and TESS 7).
            activity_proxy_flag_keys=kwargs.pop("activity_proxy_flag_keys", ()),
            crop_type=crop_type.get("tess", "tess_sectors"),
            preprocess_transforms=None, labels=[label_col], **kwargs)

        self.crop_type_dict = crop_type
        self.transforms = transforms
        self.modality_preprocess_transforms = preprocess_transforms
        self.labels = [label_col]
        self.physics_meta = []
        self.seed = label_fraction_seed
        self.rng = np.random.RandomState(label_fraction_seed)
        self.target_norm = kwargs.get("target_norm", "solar")
        self.return_masks = False
        self.mask_transform = None
        # Vectorized availability: (n_stars, n_modalities) bool, one lookup per
        # __getitem__ instead of a per-row dict probe.
        # FAIL LOUDLY on a master that carries no availability columns. The
        # `df.get(..., False)` default below silently marked EVERY modality of
        # EVERY star absent when handed the raw frozen split (which has
        # `kepler`/`tess`/... but not `has_kepler`/`has_tess`/...). Training then
        # ran to completion on all-zero inputs, early-stopped, and exited 0 --
        # 171,421/171,421 stars with zero modalities, job 152742. The `has_*`
        # columns come from build_master(); a master without them is a pipeline
        # error, never "nothing is available".
        missing = [m for m in self.modalities if f"has_{m}" not in df.columns]
        if len(missing) == len(self.modalities):
            raise ValueError(
                f"master has no has_* availability columns (checked "
                f"{['has_' + m for m in self.modalities]}). This looks like the "
                f"raw frozen split rather than a build_master() output -- run "
                f"python -m multimodal_alignment.baselines.build_training_master "
                f"first and pass ITS output as --master.")
        if missing:
            print(f"[dataset] WARNING: no has_* column for {missing} -> treated "
                  f"as absent for every star")

        self._avail = np.stack(
            [df.get(f"has_{m}", pd.Series(False, index=df.index)).to_numpy(bool)
             for m in self.modalities], axis=1)
        cov = self._avail.mean(axis=0)
        print("[dataset] availability: "
              + "  ".join(f"{m}={c:.3f}" for m, c in zip(self.modalities, cov)))
        n_empty = int((~self._avail.any(axis=1)).sum())
        if n_empty:
            print(f"[dataset] WARNING: {n_empty:,}/{len(self._avail):,} stars "
                  f"have ZERO available modalities")

    def __len__(self) -> int:
        return len(self._star_ids)

    def _available(self, idx: int) -> list[str]:
        return [m for m, ok in zip(self.modalities, self._avail[idx]) if ok]

    # -- LAMOST: HEALPix-sharded HDF5 ---------------------------------------

    @staticmethod
    def _healpix_index(ra: float, dec: float, nside: int = LAMOST_NSIDE) -> int:
        from astropy_healpix import HEALPix
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        hp = HEALPix(nside=nside, order="ring", frame="icrs")
        return int(hp.skycoord_to_healpix(
            SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")))

    def _get_shard(self, modality: str, hp_idx: int):
        """Open + cache a HEALPix shard and its id -> row map (LRU of 8)."""
        import h5py
        path = str(Path(SPECTRA_HDF5[modality]["dir"]) / f"healpix_{hp_idx}.h5")
        if path not in self._h5_handles:
            if len(self._h5_handles) >= 8:
                old = next(iter(self._h5_handles))
                self._h5_handles.pop(old).close()
                self._h5_index.pop(old, None)
            hf = h5py.File(path, "r")
            idx_map = {}
            for i, d in enumerate(hf["designation"][:]):
                s = d.decode("utf-8") if isinstance(d, bytes) else str(d)
                idx_map[s[:-2] if s.endswith(".0") else s] = i
            self._h5_handles[path] = hf
            self._h5_index[path] = idx_map
        return self._h5_handles[path], self._h5_index[path]

    def _load_spectrum_h5(self, row, modality: str):
        spec = SPECTRA_HDF5[modality]
        try:
            key = spec["key"](row)
        except (TypeError, ValueError):
            raise SkipSample(f"{modality}: unusable identifier")
        if not key or key in ("nan", "None"):
            raise SkipSample(f"{modality}: no identifier")
        hf, idx_map = self._get_shard(
            modality, self._healpix_index(float(row["ra"]), float(row["dec"]),
                                          spec["nside"]))
        if key not in idx_map:
            raise SkipSample(f"{modality} id {key} absent from its shard")
        i = idx_map[key]
        flux = hf["flux"][i].astype(np.float32)
        if "wavelength" in hf:
            wv = hf["wavelength"][i].astype(np.float32)
        else:
            wv = (10.0 ** (APOGEE_LOGW0 + APOGEE_DLOGW
                           * np.arange(flux.shape[-1], dtype=np.float64))
                  ).astype(np.float32)
        return flux, {"instrument_id": 2, "signal_type_id": 1, "object_id": key,
                      "modality_name": modality, "wavelength": wv, "RV": 0.0}

    # -- GALAH / Gaia XP: measured id -> shard index ------------------------

    def _index(self, which: str):
        """Lazily load and cache an id->shard index (per worker process)."""
        if which not in self._indices:
            path = GALAH_INDEX if which == "galah" else GAIA_INDEX
            if not path.exists():
                raise SkipSample(f"{which}: index missing at {path}; run "
                                 f"baselines.build_spectra_index")
            df = pd.read_parquet(path)
            key = "sobject_id" if which == "galah" else "gaia_source_id"
            if which == "galah":
                self._indices[which] = dict(zip(df[key].to_numpy(),
                                                df["shard"].to_numpy()))
            else:
                self._indices[which] = dict(zip(
                    df[key].to_numpy(),
                    zip(df["shard"].to_numpy(), df["row"].to_numpy())))
        return self._indices[which]

    def _h5(self, path: str):
        """Open + cache an arbitrary shard file (LRU of 8)."""
        import h5py
        if path not in self._h5_handles:
            if len(self._h5_handles) >= 8:
                old = next(iter(self._h5_handles))
                self._h5_handles.pop(old).close()
                self._h5_index.pop(old, None)
            self._h5_handles[path] = h5py.File(path, "r")
        return self._h5_handles[path]

    def _load_galah(self, row):
        sid = row.get("galah_sobject_id")
        if sid is None or (isinstance(sid, float) and np.isnan(sid)):
            raise SkipSample("galah: no galah_sobject_id")
        shard = self._index("galah").get(int(sid))
        if shard is None:
            raise SkipSample(f"galah sobject_id {int(sid)} not in any shard")
        grp = self._h5(str(shard)).get(str(int(sid)))
        if grp is None:
            raise SkipSample(f"galah group {int(sid)} missing from {shard}")
        # `sob` = observed spectrum, `wave` = its wavelength grid (`smod` is the
        # synthetic model fit and `uob` the uncertainty -- neither is the input).
        return (np.asarray(grp["sob"][:], dtype=np.float32),
                {"instrument_id": 2, "signal_type_id": 1, "object_id": str(int(sid)),
                 "modality_name": "galah",
                 "wavelength": np.asarray(grp["wave"][:], dtype=np.float32),
                 "RV": 0.0})

    def _load_gaia(self, row):
        sid = row.get("gaia_source_id")
        if sid is None or (isinstance(sid, float) and np.isnan(sid)):
            raise SkipSample("gaia: no gaia_source_id")
        hit = self._index("gaia").get(int(sid))
        if hit is None:
            raise SkipSample(f"gaia source_id {int(sid)} not in any shard")
        shard, r = hit
        hf = self._h5(str(shard))
        flux = np.asarray(hf["flux"][int(r)], dtype=np.float32)
        wv = np.asarray(hf["wavelength"][:], dtype=np.float32)
        if wv.ndim > 1:
            wv = wv[int(r)]
        return flux, {"instrument_id": 3, "signal_type_id": 1,
                      "object_id": str(int(sid)), "modality_name": "gaia",
                      "wavelength": wv, "RV": 0.0}

    def _load_modality(self, row, modality_name: str, idx: int):
        if modality_name in SPECTRA_HDF5:
            return self._load_spectrum_h5(row, modality_name)
        if modality_name == "galah":
            return self._load_galah(row)
        if modality_name == "gaia":
            return self._load_gaia(row)
        return super()._load_modality(row, modality_name, idx)

    def _transform_modality(self, data, modality_name: str, info: dict, idx: int):
        """Pad/trim to the modality's OWN length, not the global maximum.

        The parent pads every modality to ``max_seq_len`` so a contrastive batch
        can stack mixed modalities. Here each modality feeds its own encoder, so
        a shared length would only pad LAMOST with 4k of filler and cut 2k real
        pixels off APOGEE. ``max_seq_len`` is swapped for the per-modality value
        around the parent call.
        """
        target = int(self.seq_lens.get(modality_name, self.max_seq_len))

        if modality_name == "gaia":
            # Gaia XP is a 343-point sampled spectrum and its RobustScaler
            # returns a COLUMN (T, 1). The parent's spectra branch treats dim 0
            # as channels, so it pads to (343, 340) and then fails to expand.
            # Handled here instead of forcing that branch to cope.
            x = np.asarray(data, dtype=np.float32).squeeze()
            tf = self.transforms.get("gaia")
            if tf is not None:
                x, _, info = tf(x, None, info)
            t = torch.as_tensor(np.asarray(x, dtype=np.float32)).squeeze()
            t = t.reshape(1, -1)
            if t.shape[-1] < target:
                t = torch.nn.functional.pad(t, (0, target - t.shape[-1]))
            else:
                t = t[..., :target]
            return torch.nan_to_num(t, nan=0.0), info

        saved = self.max_seq_len
        self.max_seq_len = target
        try:
            out, info = super()._transform_modality(data, modality_name, info, idx)
        finally:
            self.max_seq_len = saved
        # The parent broadcasts spectra to `2 + use_acf + use_fft` channels so a
        # contrastive batch can stack them against light curves. The spectral
        # encoders take in_channels=1, and the extra channels are exact copies,
        # so drop them rather than feed the ViT duplicated rows.
        if (modality_name in SPECTRA_MODALITIES and out.dim() == 2
                and out.shape[0] > 1):
            out = out[:1]
        return out, info

    @staticmethod
    def _is_degenerate(t) -> bool:
        """All-zero or non-finite payload.

        The light-curve reader swallows a failed open and returns zeros with the
        modality still marked present. Trusting that mask would train the model
        on empty channels while every shape check passes, so the payload itself
        is inspected rather than the flag.
        """
        if t is None or t.numel() == 0:
            return True
        return bool(not torch.isfinite(t).any() or (t == 0).all())

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        info_row = row.to_dict()

        mods: dict[str, torch.Tensor] = {}
        mask: dict[str, bool] = {}
        available = self._available(idx)
        for m in self.modalities:
            if m not in available:
                mods[m], mask[m] = None, False
                continue
            try:
                data, info = self._load_modality(row, m, idx)
                info.update(info_row)
                data, _ = self._transform_modality(data, m, info, idx)
                if self._is_degenerate(data):
                    raise SkipSample(f"{m}: degenerate payload (all-zero/non-finite)")
                mods[m], mask[m] = data, True
            except (SkipSample, OSError, KeyError, ValueError, IndexError):
                # Missing/corrupt/empty -> treat as absent, keep the star.
                self.load_stats[m] += 1
                mods[m], mask[m] = None, False

        return {"modalities": mods, "mask": mask,
                "y": np.float32(self._y[idx]),
                "star_id": int(self._star_ids[idx])}


def collate_supervised(batch: list[dict]) -> dict | None:
    """Stack a batch, zero-filling absent modalities to the batch's shape.

    A modality absent from EVERY star in the batch is emitted as None (the model
    skips it), mirroring how the alignment backbone handles a modality missing
    across the whole batch.
    """
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    names = list(batch[0]["modalities"].keys())

    out_mods: dict[str, torch.Tensor | None] = {}
    out_mask: dict[str, torch.Tensor] = {}
    for m in names:
        present = [b["modalities"][m] for b in batch if b["mask"][m]]
        flags = torch.tensor([b["mask"][m] for b in batch], dtype=torch.bool)
        out_mask[m] = flags
        if not present:
            out_mods[m] = None
            continue
        ref = present[0]
        stacked = torch.zeros((len(batch), *ref.shape), dtype=ref.dtype)
        for i, b in enumerate(batch):
            if b["mask"][m]:
                stacked[i] = b["modalities"][m]
        out_mods[m] = stacked

    return {"modalities": out_mods, "mask": out_mask,
            "y": torch.tensor([b["y"] for b in batch], dtype=torch.float32),
            "star_ids": torch.tensor([b["star_id"] for b in batch],
                                     dtype=torch.int64)}
