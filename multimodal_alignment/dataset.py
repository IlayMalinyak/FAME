"""
MultimodalRecordDataset — per-star records with multi-modal latent vectors,
catalog labels and explicit presence masks, for the full-multimodal alignment.

Gaia-anchored 6-modality dataset. Ported and generalized from the MultiLLM
Kepler-anchored `star_record.py` (which is left untouched). Differences:
  - keyed on an arbitrary anchor column (default `gaia_source_id`);
  - GALAH added as a 6th modality;
  - the cache->anchor ID bridge generalized to every survey ID;
  - `mode="aligned"` membership vectorized for the 1.35M-star crossmatch.

Three modes:
  - "aligned": multi-modal stars only (>=2 modalities with cached features)
  - "full":    all stars regardless of modality coverage
  - "literature": text-rich stars (KID-anchored only; LLM-stage use)

Self-contained — depends only on numpy/pandas/torch. Reuses MultiLLM solely
for the cached encoder features under `encoder_cache`.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Modality registry
# ---------------------------------------------------------------------------

# Ordered list of modalities. Append-only — indices are positional in
# modality_mask. GALAH is index 5.
MODALITY_NAMES = ["kepler_lc", "lamost", "apogee", "tess_lc", "gaia", "galah"]

# Catalog label fields tracked in the catalog mask.
# `log_Prot` is derived (log10 of `Prot`) — see _DERIVED_LABELS. Kepler's
# encoder trained on linear period, TESS's on log period; keeping both lets
# each modality's residual probe be supervised in its encoder's native space.
CATALOG_LABELS = [
    "teff", "logg", "feh", "Prot", "log_Prot", "plx", "RUWE",
    "Age", "Mstar", "Rstar", "Lstar",
    # `kmag_abs` was MISSING here until 2026-07-22 while being listed as a
    # kepler_lc residual target and having a LABEL_BOUNDS entry — so
    # option_c.py skipped it with a bare `continue` and every run up to and
    # including the promoted winner trained kepler_lc's head as
    # Linear(d_res, 2) with only Prot receiving gradient. The column was in
    # the master all along; this was a wiring gap, not missing data.
    "kmag_abs",
    # GALAH [X/Fe] — the 11 elements the galah_abund SpectralViT encoder is
    # supervised on. Named with an explicit `_galah` suffix (not a bare
    # `mg_fe`) because the same element is on a different zero-point scale in
    # APOGEE; keeping the survey in the name leaves room for `*_apogee`
    # targets later without an ambiguous alias. Values come from the
    # abundance supplement, not the master crossmatch — see
    # `abundance_labels_path` below.
    "mg_fe_galah", "si_fe_galah", "ca_fe_galah", "ti_fe_galah",
    "na_fe_galah", "al_fe_galah", "mn_fe_galah", "ni_fe_galah",
    "cr_fe_galah", "ba_fe_galah", "y_fe_galah",
]

# The abundance supplement's column names are upper-case (`MG_FE_galah`).
GALAH_ABUNDANCE_LABELS = [l for l in CATALOG_LABELS if l.endswith("_fe_galah")]

# Catalog labels not stored directly in the master crossmatch but derived
# from another label: {derived_label: (source_label, transform_fn)}.
_DERIVED_LABELS: dict[str, tuple[str, "callable"]] = {
    "log_Prot": ("Prot", np.log10),
}

# A catalog label may appear under different column names across crossmatches
# (the Kepler-anchored master uses Prot/RUWE/plx; the full-multimodal
# crossmatch uses prot/ruwe/parallax). Tried in order, first present wins.
_CATALOG_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "Prot": ("Prot", "prot"),
    "RUWE": ("RUWE", "ruwe"),
    "plx":  ("plx", "parallax"),
    # abundance supplement stores these upper-cased
    **{f"{el}_fe_galah": (f"{el.upper()}_FE_galah",)
       for el in ("mg", "si", "ca", "ti", "na", "al", "mn", "ni", "cr", "ba", "y")},
}

# Min-max normalization bounds — MUST match MultiDESA/util/scalars.py BOUNDS.
# Encoders were trained with labels normalized this way, so alignment must too.
# `log_Prot` is intentionally absent: the TESS faithful encoder predicts raw
# log10(Prot) with NO bound normalization. Labels not in this dict pass through
# normalize_label() unchanged — exactly the raw-log10 space we want.
LABEL_BOUNDS: dict[str, tuple[float, float]] = {
    "teff":     (3000.0, 7500.0),
    "logg":     (0.0, 5.0),
    "feh":      (-3.0, 0.5),
    "Prot":     (0.0, 70.0),
    "kmag_abs": (-7.0, 10.0),
    "plx":      (-15.0, 300.0),
    "RUWE":     (0.0, 10.0),
    # [X/Fe] — copied from MultiDESA/util/scalars.py BOUNDS (verified 2026-07-22).
    # WITHOUT these the ratios pass through normalize_label() unchanged, so the
    # residual MSE would see raw +-1 dex targets against 0-1 normalized
    # teff/logg/feh and silently weight the elements ~4x harder.
    "mg_fe_galah": (-1.0, 1.0),
    "si_fe_galah": (-1.0, 1.0),
    "ca_fe_galah": (-1.0, 1.0),
    "ti_fe_galah": (-1.0, 1.0),
    "na_fe_galah": (-1.0, 1.0),
    "al_fe_galah": (-1.0, 1.0),
    "mn_fe_galah": (-1.0, 1.0),
    "ni_fe_galah": (-1.0, 1.0),
    "cr_fe_galah": (-1.0, 1.0),
    "ba_fe_galah": (-1.0, 1.5),   # Ba runs higher; matches scalars.py
    "y_fe_galah":  (-1.0, 1.0),
}


def normalize_label(value: float, label: str) -> float:
    """Min-max normalize a label value using MultiDESA BOUNDS."""
    if label not in LABEL_BOUNDS:
        return value
    lo, hi = LABEL_BOUNDS[label]
    return (value - lo) / (hi - lo)


def denormalize_label(value: float, label: str) -> float:
    """Inverse of normalize_label."""
    if label not in LABEL_BOUNDS:
        return value
    lo, hi = LABEL_BOUNDS[label]
    return value * (hi - lo) + lo


# Map from modality name to cache directory prefix.
_CACHE_PREFIX = {
    "kepler_lc": "kepler_",
    "lamost": "lamost_",
    "apogee": "apogee_",
    "tess_lc": "tess_",
    "gaia": "gaia_",
    "galah": "galah_",
}

# A cache's ids.parquet may be keyed by any of these columns. Each maps to the
# master-crossmatch column carrying the same ID — the bridge used to join the
# cache to the dataset anchor. A cache keyed by a column whose bridge equals
# the anchor needs no join (its IDs are anchor IDs already). Order = the
# resolution priority _cache_id_col() applies when several are present.
_CACHE_ID_TO_MASTER_COL: dict[str, str] = {
    "KID": "KID",
    "TIC": "TIC",
    "source_id": "gaia_source_id",
    "gaia_source_id": "gaia_source_id",
    "obsid": "lamost_obsid",
    "lamost_obsid": "lamost_obsid",
    "APOGEE_ID": "apogee_id",
    "apogee_id": "apogee_id",
    "sobject_id": "galah_sobject_id",
    "galah_sobject_id": "galah_sobject_id",
}
_CACHE_ID_COLUMNS = tuple(_CACHE_ID_TO_MASTER_COL.keys())

# Path to the combined literature file (Li et al. + ADS); KID-keyed.
_LITERATURE_PATH = "/home/ilay.kamai/work/multimodal/crossmatch_lietal/kepler_combined_literature.parquet"

# Defaults for the full-multimodal experiment.
_DEFAULT_CACHE_ROOT = "/home/ilay.kamai/work/MultiLLM/data/encoder_cache"
_DEFAULT_MASTER_PATH = "/home/ilay.kamai/work/multimodal/multimodal_df_min2.parquet"
_DEFAULT_ANCHOR = "gaia_source_id"

# Aux modality: 13-d encoder-only side-channel (8 gaia_aux + 4 kinematics + 1
# has-kinematics indicator). Stats computed once on the alignment train split
# via scripts/build_aux_stats.py — see project_kinematics_aux memory for the
# motivation. AUX_DIM is the public-facing constant that the backbone uses to
# size its input projector. If the order of features changes here, regenerate
# aux_stats.npz and bump the version in the metadata.
AUX_DIM = 13
_DEFAULT_AUX_STATS_PATH = (
    Path(__file__).resolve().parent / "labeled_datasets" / "aux_stats.npz"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cache_id_col(cache_dir: Path) -> Optional[str]:
    """Return the cache's native ID column (one of _CACHE_ID_COLUMNS), or None
    if the cache is unreadable or keyed by an unsupported column."""
    ids_path = cache_dir / "ids.parquet"
    if not ids_path.exists():
        return None
    try:
        import pyarrow.parquet as pq
        names = set(pq.read_schema(ids_path).names)
    except Exception:
        return None
    return next((c for c in _CACHE_ID_COLUMNS if c in names), None)


def _find_cache_dir(cache_root: Path, prefix: str) -> Optional[Path]:
    """Find the cache directory for a modality (there may be multiple; pick latest)."""
    if not cache_root.exists():
        return None
    candidates = [
        d for d in cache_root.iterdir()
        if d.is_dir() and d.name.startswith(prefix) and not d.name.endswith("_old_invalid")
        and _cache_id_col(d) is not None  # skip caches with no resolvable ID
    ]
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    best, best_ts = None, ""
    for c in candidates:
        meta_file = c / "metadata.json"
        if meta_file.exists():
            with open(meta_file) as f:
                ts = json.load(f).get("timestamp", "")
            if ts > best_ts:
                best_ts, best = ts, c
    return best or candidates[0]


def _resolve_catalog_col(columns, label: str) -> Optional[str]:
    """Resolve a CATALOG_LABEL to the column actually present (alias-aware)."""
    for col in _CATALOG_COLUMN_ALIASES.get(label, (label,)):
        if col in columns:
            return col
    return None


class _ModalityCache:
    """Lazy-loaded cache for one modality's features, keyed by the dataset anchor.

    A cache keyed by a non-anchor column is joined to the anchor via
    `id_to_anchor` — a {native_id: anchor_id} map built from the master
    crossmatch. When the cache's ID column already equals the anchor
    (`id_to_anchor=None`), its IDs are used directly.

    Optional ``fallback_dir`` layers a supplementary cache produced by
    ``scripts/build_inclination_features.py`` on top. The fallback's
    ``ids.parquet`` is already anchor-keyed (``dr3_source_id``) so no
    bridge is needed. ``get()`` checks the canonical cache first; on
    miss, falls through to the fallback. Used to recover features for
    stars excluded from the master ``_min2`` cut without re-encoding.
    """

    def __init__(self, cache_dir: Path, id_col: str,
                 id_to_anchor: Optional[dict] = None,
                 fallback_dir: Optional[Path] = None):
        self.cache_dir = cache_dir
        self.id_col = id_col
        ids_df = pd.read_parquet(cache_dir / "ids.parquet")
        self.features = np.load(cache_dir / "features.npy", mmap_mode="r")
        self.dim = self.features.shape[1]

        # Map anchor ID -> row index. Multiple observations per star are
        # possible (e.g. LAMOST); keep the first occurrence per anchor. For
        # bridged caches, rows whose native ID has no anchor are dropped.
        #
        # CRITICAL: build this map with EXACT integer arithmetic. The previous
        # vectorized ``pd.Series.map`` path produced a float64 Series whenever
        # any native ID was unmapped (NaN), which silently ROUNDS the 19-digit
        # Gaia anchor IDs (>2**53). Only ~50% of Kepler/TESS Gaia IDs are
        # float64-exact, so half of every bridged modality's features were
        # stored under a corrupted anchor key and then read back as "absent"
        # (zeroed) — a silent ~50% data loss. A Python loop here costs ~3s over
        # all modalities at init (negligible vs. training), and is correct.
        native_vals = ids_df[id_col].to_numpy()
        self._anchor_to_idx: dict[int, int] = {}
        n_unmapped = 0
        for row, k in enumerate(native_vals.tolist()):
            if k is None or (isinstance(k, float) and np.isnan(k)):
                continue
            if id_to_anchor is None:
                aid = k                       # cache IDs are already anchor IDs
            else:
                aid = id_to_anchor.get(k)
                if aid is None and not isinstance(k, str):
                    aid = id_to_anchor.get(int(k))   # int/float dict-key parity
                if aid is None:
                    n_unmapped += 1
                    continue
            self._anchor_to_idx.setdefault(int(aid), row)
        self.n_unmapped = n_unmapped

        with open(cache_dir / "metadata.json") as f:
            self.metadata = json.load(f)

        # Lazily loaded — only the eval path needs them.
        self._targets: Optional[np.ndarray] = None

        # Fallback (supplementary) cache. Already anchor-keyed, so no
        # bridge — `ids.parquet` has a single `dr3_source_id` column. Skip
        # anchors that already exist in the canonical cache (canonical
        # wins by construction).
        self._fallback_features: Optional[np.ndarray] = None
        self._fallback_anchor_to_idx: dict[int, int] = {}
        if fallback_dir is not None and (fallback_dir / "features.npy").exists():
            fb_feats = np.load(fallback_dir / "features.npy", mmap_mode="r")
            assert fb_feats.shape[1] == self.dim, (
                f"fallback features dim {fb_feats.shape[1]} != canonical {self.dim} "
                f"at {fallback_dir} — encoder mismatch")
            fb_ids = pd.read_parquet(fallback_dir / "ids.parquet")
            anchor_col = "dr3_source_id" if "dr3_source_id" in fb_ids.columns else fb_ids.columns[0]
            fb_ids[anchor_col] = pd.to_numeric(fb_ids[anchor_col], errors="coerce")
            fb_ids = fb_ids.dropna(subset=[anchor_col])
            fb_ids[anchor_col] = fb_ids[anchor_col].astype("int64")
            fb_ids = fb_ids.reset_index(drop=True)
            self._fallback_features = fb_feats
            for row, aid in enumerate(fb_ids[anchor_col].to_numpy().tolist()):
                if aid in self._anchor_to_idx:
                    continue  # canonical wins
                self._fallback_anchor_to_idx.setdefault(aid, row)

    @property
    def target_labels(self) -> list[str]:
        """Names of the per-target columns in targets.npy. Order matters."""
        return list(self.metadata.get("prediction_labels")
                    or self.metadata.get("labels") or [])

    def _ensure_targets(self) -> Optional[np.ndarray]:
        if self._targets is None:
            tpath = self.cache_dir / "targets.npy"
            if not tpath.exists():
                return None
            self._targets = np.load(tpath, mmap_mode="r")
        return self._targets

    def get_targets(self, anchor_id: int) -> Optional[np.ndarray]:
        """Per-target row for ``anchor_id`` (encoder's training labels).

        Fallback rows have no targets.npy — `None` for anchors that only
        live in the fallback cache."""
        t = self._ensure_targets()
        if t is None:
            return None
        idx = self._anchor_to_idx.get(anchor_id)
        if idx is None:
            return None
        return np.array(t[idx])

    def get(self, anchor_id: int) -> Optional[np.ndarray]:
        idx = self._anchor_to_idx.get(anchor_id)
        if idx is not None:
            return np.array(self.features[idx])  # copy from mmap
        if self._fallback_features is not None:
            fidx = self._fallback_anchor_to_idx.get(anchor_id)
            if fidx is not None:
                return np.array(self._fallback_features[fidx])
        return None

    def has(self, anchor_id: int) -> bool:
        return (anchor_id in self._anchor_to_idx
                or anchor_id in self._fallback_anchor_to_idx)

    @property
    def anchor_ids(self) -> set[int]:
        out = set(self._anchor_to_idx.keys())
        if self._fallback_anchor_to_idx:
            out |= set(self._fallback_anchor_to_idx.keys())
        return out


# ---------------------------------------------------------------------------
# Aux side-channel loader (13-d gaia_aux + kinematics + indicator)
# ---------------------------------------------------------------------------

class _AuxLoader:
    """Always-present 13-d aux vector keyed by anchor ID, z-scored once.

    Missing kinematics rows (~6%) get the loader's median-imputed values plus
    a 0 in the indicator dim (idx 12). Missing gaia_aux rows (<0.6% on the
    master) are also median-imputed — gaia_aux is essentially universal so we
    don't carry a separate indicator for it.

    Loaded eagerly at dataset init: the lookup is a contiguous (N, 13)
    float32 array plus an int64 row map keyed by anchor ID. Per-record
    access is one dict lookup + an array view — negligible overhead in
    `_build_record`.
    """

    def __init__(self, anchor_ids: np.ndarray,
                 master_path: str = _DEFAULT_MASTER_PATH,
                 stats_path: Path = _DEFAULT_AUX_STATS_PATH,
                 kinematics_path: Optional[str] = None):
        # Import locally to avoid a hard dep when aux is disabled.
        from multimodal_alignment.evaluation.fine_tune.datasets import (
            load_gaia_aux, load_kinematics_aux, _KIN_PATH,
        )

        # Which kinematics table to use (default: the min2 table baked into the
        # fine-tune package; the 8M min1 run passes its own min1 table).
        kin_path = Path(kinematics_path) if kinematics_path else Path(_KIN_PATH)

        sids = np.asarray(anchor_ids, dtype=np.int64)
        gaia = load_gaia_aux(sids, master_path=master_path)
        Xg = np.asarray(gaia["X"], dtype=np.float32)            # (N, 8)
        kin = load_kinematics_aux(sids, kinematics_path=kin_path)
        Xk = np.asarray(kin["X"], dtype=np.float32)             # (N, 4)

        # has-kinematics indicator straight from the kinematics parquet.
        kin_df = pd.read_parquet(kin_path, columns=["gaia_source_id", "has_uvw"])
        kin_df = kin_df.drop_duplicates("gaia_source_id", keep="first")
        has_kin_lookup = dict(zip(
            kin_df["gaia_source_id"].to_numpy(),
            kin_df["has_uvw"].to_numpy().astype(np.float32),
        ))
        has_kin = np.array(
            [has_kin_lookup.get(int(s), 0.0) for s in sids], dtype=np.float32
        ).reshape(-1, 1)

        X = np.concatenate([Xg, Xk, has_kin], axis=1)
        assert X.shape == (len(sids), AUX_DIM), X.shape

        # Z-score using stats from the alignment TRAIN split (no leakage).
        # The indicator dim has stats forced to (0, 1) so it stays raw {0, 1}.
        if not stats_path.exists():
            raise FileNotFoundError(
                f"aux_stats not found at {stats_path}. Run: "
                "python scripts/build_aux_stats.py"
            )
        stats = np.load(stats_path)
        mean = stats["mean"].astype(np.float32)
        std = stats["std"].astype(np.float32)
        assert mean.shape == (AUX_DIM,), mean.shape
        X = (X - mean) / std
        self.features = np.ascontiguousarray(X, dtype=np.float32)
        self._anchor_to_idx: dict[int, int] = {
            int(a): i for i, a in enumerate(sids.tolist())
        }
        self.n_with_kinematics = int(has_kin.sum())
        self.dim = AUX_DIM

    def get(self, anchor_id: int) -> Optional[np.ndarray]:
        idx = self._anchor_to_idx.get(int(anchor_id))
        if idx is None:
            return None
        return self.features[idx]


# ---------------------------------------------------------------------------
# MultimodalRecordDataset
# ---------------------------------------------------------------------------

class MultimodalRecordDataset(Dataset):
    """PyTorch Dataset yielding per-star records with multi-modal latents.

    Parameters
    ----------
    cache_root : str
        Root directory of the encoder caches (MultiLLM `encoder_cache`).
    master_path : str
        Path to the master crossmatch parquet.
    anchor : str
        Crossmatch column the dataset is keyed on ("gaia_source_id" or "KID").
    mode : str
        One of "aligned", "full", "literature".
    literature_subset : str
        For mode="literature": "all", "train", "val", or "test".
    literature_path : str
        Path to the combined literature parquet.
    modalities : list[str] | None
        Restrict to a subset of modalities; None loads every cache present.
    cache_dirs : dict[str, str] | None
        Explicit {modality: cache_dir} overrides. When given for a modality,
        that exact directory is used instead of the prefix+timestamp search —
        the deterministic path for reproducible runs.
    """

    def __init__(
        self,
        cache_root: str = _DEFAULT_CACHE_ROOT,
        master_path: str = _DEFAULT_MASTER_PATH,
        anchor: str = _DEFAULT_ANCHOR,
        mode: str = "aligned",
        literature_subset: str = "all",
        literature_path: str = _LITERATURE_PATH,
        modalities: Optional[list[str]] = None,
        cache_dirs: Optional[dict[str, str]] = None,
        aux_enabled: bool = False,
        aux_stats_path: Optional[str] = None,
        kinematics_path: Optional[str] = None,
        fallback_root: Optional[str] = None,
        abundance_labels_path: Optional[str] = None,
        prot_labels_path: Optional[str] = None,
        prot_labels_col: str = "adopted_Prot",
        prot_labels_ci_col: Optional[str] = "CI80_rel",
        prot_labels_max_ci: Optional[float] = 0.4,
    ):
        assert mode in ("aligned", "aligned_min1", "full", "literature"), \
            f"Invalid mode: {mode}"
        self.mode = mode
        self.anchor = anchor
        self.cache_root = Path(cache_root)
        self.aux_enabled = aux_enabled
        self._kinematics_path = kinematics_path
        self._aux: Optional[_AuxLoader] = None

        # Validate optional modality filter.
        if modalities is None:
            active_prefixes = dict(_CACHE_PREFIX)
        else:
            unknown = [m for m in modalities if m not in _CACHE_PREFIX]
            if unknown:
                raise ValueError(
                    f"Unknown modalities {unknown}; expected from {list(_CACHE_PREFIX.keys())}"
                )
            active_prefixes = {m: _CACHE_PREFIX[m] for m in modalities}
        self.active_modalities: list[str] = list(active_prefixes.keys())

        # Load master crossmatch, deduplicate to one row per anchor ID.
        master_df = pd.read_parquet(master_path)
        if anchor not in master_df.columns:
            raise ValueError(f"anchor '{anchor}' not a column of {master_path}")
        master_df = master_df[master_df[anchor].notna()]
        self._catalog_df = master_df.drop_duplicates(anchor).copy()
        self._catalog_df[anchor] = self._catalog_df[anchor].astype("int64")
        self._catalog_df = self._catalog_df.set_index(anchor)

        # Optional abundance supplement (labeled_datasets/build_abundance_dataset.py),
        # keyed on the same anchor. Left-joined here rather than merged into the
        # master parquet so the shared master stays untouched for every other
        # experiment. Columns land in _catalog_df and resolve through the normal
        # _resolve_catalog_col path — no change to _build_record.
        if abundance_labels_path:
            ab_path = Path(abundance_labels_path)
            if not ab_path.exists():
                raise FileNotFoundError(f"abundance_labels_path not found: {ab_path}")
            want = [_CATALOG_COLUMN_ALIASES[l][0] for l in GALAH_ABUNDANCE_LABELS]
            ab = pd.read_parquet(ab_path, columns=[anchor] + want)
            ab = ab[ab[anchor].notna()].copy()
            ab[anchor] = ab[anchor].astype("int64")
            ab = ab.drop_duplicates(anchor).set_index(anchor)
            overlap = [c for c in want if c in self._catalog_df.columns]
            if overlap:
                raise ValueError(
                    f"abundance supplement would shadow existing master columns: {overlap}"
                )
            self._catalog_df = self._catalog_df.join(ab, how="left")
            n_any = self._catalog_df[want].notna().any(axis=1).sum()
            print(f"[dataset] abundance supplement: {ab_path.name} -> "
                  f"{len(want)} cols, {n_any:,}/{len(self._catalog_df):,} anchors labelled")

        # Optional Prot supplement: override the master Prot label with the
        # windowed rotation catalog (adopted_Prot, gated on CI80_rel) used to
        # train the kepler_activity_v2_newprot encoder, so the kepler_lc
        # RESIDUAL supervision is consistent with the encoder's learned Prot
        # space. Keyed on KID -> the join is Kepler-only, so it naturally scopes
        # the override to Kepler stars; TESS's log_Prot supervision (a different
        # set of stars) is untouched. Applied here rather than merged into the
        # shared master parquet so every other experiment stays byte-identical.
        # New windowed labels are used where present (gated); stars absent from
        # the windowed catalog keep their existing master Prot -> coverage only
        # grows.
        if prot_labels_path:
            pp = Path(prot_labels_path)
            if not pp.exists():
                raise FileNotFoundError(f"prot_labels_path not found: {pp}")
            if "KID" not in self._catalog_df.columns:
                raise ValueError("master lacks a 'KID' column; cannot join prot_labels_path")
            cols = ["KID", prot_labels_col]
            if prot_labels_ci_col:
                cols.append(prot_labels_ci_col)
            wp = pd.read_parquet(pp, columns=cols)
            wp = wp[wp["KID"].notna() & wp[prot_labels_col].notna()].copy()
            if prot_labels_ci_col and prot_labels_max_ci is not None:
                wp = wp[wp[prot_labels_ci_col] < prot_labels_max_ci]
            wp_map = {int(k): float(v) for k, v in zip(wp["KID"], wp[prot_labels_col])}
            # Resolve the master column the "Prot" label reads from (aliases,
            # first present wins; else create the canonical name). log_Prot is
            # derived from this same column, so it updates in lock-step.
            aliases = _CATALOG_COLUMN_ALIASES.get("Prot", ("Prot",))
            prot_col = next((c for c in aliases if c in self._catalog_df.columns), aliases[0])
            if prot_col not in self._catalog_df.columns:
                self._catalog_df[prot_col] = np.nan
            kid_vals = self._catalog_df["KID"].to_numpy()
            newp = np.array([wp_map.get(int(k), np.nan) if pd.notna(k) else np.nan
                             for k in kid_vals])
            mask = np.isfinite(newp)
            n_before = int(self._catalog_df[prot_col].notna().sum())
            col_vals = self._catalog_df[prot_col].to_numpy(dtype="float64", copy=True)
            col_vals[mask] = newp[mask]
            self._catalog_df[prot_col] = col_vals
            n_after = int(self._catalog_df[prot_col].notna().sum())
            print(f"[dataset] prot supplement: {pp.name} ({prot_labels_col}, "
                  f"gated {prot_labels_ci_col}<{prot_labels_max_ci}) -> "
                  f"{int(mask.sum()):,} anchors set on '{prot_col}'; "
                  f"Prot coverage {n_before:,} -> {n_after:,}")

        # Bridge maps for caches not keyed by the anchor: {master_col ->
        # {native_id: anchor_id}}. Built once per crossmatch ID column.
        id_maps: dict[str, dict] = {}
        for master_col in set(_CACHE_ID_TO_MASTER_COL.values()):
            if master_col == anchor or master_col not in self._catalog_df.columns:
                continue
            s = self._catalog_df[master_col].dropna()
            s = s[~s.index.duplicated()]
            seen: dict = {}
            for nat, aid in zip(s.to_numpy().tolist(), s.index.to_numpy().tolist()):
                seen.setdefault(nat, aid)  # first native occurrence wins
            id_maps[master_col] = seen

        # Load modality caches (restricted to the active set).
        self._caches: dict[str, _ModalityCache] = {}
        for mod_name, prefix in active_prefixes.items():
            # Explicit per-modality cache path (deterministic) takes priority
            # over the prefix+timestamp _find_cache_dir heuristic.
            if cache_dirs and mod_name in cache_dirs:
                cache_dir = Path(cache_dirs[mod_name])
                if not (cache_dir / "ids.parquet").exists():
                    raise FileNotFoundError(
                        f"cache_dirs['{mod_name}'] = {cache_dir} has no ids.parquet")
            else:
                cache_dir = _find_cache_dir(self.cache_root, prefix)
            if cache_dir is None:
                continue
            id_col = _cache_id_col(cache_dir)
            master_col = _CACHE_ID_TO_MASTER_COL[id_col]
            if master_col == anchor:
                id_to_anchor = None  # cache IDs are anchor IDs already
            else:
                id_to_anchor = id_maps.get(master_col)
                if id_to_anchor is None:
                    print(f"  Skipping {mod_name} cache {cache_dir.name}: "
                          f"no {id_col}->{anchor} bridge in master crossmatch")
                    continue
            # Optional fallback subdir produced by build_inclination_features.
            # Naming convention: {fallback_root}/{mod_name}/ (e.g. apogee,
            # galah, kepler_lc, tess_lc).
            fb_dir = None
            if fallback_root is not None:
                cand = Path(fallback_root) / mod_name
                if (cand / "features.npy").exists():
                    fb_dir = cand
            cache = _ModalityCache(cache_dir, id_col,
                                   id_to_anchor=id_to_anchor,
                                   fallback_dir=fb_dir)
            self._caches[mod_name] = cache
            extra = "" if id_to_anchor is None else (
                f", via {id_col}->{anchor}, {cache.n_unmapped} unmapped")
            fb_extra = (f", +{len(cache._fallback_anchor_to_idx)} fallback"
                        if cache._fallback_anchor_to_idx else "")
            print(f"  Loaded {mod_name} cache: {cache_dir.name} "
                  f"({len(cache._anchor_to_idx)} anchors, dim={cache.dim}"
                  f"{extra}{fb_extra})")

        # Load literature data (KID-keyed; only meaningful when anchor == KID).
        self._literature_df = None
        self._literature_kids: Optional[set[int]] = None
        lit_path = Path(literature_path)
        if anchor == "KID" and lit_path.exists():
            lit_df = pd.read_parquet(lit_path)
            mm_kids = set(self._catalog_df[self._catalog_df["n_modalities"] >= 2].index)
            text_rich_kids = set(lit_df[lit_df["li_text_rich"] == True]["KID"].values)
            self._literature_kids = text_rich_kids & mm_kids
            self._literature_df = lit_df.set_index("KID")
        elif mode == "literature":
            raise NotImplementedError(
                "mode='literature' requires anchor='KID' (literature is KID-keyed)")

        # Build the star list for this mode.
        self._ids = self._build_id_list(mode, literature_subset)
        print(f"  MultimodalRecordDataset anchor={anchor} mode={mode}: "
              f"{len(self._ids)} stars, {len(self._caches)} modalities loaded")

        if aux_enabled:
            stats_path = (Path(aux_stats_path) if aux_stats_path
                           else _DEFAULT_AUX_STATS_PATH)
            self._aux = _AuxLoader(
                anchor_ids=np.asarray(self._ids, dtype=np.int64),
                master_path=master_path,
                stats_path=stats_path,
                kinematics_path=self._kinematics_path,
            )
            print(f"  aux loader enabled: {AUX_DIM}-d, "
                  f"{self._aux.n_with_kinematics:,}/{len(self._ids):,} "
                  f"({self._aux.n_with_kinematics / max(len(self._ids), 1):.1%}) "
                  f"with real kinematics; stats from {stats_path.name}")

    def _build_id_list(self, mode: str, literature_subset: str) -> list[int]:
        all_ids = set(self._catalog_df.index)
        # Fallback caches recover features for stars excluded from the
        # master `_min2` cut (GALAH-only southerns, APOGEE-only stars, etc.).
        # Their anchors are gaia_source_id-valid by construction but absent
        # from `self._catalog_df.index`. Union them into `all_ids` so the
        # aligned filter doesn't drop them at the intersection step.
        for cache in self._caches.values():
            if cache._fallback_anchor_to_idx:
                all_ids |= set(cache._fallback_anchor_to_idx.keys())

        if mode == "full":
            return sorted(all_ids)

        elif mode in ("aligned", "aligned_min1"):
            # Stars with features in >= 2 modalities (``aligned``) or >= 1
            # modality (``aligned_min1``, which additionally admits the
            # single-modality population). Vectorized: count, per anchor, how
            # many caches contain it (intersected with the crossmatch+fallback
            # union so foreign cache IDs do not inflate the count).
            min_modalities = 1 if mode == "aligned_min1" else 2
            cnt: Counter = Counter()
            for cache in self._caches.values():
                cnt.update(cache.anchor_ids & all_ids)
            return sorted(a for a, c in cnt.items() if c >= min_modalities)

        elif mode == "literature":
            if self._literature_kids is None:
                raise RuntimeError("Literature data not found")
            lit_kids = sorted(self._literature_kids)
            if literature_subset == "all":
                return lit_kids
            splits = self._get_literature_splits(lit_kids)
            return splits[literature_subset]

    def _get_literature_splits(self, lit_kids: list[int]) -> dict[str, list[int]]:
        """Load persisted literature splits, or raise if not yet computed."""
        splits_dir = self.cache_root.parent / "splits"
        train_path = splits_dir / "literature_train.txt"
        if train_path.exists():
            splits = {}
            for fold in ("train", "val", "test"):
                with open(splits_dir / f"literature_{fold}.txt") as f:
                    splits[fold] = [int(line.strip()) for line in f if line.strip()]
            return splits
        raise FileNotFoundError(f"Literature splits not found at {splits_dir}.")

    def __len__(self) -> int:
        return len(self._ids)

    def __getitem__(self, idx: int) -> dict:
        return self._build_record(self._ids[idx])

    def _build_record(self, anchor_id: int) -> dict:
        """Build a record dict for a single anchor ID."""
        # Modality latents
        modalities = {}
        modality_mask = []
        for mod_name in MODALITY_NAMES:
            cache = self._caches.get(mod_name)
            feat = cache.get(anchor_id) if cache is not None else None
            if feat is not None:
                modalities[mod_name] = torch.from_numpy(feat).float()
                modality_mask.append(True)
            else:
                modalities[mod_name] = None
                modality_mask.append(False)

        # Catalog labels (alias-aware column resolution)
        catalog = {}
        catalog_mask = []
        in_catalog = anchor_id in self._catalog_df.index
        row = self._catalog_df.loc[anchor_id] if in_catalog else None
        cols = row.index if in_catalog else []
        for label in CATALOG_LABELS:
            val = None
            if in_catalog:
                if label in _DERIVED_LABELS:
                    src_label, fn = _DERIVED_LABELS[label]
                    src_col = _resolve_catalog_col(cols, src_label)
                    raw = row.get(src_col) if src_col else None
                    if raw is not None and pd.notna(raw) and raw > 0:
                        val = fn(raw)
                else:
                    col = _resolve_catalog_col(cols, label)
                    val = row.get(col) if col else None
            if val is not None and pd.notna(val):
                catalog[label] = float(val)
                catalog_mask.append(True)
            else:
                catalog[label] = None
                catalog_mask.append(False)

        # Text (literature data — KID-anchored only)
        text = {"evidence_spans": [], "abstracts": [], "role_tags": []}
        if self._literature_df is not None and anchor_id in self._literature_df.index:
            lit_row = self._literature_df.loc[anchor_id]
            text["n_li_papers"] = int(lit_row.get("li_papers", 0))
            text["n_ads_papers"] = int(lit_row.get("ads_papers", 0))
            text["li_text_rich"] = bool(lit_row.get("li_text_rich", False))

        # Additional catalog fields useful for downstream
        extra_catalog = {}
        if in_catalog:
            for col in ["State", "kmag_abs", "variability_class",
                        "flag_Binary_Union", "has_prot", "has_text"]:
                val = row.get(col)
                if val is not None and not (isinstance(val, float) and np.isnan(val)):
                    extra_catalog[col] = val

        record = {
            "star_id": anchor_id,
            "modalities": modalities,
            "catalog": catalog,
            "text": text,
            "extra_catalog": extra_catalog,
            "modality_mask": torch.tensor(modality_mask, dtype=torch.bool),
            "catalog_mask": torch.tensor(catalog_mask, dtype=torch.bool),
        }
        if self._aux is not None:
            aux_vec = self._aux.get(anchor_id)
            # Aux is always present for any star in self._ids (anchor_ids the
            # loader was built on); a None return would indicate a bug.
            record["aux"] = (torch.from_numpy(aux_vec).float()
                              if aux_vec is not None
                              else torch.zeros(AUX_DIM, dtype=torch.float32))
        return record

    # ------------------------------------------------------------------
    # Convenience properties
    # ------------------------------------------------------------------

    @property
    def modality_dims(self) -> dict[str, int]:
        """Latent dimension per loaded modality."""
        return {name: cache.dim for name, cache in self._caches.items()}

    @property
    def ids(self) -> list[int]:
        return self._ids

    @property
    def kids(self) -> list[int]:  # alias of `ids` — ported-code compatibility
        return self._ids

    @property
    def n_literature(self) -> int:
        return len(self._literature_kids) if self._literature_kids else 0


def collate_records(batch: list[dict]) -> dict:
    """Collate function for MultimodalRecordDataset.

    Stacks each modality's present tensors (absent stars zero-filled and
    masked), plus the masks and min-max-normalized catalog values.
    """
    star_ids = [r["star_id"] for r in batch]
    modality_masks = torch.stack([r["modality_mask"] for r in batch])
    catalog_masks = torch.stack([r["catalog_mask"] for r in batch])

    modalities = {}
    for mod_name in MODALITY_NAMES:
        tensors = [r["modalities"][mod_name] for r in batch]
        dim = next((t.shape[0] for t in tensors if t is not None), None)
        if dim is not None:
            modalities[mod_name] = torch.stack([
                t if t is not None else torch.zeros(dim) for t in tensors
            ])
        else:
            modalities[mod_name] = None

    catalog_tensor = torch.full((len(batch), len(CATALOG_LABELS)), float("nan"))
    for i, r in enumerate(batch):
        for j, label in enumerate(CATALOG_LABELS):
            val = r["catalog"][label]
            if val is not None:
                catalog_tensor[i, j] = normalize_label(val, label)

    out = {
        "star_ids": star_ids,
        "modalities": modalities,
        "catalog": catalog_tensor,
        "catalog_labels": CATALOG_LABELS,
        "modality_mask": modality_masks,
        "catalog_mask": catalog_masks,
    }
    if "aux" in batch[0]:
        out["aux"] = torch.stack([r["aux"] for r in batch])
    return out


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    mode = sys.argv[1] if len(sys.argv) > 1 else "aligned"
    ds = MultimodalRecordDataset(mode=mode)
    print(f"\nDataset: {len(ds)} stars, modality dims: {ds.modality_dims}")

    rec = ds[0]
    print(f"\nSample record (star_id={rec['star_id']}):")
    print(f"  modality_mask: {rec['modality_mask']}")
    for mod_name in MODALITY_NAMES:
        t = rec["modalities"][mod_name]
        print(f"  {mod_name}: {'None' if t is None else f'shape={tuple(t.shape)}'}")
    present = [l for l, v in rec["catalog"].items() if v is not None]
    print(f"  catalog present: {present}")

    from torch.utils.data import DataLoader
    loader = DataLoader(ds, batch_size=4, collate_fn=collate_records)
    batch = next(iter(loader))
    print(f"\nBatch: {len(batch['star_ids'])} stars")
    for mod_name in MODALITY_NAMES:
        t = batch["modalities"][mod_name]
        print(f"  {mod_name}: {'None' if t is None else tuple(t.shape)}")
