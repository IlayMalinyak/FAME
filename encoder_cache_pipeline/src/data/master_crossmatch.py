"""
MasterCrossMatch: Kepler-anchored master table merging multimodal observations,
Berger catalog, Godoy-Rivera flags, activity proxies, rotation periods, and
literature flags.

Each row is a unique observation combination identified by physical survey IDs
(KID, gaia_source_id, TIC, lamost_obsid, apogee_id, galah_sobject_id).
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Callable, Iterator, Optional

import importlib.util

import numpy as np
import pandas as pd
from util.paths import FAME_DATA, REPO

# MultiDESA's fix for kepler_hdf5.csv, whose FITS-header block sits on a neighbouring star's row for ~53% of KIDs
_spec = importlib.util.spec_from_file_location(
    "multidesa_kepler_header", f"{REPO}/util/kepler_header.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
realign_kepler_header = _mod.realign_kepler_header
KEPLER_DR25_META = f"{FAME_DATA}/lightPred/tables/kepler_dr25_meta_data.csv"  # headers the hdf5 table lacks


# ---------------------------------------------------------------------------
# Default file paths (override via config or constructor arguments)
# ---------------------------------------------------------------------------
_DEFAULTS = dict(
    multimodal_path=f"{FAME_DATA}/multimodal/multimodal_df_min1.parquet",
    literature_path=f"{FAME_DATA}/multimodal/crossmatch_lietal/kepler_literature_per_kid.parquet",
    kepler_csv_path=f"{FAME_DATA}/kepler/tables/kepler_hdf5.csv",
    berger_path=f"{FAME_DATA}/lightPred/tables/berger_catalog_full.csv",
    godoy_rivera_path=f"{FAME_DATA}/lightPred/tables/GodoyRivera25_TableA1.csv",
    activity_path=f"{FAME_DATA}/logs/activity_proxies/proxies_full_dist.csv",
    koi_path=f"{FAME_DATA}/lightPred/tables/kois.csv",
    prot_paths={
        "lightpred": f"{FAME_DATA}/lightPred/tables/kepler_predictions_clean_seg_0_1_2_median.csv",
        "santos": f"{FAME_DATA}/lightPred/tables/santos_periods_19_21.csv",
        "mcq14": f"{FAME_DATA}/lightPred/tables/Table_1_Periodic.txt",
        "reinhold": f"{FAME_DATA}/lightPred/tables/reinhold2023.csv",
    },
)

# Physical IDs that together identify each observation row
PHYSICAL_IDS = ["KID", "gaia_source_id", "TIC", "lamost_obsid", "apogee_id", "galah_sobject_id"]

# Modality flag columns
MODALITY_FLAGS = ["has_kepler", "has_tess", "has_lamost", "has_apogee", "has_galah"]


# ---------------------------------------------------------------------------
# Rotation period helpers (adapted from MultiDESA/src/kepler.py)
# ---------------------------------------------------------------------------

def _load_prot_catalogs(prot_paths: dict[str, str]) -> list[pd.DataFrame]:
    """Load rotation period catalogs, harmonising column names."""
    frames = []
    for ref, path in prot_paths.items():
        df = pd.read_csv(path)
        if ref == "lightpred":
            df = df.rename(columns={"predicted period": "Prot"})
        if ref == "godoy_rivera":
            df = df.rename(columns={"KIC": "KID"})
        df["Prot_ref"] = ref
        if "KID" not in df.columns or "Prot" not in df.columns:
            warnings.warn(f"Prot catalog '{ref}' missing KID or Prot column, skipping.")
            continue
        frames.append(df[["KID", "Prot", "Prot_ref"]].dropna(subset=["KID", "Prot"]))
    return frames


def _consistency_merge_prot(
    prot_frames: list[pd.DataFrame],
    target_kids: pd.Series,
    tolerance: float = 0.2,
    min_sources: int = 2,
) -> pd.DataFrame:
    """
    Keep only Prot values where >= min_sources catalogs agree within tolerance.
    Returns DataFrame with columns [KID, Prot, Prot_ref, Prot_n_sources].
    """
    if not prot_frames:
        return pd.DataFrame(columns=["KID", "Prot", "Prot_ref", "Prot_n_sources"])

    combined = pd.concat(prot_frames, ignore_index=True)
    combined["KID"] = combined["KID"].astype(int)
    combined = combined[combined["KID"].isin(target_kids)]

    def _is_consistent(a, b):
        denom = max(min(abs(a), abs(b)), 1e-8)
        return abs(a - b) / denom <= tolerance

    consistent_entries = []
    for kid, rows in combined.groupby("KID"):
        records = rows.to_dict("records")
        found = None
        for i, rec in enumerate(records):
            subset = [rec]
            for j, other in enumerate(records):
                if i == j:
                    continue
                if _is_consistent(rec["Prot"], other["Prot"]):
                    subset.append(other)
            if len(subset) >= min_sources:
                found = subset
                break
        if found is None:
            continue
        prot_vals = [r["Prot"] for r in found]
        refs = sorted({r["Prot_ref"] for r in found})
        consistent_entries.append({
            "KID": kid,
            "Prot": float(np.mean(prot_vals)),
            "Prot_ref": ";".join(refs),
            "Prot_n_sources": len(found),
        })

    if not consistent_entries:
        warnings.warn("No consistent Prot measurements found.")
        return pd.DataFrame(columns=["KID", "Prot", "Prot_ref", "Prot_n_sources"])

    return pd.DataFrame(consistent_entries)


# ---------------------------------------------------------------------------
# Godoy-Rivera variability classification
# ---------------------------------------------------------------------------

def _load_godoy_rivera(path: str) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(path)
    df = df.rename(columns={"KIC": "KID"})

    # Build variability class mapping (classes with >50 members)
    counts = df["photometric_variability_class"].value_counts()
    high_count = counts[counts > 50]
    cls_map = {name: i for i, name in enumerate(high_count.index)}
    cls_map["OTHER"] = len(cls_map)

    def _assign(val):
        if pd.isna(val):
            return np.nan
        return cls_map.get(val, cls_map["OTHER"])

    df["variability_class"] = df["photometric_variability_class"].apply(_assign)
    reverse_map = {v: k for k, v in cls_map.items()}

    # Columns to keep for the master table. `photometric_variability_class`
    # is the raw GR string label (SOLAR_LIKE / DSCT|GDOR|SXPHE / ECL / RS /
    # LPV / S / RR / smaller residuals); kept as the source-of-truth for
    # downstream `gr_var_<...>` derived flags so the labels survive
    # re-coding if Godoy-Rivera publishes a new table.
    #
    # `BPmRP` / `BPmRP_0` / `sigma_BPmRP_0` are Gaia DR3 BP−RP color (raw +
    # extinction-corrected + uncertainty). Pulled from GR because the
    # master parquet has no other Gaia photometry — the KIC `GMAG` is
    # Sloan g, not Gaia G.
    keep_cols = [
        "KID",
        "photometric_variability_class", "variability_class",
        "BPmRP", "BPmRP_0", "sigma_BPmRP_0",
        "distance",
    ]
    # Binary / flag columns from Godoy-Rivera
    flag_cols = [c for c in df.columns if c.startswith("flag_") or c == "Delta_MGmag_0"]
    keep_cols.extend([c for c in flag_cols if c in df.columns])

    return df[keep_cols].copy(), reverse_map


# ---------------------------------------------------------------------------
# MasterCrossMatch
# ---------------------------------------------------------------------------

class MasterCrossMatch:
    """Kepler-anchored master cross-match table.

    Keeps all observation rows from the multimodal parquet (one row per unique
    observation combination), enriched with Berger catalog, Godoy-Rivera flags,
    activity proxies, consistent rotation periods, and literature flags.
    """

    def __init__(
        self,
        multimodal_path: Optional[str] = None,
        literature_path: Optional[str] = None,
        kepler_csv_path: Optional[str] = None,
        berger_path: Optional[str] = None,
        godoy_rivera_path: Optional[str] = None,
        activity_path: Optional[str] = None,
        koi_path: Optional[str] = None,
        prot_paths: Optional[dict[str, str]] = None,
        prot_tolerance: float = 0.2,
        prot_min_sources: int = 2,
    ):
        self._paths = {
            "multimodal": multimodal_path or _DEFAULTS["multimodal_path"],
            "literature": literature_path or _DEFAULTS["literature_path"],
            "kepler_csv": kepler_csv_path or _DEFAULTS["kepler_csv_path"],
            "berger": berger_path or _DEFAULTS["berger_path"],
            "godoy_rivera": godoy_rivera_path or _DEFAULTS["godoy_rivera_path"],
            "activity": activity_path or _DEFAULTS["activity_path"],
            "koi": koi_path or _DEFAULTS["koi_path"],
        }
        self._prot_paths = prot_paths or _DEFAULTS["prot_paths"]
        self._prot_tolerance = prot_tolerance
        self._prot_min_sources = prot_min_sources
        self._variability_class_map: dict = {}

        self.df = self._build()

    # ------------------------------------------------------------------
    # Build pipeline
    # ------------------------------------------------------------------

    def _build(self) -> pd.DataFrame:
        print("Building MasterCrossMatch...")

        # 1. Load multimodal parquet, filter to Kepler-anchored rows
        df = pd.read_parquet(self._paths["multimodal"])
        df = df[df["has_kepler"] == True].copy()
        df = df.drop(columns=["row_id"], errors="ignore")
        df["KID"] = df["KID"].astype(int)
        print(f"  Multimodal Kepler rows: {len(df)} ({df['KID'].nunique()} unique KIDs)")

        # 2. Merge Berger catalog (star-level properties)
        df = self._merge_berger(df)

        # 3. Merge Godoy-Rivera (variability class + binary flags)
        df = self._merge_godoy_rivera(df)

        # 4. Merge activity proxies
        df = self._merge_activity(df)

        # 5. Merge consistent rotation periods
        df = self._merge_prot(df)

        # 6. Merge Kepler metadata (magnitudes, coordinates not already present)
        df = self._merge_kepler_meta(df)

        # 7. Merge KOI planet candidates
        df = self._merge_koi(df)

        # 8. Add literature flags
        df = self._merge_literature(df)

        # 9. Add convenience flags
        df["has_text"] = df["lit_n_papers"].fillna(0).astype(int) > 0
        df["has_prot"] = df["Prot"].notna()
        df["n_modalities"] = sum(df[c].astype(int) for c in MODALITY_FLAGS)

        print(f"  Final master table: {len(df)} rows, {df['KID'].nunique()} unique KIDs, {len(df.columns)} columns")
        return df

    def _merge_berger(self, df: pd.DataFrame) -> pd.DataFrame:
        berger = pd.read_csv(self._paths["berger"])
        # Berger reports asymmetric errors: E_<param> (upper) and e_<param> (lower).
        # Pull both whenever they exist; the value column itself is dropped later
        # if it's already present in df (e.g. Teff/logg/FeH come from multimodal).
        berger_cols = [
            "KID",
            "Mstar", "E_Mstar", "e_Mstar",
            "Rstar", "E_Rstar", "e_Rstar",
            "Age", "E_Age", "e_Age",
            "Lstar", "E_Lstar", "e_Lstar",
            "Teff", "E_Teff", "e_Teff",
            "logg", "E_logg", "e_logg",
            "FeH", "E_FeH", "e_FeH",
            "rho", "E_rho", "e_rho",
            "Dist", "E_Dist", "e_Dist",
            "RUWE", "State", "Ncomp", "Avmag",
            "GOF", "TAMS", "Age flag", "plx", "e_plx",
        ]
        berger_cols = [c for c in berger_cols if c in berger.columns]
        berger = berger[berger_cols].copy()
        # Avoid duplicating columns already in multimodal
        existing = set(df.columns) - {"KID"}
        berger = berger.drop(columns=[c for c in berger.columns if c in existing and c != "KID"])
        n_before = len(df)
        df = df.merge(berger, on="KID", how="left")
        assert len(df) == n_before, "Berger merge changed row count"
        print(f"  Berger catalog merged ({len(berger_cols)} cols)")
        return df

    def _merge_godoy_rivera(self, df: pd.DataFrame) -> pd.DataFrame:
        gr, cls_map = _load_godoy_rivera(self._paths["godoy_rivera"])
        self._variability_class_map = cls_map
        existing = set(df.columns) - {"KID"}
        gr = gr.drop(columns=[c for c in gr.columns if c in existing and c != "KID"])
        n_before = len(df)
        df = df.merge(gr, on="KID", how="left")
        assert len(df) == n_before, "Godoy-Rivera merge changed row count"
        print(f"  Godoy-Rivera merged ({len(gr.columns)-1} cols)")
        return df

    def _merge_activity(self, df: pd.DataFrame) -> pd.DataFrame:
        act = pd.read_csv(self._paths["activity"])
        existing = set(df.columns) - {"KID"}
        act = act.drop(columns=[c for c in act.columns if c in existing and c != "KID"])
        n_before = len(df)
        df = df.merge(act, on="KID", how="left")
        assert len(df) == n_before, "Activity merge changed row count"
        print(f"  Activity proxies merged")
        return df

    def _merge_prot(self, df: pd.DataFrame) -> pd.DataFrame:
        prot_frames = _load_prot_catalogs(self._prot_paths)
        prot_df = _consistency_merge_prot(
            prot_frames,
            target_kids=df["KID"],
            tolerance=self._prot_tolerance,
            min_sources=self._prot_min_sources,
        )
        # If multimodal already has a 'prot' column, rename to avoid clash
        if "prot" in df.columns:
            df = df.rename(columns={"prot": "prot_multimodal"})
        n_before = len(df)
        df = df.merge(prot_df, on="KID", how="left")
        assert len(df) == n_before, "Prot merge changed row count"
        n_prot = df["Prot"].notna().sum()
        print(f"  Rotation periods merged ({n_prot} observations with Prot)")
        return df

    def _merge_kepler_meta(self, df: pd.DataFrame) -> pd.DataFrame:
        kepler = realign_kepler_header(pd.read_csv(self._paths["kepler_csv"], low_memory=False),
                                       pd.read_csv(KEPLER_DR25_META, low_memory=False))
        kepler_cols = [
            "KID", "KEPMAG", "KMAG", "GMAG", "RMAG", "IMAG", "ZMAG",
            "JMAG", "HMAG", "D51MAG", "RADIUS", "PARALLAX",
            "PMRA", "PMDEC", "PMTOTAL", "GLON", "GLAT",
            "EBMINUSV", "AV",
        ]
        kepler_cols = [c for c in kepler_cols if c in kepler.columns]
        kepler = kepler[kepler_cols].drop_duplicates(subset=["KID"])
        existing = set(df.columns) - {"KID"}
        kepler = kepler.drop(columns=[c for c in kepler.columns if c in existing and c != "KID"])
        if len(kepler.columns) <= 1:
            print("  Kepler metadata: no new columns to add")
            return df
        n_before = len(df)
        df = df.merge(kepler, on="KID", how="left")
        assert len(df) == n_before, "Kepler meta merge changed row count"
        # the multimodal parquet's kmag/kmag_abs were read from the misaligned header; redo them from the realigned KMAG
        df["kmag"] = df["KMAG"]
        df["kmag_abs"] = df["KMAG"] - 5 * np.log10(df["distance"]) + 5
        print(f"  Kepler metadata merged ({len(kepler.columns)-1} cols)")
        return df

    def _merge_koi(self, df: pd.DataFrame) -> pd.DataFrame:
        """Merge KOI planet candidate catalog, aggregated per KID."""
        koi = pd.read_csv(self._paths["koi"])
        koi["KID"] = koi["KID"].astype(int)

        # Disposition priority: CONFIRMED > CANDIDATE > FALSE POSITIVE
        disp_rank = {"CONFIRMED": 2, "CANDIDATE": 1, "FALSE POSITIVE": 0}
        koi["_disp_rank"] = koi["koi_disposition"].map(disp_rank).fillna(-1)

        # Per-KID aggregation
        agg = koi.groupby("KID").agg(
            koi_count=("kepoi_name", "size"),
            koi_confirmed=("_disp_rank", lambda x: (x == 2).sum()),
            koi_candidate=("_disp_rank", lambda x: (x == 1).sum()),
            koi_false_positive=("_disp_rank", lambda x: (x == 0).sum()),
            koi_disposition=("_disp_rank", "max"),
        ).reset_index()

        # Map best disposition back to string
        rank_to_disp = {2: "CONFIRMED", 1: "CANDIDATE", 0: "FALSE POSITIVE"}
        agg["koi_disposition"] = agg["koi_disposition"].map(rank_to_disp)

        # Get params of the best planet per star (highest disposition, then shortest period)
        koi_sorted = koi.sort_values(["KID", "_disp_rank", "planet_Prot"],
                                      ascending=[True, False, True])
        best = koi_sorted.drop_duplicates("KID", keep="first")
        planet_cols = ["KID", "kepoi_name", "kepler_name", "koi_score",
                       "planet_Prot", "koi_prad", "koi_teq", "koi_insol",
                       "koi_impact", "koi_duration", "koi_depth", "koi_model_snr"]
        planet_cols = [c for c in planet_cols if c in best.columns]
        best = best[planet_cols].rename(columns={
            "planet_Prot": "koi_period",
            "kepoi_name": "koi_name",
        })

        # Merge aggregated counts + best planet params
        per_kid = agg.merge(best, on="KID", how="left")

        n_before = len(df)
        df = df.merge(per_kid, on="KID", how="left")
        assert len(df) == n_before, "KOI merge changed row count"

        df["has_planet"] = df["koi_disposition"].isin(["CONFIRMED", "CANDIDATE"])
        df["has_confirmed_planet"] = df["koi_disposition"] == "CONFIRMED"

        n_koi = df.drop_duplicates("KID")["koi_count"].notna().sum()
        n_conf = df.drop_duplicates("KID")["has_confirmed_planet"].sum()
        print(f"  KOI catalog merged ({n_koi} KOI stars, {n_conf} with confirmed planets)")
        return df

    def _merge_literature(self, df: pd.DataFrame) -> pd.DataFrame:
        lit = pd.read_parquet(self._paths["literature"])
        lit = lit.rename(columns={
            "n_papers": "lit_n_papers",
            "in_multimodal": "lit_in_multimodal",
            "in_abstract": "lit_in_abstract",
            "in_title": "lit_in_title",
            "bibcodes": "lit_bibcodes",
        })
        lit["KID"] = lit["KID"].astype(int)
        n_before = len(df)
        df = df.merge(lit, on="KID", how="left")
        assert len(df) == n_before, "Literature merge changed row count"
        n_lit = (df["lit_n_papers"].fillna(0) > 0).sum()
        print(f"  Literature flags merged ({n_lit} observations with text)")
        return df

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_star(self, kid: int) -> pd.DataFrame:
        """Return all observation rows for a given KID."""
        return self.df[self.df["KID"] == kid]

    def iter_stars(
        self, filter_fn: Optional[Callable[[pd.DataFrame], bool]] = None
    ) -> Iterator[tuple[int, pd.DataFrame]]:
        """Iterate over stars, yielding (KID, DataFrame of observations).

        Args:
            filter_fn: Optional function that takes a star's DataFrame and
                returns True to include it.
        """
        for kid, group in self.df.groupby("KID"):
            if filter_fn is not None and not filter_fn(group):
                continue
            yield kid, group

    def summary_stats(self) -> dict:
        """Headline statistics for the master table."""
        df = self.df
        n_kids = df["KID"].nunique()
        stats = {
            "total_rows": len(df),
            "unique_kids": n_kids,
            "modality_coverage": {
                flag: int(df.drop_duplicates("KID")[flag].sum()) for flag in MODALITY_FLAGS
            },
            "multimodal_kids": int(
                df.drop_duplicates("KID").eval("n_modalities >= 2").sum()
            ),
            "kids_with_prot": int(
                df.drop_duplicates("KID")["has_prot"].sum()
            ),
            "kids_with_text": int(
                df.drop_duplicates("KID")["has_text"].sum()
            ),
            "catalog_coverage": {
                col: int(df.drop_duplicates("KID")[col].notna().sum())
                for col in ["teff", "logg", "feh", "Prot", "Mstar", "Age", "Rstar"]
                if col in df.columns
            },
        }
        return stats

    @property
    def variability_class_map(self) -> dict:
        return self._variability_class_map

    def save(self, path: str) -> None:
        """Save master table to parquet."""
        self.df.to_parquet(path, index=False)
        print(f"Saved master table to {path}")

    @classmethod
    def load(cls, path: str) -> "MasterCrossMatch":
        """Load a previously saved master table."""
        obj = cls.__new__(cls)
        obj.df = pd.read_parquet(path)
        obj._variability_class_map = {}
        obj._paths = {}
        obj._prot_paths = {}
        print(f"Loaded master table from {path} ({len(obj.df)} rows)")
        return obj


if __name__ == "__main__":
    master = MasterCrossMatch()
    stats = master.summary_stats()
    print("\n--- Summary Statistics ---")
    for k, v in stats.items():
        if isinstance(v, dict):
            print(f"  {k}:")
            for kk, vv in v.items():
                print(f"    {kk}: {vv}")
        else:
            print(f"  {k}: {v}")
