"""Build the Kepler-label record table for the full-coverage concept eval.

The age / binarity / inclination eval labels are Kepler-derived, but most of
those stars are single-survey (Kepler is their only survey among the 5 counted)
and were dropped from ``multimodal_df_min2.parquet`` at master-build time.
Their encoder features still exist — the Kepler cache covers ~95% of the
age/binarity labels and the Gaia cache covers ~all — so they CAN be pushed
through a trained alignment model as a Kepler+Gaia (K=2) forward pass.

This builds a minimal "master" over the union of all labelled stars so the
alignment ``MultimodalRecordDataset`` can pull their Kepler+Gaia features and
the concept-recovery check can probe them (its ``--full-coverage`` mode).

The table carries only the two columns the dataset needs as ID bridges:
``gaia_source_id`` (anchor) and ``KID`` (Kepler-cache bridge). No catalog
columns — ``MultimodalRecordDataset`` resolves absent catalog labels to NaN,
and the concept labels are joined separately from the label parquets. Built
once; cheap (three small parquets in, ~25k rows out).
"""
from __future__ import annotations

from pathlib import Path

LABEL_DIR = Path(
    "/home/ilay.kamai/work/MultiDESA/multimodal_alignment/labels")
KEPLER_LABEL_MASTER_PATH = (
    "/home/ilay.kamai/work/multimodal/multimodal_df_kepler_labels.parquet")


def build_kepler_label_master(out_path: str = KEPLER_LABEL_MASTER_PATH) -> str:
    """Write the Kepler-label record table; return its path."""
    import pandas as pd

    frames = []
    # age + binarity carry both the Gaia anchor and the KID (Kepler bridge).
    for fname in ("age_labels.parquet", "binarity_labels.parquet"):
        d = pd.read_parquet(LABEL_DIR / fname, columns=["gaia_source_id", "KID"])
        frames.append(d)
    # inclination is keyed by the Gaia source id only (dr3_source_id) — no KID.
    inc = pd.read_parquet(LABEL_DIR / "inclination_labels.parquet",
                          columns=["dr3_source_id"])
    inc = inc.rename(columns={"dr3_source_id": "gaia_source_id"})
    inc["KID"] = pd.NA
    frames.append(inc)

    df = pd.concat(frames, ignore_index=True)
    df = df[df["gaia_source_id"].notna()].copy()
    df["gaia_source_id"] = df["gaia_source_id"].astype("int64")
    df["KID"] = df["KID"].astype("Int64")

    # One row per star; prefer a row that carries a real KID (NA sorts last).
    df = (df.sort_values("KID", na_position="last")
            .drop_duplicates("gaia_source_id", keep="first")
            .reset_index(drop=True))

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    n_kid = int(df["KID"].notna().sum())
    print(f"[kepler_label_master] {len(df):,} labelled stars "
          f"({n_kid:,} with KID, {len(df) - n_kid:,} Gaia-only) -> {out_path}")
    return out_path
