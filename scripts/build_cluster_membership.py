"""
Build cluster_membership.parquet — the open-cluster membership backbone for
the fine-tune cluster-equality constraint (see project_multimodal_alignment).

Two membership sources:
  1. Hunt & Reffert 2023 (J/A+A/673/A114), HDU 2 MEMBERS: ~1.29M GaiaDR3 IDs
     across 7,167 clusters/groups (filter Type='o' + Prob >= 0.7).
  2. ChronoFlow young rotators (`ages_chronoflow_cluster.parquet`): ~8.4k
     stars across ~22 clusters, with `chronoflow_membership_prob`. Adds the
     youngest extremes (Taurus, ScoCen, APer) that Hunt's top tier doesn't
     emphasize.

Cluster IDs are kept SOURCE-PREFIXED ("hunt2023:NGC_2516" vs "chronoflow:Pleiades")
in Phase 1 — Hunt and chronoflow may use different names for the same physical
cluster (Melotte_22 vs Pleiades), which would split the constraint. The
gaia_source_id overlap between sources is reported; if it's large, we'll add a
canonical-name reconciliation in Phase 2.

Output schema (`multimodal_alignment/labeled_datasets/cluster_membership.parquet`):
  gaia_source_id   Int64
  cluster_id       str         (source-prefixed, e.g. "hunt2023:NGC_2516")
  cluster_id_int   Int32       (factorized; -1 reserved for unaffiliated)
  p_member         float32
  source_catalog   str         ("hunt2023" | "chronoflow")

Run:
  python3 scripts/build_cluster_membership.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.table import Table

ROOT = Path("/home/ilay.kamai/work/MultiDESA/multimodal_alignment/labeled_datasets")
HUNT_FITS = ROOT / "raw_catalogs" / "ages" / "hunt_reffert_2023.fits"
CHRONOFLOW_PARQUET = ROOT / "crossmatched_intermediate" / "ages_chronoflow_cluster.parquet"
OUT_PATH = ROOT / "cluster_membership.parquet"
MASTER_PATH = "/home/ilay.kamai/work/multimodal/multimodal_df_min2.parquet"
AGES_PATH = ROOT / "ages_dataset.parquet"

PROB_MIN = 0.7
OC_TYPE = "o"  # 'o'=open, 'm'=moving group, 'g'=globular


# ----------------------------------------------------------- name canonicalization
# Hunt+2023 and ChronoFlow use different names for the same physical cluster
# (e.g. "Melotte_22" vs "Pleiades", "NGC_2632" vs "Praesepe", "NGC_2168" vs "M35").
# Without reconciliation the constraint sees the same cluster as two separate IDs.
#
# Strategy:
# 1. Normalize both names (lower, strip separators).
# 2. Apply a hand-curated alias table for the famous-name vs NGC/Melotte/IC pairs
#    that don't share a common substring. Built from the chronoflow cluster list
#    (30 names) cross-referenced against Hunt's "Melotte_xx" / "NGC_xxxx" naming.
# Anything not in the alias table falls through to the normalized name.

# alias: arbitrary alternate spelling -> chosen canonical key
# We use the chronoflow / familiar name as the canonical when both exist.
_CLUSTER_ALIASES: dict[str, str] = {
    # Messier <-> NGC
    "ngc2632":   "praesepe",
    "m44":       "praesepe",
    "ngc2682":   "m67",
    "ngc2168":   "m35",
    "ngc2323":   "m50",
    "ngc2099":   "m37",
    "ngc1039":   "m34",
    "ngc869":    "hper",     # h Persei
    "ngc884":    "chiper",   # chi Persei (distinct from h Per)
    # Melotte aliases for the famous nearby clusters
    "melotte22": "pleiades", # M45
    "melotte25": "hyades",
    "melotte20": "aper",     # alpha Persei
    "mel22":     "pleiades",
    "mel25":     "hyades",
    "mel20":     "aper",
    # Common chronoflow stylings that Hunt writes with underscore stripped
    # — the normalize() step strips underscores so these are direct equivalents.
}


def normalize_name(name: str) -> str:
    """Lowercase, strip separators (underscore/space/dash). 'NGC_2516' -> 'ngc2516'."""
    return (name.lower()
                .replace("_", "")
                .replace(" ", "")
                .replace("-", "")
                .strip())


def canonical_cluster_id(name: str) -> str:
    """Map either-source cluster name to a single canonical id."""
    norm = normalize_name(name)
    return _CLUSTER_ALIASES.get(norm, norm)


def _print_header(s: str) -> None:
    print(f"\n=== {s} ===")


def load_open_cluster_names(fits_path: Path) -> set[str]:
    """Return the set of Hunt cluster Names with Type == 'o' (open clusters)."""
    with fits.open(fits_path, memmap=True) as hdul:
        clusters = Table.read(hdul[1]).to_pandas()
    # Type comes through to_pandas as a bytes-like or str column.
    if clusters["Type"].dtype == object:
        types = clusters["Type"].astype(str).str.strip()
    else:
        types = clusters["Type"].astype(str)
    open_clusters = clusters.loc[types == OC_TYPE, "Name"].astype(str).str.strip()
    print(f"  cluster catalog: {len(clusters):,} entries total")
    print(f"  type breakdown: {types.value_counts().to_dict()}")
    print(f"  open clusters (Type='{OC_TYPE}'): {len(open_clusters):,}")
    return set(open_clusters.tolist())


def load_members(fits_path: Path) -> pd.DataFrame:
    """Return raw MEMBERS table as a DataFrame with str cluster names."""
    with fits.open(fits_path, memmap=True) as hdul:
        members = Table.read(hdul[2]).to_pandas()
    members["Name"] = members["Name"].astype(str).str.strip()
    members["GaiaDR3"] = pd.to_numeric(members["GaiaDR3"], errors="coerce")
    print(f"  members table: {len(members):,} rows")
    return members


def build_hunt2023(fits_path: Path) -> pd.DataFrame:
    """Hunt+2023 Type='o' members at Prob >= PROB_MIN, deduped by (gaia, cluster)."""
    _print_header("loading Hunt+Reffert 2023 FITS")
    open_cluster_names = load_open_cluster_names(fits_path)
    members = load_members(fits_path)

    _print_header("filtering Hunt+2023")
    n0 = len(members)
    members = members[members["Name"].isin(open_cluster_names)]
    print(f"  after Type='o' filter:   {len(members):,} / {n0:,} "
          f"({100 * len(members) / n0:.1f}%)")
    n1 = len(members)
    members = members[members["Prob"] >= PROB_MIN]
    print(f"  after Prob>={PROB_MIN}:        {len(members):,} / {n1:,} "
          f"({100 * len(members) / n1:.1f}%)")
    n2 = len(members)
    members = members.dropna(subset=["GaiaDR3"])
    members["GaiaDR3"] = members["GaiaDR3"].astype("int64")
    print(f"  after GaiaDR3 not-null:  {len(members):,} / {n2:,}")
    n3 = len(members)
    members = (members
               .sort_values("Prob", ascending=False)
               .drop_duplicates(subset=["GaiaDR3", "Name"], keep="first"))
    print(f"  after (gaia, cluster) dedupe: {len(members):,} / {n3:,}")

    out = pd.DataFrame({
        "gaia_source_id":  members["GaiaDR3"].astype("Int64").values,
        "cluster_id":      members["Name"].astype(str).map(canonical_cluster_id).values,
        "cluster_id_raw":  members["Name"].astype(str).values,
        "p_member":        members["Prob"].astype(np.float32).values,
        "source_catalog":  np.full(len(members), "hunt2023", dtype=object),
    })
    return out.reset_index(drop=True)


def build_chronoflow(parquet_path: Path) -> pd.DataFrame:
    """ChronoFlow young-rotator members. Already crossmatched to GaiaDR3."""
    _print_header(f"loading ChronoFlow ({parquet_path.name})")
    if not parquet_path.exists():
        print(f"  (missing; skipping)")
        return pd.DataFrame(columns=["gaia_source_id", "cluster_id",
                                     "p_member", "source_catalog"])
    df = pd.read_parquet(parquet_path)
    print(f"  raw rows: {len(df):,}")

    df = df.dropna(subset=["gaia_source_id", "chronoflow_cluster_name"])
    df["gaia_source_id"] = pd.to_numeric(df["gaia_source_id"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["gaia_source_id"])
    df["p_member"] = pd.to_numeric(df["chronoflow_membership_prob"], errors="coerce").fillna(0.0)
    n0 = len(df)
    df = df[df["p_member"] >= PROB_MIN]
    print(f"  after Prob>={PROB_MIN}:        {len(df):,} / {n0:,}")
    n1 = len(df)
    df = (df
          .sort_values("p_member", ascending=False)
          .drop_duplicates(subset=["gaia_source_id", "chronoflow_cluster_name"], keep="first"))
    print(f"  after (gaia, cluster) dedupe: {len(df):,} / {n1:,}")
    print(f"  unique clusters: {df['chronoflow_cluster_name'].nunique():,}")
    print(f"  top 10 clusters by member count:")
    for name, n in df.groupby("chronoflow_cluster_name").size().sort_values(ascending=False).head(10).items():
        print(f"    {name:<30s} {int(n):>6}")

    out = pd.DataFrame({
        "gaia_source_id":  df["gaia_source_id"].astype("Int64").values,
        "cluster_id":      df["chronoflow_cluster_name"].astype(str).map(canonical_cluster_id).values,
        "cluster_id_raw":  df["chronoflow_cluster_name"].astype(str).values,
        "p_member":        df["p_member"].astype(np.float32).values,
        "source_catalog":  np.full(len(df), "chronoflow", dtype=object),
    })
    return out.reset_index(drop=True)


def merge_sources(hunt: pd.DataFrame, chrono: pd.DataFrame) -> pd.DataFrame:
    _print_header("merging Hunt+2023 + ChronoFlow (canonical cluster_ids)")
    print(f"  Hunt+2023:   {len(hunt):,} rows / {hunt['cluster_id'].nunique():,} canonical clusters")
    print(f"  ChronoFlow:  {len(chrono):,} rows / {chrono['cluster_id'].nunique():,} canonical clusters")

    # Verify the alias table actually merged the famous clusters.
    chrono_ids = set(chrono["cluster_id"])
    hunt_ids = set(hunt["cluster_id"])
    bridged = chrono_ids & hunt_ids
    chrono_only = chrono_ids - hunt_ids
    print(f"  cluster_ids in BOTH sources after canonicalization: {len(bridged):,}")
    print(f"  cluster_ids in chronoflow only: {len(chrono_only):,}")
    if chrono_only:
        print(f"    -> {sorted(chrono_only)}")

    hunt_gaia = set(hunt["gaia_source_id"])
    chrono_gaia = set(chrono["gaia_source_id"])
    overlap = hunt_gaia & chrono_gaia
    print(f"  gaia_source_id overlap (same star in both sources): {len(overlap):,}")
    if overlap:
        sample_ids = list(overlap)[:5]
        h = hunt.set_index("gaia_source_id").loc[sample_ids]
        c = chrono.set_index("gaia_source_id").loc[sample_ids]
        print(f"  example name pairs (canonical id should match):")
        for gid in sample_ids:
            print(f"    {int(gid):>20}  Hunt raw: {h.loc[gid, 'cluster_id_raw']:<20s} -> {h.loc[gid, 'cluster_id']:<15s}"
                  f"  Chrono raw: {c.loc[gid, 'cluster_id_raw']:<15s} -> {c.loc[gid, 'cluster_id']}")

    combined = pd.concat([hunt, chrono], ignore_index=True)
    n0 = len(combined)
    # If a star appears in BOTH sources, keep the row with higher p_member.
    combined = (combined
                .sort_values("p_member", ascending=False)
                .drop_duplicates(subset=["gaia_source_id"], keep="first"))
    print(f"  after cross-source dedupe (gaia): {len(combined):,} / {n0:,}")

    _print_header("assigning integer cluster IDs")
    cluster_id_int, cluster_id_labels = pd.factorize(combined["cluster_id"], sort=True)
    print(f"  unique clusters with members: {len(cluster_id_labels):,}")
    combined = combined.copy()
    combined["cluster_id_int"] = cluster_id_int.astype(np.int32)
    return combined[["gaia_source_id", "cluster_id", "cluster_id_int",
                     "p_member", "source_catalog"]].reset_index(drop=True)


def report_per_cluster_histogram(df: pd.DataFrame, label: str) -> None:
    counts = df.groupby("cluster_id").size().sort_values(ascending=False)
    print(f"  {label}: {len(counts):,} clusters, "
          f"{counts.sum():,} member rows")
    if len(counts) == 0:
        return
    pcts = [50, 75, 90, 95, 99]
    print(f"  per-cluster member counts (n_clusters at each threshold):")
    for thr in [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]:
        n_above = int((counts >= thr).sum())
        print(f"    >= {thr:>4} members: {n_above:>5} clusters")
    qs = np.percentile(counts.values, pcts)
    print(f"  count percentiles: " +
          ", ".join(f"p{p}={int(q)}" for p, q in zip(pcts, qs)))
    print(f"  top 10 clusters by member count:")
    for name, n in counts.head(10).items():
        print(f"    {name:<30s} {int(n):>6}")


def report_master_crossmatch(df: pd.DataFrame, master_path: str) -> pd.DataFrame:
    _print_header(f"crossmatching to alignment master ({master_path})")
    master_ids = pd.read_parquet(master_path, columns=["gaia_source_id"])
    master_ids["gaia_source_id"] = pd.to_numeric(
        master_ids["gaia_source_id"], errors="coerce").astype("Int64")
    master_ids = master_ids.dropna(subset=["gaia_source_id"])
    n_master = len(master_ids)
    print(f"  master rows: {n_master:,}")
    in_master = df[df["gaia_source_id"].isin(set(master_ids["gaia_source_id"]))]
    print(f"  cluster members in master:    {len(in_master):,} "
          f"({100 * len(in_master) / max(len(df), 1):.1f}% of cluster table)")
    print(f"  master stars with cluster_id: {len(in_master):,} "
          f"({100 * len(in_master) / n_master:.2f}% of master)")
    report_per_cluster_histogram(in_master, "in-master subset")
    return in_master


def report_ages_intersection(df_in_master: pd.DataFrame, ages_path: Path) -> None:
    if not ages_path.exists():
        print(f"  (ages_dataset.parquet not found at {ages_path}; skipping anchor check)")
        return
    _print_header("anchor coverage (members with a catalog age in ages_dataset)")
    ages = pd.read_parquet(ages_path, columns=["gaia_source_id", "age_consensus"])
    ages["gaia_source_id"] = pd.to_numeric(
        ages["gaia_source_id"], errors="coerce").astype("Int64")
    ages = ages.dropna(subset=["gaia_source_id"])
    age_labeled = set(ages.loc[ages["age_consensus"].notna(), "gaia_source_id"])
    print(f"  ages_dataset stars with age_consensus: {len(age_labeled):,}")

    has_age = df_in_master["gaia_source_id"].isin(age_labeled)
    print(f"  cluster members WITH catalog age:    {int(has_age.sum()):,}")
    print(f"  cluster members WITHOUT catalog age: {int((~has_age).sum()):,}")

    # Per-cluster anchor count: how many clusters have >= 1 labeled anchor?
    anchored_per_cluster = (df_in_master.assign(has_age=has_age)
                            .groupby("cluster_id")["has_age"].sum())
    n_clusters = len(anchored_per_cluster)
    print(f"  clusters with >=1 anchor:  {int((anchored_per_cluster >= 1).sum()):,} / {n_clusters:,}")
    print(f"  clusters with >=4 anchors: {int((anchored_per_cluster >= 4).sum()):,} / {n_clusters:,}")
    print(f"  clusters with 0 anchors:   {int((anchored_per_cluster == 0).sum()):,} / {n_clusters:,}")


def main() -> None:
    if not HUNT_FITS.exists():
        raise FileNotFoundError(f"missing: {HUNT_FITS}")

    hunt = build_hunt2023(HUNT_FITS)
    chrono = build_chronoflow(CHRONOFLOW_PARQUET)
    df = merge_sources(hunt, chrono)

    _print_header("global member statistics")
    report_per_cluster_histogram(df, "full cluster table")
    print()
    print(f"  per-source breakdown:")
    print(df.groupby("source_catalog").agg(
        n_members=("gaia_source_id", "count"),
        n_clusters=("cluster_id", "nunique"),
    ))

    in_master = report_master_crossmatch(df, MASTER_PATH)
    _print_header("in-master per-source breakdown")
    print(in_master.groupby("source_catalog").agg(
        n_members=("gaia_source_id", "count"),
        n_clusters=("cluster_id", "nunique"),
    ))
    report_ages_intersection(in_master, AGES_PATH)

    _print_header(f"writing -> {OUT_PATH}")
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PATH, index=False)
    print(f"  wrote {len(df):,} rows, {df['cluster_id'].nunique():,} clusters")
    print(f"  schema: {dict(df.dtypes)}")


if __name__ == "__main__":
    main()
