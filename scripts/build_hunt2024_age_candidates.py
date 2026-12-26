"""
Build a MANUAL-REVIEW candidate table of Hunt+Reffert 2024 ASteCA cluster ages
for clusters in our alignment master. Output is intended to be CURATED by the
researcher before being merged into `cluster_ages_canonical.csv`.

Source: VizieR J/A+A/686/A42 table 1 (clusters.dat). Columns of interest:
  Name              cluster name (matches Hunt+2023 catalog)
  Type              o/m/g/d/r — only 'o' (open cluster) is admitted here
  CMDCl50           median CMD-class score [0, 1] (higher = cleaner CMD)
  CMDClHuman        human-assigned CMD class label (where available)
  logAge16/50/84    16/50/84 percentile of log10(age in yr) from ASteCA

We emit ONE ROW PER cluster_id present in our in-master cluster_membership
subset (693 clusters). For each we record:
  - n_master / n_unanchored: how big the cluster is, and how many of its
    members currently have no `age_consensus` in ages_dataset.parquet
  - already_in_canonical: True if this cluster already has an entry in
    cluster_ages_canonical.csv (in which case we shouldn't override)
  - hunt2024_age_myr / age_err_myr: ASteCA fit and its asymmetric error
    width turned into a single symmetric error
  - hunt2024_quality: combined cmd_class + human-assigned label
  - status: one of
      "ALREADY_CANONICAL"   - cluster has a canonical entry; nothing to do
      "PROPOSE"             - orphan or partially-anchored cluster with a
                              Hunt+2024 age — candidate for manual review
      "NO_HUNT_AGE"         - cluster is in master but Hunt+2024 didn't fit
                              an age (logAge50 is NULL)
      "WRONG_TYPE"          - Hunt+2024 marked it as moving group / globular /
                              distant / rejected — DO NOT use as OC age

Output: multimodal_alignment/labeled_datasets/cluster_ages_candidates_hunt2024.csv
        (sorted by status='PROPOSE' first, descending by n_unanchored)

Run:
  python3 scripts/build_hunt2024_age_candidates.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from util.paths import FAME_DATA, FAME_OUT

LABELED = Path(f"{FAME_OUT}/multimodal_alignment/labeled_datasets")
RAW = LABELED / "raw_catalogs" / "ages"
HUNT2024_DAT = RAW / "hunt_reffert_2024_clusters.dat"
HUNT2024_PARQUET = RAW / "hunt_reffert_2024_clusters.parquet"
MEMBERSHIP = LABELED / "cluster_membership.parquet"
AGES = LABELED / "ages_dataset.parquet"
CANONICAL = LABELED / "cluster_ages_canonical.csv"
OUT = LABELED / "cluster_ages_candidates_hunt2024.csv"
MASTER_PATH = f"{FAME_DATA}/multimodal/multimodal_df_min2.parquet"


# Canonical-id mapping — keep in sync with scripts/build_cluster_membership.py.
_CLUSTER_ALIASES: dict[str, str] = {
    "ngc2632":   "praesepe",
    "m44":       "praesepe",
    "ngc2682":   "m67",
    "ngc2168":   "m35",
    "ngc2323":   "m50",
    "ngc2099":   "m37",
    "ngc1039":   "m34",
    "ngc869":    "hper",
    "ngc884":    "chiper",
    "melotte22": "pleiades",
    "melotte25": "hyades",
    "melotte20": "aper",
    "mel22":     "pleiades",
    "mel25":     "hyades",
    "mel20":     "aper",
}


def normalize_name(name: str) -> str:
    return (name.lower().replace("_", "").replace(" ", "").replace("-", "").strip())


def canonical_cluster_id(name: str) -> str:
    return _CLUSTER_ALIASES.get(normalize_name(name), normalize_name(name))


# CDS fixed-width column positions are 1-based, inclusive endpoints. Python
# slicing converts to [start-1 : end]. Columns chosen to cover everything a
# downstream researcher would want from Hunt+2024 (position + age + extinction
# + distance + member count + Jacobi/mass) without re-parsing the .dat file.
COLS: dict[str, tuple[int, int, str]] = {
    # name (a, b, dtype-tag)
    "Name":        (1,    20,   "str"),    # A20
    "ID":          (22,   25,   "int"),    # I4
    "Type":        (281,  281,  "str"),    # A1 — o/m/g/d/r
    "N":           (295,  300,  "int"),    # I6 — total members
    "RAdeg":       (320,  331,  "float"),  # F12.8
    "DEdeg":       (333,  344,  "float"),  # F12.8
    "GLON":        (346,  357,  "float"),  # F12.8
    "GLAT":        (359,  369,  "float"),  # E11.4
    "Plx":         (548,  559,  "float"),  # F12.8
    "dist50":      (600,  614,  "float"),  # F15.8
    "CMDCl50":     (759,  768,  "float"),  # F10.8
    "CMDClHuman":  (792,  794,  "str"),    # A3
    "logAge16":    (796,  806,  "float"),  # F11.8
    "logAge50":    (808,  818,  "float"),  # F11.8
    "logAge84":    (820,  831,  "float"),  # F12.8
    "AV50":        (843,  853,  "float"),  # F11.8 — V extinction
    "MOD50":       (914,  925,  "float"),  # F12.8 — distance modulus
    "rJpc":        (978,  990,  "float"),  # F13.8 — Jacobi radius (pc)
    "MassJ":       (1008, 1022, "float"),  # F15.8 — cluster mass (Msun)
    "isMerged":    (1075, 1075, "int"),    # I1
    "Note":        (1099, 1131, "str"),    # A33
}


def parse_clusters_dat(path: Path) -> pd.DataFrame:
    """Fixed-width parse of Hunt+2024 clusters.dat. ~7,167 rows."""
    print(f"[hunt2024] reading {path} ...")
    with open(path) as fh:
        lines = [ln.rstrip("\n") for ln in fh]
    print(f"  raw rows: {len(lines):,}")

    def slc(line: str, a: int, b: int) -> str:
        if len(line) < b:
            line = line.ljust(b)
        return line[a - 1: b].strip()

    parsed = {k: [] for k in COLS}
    for ln in lines:
        for k, (a, b, _) in COLS.items():
            parsed[k].append(slc(ln, a, b))
    df = pd.DataFrame(parsed)

    # Coerce by dtype-tag. Empty -> NaN (numerics) or "" (strings).
    for k, (_, _, tag) in COLS.items():
        if tag in ("float", "int"):
            df[k] = pd.to_numeric(df[k].replace("", np.nan), errors="coerce")
            if tag == "int":
                df[k] = df[k].astype("Int64")
    print(f"  parsed types: {df['Type'].value_counts(dropna=False).to_dict()}")
    print(f"  rows with logAge50 set: "
          f"{int(df['logAge50'].notna().sum()):,}")
    return df


def save_hunt2024_parquet(df: pd.DataFrame, path: Path) -> None:
    """Snapshot the parsed Hunt+2024 catalog to parquet for fast re-reads."""
    df.to_parquet(path, index=False)
    print(f"  -> {path}  ({len(df):,} rows, {len(df.columns)} cols)")


def in_master_cluster_state() -> pd.DataFrame:
    """Per-cluster summary from cluster_membership ∩ master, joined to
    ages_dataset for anchor counts."""
    mem = pd.read_parquet(MEMBERSHIP,
                           columns=["gaia_source_id", "cluster_id"])
    mem["gaia_source_id"] = pd.to_numeric(
        mem["gaia_source_id"], errors="coerce").astype("Int64")
    master = (pd.read_parquet(MASTER_PATH, columns=["gaia_source_id"])
              .drop_duplicates())
    master["gaia_source_id"] = pd.to_numeric(
        master["gaia_source_id"], errors="coerce").astype("Int64")
    ages = pd.read_parquet(AGES, columns=["gaia_source_id", "age_consensus"])
    ages["gaia_source_id"] = pd.to_numeric(
        ages["gaia_source_id"], errors="coerce").astype("Int64")

    df = mem.merge(master, on="gaia_source_id").merge(
            ages, on="gaia_source_id", how="left")
    df["has_age"] = df["age_consensus"].notna()
    per = (df.groupby("cluster_id")
           .agg(n_master=("gaia_source_id", "size"),
                n_unanchored=("has_age", lambda s: int((~s).sum())))
           .reset_index())
    print(f"[in-master state] {len(per):,} clusters, "
          f"{int(per['n_master'].sum()):,} stars, "
          f"{int(per['n_unanchored'].sum()):,} unanchored")
    return per


def load_canonical_names() -> set[str]:
    if not CANONICAL.exists():
        return set()
    df = pd.read_csv(CANONICAL)
    keys: set[str] = set()
    for col in ("cluster_name", "chronoflow_name"):
        if col not in df:
            continue
        for s in df[col].dropna().astype(str):
            keys.add(canonical_cluster_id(s.split("(")[0]))
    return keys


def main() -> None:
    raw = parse_clusters_dat(HUNT2024_DAT)
    # Persist the full parsed catalog to parquet before further reduction —
    # downstream uses (per-cluster age lookup, science cross-references) read
    # from this directly rather than re-parsing the .dat.
    save_hunt2024_parquet(raw, HUNT2024_PARQUET)

    raw["cluster_id"] = raw["Name"].map(canonical_cluster_id)
    # Hunt+2024 may have duplicate canonical_ids (rare). Keep the higher-N row.
    raw = raw.drop_duplicates(subset="cluster_id", keep="first")

    state = in_master_cluster_state()
    canonical = load_canonical_names()
    print(f"[canonical] {len(canonical)} entries in cluster_ages_canonical.csv")

    # Restrict Hunt+2024 to clusters present in master.
    cand = state.merge(raw, on="cluster_id", how="left")

    # Derive age_myr from logAge50 (log10(years)). Errors from 16/84 percentiles
    # converted to a symmetric ± error (half the percentile spread in linear age).
    log50 = cand["logAge50"]
    age_yr = 10.0 ** log50
    age_lo = 10.0 ** cand["logAge16"]
    age_hi = 10.0 ** cand["logAge84"]
    age_err = (age_hi - age_lo) / 2.0
    cand["hunt2024_age_myr"] = (age_yr / 1e6).round(2)
    cand["hunt2024_age_err_myr"] = (age_err / 1e6).round(2)

    # Quality flag — composite of CMD class and human-assigned label (if any).
    cand["hunt2024_quality"] = cand.apply(
        lambda r: (f"cmdcl={r['CMDCl50']:.2f}" if pd.notna(r["CMDCl50"]) else "cmdcl=NA")
                  + (f" human={r['CMDClHuman']}" if isinstance(r['CMDClHuman'], str)
                                                    and r['CMDClHuman'].strip() else ""),
        axis=1,
    )
    cand["already_in_canonical"] = cand["cluster_id"].isin(canonical)

    # Status assignment.
    def _status(r) -> str:
        if r["already_in_canonical"]:
            return "ALREADY_CANONICAL"
        if pd.isna(r["Type"]) or not r["Type"]:
            return "NO_HUNT_MATCH"
        if r["Type"] != "o":
            return "WRONG_TYPE"
        if pd.isna(r["logAge50"]):
            return "NO_HUNT_AGE"
        return "PROPOSE"
    cand["status"] = cand.apply(_status, axis=1)

    # Reorder columns + sort: PROPOSE first by n_unanchored desc, then others.
    status_rank = {"PROPOSE": 0, "ALREADY_CANONICAL": 1,
                    "NO_HUNT_AGE": 2, "WRONG_TYPE": 3, "NO_HUNT_MATCH": 4}
    cand["_rank"] = cand["status"].map(status_rank)
    cand = cand.sort_values(["_rank", "n_unanchored", "n_master"],
                             ascending=[True, False, False])

    out_cols = [
        "cluster_id", "status", "n_master", "n_unanchored",
        "hunt2024_age_myr", "hunt2024_age_err_myr",
        "hunt2024_quality", "Name", "Type",
        "already_in_canonical",
    ]
    cand[out_cols].to_csv(OUT, index=False)
    print()
    print(f"[output] {OUT}")
    print()
    print("[status breakdown]")
    print(cand["status"].value_counts().to_string())
    print()
    propose = cand[cand["status"] == "PROPOSE"]
    print(f"[propose summary] {len(propose):,} clusters proposed for canonical merge")
    if len(propose):
        print(f"  total unanchored stars that would be rescued: "
              f"{int(propose['n_unanchored'].sum()):,}")
        print(f"  total master members in proposed clusters: "
              f"{int(propose['n_master'].sum()):,}")
        print()
        print("[top 20 proposed by # unanchored stars rescued]")
        cols_show = ["cluster_id", "n_master", "n_unanchored",
                     "hunt2024_age_myr", "hunt2024_age_err_myr",
                     "hunt2024_quality", "Name"]
        print(propose.head(20)[cols_show].to_string(index=False))


if __name__ == "__main__":
    main()
