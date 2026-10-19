"""
Build the Kepler-only binarity evaluation label (FALLBACK fixed-balance set).

Source: lightPred/tables/nss_dataset.csv  (construction documented in
multimodal_alignment/nss_binarity_dataset.md). `binarity_class`:
    0 single | 1 EB | 2 RV | 3 RUWE | 4 NSS

Adaptations:
  - DROP class 3 (RUWE-only — weakest indicator, ~55% of the file;
    elevated RUWE is contaminated by crowding/calibration).
  - Deduplicate on KID — a star carries one row per evidence type.
  - Binary classification label: class 0 -> single (0), {1,2,4} -> binary (1).

KIDs that are class-3-ONLY drop out of the label set entirely.

THIS DATASET IS THE FALLBACK. The new spec-driven multi-channel binaries set
lives in `multimodal_alignment/labeled_datasets/binaries_dataset.parquet`
(built separately by `build_binaries_dataset.py`); see the spec at
`multimodal_alignment/prompts/agent_prompt_ages_binaries_dataset.md`.

Output: MultiDESA/multimodal_alignment/labels/binarity_labels.parquet
        one row per star, columns gaia_source_id, KID, binary, teff, feh,
        evidence (kept binary-class types).
Usage : python scripts/build_binarity_labels.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

NSS_PATH = "/home/ilay.kamai/work/lightPred/tables/nss_dataset.csv"
OUT_DEFAULT = "/home/ilay.kamai/work/MultiDESA/multimodal_alignment/labels/binarity_labels.parquet"
_CLASS_NAME = {0: "single", 1: "EB", 2: "RV", 4: "NSS"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DEFAULT)
    args = ap.parse_args()

    n = pd.read_csv(NSS_PATH, low_memory=False, dtype={"GaiaDR3": str})
    bc = pd.to_numeric(n["binarity_class"], errors="coerce")
    n = n[bc.notna()].copy()
    n["binarity_class"] = bc[bc.notna()].astype(int)
    n = n[n["KID"].notna()].copy()
    n["KID"] = n["KID"].astype("int64")

    n_total = len(n)
    n_ruwe = int((n.binarity_class == 3).sum())
    n = n[n.binarity_class != 3].copy()          # drop class 3 (RUWE)

    n["is_binary"] = (n.binarity_class > 0).astype(int)
    grp = n.groupby("KID", as_index=False).agg(
        binary=("is_binary", "max"),
        gaia_source_id=("GaiaDR3", "first"),
        teff=("Teff", "first"),
        feh=("FeH", "first"),
        evidence=("binarity_class",
                  lambda c: ",".join(_CLASS_NAME[k] for k in sorted(set(c)))),
    )
    grp["gaia_source_id"] = pd.to_numeric(
        grp["gaia_source_id"], errors="coerce").astype("Int64")
    grp = grp[["gaia_source_id", "KID", "binary", "teff", "feh", "evidence"]]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    grp.to_parquet(args.out, index=False)

    n_bin = int((grp.binary == 1).sum())
    n_sin = int((grp.binary == 0).sum())
    print(f"{'='*60}\nBINARITY LABELS (Kepler-only fallback)  ->  {args.out}\n{'='*60}")
    print(f"  input rows                 : {n_total}")
    print(f"  dropped class-3 (RUWE) rows : {n_ruwe}")
    print(f"  unique stars (after dedup) : {len(grp)}")
    print(f"  single (0) / binary (1)    : {n_sin} / {n_bin}  "
          f"(binary fraction {n_bin / len(grp):.2f})")
    print(f"  binary evidence mix        : "
          f"{grp[grp.binary == 1].evidence.value_counts().head(6).to_dict()}")
    print(f"  with gaia_source_id        : {int(grp.gaia_source_id.notna().sum())}")


if __name__ == "__main__":
    main()
