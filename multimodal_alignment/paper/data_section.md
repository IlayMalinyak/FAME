# Data — precise numbers for the paper

**Compiled 2026-07-19.** Every number below was recomputed live from the data files (not from memory/docs); provenance per table. This supersedes the approximate numbers in EXPERIMENTS_FULL.md §2.1 where they differ.

## 1. The crossmatch master (min2)

`/home/users/ilay.kamai/work/multimodal/multimodal_df_min2.parquet` — Gaia-anchored (`gaia_source_id`), ≥2 of the 5 non-Gaia surveys. Rows are per-observation (a star can appear multiple times); unique-star numbers collapse by anchor.

| Quantity | Value |
|---|---|
| Total rows | **1,613,142** |
| Unique stars (`gaia_source_id`) | **1,386,210** |

Gaia is the anchor, not counted toward the ≥2 threshold (no `has_gaia` flag; `n_modalities` maxes at 4).

**Per-modality presence:**

| Modality | Rows | Unique stars |
|---|---|---|
| tess_lc | 1,444,806 | 1,247,706 |
| lamost | 1,255,204 | 1,053,269 |
| apogee | 388,492 | 310,347 |
| galah | 266,750 | 247,444 |
| kepler_lc | 119,664 | 91,213 |

**Stars by number of non-Gaia modalities:** 2 → 1,225,913; 3 → 143,035; 4 → 17,262; 5+ → 0 (Kepler×GALAH never co-occur — north vs south; they align only transitively through the Gaia hub, a deliberate design decision).

**Pairwise co-occurrence (unique stars with both):**

| | kepler | tess | lamost | apogee | galah |
|---|---|---|---|---|---|
| **kepler** | — | 69,701 | 66,615 | 20,712 | **0** |
| **tess** | | — | 935,262 | 226,347 | 188,513 |
| **lamost** | | | — | 135,429 | 60,388 |
| **apogee** | | | | — | 55,623 |
| **galah** | | | | | — |

**Top combination signatures (unique stars):** tess+lamost 813,541 · tess+galah 140,810 · tess+apogee 121,287 · lamost+apogee 58,061 · tess+lamost+apogee 54,664 · lamost+galah 34,779 · kepler+tess+lamost 33,563 · tess+apogee+galah 26,996 · kepler+lamost 19,725 · apogee+galah 19,250 · kepler+tess 17,213 · tess+lamost+galah 16,232 · kepler+tess+lamost+apogee 12,787 · kepler+tess+apogee 6,138 · lamost+apogee+galah 4,902.

Modality-pair frequencies span ~90× — the motivation for the `inverse_sqrt` pair weighting in the alignment loss.

## 2. Encoder caches and coverage

Cache root `/home/users/ilay.kamai/work/MultiLLM/data/encoder_cache/` (each dir: `features.npy`, `ids.parquet`, `predictions.npy`, `targets.npy`, `metadata.json`). Training provenance of each encoder: see `pretrained_encoders.md`.

| Modality | Cache | Dim | Cache entries (unique keys) | Master stars covered | Coverage of 1,386,210 |
|---|---|---|---|---|---|
| gaia | gaia_full_678c76be68f3 | 512 | 5,282,319 | 1,165,370 | 84.1% |
| lamost | lamost_full_ec1c9b3b2bef | 2048 | 5,131,599 | 1,053,136 | 76.0% |
| tess_lc | tess_faithful_3labels_full_estop_7884537a1628 | 512 | 1,503,260 | 822,441 | 59.3% |
| apogee | apogee_full_69305c216b01 | 1024 | 578,163 | 297,194 | 21.4% |
| galah | galah_full_1ff938f07175 | 1024 | 906,695 | 244,668 | 17.7% |
| kepler_lc | kepler_activity_v2_d72d38d4ab60 | 768 | 193,951 | 89,599 | 6.5% |

TESS uses the full early-stop cache (1.5 M multi-sector stars) rather than the Prot-filtered cache (~44 k in crossmatch) — coverage over label purity.

## 3. The aligned set and splits (authoritative)

**Aligned set = anchors present in ≥2 of the 6 encoder caches** (Gaia counts as one of the 6 here), stratified 70/15/15 by modality-combination signature (41 combinations; builder `scripts/build_alignment_splits.py` → `MultimodalRecordDataset(mode="aligned")`).

| Split | Stars | Source |
|---|---|---|
| train | 676,561 | `multimodal_alignment/splits/multimodal_train.txt` |
| val | 144,976 | `multimodal_val.txt` |
| test | 144,976 | `multimodal_test.txt` |
| **total** | **966,513** | disjoint; all present in the min2 master ✓ |

The limit is cache coverage, not the crossmatch. (An independent naive reconstruction of the ≥2-cache rule gives ~1.30 M — the gap is the exact-integer native→anchor bridging in `dataset.py`; the saved split files are authoritative.)

## 4. The min1 star-level population (masked-recon / catalog scope)

`/home/users/ilay.kamai/work/multimodal/multimodal_df_min1_starlevel.parquet` — one row per star.

| Quantity | Value |
|---|---|
| Unique stars | **8,281,932** |
| Single-modality | 7,147,641 (**86.3%** — ⚠️ correct the "~90%" quoted in older docs/memory) |
| n_modalities 2 / 3 / 4 | 1,021,724 / 102,184 / 10,383 |
| Per-modality | lamost 4,646,939 · tess 3,193,018 · galah 906,683 · apogee 599,504 · kepler 193,029 |

The promoted encoder trains in mode `aligned_min1`: n≥1 pool of **1,385,342** stars (min2-master-based), stratified 300 k subset with uni_frac 0.5 (~42,854 unimodal in train). The 8.28 M min1-starlevel scale-up was prepared (Gaia-aux pull: 6.85 M/8.28 M matched) but its retrain is NOT the promoted encoder (see EXPERIMENTS_FULL.md §3.7 caveat 3).

## 5. Labeled datasets (summary — full provenance in EXPERIMENTS_FULL.md §2.2–2.5)

| Dataset | Size | Key facts |
|---|---|---|
| `ages_dataset.parquet` | 671,999 stars (508,147 reliable) | tiered priority merge, 10+ catalogs; Hunt+2024 cluster expansion (canonical 33→270); TARS TESS-rotator gyro injection (93,063 consensus winners, young <1 Gyr population ~17 k → 62,732) |
| `binaries_dataset.parquet` | 1.61 M × 9 channels | {−1,0,1} per channel; 152,873 stars (9.5%) ≥1 detection; 1,313,700 operational singles |
| inclination labels | 4,284 (3,014 confident) | vsini method + per-star Bayesian cos i posterior (3,496 constrained) |
| `cluster_membership.parquet` | 520,176 members / 6,817 clusters | in master: 4,829 stars / 693 clusters |
| `kinematics_dataset.parquet` | 1,301,941 stars | U,V,W,σ (LSR-corrected); positional R/Θ/Z excluded from probes (footprint confound) |
| 13-d aux vector | — | 8 Gaia astrometry + 4 kinematics + 1 indicator; z-scored on train stats |

## 6. Presence-leak audit (standing methodological guard)

Absent modalities are zero-filled, so modality availability is a readable feature and survey targeting is non-random. Measured 2026-07-10 (presence-only null, 5-fold CV): age R² 0.027, activity 0.003, inclination 0.020, abundances ≤0.023 (clean); planet-host ROC **0.815** (vs 0.890 headline) and binarity eclipsing/wide ROC **0.820** (vs ~0.90) — those two headlines are availability-dominated and only quotable within fixed availability strata.
