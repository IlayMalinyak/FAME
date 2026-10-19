#!/bin/bash
# AION MODEL-SCALE arm (base / large / xlarge, Gaia-only embeddings) vs a
# swapped FAME checkpoint — the alpha=1 arm.
#
# Feeds TWO figures from the one `aion_vs_fame.csv` it writes:
#     aion_model_scale_r2.png  (analysis/plot_aion_model_scale.py)
#     fame_vs_aion_r2.png      (analysis/plot_fame_vs_external.py)
# In the first, the AION bars are the subject and FAME is only a reference tick
# (`fame_full`); in the second FAME is two of the five bars.
#
# NOT NEEDED for `aion_pooling_dilution.png`: that figure plots only
# `aion_mm_<size> - aion_gaia_<size>` and contains no FAME column at all, so it
# is unaffected by an encoder swap. Leave the published version alone.
#
# 🔑 BASELINES DO NOT MOVE. Only --fame changes; the AION embeddings are read
# from disk and never recomputed. The aion_* columns are re-derived in the same
# pass and must reproduce byte for byte -- the block-pool job verified exactly
# this (all 12 AION columns max|delta| = 0.000e+00, 2026-08-26). The check runs
# below; a non-zero delta means the star intersection moved and the comparison
# is NOT controlled.
#
#   sbatch cluster/aion_sizes_alpha1.sbatch [FAME_FEATURES_NPZ] [OUT_DIR]
#SBATCH --job-name=aion_sizes_alpha1
#SBATCH --account=cycle2_iit_perets_prj
#SBATCH --partition=power-gpu
#SBATCH --qos=spot_320
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=03:50:00
#SBATCH --open-mode=append
#SBATCH --output=/home/users/%u/logs/%x-%j.out
#SBATCH --error=/home/users/%u/logs/%x-%j.err
#SBATCH --mail-type=NONE

set -uo pipefail
M="/home/ilay.kamai/work/MultiDESA"
A="${M}/multimodal_alignment/logs/aion_inputs"
STEM="align_perceiver_min1_recon1pass_cov1_galahabund_keplernewprot_pat60_s1"
FAME="${1:-${M}/multimodal_alignment/logs/${STEM}_alpha1_eps_a1_uni_count10eps/features/features_test.npz}"
OUT="${2:-${M}/multimodal_alignment/logs/aion_vs_fame_sizes_alpha1}"

[ -f "$FAME" ] || { echo "[sbatch] FATAL: no FAME features at $FAME" >&2; exit 1; }
# NEVER write over the published dir: it is the baseline this run is compared to.
[ -e "${OUT}/aion_vs_fame.csv" ] && {
  echo "[sbatch] FATAL: ${OUT}/aion_vs_fame.csv exists; refusing to overwrite" >&2; exit 1; }

echo "[sbatch] JOB=${SLURM_JOB_ID:-none} FAME=${FAME}"
echo "[sbatch] OUT=${OUT}"

CONTAINER_IMAGE="docker://cr.me-west1.nebius.cloud#i00z74hknkra5ey809/multidesa:v1"
CONTAINER_MOUNTS="/home/ilay.kamai:/home/ilay.kamai,/shared/cycle2_iit_perets_prj:/shared/cycle2_iit_perets_prj"

srun --ntasks=1 --mail-type=NONE \
  --container-image="$CONTAINER_IMAGE" \
  --container-mounts="$CONTAINER_MOUNTS" \
  --export=ALL,PYTHONUNBUFFERED=1,OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-32} \
  bash -lc "
    cd ${M} && PYTHONPATH=${M} python3 analysis/probe_aion_vs_fame.py \
      --aion aion_base=${A}/aion_base_emb.npz \
             aion_large=${A}/aion_large_emb.npz \
             aion_xlarge=${A}/aion_xlarge_emb.npz \
      --fame '${FAME}' \
      --out '${OUT}'
  "
RC=$?
echo "[sbatch] exit code: ${RC}   -> ${OUT}/aion_vs_fame.csv"

if [ "$RC" -eq 0 ]; then
  PYTHONPATH=${M} python3 - <<EOF || true
import pandas as pd, numpy as np
n = pd.read_csv("${OUT}/aion_vs_fame.csv")
o = pd.read_csv("${M}/multimodal_alignment/logs/aion_vs_fame_sizes/aion_vs_fame.csv")
k = [c for c in ("target", "n_train") if c in n and c in o]
m = n.merge(o, on=k, suffixes=("_new", "_old"))
print(f"[verify] joined {len(m)} rows on {k}")
for c in [c for c in n.columns if c.startswith("aion_")]:
    if f"{c}_new" not in m: continue
    d = np.abs(m[f"{c}_new"] - m[f"{c}_old"]).dropna()
    print(f"[verify] {c:20s} max|delta|={d.max():.3e}  "
          f"{'OK' if d.max() == 0 else '*** MOVED ***'}")
for c in [c for c in n.columns if c.startswith("fame_")]:
    if f"{c}_new" not in m: continue
    d = np.abs(m[f"{c}_new"] - m[f"{c}_old"]).dropna()
    print(f"[fame]   {c:20s} max|delta|={d.max():.3e}")
EOF
fi
exit "${RC}"
