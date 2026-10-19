#!/bin/bash
# DESA vs a swapped FAME checkpoint — the alpha=1 (Coifman-Lafon, uniform
# measure, eps=0.013861) arm.
#
# Feeds FOUR figures, all from the single `desa_vs_fame_full.csv` it writes:
#     fame_vs_desa_full_r2.png     (analysis/plot_fame_vs_desa_full.py)
#     fame_vs_desa_full_auc.png    (analysis/plot_binarity_auc_twins.py)
#     fame_modality_ladder_r2.png  (analysis/plot_fame_modality_ladder.py)
#     fame_modality_ladder_auc.png (analysis/plot_binarity_auc_twins.py)
# `fame_vs_desa_r2.png` reads the older, narrower `desa_vs_fame.csv` (3 targets,
# 4 columns) — a strict SUBSET of what this writes, so point that plotter at the
# _full CSV rather than running a second, redundant pass.
#
# 🔑 BASELINES DO NOT MOVE. Only --fame changes. DESA's embeddings are read from
# --desa-dir and are never recomputed; docs/desa_comparison.md sec.7 says so
# outright ("Regenerating DESA's embeddings is *not* needed for any of this").
# The desa_* columns are re-derived in the same pass but must reproduce byte for
# byte, exactly as the 12 AION columns did on the block-pool job (max|delta| =
# 0.000e+00, verified 2026-08-26), because the swapped FAME dump shares
# star_ids / catalog / finite pattern with the adopted one, so the join and the
# sequential RNG draws are unchanged. VERIFY THIS after the run before quoting
# anything -- it is the whole basis for calling the comparison controlled.
#
#   sbatch cluster/desa_vs_fame_alpha1.sbatch [FAME_FEATURES_NPZ] [OUT_CSV]
#SBATCH --job-name=desa_vs_fame_alpha1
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
DESA_DIR="/home/ilay.kamai/work/DESA/logs_multidesa/lightspec_2026-08-04"

FAME="${1:-${M}/multimodal_alignment/logs/${STEM}_alpha1_eps_a1_uni_count10eps/features/features_test.npz}"
OUT="${2:-${M}/multimodal_alignment/logs/aion_vs_fame/desa_vs_fame_full_alpha1.csv}"

[ -f "$FAME" ]     || { echo "[sbatch] FATAL: no FAME features at $FAME" >&2; exit 1; }
[ -d "$DESA_DIR" ] || { echo "[sbatch] FATAL: no DESA dir at $DESA_DIR" >&2; exit 1; }
# NEVER write over the published CSV: it is the baseline this run is compared to.
[ -e "$OUT" ] && { echo "[sbatch] FATAL: $OUT exists; refusing to overwrite" >&2; exit 1; }

echo "[sbatch] JOB=${SLURM_JOB_ID:-none}"
echo "[sbatch] FAME=${FAME}"
echo "[sbatch] DESA=${DESA_DIR}"
echo "[sbatch] OUT =${OUT}"

CONTAINER_IMAGE="docker://cr.me-west1.nebius.cloud#i00z74hknkra5ey809/multidesa:v1"
CONTAINER_MOUNTS="/home/ilay.kamai:/home/ilay.kamai,/shared/cycle2_iit_perets_prj:/shared/cycle2_iit_perets_prj"

srun --ntasks=1 --mail-type=NONE \
  --container-image="$CONTAINER_IMAGE" \
  --container-mounts="$CONTAINER_MOUNTS" \
  --export=ALL,PYTHONUNBUFFERED=1,OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-32} \
  bash -lc "
    cd ${M} && PYTHONPATH=${M} python3 analysis/probe_desa_vs_fame.py \
      --desa-dir ${DESA_DIR} \
      --fame  ${FAME} \
      --keys  ${A}/desa_meta_keys.csv \
      --split ${A}/desa_split.npz \
      --device cuda \
      --out   ${OUT}"
RC=$?
echo "[sbatch] probe_desa_vs_fame exit: ${RC}  -> ${OUT}"

# Baseline check, printed so it cannot be skipped: the desa_* columns must be
# bit-identical to the published CSV. A non-zero max|delta| means the star
# intersection moved and the comparison is NOT controlled -- stop and diagnose.
if [ "$RC" -eq 0 ]; then
  PYTHONPATH=${M} python3 - <<EOF || true
import pandas as pd, numpy as np
n = pd.read_csv("${OUT}")
o = pd.read_csv("${M}/multimodal_alignment/logs/aion_vs_fame/desa_vs_fame_full.csv")
k = [c for c in ("target", "split", "n_train", "rep") if c in n and c in o]
m = n.merge(o, on=k, suffixes=("_new", "_old"))
print(f"[verify] joined {len(m)} rows on {k}")
for c in [c for c in n.columns if c.startswith("desa_")]:
    d = np.abs(m[f"{c}_new"] - m[f"{c}_old"]).dropna()
    flag = "OK" if d.max() == 0 else "*** MOVED ***"
    print(f"[verify] {c:16s} max|delta|={d.max():.3e}  {flag}")
for c in [c for c in n.columns if c.startswith("fame_")]:
    d = np.abs(m[f"{c}_new"] - m[f"{c}_old"]).dropna()
    print(f"[fame]   {c:16s} max|delta|={d.max():.3e}")
EOF
fi
exit $RC
