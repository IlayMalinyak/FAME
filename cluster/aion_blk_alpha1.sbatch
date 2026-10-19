#!/bin/bash
# AION-1 BLOCK-POOL / RESTRICTED arm vs a swapped FAME checkpoint.
#
# Feeds `fame_vs_aion_modality_effect_block_r2.png` ONLY. The headline
# `fame_vs_aion_modality_effect_r2.png` needs the mean-pool `mm_full` arm
# instead, which takes ~15 min and does not need a batch job.
#
# WHY ITS OWN JOB: the published run took 12,176 s (203 min). spot_320 has
# PreemptExemptTime=04:00:00, so this fits inside the exempt window with ~30 min
# to spare, and probe_aion_vs_fame.py has NO resume -- a preemption loses the
# whole run. Do not merge it with anything else.
#
# 🔑 BASELINES: only --fame changes. The AION columns are recomputed in the same
# pass but reproduce byte for byte, because the swapped FAME features share
# star_ids / catalog / finite pattern with the adopted dump (verified
# 2026-08-25), so the intersection at probe_aion_vs_fame.py:277 and the
# sequential rng0 draws are identical.
#
#   sbatch cluster/aion_blk_alpha1.sbatch [FAME_FEATURES_NPZ] [OUT_DIR]
#SBATCH --job-name=aion_blk_alpha1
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
OUT="${2:-${M}/multimodal_alignment/logs/aion_vs_fame_blk_restricted_alpha1}"
[ -f "$FAME" ] || { echo "[sbatch] FATAL: no FAME features at $FAME" >&2; exit 1; }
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
      --aion aion_mmblk_base=${A}/aion_base_mm_blk_emb.npz \
             aion_gaiablk_base=${A}/aion_base_blk_emb.npz \
             aion_mmblk_large=${A}/aion_large_mm_blk_emb.npz \
             aion_gaiablk_large=${A}/aion_large_blk_emb.npz \
             aion_mmblk_xlarge=${A}/aion_xlarge_mm_blk_emb.npz \
             aion_gaiablk_xlarge=${A}/aion_xlarge_blk_emb.npz \
      --require ls img \
      --fame '${FAME}' \
      --out '${OUT}'
  "
RC=$?
echo "[sbatch] exit code: ${RC}   -> ${OUT}/aion_vs_fame.csv"
exit "${RC}"
