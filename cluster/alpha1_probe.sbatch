#!/bin/bash
# alpha=1 study — Task 5.6: frozen shared-latent linear probes on the six
# labels (age, activity, vsini + Teff, logg, [Fe/H]) at the paper's label
# budgets, repeats and seed, through analysis/probe_lsmooth_learning_curve.py
# UNCHANGED (arms attach via its --add-encoders hook).
#
#   sbatch cluster/alpha1_probe.sbatch [REPEATS]
#
# Needs <run>/features/features_test.npz for the 3 arms AND the baseline
# harness (written by cluster/alpha1_analysis.sbatch step 5). The probe's
# builtin control/ablation/seedtwin (s1 / s1_nosmooth / s2) are loaded too, so
# the table carries the L_smooth ablation frame the paper figure used and the
# `baseline` harness column must reproduce `control` exactly — a built-in
# check that the arms were dumped by the same code as the numbers they are
# compared to.
# CPU-bound (ridge SVDs); the GPU is a partition artefact.
#SBATCH --job-name=alpha1_probe
#SBATCH --account=cycle2_iit_perets_prj
#SBATCH --partition=power-gpu
#SBATCH --qos=spot_320
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=03:50:00
#SBATCH --open-mode=append
#SBATCH --output=/home/users/%u/logs/%x-%j.out
#SBATCH --error=/home/users/%u/logs/%x-%j.err
#SBATCH --mail-type=NONE

set -uo pipefail
MULTIDESA_DIR="/home/ilay.kamai/work/MultiDESA"
LOGS="${MULTIDESA_DIR}/multimodal_alignment/logs"
STEM="align_perceiver_min1_recon1pass_cov1_galahabund_keplernewprot_pat60_s1"
REPEATS="${1:-10}"
OUT="${LOGS}/alpha1_study/probe"
mkdir -p "$OUT"

ADD=""
for arm in baseline_harness eps_a0 eps_a1 eps_a1_uni; do
  run="${STEM}_alpha1_${arm}"
  f="${LOGS}/${run}/features/features_test.npz"
  [ -f "$f" ] || { echo "[sbatch] FATAL: missing $f" >&2; exit 1; }
  label="${arm/baseline_harness/baseline}"
  ADD="${ADD:+${ADD},}${label}=${run}"
done
echo "[sbatch] JOB=${SLURM_JOB_ID:-none} REPEATS=${REPEATS} add-encoders=${ADD}"

CONTAINER_IMAGE="docker://cr.me-west1.nebius.cloud#i00z74hknkra5ey809/multidesa:v1"
CONTAINER_MOUNTS="/home/ilay.kamai:/home/ilay.kamai,/shared/cycle2_iit_perets_prj:/shared/cycle2_iit_perets_prj"

srun --ntasks=1 --mail-type=NONE \
  --container-image="$CONTAINER_IMAGE" \
  --container-mounts="$CONTAINER_MOUNTS" \
  --export=ALL,PYTHONUNBUFFERED=1 \
  bash -lc "cd ${MULTIDESA_DIR} && export PYTHONPATH='${MULTIDESA_DIR}' && \
    python analysis/probe_lsmooth_learning_curve.py \
      --targets age,activity,vsini --catalog-targets teff,logg,feh \
      --views shared64,full_latent1536 --repeats ${REPEATS} --seed 0 \
      --add-encoders '${ADD}' --out '${OUT}'"
RC=$?
echo "[sbatch] exit code: ${RC}   -> ${OUT}/learning_curve_raw.csv"
exit "${RC}"
