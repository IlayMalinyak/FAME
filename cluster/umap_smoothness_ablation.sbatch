#!/bin/bash
# L_smooth ablation, part 2 — dump the aligned features for BOTH arms and render
# the with/without comparison (UMAP + the Dirichlet energy the term minimises).
#
# Run AFTER cluster/train_perceiver_nosmooth.sbatch has converged.
#
#   sbatch cluster/umap_smoothness_ablation.sbatch \
#     align_perceiver_min1_recon1pass_cov1_galahabund_keplernewprot_pat60_s1 \
#     align_perceiver_min1_recon1pass_cov1_galahabund_keplernewprot_pat60_s1_nosmooth
#
# Optional 3rd arg — a second seed of the SMOOTH arm, e.g. ..._pat60_s2. Pass it.
# Without it the figure shows a with/without gap with no yardstick, and on this
# plateau checkpoint selection is close to a random draw
# ([[alignment_seed_spread]]), so the seed gap is the only thing that tells you
# whether the ablation gap is real.
#
# Feature dumps are SKIPPED if features_<fold>.npz already exists — deleting one
# is never automatic here, since a stale dump silently compares the wrong
# checkpoint. Re-dump by removing the file yourself.
#
# Sandbox tier (<=2h, 1 GPU): the forward pass is frozen extraction, UMAP is CPU.
# Validate the combo before submitting:
#   srun --account=cycle2_iit_perets_prj --partition=sandbox --qos=sandbox_spot_320 \
#        --gres=gpu:1 --time=00:05:00 --test-only true
#SBATCH --job-name=umap_smoothness_ablation
#SBATCH --account=cycle2_iit_perets_prj
#SBATCH --partition=sandbox
#SBATCH --qos=sandbox_spot_320
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --open-mode=append
#SBATCH --output=/home/users/%u/logs/%x-%j.out
#SBATCH --error=/home/users/%u/logs/%x-%j.err
#SBATCH --mail-type=NONE

set -uo pipefail

MULTIDESA_DIR="/home/ilay.kamai/work/MultiDESA"
LOGS="${MULTIDESA_DIR}/multimodal_alignment/logs"

# 🔑 POSITIONAL. `export`/inline env has silently failed to reach jobs on this
#    cluster, and a default here would dump features for the wrong encoder.
SMOOTH_EXP="${1:-}"
NOSMOOTH_EXP="${2:-}"
SEED2_EXP="${3:-}"
FOLD="${4:-test}"

if [ -z "$SMOOTH_EXP" ] || [ -z "$NOSMOOTH_EXP" ]; then
  echo "[sbatch] FATAL: usage: sbatch $0 <SMOOTH_EXP> <NOSMOOTH_EXP> [SEED2_EXP] [FOLD]" >&2
  exit 1
fi
for e in "$SMOOTH_EXP" "$NOSMOOTH_EXP" ${SEED2_EXP:+$SEED2_EXP}; do
  [ -d "${LOGS}/${e}" ] || { echo "[sbatch] FATAL: no run dir ${LOGS}/${e}" >&2; exit 1; }
  [ -f "${LOGS}/${e}/best_checkpoint.pt" ] || {
    echo "[sbatch] FATAL: ${e} has no best_checkpoint.pt (still training?)" >&2; exit 1; }
done

echo "[sbatch] JOB=${SLURM_JOB_ID:-none} FOLD=${FOLD}"
echo "[sbatch] smooth   = ${SMOOTH_EXP}"
echo "[sbatch] nosmooth = ${NOSMOOTH_EXP}"
echo "[sbatch] seed-2   = ${SEED2_EXP:-<none — no yardstick for the gap>}"

CONTAINER_IMAGE="docker://cr.me-west1.nebius.cloud#i00z74hknkra5ey809/multidesa:v1"
CONTAINER_MOUNTS="/home/ilay.kamai:/home/ilay.kamai,/shared/cycle2_iit_perets_prj:/shared/cycle2_iit_perets_prj"

RUN_ARGS="--run 'with L_smooth:multimodal_alignment/logs/${SMOOTH_EXP}'"
RUN_ARGS="${RUN_ARGS} --run 'without L_smooth:multimodal_alignment/logs/${NOSMOOTH_EXP}'"
if [ -n "$SEED2_EXP" ]; then
  RUN_ARGS="${RUN_ARGS} --run 'with L_smooth (seed 2):multimodal_alignment/logs/${SEED2_EXP}'"
fi

srun --ntasks=1 --mail-type=NONE \
  --container-image="$CONTAINER_IMAGE" \
  --container-mounts="$CONTAINER_MOUNTS" \
  --export=ALL,PYTHONUNBUFFERED=1 \
  bash -lc "
    set -uo pipefail
    cd ${MULTIDESA_DIR}
    for e in ${SMOOTH_EXP} ${NOSMOOTH_EXP} ${SEED2_EXP:-}; do
      f=multimodal_alignment/logs/\$e/features/features_${FOLD}.npz
      if [ -f \"\$f\" ]; then
        echo \"[dump] SKIP \$e (\$f exists)\"
      else
        echo \"[dump] \$e -> \$f\"
        # --no-umap: this script draws its own, on the SAME stars in every arm.
        python -m multimodal_alignment.scripts.dump_alignment_features \
          --run-dir multimodal_alignment/logs/\$e --fold ${FOLD} \
          --num-workers 16 --no-umap || exit 1
      fi
    done
    python analysis/compare_umap_smoothness.py ${RUN_ARGS} --fold ${FOLD}
  "
RC=$?
echo "[sbatch] exit code: $RC"
echo "[sbatch] figure -> multimodal_alignment/plots/eval_labels/umap_smoothness_ablation.png"
echo "[sbatch] table  -> multimodal_alignment/plots/eval_labels/umap_smoothness_ablation.csv"
exit "$RC"
