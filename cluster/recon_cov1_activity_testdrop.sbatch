#!/bin/bash
# Activity (logR'HK) TEST-TIME LAMOST dropout on the RECON winner
# (align_perceiver_min1_recon1pass_cov1) — mirror of
# finetune_aperc_activity_nolamost.sbatch with only RUN_DIR swapped. Produces the
# two arms the activity headline figure (plot_activity_unimodal_bars.py) needs but
# the recon_cov1_activity run did NOT (that one used mdrop30, no test-dropout):
#   summary__full__unfrozen_tx_noew_mdrop50.csv                     <- with lamost
#   summary__full__unfrozen_tx_noew_mdrop50_testdrop100_lamost.csv  <- lamost @test
# = the cross-modal-recovery pair. Train mdrop 50% (model still sees lamost half the
# time), test-drop lamost 100% (same model scored a 2nd time with lamost removed).
#
# Reuses the SHARED activity_raw_tokens.npz already built by recon_cov1_activity
# (z_i frozen -> cache-hit, no GPU re-extract). Output dir activity_xgb_testdrop.
# Submit from a LOGIN node:  sbatch cluster/recon_cov1_activity_testdrop.sbatch
#SBATCH --job-name=recon_cov1_activity_testdrop
#SBATCH --account=cycle2_iit_perets_prj
#SBATCH --partition=power-gpu
#SBATCH --qos=spot_320
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=06:00:00
#SBATCH --open-mode=append
#SBATCH --output=/home/users/%u/logs/%x-%j.out
#SBATCH --error=/home/users/%u/logs/%x-%j.err
#SBATCH --mail-type=NONE

set -uo pipefail

MULTIDESA_DIR="/home/ilay.kamai/work/MultiDESA"
# 🔑 RUN_DIR: POSITIONAL FIRST, then env. It used to be env-only with a default
# pointing at the previous encoder — and `export RUN_DIR` has silently failed to
# reach jobs on this cluster (see scripts/rerun_downstream.sh failure #3), so the
# default would engage and OVERWRITE the previous encoder's results in place,
# exiting 0. There is now NO default: unset is fatal.
RUN_DIR="${1:-${RUN_DIR:-}}"
if [ -z "$RUN_DIR" ]; then
  echo "[sbatch] FATAL: no RUN_DIR (pass as \$1 or export it)." >&2; exit 1
fi
[ -d "$RUN_DIR" ] || { echo "[sbatch] FATAL: RUN_DIR does not exist: $RUN_DIR" >&2; exit 1; }
RAW="${RUN_DIR}/activity_raw_tokens.npz"

CONTAINER_IMAGE="docker://cr.me-west1.nebius.cloud#i00z74hknkra5ey809/multidesa:v1"
CONTAINER_MOUNTS="/home/ilay.kamai:/home/ilay.kamai,/shared/cycle2_iit_perets_prj:/shared/cycle2_iit_perets_prj"

echo "[sbatch] JOB=${SLURM_JOB_ID} RUN_DIR=${RUN_DIR} (train mdrop 50%, test-drop lamost 100%)"

srun --ntasks=1 --mail-type=NONE \
  --container-image="$CONTAINER_IMAGE" \
  --container-mounts="$CONTAINER_MOUNTS" \
  --export=ALL,PYTHONUNBUFFERED=1 \
  bash -lc "cd ${MULTIDESA_DIR} && python -m multimodal_alignment.evaluation.fine_tune.activity_xgb \
      --run-dir '${RUN_DIR}' \
      --checkpoint best_checkpoint.pt \
      --raw-cache '${RAW}' \
      --split both \
      --arms frozen_tx,unfrozen_tx \
      --modality-dropout-p 0.5 --dropout-modality lamost \
      --test-dropout-p 1.0 --test-dropout-modality lamost \
      --d-model 256 --n-layers 4 --ffn 1024 \
      --max-epochs 80 --patience 10 --batch-size 512 \
      --lr-head 5e-4 --lr-backbone 5e-5 \
      --dump-predictions \
      --out-dir '${RUN_DIR}/activity_xgb_testdrop'"
RC=$?
echo "[sbatch] recon_cov1_activity_testdrop exit: ${RC}"
exit $RC
