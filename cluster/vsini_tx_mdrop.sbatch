#!/bin/bash
# vsini FINE-TUNED arms — the activity/age pipeline match (frozen_tx + unfrozen_tx).
#
# WHY THIS EXISTS. Every published vsini multimodal number is a FROZEN-bottleneck
# probe: runner.py's SELECTED_PROBE_PER_LABEL["vsini"] = ("mlp","mean_full"), i.e.
# an MLP on the frozen backbone's features. Activity and age quote `unfrozen_tx`
# instead — an AgeTransformer head with the DualStreamBackbone trained end-to-end
# (the per-modality encoders stay frozen, so z_i incl. the spectra are fixed;
# only the alignment bottleneck unfreezes). On the s1 encoder, activity's arms are
#
#     xgb 0.5669 < zi_xgb 0.6706 ~ frozen_tx 0.6791 << unfrozen_tx 0.7340
#
# so ALL its frozen arms sit at or below the flat zi_xgb readout and only the
# fine-tuned arm breaks past it (+0.063). vsini's frozen probe ties its zi_xgb
# (0.8923 +- 0.0088 vs 0.8838), which was read as "for vsini the flat z_i readout
# is an information ceiling" — but that is exactly what activity looks like BEFORE
# fine-tuning, so the claim is untested, not established. This job tests it.
#
# WHAT IT RUNS. Two passes over `vsini_xgb.py --arms frozen_tx,unfrozen_tx`,
# differing only in the train-time dropout probability, mirroring the runner's
# A/B so the numbers drop straight into the existing table:
#   A  p=0.0  vanilla control  -> R2 (with spectra) + R2_drop (collapses)
#   B  p=0.5  dropout-trained  -> R2 (~holds) + R2_drop (the no-spectra number)
# APOGEE+GALAH are dropped JOINTLY (one Bernoulli draw removes both) because both
# natively MEASURE vsini and the eval removes both; dropping one at a time is a
# train/eval mismatch the model never sees (runner.py's --dropout-joint, now also
# supported by activity_xgb.train_tx_activity via a list-valued drop_mod).
# The eval-time drop is p=1.0 on the SAME trained model, cal re-calibrated under
# the same drop so CQR coverage stays honest.
#
# COMPARABILITY. vsini_xgb.py asserts its test rows are identical to the runner's
# `fine_tune_predictions_vsini_mdrop_p50/vsini__full.csv` (--verify, on by
# default) so every arm — uni_*, zi_xgb, the mlp probe and these tx arms — is
# scored on the same 35,346 stars. Do not pass --no-verify.
#
# Outputs: <RUN_DIR>/vsini_tx/summary__full__{frozen,unfrozen}_tx_mdrop{00,50}.csv
#          (+ vsini_xgb_summary.csv, prediction CSVs with pred_drop columns)
# Cache:   reuses <RUN_DIR>/vsini_raw_tokens.npz (2.1 GB, already extracted on s1)
#
# Submit:  sbatch cluster/vsini_tx_mdrop.sbatch <ABS_RUN_DIR>      (LOGIN node)
#SBATCH --job-name=vsini_tx_mdrop
#SBATCH --account=cycle2_iit_perets_prj
#SBATCH --partition=power-gpu
#SBATCH --qos=spot_320
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=08:00:00
#SBATCH --open-mode=append
#SBATCH --output=/home/users/%u/logs/%x-%j.out
#SBATCH --error=/home/users/%u/logs/%x-%j.err
#SBATCH --mail-type=NONE

set -uo pipefail

MULTIDESA_DIR="/home/ilay.kamai/work/MultiDESA"
# 🔑 RUN_DIR positional first, then env, NO default — `export RUN_DIR` has
# silently failed to reach jobs on this cluster, and a defaulted RUN_DIR would
# overwrite another encoder's results in place while exiting 0.
RUN_DIR="${1:-${RUN_DIR:-}}"
if [ -z "$RUN_DIR" ]; then
  echo "[sbatch] FATAL: no RUN_DIR (pass as \$1 or export it)." >&2; exit 1
fi
[ -d "$RUN_DIR" ] || { echo "[sbatch] FATAL: RUN_DIR does not exist: $RUN_DIR" >&2; exit 1; }
ARMS="${2:-frozen_tx,unfrozen_tx}"

CONTAINER_IMAGE="docker://cr.me-west1.nebius.cloud#i00z74hknkra5ey809/multidesa:v1"
CONTAINER_MOUNTS="/home/ilay.kamai:/home/ilay.kamai,/shared/cycle2_iit_perets_prj:/shared/cycle2_iit_perets_prj"

echo "[sbatch] SLURM_JOB_ID=${SLURM_JOB_ID}  RUN_DIR=${RUN_DIR}  ARMS=${ARMS}"

run_pass() {  # $1=train dropout p  $2=tag
  srun --ntasks=1 --mail-type=NONE \
    --container-image="$CONTAINER_IMAGE" \
    --container-mounts="$CONTAINER_MOUNTS" \
    --export=ALL,PYTHONUNBUFFERED=1 \
    bash -lc "cd ${MULTIDESA_DIR} && \
      python -m multimodal_alignment.evaluation.fine_tune.vsini_xgb \
        --run-dir '${RUN_DIR}' \
        --checkpoint best_checkpoint.pt \
        --arms '${ARMS}' \
        --splits full \
        --gaia-aux --kinematics-aux \
        --tx-dropout-modalities apogee,galah \
        --tx-modality-dropout-p $1 \
        --tx-test-dropout-modalities apogee,galah \
        --tx-test-dropout-p 1.0 \
        --d-model 256 --n-heads 8 --n-layers 4 --ffn 1024 \
        --max-epochs 200 --patience 20 \
        --dump-predictions \
        --out-dir '${RUN_DIR}/vsini_tx'
      rc=\$?; echo '[inner] vsini_xgb exit code:' \$rc; exit \$rc"
}

# 🐞 rc must be captured and re-exited INSIDE the bash -lc, and each pass checked
# separately — an `echo` as the last statement makes the shell exit with the
# echo's status, which is how 21 sbatches reported exit 0 for failed jobs.
run_pass 0.0 p00; RC_A=$?
echo "[sbatch] pass A (train p=0.0, vanilla control) exit: ${RC_A}"
run_pass 0.5 p50; RC_B=$?
echo "[sbatch] pass B (train p=0.5, joint apogee+galah dropout) exit: ${RC_B}"

echo "[sbatch] headline = R2/R2_drop of unfrozen_tx_mdrop50 vs the mlp probe"
echo "[sbatch]            (0.8923 +- 0.0088 / 0.7266 +- 0.0197) and zi_xgb 0.8838"
echo "[sbatch] artifacts -> ${RUN_DIR}/vsini_tx/"

exit $(( RC_A != 0 ? RC_A : RC_B ))
