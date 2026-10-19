#!/bin/bash
# PROTOCOL C — the supervised baseline's cross-modal drop, matched to FAME.
#
# ONE supervised model per arm, trained end-to-end with per-star JOINT modality
# dropout over the label's NATIVE modality, then scored TWICE with the same
# weights: full input -> r2, native modality absent -> r2_drop.
#
# WHY THIS AND NOT `--drop-modalities`
# ------------------------------------
# cluster/supervised_lamost_control.sbatch runs `--drop-modalities lamost`, which
# deletes the modality from the model in train AND test
# (raw_multimodal_dataset.py:217). That is a DIFFERENT, retrained model — a
# useful ceiling for the no-LAMOST regime, but not what the FAME arms did and so
# not comparable to their r2_drop. The FAME arms (activity_xgb.py /
# vsini_xgb.py, rows `frozen_tx` / `unfrozen_tx`) train ONE head with
# `--tx-modality-dropout-p 0.5` and evaluate it at `--tx-test-dropout-p 1.0`.
# This sbatch gives the supervised baseline the same two-regimes-one-model
# protocol, via --modality-dropout-p / --test-drop-modalities.
#
# THE TWO ARMS (array 0-1) — the A/B that FAME also ran as p50/p00:
#   task 0   P=0.5  the protocol: dropout-trained, scored both ways
#   task 1   P=0.0  the CONTROL: identical in every other respect, no dropout
#                   training, still scored both ways. r2_drop(p50) - r2_drop(p00)
#                   isolates what the dropout TRAINING bought; without it a good
#                   r2_drop cannot be told from a model that never needed the
#                   modality.
#
# WHAT "DROP" MEANS HERE. mask=False + tensor=None, so the head sees a zero
# embedding AND a zero presence bit — identical to a star the survey never
# observed. This model has no shared_mean to leak through, so the trap in
# memory/shared_mean_drop_leak.md does not apply; the drop is faithful by
# construction and `drop_eval_mode: ablate` records it.
#
# 🚩 SELECTION IS NOT AN OPTION, WHICH IS WHY THIS IS AN ABLATION. You cannot
#    "just test on stars without the modality": LAMOST is present for 100.0% of
#    the activity master's stars, and only ~2.9% of vsini-labelled stars have
#    neither APOGEE nor GALAH. The label exists because that instrument observed
#    the star.
#
# ⚠️ COVERAGE vs RECOVERY. Dropping a near-universal modality leaves some stars
#    with NO input at all — measured on these masters' test folds: 0.1%
#    (activity/lamost) but 6.4% (vsini/apogee+galah). Those rows can only get
#    the model's prior. The summary reports `n_test_drop_empty` and
#    `r2_drop_nonempty` alongside `r2_drop`; quote `r2_drop` against FAME (the
#    tx arms make no such cut) and `r2_drop_nonempty` when asking what the
#    remaining modalities actually carry.
#
# ⚠️ TWO STANDING CONFOUNDS, inherited, both must travel with any number:
#   1. GAIA IS NOT INPUT-MATCHED — 1.9% (vsini) / 4.1% (activity) of train stars
#      here against 92.9% for the pipeline the encoders saw. ONE-SIDED: a
#      supervised WIN is safe, a supervised LOSS is confounded. Dropping the
#      dominant modality makes the remaining ones matter MORE, so this gets
#      worse, not better, in exactly this protocol.
#   2. The supervised model has only its n labels to learn the cross-modal
#      substitution from, while FAME's frozen encoders were pretrained on far
#      more unlabelled data. Expect the supervised arm to lose more from the
#      drop, and name the mechanism rather than reading it as "fusion is better".
#
# EVERY OTHER FLAG IS BYTE-COPIED from cluster/supervised_label_efficiency.sbatch
# step 2 (batch/lr/wd/epochs/patience/d_model/layers/heads), so the ONLY
# difference from the existing full-data supervised arm is the dropout
# [[feedback_apples_to_apples_baselines]]. The one addition is `--resume`: this
# QoS is preemptible and the reference sbatch would restart from zero on requeue.
#
# Submit from a LOGIN node, one per target:
#   TASK=activity sbatch cluster/supervised_mdrop.sbatch
#   TASK=vsini    sbatch cluster/supervised_mdrop.sbatch
#   # single arm only:  TASK=vsini sbatch --array=0 cluster/supervised_mdrop.sbatch
#
#SBATCH --job-name=sup_mdrop
#SBATCH --account=cycle2_iit_perets_prj
#SBATCH --partition=power-gpu
#SBATCH --qos=spot_320
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=16:00:00
# %1 = ONE arm at a time, deliberately. Both arms share OUT_DIR and would
# otherwise race on the master symlink and the probe-id dump (neither write is
# atomic — [[feedback_concurrent_writers]]). Serialised, arm 1 finds both
# already built. Per-arm outputs never collide: every file carries the
# `_mdrop{50,00}` tag, including `last_*.pt`, so the resume paths are separate.
#SBATCH --array=0-1%1
#SBATCH --signal=B:SIGTERM@180
#SBATCH --open-mode=append
#SBATCH --output=/home/users/%u/logs/%x-%A_%a.out
#SBATCH --error=/home/users/%u/logs/%x-%A_%a.err
#SBATCH --mail-type=NONE

set -uo pipefail

MULTIDESA_DIR="/home/ilay.kamai/work/MultiDESA"
LOGS="${MULTIDESA_DIR}/multimodal_alignment/logs"
MASTER_RAW="/home/ilay.kamai/work/multimodal/multimodal_df_min2.parquet"
PROBE_FEATURES="${LOGS}/align_perceiver_min1_recon1pass_cov1_galahabund_keplernewprot_pat60_s1/features/features_test.npz"

TASK="${TASK:-activity}"
N_TRAIN="${N_TRAIN:-100000}"
SEED="${SEED:-0}"
FOLD_COL="${FOLD_COL:-fold_full}"

# The label's NATIVE modality/modalities — the ones the drop is about. Joint for
# vsini because BOTH natively measure line broadening and the eval removes both;
# dropping one at a time would be a train/eval mismatch (vsini_xgb.py's own
# argument for --tx-dropout-modalities apogee,galah).
case "$TASK" in
  activity) LABEL_COL="logRpHKcl";  NATIVE="${NATIVE:-lamost}"       ;;
  vsini)    LABEL_COL="log_vsini";  NATIVE="${NATIVE:-apogee,galah}" ;;
  age)      LABEL_COL="log_age_Gyr"; NATIVE="${NATIVE:-lamost}"      ;;
  *) echo "[sbatch] FATAL: unknown TASK '$TASK' (activity|vsini|age)" >&2; exit 1;;
esac

case "${SLURM_ARRAY_TASK_ID:-0}" in
  0) P=0.5 ;;
  1) P=0.0 ;;
  *) echo "[sbatch] FATAL: unexpected array index" >&2; exit 1;;
esac
PCT=$(python3 -c "print(f'{int(round($P*100)):02d}')")

# Its OWN out-dir tree: never write into supervised_label_efficiency/${TASK}/,
# which holds the published no-dropout arm.
OUT_DIR="${OUT_DIR:-${LOGS}/supervised_mdrop/${TASK}}"
SPLIT="${OUT_DIR}/${TASK}_split.parquet"
MASTER="${OUT_DIR}/${TASK}_training_master.parquet"
IDS="${OUT_DIR}/probe_test_ids.json"
# Reuse the EXISTING master when the reference arm already built one: it is the
# same split builder with the same N_TRAIN and seed, and sharing it makes the
# dropout arms exactly paired with the published no-dropout numbers.
# ⚠️ ONLY valid at the size it was built with. The reference master was built at
# N_TRAIN=100000; reusing it under any other N_TRAIN would silently train on
# 100k while the log claims N_TRAIN, so the reuse is gated on the size matching.
# Set REF_MASTER='' to force a fresh build.
REF_N_TRAIN="${REF_N_TRAIN:-100000}"
if [ "$N_TRAIN" = "$REF_N_TRAIN" ]; then
  REF_MASTER="${REF_MASTER-${LOGS}/supervised_label_efficiency/${TASK}/${TASK}_training_master.parquet}"
else
  echo "[sbatch] N_TRAIN=${N_TRAIN} != reference ${REF_N_TRAIN} -> building a FRESH split"
  REF_MASTER=""
fi

mkdir -p "$OUT_DIR"
echo "[sbatch] =========================================================="
echo "[sbatch] JOB=${SLURM_ARRAY_JOB_ID:-none}_${SLURM_ARRAY_TASK_ID:-0} RESTART=${SLURM_RESTART_COUNT:-0}"
echo "[sbatch] TASK=${TASK}  label=${LABEL_COL}  native=${NATIVE}"
echo "[sbatch] ARM  p=${P} (mdrop${PCT})  n_train=${N_TRAIN}  seed=${SEED}"
echo "[sbatch] OUT  ${OUT_DIR}"
echo "[sbatch] =========================================================="

if [ -f "$REF_MASTER" ] && [ ! -f "$MASTER" ]; then
  echo "[sbatch] reusing the reference master (paired with the published arm):"
  echo "[sbatch]   ${REF_MASTER}"
  ln -sfn "$REF_MASTER" "$MASTER"
fi

cleanup() {
  echo "[$(date -Is)] [sbatch] SIGTERM -> forwarding to PID=$PID"
  kill -TERM "$PID" 2>/dev/null || true
  wait "$PID" 2>/dev/null || true
  exit 0
}
trap cleanup SIGTERM

CONTAINER_IMAGE="docker://cr.me-west1.nebius.cloud#i00z74hknkra5ey809/multidesa:v1"
CONTAINER_MOUNTS="/home/ilay.kamai:/home/ilay.kamai,/shared/cycle2_iit_perets_prj:/shared/cycle2_iit_perets_prj"

srun --ntasks=1 --mail-type=NONE \
  --container-image="$CONTAINER_IMAGE" \
  --container-mounts="$CONTAINER_MOUNTS" \
  --export=ALL,PYTHONUNBUFFERED=1 \
  bash -lc "
    set -uo pipefail
    cd ${MULTIDESA_DIR}

    if [ ! -f '${MASTER}' ]; then
      echo '########## 0a/3  build the PROBE-DISJOINT split ##########'
      # The WHOLE probe set is removed, not just its test fold: the encoders
      # never saw any of the 144,974 probe stars, so leaving the supervised
      # model ~130k of them would be an advantage they do not have.
      python -m multimodal_alignment.baselines.build_supervised_split \
        --label ${TASK} --master-raw '${MASTER_RAW}' \
        --exclude-features '${PROBE_FEATURES}' \
        --out '${SPLIT}' --n-train ${N_TRAIN}
      rc=\$?; [ \$rc -ne 0 ] && { echo \"[inner] build_supervised_split exit \$rc\"; exit \$rc; }

      echo '########## 0b/3  build the TRAINING-READY master ##########'
      python -m multimodal_alignment.baselines.build_training_master \
        --split '${SPLIT}' --master-raw '${MASTER_RAW}' \
        --out '${MASTER}' --fold-col ${FOLD_COL} --min-modalities 1
      rc=\$?; [ \$rc -ne 0 ] && { echo \"[inner] build_training_master exit \$rc\"; exit \$rc; }
    else
      echo '########## 0/3  master present -- skipping the split build ##########'
    fi

    echo '########## 1/3  probe test ids (belt-and-braces) ##########'
    # Must drop ZERO rows: the probe set is already gone from the split. A
    # non-zero count means the split builder failed.
    if [ ! -f '${IDS}' ]; then
      python analysis/probe_lsmooth_learning_curve.py \
        --targets ${TASK} --no-baselines --dump-test-ids '${IDS}'
      rc=\$?; [ \$rc -ne 0 ] && { echo \"[inner] dump-test-ids exit \$rc\"; exit \$rc; }
    fi

    echo '########## 2/3  train with joint dropout, score BOTH ways ##########'
    python -m multimodal_alignment.baselines.train_supervised \
      --master '${MASTER}' \
      --out-dir '${OUT_DIR}' \
      --label-col ${LABEL_COL} \
      --fold-col ${FOLD_COL} \
      --exclude-star-ids '${IDS}' --exclude-key ${TASK} \
      --modality-dropout-p ${P} \
      --dropout-modalities '${NATIVE}' \
      --test-drop-modalities '${NATIVE}' \
      --batch-size 64 --num-workers 16 \
      --lr 3e-4 --weight-decay 1e-4 \
      --max-epochs 60 --patience 8 \
      --d-model 256 --n-layers 4 --n-heads 8 \
      --seed ${SEED} --resume
    rc=\$?; echo \"[inner] train exit code: \$rc\"; exit \$rc
  " &
PID=$!
wait "$PID"
RC=$?
echo "[sbatch] train exit code: ${RC}"
echo "[sbatch] read the arm off:"
echo "[sbatch]   ${OUT_DIR}/summary_lf100_mdrop${PCT}.csv   (r2, r2_drop, r2_drop_nonempty, n_test_drop_empty)"
echo "[sbatch] once BOTH array tasks are done, the dropout-training effect is"
echo "[sbatch]   r2_drop(mdrop50) - r2_drop(mdrop00)"
exit "${RC}"
