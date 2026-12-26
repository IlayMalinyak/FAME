#!/bin/bash
# Withheld-modalities table, supervised from-scratch arm, on the sky_v1 split: one end-to-end model on raw inputs with
# joint modality dropout over the label's native survey, scored with full input and with that survey removed.
#   The folds are the FAME withheld arms' own (cluster/withheld_modalities.sbatch, seed 42, run first), star for star:
#     activity train 221,367 / cal 39,065 / test 43,387; v sin i 157,681 / 27,826 / 33,130.
#   The sky split already keeps every test star out of training. Seeds 42 0 1 as the FAME arms: the split is drawn once
#     (seed 42), the seed changes the initialisation and the early-stopping fold only.
#   Gaia is not input-matched to FAME, and the model sees labels only.
#
#   sbatch cluster/supervised_mdrop.sbatch <seed> [p]     array 0 = activity (LAMOST), 1 = vsini (APOGEE+GALAH)
#     p = 0.5 (default, the protocol) or 0.0 (the no-dropout control); resubmit the same line to resume
#   sbatch cluster/supervised_mdrop.sbatch 42 0.5 smoke   2,000 stars per fold, one epoch, own folder
#
# Site settings: edit the partition (and add --account/--qos if your site needs them). Container: set FAME_CONTAINER (see cluster/env.sh).
#SBATCH --partition=<your-partition>
#SBATCH --job-name=sup_mdrop
#SBATCH --array=0-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=100G
#SBATCH -t 24:00:00
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/cluster/env.sh"
if [ "${1:-}" != inner ]; then
  TARGETS=(activity vsini)
  fame_run bash "$R/cluster/supervised_mdrop.sbatch" inner "${TARGETS[${SLURM_ARRAY_TASK_ID:-0}]}" "${1:?seed}" "${2:-0.5}" "${3:-full}"
  rc=$?; echo "[sup_mdrop] exit ${rc} $(date -Is)"; exit $rc
fi
TASK="$2"; SEED="$3"; P="$4"
cd "$R"
export FAME_SKY_SPLIT="$FAME_OUT/cache_splits/sky_v1" FAME_AGES_DIR="$FAME_OUT/multimodal_alignment/labeled_datasets/aircc"
LOGS="$FAME_OUT/multimodal_alignment/logs"
W="$LOGS/fame/withheld_mdrop50/seed42"
case "$TASK" in
  activity) LABEL_COL=logRpHKcl; NATIVE=lamost;       FAME_TEST="$W/activity/predictions__clean__unfrozen_tx_noew_mdrop50.csv";;
  vsini)    LABEL_COL=log_vsini; NATIVE=apogee,galah; FAME_TEST="$W/vsini/predictions__clean__unfrozen_tx_mdrop50.csv";;
esac
BASE="$LOGS/supervised_mdrop_leakfree_matched/${TASK}"; MASTER="$BASE/${TASK}_training_master.parquet"
OUT="$BASE/seed${SEED}"; EXTRA=""
[ "$5" = smoke ] && { OUT="$BASE/smoke"; EXTRA="--limit 2000 --max-epochs 1"; }
mkdir -p "$OUT"
echo "[inner] TASK=${TASK} seed=${SEED} p=${P} native=${NATIVE} out=${OUT} $(date -Is)"
if [ ! -f "$MASTER" ]; then   # built under a private name, then renamed: two seeds starting together cannot clash
  T="$BASE/tmp_${SLURM_JOB_ID:-$$}"
  python3 -m multimodal_alignment.baselines.build_supervised_split --label "$TASK" \
    --match-tokens "$LOGS/fame/${TASK}_raw_tokens.npz" --test-ids-csv "$FAME_TEST" --out "${T}_split.parquet" || exit 1
  python3 -m multimodal_alignment.baselines.build_training_master --split "${T}_split.parquet" \
    --out "${T}_master.parquet" --fold-col fold_full --min-modalities 1 || exit 1
  mv "${T}_split.parquet" "$BASE/${TASK}_split.parquet"; mv "${T}_master.parquet" "$MASTER"
fi
python3 -m multimodal_alignment.baselines.train_supervised \
  --master "$MASTER" --out-dir "$OUT" --label-col "$LABEL_COL" --fold-col fold_full \
  --modality-dropout-p "$P" --dropout-modalities "$NATIVE" --test-drop-modalities "$NATIVE" \
  --batch-size 64 --num-workers 12 --lr 3e-4 --weight-decay 1e-4 --max-epochs 60 --patience 8 \
  --d-model 256 --n-layers 4 --n-heads 8 --seed "$SEED" --resume $EXTRA
