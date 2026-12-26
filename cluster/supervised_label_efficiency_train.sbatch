#!/bin/bash
# Supervised end-to-end arm of the probe ladder, every target at every rung. Step 2 of 2
# (step 1 = cluster/supervised_label_efficiency_prepare.sbatch). Model and recipe: d256 x 4 layers, batch 64, lr 3e-4,
# 20,000-step budget, eval every 50, patience 60 evals, cal fold inside n, 3 repeats = probe draws 0-2 of probe seed 0.
# Stars = the sky-test draws of probe_leakfree/abl_astroall; rungs = every rung of that ladder.
#   TASK=teff sbatch cluster/supervised_label_efficiency_train.sbatch     array t -> n = N_GRID[t / 3], rep = t % 3
#   arrays: teff logg feh 0-32, age 0-29, activity vsini 0-26; resubmit the same line to resume
#
# Site settings: edit the partition (and add --account/--qos if your site needs them). Container: set FAME_CONTAINER (see cluster/env.sh).
#SBATCH --partition=<your-partition>
#SBATCH --job-name=sup_le_train
#SBATCH --array=0-32
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=100G
#SBATCH -t 12:00:00
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/cluster/env.sh"
SWEEP="$FAME_OUT/multimodal_alignment/logs/supervised_label_efficiency/sky_astroall"
TASK="${TASK:?TASK=teff|logg|feh|age|activity|vsini}"
case "$TASK" in
  teff|logg|feh) STREAM=catalog; LABEL_COL="$TASK";;
  age)      STREAM=age;      LABEL_COL=log_age_Gyr;;
  activity) STREAM=activity; LABEL_COL=logRpHKcl;;
  vsini)    STREAM=vsini;    LABEL_COL=log_vsini;;
  *) echo "[fatal] unknown TASK $TASK" >&2; exit 1;;
esac
N_GRID=(50 100 200 500 1000 2000 5000 10000 20000 50000 100000); N_REPS=3
T="${SLURM_ARRAY_TASK_ID:-0}"
N_TRAIN="${N_GRID[$((T / N_REPS))]}"; REP="$((T % N_REPS))"
SUB="${SWEEP}/probe_subsamples_${STREAM}_seed0.npz"; PROBESET="${SWEEP}/probeset_master_${STREAM}.parquet"
OUT_DIR=$(printf "%s/%s_paired_step20000_e50_p60/n%06d_rep%d" "$SWEEP" "$TASK" "$N_TRAIN" "$REP")
MASTER="${OUT_DIR}/master.parquet"
for p in "$SUB" "$PROBESET"; do [ -f "$p" ] || { echo "[fatal] missing $p" >&2; exit 1; }; done
mkdir -p "$OUT_DIR"
echo "[sup_le_train] JOB=${SLURM_ARRAY_JOB_ID:-none}_${T} TASK=${TASK} n_train=${N_TRAIN} rep=${REP} OUT=${OUT_DIR}"
fame_run bash -lc "set -uo pipefail; cd $R && export OMP_NUM_THREADS=4 FAME_SKY_SPLIT=$FAME_OUT/cache_splits/sky_v1 && \
    python -m multimodal_alignment.baselines.build_probe_fold_master --subsamples ${SUB} --target ${TASK} --n-train ${N_TRAIN} --rep ${REP} --probeset-master ${PROBESET} --label-col ${LABEL_COL} --out ${MASTER} --cal-frac 0.15 --split-seed 0 && \
    python -m multimodal_alignment.baselines.train_supervised --master ${MASTER} --out-dir ${OUT_DIR} --label-col ${LABEL_COL} --fold-col fold_le \
      --batch-size 64 --num-workers 14 --lr 3e-4 --weight-decay 1e-4 --max-steps 20000 --eval-every-steps 50 --patience-evals 60 \
      --d-model 256 --n-layers 4 --n-heads 8 --seed ${REP} --resume"
RC=$?; echo "[sup_le_train] ${TASK} n=${N_TRAIN} rep=${REP} exit ${RC} $(date -Is)"; exit "$RC"
