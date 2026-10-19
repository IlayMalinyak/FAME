#!/bin/bash
# P1 -- the MISSING CELLS of the fine-tune ladder: a STRONG head on UNALIGNED z_i.
#
# The published ladder on this encoder is
#     zi_xgb      weak head, unaligned input
#     frozen_xgb  weak head, aligned input
#     frozen_tx   STRONG head, aligned input
#     unfrozen_tx STRONG head, ADAPTED input
# so "frozen_tx (0.816) > zi_xgb (0.814)" changes TWO things at once -- the head
# and the alignment -- and cannot on its own establish that the alignment carries
# representational content. This job fills the empty cell:
#
#   zi_tx              the frozen_tx head, pointed at raw z_i. Only the INPUT
#                      changes. If it lands on frozen_tx, the alignment is a
#                      compression/interface convenience under a strong head,
#                      not a representational gain.
#   zi_unfrozen_equiv  a raw-z_i transformer with unfrozen_tx's TRAINABLE PARAM
#                      BUDGET, spent on depth/width instead of on the alignment
#                      backbone. Separates "fine-tuning anything helps" from
#                      "adapting the alignment specifically helps".
#
# 🚨 WHY ALL FOUR TRANSFORMER ARMS RE-RUN AT 3 SEEDS, not just the two new ones.
# The question this job has to answer is "is zi_tx within SEED SPREAD of
# frozen_tx". The published frozen_tx / unfrozen_tx numbers are SINGLE SEED (42),
# so they carry no spread and that comparison would be undecidable -- a 0.002 gap
# against an unknown error bar means nothing. Re-running them at the same three
# seeds costs little (the backbone is frozen for three of the four arms) and is
# the only way the takeaway is a measurement rather than an assertion.
# The XGB arms stay pinned at seed 42 on purpose: they are deterministic
# references, and reseeding them would perturb published numbers for no gain.
#
# 🔑 PARAM TARGET IS MEASURED, NOT HARDCODED (--zi-equiv-params 0 = auto).
# age runs a 2-layer head (unfrozen_tx = 4,374,719 trainable) and activity a
# 4-layer one (~5.95M), so one literal would mis-target activity by ~36%. The
# scripts now build the real unfrozen_tx and count it, then SEARCH (n_layers, ffn)
# to match -- see age_transformer.zi_equiv_config / unfrozen_tx_n_trainable.
#
# ⚠️ zi_tx is NOT parameter-matched to frozen_tx and must never be reported as if
# it were: raw z_i widths differ per modality (768/2048/1024/512/512/1024) so each
# needs its own Linear -> 1,512,448 params of input projection against frozen_tx's
# 66,048 shared_proj+res_proj. The TRUNK is matched (1,583,365 vs 1,584,645, 0.1%);
# the interface is not. `n_in_proj_params` is emitted per row so the table carries
# it. That asymmetry runs AGAINST the alignment, so a zi_tx LOSS is a safe read
# and a zi_tx WIN is the confounded direction.
#
# Submit from a LOGIN node:
#   sbatch cluster/zi_tx_ladder.sbatch
#SBATCH --job-name=zi_tx_ladder
#SBATCH --account=cycle2_iit_perets_prj
#SBATCH --partition=power-gpu
#SBATCH --qos=spot_320
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=12:00:00
#SBATCH --array=0-2
#SBATCH --open-mode=append
#SBATCH --output=/home/users/%u/logs/%x-%A_%a.out
#SBATCH --error=/home/users/%u/logs/%x-%A_%a.err
#SBATCH --mail-type=NONE

set -uo pipefail

MULTIDESA_DIR="/home/ilay.kamai/work/MultiDESA"
LOGS="${MULTIDESA_DIR}/multimodal_alignment/logs"
CTRL="${LOGS}/align_perceiver_min1_recon1pass_cov1_galahabund_keplernewprot_pat60_s1"

# 2026-08-28: RUN_DIR/REF_DIR/ARMS/STEPS became positional so this launcher can
# score a SECOND encoder (the alpha=1 arm) on the identical ladder. Every default
# is the control, so `sbatch cluster/zi_tx_ladder.sbatch` with no arguments is
# byte-for-byte the job that produced docs/zi_tx_arm_results.md.
RUN_DIR="${1:-${RUN_DIR:-${CTRL}}}"
[ -d "$RUN_DIR" ] || { echo "[sbatch] FATAL: RUN_DIR does not exist: $RUN_DIR" >&2; exit 1; }
# REF_DIR is the source of the raw z_i caches ONLY; never written to.
REF_DIR="${2:-${REF_DIR:-${CTRL}}}"

# One array task per SEED so a spot preemption loses one seed, not the sweep.
SEEDS=(42 0 1)
SEED="${SEEDS[${SLURM_ARRAY_TASK_ID:-0}]}"

# All four transformer arms; the XGB references already exist at seed 42 and are
# NOT re-run (see the note above).
TX_ARMS="${3:-frozen_tx,unfrozen_tx,zi_tx,zi_unfrozen_equiv}"

# 4th positional: which of the three benchmark steps to run, comma-separated.
# Only `age_tars` feeds tab:age_main, so a table-only rerun is a third of the cost.
STEPS="${4:-age_tars,age_gyro,activity}"
case ",${STEPS}," in *,age_tars,*)  DO_AGE_TARS=1 ;; *) DO_AGE_TARS=0 ;; esac
case ",${STEPS}," in *,age_gyro,*)  DO_AGE_GYRO=1 ;; *) DO_AGE_GYRO=0 ;; esac
case ",${STEPS}," in *,activity,*)  DO_ACTIVITY=1 ;; *) DO_ACTIVITY=0 ;; esac
if [ $((DO_AGE_TARS+DO_AGE_GYRO+DO_ACTIVITY)) -eq 0 ]; then
  echo "[sbatch] FATAL: STEPS='${STEPS}' selects nothing (age_tars|age_gyro|activity)." >&2
  exit 1
fi

OUT="${RUN_DIR}/zi_tx_ladder/seed${SEED}"
mkdir -p "$OUT"

# --- identical-input guarantee ------------------------------------------- #
# The caches hold FROZEN upstream per-modality encoder outputs and are encoder
# INDEPENDENT (the checkpoint is read only for mod_dims/aux_dim), so linking them
# from the control is the strongest available statement that both arms saw the
# same stars in the same order. Only ever creates a link; never overwrites.
NEED=""
[ "$DO_AGE_TARS" -eq 1 ] && NEED="$NEED age_raw_tokens_tars.npz"
[ "$DO_AGE_GYRO" -eq 1 ] && NEED="$NEED age_raw_tokens_gyro.npz"
[ "$DO_ACTIVITY" -eq 1 ] && NEED="$NEED activity_raw_tokens.npz"
for n in $NEED; do
  f="${RUN_DIR}/${n}"
  if [ ! -e "$f" ]; then
    [ -e "${REF_DIR}/${n}" ] || { echo "[sbatch] FATAL: no ${n} in RUN_DIR or REF_DIR" >&2; exit 1; }
    ln -s "${REF_DIR}/${n}" "$f" && echo "[sbatch] linked cache <- ${REF_DIR}/${n}"
  fi
  echo "[sbatch] cache ${n}: $(readlink -f "$f")"
done

echo "[sbatch] JOB=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0} SEED=${SEED}"
echo "[sbatch] RUN_DIR=${RUN_DIR}"
echo "[sbatch] REF_DIR=${REF_DIR}  ARMS=${TX_ARMS}  STEPS=${STEPS}"
echo "[sbatch] OUT=${OUT}"

CONTAINER_IMAGE="docker://cr.me-west1.nebius.cloud#i00z74hknkra5ey809/multidesa:v1"
CONTAINER_MOUNTS="/home/ilay.kamai:/home/ilay.kamai,/shared/cycle2_iit_perets_prj:/shared/cycle2_iit_perets_prj"

srun --ntasks=1 --mail-type=NONE \
  --container-image="$CONTAINER_IMAGE" \
  --container-mounts="$CONTAINER_MOUNTS" \
  --export=ALL,PYTHONUNBUFFERED=1,AGE_STORE_ON_GPU=1 \
  bash -lc "
    set -uo pipefail
    cd ${MULTIDESA_DIR}
    python -c 'import xgboost' 2>/dev/null || pip install --user --quiet xgboost
    rc_all=0

    if [ ${DO_AGE_TARS} -eq 1 ]; then
    echo '########## [1/3] AGE -- full TARS benchmark ##########'
    # Flags copied verbatim from cluster/age_full_benchmark_astro.sbatch (the run
    # that produced age_full_benchmark_tars) except --arms/--seed/--out-dir.
    python -m multimodal_alignment.evaluation.fine_tune.age_gyro_benchmark \
      --run-dir '${RUN_DIR}' \
      --checkpoint best_checkpoint.pt \
      --raw-cache '${RUN_DIR}/age_raw_tokens_tars.npz' \
      --full-ages --gaia-aux --kinematics-aux \
      --arms ${TX_ARMS} \
      --split-mode full_cal --min-age-myr 50 \
      --seed ${SEED} \
      --zi-equiv-params 0 \
      --d-model 256 --n-layers 2 --n-heads 8 --ffn 1024 \
      --batch-size 1024 --max-epochs 120 --patience 12 \
      --extract-batch-size 256 --num-workers 8 \
      --out-dir '${OUT}/age_full_benchmark_tars'
    rc=\$?; echo \"[zi-ladder age-tars] exit: \$rc\"; [ \$rc -ne 0 ] && rc_all=\$rc
    fi

    if [ ${DO_AGE_GYRO} -eq 1 ]; then
    echo '########## [2/3] AGE -- gyro benchmark ##########'
    python -m multimodal_alignment.evaluation.fine_tune.age_gyro_benchmark \
      --run-dir '${RUN_DIR}' \
      --checkpoint best_checkpoint.pt \
      --raw-cache '${RUN_DIR}/age_raw_tokens_gyro.npz' \
      --gaia-aux --kinematics-aux \
      --arms ${TX_ARMS} \
      --seed ${SEED} \
      --zi-equiv-params 0 \
      --d-model 256 --n-layers 2 --n-heads 8 --ffn 1024 \
      --batch-size 1024 --max-epochs 120 --patience 12 \
      --extract-batch-size 256 --num-workers 8 \
      --out-dir '${OUT}/age_gyro_benchmark'
    rc=\$?; echo \"[zi-ladder age-gyro] exit: \$rc\"; [ \$rc -ne 0 ] && rc_all=\$rc
    fi

    if [ ${DO_ACTIVITY} -eq 1 ]; then
    echo '########## [3/3] ACTIVITY -- full + clean, noew ##########'
    # Flags from cluster/recon_cov1_activity.sbatch (which produced
    # activity_xgb_noew). NOTE n-layers 4 here, not 2 -- activity's published head
    # is deeper, which is exactly why the param target is measured per task.
    # --split both = the 'full' (n_test 60,412) and 'clean' splits in one pass.
    python -m multimodal_alignment.evaluation.fine_tune.activity_xgb \
      --run-dir '${RUN_DIR}' \
      --checkpoint best_checkpoint.pt \
      --raw-cache '${RUN_DIR}/activity_raw_tokens.npz' \
      --split both \
      --arms ${TX_ARMS} \
      --seed ${SEED} \
      --zi-equiv-params 0 \
      --modality-dropout-p 0.3 --dropout-modality lamost \
      --d-model 256 --n-layers 4 --ffn 1024 \
      --max-epochs 80 --patience 10 --batch-size 512 \
      --lr-head 5e-4 --lr-backbone 5e-5 \
      --out-dir '${OUT}/activity_xgb_noew'
    rc=\$?; echo \"[zi-ladder activity] exit: \$rc\"; [ \$rc -ne 0 ] && rc_all=\$rc
    fi

    echo \"[inner] worst exit code: \$rc_all\"; exit \$rc_all
  "
RC=$?
echo "[sbatch] zi_tx_ladder seed=${SEED} exit code: ${RC}"
if [ "$RC" -eq 0 ]; then
  echo "[sbatch] when all 3 seeds are done:"
  echo "  python analysis/collect_zi_tx_ladder.py --run-dir ${RUN_DIR}"
fi
exit $RC
