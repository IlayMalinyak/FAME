#!/bin/bash
# BINARITY, 3 SEEDS, with the zi_tx AUX TOKEN FIXED — and the old no-aux arm kept
# alongside so the fix is measured rather than asserted.
#
# WHY THIS RUN EXISTS. The published binarity ladder (`binarity_unified/`,
# 2026-07-27, seed 42 only) reported zi_tx ~= frozen_tx: ROC AUC 0.9273 vs 0.9288
# on unified_cs, i.e. "the alignment is neutral under a strong frozen head". That
# reading was not safe, for two independent reasons:
#
#   1. 🚨 zi_tx WAS THE ONLY ARM WITHOUT THE 13-d AUX. binarity_finetune's
#      ZiTransformer took `aux` and used it ONLY for the batch size -- verified
#      directly: randomising aux moved its output by exactly 0.0. Meanwhile
#      zi_flat concatenates store.aux for zi_xgb, frozen_flat carries it for
#      frozen_xgb, and DualStreamBackbone consumes it for frozen_tx/unfrozen_tx.
#      RUWE and parallax are 2 of the 8 gaia_aux columns and the astrometric /
#      sb1 / wide channels are astrometry-driven, so this is the worst task to
#      withhold it on -- and the handicap pushes the SAME way as the "alignment
#      is neutral" reading, so a no-aux run cannot separate them.
#   2. SINGLE SEED. A ~0.001 ROC gap against no seed spread is undecidable; the
#      bootstrap CI in the summary is over TEST STARS, not seeds, and does not
#      bound seed jitter. This is exactly why the activity/age zi_tx ladder was
#      run at 3 seeds (docs/zi_tx_arm_results.md).
#
# WHAT RUNS. Six arms x 3 seeds. `zi_tx` now carries the aux token; `zi_tx_noaux`
# is the pre-2026-08-10 arm, bit-identical by construction (no aux_proj is built,
# so the parameter creation order and every torch.manual_seed draw after it are
# unchanged). train_tx_cls re-seeds per arm, so arm ORDER does not perturb
# anything and `zi_tx_noaux` at seed 42 must REPRODUCE the published `zi_tx` row
# (ROC 0.927330 on unified_cs). The collector asserts that and says so loudly if
# it drifts. The aux token costs +5,376 params (13x384+384) against a 2.26M input
# projection, so it does not create a new parameter-matching confound.
#
# Every other flag is byte-copied from cluster/recon_cov1_binarity.sbatch stage 1
# (the run that produced binarity_unified/). Change one and the rows stop being
# comparable to the published ladder.
#
# Submit from a LOGIN node:
#   sbatch cluster/binarity_unified_ziaux_3seed.sbatch
#   # the all-negatives variant (one knob, per binarity_unified_allneg.sbatch).
#   # ⚠️ the sentinel is a number LARGER than the negative pool, not 0 -- 0 means
#   # zero training negatives and kills the job in XGBoost. See the guard below.
#   MAX_TRAIN_NEG=100000000 OUT_TAG=_allneg sbatch cluster/binarity_unified_ziaux_3seed.sbatch
#SBATCH --job-name=binarity_ziaux_3seed
#SBATCH --account=cycle2_iit_perets_prj
#SBATCH --partition=power-gpu
#SBATCH --qos=spot_320
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --array=0-2
#SBATCH --open-mode=append
#SBATCH --output=/home/users/%u/logs/%x-%A_%a.out
#SBATCH --error=/home/users/%u/logs/%x-%A_%a.err
#SBATCH --mail-type=NONE

set -uo pipefail

MULTIDESA_DIR="/home/ilay.kamai/work/MultiDESA"
RUN_DIR="${1:-${RUN_DIR:-${MULTIDESA_DIR}/multimodal_alignment/logs/align_perceiver_min1_recon1pass_cov1_galahabund_keplernewprot_pat60_s1}}"
[ -d "$RUN_DIR" ] || { echo "[sbatch] FATAL: RUN_DIR does not exist: $RUN_DIR" >&2; exit 1; }
RAW="${RUN_DIR}/binarity_raw_tokens_v3.npz"
[ -f "$RAW" ] || { echo "[sbatch] FATAL: missing raw-token cache $RAW" >&2; exit 1; }

# Same three seeds as the activity/age ladder, one array task each so a spot
# preemption costs one seed rather than the sweep.
SEEDS=(42 0 1)
SEED="${SEEDS[${SLURM_ARRAY_TASK_ID:-0}]}"

# Negative-sampling knobs. Defaults reproduce binarity_unified/ exactly; the
# allneg variant RAISES the cap past the pool size (see binarity_unified_allneg.sbatch).
#
# 🐞 2026-08-10: this block used to document the allneg variant as
# `MAX_TRAIN_NEG=0`, and job 176776 was submitted that way. It is NOT "uncapped":
# binarity_unified.py:411 does
#     n_tr_neg = min(len(cs_train_pool), neg_ratio*len(train_pos), max_train_neg)
# so 0 wins the min and the run trains on ZERO negatives. All three seeds died in
# XGBoost with "Invalid classes inferred from unique values of `y`. Expected: [0],
# got [1.]" after ~7 min of cache loading, leaving empty
# binarity_unified_ziaux_allneg/seed*/predictions/ dirs behind.
# The sentinel for "no cap" is a number bigger than the pool (~187,735 confident
# singles, ~981,060 permitted by --neg-ratio 10), which is why
# binarity_unified_allneg.sbatch defaults to 100000000 -- and guards. Same guard
# here now, so the mistake costs a login-node second instead of a GPU allocation.
MAX_TRAIN_NEG="${MAX_TRAIN_NEG:-60000}"
case "$MAX_TRAIN_NEG" in ''|*[!0-9]*)
  echo "[sbatch] FATAL: MAX_TRAIN_NEG must be a non-negative integer, got '$MAX_TRAIN_NEG'" >&2
  exit 1;; esac
if [ "$MAX_TRAIN_NEG" -lt 60000 ]; then
  echo "[sbatch] FATAL: MAX_TRAIN_NEG=${MAX_TRAIN_NEG} is below the published cap (60000)." >&2
  echo "         min() makes this the binding cap, and 0 means ZERO training" >&2
  echo "         negatives, not 'uncapped'. For the allneg variant pass a number" >&2
  echo "         larger than the negative pool, e.g. MAX_TRAIN_NEG=100000000." >&2
  exit 1
fi
MAX_TEST_NEG="${MAX_TEST_NEG:-20000}"
OUT_TAG="${OUT_TAG:-}"
OUT="${RUN_DIR}/binarity_unified_ziaux${OUT_TAG}/seed${SEED}"
mkdir -p "$OUT"

echo "[sbatch] JOB=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0} SEED=${SEED}"
echo "[sbatch] OUT=${OUT}  MAX_TRAIN_NEG=${MAX_TRAIN_NEG} MAX_TEST_NEG=${MAX_TEST_NEG}"

CONTAINER_IMAGE="docker://cr.me-west1.nebius.cloud#i00z74hknkra5ey809/multidesa:v1"
CONTAINER_MOUNTS="/home/ilay.kamai:/home/ilay.kamai,/shared/cycle2_iit_perets_prj:/shared/cycle2_iit_perets_prj"

srun --ntasks=1 --mail-type=NONE \
  --container-image="$CONTAINER_IMAGE" \
  --container-mounts="$CONTAINER_MOUNTS" \
  --export=ALL,PYTHONUNBUFFERED=1 \
  bash -lc "
    set -uo pipefail
    cd ${MULTIDESA_DIR}
    python -c 'import xgboost' 2>/dev/null || pip install --user --quiet xgboost

    python -m multimodal_alignment.evaluation.fine_tune.binarity_unified \
      --run-dir '${RUN_DIR}' --checkpoint best_checkpoint.pt --raw-cache '${RAW}' \
      --channels eclipsing,sb1,sb2,astrometric,wide \
      --arms zi_xgb,zi_tx,zi_tx_noaux,frozen_xgb,frozen_tx,unfrozen_tx \
      --seed ${SEED} \
      --neg-ratio 10 --max-train-neg ${MAX_TRAIN_NEG} --max-test-neg ${MAX_TEST_NEG} \
      --d-model 384 --n-layers 4 --ffn 1536 \
      --max-epochs 80 --patience 10 --batch-size 512 \
      --dump-predictions \
      --out-dir '${OUT}'
    rc=\$?; echo \"[binarity-ziaux seed ${SEED}] exit: \$rc\"; exit \$rc
  "
RC=$?
echo "[sbatch] binarity_ziaux_3seed seed=${SEED} exit code: ${RC}"
if [ "$RC" -eq 0 ]; then
  echo "[sbatch] when all 3 seeds are done:"
  echo "  PYTHONPATH=. python analysis/collect_binarity_ziaux.py --run-dir ${RUN_DIR}"
fi
exit $RC
