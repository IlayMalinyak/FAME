#!/bin/bash
# How much do the multimodal tokens actually buy? Conditioning ablation at FIXED capacity.
#
# THE QUESTION. Every number we have quoted for the spectral flow (APOGEE RMSE ~= noise floor,
# GALAH 1.7x floor) is an ABSOLUTE error with no reference. An absolute RMSE cannot tell you how
# much of the reconstruction came from the conditioning and how much came from the fact that
# stellar spectra all look alike -- a model that memorized ONE mean spectrum already gets most of
# the pixels right. So we train the same architecture, same data, same schedule, with the
# conditioning progressively removed, and read the answer off the gap:
#
#   full      256-d cross-modal latent + presence + log SNR   <- the real model
#   params    teff, logg, [Fe/H] only (zeroed latent)         <- THE HARD NULL. A stellar spectrum
#                                                                is largely DETERMINED by its
#                                                                atmosphere, so most of what any
#                                                                conditioning buys is really just
#                                                                bulk parameters. R2(full)-R2(params)
#                                                                is what the multimodal tokens add
#                                                                BEYOND them -- the only part that
#                                                                could be element-specific. Direct
#                                                                test of the AGOP prediction that
#                                                                generated n-capture lines merely
#                                                                ride on feh/alpha.
#   both      latent + presence + SNR + teff,logg,feh         <- THE NESTED TEST. `full` vs `params`
#                                                                is NON-nested: when they tie (they
#                                                                do -- params WINS, R2 0.703/0.652 vs
#                                                                full 0.652/0.548) that only says the
#                                                                latent is a lossy ESTIMATOR of the
#                                                                bulk parameters, NOT that it carries
#                                                                nothing else. Only R2(both)-R2(params)
#                                                                isolates the increment. Costs +3 cond
#                                                                columns = 1,152 weights (0.005%).
#   nolatent  presence + log SNR only (zeroed latent)         <- knows WHICH surveys the star has
#                                                                and how noisy it is, but nothing
#                                                                about THIS star.
#   none      everything zeroed                               <- unconditional p(x); can do no
#                                                                better than the global mean.
#
# The `params` arm uses the SURVEY-NATIVE parameters (ASPCAP / GALAH DR4) -- i.e. ones derived FROM
# the target spectrum. That is deliberate: it makes the null as hard as possible, and they are the
# exact confounds the line test projects out in partial-corr(EW, [X/Fe] | feh, alpha, teff, logg).
# --require-params gates the ~0.24% (apogee) / ~0% (galah) of stars lacking them out of EVERY arm,
# so all four are trained on one star set.
#
# Columns are zeroed AFTER standardization, so cond_dim and the parameter count are IDENTICAL in
# all three arms -- the gap is information, not capacity. The eval reports R2 against the masked
# global-mean train spectrum, which is the zero-information reference every arm is scored on; the
# token contribution is R2(full) - R2(nolatent).
#
# ALSO NEW: --min-medflux 0.90 gates broken-continuum spectra out of train, val AND test. GALAH
# ships ~1.3% of stars whose continuum normalization failed (median flux as low as 0.65 where it
# should be 1). They are not hard stars, they are corrupt ones, and they were running the show:
# ONE star carried 19% of the pooled squared error and 50% of sum z^2; they are 12x enriched among
# APOGEE-present cool giants, which is the entire origin of the "cool-giant underfit" that
# flow_galah_v2 was built to fix (v2 duly changed nothing). Excluding them, GALAH's APOGEE-present
# ratio falls 2.13x -> 1.16x and the global std(z) 1.38 -> 0.88.
#
# BECAUSE THE GATE CHANGES THE TRAINING SET, every arm is retrained here -- including `full`. Do
# NOT compare these numbers to the ungated v1/v2 runs (apples-to-apples rule); compare within this
# sweep. Capacity is v1's (dim 384 / depth 8 / 60 ep) for all six runs, and v1's ckpts/evals are
# untouched (tag = _c<mode>).
#
# GOTCHA (cost one full sweep, 2026-07-11): the `params` block is standardized on TRAIN, and the
# ~0.2% of stars with no native parameters carry NaN. With a plain .mean()/.std() a single NaN row
# makes mu NaN, makes (P-mu)/sd NaN for EVERY star, and nan_to_num then zeroes the WHOLE block --
# so the arm trains as `none`, converges happily, and reports the unconditional null under the
# `params` name (ONE missing galah star did this). Fixed with nanmean/nanstd; flow_apogee.py now
# hard-fails on an all-zero c for any arm but `none`. Always check the `nonzero cols` print.
#
# THE CONDITIONING WAS BROKEN FOR THE `c` SWEEP (2026-07-12). build_flow_data.py MEAN-POOLED the
# residual tokens across the 5 other modalities. A residual token is by construction what is UNIQUE
# to its modality, and it is 192 of the 256 latent dims (shared is only 64) -- so the mean was
# smearing 75% of the conditioning together. Every probe/fine-tune in this repo instead does
# concat(masked-mean(shared), concat_m(residual_m)); the flow was the lone deviant. Rebuilt by
# build_flow_cond.py -> cond_concat.npy (1030-d), same stars/order/split (asserted). What it buys,
# ridge(cond -> params) test R2 on [Fe/H]: apogee 0.628 -> 0.794, galah 0.571 -> 0.656. [Fe/H] is
# THE driver of line depth, and the `full` arm's [Fe/H] deficit vs the `params` oracle is exactly
# what made it lose. So the whole `c` sweep is measured on a crippled c and is SUPERSEDED.
#
# Usage (from a LOGIN node), 10 jobs, on the REBUILT conditioning:
#   for t in apogee galah; do for m in full both params nolatent none; do
#     sbatch cluster/flow_cond_ablation.sbatch $t $m; done; done
# All five arms are re-run: cond_dim changes 262 -> 1030, so the cemb Linear grows by ~295k weights
# (1.3% of 22.9M) and the OLD arms are no longer capacity-matched to the new ones. Reusing them
# would be exactly the apples-to-apples violation that has already bitten this experiment twice.
# To reproduce the old (broken) sweep: SWEEP=c CONDFILE=cond.npy sbatch ...
#SBATCH --job-name=flow_condabl
#SBATCH --account=cycle2_iit_perets_prj
#SBATCH --partition=power-gpu
#SBATCH --qos=spot_320
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --open-mode=append
#SBATCH --output=/home/users/%u/logs/%x-%j.out
#SBATCH --error=/home/users/%u/logs/%x-%j.err
#SBATCH --mail-type=NONE

set -uo pipefail
TARGET="${1:-apogee}"
MODE="${2:-full}"
EPOCHS="${EPOCHS:-60}"
BATCH="${BATCH:-64}"
DEPTH="${DEPTH:-8}"          # v1 capacity, matched across all arms
DIM="${DIM:-384}"
NSAMP="${NSAMP:-32}"
CALVAL="${CALVAL:-800}"
MINMED="${MINMED:-0.90}"
PCOLS="${PCOLS:-teff,logg,feh}"
SWEEP="${SWEEP:-k}"          # tag prefix. `c` = the OLD cond.npy sweep (mean-pooled residuals);
                             # `k` = this one, on cond_concat.npy. Keep them apart -- they are not
                             # comparable and must never share a tag.
CONDFILE="${CONDFILE:-cond_concat.npy}"
REQPAR="${REQPAR:-0}"        # 0 -> the ~0.2% of stars with no native params are imputed to the
                             # train mean (nanmean/nanstd; see the GOTCHA above). Star set is then
                             # identical across all arms, which is what the comparison needs.
REQ=""; [ "$REQPAR" = "1" ] && REQ="--require-params"

MULTIDESA_DIR="/home/ilay.kamai/work/MultiDESA"
# FLOW_RUN_DIR retargets the flow chain to a different encoder (must match the
# FLOW_RUN_DIR used for build_flow_data / build_flow_cond).
# FLOW_RUN_DIR is MANDATORY -- no default. A defaulted value silently retargeted
# this sweep to align_astro_perceiver_total TWICE (jobs 131721-4 and 132455-64).
# The second time it overwrote all ten recorded arm checkpoints in place,
# destroying the Jul-12 apogee kfull/knolatent/knone originals. Writing to the
# wrong encoder must be a hard failure, never a default.
if [ -z "${FLOW_RUN_DIR:-}" ]; then
  echo "[sbatch] FATAL: FLOW_RUN_DIR is not set." >&2
  echo "  export FLOW_RUN_DIR=${MULTIDESA_DIR}/multimodal_alignment/logs/<exp>" >&2
  echo "  or use: bash scripts/submit_flow_galahabund.sh   (preflights + refuses the old dir)" >&2
  echo "  Do NOT use sbatch --export= on this cluster." >&2
  exit 1
fi
[ -d "$FLOW_RUN_DIR" ] || { echo "[sbatch] FATAL: FLOW_RUN_DIR does not exist: $FLOW_RUN_DIR" >&2; exit 1; }

# Being SET is not enough -- it must be the INTENDED dir. A stale FLOW_RUN_DIR
# exported earlier in the submitting shell passes a set-only check and silently
# retargets the sweep. Refusing the old-encoder dir here (not just in the
# wrapper) is what makes a bare `sbatch` safe.
case "$FLOW_RUN_DIR" in
  *align_astro_perceiver_total*)
    if [ "${ALLOW_OLD_ENCODER:-0}" != "1" ]; then
      echo "[sbatch] FATAL: FLOW_RUN_DIR points at the OLD encoder:" >&2
      echo "           $FLOW_RUN_DIR" >&2
      echo "  Arms written there OVERWRITE the recorded Jul-12 artifacts in place." >&2
      echo "  This has already happened three times (131721-4, 132455-64, 132478-87)." >&2
      echo "  Intended:  .../logs/align_perceiver_min1_recon1pass_cov1_galahabund" >&2
      echo "  Set ALLOW_OLD_ENCODER=1 only if you truly mean the old encoder." >&2
      exit 1
    fi
    echo "[sbatch] WARNING: writing to the OLD encoder dir (ALLOW_OLD_ENCODER=1)";;
esac

# Echo the resolved target LOUDLY and EARLY. Previously the run dir appeared only
# in the final "artifacts ->" line, so a misdirected sweep could not be caught
# until it had already finished and overwritten things.
echo "[sbatch] =========================================================="
echo "[sbatch] FLOW_RUN_DIR = ${FLOW_RUN_DIR}"
echo "[sbatch] DATA         = ${FLOW_RUN_DIR}/flow_${TARGET}"
echo "[sbatch] writing      = ${FLOW_RUN_DIR}/flow_${TARGET}/flow_${SWEEP}${MODE}.pt"
echo "[sbatch] =========================================================="
DATA="${FLOW_RUN_DIR}/flow_${TARGET}"
CONTAINER_IMAGE="docker://cr.me-west1.nebius.cloud#i00z74hknkra5ey809/multidesa:v1"
CONTAINER_MOUNTS="/home/ilay.kamai:/home/ilay.kamai,/shared/cycle2_iit_perets_prj:/shared/cycle2_iit_perets_prj"

run() {
  srun --ntasks=1 --mail-type=NONE \
    --container-image="$CONTAINER_IMAGE" \
    --container-mounts="$CONTAINER_MOUNTS" \
    --export=ALL,PYTHONUNBUFFERED=1 \
    bash -lc "cd ${MULTIDESA_DIR} && $1"
}

if [ ! -f "${DATA}/${CONDFILE}" ]; then
  echo "[sbatch] ERROR: ${DATA}/${CONDFILE} missing — build it first:"
  echo "         python -m multimodal_alignment.generative.build_flow_cond --target ${TARGET}"
  exit 1
fi
echo "[sbatch] ${TARGET} conditioning ablation: mode=${MODE} (tag=_${SWEEP}${MODE}), cond=${CONDFILE}, gate min-medflux=${MINMED}, params=${PCOLS}"

# --data-dir is passed EXPLICITLY. flow_apogee.py used to resolve its own run dir from a
# hardcoded constant, so exporting FLOW_RUN_DIR moved the banner but not the data or the
# checkpoints (three sweeps trained the old encoder under the new encoder's banner).
run "python -m multimodal_alignment.generative.flow_apogee --target ${TARGET} --tag _${SWEEP}${MODE} \
      --data-dir ${DATA} \
      --cond-mode ${MODE} --cond-file ${CONDFILE} --min-medflux ${MINMED} \
      --param-cols ${PCOLS} ${REQ} \
      --epochs ${EPOCHS} --batch-size ${BATCH} --depth ${DEPTH} --dim ${DIM} \
      --cal-val ${CALVAL} --n-samples ${NSAMP}"
RC=$?
echo "[sbatch] flow_condabl ${TARGET}/${MODE} exit: ${RC}"

# POST-RUN PROOF, not a promise. An arm that exits 0 while its artifacts landed under
# another encoder is the exact failure this sweep hit three times; assert the files are
# where this job said they would be, and fail loudly if they are not.
CK="${DATA}/flow_${SWEEP}${MODE}.pt"
EV="${DATA}/flow_eval_${SWEEP}${MODE}.npz"
for f in "$CK" "$EV"; do
  if [ -s "$f" ]; then
    echo "[sbatch] VERIFIED present: $f ($(date -r "$f" -Is))"
  else
    echo "[sbatch] FATAL: expected artifact missing after a clean exit: $f" >&2
    echo "         the arm did NOT write where this job declared it would." >&2
    RC=97
  fi
done
exit "$RC"
