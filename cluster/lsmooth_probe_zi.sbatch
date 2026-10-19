#!/bin/bash
# L_smooth frozen-probe sweep WITH the pre-alignment z_i baseline on every panel.
#
# WHAT THIS RUNS. Ridge learning curves over the 144,974-star probe set for the
# three L_smooth arms (control s1 / ablation s1_nosmooth / seed-twin s2), plus
# the z_i reference, at n_train = 50 ... 100,000 with 10 subsample draws each.
# Then re-aggregates and replots. ~1h50m wall.
#
# 🔑 STEP 0 IS THE POINT OF THIS FILE. `zi_pca` used to come from PER-TASK
# raw-token caches that existed only for age/activity/vsini, so Teff / log g /
# [Fe/H] / plx / RUWE had NO baseline curve -- blank by construction, not by
# choice. Their union covers just 66% of the probe stars and they were built on
# different star universes, so stitching them would mix provenance across panels
# of the SAME figure. dump_probe_zi_tokens.py builds ONE cache over the probe's
# own stars; the probe now reads it for every target.
#   - it is CPU/IO only (~95 s): mode="aligned" reads PRECOMPUTED encoder caches,
#     so record["modalities"][mod] IS z_i. No encoder forward, no GPU.
#   - verified equivalent to the old caches on shared stars: max|diff| 1.95e-3
#     (2^-9) / 2.44e-4 (2^-12) = float16 ULPs. Old caches are float16, this is
#     float32; `aux` is bit-identical. [[apples_to_apples_baselines]]
#   - idempotent: skipped if probe_raw_tokens.npz already exists (--force to redo)
#
# ⚠️ THE JOB IS CPU-BOUND. `--gres=gpu:1` is a scheduling artifact of the
# power-gpu partition, not a requirement -- the sweep is ridge/SVD on numpy and
# the z_i dump is cache reads. Nothing here touches CUDA.
#
# ⚠️ `--targets` CANNOT DROP THE CATALOG PARAMETERS. build_targets() adds teff,
# logg, feh, plx and RUWE unconditionally; --targets only gates
# age/logprot/activity/vsini/binarity. So all 8 targets run regardless, which is
# most of the wall time (the catalog ones have ~145k labelled stars and reach
# n=100,000 on shared64). Not a bug -- do not "fix" it by passing fewer targets
# and expect it to be faster.
#
# 🔑 THE RE-AGGREGATE STEP IS NOT OPTIONAL. The sweep's own summary is a MEAN
# over repeats; a single blown ridge fit destroys it -- at n=50 on the 1,536-d
# view one logg fit returned R2 = -7745, dragging that row to -773 and flattening
# the whole panel. reaggregate_probe_summary.py redoes it as median + scaled MAD
# and drops rows with n_train < dim/3. Always run it before plotting.
#
# The supervised (`sup_embed`) curve is NOT drawn: pass --show-sup to the plot
# script if you want it. It exists only for age/activity/vsini, and with the
# native modality present those labels are self-measured (activity IS a LAMOST
# Ca II H&K measurement; vsini comes from APOGEE/GALAH), so on this figure it
# reads as a cross-modal result that was never run. Values stay in the CSV.
#
# Submit from a LOGIN node:
#     sbatch cluster/lsmooth_probe_zi.sbatch
#
#SBATCH --job-name=lsmooth_probe_zi
#SBATCH --account=cycle2_iit_perets_prj
#SBATCH --partition=power-gpu
#SBATCH --qos=spot_320
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=06:00:00
#SBATCH --open-mode=append
#SBATCH --output=/home/users/%u/logs/%x-%j.out
#SBATCH --error=/home/users/%u/logs/%x-%j.err
#SBATCH --mail-type=NONE

set -uo pipefail

MULTIDESA_DIR="/home/ilay.kamai/work/MultiDESA"
STEM="align_perceiver_min1_recon1pass_cov1_galahabund_keplernewprot_pat60"
RUN_DIR="${RUN_DIR:-${MULTIDESA_DIR}/multimodal_alignment/logs/${STEM}_s1}"
OUT_DIR="${OUT_DIR:-${RUN_DIR}/lsmooth_probe_fulllatent}"
ZI_CACHE="${RUN_DIR}/probe_raw_tokens.npz"

TARGETS="${TARGETS:-age,activity,vsini}"
VIEWS="${VIEWS:-shared64,full_latent1536}"
REPEATS="${REPEATS:-10}"
FORCE_ZI="${FORCE_ZI:-0}"

# 🐞 The features the probe reads. features_permod/ carries the per-modality
# blocks the 1,536-d view needs; the pooled-only features/ file cannot build it
# (`pooled_residual` there is a masked MEAN over the 6 modalities, NOT the
# concat). [[features_pooled_is_a_mean]]
if [ ! -f "${RUN_DIR}/features/features_test.npz" ]; then
  echo "[sbatch] FATAL: no features_test.npz under ${RUN_DIR}/features" >&2
  exit 1
fi

CONTAINER_IMAGE="docker://cr.me-west1.nebius.cloud#i00z74hknkra5ey809/multidesa:v1"
CONTAINER_MOUNTS="/home/ilay.kamai:/home/ilay.kamai,/shared/cycle2_iit_perets_prj:/shared/cycle2_iit_perets_prj"

echo "[sbatch] JOB=${SLURM_JOB_ID} RUN=${RUN_DIR}"
echo "[sbatch] TARGETS=${TARGETS} VIEWS=${VIEWS} REPEATS=${REPEATS}"

srun --ntasks=1 --mail-type=NONE \
  --container-image="$CONTAINER_IMAGE" \
  --container-mounts="$CONTAINER_MOUNTS" \
  --export=ALL,PYTHONUNBUFFERED=1 \
  bash -lc "
    set -uo pipefail
    cd ${MULTIDESA_DIR}

    echo '########## 0/3  z_i over the PROBE star set ##########'
    if [ -f '${ZI_CACHE}' ] && [ '${FORCE_ZI}' != '1' ]; then
      echo '[inner] ${ZI_CACHE} exists -- skipping (FORCE_ZI=1 to rebuild)'
    else
      python3 -u analysis/dump_probe_zi_tokens.py --run-dir '${RUN_DIR}'
      rc=\$?; [ \$rc -ne 0 ] && { echo \"[inner] dump_probe_zi exit \$rc\"; exit \$rc; }
    fi

    echo '########## 1/3  ridge learning-curve sweep ##########'
    python3 -u analysis/probe_lsmooth_learning_curve.py \
      --targets ${TARGETS} --views ${VIEWS} \
      --repeats ${REPEATS} --out '${OUT_DIR}'
    rc=\$?; [ \$rc -ne 0 ] && { echo \"[inner] probe exit \$rc\"; exit \$rc; }

    echo '########## 2/3  re-aggregate (median + MAD + dof floor) ##########'
    python3 analysis/reaggregate_probe_summary.py '${OUT_DIR}'
    rc=\$?; [ \$rc -ne 0 ] && { echo \"[inner] reaggregate exit \$rc\"; exit \$rc; }

    echo '########## 3/3  figures ##########'
    for v in \$(echo ${VIEWS} | tr ',' ' '); do
      python3 analysis/plot_lsmooth_probe_panels.py \
        --summary '${OUT_DIR}/learning_curve_summary.csv' \
        --outdir '${OUT_DIR}' --view \$v
    done
    rc=\$?; echo \"[inner] plot exit code: \$rc\"; exit \$rc
  "
RC=$?
# rc captured INSIDE the bash -lc and re-exited: a trailing `echo` makes the
# shell exit with the ECHO's status, which is how 21 sbatches reported exit 0
# for failed jobs (2026-07-29). [[feedback_sbatch_exit_masking]]
echo "[sbatch] lsmooth_probe_zi exit code: ${RC}"
if [ "$RC" -eq 0 ]; then
  echo "[sbatch] summary -> ${OUT_DIR}/learning_curve_summary.csv"
  echo "[sbatch] figures -> multimodal_alignment/plots/final_figs_${STEM#align_}_s1/"
fi
exit $RC
