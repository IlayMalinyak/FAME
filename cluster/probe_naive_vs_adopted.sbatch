#!/bin/bash
# FROZEN-RIDGE learning-curve probe: naive VICReg / naive JEPA vs the ADOPTED
# encoder, with the L_smooth ablation and the seed twin along for scale.
#
# WHY A PROBE AND NOT THE FINE-TUNE
# ---------------------------------
# `unfrozen_tx` trains the alignment bottleneck end to end, so it rebuilds
# whatever the alignment loss failed to deposit and two very different
# representations converge. Measured today: naive JEPA's shared space is at
# CHANCE for cross-modal retrieval (R@1 0.0002 vs 0.960) and still came out
# BEST on age after fine-tuning. A ridge cannot do that -- it measures what is
# LINEARLY PRESENT, which is what an objective comparison is supposed to change.
# Same argument the L_smooth ablation reached on 2026-08-01 (|dR2|<=0.013 for
# the fine-tune vs 0.2+ for a ridge on the same encoders).
#
# WHY AN ARRAY AND NOT ONE JOB  🔑
# --------------------------------
# The full grid is ~5 h. `spot_320` has PreemptExemptTime=04:00:00 and
# analysis/probe_lsmooth_learning_curve.py has NO checkpoint/resume -- results
# are written once, at the end. A single 5 h job therefore risks being preempted
# after 4 h, losing everything, requeuing, and repeating forever. That exact
# loop just cost days on jobs 154361/154742.
# So: one array task per target group, each ~20-105 min, all inside the exempt
# window, each writing its OWN csv/json. A preempted task redoes only itself.
#
#   task 0  catalog controls (teff,logg,feh,plx,RUWE)   ~105 min
#   task 1  age                                         ~ 20 min
#   task 2  logprot                                     ~ 20 min
#   task 3  activity                                    ~ 20 min
#   task 4  vsini                                       ~ 20 min
#   task 5  binarity (expands to 5 bin_phys_* channels) ~105 min
#
# ⚠️ The catalog controls are UNCONDITIONAL in the script by default, which is
#    why `--targets age` alone would still cost six targets. `--catalog-targets ''`
#    is what makes the split real. Task 0 is the only one that builds them.
#
# PREREQUISITE: every encoder needs features_permod/features_test.npz over the
# SAME star_ids. Built with:
#   python3 multimodal_alignment/scripts/dump_alignment_features.py \
#     --run-dir <run> --fold test --save-per-modality --no-umap --num-workers 0 \
#     --out-dir <run>/features_permod
# (--num-workers 0 --no-umap deliberately: that script forks a DataLoader and
#  then runs UMAP, the same libgomp-after-fork shape as [[eval_fork_deadlock]].)
#
# Submit from a LOGIN node:
#   sbatch cluster/probe_naive_vs_adopted.sbatch
#   # then merge:  python3 analysis/merge_probe_shards.py <OUT_ROOT>
#
# With a DIFFERENT FAME as `control` (arg 4; args 1-3 keep their defaults):
#   for S in 0 1 2; do
#     sbatch cluster/probe_naive_vs_adopted.sbatch "" $S d256 \
#       align_perceiver_min1_recon1pass_cov1_galahabund_keplernewprot_pat60_s1_alpha1_eps_a1_uni_count10eps
#   done
#SBATCH --job-name=probe_naive
#SBATCH --account=cycle2_iit_perets_prj
#SBATCH --partition=power-gpu
#SBATCH --qos=spot_320
#SBATCH --array=0-5
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=03:30:00
#SBATCH --open-mode=append
#SBATCH --output=/home/users/%u/logs/%x-%A_%a.out
#SBATCH --error=/home/users/%u/logs/%x-%A_%a.err

set -uo pipefail
MULTIDESA_DIR="/home/ilay.kamai/work/MultiDESA"
# Empty = the per-ARM default chosen below (the two arms must NOT share a root).
OUT_ROOT="${1:-}"

# PROBE seed (positional $2, default 0). This is the READOUT seed, not an
# encoder seed: it draws the held-out test fold (once per target) and the
# training subsamples. The script's built-in `_sd` columns are the spread over
# --repeats subsamples WITHIN one fixed test split, so a single run reports no
# test-split variance at all. Submit this sbatch once per seed and aggregate
# across the resulting <tag>_seed<N>/ dirs to get that term.
#   for S in 0 1 2; do sbatch cluster/probe_naive_vs_adopted.sbatch "" $S; done
# NOTE the deltas are PAIRED (all encoders see the same split and the same
# subsamples), so split noise largely cancels in delta_* and shows up much
# more strongly in the absolute per-encoder scores.
PROBE_SEED="${2:-0}"
case "$PROBE_SEED" in ''|*[!0-9]*) echo "[sbatch] FATAL: seed must be an integer, got '$PROBE_SEED'" >&2; exit 1;; esac

# ARM (positional $3, default d256) — WHICH naive width is being probed.
#   d256  the capacity-matched arm (naive d_shared=256, d_res=0) + naive JEPA.
#         6x256 == 6x(64+192) == 1536, so `full_latent1536` is dimension-matched
#         and is the view this arm exists to fill. `shared64` is DROPPED here
#         (64-d adopted vs 256-d naive -> the width guard refuses it).
#   d64   the shared-space-matched arm (naive d_shared=64, d_res=0). Makes
#         `shared64` 64-d on both sides so that view survives -- the whole point.
#         🚩 naive JEPA is EXCLUDED: it is 256-d, and one 256-d encoder in the
#            set is enough to drop `shared64` for everyone. Conversely this arm's
#            full latent is 6x64 = 384, so `full_latent1536` dies here. The two
#            arms are complementary and MUST be probed in separate jobs.
# Both write `naive_vicreg` columns, so plot_lsmooth_probe_panels.py --show-vicreg
# works unchanged -- which is exactly why they need SEPARATE OUT_ROOTs.
ARM="${3:-d256}"
ADOPTED="align_perceiver_min1_recon1pass_cov1_galahabund_keplernewprot_pat60_s1"

# CONTROL_RUN (positional $4, default empty) — swap WHICH FAME checkpoint is the
# `control` arm. Empty keeps the published adopted encoder, so every existing
# invocation reproduces byte for byte. When set, the run gets its own OUT_ROOT
# so the alpha=1 shards can never land on top of the published ones.
# 🔑 SAFE BECAUSE the swapped feature file shares star_ids, `catalog` and the
# finite pattern with the adopted one (verified 2026-08-25: identical keys,
# identical star_ids, catalog allclose, NO column differs in finite pattern,
# all 144,974 rows finite in both). The per-target masks and the sequential
# `rng_master` draws are therefore unchanged, so ablation / seedtwin / zi_pca /
# naive_vicreg / naive_jepa / catalog6 stay byte identical and only `control`
# moves. Re-verify that if you point this at a DIFFERENT dump.
CONTROL_RUN="${4:-}"
# Accept either a bare run NAME or an absolute path, but normalise to the
# name: the prerequisite check below and probe_lsmooth_learning_curve.py
# both resolve encoders as <logs>/<name>, so an absolute path produced
# "<logs>//home/.../logs/<name>/features/..." and every array task died at
# the [FAIL] gate (job 228370, 2026-08-26).
if [ -n "$CONTROL_RUN" ]; then
  case "$CONTROL_RUN" in */*) CONTROL_RUN="$(basename "$CONTROL_RUN")";; esac
fi
case "$ARM" in
  d256) VICREG="align_naive_vicreg_galahabund_keplernewprot_s1"
        JEPA="align_naive_jepa_galahabund_keplernewprot_s1"
        ADD_ENC="naive_vicreg=${VICREG},naive_jepa=${JEPA}"
        PROBE_RUNS="$ADOPTED $VICREG $JEPA"
        DEFAULT_ROOT="${MULTIDESA_DIR}/multimodal_alignment/logs/probe_naive_vs_adopted";;
  d64)  VICREG="align_naive_vicreg_galahabund_keplernewprot_s1_d64"
        JEPA=""
        ADD_ENC="naive_vicreg=${VICREG}"
        PROBE_RUNS="$ADOPTED $VICREG"
        DEFAULT_ROOT="${MULTIDESA_DIR}/multimodal_alignment/logs/probe_naive_vicreg64";;
  *) echo "[sbatch] FATAL: ARM must be d256 or d64, got '$ARM'" >&2; exit 1;;
esac
CTRL_ARG=""
if [ -n "$CONTROL_RUN" ]; then
  CTRL_ARG="--control-run ${CONTROL_RUN}"
  DEFAULT_ROOT="${DEFAULT_ROOT}_$(echo "$CONTROL_RUN" | sed 's/^.*_pat60_s1_//')"
  PROBE_RUNS="${PROBE_RUNS/$ADOPTED/$CONTROL_RUN}"
fi
OUT_ROOT="${OUT_ROOT:-$DEFAULT_ROOT}"
echo "[sbatch] ARM=${ARM}  add-encoders='${ADD_ENC}'"
echo "[sbatch] control=${CONTROL_RUN:-<built-in adopted>}"

# --targets and --catalog-targets per array index. Empty --targets is legal;
# the script errors out only if BOTH end up empty.
case "${SLURM_ARRAY_TASK_ID}" in
  0) TAG=catalog;  TARGETS="";         CATALOG="teff,logg,feh,plx,RUWE";;
  1) TAG=age;      TARGETS="age";      CATALOG="";;
  2) TAG=logprot;  TARGETS="logprot";  CATALOG="";;
  3) TAG=activity; TARGETS="activity"; CATALOG="";;
  4) TAG=vsini;    TARGETS="vsini";    CATALOG="";;
  5) TAG=binarity; TARGETS="binarity"; CATALOG="";;
  *) echo "[sbatch] FATAL: unexpected array index ${SLURM_ARRAY_TASK_ID}" >&2; exit 1;;
esac

OUT="${OUT_ROOT}/${TAG}_seed${PROBE_SEED}"
echo "[sbatch] JOB=${SLURM_JOB_ID} ARRAY=${SLURM_ARRAY_TASK_ID} TAG=${TAG}"
echo "[sbatch] targets='${TARGETS}' catalog='${CATALOG}' probe_seed=${PROBE_SEED}"
echo "[sbatch] OUT=${OUT}"

# Preflight: the probe asserts identical star sets, but a MISSING file just
# falls back to the pooled-only export and silently drops full_latent1536 --
# the one view that is dimension-matched across these architectures.
for R in $PROBE_RUNS; do
  F="${MULTIDESA_DIR}/multimodal_alignment/logs/${R}/features_permod/features_test.npz"
  A="${MULTIDESA_DIR}/multimodal_alignment/logs/${R}/features/features_test.npz"
  if [ -f "$F" ]; then echo "  [ok] permod  ${R}"
  elif [ -f "$A" ]; then echo "  [ok] features ${R} (pooled path)"
  else echo "  [FAIL] no features_test.npz for ${R}" >&2; exit 1; fi
done

CONTAINER_IMAGE="docker://cr.me-west1.nebius.cloud#i00z74hknkra5ey809/multidesa:v1"
CONTAINER_MOUNTS="/home/ilay.kamai:/home/ilay.kamai,/shared/cycle2_iit_perets_prj:/shared/cycle2_iit_perets_prj"

srun --ntasks=1 --mail-type=NONE \
  --container-image="$CONTAINER_IMAGE" \
  --container-mounts="$CONTAINER_MOUNTS" \
  --export=ALL,PYTHONUNBUFFERED=1,OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-32} \
  bash -lc "
    set -uo pipefail
    cd ${MULTIDESA_DIR}
    PYTHONPATH=${MULTIDESA_DIR} python3 analysis/probe_lsmooth_learning_curve.py \
      ${CTRL_ARG} \
      --add-encoders '${ADD_ENC}' \
      --targets '${TARGETS}' \
      --catalog-targets '${CATALOG}' \
      --seed ${PROBE_SEED} \
      --out '${OUT}'
  "
RC=$?
echo "[sbatch] probe_naive ${TAG} exit code: ${RC}"
exit "${RC}"
