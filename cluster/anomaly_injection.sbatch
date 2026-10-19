#!/bin/bash
# Injection-recovery: calibrate the anomaly screen against a KNOWN amplitude.
#
# The six catalogue populations are six anecdotes at six unknown amplitudes, so
# the four density cells at 0.49-0.50 cannot be read as a sensitivity statement:
# we do not know whether the screen missed a large anomaly or correctly reported
# a small one. This injects a controlled displacement into ONE modality's frozen
# z_i for a set of otherwise-ordinary stars and runs the identical screen, so the
# output is a detection curve rather than a verdict.
#
# Three directions per amplitude, three arms:
#   top           inside the populated top-16 PCA subspace of the control z_i
#   null          the orthogonal complement, same number of sigma
#   null_matched  the orthogonal complement, same ABSOLUTE displacement as `top`
# `null` vs `null_matched` separates "the screen ignores unpopulated directions"
# from "one sigma out there is a tiny step" -- on an anisotropic encoder those
# differ by ~100x in norm, and only the matched arm isolates direction.
#
# The array runs the carrier modality of each population family: tess_lc carries
# the four photometric variables, galah carries Li-rich, lamost carries s-process
# (Table~\ref{tab:anomaly_carrier}).
#
#   sbatch cluster/anomaly_injection.sbatch [RUN_DIR]
#SBATCH --job-name=anomaly_injection
#SBATCH --account=cycle2_iit_perets_prj
#SBATCH --partition=power-gpu
#SBATCH --qos=spot_320
#SBATCH --array=0-2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=04:00:00
#SBATCH --open-mode=append
#SBATCH --output=/home/users/%u/logs/%x-%A_%a.out
#SBATCH --error=/home/users/%u/logs/%x-%A_%a.err
#SBATCH --mail-type=NONE

set -uo pipefail
M="/home/ilay.kamai/work/MultiDESA"
STEM="align_perceiver_min1_recon1pass_cov1_galahabund_keplernewprot_pat60_s1"
RUN_DIR="${1:-${M}/multimodal_alignment/logs/${STEM}_alpha1_eps_a1_uni_count10eps}"

MODS=(tess_lc galah lamost)
MOD="${MODS[${SLURM_ARRAY_TASK_ID:-0}]}"
OUT="injection_${MOD}.parquet"

[ -d "$RUN_DIR" ] || { echo "[sbatch] FATAL: RUN_DIR missing: $RUN_DIR" >&2; exit 1; }
[ -f "$RUN_DIR/best_checkpoint.pt" ] || {
  echo "[sbatch] FATAL: no best_checkpoint.pt in $RUN_DIR" >&2; exit 1; }
[ -e "$RUN_DIR/anomaly/$OUT" ] && {
  echo "[sbatch] FATAL: $OUT already exists in $RUN_DIR/anomaly" >&2; exit 1; }

echo "[sbatch] JOB=${SLURM_JOB_ID:-none} MODALITY=${MOD} OUT=${OUT}"
echo "[sbatch] RUN_DIR=${RUN_DIR}"

CONTAINER_IMAGE="docker://cr.me-west1.nebius.cloud#i00z74hknkra5ey809/multidesa:v1"
CONTAINER_MOUNTS="/home/ilay.kamai:/home/ilay.kamai,/shared/cycle2_iit_perets_prj:/shared/cycle2_iit_perets_prj"

srun --ntasks=1 --mail-type=NONE \
  --container-image="$CONTAINER_IMAGE" \
  --container-mounts="$CONTAINER_MOUNTS" \
  --export=ALL,PYTHONUNBUFFERED=1,OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16} \
  bash -lc "
    cd ${M} && PYTHONPATH=${M} python3 analysis/anomaly_injection_recovery.py \
      --run-dir '${RUN_DIR}' --modality '${MOD}' --out '${OUT}' \
      --n-host 400 --amplitudes 0,0.25,0.5,1,2,4 --n-dirs 3 --n-pc 16
  "
RC=$?
echo "[sbatch] anomaly_injection exit: ${RC}"

if [ "$RC" -eq 0 ]; then
  PYTHONPATH=${M} python3 - <<EOF || true
import pandas as pd
d = pd.read_parquet("${RUN_DIR}/anomaly/${OUT}")
g = d.groupby(["subspace","amplitude"]).agg(
    dnorm=("delta_over_radius","mean"),
    shift=("shift_residual","mean"),
    dens=("dens_residual","mean"),  dens_sd=("dens_residual","std"),
    probe=("probe_residual","mean"))
print("\n[curve] ${MOD} -- residual space, mean over 3 directions")
print(g.round(3).to_string())
z = d[d.amplitude == 0]
if len(z):
    print("\n[null] alpha=0 must sit at chance: dens=%.3f probe=%.3f shift=%.1f"
          % (z.dens_residual.mean(), z.probe_residual.mean(), z.shift_residual.mean()))
EOF
fi
exit $RC
