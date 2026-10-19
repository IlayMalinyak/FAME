#!/bin/bash
# Anomaly screen -- the six known-peculiar populations behind tab:anomaly, for a
# swapped FAME checkpoint (the alpha=1 arm).
#
# Produces  <RUN_DIR>/anomaly/loose_ends.parquet
# The paper table reads the rows with cond == "full" and the *_residual columns:
#     pop            n_t   shift_residual  dens_residual  probe_residual
#     s-process      400   18.8            0.50           0.70
#     GCAS           200   20.3            0.53           0.72
#     DSCT           154   28.1            0.52           0.78
#     ECL            552   41.3            0.60           0.92
#     RRLyr           51   84.1            0.64           0.97
#     Li-rich(GALAH) 326   42.4            0.64           0.89
# (ROT is the control class and is NOT a paper row.) Verified 2026-08-26: those
# six rows of the control's loose_ends.parquet reproduce tab:anomaly exactly.
#
# 🔑 WHAT IS AND IS NOT ENCODER-DEPENDENT. The populations, the control matching
# and the counts come from catalogs and the min2 master -- they must come out
# IDENTICAL (n_t 400/200/154/552/51/326). Only the feature spaces move, because
# the script rebuilds the module from <RUN_DIR>/best_checkpoint.pt. If any n_t
# shifts, the star selection changed and the comparison is not controlled.
#
# ⚠️ The *_raw columns are the PRE-ALIGNMENT baseline (frozen z_i). They are
# encoder-independent by construction and are the sharpest available check that
# nothing but the alignment moved -- diff them against the control's parquet.
#
#   sbatch cluster/anomaly_loose_ends_alpha1.sbatch [RUN_DIR]
#SBATCH --job-name=anomaly_loose_ends_alpha1
#SBATCH --account=cycle2_iit_perets_prj
#SBATCH --partition=power-gpu
#SBATCH --qos=spot_320
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=03:30:00
#SBATCH --open-mode=append
#SBATCH --output=/home/users/%u/logs/%x-%j.out
#SBATCH --error=/home/users/%u/logs/%x-%j.err
#SBATCH --mail-type=NONE

set -uo pipefail
M="/home/ilay.kamai/work/MultiDESA"
STEM="align_perceiver_min1_recon1pass_cov1_galahabund_keplernewprot_pat60_s1"
RUN_DIR="${1:-${M}/multimodal_alignment/logs/${STEM}_alpha1_eps_a1_uni_count10eps}"

[ -d "$RUN_DIR" ] || { echo "[sbatch] FATAL: RUN_DIR missing: $RUN_DIR" >&2; exit 1; }
[ -f "$RUN_DIR/best_checkpoint.pt" ] || {
  echo "[sbatch] FATAL: no best_checkpoint.pt in $RUN_DIR" >&2; exit 1; }
# Never clobber an existing screen: it is somebody's published table.
[ -e "$RUN_DIR/anomaly/loose_ends.parquet" ] && {
  echo "[sbatch] FATAL: loose_ends.parquet already exists in $RUN_DIR" >&2; exit 1; }

echo "[sbatch] JOB=${SLURM_JOB_ID:-none} RUN_DIR=${RUN_DIR}"

CONTAINER_IMAGE="docker://cr.me-west1.nebius.cloud#i00z74hknkra5ey809/multidesa:v1"
CONTAINER_MOUNTS="/home/ilay.kamai:/home/ilay.kamai,/shared/cycle2_iit_perets_prj:/shared/cycle2_iit_perets_prj"

srun --ntasks=1 --mail-type=NONE \
  --container-image="$CONTAINER_IMAGE" \
  --container-mounts="$CONTAINER_MOUNTS" \
  --export=ALL,PYTHONUNBUFFERED=1,OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16} \
  bash -lc "
    cd ${M} && PYTHONPATH=${M} python3 analysis/anomaly_close_loose_ends.py \
      --run-dir '${RUN_DIR}'
  "
RC=$?
echo "[sbatch] anomaly_close_loose_ends exit: ${RC}"

# Control check, printed so it cannot be skipped.
if [ "$RC" -eq 0 ]; then
  PYTHONPATH=${M} python3 - <<EOF || true
import pandas as pd, numpy as np
n = pd.read_parquet("${RUN_DIR}/anomaly/loose_ends.parquet")
o = pd.read_parquet("${M}/multimodal_alignment/logs/${STEM}/anomaly/loose_ends.parquet")
k = ["pop", "cond"]
m = n.merge(o, on=k, suffixes=("_new", "_old"))
print(f"[verify] joined {len(m)} rows on {k}")
d = np.abs(m["n_t_new"] - m["n_t_old"])
print(f"[verify] n_t (star selection) max|delta|={d.max()}  "
      f"{'OK' if d.max() == 0 else '*** SELECTION MOVED -- comparison invalid ***'}")
for c in [c for c in n.columns if c.endswith("_raw")]:
    if f"{c}_new" not in m: continue
    dd = np.abs(m[f"{c}_new"] - m[f"{c}_old"]).dropna()
    print(f"[verify] {c:20s} max|delta|={dd.max():.3e}  "
          f"{'OK' if dd.max() < 1e-9 else '*** MOVED ***'}   (pre-alignment baseline)")
f = m[m.cond == "full"]
print("\n[table] cond=full, residual space -- paste into tab:anomaly")
print(f"{'pop':16s} {'n':>5s} {'shift%':>7s} {'density':>8s} {'probe':>7s}   (was)")
for _, r in f.iterrows():
    print(f"{r['pop']:16s} {int(r['n_t_new']):5d} {r['shift_residual_new']:7.1f} "
          f"{r['dens_residual_new']:8.2f} {r['probe_residual_new']:7.2f}   "
          f"({r['shift_residual_old']:.1f} / {r['dens_residual_old']:.2f} / "
          f"{r['probe_residual_old']:.2f})")
EOF
fi
exit $RC
