#!/bin/bash
# Stage 1 of the flow chain on a NEW encoder: extract spectra + build the
# leak-free conditioning for both targets.
#
#   FLOW_RUN_DIR=/abs/path/to/logs/<exp> sbatch cluster/flow_data_build_galahabund.sbatch
#
# Produces, per target, under $FLOW_RUN_DIR/flow_<target>/:
#   flux_keep.npy valid_keep.npy err_keep.npy wave.npy meta.parquet cond.npy
#   cond_concat.npy   <- 1030-d, the one the arms actually train on
#
# build_flow_cond EXCLUDES the target survey from its own conditioning
# (build_flow_cond.py:84,93). That is what makes the GALAH-target result
# leak-free -- and also why a better GALAH encoder does not feed the GALAH flow.
#
# After this finishes you can either train the arms
# (cluster/flow_cond_ablation.sbatch) or first run the cheap ridge check:
#   PYTHONPATH=... python analysis/flow_ridge_ceiling_probe.py --run-dir $FLOW_RUN_DIR
#SBATCH --job-name=flow_databuild_galahabund
#SBATCH --account=cycle2_iit_perets_prj
#SBATCH --partition=power-gpu
#SBATCH --qos=spot_320
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --open-mode=append
#SBATCH --output=/home/users/%u/logs/%x-%j.out
#SBATCH --error=/home/users/%u/logs/%x-%j.err
#SBATCH --mail-type=NONE

set -uo pipefail

MULTIDESA_DIR="/home/ilay.kamai/work/MultiDESA"
# 🔑 POSITIONAL FIRST, then env, NO default. The old default silently pointed at
# the PREVIOUS encoder's run dir; flow_cond_ablation.sbatch already refuses that
# dir outright, but these two did not, so a dropped export sent them there.
FLOW_RUN_DIR="${1:-${FLOW_RUN_DIR:-}}"
if [ -z "$FLOW_RUN_DIR" ]; then
  echo "[sbatch] FATAL: no FLOW_RUN_DIR (pass as \$1 or export it)." >&2; exit 1
fi
[ -d "$FLOW_RUN_DIR" ] || { echo "[sbatch] FATAL: FLOW_RUN_DIR does not exist: $FLOW_RUN_DIR" >&2; exit 1; }
export FLOW_RUN_DIR

CONTAINER_IMAGE="docker://cr.me-west1.nebius.cloud#i00z74hknkra5ey809/multidesa:v1"
CONTAINER_MOUNTS="/home/ilay.kamai:/home/ilay.kamai,/shared/cycle2_iit_perets_prj:/shared/cycle2_iit_perets_prj"

echo "[flow-data] FLOW_RUN_DIR=${FLOW_RUN_DIR}"

FAILED=()
run() {
  echo; echo "[flow-data] === $1 ==="
  srun --ntasks=1 --mail-type=NONE \
    --container-image="$CONTAINER_IMAGE" \
    --container-mounts="$CONTAINER_MOUNTS" \
    --export=ALL,PYTHONUNBUFFERED=1,PYTHONPATH="${MULTIDESA_DIR}",FLOW_RUN_DIR="${FLOW_RUN_DIR}" \
    bash -lc "cd ${MULTIDESA_DIR} && $2" || FAILED+=("$1")
}

for T in apogee galah; do
  run "build_flow_data ${T}" \
    "python -m multimodal_alignment.generative.build_flow_data --target ${T}"
  run "build_flow_cond ${T}" \
    "python -m multimodal_alignment.generative.build_flow_cond --target ${T}"
done

# Cheap ceiling check while the data is warm -- prints the Ba partial against the
# recorded ridge 0.349 / flow 0.345 / ceiling 0.375 before any arm is trained.
run "ridge ceiling probe (galah)" \
  "python analysis/flow_ridge_ceiling_probe.py --run-dir '${FLOW_RUN_DIR}' --target galah"

echo
if [ ${#FAILED[@]} -eq 0 ]; then echo "[flow-data] all steps succeeded"
else echo "[flow-data] ${#FAILED[@]} FAILED:"; printf '  - %s\n' "${FAILED[@]}"; fi
