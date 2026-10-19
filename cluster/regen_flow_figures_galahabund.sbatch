#!/bin/bash
# The two flow figures only. Split out of regen_figures_galahabund.sbatch so the
# other ~23 figures are not gated behind the four ~10 GPU-h flow arms.
#
#   FLOW_RUN_DIR=/abs/path/to/logs/<exp> sbatch cluster/regen_flow_figures_galahabund.sbatch
#
# Depends on the `a`-sweep GALAH arms and the `k`-sweep APOGEE arms; the driver
# chains it after them with --dependency=afterok.
#
# NON-DESTRUCTIVE: snapshots the two target files before overwriting (the main
# figure job snapshots the whole dir, but this job may run hours later).
#SBATCH --job-name=regen_flow_figs_galahabund
#SBATCH --account=cycle2_iit_perets_prj
#SBATCH --partition=power-gpu
#SBATCH --qos=spot_320
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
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
# Canonical final figures live in the paper tree now (2026-07-23).
FIGS="${FINAL_FIGS_DIR:-/home/ilay.kamai/work/multimodal_astro/plots/final_figs}"
export FINAL_FIGS_DIR="${FIGS}"
mkdir -p "${FIGS}"

CONTAINER_IMAGE="docker://cr.me-west1.nebius.cloud#i00z74hknkra5ey809/multidesa:v1"
CONTAINER_MOUNTS="/home/ilay.kamai:/home/ilay.kamai,/shared/cycle2_iit_perets_prj:/shared/cycle2_iit_perets_prj"

echo "[flow-figs] FLOW_RUN_DIR=${FLOW_RUN_DIR}"

NEED="${FLOW_RUN_DIR}/flow_galah/flow_eval_aboth.npz"
if [ ! -f "$NEED" ]; then
  echo "[flow-figs] FATAL: ${NEED} absent -- the galah 'a' arms did not produce output."
  exit 1
fi

for f in fig_flow_dust.png fig_flow_ba.png; do
  [ -f "${FIGS}/${f}" ] && cp -a "${FIGS}/${f}" "${FIGS}/${f%.png}_prev_${SLURM_JOB_ID:-manual}.png"
done

FAILED=()
run() {
  echo; echo "[flow-figs] === $1 ==="
  srun --ntasks=1 --mail-type=NONE \
    --container-image="$CONTAINER_IMAGE" \
    --container-mounts="$CONTAINER_MOUNTS" \
    --export=ALL,PYTHONUNBUFFERED=1,PYTHONPATH="${MULTIDESA_DIR}",FLOW_RUN_DIR="${FLOW_RUN_DIR}",FINAL_FIGS_DIR="${FIGS}" \
    bash -lc "cd ${MULTIDESA_DIR} && $2" || FAILED+=("$1")
}

# Re-print the ridge ceiling probe next to the trained-arm result, so the
# "was the rebuild worth it" comparison is in one log.
run "ridge ceiling probe (reference)" \
  "python analysis/flow_ridge_ceiling_probe.py --run-dir '${FLOW_RUN_DIR}' --target galah"

run "flow dust" "python analysis/plot_flow_final_figs.py --only dust"
run "flow ba"   "python analysis/plot_flow_final_figs.py --only ba"

# ---------------------------------------------------------------------------
# The per-arm SUPPORTING figures (generation examples, element evidence, dust
# artifact) come from a DIFFERENT script family and were never wired into this
# job -- so after the 2026-07-22 rerun the only flow figures that existed were
# the two headline ones, and plots/flow_lines/ silently stayed on the Jul-12
# old-encoder set. Written to a SEPARATE out-dir so that old set is preserved.
# 3 figures x 2 targets = 6.
# ⚠️ galah arms are the a-tagged sweep (afull/aboth/aparams/anone). `full` and
#    `none` do not depend on the param columns, so the a- and k-tagged sweeps
#    coincide there -- which is why the old figures used kfull/knone.
# ---------------------------------------------------------------------------
ARMSOUT="${MULTIDESA_DIR}/multimodal_alignment/plots/flow_lines_galahabund"
for t in galah apogee; do
  run "flow per-arm figures (${t})" \
    "python -m multimodal_alignment.analysis.flow_plot_arms --target ${t} --out-dir '${ARMSOUT}'"
done

echo
if [ ${#FAILED[@]} -eq 0 ]; then echo "[flow-figs] both figures regenerated"
else echo "[flow-figs] ${#FAILED[@]} FAILED:"; printf '  - %s\n' "${FAILED[@]}"; fi
