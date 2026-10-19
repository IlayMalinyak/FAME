#!/bin/bash
# Two additions to the anomaly screen behind tab:anomaly, sharing one launcher.
#
#   MODE=null   base matching + K fake populations  -> anomaly/loose_ends_null.parquet
#   MODE=kin    controls ALSO matched on kinematics -> anomaly/loose_ends_kin.parquet
#
# WHY `null`. Four of the six density cells sit at 0.49-0.50 and the paper calls
# them "consistent with 0.5" against an ANALYTIC floor (100/sqrt(n)). A fake
# population put through the IDENTICAL matching and scoring gives a MEASURED
# floor per (n, signature mix), and it tests the matching itself: if matching
# manufactured structure, the fakes would score above chance too.
# Each fake matches its real population in size AND modality-signature histogram
# -- match() groups by signature, so a uniform field draw would be a different
# experiment, not a null.
#
# WHY `kin`. Controls are matched on (Teff, logg, [Fe/H], G, parallax) and
# modality signature but NOT on kinematics. s-process reads probe 0.741 while
# only 0.096 of it is attributable to LAMOST -- the one survey that sees barium
# -- so most of that row is something else, and a thick-disk/halo velocity
# offset is the obvious suspect. Adding (v_alpha, v_delta, RV) costs s-process
# almost nothing (401 -> 397 usable targets, 1987 -> 1967 controls), so it is a
# clean test for exactly the row it was built for. The TESS variables pay more
# (ECL 541 -> 405) because Gaia RV coverage is thinner there; read their rows as
# a smaller-sample re-measurement, not as the same experiment.
#
#   sbatch cluster/anomaly_null_kinematics.sbatch [MODE] [RUN_DIR] [NULL_DRAWS]
#SBATCH --job-name=anomaly_null_kin
#SBATCH --account=cycle2_iit_perets_prj
#SBATCH --partition=power-gpu
#SBATCH --qos=spot_320
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=05:00:00
#SBATCH --open-mode=append
#SBATCH --output=/home/users/%u/logs/%x-%j.out
#SBATCH --error=/home/users/%u/logs/%x-%j.err
#SBATCH --mail-type=NONE

set -uo pipefail
M="/home/ilay.kamai/work/MultiDESA"
STEM="align_perceiver_min1_recon1pass_cov1_galahabund_keplernewprot_pat60_s1"
MODE="${1:-null}"
RUN_DIR="${2:-${M}/multimodal_alignment/logs/${STEM}_alpha1_eps_a1_uni_count10eps}"
NULL_DRAWS="${3:-3}"

case "$MODE" in
  null) FLAGS="--null-draws ${NULL_DRAWS}";                     OUT="loose_ends_null.parquet" ;;
  kin)  FLAGS="--match-kinematics --null-draws ${NULL_DRAWS}";  OUT="loose_ends_kin.parquet"  ;;
  *) echo "[sbatch] FATAL: unknown MODE: $MODE (null|kin)" >&2; exit 1 ;;
esac

[ -d "$RUN_DIR" ] || { echo "[sbatch] FATAL: RUN_DIR missing: $RUN_DIR" >&2; exit 1; }
[ -f "$RUN_DIR/best_checkpoint.pt" ] || {
  echo "[sbatch] FATAL: no best_checkpoint.pt in $RUN_DIR" >&2; exit 1; }
# The script refuses to overwrite too; fail here so it costs no GPU time.
[ -e "$RUN_DIR/anomaly/$OUT" ] && {
  echo "[sbatch] FATAL: $OUT already exists in $RUN_DIR/anomaly" >&2; exit 1; }

echo "[sbatch] JOB=${SLURM_JOB_ID:-none} MODE=${MODE} OUT=${OUT}"
echo "[sbatch] RUN_DIR=${RUN_DIR}"
echo "[sbatch] FLAGS=${FLAGS}"

CONTAINER_IMAGE="docker://cr.me-west1.nebius.cloud#i00z74hknkra5ey809/multidesa:v1"
CONTAINER_MOUNTS="/home/ilay.kamai:/home/ilay.kamai,/shared/cycle2_iit_perets_prj:/shared/cycle2_iit_perets_prj"

srun --ntasks=1 --mail-type=NONE \
  --container-image="$CONTAINER_IMAGE" \
  --container-mounts="$CONTAINER_MOUNTS" \
  --export=ALL,PYTHONUNBUFFERED=1,OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16} \
  bash -lc "
    cd ${M} && PYTHONPATH=${M} python3 analysis/anomaly_close_loose_ends.py \
      --run-dir '${RUN_DIR}' --out '${OUT}' ${FLAGS}
  "
RC=$?
echo "[sbatch] anomaly_close_loose_ends exit: ${RC}"

# Read the answer out against the published screen, so it cannot be skipped.
if [ "$RC" -eq 0 ]; then
  PYTHONPATH=${M} python3 - <<EOF || true
import pandas as pd, numpy as np
n = pd.read_parquet("${RUN_DIR}/anomaly/${OUT}")
base = pd.read_parquet("${RUN_DIR}/anomaly/loose_ends.parquet")
f = n[(n.cond == "full") & (~n["pop"].str.startswith("NULL[")) & (n["pop"] != "ROT")]
b = base[(base.cond == "full") & (base["pop"] != "ROT")].set_index("pop")

print("\n[table] real populations, residual space   (published screen in parens)")
print(f"{'pop':16s} {'n':>5s} {'shift%':>7s} {'density':>8s} {'probe':>7s}")
for _, r in f.iterrows():
    o = b.loc[r['pop']] if r['pop'] in b.index else None
    tail = ("   (%5.1f / %.2f / %.2f)" % (o.shift_residual, o.dens_residual, o.probe_residual)) if o is not None else ""
    print(f"{r['pop']:16s} {int(r.n_t):5d} {r.shift_residual:7.1f} "
          f"{r.dens_residual:8.2f} {r.probe_residual:7.2f}{tail}")

nul = n[n["pop"].str.startswith("NULL[")]
if len(nul):
    g = nul.assign(base=nul["pop"].str.extract(r"NULL\[(.*)\]", expand=False))
    a = g.groupby("base").agg(k=("pop","size"), n_t=("n_t","mean"),
        shift=("shift_residual","mean"), shift_max=("shift_residual","max"),
        dens=("dens_residual","mean"),   dens_max=("dens_residual","max"),
        probe=("probe_residual","mean"), probe_max=("probe_residual","max"))
    print("\n[null] fake populations, residual space -- the MEASURED floor")
    print(a.round(3).to_string())
    print("\n[null] real minus null-max (a real row must clear its own fake):")
    for p in a.index:
        if p not in set(f["pop"]): continue
        r = f[f["pop"] == p].iloc[0]
        print(f"  {p:16s} density {r.dens_residual - a.loc[p,'dens_max']:+.3f}   "
              f"probe {r.probe_residual - a.loc[p,'probe_max']:+.3f}   "
              f"shift {r.shift_residual - a.loc[p,'shift_max']:+.1f}")
EOF
fi
exit $RC
