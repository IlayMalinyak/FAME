#!/bin/bash
# Rare-populations table on one alignment run: analysis/anomaly_close_loose_ends.py through evaluation/run_anomaly.py.
#   Members and matched controls come from sky-test stars only (--exclude = every align_stars id whose side is not test);
#   unfactorized runs have no residual: their "shared" and "sh+res" columns are the same 256-d latent, "residual" is absent.
#   sbatch cluster/anomaly.sbatch <run folder name>      (fame, fame_s2, fame_s3)
# Bootstrap intervals: python evaluation/anomaly_ci.py <scratch run dir> <run name> <exclude.npy> <out.csv>
#
# Site settings: edit the partition (and add --account/--qos if your site needs them). Container: set FAME_CONTAINER (see cluster/env.sh).
#SBATCH --partition=<your-partition>
#SBATCH --job-name=anomaly
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/cluster/env.sh"
RUN="${1:?run folder name}"
O="$FAME_OUT/multimodal_alignment/logs/probe_leakfree/anomaly"; X="$O/exclude_not_sky_test.npy"; mkdir -p "$O"
[ -f "$FAME_OUT/multimodal_alignment/logs/$RUN/best_checkpoint.pt" ] || { echo "[fatal] no checkpoint for $RUN" >&2; exit 1; }
fame_run bash -lc "set -uo pipefail; cd $R && export OMP_NUM_THREADS=15 && \
    { [ -f $X ] || { python evaluation/not_sky_test_ids.py $FAME_OUT/cache_splits/sky_v1 $X.${SLURM_JOB_ID}.npy && mv $X.${SLURM_JOB_ID}.npy $X; }; } && \
    python evaluation/run_anomaly.py $O/$RUN $RUN loose_ends_skytest.parquet --exclude $X"
RC=$?; echo "[anomaly] $RUN exit $RC $(date -Is)"; exit "$RC"
