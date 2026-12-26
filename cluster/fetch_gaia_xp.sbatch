#!/bin/bash
# Gaia DR3 XP coefficients for the sky_v1 test stars: step 1 of the external-model comparison
# (AION-1, SpecCLIP, Leung & Bovy all start from these). Star list = the adopted run's test-fold feature dump.
# Resumable: resubmit the same line, done shards are skipped; chain with --dependency=afterany if your CPU jobs are capped.
#   sbatch cluster/fetch_gaia_xp.sbatch
#
# Site settings: edit the partition (and add --account/--qos if your site needs them). Container: set FAME_CONTAINER (see cluster/env.sh).
#SBATCH --partition=<your-partition>
#SBATCH --job-name=gaia_xp_bulk
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH -t 4:00:00
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/cluster/env.sh"
X="$FAME_DATA/fame_external_leakfree"
IDS="$FAME_OUT/multimodal_alignment/logs/fame/features_permod/features_test.npz"
mkdir -p "$X/xp_bulk"
echo "[xp_bulk] JOB=${SLURM_JOB_ID:-none} done shards: $(ls -1 "$X"/xp_bulk/*.done 2>/dev/null | wc -l) $(date -Is)"
fame_run bash -c "cd $R && python3 analysis/fetch_gaia_xp_bulk.py --star-ids $IDS --out-dir $X/xp_bulk --merged $X/gaia_xp_coefficients.npz --workers 6"
rc=$?; echo "[xp_bulk] exit ${rc} $(date -Is)"; exit $rc
