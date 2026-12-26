#!/bin/bash
# Rebuild the multimodal master crossmatch (multimodal_df_min2.parquet) with scripts/rebuild_multimodal_master.py, which
# verifies inputs, backs up the old master, then calls dataset.multimodal_dataframe.get_dfs(min_modalities=2).
# CPU-bound (pandas / astropy); drop the --gres line if your CPU partition allows it.
#   sbatch cluster/rebuild_multimodal_master.sbatch
#
# Site settings: edit the partition (and add --account/--qos if your site needs them). Container: set FAME_CONTAINER (see cluster/env.sh).
#SBATCH --partition=<your-partition>
#SBATCH --job-name=rebuild_multimodal_master
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/cluster/env.sh"
fame_run bash -lc "cd $R && python scripts/rebuild_multimodal_master.py"
RC=$?
echo "[rebuild_multimodal_master] exit $RC"
exit "$RC"
