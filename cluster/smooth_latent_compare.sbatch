#!/bin/bash
# Latent comparison with vs without L_smooth on the sky-test dumps of the four arms (FAME, FAME without L_smooth,
# unfactorized, unfactorized with L_smooth), three seeds each (analysis/smooth_latent_compare.py). CPU work; the GPU
# request is only there for partitions that require one. Needs umap-learn.
#   sbatch cluster/smooth_latent_compare.sbatch [--quick]
# Summary table: python evaluation/print_smooth_latent.py <out>/metrics_long.csv
#
# Site settings: edit the partition (and add --account/--qos if your site needs them). Container: set FAME_CONTAINER (see cluster/env.sh).
#SBATCH --partition=<your-partition>
#SBATCH --job-name=smooth_latent
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=80G
#SBATCH -t 10:00:00
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -uo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/cluster/env.sh"
O="$FAME_OUT/multimodal_alignment/logs/probe_leakfree/smooth_latent${1:+_quick}"
RUNS="--run fame:1:fame --run fame:2:fame_s2 --run fame:3:fame_s3 \
 --run nosmooth:1:fame_no_smooth --run nosmooth:2:fame_no_smooth_s2 --run nosmooth:3:fame_no_smooth_s3 \
 --run vanilla:1:unfactorized --run vanilla:2:unfactorized_s2 --run vanilla:3:unfactorized_s3 \
 --run vanilla_smooth:1:unfactorized_smooth --run vanilla_smooth:2:unfactorized_smooth_s2 --run vanilla_smooth:3:unfactorized_smooth_s3"
[ -n "${1:-}" ] && RUNS="--run fame:1:fame --run nosmooth:1:fame_no_smooth --run vanilla:1:unfactorized"
fame_run bash -lc "set -uo pipefail; cd $R && export FAME_AGES_DIR=$FAME_OUT/multimodal_alignment/labeled_datasets/aircc OMP_NUM_THREADS=15 NUMBA_CACHE_DIR=\${TMPDIR:-/tmp}/numba_\$USER && \
    python analysis/smooth_latent_compare.py --out $O $RUNS ${1:-}"
RC=$?; echo "[smooth_latent] exit $RC $(date -Is)"; exit "$RC"
