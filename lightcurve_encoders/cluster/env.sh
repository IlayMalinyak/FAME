# Shared environment for the light-curve encoder jobs: the repository's cluster/env.sh (R, FAME_DATA, FAME_OUT, fame_run),
# then run from lightcurve_encoders/. WORK holds lightPred/data/raw_npy and MultiLLM/data/encoder_cache (default $FAME_DATA).
source "${FAME_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}/cluster/env.sh"
export WORK="${WORK:-$FAME_DATA}"
cd "$R/lightcurve_encoders"
mkdir -p logs
