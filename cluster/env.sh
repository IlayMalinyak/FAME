# Sourced by every launcher in cluster/. Submit jobs from the repository root (sbatch cluster/<launcher>);
# create logs/ there once before the first submission (Slurm opens --output=logs/... before the job starts).
#   FAME_DATA       inputs: catalogues, spectra, light curves, encoder caches, master table (default <repo>/data)
#   FAME_OUT        outputs: run directories, logs, label tables, sky split, probe results (default <repo>)
#   FAME_CONTAINER  apptainer image to run the Python steps in; unset = the current Python environment
# Defaults match util/paths.py.
R="${FAME_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
export FAME_DATA="${FAME_DATA:-$R/data}" FAME_OUT="${FAME_OUT:-$R}"
export PYTHONPATH="$R${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
mkdir -p "$R/logs"

fame_run() {
  if [ -n "${FAME_CONTAINER:-}" ]; then
    apptainer exec --nv -B "$R" -B "$FAME_DATA" -B "$FAME_OUT" "$FAME_CONTAINER" "$@"
  else
    "$@"
  fi
}
