"""Filesystem roots for the whole repository. Every script reads its paths from here.

FAME_DATA  inputs: survey catalogues and spectra, light curves, encoder caches, the crossmatch master table
           (default <repo>/data)
FAME_OUT   outputs: run directories, logs, label tables, the sky split, probe results (default <repo>)

Both are exported back into the environment, so yaml configs can use ${FAME_DATA} / ${FAME_OUT}
(expanded by load_yaml) and child processes see the same values.
"""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAME_DATA = os.environ.setdefault("FAME_DATA", os.path.join(REPO, "data"))
FAME_OUT = os.environ.setdefault("FAME_OUT", REPO)


def expand(s):
    """Expand ${FAME_DATA} / ${FAME_OUT} (and any other environment variable) in a path string."""
    return os.path.expandvars(s)


def load_yaml(path):
    """yaml.safe_load of a config file with environment variables expanded."""
    import yaml
    with open(path) as f:
        return yaml.safe_load(os.path.expandvars(f.read()))
