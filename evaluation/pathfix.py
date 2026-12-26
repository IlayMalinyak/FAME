"""Repository root for the evaluation wrappers. `fix` and `patch_module` are identity hooks kept for their callers
(they once rewrote site-specific mount prefixes)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from util.paths import FAME_OUT, REPO  # noqa: E402

M = REPO


def fix(p):
    return p


def patch_module(mod):
    return 0
