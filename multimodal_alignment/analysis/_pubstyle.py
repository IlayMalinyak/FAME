"""Shared publication matplotlib style (serif/bold, despined) — no system LaTeX needed."""
from __future__ import annotations


def set_pub_style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "axes.titlesize": 15, "axes.titleweight": "bold",
        "axes.labelsize": 13, "axes.labelweight": "bold",
        "axes.linewidth": 1.2,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.labelsize": 10, "ytick.labelsize": 10,
        "xtick.major.width": 1.1, "ytick.major.width": 1.1,
        "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": True, "legend.framealpha": 0.9,
        "figure.dpi": 130, "savefig.dpi": 150,
    })
