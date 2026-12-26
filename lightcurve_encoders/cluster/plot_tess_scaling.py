import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

G = json.load(open(sys.argv[1]))
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
DATA = ["t30k", "t100k", "t300k", "tall"]
WID = [32, 64, 128, 256]
WARM = ["#f6c6b8", "#f0a48f", "#e98268", "#e2613f"]
COOL = ["#b4c0c6", "#8598a2", "#526b78", "#22404f"]
cell = lambda d, w: G[f"{d}_{w}"]
nstar = {d: cell(d, 128)["ntrain"] for d in DATA}
enc = {w: cell("tall", w)["enc"] for w in WID}
dl = lambda d: f"{nstar[d] / 1e6:.2f} M stars" if nstar[d] >= 1e6 else f"{nstar[d] // 1000}k stars"
ROWS = [("loss", "Validation loss", lambda c: c["loss"], True), ("r2", r"Mean label $R^2$", lambda c: c["z"][0], False)]

fig, ax = plt.subplots(2, 2, figsize=(12.5, 9.2), sharex="col")
for r, (key, ylab, get, fit) in enumerate(ROWS):
    for c, (lines, xs, cols, mk) in enumerate([(DATA, WID, WARM, "o"), (WID, DATA, COOL, "s")]):
        a = ax[r, c]
        for ln, col in zip(lines, cols):
            cs = [cell(ln, x) if c == 0 else cell(x, ln) for x in xs]
            X = [q["enc"] * 1e6 for q in cs] if c == 0 else [q["ntrain"] for q in cs]
            Y = [get(q) for q in cs]
            a.plot(X, Y, "-", color=col, lw=2, zorder=2)
            for x, y, q in zip(X, Y, cs):  # open marker = cell still training
                a.plot(x, y, mk, ms=8, color=col, mfc=col if q["stopped"] else "white", mew=2, zorder=3)
        if fit:  # power law through the top line, as a guide
            ln = "tall" if c == 0 else 128
            cs = [cell(ln, x) if c == 0 else cell(x, ln) for x in xs]
            X = np.array([q["enc"] * 1e6 for q in cs] if c == 0 else [q["ntrain"] for q in cs], float)
            Y = np.array([get(q) for q in cs])
            k, b = np.polyfit(np.log(X), np.log(Y), 1)
            xx = np.geomspace(X.min() / 1.4, X.max() * 1.4, 50)
            a.plot(xx, np.exp(b) * xx ** k, "--", color="#333", lw=1.2, zorder=1)
            sym, what = ("N", dl("tall")) if c == 0 else ("D", f"{enc[128]:.1f} M encoder")
            a.text(0.03, 0.68 if c == 0 else 0.05, rf"$L \propto {sym}^{{{k:.3f}}}$ ({what})", transform=a.transAxes, fontsize=12)
            a.set_yscale("log")
            a.set_yticks([8.3, 8.4, 8.5, 8.6, 8.7, 8.8]); a.set_yticks([], minor=True)
            a.set_yticklabels(["8.3", "8.4", "8.5", "8.6", "8.7", "8.8"])
        a.set_xscale("log")
        a.grid(axis="y", color="#ddd", lw=0.8, ls="--")
        if c == 0:
            a.set_ylabel(ylab, fontsize=17)
        if r == 1:
            a.set_xlabel(r"Encoder parameters $N$" if c == 0 else r"Training stars $D$", fontsize=17)
        h = [Line2D([], [], color=col, marker=mk, ms=8, lw=2, label=dl(ln) if c == 0 else f"{enc[ln]:.2f} M params") for ln, col in zip(lines, cols)]
        if r == 0:
            a.legend(handles=h, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=11, columnspacing=1.2, handlelength=1.6)
        if r == 1 and c == 0:
            a.legend(handles=[Line2D([], [], color="#555", marker="o", ms=8, lw=0, label="stopped early (final)"),
                              Line2D([], [], color="#555", marker="o", ms=8, mfc="white", mew=2, lw=0, label="still training (best so far)")], frameon=False, loc="lower right", fontsize=11, bbox_to_anchor=(1.0, 0.0))
fig.suptitle("TESS flow + CausalFM, with labels: scaling in model size and data (validation side)", fontsize=14, y=0.995)
fig.tight_layout()
fig.savefig(sys.argv[2], dpi=160)
