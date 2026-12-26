#!/usr/bin/env python3
"""Gaia XP encoder data scaling, readout step 4.
Inputs: probe CSVs from aion_table1.py --restrict gaia_scale/restrict.npz (same stars and folds in every file; the
shared columns are asserted equal). Encoder arms gaia_d{F} (published recipe on a fraction F of the
4,578,277 training spectra) and gaia_released (F = 1); references aion_xponly_large, aion_gaiablk_large, fame_gaia.
Per target: mean R2 over the 5 repeats vs D = training spectra; fit of the error 1 - R2 = A D^-b (log-log least
squares, 2 parameters) and, when 4 points exist, E + A D^-b (scipy, E >= 0). Reported: the slope b, the predicted
R2 at D_AION, and the D at which the fit reaches AION XP-only's R2.
D_AION = 2.2e8 Gaia spectra (AION-1 training set size). Extrapolation from 4.6e6 to 2.2e8 is 48x beyond the data and is descriptive only.
Outputs: gaia_scale/scaling_rows.csv, gaia_scale/scaling_fit.csv, $FAME_OUT/figs/gaia_scaling.{png,pdf}.
"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import curve_fit
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from util.paths import FAME_OUT

O = Path(FAME_OUT) / "multimodal_alignment/logs/gaia_scale"
FIGS = Path(FAME_OUT) / "figs"; FIGS.mkdir(parents=True, exist_ok=True)
D_FULL, D_AION = 4578277, 2.2e8
FRAC = {"gaia_d0.015625": 1 / 64, "gaia_d0.0625": 1 / 16, "gaia_d0.25": 1 / 4, "gaia_released": 1.0}
REFS = ["aion_xponly_large", "aion_gaiablk_large", "fame_gaia"]
T = ["activity", "logprot", "vsini", "feh", "age", "teff", "logg"]
key = ["target", "n_train", "rep"]
frames = [pd.read_csv(f) for f in sorted(glob.glob(str(O / "probe_*.csv")))]
df = frames[0]
for f in frames[1:]:
    shared = [c for c in f.columns if c in df.columns and c not in key + ["n_pool", "n_test"]]
    m = df.merge(f, on=key, suffixes=("", "__o"))
    assert len(m) == len(df) == len(f), "probe files cover different cells"
    for c in shared:
        assert np.allclose(m[c], m[c + "__o"], atol=1e-12), f"{c} differs between probe files: not the same folds"
    df = df.merge(f[key + [c for c in f.columns if c not in df.columns]], on=key)
R = df.groupby("target").mean(numeric_only=True).loc[[t for t in T if t in set(df.target)]]
arms = [a for a in FRAC if a in R.columns]
rows = []
for t, r in R.iterrows():
    for a in arms + [c for c in REFS if c in R.columns]:
        rows.append(dict(target=t, arm=a, D=FRAC[a] * D_FULL if a in FRAC else np.nan, r2=r[a], n_train=int(r["n_train"])))
pd.DataFrame(rows).to_csv(O / "scaling_rows.csv", index=False)
print(R[arms + [c for c in REFS if c in R.columns]].round(3).to_string())
if len(arms) < 2:
    sys.exit("[fit] fewer than 2 encoder arms: table only")

fits = []
D = np.array([FRAC[a] * D_FULL for a in arms])
for t, r in R.iterrows():
    err = 1 - np.array([r[a] for a in arms]); target = 1 - r["aion_xponly_large"]
    b, lnA = np.polyfit(np.log(D), np.log(err), 1)
    pw = lambda d: np.exp(lnA) * d ** b
    f = dict(target=t, slope=b, r2_at_full=r["gaia_released"] if "gaia_released" in arms else np.nan,
             r2_pred_at_DAION=1 - pw(D_AION), r2_aion_xponly=1 - target,
             D_to_match_aion=float(np.exp((np.log(target) - lnA) / b)) if b < 0 and target > 0 else np.inf)
    if len(arms) >= 4:
        try:
            p, _ = curve_fit(lambda d, E, A, al: E + A * d ** (-al), D, err, p0=[err.min() * 0.5, err[0] * D[0] ** 0.2, 0.2],
                             bounds=([0, 0, 0], [err.min(), np.inf, 3]), maxfev=20000)
            f.update(floor_E=p[0], floor_alpha=p[2], r2_pred_at_DAION_floor=1 - (p[0] + p[1] * D_AION ** (-p[2])),
                     floor_reaches_aion=bool(p[0] < target))
        except Exception as e:
            f.update(floor_fit_error=str(e)[:80])
    fits.append(f)
F = pd.DataFrame(fits).set_index("target"); F.to_csv(O / "scaling_fit.csv")
pd.set_option("display.width", 250); print(F.round(4).to_string())

PUB_RC = {'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 13, 'axes.labelsize': 14, 'legend.fontsize': 10}
with plt.rc_context(PUB_RC):
    fig, ax = plt.subplots(1, len(R), figsize=(2.6 * len(R), 3.2), sharex=True)
    for a_, (t, r) in zip(np.atleast_1d(ax), R.iterrows()):
        a_.plot(D, [r[a] for a in arms], "o-", color="#264653", ms=5, label="FAME Gaia encoder")
        g = np.logspace(np.log10(D.min()), np.log10(D_AION), 50)
        a_.plot(g, 1 - np.exp(np.polyval(np.polyfit(np.log(D), np.log(1 - np.array([r[a] for a in arms])), 1), np.log(g))), "--", color="#264653", lw=1)
        a_.axhline(r["aion_xponly_large"], color="#E76F51", lw=1.2, label="AION-L, XP only")
        a_.axhline(r["aion_gaiablk_large"], color="#E76F51", lw=1.2, ls=":", label="AION-L, Gaia block")
        a_.axvline(D_AION, color="#6c757d", lw=0.8, ls=":")
        a_.set_xscale("log"); a_.set_title(t); a_.set_xlabel("training spectra $D$")
        [a_.spines[s].set_visible(False) for s in ("top", "right")]
    np.atleast_1d(ax)[0].set_ylabel("probe $R^2$"); np.atleast_1d(ax)[0].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"gaia_scaling.{ext}", dpi=200)
print("[fig]", FIGS / "gaia_scaling.png")
