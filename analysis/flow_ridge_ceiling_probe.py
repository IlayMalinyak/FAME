"""Cheap decisive test: does a NEW alignment encoder move the flow's Ba II signal?

WHY THIS EXISTS. The recorded verdict on the cross-modal flow is that it is a
23M-param linear probe sitting at its ceiling (memory/project_flow_crossmodal):

    ridge on the frozen latent (seconds)  [Ba/Fe] partial  +0.349
    THE FLOW (23M params, ~10 GPU-h)                       +0.345
    TRUE-spectrum ceiling                                  +0.375

The flow tracks the ridge to within 0.004. So before spending ~40 GPU-h
retraining four flow arms on a new encoder, run the ridge on the new latents: if
the ridge does not move, the flow will not either.

LEAK NOTE -- the reason this reads cond_concat.npy and not the raw latent.
The new alignment run supervises GALAH's residual on 11 [X/Fe] elements
INCLUDING ba_fe_galah. A ridge from the full latent to [Ba/Fe] would therefore
be reading back its own supervision for every GALAH-present star. build_flow_cond
excludes the target survey (`others = [m for m in mods if m != target]`,
build_flow_cond.py:84, "the leak-free step: target is never seen"), so
cond_concat is the only construction that is both leak-free and comparable to
the recorded flow numbers.

WHAT THIS CANNOT TEST. The dust/DIB result (fig_flow_dust) is a statement about
RENDERING interstellar absorption into a spectrum. There is no scalar-probe
analogue -- that figure genuinely requires the flow arms.

    PYTHONPATH=/home/ilay.kamai/work/MultiDESA \
      python analysis/flow_ridge_ceiling_probe.py --run-dir <new run>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold

from multimodal_alignment.analysis.flow_line_eval import load_labels, partial_corr

# Recorded reference values on the OLD (align_astro_perceiver_total) latent.
REF_RIDGE_BA = 0.349
REF_FLOW_BA = 0.345
REF_CEILING = 0.375
REF_RIDGE_FEH_R2 = 0.646

SEED, NBOOT, NFOLD = 0, 4000, 5


def oof_ridge(X: np.ndarray, y: np.ndarray, seed: int = SEED) -> np.ndarray:
    """Out-of-fold RidgeCV prediction; NaN where y is not finite."""
    pred = np.full(len(y), np.nan)
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    idx = np.flatnonzero(ok)
    if len(idx) < 100:
        return pred
    Xo, yo = X[idx], y[idx]
    mu, sd = Xo.mean(0), Xo.std(0)
    sd[sd == 0] = 1.0
    Xo = (Xo - mu) / sd
    for tr, te in KFold(NFOLD, shuffle=True, random_state=seed).split(Xo):
        m = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(Xo[tr], yo[tr])
        pred[idx[te]] = m.predict(Xo[te])
    return pred


def boot_partial(x, y, Z, rng, nboot=NBOOT):
    """Bootstrap CI on partial_corr(x, y | Z)."""
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(Z).all(1)
    xm, ym, Zm = x[m], y[m], Z[m]
    n = len(xm)
    if n < 30:
        return np.nan, (np.nan, np.nan), n
    point = partial_corr(xm, ym, Zm)[0]
    vals = np.empty(nboot)
    for b in range(nboot):
        i = rng.integers(0, n, n)
        vals[b] = partial_corr(xm[i], ym[i], Zm[i])[0]
    return point, (float(np.nanpercentile(vals, 2.5)),
                   float(np.nanpercentile(vals, 97.5))), n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--target", default="galah", choices=["galah", "apogee"])
    args = ap.parse_args()

    fdir = args.run_dir / f"flow_{args.target}"
    cond_p, meta_p = fdir / "cond_concat.npy", fdir / "meta.parquet"
    for p in (cond_p, meta_p):
        if not p.exists():
            raise SystemExit(
                f"missing {p}\n  build it first:\n"
                f"    FLOW_RUN_DIR={args.run_dir} python -m "
                f"multimodal_alignment.generative.build_flow_data --target {args.target}\n"
                f"    FLOW_RUN_DIR={args.run_dir} python -m "
                f"multimodal_alignment.generative.build_flow_cond --target {args.target}")

    cond = np.load(cond_p)
    meta = pd.read_parquet(meta_p)
    gaia = meta.gaia_source_id.to_numpy(np.int64)
    print(f"[probe] cond {cond.shape}  stars {len(gaia)}  ({args.target} masked from cond)")

    lab = load_labels(args.target, gaia)
    Z = np.column_stack([lab["teff"], lab["logg"], lab["feh"], lab["alpha"]])
    ba_key = "BA_FE" if "BA_FE" in lab else "ba_fe"
    ba = np.asarray(lab[ba_key], dtype=float)
    feh = np.asarray(lab["feh"], dtype=float)

    # Held-out split only, matching the flow's evaluation population.
    if "split" in meta.columns:
        te = (meta["split"].to_numpy() == "test")
        if te.sum() > 500:
            cond, Z, ba, feh = cond[te], Z[te], ba[te], feh[te]
            print(f"[probe] restricted to split=test: {te.sum()} stars")

    rng = np.random.default_rng(SEED)
    rows = []

    # --- the decisive number: [Ba/Fe] partial from the leak-free latent -------
    pred_ba = oof_ridge(cond, ba)
    pt, ci, n = boot_partial(pred_ba, ba, Z, rng)
    rows.append(dict(metric="ba_partial_ridge_latent", value=pt,
                     ci_lo=ci[0], ci_hi=ci[1], n=n,
                     ref_old_ridge=REF_RIDGE_BA, ref_old_flow=REF_FLOW_BA,
                     ref_ceiling=REF_CEILING))

    # --- secondary sanity: feh recoverability from the same latent -----------
    pred_feh = oof_ridge(cond, feh)
    ok = np.isfinite(pred_feh) & np.isfinite(feh)
    r2 = (1.0 - np.sum((feh[ok] - pred_feh[ok]) ** 2)
          / np.sum((feh[ok] - feh[ok].mean()) ** 2)) if ok.sum() > 100 else np.nan
    rows.append(dict(metric="feh_r2_ridge_latent", value=float(r2),
                     ci_lo=np.nan, ci_hi=np.nan, n=int(ok.sum()),
                     ref_old_ridge=REF_RIDGE_FEH_R2, ref_old_flow=np.nan,
                     ref_ceiling=np.nan))

    out = fdir / "ridge_ceiling_probe.csv"
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)

    print()
    print("=" * 72)
    print(df.to_string(index=False))
    print("=" * 72)

    delta = pt - REF_RIDGE_BA
    print(f"\n[probe] Ba partial: {pt:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]  "
          f"vs old ridge {REF_RIDGE_BA:.3f}  (delta {delta:+.3f})")
    print(f"[probe] headroom to the true-spectrum ceiling: "
          f"{REF_CEILING - pt:+.3f}")
    if ci[0] <= REF_RIDGE_BA <= ci[1]:
        print("[probe] VERDICT: the old value sits INSIDE the new CI -> the new\n"
              "        encoder does NOT move the Ba signal. The flow tracks the\n"
              "        ridge to 0.004, so a flow rebuild would not move it either.\n"
              "        Reuse the existing fig_flow_ba; do not spend the GPU-h.")
    elif pt > REF_RIDGE_BA:
        print("[probe] VERDICT: Ba signal INCREASED beyond the old ridge. A flow\n"
              "        rebuild is now justified -- and you know the expected size\n"
              "        before paying for it.")
    else:
        print("[probe] VERDICT: Ba signal DECREASED. Investigate before rebuilding;\n"
              "        the new GALAH supervision may have reshaped the shared stream.")
    print(f"\n[probe] -> {out}")
    print("[probe] NOTE: the dust/DIB figure has no ridge analogue and still\n"
          "        requires the flow arms if you want it regenerated.")


if __name__ == "__main__":
    main()
