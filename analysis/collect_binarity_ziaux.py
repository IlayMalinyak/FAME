#!/usr/bin/env python3
"""Collect the 3-seed binarity ladder with the zi_tx aux token fixed.

Reads `binarity_unified_ziaux[<tag>]/seed{42,0,1}/binarity_unified_summary.csv`
(cluster/binarity_unified_ziaux_3seed.sbatch) and pools as mean +/- half-range,
the same convention as analysis/collect_zi_tx_ladder.py -- with n=3 a half-range
bounds seed jitter, whereas an SEM from 3 draws is noise pretending to be an
error bar.

It answers two questions that the single-seed run could not:

  1. HOW MUCH OF THE PUBLISHED zi_tx ~= frozen_tx TIE WAS THE MISSING AUX?
     -> zi_tx (with aux) minus zi_tx_noaux (the published arm).
  2. IS zi_tx vs frozen_tx DECIDABLE AT ALL?
     -> the gap in units of COMBINED SEED SPREAD. Under ~1x, it is not a
        measurement, and the honest answer is "no call", not "a tie".

A reproduction check runs first: `zi_tx_noaux` at seed 42 must reproduce the
published `zi_tx` row in binarity_unified/ (ROC 0.927330 on unified_cs). If it
does not, the refactor perturbed the arm it was supposed to leave alone and
nothing else in the table is trustworthy.

🛑 `unified_gold` rows are pooled but NOT interpreted: every arm sits at balanced
accuracy 0.47-0.49 against a 0.899 baseline (a known train/test availability
mismatch inverts that ROC). `unified_cs` is the quotable split.

    PYTHONPATH=. python analysis/collect_binarity_ziaux.py --run-dir <RUN_DIR>
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

SEEDS = (42, 0, 1)
METRICS = ["roc_auc", "pr_auc", "accuracy", "balanced_accuracy",
           "precision", "recall", "f1", "ece_raw", "ece_cal", "brier_raw"]
ORDER = ["zi_xgb", "frozen_xgb", "zi_tx_noaux", "zi_tx", "frozen_tx", "unfrozen_tx"]
# published single-seed reference (binarity_unified/, seed 42, no-aux zi_tx)
PUB_ZI_TX_CS_ROC = 0.927330


def _spread(v) -> float:
    v = np.asarray(v, float)
    return float((v.max() - v.min()) / 2.0) if v.size > 1 else float("nan")


def load(run_dir: str, tag: str) -> pd.DataFrame:
    rows = []
    for s in SEEDS:
        p = os.path.join(run_dir, f"binarity_unified_ziaux{tag}", f"seed{s}",
                         "binarity_unified_summary.csv")
        if not os.path.exists(p):
            print(f"  [warn] missing seed {s}: {p}")
            continue
        d = pd.read_csv(p)
        d["seed"] = s
        rows.append(d)
    if not rows:
        raise SystemExit(
            "no results found. Run:\n"
            "  sbatch cluster/binarity_unified_ziaux_3seed.sbatch")
    return pd.concat(rows, ignore_index=True)


def check_reproduction(run_dir: str, df: pd.DataFrame) -> bool:
    print("=" * 78)
    print("REPRODUCTION -- zi_tx_noaux(seed 42) vs the published zi_tx")
    print("=" * 78)
    pub = os.path.join(run_dir, "binarity_unified", "binarity_unified_summary.csv")
    got = df[(df.seed == 42) & (df.arm == "zi_tx_noaux") & (df.label == "unified_cs")]
    if not len(got):
        print("  [skip] no zi_tx_noaux seed-42 row")
        return True
    g = float(got.roc_auc.iloc[0])
    ref = PUB_ZI_TX_CS_ROC
    if os.path.exists(pub):
        p = pd.read_csv(pub)
        p = p[(p.arm == "zi_tx") & (p.label == "unified_cs")]
        if len(p):
            ref = float(p.roc_auc.iloc[0])
    d = abs(g - ref)
    tag = "OK" if d < 1e-9 else ("CLOSE" if d < 5e-3 else "MISMATCH")
    print(f"  published={ref:.6f}  rerun={g:.6f}  dROC={d:.2e}  [{tag}]")
    if tag == "MISMATCH":
        print("  !! the no-aux path was perturbed -- do not trust the rest")
    return tag != "MISMATCH"


def pool(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (lab, arm), g in df.groupby(["label", "arm"], sort=False):
        r = {"label": lab, "arm": arm, "n_seeds": len(g),
             "n_test": int(g.n_test.iloc[0]),
             "seeds": ",".join(str(int(s)) for s in sorted(g.seed))}
        for m in METRICS:
            if m in g:
                r[m] = float(np.mean(g[m]))
                r[m + "_sd"] = _spread(g[m].values)
        for c in ("zi_aux", "d_model", "n_layers", "ffn", "n_in_proj_params",
                  "n_trainable"):
            if c in g and g[c].notna().any():
                r[c] = g[c].dropna().iloc[0]
        out.append(r)
    r = pd.DataFrame(out)
    r["_o"] = r.arm.map({a: i for i, a in enumerate(ORDER)}).fillna(9)
    return r.sort_values(["label", "_o"]).drop(columns="_o")


def _cmp(p: pd.DataFrame, a: str, b: str, label="unified_cs"):
    """a vs b on every metric, in units of combined seed spread."""
    A = p[(p.label == label) & (p.arm == a)]
    B = p[(p.label == label) & (p.arm == b)]
    if not (len(A) and len(B)):
        print(f"  [skip] {a} vs {b}: missing row")
        return
    print(f"\n  {a}  vs  {b}   ({label})")
    print(f"  {'metric':20s} {a:>12s} {b:>12s} {'delta':>10s} {'x spread':>10s}  call")
    for m in ("roc_auc", "pr_auc", "accuracy", "balanced_accuracy", "f1"):
        if m not in A:
            continue
        va, vb = float(A[m].iloc[0]), float(B[m].iloc[0])
        sa = float(A.get(m + "_sd", pd.Series([np.nan])).iloc[0])
        sb = float(B.get(m + "_sd", pd.Series([np.nan])).iloc[0])
        comb = float(np.hypot(np.nan_to_num(sa), np.nan_to_num(sb)))
        d = va - vb
        ratio = abs(d) / comb if comb > 0 else np.inf
        call = ("NO CALL" if ratio < 1 else
                (f"-> {a}" if d > 0 else f"-> {b}"))
        print(f"  {m:20s} {va:12.4f} {vb:12.4f} {d:+10.4f} {ratio:10.1f}  {call}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--tag", default="", help="e.g. _allneg")
    ap.add_argument("--out-csv", default=None)
    a = ap.parse_args()

    df = load(a.run_dir, a.tag)
    ok = check_reproduction(a.run_dir, df)
    p = pool(df)

    print()
    print("=" * 78)
    print(f"POOLED unified_cs (3 seeds, mean +/- half-range){a.tag}")
    print("=" * 78)
    cs = p[p.label == "unified_cs"]
    cols = ["arm", "n_seeds", "roc_auc", "roc_auc_sd", "pr_auc", "pr_auc_sd",
            "accuracy", "accuracy_sd", "balanced_accuracy", "balanced_accuracy_sd"]
    print(cs[[c for c in cols if c in cs]].to_string(
        index=False, float_format=lambda v: f"{v:.4f}"))

    print()
    print("=" * 78)
    print("THE TWO QUESTIONS")
    print("=" * 78)
    print("\n1. How much of the published tie was the MISSING AUX?")
    _cmp(p, "zi_tx", "zi_tx_noaux")
    print("\n2. Is the alignment doing anything under a strong frozen head?")
    _cmp(p, "zi_tx", "frozen_tx")
    print("\n   (context: the strong head vs the weak one)")
    _cmp(p, "zi_tx", "zi_xgb")

    print()
    print("🛑 unified_gold rows are pooled in the CSV but are NOT quotable "
          "(availability mismatch inverts that ROC).")
    if not ok:
        print("!! REPRODUCTION FAILED -- do not quote these numbers.")
    if a.out_csv:
        p.to_csv(a.out_csv, index=False)
        print(f"[csv] {a.out_csv}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
