#!/usr/bin/env python3
"""Collect the supervised modality-dropout arms and score them against FAME.

The supervised master and FAME's fine-tune master are DIFFERENT populations --
they overlap only 16-19% of stars -- so the headline R2 in the two summary files
is not a head-to-head. This script re-scores both models on the intersection of
their test sets, which is the only fair comparison, and prints the unmatched
numbers alongside so the difference is visible rather than assumed.

    python analysis/collect_supervised_mdrop.py                  # tables to stdout
    python analysis/collect_supervised_mdrop.py --md docs/x.md   # rewrite a doc

Both sides are FAITHFUL ablations: the supervised arms run
``drop_eval_mode=ablate`` (mask=False + modality tensor dropped, so the model
sees true absence) and FAME's tx arms zero the mask before the backbone. Neither
is the feature-zero drop that inflated the older probe numbers -- see
docs/ notes on the shared_mean leak.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
LOGS = REPO / "multimodal_alignment" / "logs"
SUP = LOGS / "supervised_mdrop"
ENC = LOGS / ("align_perceiver_min1_recon1pass_cov1_galahabund"
              "_keplernewprot_pat60_s1")

# TASKS is now built per-encoder by _tasks(); see --enc.
# task -> (supervised label col, FAME true col, FAME pred col, FAME arm files).
# activity keeps its drop predictions in a SEPARATE testdrop file; vsini carries
# them as an extra column on the one prediction file. Hence the two shapes.
def _tasks(ENC: Path) -> dict:
  return {
      "activity": dict(
          native="lamost",
          fame_true="logRpHK_true", fame_pred="logRpHK_pred",
          fame_full=ENC / "activity_xgb_testdrop"
                        / "predictions__full__unfrozen_tx_noew_mdrop50.csv",
          fame_drop=ENC / "activity_xgb_testdrop"
                        / "predictions__full__unfrozen_tx_noew_mdrop50"
                          "_testdrop100_lamost.csv",
          fame_drop_col=None,
      ),
      "vsini": dict(
          native="apogee,galah",
          fame_true="log_vsini_true", fame_pred="log_vsini_pred",
          fame_full=ENC / "vsini_tx" / "predictions__full__unfrozen_tx_mdrop50.csv",
          fame_drop=None,
          fame_drop_col="log_vsini_pred_drop",
      ),
  }


TASKS = _tasks(ENC)


def r2(y: np.ndarray, p: np.ndarray) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(1.0 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def _read(path: Path, index: str = "gaia_source_id") -> pd.DataFrame:
    df = pd.read_csv(path).set_index(index)
    # Defensive: a duplicated star id would silently reweight the metric.
    return df[~df.index.duplicated(keep="first")]


def unmatched(task: str, sup_dir: Path) -> pd.DataFrame:
    rows = []
    for pct in ("00", "50"):
        f = sup_dir / task / f"summary_lf100_mdrop{pct}.csv"
        if not f.exists():
            continue
        s = pd.read_csv(f).iloc[0]
        rows.append(dict(
            arm=f"supervised p{pct}", n_train=int(s["n_train"]),
            n_test=int(s["n_test"]), R2=s["r2"], R2_drop=s["r2_drop"],
            R2_drop_nonempty=s["r2_drop_nonempty"],
            n_empty=int(s["n_test_drop_empty"]), mode=s["drop_eval_mode"]))
    return pd.DataFrame(rows)


def matched(task: str, sup_dir: Path) -> tuple[pd.DataFrame, int]:
    cfg = TASKS[task]
    fame = _read(cfg["fame_full"])
    if cfg["fame_drop"] is not None:
        fdrop_df = _read(cfg["fame_drop"])
        fame_drop = fdrop_df[cfg["fame_pred"]]
    else:
        fdrop_df = fame
        fame_drop = fame[cfg["fame_drop_col"]]

    rows, ids = [], None
    sups = {}
    for pct in ("00", "50"):
        f = sup_dir / task / f"predictions_lf100_mdrop{pct}.csv"
        if not f.exists():
            continue
        sups[pct] = _read(f)
        ids = sups[pct].index if ids is None else ids.intersection(sups[pct].index)
    if ids is None:
        raise SystemExit(f"[fatal] no supervised predictions for {task}")
    ids = ids.intersection(fame.index).intersection(fdrop_df.index)

    # The whole comparison rests on the two files describing the SAME stars with
    # the SAME labels. Assert it rather than trusting the join.
    ref = sups[sorted(sups)[0]].loc[ids, "y_true"].to_numpy(float)
    got = fame.loc[ids, cfg["fame_true"]].to_numpy(float)
    if not np.allclose(ref, got, atol=1e-4, equal_nan=True):
        bad = int((~np.isclose(ref, got, atol=1e-4, equal_nan=True)).sum())
        raise SystemExit(f"[fatal] {task}: labels disagree on {bad:,}/{len(ids):,} "
                         "matched stars -- the two masters are not the same label.")

    y = ref
    for pct, s in sups.items():
        rows.append(dict(arm=f"supervised p{pct}", n=len(ids),
                         R2=r2(y, s.loc[ids, "y_pred"]),
                         R2_drop=r2(y, s.loc[ids, "y_pred_drop"])))
    rows.append(dict(arm="FAME unfrozen_tx p50", n=len(ids),
                     R2=r2(y, fame.loc[ids, cfg["fame_pred"]]),
                     R2_drop=r2(y, fame_drop.loc[ids])))
    return pd.DataFrame(rows), len(ids)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sup-dir", default=str(SUP),
                    help="root holding <task>/summary_lf100_mdrop*.csv")
    ap.add_argument("--enc", default=str(ENC),
                    help="alignment run dir to read FAME predictions from "
                         "(default: the adopted s1 encoder)")
    ap.add_argument("--tasks", default="activity,vsini")
    ap.add_argument("--md", default=None, help="also write a markdown table here")
    args = ap.parse_args()

    sup_dir = Path(args.sup_dir)
    global TASKS
    if Path(args.enc) != ENC:
        print(f"[enc] FAME predictions from {args.enc}")
    TASKS = _tasks(Path(args.enc))
    out = []
    for task in [t.strip() for t in args.tasks.split(",") if t.strip()]:
        cfg = TASKS[task]
        um = unmatched(task, sup_dir)
        mm, n = matched(task, sup_dir)
        out.append(f"\n### {task}  (drop = {cfg['native']})\n")
        out.append("**Own test set** (NOT comparable to FAME -- different population)\n")
        out.append(um.to_markdown(index=False, floatfmt=".4f"))
        out.append(f"\n**Matched stars** (n={n:,}, labels asserted identical)\n")
        out.append(mm.to_markdown(index=False, floatfmt=".4f"))
        out.append("")

    text = "\n".join(out)
    print(text)
    if args.md:
        Path(args.md).write_text(text.lstrip("\n"))
        print(f"\n[wrote] {args.md}")


if __name__ == "__main__":
    main()
