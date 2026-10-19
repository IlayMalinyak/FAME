"""Single-figure overview of all binarity classification channels.

The fine-tune run fits ~10 binary classifiers (per-survey channels +
physical aggregates), all heavily imbalanced. This collapses them into one
4-panel figure so the whole binarity story is readable at a glance:

  [A] ROC curve overlay      — discrimination, AUC in legend, chance diagonal
  [B] PR curve overlay       — imbalance-honest; each channel's base rate is
                               drawn as a faint dotted line (PR chance level)
  [C] ROC-AUC forest         — AUC ± 95% bootstrap CI, grouped/sorted
  [D] PR-AUC lift            — PR-AUC / base-rate (how many× above random),
                               the fair cross-channel score under imbalance

Channels are colored by concept family (eclipsing / sb2 / astrometric /
wide); physical aggregates are solid+bold, per-survey channels dashed.

Reads:
  <run_dir>/fine_tune_summary{_tag}.json                 — scalars + CIs
  <run_dir>/fine_tune_predictions{_tag}/<ch>__<split>__uq.npz  — p_cal, y_true

Writes:
  <run_dir>/fine_tune_plots{_tag}/binarity_overview__<split>.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve, precision_recall_curve


# Concept family → color. Per-survey vs physical-aggregate → linestyle/width.
_FAMILY_COLOR = {
    "eclipsing":   "#1b9e77",
    "sb2":         "#d95f02",
    "astrometric": "#7570b3",
    "wide":        "#e7298a",
}


def _classify(label: str) -> tuple[str, bool]:
    """Return (family, is_physical) for a channel label."""
    is_phys = label.startswith("phys_")
    core = label[len("phys_"):] if is_phys else label
    if core.startswith("eclipsing"):
        fam = "eclipsing"
    elif core.startswith("sb2"):
        fam = "sb2"
    elif core.startswith("astrometric"):
        fam = "astrometric"
    elif core.startswith("wide"):
        fam = "wide"
    else:
        fam = "other"
    return fam, is_phys


def _style(label: str) -> dict:
    fam, is_phys = _classify(label)
    color = _FAMILY_COLOR.get(fam, "0.4")
    if is_phys:
        return {"color": color, "lw": 2.4, "ls": "-", "alpha": 0.95}
    return {"color": color, "lw": 1.3, "ls": "--", "alpha": 0.8}


def build_overview(run_dir: Path, output_tag: str = "",
                   split: str = "full") -> Path:
    tag = f"_{output_tag}" if output_tag else ""
    summary = json.loads((run_dir / f"fine_tune_summary{tag}.json").read_text())
    preds_dir = run_dir / f"fine_tune_predictions{tag}"

    rows = [r for r in summary.get("rows", [])
            if r.get("kind") == "classification" and r.get("split_mode") == split]
    if not rows:
        raise SystemExit(f"no classification rows for split={split} in {run_dir}")

    # Sort: physical aggregates first within each family, then by ROC-AUC desc.
    def _sort_key(r):
        fam, is_phys = _classify(r["label"])
        return (fam, not is_phys, -r.get("roc_auc", 0.0))
    rows = sorted(rows, key=_sort_key)

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 12.5))
    fig.suptitle(
        f"Binarity — all channels ({summary.get('output_tag') or 'baseline'}, "
        f"split={split}, probe={rows[0].get('probe','?')}, "
        f"space={rows[0].get('space','?')})", fontsize=14)
    axA, axB = axes[0]
    axC, axD = axes[1]

    forest_y, forest_auc, forest_lo, forest_hi, forest_col, forest_lab = \
        [], [], [], [], [], []
    lift_val, lift_col, lift_lab = [], [], []

    for i, r in enumerate(rows):
        lbl = r["label"]
        st = _style(lbl)
        npz = preds_dir / f"{lbl}__{split}__uq.npz"
        base = r.get("n_pos", 0) / max(r.get("n_pos", 0) + r.get("n_neg", 0), 1)

        # ---- curves from saved calibrated probabilities ----
        if npz.exists():
            z = np.load(npz)
            y = np.asarray(z["y_true"], dtype=np.int32)
            p = np.asarray(z["p_cal"], dtype=np.float64)
            if len(np.unique(y)) > 1:
                fpr, tpr, _ = roc_curve(y, p)
                axA.plot(fpr, tpr, label=f"{lbl}  ({r.get('roc_auc',float('nan')):.3f})",
                         **st)
                prec, rec, _ = precision_recall_curve(y, p)
                axB.plot(rec, prec, label=f"{lbl}  ({r.get('pr_auc',float('nan')):.3f})",
                         **st)
                axB.axhline(base, color=st["color"], ls=":", lw=0.7, alpha=0.4)

        # ---- forest + lift bookkeeping ----
        forest_lab.append(lbl); forest_col.append(st["color"])
        forest_auc.append(r.get("roc_auc", float("nan")))
        forest_lo.append(r.get("roc_auc_ci_lo", float("nan")))
        forest_hi.append(r.get("roc_auc_ci_hi", float("nan")))
        pr = r.get("pr_auc", float("nan"))
        lift_val.append(pr / base if base > 0 else float("nan"))
        lift_col.append(st["color"]); lift_lab.append(lbl)

    # ---- [A] ROC ----
    axA.plot([0, 1], [0, 1], "k:", lw=1, alpha=0.5)
    axA.set_xlabel("false positive rate"); axA.set_ylabel("true positive rate")
    axA.set_title("ROC (AUC in legend)", fontsize=11)
    axA.legend(fontsize=7, loc="lower right", ncol=1)
    axA.set_xlim(0, 1); axA.set_ylim(0, 1.01); axA.grid(alpha=0.25)

    # ---- [B] PR ----
    axB.set_xlabel("recall"); axB.set_ylabel("precision")
    axB.set_title("Precision-Recall (AUC in legend; dotted = base rate)",
                  fontsize=11)
    axB.legend(fontsize=7, loc="upper right", ncol=1)
    axB.set_xlim(0, 1); axB.set_ylim(0, 1.01); axB.grid(alpha=0.25)

    # ---- [C] ROC-AUC forest ----
    y = np.arange(len(forest_lab))
    auc = np.array(forest_auc); lo = np.array(forest_lo); hi = np.array(forest_hi)
    err = np.vstack([auc - lo, hi - auc])
    err = np.where(np.isfinite(err), err, 0.0)
    axC.errorbar(auc, y, xerr=err, fmt="o", color="0.2", ecolor="0.5",
                 capsize=3, ms=6, zorder=3)
    for yi, c in zip(y, forest_col):
        axC.scatter([auc[yi]], [yi], color=c, s=60, zorder=4)
    axC.axvline(0.5, color="r", ls=":", lw=1, alpha=0.6, label="chance")
    axC.set_yticks(y); axC.set_yticklabels(forest_lab, fontsize=9)
    axC.invert_yaxis()
    axC.set_xlabel("ROC-AUC (± 95% bootstrap CI)")
    axC.set_title("ROC-AUC forest", fontsize=11)
    axC.set_xlim(0.45, 1.0); axC.grid(alpha=0.25, axis="x")
    axC.legend(fontsize=8, loc="lower left")

    # ---- [D] PR-AUC lift over base rate ----
    lift = np.array(lift_val)
    axD.barh(y, lift, color=lift_col, alpha=0.85)
    for yi, v in zip(y, lift):
        if np.isfinite(v):
            axD.text(v, yi, f" {v:.0f}×", va="center", fontsize=8)
    axD.axvline(1.0, color="r", ls=":", lw=1, alpha=0.6, label="random (1×)")
    axD.set_yticks(y); axD.set_yticklabels(forest_lab, fontsize=9)
    axD.invert_yaxis()
    axD.set_xlabel("PR-AUC / base-rate  (× above random)")
    axD.set_title("PR-AUC lift (imbalance-corrected)", fontsize=11)
    axD.set_xscale("log"); axD.grid(alpha=0.25, axis="x")
    axD.legend(fontsize=8, loc="lower right")

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = run_dir / f"fine_tune_plots{tag}" / f"binarity_overview__{split}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130); plt.close(fig)
    print(f"[binarity_overview] wrote {out}")
    return out


def build_roc_only(run_dir: Path, output_tag: str = "",
                   split: str = "full") -> Path:
    """Standalone ROC-curve overlay for all binarity channels (no other panels)."""
    tag = f"_{output_tag}" if output_tag else ""
    summary = json.loads((run_dir / f"fine_tune_summary{tag}.json").read_text())
    preds_dir = run_dir / f"fine_tune_predictions{tag}"
    rows = [r for r in summary.get("rows", [])
            if r.get("kind") == "classification" and r.get("split_mode") == split]
    if not rows:
        raise SystemExit(f"no classification rows for split={split} in {run_dir}")

    def _sort_key(r):
        fam, is_phys = _classify(r["label"])
        return (fam, not is_phys, -r.get("roc_auc", 0.0))
    rows = sorted(rows, key=_sort_key)

    fig, ax = plt.subplots(figsize=(9.0, 8.5))
    fig.suptitle(
        f"Binarity ROC — all channels "
        f"({summary.get('output_tag') or 'baseline'}, split={split}, "
        f"probe={rows[0].get('probe','?')})", fontsize=13)
    for r in rows:
        lbl = r["label"]
        npz = preds_dir / f"{lbl}__{split}__uq.npz"
        if not npz.exists():
            continue
        z = np.load(npz)
        y = np.asarray(z["y_true"], dtype=np.int32)
        p = np.asarray(z["p_cal"], dtype=np.float64)
        if len(np.unique(y)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, label=f"{lbl}  (AUC {r.get('roc_auc',float('nan')):.3f})",
                **_style(lbl))
    ax.plot([0, 1], [0, 1], "k:", lw=1, alpha=0.5, label="chance")
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.grid(alpha=0.25)
    ax.legend(fontsize=9, loc="lower right")
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = run_dir / f"fine_tune_plots{tag}" / f"binarity_roc__{split}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140); plt.close(fig)
    print(f"[binarity_overview] wrote {out}")
    return out


def build_uq_overview(run_dir: Path, output_tag: str = "",
                      split: str = "full") -> Path:
    """Single-figure UQ dashboard across all binarity channels.

      [A] ECE raw → calibrated   — did isotonic make probabilities honest?
      [B] Conformal coverage vs target (90% & 68%) — does the guarantee hold?
      [C] Set composition @ 90%  — singleton (decisive) / empty / both (abstain)
      [D] Set composition @ 68%  — same, tighter confidence → more abstention

    All values come from the summary scalars (no NPZ needed)."""
    tag = f"_{output_tag}" if output_tag else ""
    summary = json.loads((run_dir / f"fine_tune_summary{tag}.json").read_text())
    rows = [r for r in summary.get("rows", [])
            if r.get("kind") == "classification" and r.get("split_mode") == split]
    if not rows:
        raise SystemExit(f"no classification rows for split={split} in {run_dir}")

    def _sort_key(r):
        fam, is_phys = _classify(r["label"])
        return (fam, not is_phys, -r.get("roc_auc", 0.0))
    rows = sorted(rows, key=_sort_key)
    labels = [r["label"] for r in rows]
    y = np.arange(len(rows))

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 12.0))
    fig.suptitle(
        f"Binarity UQ — all channels ({summary.get('output_tag') or 'baseline'}, "
        f"split={split}, probe={rows[0].get('probe','?')})", fontsize=14)
    axA, axB = axes[0]
    axC, axD = axes[1]

    # ---- [A] ECE raw -> cal (dumbbell, log-x) ----
    ece_raw = np.array([r.get("ece_raw", np.nan) for r in rows])
    ece_cal = np.array([r.get("ece_cal", np.nan) for r in rows])
    eps = 1e-4
    ece_raw_p = np.clip(ece_raw, eps, None)
    ece_cal_p = np.clip(ece_cal, eps, None)
    for yi, (a, b) in enumerate(zip(ece_raw_p, ece_cal_p)):
        axA.plot([a, b], [yi, yi], "-", color="0.6", lw=1.5, zorder=1)
    axA.scatter(ece_raw_p, y, color="#d95f02", s=55, label="raw", zorder=3)
    axA.scatter(ece_cal_p, y, color="#1b9e77", s=55, label="isotonic-calibrated", zorder=3)
    axA.set_yticks(y); axA.set_yticklabels(labels, fontsize=9); axA.invert_yaxis()
    axA.set_xscale("log"); axA.set_xlabel("Expected Calibration Error (lower=better)")
    axA.set_title("Calibration: raw → isotonic", fontsize=11)
    axA.legend(fontsize=8, loc="lower right"); axA.grid(alpha=0.25, axis="x")

    # ---- [B] coverage vs target (90% & 68%) ----
    cov90 = np.array([r.get("conformal_a0.10_coverage", np.nan) for r in rows])
    cov68 = np.array([r.get("conformal_a0.32_coverage", np.nan) for r in rows])
    axB.axvline(0.90, color="#3b6fb6", ls="--", lw=1.2, alpha=0.7, label="target 90%")
    axB.axvline(0.68, color="#cc6677", ls="--", lw=1.2, alpha=0.7, label="target 68%")
    axB.scatter(cov90, y, color="#3b6fb6", s=55, label="empirical 90%", zorder=3)
    axB.scatter(cov68, y, color="#cc6677", s=55, marker="s", label="empirical 68%", zorder=3)
    axB.set_yticks(y); axB.set_yticklabels(labels, fontsize=9); axB.invert_yaxis()
    axB.set_xlabel("empirical conformal coverage")
    axB.set_title("Coverage vs guarantee", fontsize=11)
    axB.set_xlim(0.5, 1.0); axB.legend(fontsize=8, loc="lower left")
    axB.grid(alpha=0.25, axis="x")

    # ---- [C]/[D] set composition stacked bars ----
    def _stack(ax, a_tag, title):
        single = np.array([r.get(f"conformal_a{a_tag}_frac_singleton", np.nan) for r in rows])
        empty  = np.array([r.get(f"conformal_a{a_tag}_frac_empty", np.nan) for r in rows])
        both   = np.array([r.get(f"conformal_a{a_tag}_frac_both", np.nan) for r in rows])
        ax.barh(y, single, color="#1b9e77", label="singleton (decisive)")
        ax.barh(y, empty, left=single, color="0.7", label="empty (abstain)")
        ax.barh(y, both, left=single + empty, color="#d95f02", label="both (abstain)")
        for yi, s in zip(y, single):
            if np.isfinite(s):
                ax.text(min(s, 0.97), yi, f"{s*100:.0f}% ", va="center", ha="right",
                        fontsize=7, color="white")
        ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9); ax.invert_yaxis()
        ax.set_xlim(0, 1); ax.set_xlabel("fraction of test stars")
        ax.set_title(title, fontsize=11); ax.legend(fontsize=8, loc="lower right")

    _stack(axC, "0.10", "Prediction-set composition @ 90%")
    _stack(axD, "0.32", "Prediction-set composition @ 68%")

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = run_dir / f"fine_tune_plots{tag}" / f"binarity_uq_overview__{split}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130); plt.close(fig)
    print(f"[binarity_overview] wrote {out}")
    return out


def build_set_composition(run_dir: Path, output_tag: str = "",
                          split: str = "full") -> Path:
    """Prediction-set composition @ 90% and @ 68%, with singletons split into
    CORRECT vs WRONG.

    Per-star conformal sets are reconstructed from the saved calibrated test
    probabilities and the per-channel τ in the summary:
        contains_1 = p_cal ≥ 1 − τ     contains_0 = p_cal ≤ τ
    A singleton is a set of size 1; it is "correct" iff its single class equals
    the true label. Each bar decomposes ALL test stars into:
        singleton-correct | singleton-wrong | empty (abstain) | both (abstain)

    NOTE singleton-accuracy ≠ precision: singletons include confident
    NEGATIVES ({0}) and confident POSITIVES ({1}). Precision is specifically
    the positive-set purity, annotated separately as 'P+'.
    """
    tag = f"_{output_tag}" if output_tag else ""
    summary = json.loads((run_dir / f"fine_tune_summary{tag}.json").read_text())
    preds_dir = run_dir / f"fine_tune_predictions{tag}"
    rows = [r for r in summary.get("rows", [])
            if r.get("kind") == "classification" and r.get("split_mode") == split]
    if not rows:
        raise SystemExit(f"no classification rows for split={split} in {run_dir}")

    def _sort_key(r):
        fam, is_phys = _classify(r["label"])
        return (fam, not is_phys, -r.get("roc_auc", 0.0))
    rows = sorted(rows, key=_sort_key)
    labels = [r["label"] for r in rows]
    y = np.arange(len(rows))

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 0.55 * len(rows) + 2.5))
    fig.suptitle(
        f"Binarity prediction-set composition ({summary.get('output_tag') or 'baseline'}, "
        f"split={split}, probe={rows[0].get('probe','?')})  —  singletons split correct/wrong",
        fontsize=13)

    def _panel(ax, a_tag, target):
        s_corr, s_wrong, f_empty, f_both, annots = [], [], [], [], []
        for r in rows:
            lbl = r["label"]
            tau = r.get(f"conformal_a{a_tag}_tau", np.nan)
            npz = preds_dir / f"{lbl}__{split}__uq.npz"
            if not npz.exists() or not np.isfinite(tau):
                s_corr.append(np.nan); s_wrong.append(np.nan)
                f_empty.append(np.nan); f_both.append(np.nan); annots.append("")
                continue
            z = np.load(npz)
            p = np.asarray(z["p_cal"], dtype=np.float64)
            yt = np.asarray(z["y_true"], dtype=np.int32)
            n = len(yt)
            c1 = p >= 1.0 - tau
            c0 = p <= tau
            size = c0.astype(int) + c1.astype(int)
            sing = size == 1
            pred1 = sing & c1                       # confident-positive set ({1})
            pred0 = sing & c0 & ~c1                 # confident-negative set ({0})
            corr = (pred1 & (yt == 1)) | (pred0 & (yt == 0))
            s_corr.append(corr.mean())
            s_wrong.append((sing & ~corr).mean())
            f_empty.append((size == 0).mean())
            f_both.append((size == 2).mean())
            # singleton accuracy + positive precision (P+) + n positive-calls
            n_sing = int(sing.sum()); n_pos_call = int(pred1.sum())
            sing_acc = corr.sum() / n_sing if n_sing else np.nan
            prec_pos = (pred1 & (yt == 1)).sum() / n_pos_call if n_pos_call else np.nan
            annots.append(f"acc={sing_acc:.3f}  P+={prec_pos:.2f} (n={n_pos_call})")

        s_corr = np.array(s_corr); s_wrong = np.array(s_wrong)
        f_empty = np.array(f_empty); f_both = np.array(f_both)
        ax.barh(y, s_corr, color="#1b9e77", label="singleton correct")
        ax.barh(y, s_wrong, left=s_corr, color="#e41a1c", label="singleton WRONG")
        ax.barh(y, f_empty, left=s_corr + s_wrong, color="0.7", label="empty (abstain)")
        ax.barh(y, f_both, left=s_corr + s_wrong + f_empty, color="#d95f02",
                label="both (abstain)")
        for yi, an in zip(y, annots):
            ax.text(1.005, yi, an, va="center", ha="left", fontsize=7,
                    family="monospace", transform=ax.get_yaxis_transform())
        ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9); ax.invert_yaxis()
        ax.set_xlim(0, 1); ax.set_xlabel("fraction of test stars")
        ax.set_title(f"@ {target} (α={float(a_tag):g})", fontsize=11)
        ax.legend(fontsize=8, loc="lower left")

    _panel(axes[0], "0.10", "90%")
    _panel(axes[1], "0.32", "68%")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = run_dir / f"fine_tune_plots{tag}" / f"binarity_set_composition__{split}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"[binarity_overview] wrote {out}")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="One-figure overview of all binarity channels.")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--output-tag", default="")
    p.add_argument("--split", default="full", choices=["full", "clean"])
    p.add_argument("--both-splits", action="store_true",
                   help="Emit both full and clean overviews.")
    p.add_argument("--roc-only", action="store_true",
                   help="Emit only the ROC-curve overlay (no PR/forest/lift panels).")
    p.add_argument("--uq", action="store_true",
                   help="Emit the UQ dashboard (ECE / coverage / set-composition).")
    args = p.parse_args()
    splits = ("full", "clean") if args.both_splits else (args.split,)
    for s in splits:
        if args.uq:
            build_uq_overview(args.run_dir, args.output_tag, s)
        elif args.roc_only:
            build_roc_only(args.run_dir, args.output_tag, s)
        else:
            build_overview(args.run_dir, args.output_tag, s)


if __name__ == "__main__":
    main()
