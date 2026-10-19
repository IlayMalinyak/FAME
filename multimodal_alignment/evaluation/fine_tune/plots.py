"""Plotting helpers for the fine-tune probe matrix.

One figure per (label, split_mode):
  - regression  → scatter grid (rows = probes, cols = feature spaces).
                  Each cell: y_pred vs y_true, identity line, RMSE/MAE/R²/r.
  - classification → confusion-matrix grid + ROC-overlay + PR-overlay.
                     Confusion grid: 2-row × 3-col (probes × spaces) of 2×2
                     confusion matrices with counts.
                     ROC/PR: one figure each, all (probe×space) curves overlaid
                     with AUCs in the legend, so you can compare models at a
                     glance.

Backend: matplotlib (Agg). No seaborn — keeps deps minimal.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Probe / space ordering — fixed so the grid is reproducible.
REG_PROBES = ("ridge", "mlp", "transformer")
CLS_PROBES = ("logistic", "mlp", "transformer")
FEATURE_SPACES = ("shared", "shared_mean", "residual", "full", "mean_full")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _index_predictions(predictions: dict, probes: tuple[str, ...]) -> dict:
    """{ (probe, space): pred_dict } → 2-D table by [probe][space]."""
    table: dict = {p: {} for p in probes}
    for (probe, space), pred in predictions.items():
        if probe in table:
            table[probe][space] = pred
    return table


def _annot(ax, text: str) -> None:
    ax.text(
        0.03, 0.97, text, transform=ax.transAxes, va="top", ha="left",
        fontsize=8, family="monospace",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.85),
    )


# ---------------------------------------------------------------------------
# Regression — scatter grid
# ---------------------------------------------------------------------------

def plot_regression_grid(predictions: dict,
                         metrics_rows: list[dict],
                         label: str, split_mode: str, target_name: str,
                         out_path: Path) -> None:
    """predictions: {(probe, space): {'y_true', 'y_pred'}}
    metrics_rows: list of result rows for this (label, split_mode), each row
                  carrying probe + space + RMSE/MAE/R²/pearson_r/bias.
    """
    table = _index_predictions(predictions, REG_PROBES)
    metric_lookup = {(r["probe"], r["space"]): r for r in metrics_rows}

    n_rows, n_cols = len(REG_PROBES), len(FEATURE_SPACES)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(4.2 * n_cols, 4.0 * n_rows), squeeze=False,
    )
    fig.suptitle(f"{label}  ({target_name}, split={split_mode})", fontsize=12)

    for i, probe in enumerate(REG_PROBES):
        for j, space in enumerate(FEATURE_SPACES):
            ax = axes[i][j]
            pred = table.get(probe, {}).get(space)
            row = metric_lookup.get((probe, space))
            ax.set_title(f"{probe} · {space}", fontsize=10)
            if pred is None or row is None:
                ax.text(0.5, 0.5, "no result", transform=ax.transAxes,
                        ha="center", va="center", color="0.6")
                ax.set_xticks([]); ax.set_yticks([])
                continue
            y_true = np.asarray(pred["y_true"], dtype=np.float64)
            y_pred = np.asarray(pred["y_pred"], dtype=np.float64)
            n = len(y_true)

            lo = float(min(y_true.min(), y_pred.min()))
            hi = float(max(y_true.max(), y_pred.max()))
            pad = 0.02 * (hi - lo if hi > lo else 1.0)
            lo -= pad; hi += pad

            if n > 6000:
                ax.hexbin(y_true, y_pred, gridsize=60, mincnt=1,
                          cmap="viridis", bins="log",
                          extent=(lo, hi, lo, hi))
            else:
                ax.scatter(y_true, y_pred, s=6, alpha=0.35, edgecolors="none")
            ax.plot([lo, hi], [lo, hi], "r--", lw=1, alpha=0.7)
            ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
            ax.set_aspect("equal", adjustable="box")
            if i == n_rows - 1:
                ax.set_xlabel(f"true {target_name}")
            if j == 0:
                ax.set_ylabel(f"pred {target_name}")

            _annot(
                ax,
                f"n={n}\n"
                f"R²   = {row.get('R2', float('nan')):.3f}\n"
                f"RMSE = {row.get('RMSE', float('nan')):.3f}\n"
                f"MAE  = {row.get('MAE', float('nan')):.3f}\n"
                f"r    = {row.get('pearson_r', float('nan')):.3f}\n"
                f"bias = {row.get('bias', float('nan')):+.3f}",
            )

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Classification — confusion matrix grid
# ---------------------------------------------------------------------------

def _confusion_2x2(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Returns [[TN, FP], [FN, TP]] for binary labels."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_pred = np.asarray(y_pred, dtype=np.int32)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    return np.array([[tn, fp], [fn, tp]], dtype=np.int64)


def plot_confusion_grid(predictions: dict,
                        metrics_rows: list[dict],
                        label: str, split_mode: str,
                        out_path: Path,
                        threshold: float = 0.5) -> None:
    table = _index_predictions(predictions, CLS_PROBES)
    metric_lookup = {(r["probe"], r["space"]): r for r in metrics_rows}

    n_rows, n_cols = len(CLS_PROBES), len(FEATURE_SPACES)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(3.6 * n_cols, 3.6 * n_rows), squeeze=False,
    )
    fig.suptitle(f"{label}  (confusion matrices, split={split_mode}, "
                 f"threshold={threshold:.2f})", fontsize=12)

    for i, probe in enumerate(CLS_PROBES):
        for j, space in enumerate(FEATURE_SPACES):
            ax = axes[i][j]
            pred = table.get(probe, {}).get(space)
            row = metric_lookup.get((probe, space))
            ax.set_title(f"{probe} · {space}", fontsize=10)
            if pred is None or row is None:
                ax.text(0.5, 0.5, "no result", transform=ax.transAxes,
                        ha="center", va="center", color="0.6")
                ax.set_xticks([]); ax.set_yticks([])
                continue
            y_true = pred["y_true"]
            y_score = pred["y_score"]
            y_pred_bin = (y_score >= threshold).astype(np.int32)
            cm = _confusion_2x2(y_true, y_pred_bin)
            ax.imshow(cm, cmap="Blues")
            for ii in range(2):
                for jj in range(2):
                    v = int(cm[ii, jj])
                    pct = 100.0 * v / max(cm.sum(), 1)
                    ax.text(
                        jj, ii, f"{v}\n({pct:.1f}%)",
                        ha="center", va="center", fontsize=9,
                        color="white" if v > cm.max() / 2 else "black",
                    )
            ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
            ax.set_xticklabels(["pred 0", "pred 1"])
            ax.set_yticklabels(["true 0", "true 1"])
            ax.set_xlabel(
                f"acc={row.get('accuracy', float('nan')):.3f}  "
                f"bal_acc={row.get('balanced_accuracy', float('nan')):.3f}\n"
                f"P={row.get('precision', float('nan')):.3f}  "
                f"R={row.get('recall', float('nan')):.3f}  "
                f"F1={row.get('f1', float('nan')):.3f}",
                fontsize=8,
            )

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Classification — ROC / PR overlay
# ---------------------------------------------------------------------------

def _roc_pr_curves(predictions: dict, metrics_rows: list[dict],
                   label: str, split_mode: str,
                   roc_out: Path, pr_out: Path) -> None:
    from sklearn.metrics import roc_curve, precision_recall_curve

    metric_lookup = {(r["probe"], r["space"]): r for r in metrics_rows}

    fig_r, ax_r = plt.subplots(figsize=(6.0, 5.4))
    fig_p, ax_p = plt.subplots(figsize=(6.0, 5.4))

    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    ci = 0
    for probe in CLS_PROBES:
        for space in FEATURE_SPACES:
            pred = predictions.get((probe, space))
            row = metric_lookup.get((probe, space))
            if pred is None or row is None:
                continue
            y_true = pred["y_true"]; y_score = pred["y_score"]
            if len(np.unique(y_true)) < 2:
                continue
            color = colors[ci % len(colors)]; ci += 1
            tag = f"{probe}·{space}"

            fpr, tpr, _ = roc_curve(y_true, y_score)
            auc = row.get("roc_auc", float("nan"))
            ax_r.plot(fpr, tpr, color=color, lw=1.2,
                       label=f"{tag}  AUC={auc:.3f}")

            prec, rec, _ = precision_recall_curve(y_true, y_score)
            ap = row.get("pr_auc", float("nan"))
            ax_p.plot(rec, prec, color=color, lw=1.2,
                       label=f"{tag}  AP={ap:.3f}")

    ax_r.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5)
    ax_r.set_xlabel("False positive rate"); ax_r.set_ylabel("True positive rate")
    ax_r.set_title(f"{label} — ROC curves  (split={split_mode})", fontsize=11)
    ax_r.set_xlim(0, 1); ax_r.set_ylim(0, 1)
    ax_r.legend(loc="lower right", fontsize=8); ax_r.grid(alpha=0.3)
    fig_r.tight_layout(); roc_out.parent.mkdir(parents=True, exist_ok=True)
    fig_r.savefig(roc_out, dpi=120); plt.close(fig_r)

    # PR baseline = class prior (positive rate)
    any_pred = next(iter(predictions.values()), None)
    if any_pred is not None:
        y_t = any_pred["y_true"]
        if len(y_t) > 0:
            prior = float(np.mean(y_t == 1))
            ax_p.axhline(prior, color="k", ls="--", lw=0.8, alpha=0.5,
                          label=f"prior={prior:.3f}")
    ax_p.set_xlabel("Recall"); ax_p.set_ylabel("Precision")
    ax_p.set_title(f"{label} — PR curves  (split={split_mode})", fontsize=11)
    ax_p.set_xlim(0, 1); ax_p.set_ylim(0, 1.02)
    ax_p.legend(loc="lower left", fontsize=8); ax_p.grid(alpha=0.3)
    fig_p.tight_layout(); pr_out.parent.mkdir(parents=True, exist_ok=True)
    fig_p.savefig(pr_out, dpi=120); plt.close(fig_p)


def plot_classification_curves(predictions: dict, metrics_rows: list[dict],
                               label: str, split_mode: str,
                               roc_out: Path, pr_out: Path) -> None:
    _roc_pr_curves(predictions, metrics_rows, label, split_mode, roc_out, pr_out)


# ---------------------------------------------------------------------------
# UQ plots — CQR bands (regression) + reliability + set-size (classification)
# ---------------------------------------------------------------------------

def _wilson_ci(k: np.ndarray, n: np.ndarray, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    """Wilson 95% interval for binomial proportions, vectorised. Returns (lo, hi)."""
    k = np.asarray(k, dtype=np.float64); n = np.asarray(n, dtype=np.float64)
    out_lo = np.zeros_like(n); out_hi = np.zeros_like(n)
    m = n > 0
    if not m.any():
        return out_lo, out_hi
    p = np.where(m, k / np.maximum(n, 1.0), 0.0)
    denom = 1.0 + (z * z) / np.maximum(n, 1.0)
    centre = (p + (z * z) / (2.0 * np.maximum(n, 1.0))) / denom
    rad = (z / denom) * np.sqrt(np.maximum(p * (1 - p) / np.maximum(n, 1.0)
                                            + (z * z) / (4.0 * n * n), 0.0))
    out_lo = np.where(m, np.clip(centre - rad, 0.0, 1.0), 0.0)
    out_hi = np.where(m, np.clip(centre + rad, 0.0, 1.0), 0.0)
    return out_lo, out_hi


def plot_regression_scatter_uq(y_true: np.ndarray, y_pred: np.ndarray,
                                width_outer: np.ndarray, width_inner: np.ndarray,
                                target_name: str, label: str, split_mode: str,
                                out_path: Path, probe: str = "?", space: str = "?",
                                outer_pct: int = 95, inner_pct: int = 68,
                                outer_cov: float | None = None,
                                inner_cov: float | None = None) -> None:
    """Single-axis median scatter colored by CQR interval width.

    Companion to plot_cqr_regression — instead of the 3-panel CQR figure
    (band overlay + coverage bar + width hist), this is *the* main scatter
    the reader sees, with per-point uncertainty encoded as colour.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    width_outer = np.asarray(width_outer, dtype=np.float64)
    width_inner = np.asarray(width_inner, dtype=np.float64)
    n = len(y_true)

    ss_res = float(((y_true - y_pred) ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.3),
                              gridspec_kw={"width_ratios": [1.7, 1.0]})
    fig.suptitle(
        f"{label}  ({target_name}, split={split_mode}, "
        f"probe={probe}, space={space}, n={n})",
        fontsize=12,
    )

    ax = axes[0]
    lo = float(min(y_true.min(), y_pred.min()))
    hi = float(max(y_true.max(), y_pred.max()))
    pad = 0.04 * (hi - lo if hi > lo else 1.0)
    lo -= pad; hi += pad

    # Color clip: cap at the 99th percentile of width to keep the colormap useful.
    vmax = float(np.quantile(width_outer, 0.99)) if n > 0 else 1.0
    vmin = float(np.quantile(width_outer, 0.01)) if n > 0 else 0.0
    if vmax <= vmin:
        vmax = vmin + 1e-6
    if n > 200_000:
        idx = np.random.RandomState(0).choice(n, 200_000, replace=False)
    else:
        idx = np.arange(n)
    order = np.argsort(-width_outer[idx])  # widest at the back, tightest on top
    idx = idx[order]
    sc = ax.scatter(y_true[idx], y_pred[idx], c=width_outer[idx],
                     cmap='viridis_r', s=4, alpha=0.55, edgecolors='none',
                     vmin=vmin, vmax=vmax)
    ax.plot([lo, hi], [lo, hi], "r--", lw=1, alpha=0.7)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"true {target_name}")
    ax.set_ylabel(f"pred {target_name}")
    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label(f"CQR {outer_pct}% interval width", fontsize=9)
    cov_str = ""
    if outer_cov is not None: cov_str += f"\nCQR{outer_pct} cov = {outer_cov:.3f}"
    if inner_cov is not None: cov_str += f"\nCQR{inner_pct} cov = {inner_cov:.3f}"
    _annot(ax, f"n={n}\nR² = {r2:.3f}\nmean w{outer_pct} = {width_outer.mean():.3f}"
                f"\nmean w{inner_pct} = {width_inner.mean():.3f}{cov_str}")

    # Width histogram (outer vs inner)
    ax = axes[1]
    ax.hist(width_inner, bins=50, alpha=0.55, color='#1b9e77',
            label=f"{inner_pct}% (μ={width_inner.mean():.3f})",
            histtype='stepfilled', edgecolor='none')
    ax.hist(width_outer, bins=50, alpha=0.55, color='#7570b3',
            label=f"{outer_pct}% (μ={width_outer.mean():.3f})",
            histtype='step', linewidth=1.5)
    ax.set_xlabel(f"interval width ({target_name})")
    ax.set_ylabel("count")
    ax.set_title("CQR interval widths", fontsize=10)
    ax.legend(loc='best', fontsize=8); ax.grid(alpha=0.3)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_regression_scatter_by_category(y_true: np.ndarray, y_pred: np.ndarray,
                                          categories: np.ndarray,
                                          target_name: str, label: str,
                                          split_mode: str, out_path: Path,
                                          probe: str = "?", space: str = "?",
                                          category_name: str = "category") -> None:
    """Single-axis median scatter colored by a per-row categorical column.

    Counterpart to ``plot_regression_scatter_uq`` (which colors by CQR
    width). Each unique category gets its own marker color; the side panel
    lists per-category R², RMSE, and n so per-method bias is visible at a
    glance.

    Missing categories (empty string / NaN) are bucketed as ``"unknown"``.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    cats_raw = np.asarray(categories)
    # Normalize categories — coerce to str and treat empty/None as "unknown".
    cats = np.array([(str(c) if (c is not None and str(c) != "" and str(c) != "nan")
                       else "unknown") for c in cats_raw])
    n = len(y_true)

    ss_res = float(((y_true - y_pred) ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    r2_all = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    # Sort categories by descending count (largest first → drawn underneath
    # so smaller classes pop out on top).
    uniq, counts = np.unique(cats, return_counts=True)
    order = np.argsort(-counts)
    uniq = uniq[order]; counts = counts[order]

    # Separate "unknown" — it dominates the field star count and would
    # obscure the named-cluster overlay if drawn with full opacity. Render
    # it as a faint grey background; named categories get colored markers
    # drawn on top.
    has_unknown = "unknown" in uniq
    named = [c for c in uniq if c != "unknown"]
    named_counts = {c: int(counts[list(uniq).index(c)]) for c in named}

    # Color cycle for NAMED categories only.
    if len(named) <= 10:
        cmap_colors = plt.get_cmap("tab10").colors
    elif len(named) <= 20:
        cmap_colors = plt.get_cmap("tab20").colors
    else:
        cmap_colors = plt.get_cmap("viridis")(np.linspace(0, 1, max(len(named), 1)))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5),
                              gridspec_kw={"width_ratios": [1.6, 1.0]})
    fig.suptitle(
        f"{label}  ({target_name}, split={split_mode}, "
        f"probe={probe}, space={space}, n={n})  —  color by {category_name}",
        fontsize=12,
    )

    ax = axes[0]
    lo = float(min(y_true.min(), y_pred.min()))
    hi = float(max(y_true.max(), y_pred.max()))
    pad = 0.04 * (hi - lo if hi > lo else 1.0)
    lo -= pad; hi += pad

    rng = np.random.RandomState(0)

    # Background layer: "unknown" as faint grey, subsampled if huge.
    if has_unknown:
        m = cats == "unknown"
        idx = np.flatnonzero(m)
        if len(idx) > 20_000:
            idx = rng.choice(idx, 20_000, replace=False)
        ax.scatter(y_true[idx], y_pred[idx], s=4, alpha=0.18,
                   color="0.65", edgecolors='none', label=None, zorder=1)

    # Foreground layer: named categories on top, larger + opaque.
    for i, cat in enumerate(named):
        m = cats == cat
        idx = np.flatnonzero(m)
        color = cmap_colors[i % len(cmap_colors)]
        ax.scatter(y_true[idx], y_pred[idx], s=22, alpha=0.85,
                   color=color, edgecolors='black', linewidths=0.4,
                   label=None, zorder=3)
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, alpha=0.7, zorder=2)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"true {target_name}")
    ax.set_ylabel(f"pred {target_name}")
    _annot(ax, f"n={n}\nR² (all) = {r2_all:.3f}")

    # Side panel: per-category R²/RMSE/bias/n table, sorted by n desc.
    # R² is suppressed (—) when the within-category true variance is too
    # small to support it (coeval clusters have std≈0 → R² is meaningless).
    ax = axes[1]
    ax.axis("off")
    rows = [f"{'catalog':<22}{'n':>8}{'R²':>8}{'RMSE':>8}{'bias':>9}"]
    rows.append("-" * 55)
    # Display order: named categories first (largest n first), then unknown.
    display_order = list(named) + (["unknown"] if has_unknown else [])
    min_std_for_r2 = 0.05  # dex — anything tighter is coeval, R² undefined
    for cat in display_order:
        m = cats == cat
        nc = int(m.sum())
        if nc < 5:
            rows.append(f"{cat[:22]:<22}{nc:>8} (too few)")
            continue
        yt, yp = y_true[m], y_pred[m]
        std_t = float(yt.std())
        rmse_c = float(np.sqrt(np.mean((yt - yp) ** 2)))
        bias_c = float(np.mean(yp - yt))
        if std_t < min_std_for_r2:
            r2_str = "    —"
        else:
            ss_r = float(((yt - yp) ** 2).sum())
            ss_t = float(((yt - yt.mean()) ** 2).sum())
            r2_c = 1.0 - ss_r / ss_t
            r2_str = f"{r2_c:>+8.3f}"
        rows.append(f"{cat[:22]:<22}{nc:>8}{r2_str:>8}{rmse_c:>8.3f}{bias_c:>+9.3f}")
    ax.text(0.0, 1.0, "\n".join(rows), transform=ax.transAxes,
             va="top", ha="left", family="monospace", fontsize=9)

    # Legend: named categories with their colors; "unknown" as grey at end.
    handles = []
    for i, cat in enumerate(named):
        color = cmap_colors[i % len(cmap_colors)]
        handles.append(plt.Line2D([0], [0], marker='o', linestyle='',
                                   color=color, markersize=6,
                                   markeredgecolor='black', markeredgewidth=0.4,
                                   alpha=0.95, label=f"{cat} ({named_counts[cat]})"))
    if has_unknown:
        n_unknown = int((cats == "unknown").sum())
        handles.append(plt.Line2D([0], [0], marker='o', linestyle='',
                                   color="0.65", markersize=6, alpha=0.5,
                                   label=f"unknown ({n_unknown})"))
    axes[0].legend(handles=handles, loc='upper left', fontsize=8,
                    framealpha=0.85, markerscale=1.1, ncol=1)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_classification_confidence(p_cal: np.ndarray, y_true: np.ndarray,
                                    label: str, split_mode: str,
                                    out_path: Path,
                                    probe: str = "?", space: str = "?",
                                    n_bins: int = 15) -> None:
    """Per-row confidence visualisation.

    Panel layout:
      [0] histogram of confidence = max(p, 1-p) split by correct / wrong
          (correct uses BG, wrong uses red — wrong should be left-skewed).
      [1] binned accuracy vs confidence with Wilson 95% CIs. Diagonal =
          well-calibrated (high confidence → high accuracy).
    """
    p_cal = np.asarray(p_cal, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int32)
    conf = np.maximum(p_cal, 1.0 - p_cal)
    pred = (p_cal >= 0.5).astype(np.int32)
    correct = (pred == y_true)
    n_correct = int(correct.sum()); n_wrong = int((~correct).sum())
    acc = float(n_correct) / max(len(y_true), 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    fig.suptitle(f"{label}  (split={split_mode}, probe={probe}, "
                  f"space={space}, n={len(y_true)}, acc={acc:.3f})",
                  fontsize=12)

    ax = axes[0]
    bins = np.linspace(0.5, 1.0, 41)
    ax.hist(conf[correct], bins=bins, alpha=0.6, color='C2',
            label=f"correct  (n={n_correct})", histtype='stepfilled',
            edgecolor='none')
    ax.hist(conf[~correct], bins=bins, alpha=0.7, color='C3',
            label=f"wrong    (n={n_wrong})", histtype='step', linewidth=1.6)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("confidence  max(p, 1-p)")
    ax.set_ylabel("count")
    ax.set_title("Per-row confidence (calibrated p)", fontsize=10)
    ax.legend(loc='upper left', fontsize=8); ax.grid(alpha=0.3)

    # Accuracy vs confidence binning with Wilson CIs
    ax = axes[1]
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    accs = np.full(n_bins, np.nan); counts = np.zeros(n_bins, dtype=np.int64)
    for i in range(n_bins):
        m = (conf >= edges[i]) & (conf < edges[i + 1] + (1e-9 if i == n_bins - 1 else 0))
        c = int(m.sum())
        counts[i] = c
        if c > 0:
            accs[i] = float(correct[m].mean())
    valid = ~np.isnan(accs)
    if valid.any():
        k = np.where(valid, accs * counts, 0.0)
        lo, hi = _wilson_ci(k[valid], counts[valid])
        ax.errorbar(centres[valid], accs[valid],
                     yerr=[accs[valid] - lo, hi - accs[valid]],
                     fmt='o', color='C0', ms=5, lw=1.2, capsize=3,
                     label="binned accuracy (Wilson 95% CI)")
        # Bubble overlay for bin count
        sizes = 20 + 200 * counts[valid] / max(counts.max(), 1)
        ax.scatter(centres[valid], accs[valid], s=sizes, color='C0',
                    alpha=0.18, edgecolors='none')
    ax.plot([0.5, 1.0], [0.5, 1.0], 'k--', lw=0.8, alpha=0.5, label='perfect')
    ax.set_xlim(0.5, 1.0); ax.set_ylim(0.45, 1.02)
    ax.set_xlabel("confidence  max(p, 1-p)")
    ax.set_ylabel("empirical accuracy")
    ax.set_title("Confidence–accuracy curve", fontsize=10)
    ax.legend(loc='lower right', fontsize=8); ax.grid(alpha=0.3)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120); plt.close(fig)


def plot_cqr_regression(uq: dict, target_name: str, label: str,
                        split_mode: str, out_path: Path) -> None:
    """One figure per (label, split_mode) for the selected probe.

    Panel layout:
      [0] pred vs true scatter with the OUTER CQR interval (95%) shaded,
          identity line, R² annotation.
      [1] empirical-coverage bar chart: nominal vs raw vs CQR for each pair.
      [2] interval-width histogram per pair (raw vs CQR).
    """
    y_true = uq.get("y_true")
    if y_true is None:
        raise ValueError("uq payload missing y_true")
    y_true = np.asarray(y_true, dtype=np.float64)
    preds_q_raw = np.asarray(uq["preds_q_raw"], dtype=np.float64)  # [N, n_q]
    preds_q_cqr = np.asarray(uq["preds_q_cqr"], dtype=np.float64)
    quantiles = list(uq["quantiles"])
    n_q = len(quantiles)
    n_pairs = n_q // 2
    median_idx = int(np.argmin([abs(q - 0.5) for q in quantiles]))

    y_pred = preds_q_cqr[:, median_idx]
    raw_pairs = uq["raw_pairs"]
    cqr_pairs = uq["cqr_pairs"]
    probe = uq.get("probe", "?"); space = uq.get("space", "?")
    n_cal = uq.get("n_cal", "?")

    # R² for the annotation (median prediction).
    ss_res = float(((y_true - y_pred) ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.2))
    fig.suptitle(
        f"{label}  ({target_name}, split={split_mode}, "
        f"probe={probe}, space={space}, n_cal={n_cal})",
        fontsize=12,
    )

    # Panel 0 — scatter with nested CQR bands.
    ax = axes[0]
    lo = float(min(y_true.min(), y_pred.min()))
    hi = float(max(y_true.max(), y_pred.max()))
    pad = 0.05 * (hi - lo if hi > lo else 1.0)
    lo -= pad; hi += pad
    # Order CQR pairs from widest to narrowest, plot each as a horizontal
    # error bar around the median (sample-thinned for legibility).
    order = sorted(range(n_pairs),
                    key=lambda i: -(quantiles[-(i + 1)] - quantiles[i]))
    n = len(y_true)
    rng = np.random.RandomState(0)
    take = rng.choice(n, size=min(n, 4000), replace=False)
    for rank, i in enumerate(order):
        q_lo_i = preds_q_cqr[take, i]
        q_hi_i = preds_q_cqr[take, -(i + 1)]
        alpha_band = 0.18 + 0.18 * (rank == 0)  # outer pair slightly darker
        ax.vlines(y_true[take], q_lo_i, q_hi_i, color='C0',
                  alpha=alpha_band, lw=0.6,
                  label=f"CQR {int(round((quantiles[-(i+1)] - quantiles[i])*100))}%")
    ax.scatter(y_true[take], y_pred[take], s=4, color='black',
               alpha=0.45, zorder=3, label="median")
    ax.plot([lo, hi], [lo, hi], 'r--', lw=1, alpha=0.7)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel(f"true {target_name}")
    ax.set_ylabel(f"pred {target_name}")
    ax.set_title(f"R² = {r2:.3f}", fontsize=10)
    ax.legend(loc="best", fontsize=8)
    ax.set_aspect("equal", adjustable="box")

    # Panel 1 — coverage bar chart.
    ax = axes[1]
    pairs_pct = [int(round(p["nominal"] * 100)) for p in cqr_pairs]
    x = np.arange(len(pairs_pct))
    nominal = [p["nominal"] for p in cqr_pairs]
    raw_cov = [p["coverage"] for p in raw_pairs]
    cqr_cov = [p["coverage"] for p in cqr_pairs]
    w = 0.27
    ax.bar(x - w, nominal, w, label="nominal", color='0.7')
    ax.bar(x, raw_cov, w, label="raw", color='C1')
    ax.bar(x + w, cqr_cov, w, label="CQR-calibrated", color='C2')
    for xi, v in zip(x - w, nominal): ax.text(xi, v + 0.015, f"{v:.2f}", ha='center', fontsize=8)
    for xi, v in zip(x, raw_cov): ax.text(xi, v + 0.015, f"{v:.3f}", ha='center', fontsize=8)
    for xi, v in zip(x + w, cqr_cov): ax.text(xi, v + 0.015, f"{v:.3f}", ha='center', fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"{p}% pair" for p in pairs_pct])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Empirical coverage")
    ax.set_title("Coverage (test set)", fontsize=10)
    ax.legend(loc="lower right", fontsize=8); ax.grid(alpha=0.3, axis='y')

    # Panel 2 — interval width histograms.
    ax = axes[2]
    palette_raw = ['#fdae61', '#f46d43']
    palette_cqr = ['#66c2a5', '#1b9e77']
    for i, (pr_raw, pr_cqr) in enumerate(zip(raw_pairs, cqr_pairs)):
        wid_raw = preds_q_raw[:, -(i + 1)] - preds_q_raw[:, i]
        wid_cqr = preds_q_cqr[:, -(i + 1)] - preds_q_cqr[:, i]
        nom = int(round(pr_raw['nominal'] * 100))
        ax.hist(wid_raw, bins=40, alpha=0.45, color=palette_raw[i % 2],
                label=f"raw {nom}% (μ={pr_raw['mean_width']:.2f})",
                histtype='stepfilled', edgecolor='none')
        ax.hist(wid_cqr, bins=40, alpha=0.55, color=palette_cqr[i % 2],
                label=f"CQR {nom}% (μ={pr_cqr['mean_width']:.2f})",
                histtype='step', linewidth=1.5)
    ax.set_xlabel(f"interval width ({target_name})")
    ax.set_ylabel("count")
    ax.set_title("Interval widths", fontsize=10)
    ax.legend(loc="best", fontsize=8); ax.grid(alpha=0.3)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120); plt.close(fig)


def plot_reliability_and_setsize(uq: dict, label: str, split_mode: str,
                                  out_path: Path) -> None:
    """Reliability diagram (raw vs isotonic-calibrated) + conformal set-size bars.

    Panel layout:
      [0] reliability diagram: per-bin mean predicted prob vs empirical
          positive rate, raw vs calibrated, weighted by bin count (bubble
          area). Diagonal = perfect.
      [1] stacked bar of {singleton, both, empty} fractions per conformal α
          target, with annotations for empirical vs nominal coverage and τ.
    """
    rel_raw = uq["reliability_raw"]
    rel_cal = uq["reliability_cal"]
    ece_raw = uq["ece_raw"]; ece_cal = uq["ece_cal"]
    brier_raw = uq["brier_raw"]; brier_cal = uq["brier_cal"]
    probe = uq.get("probe", "?"); space = uq.get("space", "?")
    n_cal = uq.get("n_cal", "?")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    fig.suptitle(
        f"{label}  (split={split_mode}, probe={probe}, space={space}, "
        f"n_cal={n_cal})",
        fontsize=12,
    )

    # Panel 0 — reliability.
    ax = axes[0]
    ax.plot([0, 1], [0, 1], 'k--', lw=0.8, alpha=0.5, label='perfect')
    for tag, rel, color in (
        (f"raw   ECE={ece_raw:.3f}  Brier={brier_raw:.3f}", rel_raw, 'C3'),
        (f"isotonic  ECE={ece_cal:.3f}  Brier={brier_cal:.3f}", rel_cal, 'C2'),
    ):
        x = np.asarray(rel['bin_conf'], dtype=np.float64)
        y = np.asarray(rel['bin_acc'], dtype=np.float64)
        sizes = np.asarray(rel['bin_count'], dtype=np.float64)
        if len(sizes) == 0:
            continue
        # Wilson 95% CIs per bin, width ∝ 1/√count
        lo, hi = _wilson_ci(y * sizes, sizes)
        ax.errorbar(x, y, yerr=[np.clip(y - lo, 0, None), np.clip(hi - y, 0, None)],
                     fmt='none', ecolor=color, alpha=0.45, capsize=2, lw=0.9)
        ax.plot(x, y, '-', color=color, alpha=0.7, lw=1.2)
        ax.scatter(x, y, s=24 + 100.0 * sizes / max(sizes.max(), 1.0),
                   color=color, alpha=0.65, edgecolors='white',
                   label=tag)
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("empirical positive rate")
    ax.set_title("Reliability diagram", fontsize=10)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_aspect('equal', adjustable='box')
    ax.legend(loc="upper left", fontsize=8); ax.grid(alpha=0.3)

    # Panel 1 — conformal sets stacked bar.
    ax = axes[1]
    blocks = list(uq["conformal"])
    if not blocks:
        ax.text(0.5, 0.5, "no conformal blocks", transform=ax.transAxes,
                ha='center', va='center', color='0.5')
    else:
        labels = [f"α={b['alpha']:.2f}\n(target {int(round((1-b['alpha'])*100))}%)"
                   for b in blocks]
        x = np.arange(len(blocks))
        s_single = np.asarray([b['frac_singleton'] for b in blocks])
        s_both = np.asarray([b['frac_both'] for b in blocks])
        s_empty = np.asarray([b['frac_empty'] for b in blocks])
        ax.bar(x, s_single, color='C2', label='singleton {0} or {1}')
        ax.bar(x, s_both, bottom=s_single, color='C0', label='both {0,1}')
        ax.bar(x, s_empty, bottom=s_single + s_both, color='C3',
               label='empty {}')
        for xi, b in zip(x, blocks):
            ax.text(xi, 1.02,
                    f"cov={b['empirical_coverage']:.3f}\nτ={b['tau']:.3f}",
                    ha='center', va='bottom', fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels(labels)
        ax.set_ylim(0, 1.18)
        ax.set_ylabel("test fraction")
        ax.set_title("Conformal prediction-set composition", fontsize=10)
        ax.legend(loc="lower right", fontsize=8); ax.grid(alpha=0.3, axis='y')

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120); plt.close(fig)


# ---------------------------------------------------------------------------
# Reliable subset (CQR-width-gated) — accuracy in NATIVE units
# ---------------------------------------------------------------------------

# Per-label native-unit conversion. y_pred / y_true land in whatever
# representation the loader chose (log10(age/Gyr) for `age`, cos(i) for
# `inclination`). The reliable-subset table reports RMSE/MAE in the natural
# downstream units (Gyr, cos(i)) so the numbers are interpretable.
_RELIABLE_NATIVE = {
    "age":         {"to_native": lambda y: 10.0 ** y, "unit": "Gyr",
                     "err_mode": "relative"},  # |Δ|/y_true
    "inclination": {"to_native": lambda y: y,           "unit": "cos(i)",
                     "err_mode": "absolute"},  # |Δ|
}

_DEFAULT_W95_CUTS = (10.0, 0.50, 0.30, 0.25, 0.20, 0.15, 0.10)


def compute_reliable_subset_table(y_true_log: np.ndarray, y_pred_log: np.ndarray,
                                   w95_log: np.ndarray, label: str,
                                   cuts: tuple[float, ...] | None = None
                                   ) -> dict:
    """RMSE / MAE / frac<10% / frac<20% at successive CQR-width cuts.

    The `w95_log` array is the per-row CQR 95% interval width in the model's
    training units (log10(age/Gyr) or cos(i)). The "≤ 10.0" cut is the
    no-cut baseline (no realistic w95 exceeds that). RMSE/MAE returned in
    NATIVE units (Gyr for age, cos(i) for inclination).
    """
    spec = _RELIABLE_NATIVE.get(label)
    if spec is None:
        raise KeyError(f"reliable-subset metrics not defined for label={label!r}")
    yt = np.asarray(spec["to_native"](y_true_log), dtype=np.float64)
    yp = np.asarray(spec["to_native"](y_pred_log), dtype=np.float64)
    w = np.asarray(w95_log, dtype=np.float64)
    cuts = tuple(cuts) if cuts is not None else _DEFAULT_W95_CUTS
    n_total = int(len(yt))
    rows = []
    for cut in cuts:
        m = w <= cut
        n_kept = int(m.sum())
        if n_kept == 0:
            rows.append({
                "w95_cut": float(cut), "n": 0, "kept_frac": 0.0,
                "rmse_native": float("nan"), "mae_native": float("nan"),
                "frac_within_10pct": float("nan"),
                "frac_within_20pct": float("nan"),
            })
            continue
        ytm, ypm = yt[m], yp[m]
        rmse = float(np.sqrt(np.mean((ytm - ypm) ** 2)))
        mae = float(np.mean(np.abs(ytm - ypm)))
        if spec["err_mode"] == "relative":
            denom = np.where(np.abs(ytm) > 0, np.abs(ytm), np.nan)
            err = np.abs(ytm - ypm) / denom
            f10 = float(np.nanmean(err < 0.10))
            f20 = float(np.nanmean(err < 0.20))
        else:
            err = np.abs(ytm - ypm)
            f10 = float(np.mean(err < 0.10))
            f20 = float(np.mean(err < 0.20))
        rows.append({
            "w95_cut": float(cut), "n": n_kept,
            "kept_frac": n_kept / n_total,
            "rmse_native": rmse, "mae_native": mae,
            "frac_within_10pct": f10, "frac_within_20pct": f20,
        })
    return {
        "label": label, "n_total": n_total,
        "native_unit": spec["unit"], "err_mode": spec["err_mode"],
        "cuts": rows,
    }


def plot_reliable_subset_curve(table: dict, label: str, split_mode: str,
                                out_path: Path, probe: str = "?",
                                space: str = "?") -> None:
    """Two-panel summary of the reliable-subset table.

    [0] RMSE + MAE vs w95 cut, with kept-fraction on a twin axis.
    [1] frac<10%, frac<20% vs w95 cut.

    The x-axis is plotted decreasing (loosest cut at left → tightest at right)
    so quality should rise rightward.
    """
    rows = table["cuts"]
    cuts = np.array([r["w95_cut"] for r in rows], dtype=np.float64)
    kept = np.array([r["kept_frac"] for r in rows], dtype=np.float64)
    rmse = np.array([r["rmse_native"] for r in rows], dtype=np.float64)
    mae  = np.array([r["mae_native"] for r in rows], dtype=np.float64)
    f10  = np.array([r["frac_within_10pct"] for r in rows], dtype=np.float64)
    f20  = np.array([r["frac_within_20pct"] for r in rows], dtype=np.float64)
    n    = np.array([r["n"] for r in rows], dtype=np.int64)
    unit = table.get("native_unit", "")
    err_mode = table.get("err_mode", "absolute")
    thr_lbl_10 = "<10%" if err_mode == "relative" else "|Δ|<0.10"
    thr_lbl_20 = "<20%" if err_mode == "relative" else "|Δ|<0.20"

    # Order by descending cut so plot reads loose -> tight left to right.
    order = np.argsort(-cuts)
    cuts = cuts[order]; kept = kept[order]; rmse = rmse[order]
    mae = mae[order]; f10 = f10[order]; f20 = f20[order]; n = n[order]
    x_lbls = [(f"no cut" if c >= 5 else f"≤{c:.2f}") for c in cuts]
    x = np.arange(len(cuts))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        f"{label}  (split={split_mode}, probe={probe}, space={space}, "
        f"n_total={table['n_total']:,})  —  reliable subset vs CQR-95 width",
        fontsize=12,
    )

    # Panel 0: RMSE + MAE + kept-fraction
    ax = axes[0]
    ax.plot(x, rmse, marker='o', lw=1.4, color='C3', label=f"RMSE ({unit})")
    ax.plot(x, mae,  marker='s', lw=1.4, color='C1', label=f"MAE ({unit})")
    ax.set_xticks(x); ax.set_xticklabels(x_lbls, rotation=30, ha='right')
    ax.set_ylabel(f"error ({unit})"); ax.set_xlabel("w95 cut")
    ax.grid(alpha=0.3); ax.legend(loc='upper right', fontsize=9)
    ax2 = ax.twinx()
    ax2.plot(x, kept, marker='^', lw=1.0, color='C0', alpha=0.7,
              label="kept fraction")
    ax2.set_ylabel("kept fraction", color='C0')
    ax2.set_ylim(0, 1.05); ax2.tick_params(axis='y', labelcolor='C0')
    ax2.legend(loc='lower left', fontsize=9)

    # Panel 1: accuracy fractions
    ax = axes[1]
    ax.plot(x, f10, marker='o', lw=1.4, color='C2', label=thr_lbl_10)
    ax.plot(x, f20, marker='s', lw=1.4, color='C4', label=thr_lbl_20)
    for xi, ni in zip(x, n):
        ax.text(xi, 0.02, f"n={ni:,}", ha='center', va='bottom',
                fontsize=7, color='0.4', rotation=90)
    ax.set_xticks(x); ax.set_xticklabels(x_lbls, rotation=30, ha='right')
    ax.set_ylabel("fraction of kept stars"); ax.set_xlabel("w95 cut")
    ax.set_ylim(0, 1.02); ax.grid(alpha=0.3)
    ax.legend(loc='lower right', fontsize=9)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120); plt.close(fig)
