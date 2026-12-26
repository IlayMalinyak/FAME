"""Stage 2 — Alignment evaluation orchestrator + report generator.

Loads a trained alignment checkpoint, runs the validation split through the
frozen alignment heads once, and dispatches to the four Check functions in
``multimodal_alignment.evaluation.checks``. Writes ``alignment_eval_report.md`` plus per-check
PNG plots inside the checkpoint's run directory and exits 0 if Checks 1–3
all pass (Check 4 is diagnostic-only).

Usage
-----
    python -m multimodal_alignment.evaluation.evaluate_alignment \\
        --run-dir logs/alignment/align_kl_option_B_small \\
        [--checkpoint best_checkpoint.pt]

Spec: ``specs/prompts/03_alignment_training.md`` §"Stage 2 evaluation".
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch.utils.data import DataLoader

from multimodal_alignment.alignment.module import AlignmentModule, AlignmentConfig
from multimodal_alignment.alignment.backbone import BackboneConfig
from multimodal_alignment.alignment.latent_backbone import (
    LatentBackboneConfig, remap_legacy_state_dict)
from multimodal_alignment.dataset import (
    MultimodalRecordDataset, collate_records, MODALITY_NAMES, CATALOG_LABELS,
    denormalize_label, LABEL_BOUNDS, AUX_DIM,
)
from multimodal_alignment.evaluation.checks import (
    check_logg_recovery,
    check_concept_recovery,
    check_cross_modal_similarity,
    check_residual_preservation,
    check_phase_diagram,
    check_phase_separation,
    check_residual_vs_features,
    check_cross_modal_retrieval,
    check_shared_effective_rank,
    check_shared_residual_cca,
)
from multimodal_alignment.evaluation.types import CheckResult
from multimodal_alignment.evaluation.kepler_label_master import (
    build_kepler_label_master, KEPLER_LABEL_MASTER_PATH,
)
from util.paths import FAME_OUT


# ---------------------------------------------------------------------------
# Token extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_tokens(
    module: AlignmentModule,
    loader: DataLoader,
    device: torch.device,
    *,
    include_raw: bool = True,
    ablate_modalities: set[str] | None = None,
    perturb: "Callable[[str, torch.Tensor, list[int]], torch.Tensor] | None" = None,
    zero_aux: bool = False,
) -> dict[str, Any]:
    """Run the validation split through the alignment module, return tokens.

    ``ablate_modalities`` — if given, those modalities are DROPPED from the
    encoder input for every batch (removed from ``latents``/``mask`` before the
    forward), simulating their absence. The encoder computes shared/residual
    tokens from only the remaining present modalities; the ablated modalities'
    output tokens are filled with zeros + a False mask (so a masked-mean over
    shared tokens correctly excludes them). This is the faithful "this modality
    is not observed" condition — used to test whether a natively single-modality
    target (e.g. logR'HK from LAMOST Ca II H&K) is recoverable from the OTHER
    modalities through the aligned representation.

    ``zero_aux`` — if True, the 13-d aux side-channel is replaced by ZEROS for
    every star. Aux is z-scored, so zero is the mean star: the model still gets
    an aux token (the backbone asserts one exists when built with aux_dim > 0),
    it just carries no per-star information. Needed by the transitivity
    experiments: aux is fed for EVERY star regardless of which modality is
    present and conditions the SHARED latent specifically, so a "modality M
    only" token is otherwise "M + Gaia astrometry", and Gaia astrometry is
    itself a route between surveys. Default False is the exact no-op.

    ``perturb`` — if given, called as ``perturb(mod_name, tensor, star_ids)`` for
    every present modality of every batch, and must return a tensor of the same
    shape to use in place of the encoder input. This is the injection hook for
    the sensitivity calibration (``analysis/anomaly_injection_recovery.py``): it
    lets a controlled displacement be added to one modality's frozen z_i for a
    chosen subset of stars, so the anomaly screen can be run against a
    perturbation of KNOWN amplitude. Default ``None`` is an exact no-op — the
    hook is applied after the ablation filter, so an ablated modality is never
    perturbed. Note ``raw_features`` then holds the PERTURBED z_i, which is what
    the "raw" space should show.

    Returns
    -------
    dict with:
        shared_tokens   : {mod: ndarray(N, d_shared)}
        residual_tokens : {mod: ndarray(N, d_res)}
        raw_features    : {mod: ndarray(N, d_encoder_i)}  — frozen encoder z_i
                          (empty dict when include_raw=False)
        modality_mask   : {mod: ndarray(N) bool}
        catalog         : ndarray(N, n_labels)  — denormalized to physical units
        catalog_labels  : list[str]
        star_ids        : list[int]
    """
    module.eval()

    shared_buf: dict[str, list[np.ndarray]] = {}
    residual_buf: dict[str, list[np.ndarray]] = {}
    raw_buf: dict[str, list[np.ndarray]] = {}
    mask_buf: dict[str, list[np.ndarray]] = {}
    catalog_buf: list[np.ndarray] = []
    star_ids: list[int] = []

    active_mods = list(module.config.modality_dims.keys())
    ablate = set(ablate_modalities or ())

    for batch in loader:
        if batch is None:
            continue

        latents = {}
        mask = {}
        for i, mod_name in enumerate(MODALITY_NAMES):
            t = batch["modalities"][mod_name]
            if t is None or mod_name not in active_mods or mod_name in ablate:
                continue
            t = t.to(device, non_blocking=True)
            if perturb is not None:
                t = perturb(mod_name, t, batch["star_ids"])
            latents[mod_name] = t
            mask[mod_name] = batch["modality_mask"][:, i].to(device, non_blocking=True)

        aux = batch.get("aux")
        if aux is not None:
            aux = aux.to(device, non_blocking=True)
            if zero_aux:
                aux = torch.zeros_like(aux)

        with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16):
            output = module(latents, mask, aux=aux)

        b = batch["modality_mask"].shape[0]
        for mod_name in active_mods:
            if mod_name in output.shared_tokens:
                shared_buf.setdefault(mod_name, []).append(
                    output.shared_tokens[mod_name].float().cpu().numpy()
                )
                residual_buf.setdefault(mod_name, []).append(
                    output.residual_tokens[mod_name].float().cpu().numpy()
                )
                if include_raw:
                    raw_buf.setdefault(mod_name, []).append(
                        (latents[mod_name] if mod_name in latents else aux).float().cpu().numpy()
                    )
                mask_buf.setdefault(mod_name, []).append(
                    output.modality_mask[mod_name].cpu().numpy().astype(bool)
                )
            else:
                # Modality absent in the entire batch — fill zeros + False mask
                # to keep row alignment across batches.
                d_shared = module.config.d_shared
                d_res = module.config.d_res
                d_in = module.config.modality_dims[mod_name]
                shared_buf.setdefault(mod_name, []).append(np.zeros((b, d_shared), dtype=np.float32))
                residual_buf.setdefault(mod_name, []).append(np.zeros((b, d_res), dtype=np.float32))
                if include_raw:
                    raw_buf.setdefault(mod_name, []).append(np.zeros((b, d_in), dtype=np.float32))
                mask_buf.setdefault(mod_name, []).append(np.zeros(b, dtype=bool))

        catalog_buf.append(batch["catalog"].numpy())
        star_ids.extend(batch["star_ids"])

    shared = {m: np.concatenate(v, axis=0) for m, v in shared_buf.items()}
    residual = {m: np.concatenate(v, axis=0) for m, v in residual_buf.items()}
    raw_features = ({m: np.concatenate(v, axis=0) for m, v in raw_buf.items()}
                    if include_raw else {})
    mask = {m: np.concatenate(v, axis=0) for m, v in mask_buf.items()}
    catalog = np.concatenate(catalog_buf, axis=0)

    # Denormalize catalog back to physical units so checks that use it (logg
    # recovery, residual preservation) report physically meaningful R².
    catalog_phys = catalog.copy()
    for j, label in enumerate(CATALOG_LABELS):
        if label in LABEL_BOUNDS:
            lo, hi = LABEL_BOUNDS[label]
            catalog_phys[:, j] = catalog[:, j] * (hi - lo) + lo

    return {
        "shared_tokens": shared,
        "residual_tokens": residual,
        "raw_features": raw_features,
        "modality_mask": mask,
        "catalog": catalog_phys,
        "catalog_labels": CATALOG_LABELS,
        "star_ids": star_ids,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 140,
        "font.size": 13,
        "axes.titlesize": 14,
        "axes.labelsize": 13,
        "legend.fontsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    return plt


def _plot_logg_calibration(result: CheckResult, out_dir: Path) -> list[Path]:
    plt = _setup_mpl()
    out: list[Path] = []
    cal = result.diagnostics.get("calibration", {})
    if not cal:
        return out
    n = len(cal)
    fig, axes = plt.subplots(1, n, figsize=(4.4 * n, 4.2), squeeze=False)
    for ax, (mod, d) in zip(axes[0], cal.items()):
        ax.scatter(d["y_true"], d["y_pred"], s=4, alpha=0.4, color="#3b6fb6")
        lo = float(min(d["y_true"].min(), d["y_pred"].min()))
        hi = float(max(d["y_true"].max(), d["y_pred"].max()))
        ax.plot([lo, hi], [lo, hi], "--", color="grey", lw=1)
        r2 = result.per_modality[mod]["R2"]
        ax.set_title(f"{mod}  (R²={r2:.3f})")
        ax.set_xlabel("logg (true)")
        ax.set_ylabel("logg (predicted)")
        ax.set_aspect("equal", adjustable="box")
    fig.suptitle("Check 1 — logg recovery from shared token")
    fig.tight_layout()
    p = out_dir / "check1_logg_calibration.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    out.append(p)
    return out


def _plot_similarity_histograms(result: CheckResult, out_dir: Path) -> list[Path]:
    plt = _setup_mpl()
    out: list[Path] = []
    pairs = result.diagnostics.get("pair_similarities", {})
    if not pairs:
        return out
    n = len(pairs)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.0), squeeze=False)
    for ax, (pair_key, d) in zip(axes[0], pairs.items()):
        ax.hist(d["between"], bins=50, alpha=0.55, color="#cbb15c", label="between-star")
        ax.hist(d["within"], bins=50, alpha=0.75, color="#3b6fb6", label="within-star")
        m = result.per_modality[pair_key]
        ax.axvline(m["mean_within"], color="#3b6fb6", linestyle="--", lw=1)
        ax.set_title(f"{pair_key}  (μ_within={m['mean_within']:.2f})")
        ax.set_xlabel("cosine similarity")
        ax.set_ylabel("count")
        ax.legend(loc="upper left", frameon=False)
    fig.suptitle("Check 2 — within-star vs between-star token similarity")
    fig.tight_layout()
    p = out_dir / "check2_similarity_histograms.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    out.append(p)
    return out


def _plot_residual_scatter(result: CheckResult, out_dir: Path) -> list[Path]:
    plt = _setup_mpl()
    out: list[Path] = []
    scatter = result.diagnostics.get("scatter", {})
    if not scatter:
        return out

    plotted: list[tuple[str, str, dict]] = []
    for mod, by_target in scatter.items():
        for tgt, d in by_target.items():
            plotted.append((mod, tgt, d))
    if not plotted:
        return out

    n = len(plotted)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.4 * cols, 4.0 * rows), squeeze=False)
    for ax, (mod, tgt, d) in zip(axes.flatten(), plotted):
        ax.scatter(d["y_true"], d["y_pred"], s=4, alpha=0.4, color="#5a9c5a")
        lo = float(min(d["y_true"].min(), d["y_pred"].min()))
        hi = float(max(d["y_true"].max(), d["y_pred"].max()))
        ax.plot([lo, hi], [lo, hi], "--", color="grey", lw=1)
        r2 = result.per_modality[mod]["targets"][tgt]["R2"]
        ax.set_title(f"{mod} → {tgt}  (R²={r2:.3f})")
        ax.set_xlabel(f"{tgt} (true)")
        ax.set_ylabel(f"{tgt} (predicted)")
    for ax in axes.flatten()[len(plotted):]:
        ax.set_visible(False)
    fig.suptitle("Check 3 — residual-token preservation of modality-specific labels")
    fig.tight_layout()
    p = out_dir / "check3_residual_scatter.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    out.append(p)
    return out


def _plot_phase_separation(result: CheckResult, out_dir: Path) -> list[Path]:
    plt = _setup_mpl()
    out: list[Path] = []
    pairs = {
        k: v for k, v in result.per_modality.items()
        if v.get("status") in ("PASS", "FAIL")
    }
    if not pairs:
        return out
    keys = list(pairs.keys())
    rho_threshold = result.threshold.get("rho_signal", 0.7)

    rho_raw  = [pairs[k]["rho_mean_raw"] for k in keys]
    rho_shar = [pairs[k]["rho_mean_shared"] for k in keys]
    rho_res  = [pairs[k]["rho_mean_residual"] for k in keys]
    nu_raw   = [pairs[k]["nu_mean_raw"] for k in keys]
    nu_shar  = [pairs[k]["nu_mean_shared"] for k in keys]
    nu_res   = [pairs[k]["nu_mean_residual"] for k in keys]
    delta_ca_raw    = [pairs[k]["delta_ca_raw"] for k in keys]
    delta_ca_res    = [pairs[k]["delta_ca_residual"] for k in keys]
    delta_ca_target = [pairs[k]["delta_ca_target"] for k in keys]
    delta_cp_raw    = [pairs[k]["delta_cp_raw"] for k in keys]
    delta_cp_res    = [pairs[k]["delta_cp_residual"] for k in keys]
    delta_cp_target = [pairs[k]["delta_cp_target"] for k in keys]

    x = np.arange(len(keys))
    width = 0.27
    pair_w = 0.35
    raw_color, shar_color, res_color = "#cbb15c", "#3b6fb6", "#cb6c5b"

    def _grouped_bars(ax, raw, shar, res, ylabel, title):
        ax.bar(x - width, raw,  width, label="raw (1.8)", color=raw_color)
        ax.bar(x,         shar, width, label="shared (post)", color=shar_color)
        ax.bar(x + width, res,  width, label="residual (post)", color=res_color)
        ax.set_xticks(x); ax.set_xticklabels(keys, rotation=20, ha="right")
        ax.set_ylabel(ylabel); ax.set_title(title)
        ax.legend(frameon=False, loc="upper right", fontsize=10)

    fig, axes = plt.subplots(2, 2, figsize=(max(12, 4.5 * len(keys)), 9.0))

    # Top-left: ρ̄ across raw / shared / residual. Story = signal capture.
    ax = axes[0, 0]
    _grouped_bars(ax, rho_raw, rho_shar, rho_res,
                  "ρ̄  (signal CCs)", "Signal canonical correlations")
    ax.axhline(rho_threshold, color="grey", linestyle="--", lw=1, alpha=0.6,
               label=f"ρ̄ ≥ {rho_threshold} (shared gate)")
    ax.set_ylim(0, 1.05)

    # Top-right: ν̄ across raw / shared / residual. Story = nuisance leakage.
    ax = axes[0, 1]
    _grouped_bars(ax, nu_raw, nu_shar, nu_res,
                  "ν̄  (nuisance CCs)", "Nuisance canonical correlations")
    ax.set_ylim(0, 1.05)

    # Bottom-left: Δ_CA — raw vs residual + reduction target.
    ax = axes[1, 0]
    ax.bar(x - pair_w / 2, delta_ca_raw, pair_w, label="raw (1.8)", color=raw_color)
    ax.bar(x + pair_w / 2, delta_ca_res, pair_w, label="residual (post)", color=res_color)
    for xi, tgt in zip(x, delta_ca_target):
        ax.hlines(tgt, xi - pair_w, xi + pair_w, colors="grey", linestyles="--", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(keys, rotation=20, ha="right")
    ax.set_ylabel("Δ_CA"); ax.set_title("Δ_CA reduction in residual")
    ax.legend(frameon=False, loc="upper right", fontsize=10)

    # Bottom-right: Δ_CP — raw vs residual + reduction target.
    ax = axes[1, 1]
    ax.bar(x - pair_w / 2, delta_cp_raw, pair_w, label="raw (1.8)", color=raw_color)
    ax.bar(x + pair_w / 2, delta_cp_res, pair_w, label="residual (post)", color=res_color)
    for xi, tgt in zip(x, delta_cp_target):
        ax.hlines(tgt, xi - pair_w, xi + pair_w, colors="grey", linestyles="--", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(keys, rotation=20, ha="right")
    ax.set_ylabel("Δ_CP"); ax.set_title("Δ_CP reduction in residual")
    ax.legend(frameon=False, loc="upper right", fontsize=10)

    fig.suptitle("Check 5 — phase-diagram signal/noise separation (ρ, ν, Δ across raw / shared / residual)")
    fig.tight_layout()
    p = out_dir / "check5_phase_separation.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    out.append(p)
    return out


def _plot_phase_diagram(result: CheckResult, out_dir: Path) -> list[Path]:
    plt = _setup_mpl()
    out: list[Path] = []
    pairs = {k: v for k, v in result.per_modality.items() if v.get("status") == "DIAGNOSTIC"}
    if not pairs:
        return out
    keys = list(pairs.keys())
    delta_ca = [pairs[k]["delta_ca"] for k in keys]
    delta_cp = [pairs[k]["delta_cp"] for k in keys]

    x = np.arange(len(keys))
    width = 0.4
    fig, ax = plt.subplots(figsize=(max(6.0, 1.9 * len(keys)), 4.4))
    ax.bar(x - width / 2, delta_ca, width, label="Δ_CA", color="#3b6fb6")
    ax.bar(x + width / 2, delta_cp, width, label="Δ_CP", color="#cb6c5b")
    ax.axhline(0.5, color="grey", linestyle="--", lw=1, alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(keys, rotation=20, ha="right")
    ax.set_ylabel("Δ")
    ax.set_title("Check 4 — phase-diagram regime per pair (post-alignment)")
    ax.legend(frameon=False)
    fig.tight_layout()
    p = out_dir / "check4_phase_diagram.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    out.append(p)
    return out


def _plot_residual_vs_features(result: CheckResult, out_dir: Path) -> list[Path]:
    """Check 6 — grouped bars: R²(z_i ceiling) vs R²(r_i residual) per target."""
    plt = _setup_mpl()
    out: list[Path] = []
    bars = result.diagnostics.get("bars", [])
    if not bars:
        return out
    keys = [d["key"] for d in bars]
    r2_feat = [d["R2_feature"] for d in bars]
    r2_res = [d["R2_residual"] for d in bars]
    x = np.arange(len(keys))
    w = 0.38
    fig, ax = plt.subplots(figsize=(max(7.5, 1.5 * len(keys)), 5.0))
    ax.bar(x - w / 2, r2_feat, w, label="R²(z_i) — raw feature ceiling", color="#3b6fb6")
    ax.bar(x + w / 2, r2_res, w, label="R²(r_i) — residual token", color="#cb6c5b")
    for xi, d in enumerate(bars):
        ax.annotate(f"gap {d['gap']:+.3f}",
                    (xi, max(d["R2_feature"], d["R2_residual"]) + 0.02),
                    ha="center", fontsize=9, color="#444444")
    ax.axhline(0, color="#888888", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(keys, rotation=20, ha="right")
    ax.set_ylabel("R²  (held-out 20% of val)")
    ax.set_title("Check 6 — residual token vs. raw encoder-feature ceiling")
    ax.legend(frameon=False)
    fig.tight_layout()
    p = out_dir / "check6_residual_vs_features.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    out.append(p)
    return out


def _plot_cross_modal_retrieval(result: CheckResult, out_dir: Path) -> list[Path]:
    """Recall@k grouped bars per modality pair."""
    plt = _setup_mpl()
    out: list[Path] = []
    ks = result.diagnostics.get("ks", [1, 5, 10])
    pairs = {k: v for k, v in result.per_modality.items()
             if v.get("status") == "DIAGNOSTIC"}
    if not pairs:
        return out
    keys = list(pairs.keys())
    x = np.arange(len(keys))
    w = 0.8 / max(len(ks), 1)
    colors = ["#3b6fb6", "#5a9c5a", "#cbb15c", "#cb6c5b"]
    fig, ax = plt.subplots(figsize=(max(7.0, 1.7 * len(keys)), 5.0))
    for i, k in enumerate(ks):
        vals = [pairs[key].get(f"recall@{k}", 0.0) for key in keys]
        ax.bar(x + (i - (len(ks) - 1) / 2) * w, vals, w,
               label=f"recall@{k}", color=colors[i % len(colors)])
    ax.set_xticks(x); ax.set_xticklabels(keys, rotation=20, ha="right")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("recall")
    ax.set_title("Cross-modal retrieval — same-star recall@k across modality pairs")
    ax.legend(frameon=False)
    fig.tight_layout()
    p = out_dir / "cross_modal_retrieval.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    out.append(p)
    return out


def _plot_effective_rank(result: CheckResult, out_dir: Path) -> list[Path]:
    """Shared-token effective rank: ratio bars + explained-variance curves."""
    plt = _setup_mpl()
    out: list[Path] = []
    mods = {k: v for k, v in result.per_modality.items()
            if v.get("status") == "DIAGNOSTIC"}
    if not mods:
        return out
    keys = list(mods.keys())
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))

    ratios = [mods[k]["ratio"] for k in keys]
    axes[0].bar(np.arange(len(keys)), ratios, 0.6, color="#3b6fb6")
    axes[0].set_xticks(np.arange(len(keys)))
    axes[0].set_xticklabels(keys, rotation=20, ha="right")
    axes[0].set_ylim(0, 1.02)
    axes[0].set_ylabel("effective rank / d_shared")
    axes[0].set_title("Shared-token effective-rank ratio")

    for k in keys:
        ev = np.asarray(mods[k].get("explained_variance_ratio", []))
        if ev.size:
            axes[1].plot(np.arange(1, ev.size + 1), np.cumsum(ev),
                         lw=2.0, label=k)
    axes[1].set_xlabel("shared-token dimension (sorted)")
    axes[1].set_ylabel("cumulative explained variance")
    axes[1].set_title("Shared-token spectrum")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    p = out_dir / "shared_effective_rank.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    out.append(p)
    return out


def _plot_shared_residual_cca(result: CheckResult, out_dir: Path) -> list[Path]:
    """Per-modality canonical-correlation spectra: observed vs row-shuffled."""
    plt = _setup_mpl()
    out: list[Path] = []
    curves = result.diagnostics.get("curves", {})
    mods = {k: v for k, v in result.per_modality.items()
            if v.get("status") == "DIAGNOSTIC"}
    if not curves or not mods:
        return out
    keys = list(mods.keys())

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))

    x = np.arange(len(keys))
    w = 0.38
    rho = [mods[k]["rho_top_k_mean"] for k in keys]
    cka = [mods[k]["cka_linear"] for k in keys]
    axes[0].bar(x - w / 2, rho, w, label="CCA (top-k mean)", color="#3b6fb6")
    axes[0].bar(x + w / 2, cka, w, label="CKA (linear)", color="#d98b3b")
    for xi, k in zip(x, keys):
        axes[0].annotate(f"Δ{mods[k]['rho_gap_top_k']:+.3f}",
                         (xi - w / 2, mods[k]["rho_top_k_mean"] + 0.02),
                         ha="center", fontsize=8.5, color="#444444")
        axes[0].annotate(f"Δ{mods[k]['cka_gap']:+.3f}",
                         (xi + w / 2, mods[k]["cka_linear"] + 0.02),
                         ha="center", fontsize=8.5, color="#444444")
    axes[0].set_xticks(x); axes[0].set_xticklabels(keys, rotation=20, ha="right")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("shared/residual redundancy")
    axes[0].set_title("Shared/residual redundancy — CCA vs CKA "
                      "(Δ = gap over shuffle floor)")
    axes[0].legend(frameon=False)

    palette = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
    for i, k in enumerate(keys):
        c = palette[i % len(palette)]
        rho_curve = np.asarray(curves[k]["rho"])
        shuf_curve = np.asarray(curves[k]["rho_shuffled"])
        idx = np.arange(1, rho_curve.size + 1)
        axes[1].plot(idx, rho_curve, lw=2.0, color=c, label=k)
        axes[1].plot(idx, shuf_curve, lw=1.0, ls="--", color=c, alpha=0.6)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_xlabel("canonical component (sorted)")
    axes[1].set_ylabel("canonical correlation")
    axes[1].set_title("Canonical-correlation spectrum (dashed = shuffled)")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    p = out_dir / "shared_residual_cca.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    out.append(p)
    return out


def _plot_shared_umap(
    extracted: dict[str, Any], out_dir: Path, *, max_points: int = 25_000,
    seed: int = 42,
) -> list[Path]:
    """2-D UMAP of the shared tokens, coloured by modality and by logg.

    All present ``(star, modality)`` shared tokens are stacked into one cloud
    so cross-modal mixing is visible: well-aligned modalities interleave;
    poorly-aligned ones form separate islands.
    """
    try:
        import umap  # type: ignore
    except ImportError:
        print("[eval] umap-learn not installed — skipping shared-token UMAP")
        return []
    plt = _setup_mpl()

    shared = extracted["shared_tokens"]
    mask = extracted["modality_mask"]
    catalog = extracted["catalog"]
    logg = catalog[:, CATALOG_LABELS.index("logg")]

    rows, mod_of, logg_of = [], [], []
    for mod_name, tok in sorted(shared.items()):
        present = mask[mod_name].astype(bool)
        if not present.any():
            continue
        rows.append(tok[present])
        mod_of.extend([mod_name] * int(present.sum()))
        logg_of.append(logg[present])
    if not rows:
        return []
    X = np.concatenate(rows, axis=0)
    mod_of = np.array(mod_of)
    logg_of = np.concatenate(logg_of, axis=0)

    rng = np.random.RandomState(seed)
    if X.shape[0] > max_points:
        sel = rng.permutation(X.shape[0])[:max_points]
        X, mod_of, logg_of = X[sel], mod_of[sel], logg_of[sel]

    emb = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=seed).fit_transform(X)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    # Panel 1: coloured by modality.
    uniq = sorted(set(mod_of))
    palette = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
    for i, m in enumerate(uniq):
        sel = mod_of == m
        axes[0].scatter(emb[sel, 0], emb[sel, 1], s=3, alpha=0.4,
                        color=palette[i % len(palette)], label=m)
    axes[0].set_title("Shared tokens — coloured by modality")
    leg = axes[0].legend(frameon=False, markerscale=4, loc="best")
    for lh in leg.legend_handles:
        lh.set_alpha(1.0)
    # Panel 2: coloured by logg.
    finite = np.isfinite(logg_of)
    sc = axes[1].scatter(emb[finite, 0], emb[finite, 1], s=3, alpha=0.5,
                         c=logg_of[finite], cmap="viridis")
    axes[1].scatter(emb[~finite, 0], emb[~finite, 1], s=3, alpha=0.2,
                    color="#bbbbbb")
    fig.colorbar(sc, ax=axes[1], label="logg")
    axes[1].set_title("Shared tokens — coloured by logg")
    for ax in axes:
        ax.set_xlabel("UMAP-1"); ax.set_ylabel("UMAP-2")
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Shared-embedding UMAP", fontsize=15)
    fig.tight_layout()
    p = out_dir / "shared_embedding_umap.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return [p]


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def _fmt(v: Any, prec: int = 4) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        if not np.isfinite(v):
            return "—"
        return f"{v:.{prec}f}"
    return str(v)


def render_report(
    results: list[CheckResult],
    overall: str,
    run_dir: Path,
    plot_paths: dict[str, list[Path]],
    metadata: dict[str, Any],
) -> str:
    """Render alignment_eval_report.md content."""
    lines: list[str] = []
    lines.append(f"# Alignment evaluation — {metadata['run_name']}")
    lines.append("")
    lines.append(f"**OVERALL: {overall}**")
    lines.append("")
    lines.append(f"- Checkpoint: `{metadata['checkpoint_path']}`")
    lines.append(f"- Option: **{metadata['option']}**  (d_shared={metadata['d_shared']}, "
                 f"d_res={metadata['d_res']})")
    lines.append(f"- Modalities: {', '.join(metadata['modalities'])}")
    lines.append(f"- Validation rows: {metadata['n_val']}")
    lines.append(f"- Generated: {metadata['timestamp']}")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("| Check | Status | Headline metric |")
    lines.append("|---|---|---|")
    for r in results:
        if r.metric:
            metric_str = ", ".join(f"{k}={_fmt(v)}" for k, v in r.metric.items())
        else:
            metric_str = "—"
        lines.append(f"| {r.name} | **{r.status}** | {metric_str} |")
    lines.append("")

    for r in results:
        lines.append(f"## {r.name} — {r.status}")
        lines.append("")
        if r.threshold:
            tline = ", ".join(f"`{k}={_fmt(v)}`" for k, v in r.threshold.items())
            lines.append(f"- Thresholds: {tline}")
        if r.metric:
            mline = ", ".join(f"`{k}={_fmt(v)}`" for k, v in r.metric.items())
            lines.append(f"- Metrics: {mline}")
        if r.per_modality:
            lines.append("")
            lines.append("| Key | Status | Details |")
            lines.append("|---|---|---|")
            for k, v in r.per_modality.items():
                status = v.get("status", "—")
                # Compact one-line detail
                detail_keys = [kk for kk in v.keys() if kk not in ("status", "reason")]
                detail = ", ".join(
                    f"{kk}={_fmt(v[kk])}" for kk in detail_keys
                    if not isinstance(v[kk], dict)
                )
                # Per-target breakdown — Check 3 stores {target: {R2, status, n, ...}}
                # under "targets"; Check 6 stores R2_feature/R2_residual/gap.
                # Without this, only the per-modality mean is shown and you can't
                # tell which target drove a FAIL.
                tgts = v.get("targets")
                if isinstance(tgts, dict) and tgts and all(
                    isinstance(tv, dict) for tv in tgts.values()
                ):
                    parts = []
                    for tname, tv in tgts.items():
                        tstat = tv.get("status", "—")
                        if tv.get("R2") is not None:
                            parts.append(f"{tname} R²={_fmt(tv['R2'])}({tstat})")
                        elif tv.get("gap") is not None:
                            parts.append(
                                f"{tname} feat={_fmt(tv.get('R2_feature'))} "
                                f"res={_fmt(tv.get('R2_residual'))} "
                                f"gap={_fmt(tv['gap'])}({tstat})"
                            )
                        else:
                            reason = tv.get("reason", "")
                            parts.append(f"{tname}=SKIP({reason})" if reason else f"{tname}=SKIP")
                    detail = f"{detail}; targets: " + ", ".join(parts) if detail else "targets: " + ", ".join(parts)
                if "reason" in v:
                    detail = f"{detail} — {v['reason']}" if detail else v["reason"]
                lines.append(f"| `{k}` | {status} | {detail} |")
        for plot in plot_paths.get(r.name, []):
            lines.append("")
            rel = Path(plot).relative_to(run_dir) if plot.is_relative_to(run_dir) else plot
            lines.append(f"![{r.name}]({rel})")
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("Notes:")
    lines.append("- Checks 1–3 gate progression. Check 4 is diagnostic.")
    lines.append("- SKIP statuses do not fail the overall check, but they do not pass it either; "
                 "OVERALL=PASS requires at least one PASS and zero FAIL.")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def load_split_kids(splits_dir: str, fold: str) -> set[int]:
    path = Path(splits_dir) / f"multimodal_{fold}.txt"
    with open(path) as f:
        return {int(line.strip()) for line in f if line.strip()}


class _V1HeadsBackbone(torch.nn.Module):
    """Backbone-shaped view over a backbone-free (vanilla) AlignmentModule's
    per-modality shared/residual heads.

    The downstream fine-tune arms (build_features / frozen_flat / the
    AgeTransformer head) were written against the v3 DualStreamBackbone, which
    is a callable ``bb(z_dict, mask_dict, aux) -> (shared_dict, residual_dict)``.
    Vanilla VICReg/JEPA/DualFormer encoders have NO latent backbone — they
    project the raw per-modality z_i (with the 13-d aux vector concatenated)
    through ``shared_heads``/``residual_heads`` directly (see AlignmentModule
    forward, the pure-v1 path). This shim wraps exactly those heads so the same
    arms run unchanged on a backbone-free encoder:
      * frozen arms  → forward the (frozen) heads, identical to today.
      * unfrozen arm → ``copy.deepcopy(module.latent_backbone)`` deep-copies
        these heads and trains them end-to-end, i.e. it UNFREEZES the alignment
        module (vicreg/jepa/dualformer), which is the backbone-free analogue of
        unfreezing the DualStreamBackbone.

    It reproduces the AlignmentModule v1 forward math (aux concat + per-modality
    heads) but, like DualStreamBackbone, returns UNMASKED (s, r) and lets the
    caller apply presence masks (every consumer does).
    """

    def __init__(self, shared_heads, residual_heads, mod_names, aux_inject_dim):
        super().__init__()
        self.shared_heads = shared_heads
        self.residual_heads = residual_heads
        self.mod_names = list(mod_names)
        self.aux_inject_dim = int(aux_inject_dim)

    def forward(self, latents, mask, aux=None):
        inject = self.aux_inject_dim > 0 and aux is not None
        s, r = {}, {}
        for m in self.mod_names:
            if m not in latents:
                continue
            x = torch.cat([latents[m], aux], dim=-1) if inject else latents[m]
            key = m.replace(".", "_")
            s[m] = self.shared_heads[key](x)
            r[m] = self.residual_heads[key](x)
        return s, r


def _build_module_from_checkpoint(
    ckpt: dict, modality_dims: dict[str, int], device: torch.device,
    attach_v1_backbone_shim: bool = False,
) -> AlignmentModule:
    cfg = ckpt["config"]
    backbone_cfg = cfg.get("backbone")
    backbone = None
    if backbone_cfg is not None:
        backbone = BackboneConfig(
            d_model=backbone_cfg["d_model"],
            n_layers=backbone_cfg["n_layers"],
            n_heads=backbone_cfg["n_heads"],
            mlp_ratio=backbone_cfg.get("mlp_ratio", 4.0),
            attn_dropout=backbone_cfg.get("attn_dropout", 0.1),
            mlp_dropout=backbone_cfg.get("mlp_dropout", 0.1),
            norm_eps=backbone_cfg.get("norm_eps", 1e-5),
            mixing_scale=backbone_cfg.get("mixing_scale", 1.0),
            mixing_scale_learnable=backbone_cfg.get("mixing_scale_learnable", False),
            modality_dims=dict(modality_dims),
        )
    latent_backbone_cfg = cfg.get("latent_backbone")
    latent_backbone = None
    if latent_backbone_cfg is not None:
        latent_backbone = LatentBackboneConfig(
            d_model=latent_backbone_cfg.get("d_model", 256),
            L_mod=latent_backbone_cfg.get("L_mod", 2),
            K=latent_backbone_cfg.get("K", 4),
            d_lat=latent_backbone_cfg.get("d_lat", 32),
            L_enc=latent_backbone_cfg.get("L_enc", 2),
            L_dec=latent_backbone_cfg.get("L_dec", 1),
            n_heads_enc=latent_backbone_cfg.get("n_heads_enc", 4),
            n_heads_dec=latent_backbone_cfg.get("n_heads_dec", 4),
            mlp_ratio=latent_backbone_cfg.get("mlp_ratio", 4.0),
            attn_dropout=latent_backbone_cfg.get("attn_dropout", 0.1),
            mlp_dropout=latent_backbone_cfg.get("mlp_dropout", 0.1),
            norm_eps=latent_backbone_cfg.get("norm_eps", 1e-5),
            modality_dims=dict(modality_dims),
            aux_dim=latent_backbone_cfg.get("aux_dim", 0),
            L_self=latent_backbone_cfg.get("L_self", 0),
            n_heads_self=latent_backbone_cfg.get("n_heads_self", 4),
            fixed_decoder_queries=latent_backbone_cfg.get("fixed_decoder_queries", False),
            separate_passes=latent_backbone_cfg.get("separate_passes", False),
            aux_to_residual=latent_backbone_cfg.get("aux_to_residual", False),
        )
    # Pure v1 path (no backbone, no latent_backbone): if aux was enabled during
    # training the trainer injected a 13-d aux vector onto every modality's
    # projection-head input (head in_dim += AUX_DIM). Replicate that here so the
    # rebuilt head shapes match the checkpoint; the forward already passes aux.
    aux_inject_dim = 0
    if (backbone_cfg is None and latent_backbone_cfg is None
            and bool(cfg.get("aux_enabled", False)) and not cfg.get("aux_as_modality")):
        aux_inject_dim = AUX_DIM

    alignment_config = AlignmentConfig(
        option=cfg["option"],
        d_shared=cfg["d_shared"],
        d_res=cfg["d_res"],
        hidden_dim=cfg["hidden_dim"],
        n_layers=cfg["n_layers"],
        dropout=cfg["dropout"],
        modality_dims=modality_dims,
        backbone=backbone,
        latent_backbone=latent_backbone,
        aux_inject_dim=aux_inject_dim,
        aux_as_modality=bool(cfg.get("aux_as_modality", False)),
        aux_always_present=bool(cfg.get("aux_always_present", False)),
    )
    module = AlignmentModule(alignment_config).to(device)
    module.load_state_dict(remap_legacy_state_dict(ckpt["module_state_dict"]))
    # Backbone-free (vanilla) encoders: optionally expose the per-modality
    # shared/residual heads under the latent_backbone slot so the fine-tune arms
    # (written for the v3 DualStreamBackbone) run unchanged. Opt-in only — the
    # default leaves module.latent_backbone=None so the eval / inference paths
    # and every astro_perceiver consumer are byte-untouched. No-op when a real
    # backbone/latent_backbone exists.
    if (attach_v1_backbone_shim and module.latent_backbone is None
            and module.backbone is None):
        module.latent_backbone = _V1HeadsBackbone(
            module.shared_heads, module.residual_heads,
            list(alignment_config.modality_dims), aux_inject_dim,
        ).to(device)
    return module


_LABEL_DIR = Path(FAME_OUT, "multimodal_alignment/labels")


def _resolve_cache_target_column(
    requested: str, cache_target_labels: list[str],
) -> tuple[int, "callable"] | None:
    """Map a config target name (e.g. "Prot", "feh", "log_Prot") to a column
    index in the cache's targets.npy + an optional transform.

    Returns (col_idx, transform_fn) or None if unresolvable.

    Why: caches use inconsistent naming — apogee/gaia/galah upper-case
    (TEFF/LOGG/FE_H/FEH), kepler/lamost lower-case, TESS stores linear `Prot`
    while the config asks for `log_Prot` (TESS encoder learned log-period per
    `kepler_logprot` memory).
    """
    name_to_idx = {n: i for i, n in enumerate(cache_target_labels)}
    # 1. exact
    if requested in name_to_idx:
        return name_to_idx[requested], (lambda x: x)
    # 2. case-insensitive + drop underscores
    norm = {n.lower().replace("_", ""): i for i, n in enumerate(cache_target_labels)}
    key = requested.lower().replace("_", "")
    if key in norm:
        return norm[key], (lambda x: x)
    # 3. derived: log_Prot from cached linear Prot
    if requested == "log_Prot":
        for cand in ("Prot", "prot"):
            if cand in name_to_idx:
                return name_to_idx[cand], (lambda x: np.where(x > 0, np.log10(x), np.nan))
    return None


def _build_modality_cache_targets(
    dataset, star_ids: list[int],
    modality_targets: dict[str, list[str]],
) -> dict[str, dict[str, np.ndarray]]:
    """For each (modality, target), pull the encoder's own cached training
    label aligned to ``star_ids``. Returns ``{mod: {target: array(N)}}`` with
    NaN where the cache has no value for the anchor.

    Grading the residual against the SAME labels the encoder was trained on
    is the only fair "did alignment preserve what the encoder knows" test —
    the master's repacked catalog column can differ from the cache's training
    labels (different consistency-merge, catalog priority, or unit), which
    silently deflates the R² by a lot (kepler `prot`: r=0.87 between master
    and cache target → R²(features→master.prot)=0.56 vs 0.91 to cache target).
    """
    out: dict[str, dict[str, np.ndarray]] = {}
    sid_arr = np.asarray(star_ids, dtype=np.int64)
    N = len(sid_arr)
    caches = getattr(dataset, "_caches", {})

    for mod_name, tgts in modality_targets.items():
        cache = caches.get(mod_name)
        if cache is None or not tgts:
            continue
        full_targets = cache._ensure_targets()
        if full_targets is None:
            continue
        cache_labels = cache.target_labels
        if not cache_labels:
            continue

        # Vectorized anchor_id -> cache_row
        a2i = cache._anchor_to_idx
        rows = np.fromiter((a2i.get(int(s), -1) for s in sid_arr),
                           dtype=np.int64, count=N)
        present = rows >= 0
        safe_rows = np.where(present, rows, 0)  # avoid OOB; mask after

        mod_out: dict[str, np.ndarray] = {}
        for tgt in tgts:
            spec = _resolve_cache_target_column(tgt, cache_labels)
            if spec is None:
                continue
            col_idx, transform = spec
            col = np.asarray(full_targets[:, col_idx], dtype=np.float64)
            y_full = transform(col)
            y = np.full(N, np.nan, dtype=np.float64)
            y[present] = y_full[safe_rows[present]]
            mod_out[tgt] = y
        if mod_out:
            out[mod_name] = mod_out
    return out


def _load_concept_labels(star_ids: list[int]) -> dict[str, np.ndarray]:
    """Age / binarity / inclination label arrays aligned to ``star_ids``
    (gaia_source_id), joined from the MultiDESA label parquets. NaN where a
    star has no label. (logg comes from the catalog, not here.)"""
    import pandas as pd
    sid = np.asarray(star_ids, dtype=np.int64)

    def _join(fname: str, key_col: str, val_col: str) -> np.ndarray:
        path = _LABEL_DIR / fname
        if not path.exists():
            print(f"[eval] concept label file missing: {path} — concept skipped")
            return np.full(len(sid), np.nan)
        df = pd.read_parquet(path)
        if key_col not in df.columns or val_col not in df.columns:
            print(f"[eval] {fname}: missing column ({key_col!r} or {val_col!r}); "
                  f"have {list(df.columns)} — concept skipped")
            return np.full(len(sid), np.nan)
        df = df[[key_col, val_col]].dropna()
        m = dict(zip(df[key_col].astype("int64"), df[val_col].astype(float)))
        return np.array([m.get(int(s), np.nan) for s in sid], dtype=float)

    return {
        "age":         _join("age_labels.parquet", "gaia_source_id", "age"),
        "binarity":    _join("binarity_labels.parquet", "gaia_source_id", "binary"),
        "inclination": _join("inclination_labels.parquet", "dr3_source_id", "cos_i_med"),
    }


def evaluate(
    run_dir: Path,
    checkpoint_name: str = "best_checkpoint.pt",
    fold: str = "val",
    batch_size: int = 256,
    # 0, NOT 4 — deliberately. A forking DataLoader deadlocks this eval:
    # libgomp is not fork-safe, so once worker processes have been forked the
    # next heavy OpenMP region hangs on a futex forever. It lands in Check 4
    # (check_phase_diagram, the first BLAS-heavy step after extraction), which
    # is why the symptom is "Check 3 prints, then silence". Observed:
    # hours parked at 0% CPU with all libgomp threads in futex_wait_queue.
    # Costs nothing to avoid: single-process extraction is ~43s, and Checks
    # 4-9 then complete in ~41s total.
    num_workers: int = 0,
    full_coverage: bool = False,
) -> tuple[list[CheckResult], str, Path]:
    """Run the full Stage 2 evaluation pipeline.

    Returns ``(results, overall, report_path)``. ``results`` is the four
    :class:`CheckResult` instances in display order; ``overall`` is "PASS" or
    "FAIL".

    ``full_coverage`` adds the expanded concept-recovery coverage level — the
    age/binarity/inclination probes are also fit on the full labelled set
    (aligned ∪ the Kepler-label record stars dropped from the min2 master).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config_path = run_dir / "config.json"
    ckpt_path = run_dir / checkpoint_name
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config.json in {run_dir}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint {ckpt_path}")

    with open(config_path) as f:
        train_cfg = json.load(f)

    print(f"[eval] run_dir={run_dir}")
    print(f"[eval] option={train_cfg['option']}, d_shared={train_cfg['d_shared']}, "
          f"d_res={train_cfg['d_res']}, modalities={train_cfg.get('modalities')}")

    dataset = MultimodalRecordDataset(
        cache_root=train_cfg["cache_root"],
        master_path=train_cfg["master_path"],
        anchor=train_cfg.get("anchor", "gaia_source_id"),
        mode="aligned",
        modalities=train_cfg.get("modalities"),
        cache_dirs=train_cfg.get("cache_dirs"),
        aux_enabled=bool(train_cfg.get("aux_enabled", False)),
        aux_stats_path=train_cfg.get("aux_stats_path"),
    )

    val_kids = load_split_kids(train_cfg["splits_dir"], fold)
    val_indices = [i for i, kid in enumerate(dataset.kids) if kid in val_kids]
    print(f"[eval] {fold} subset: {len(val_indices)} stars")

    from torch.utils.data import Subset
    val_subset = Subset(dataset, val_indices)
    val_loader = DataLoader(
        val_subset, batch_size=batch_size, shuffle=False,
        collate_fn=collate_records, num_workers=num_workers,
        pin_memory=True,
    )

    print(f"[eval] loading checkpoint {ckpt_path}...")
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    module = _build_module_from_checkpoint(ckpt, dataset.modality_dims, device)
    print(f"[eval] module: {module.num_parameters():,} params on {device}")

    print(f"[eval] extracting tokens on {fold} split...")
    t0 = time.time()
    extracted = extract_tokens(module, val_loader, device)
    print(f"[eval] tokens extracted in {time.time() - t0:.1f}s")

    logg_idx = CATALOG_LABELS.index("logg")
    logg = extracted["catalog"][:, logg_idx]

    # Resolve modality_specific_targets used by Checks 3 + 6. Prefer the
    # run's own config (the source of truth — includes gaia, uses log_Prot
    # for tess on the 5-modality runs); fall back to a sane default for old
    # checkpoints whose config.json predates the field.
    modality_targets = train_cfg.get("modality_specific_targets") or {
        "kepler_lc": ["Prot"],
        "lamost":    ["teff", "feh"],
        "apogee":    ["teff", "feh"],
        "tess_lc":   ["Prot"],
    }
    # Restrict to the modalities actually loaded.
    modality_targets = {
        m: t for m, t in modality_targets.items() if m in extracted["shared_tokens"]
    }

    print("[eval] running checks...")
    r1 = check_logg_recovery(
        extracted["shared_tokens"], extracted["modality_mask"], logg,
    )
    print(f"  Check 1: {r1.status}  ({r1.metric})")
    r2 = check_cross_modal_similarity(
        extracted["shared_tokens"], extracted["modality_mask"],
    )
    print(f"  Check 2: {r2.status}  ({r2.metric})")
    # Pull each modality's cached training labels (the encoder's own targets)
    # for Checks 3 + 6 — see _build_modality_cache_targets for why.
    mod_cache_targets = _build_modality_cache_targets(
        dataset, extracted["star_ids"], modality_targets,
    )
    for m, tdict in mod_cache_targets.items():
        for tgt, arr in tdict.items():
            print(f"    cache target ready: {m}/{tgt} (n_finite={int(np.isfinite(arr).sum())})")
    r3 = check_residual_preservation(
        extracted["residual_tokens"], extracted["modality_mask"],
        extracted["catalog"], extracted["catalog_labels"], modality_targets,
        modality_cache_targets=mod_cache_targets,
        # Lowered from 2000: the kepler cache only labels 23% of stars with
        # Prot (consistency-merged catalogs at min_sources=2) and KID→Gaia
        # drops another ~40%, so kepler Prot lands at ~1,500 val stars. 1000
        # still gives n_train=800 for the d_res=192 Ridge probe (n/d ≈ 4.2).
        min_target_stars=1_000,
    )
    print(f"  Check 3: {r3.status}  ({r3.metric})")
    r4 = check_phase_diagram(
        extracted["shared_tokens"], extracted["modality_mask"], logg,
    )
    print(f"  Check 4: {r4.status} (diagnostic)")
    r5 = check_phase_separation(
        extracted["shared_tokens"], extracted["residual_tokens"],
        extracted["modality_mask"], logg,
    )
    print(f"  Check 5: {r5.status}  ({r5.metric})")
    # Check 6 + diagnostics — residual-vs-feature ceiling, cross-modal
    # retrieval, shared-token effective rank. All DIAGNOSTIC (do not gate).
    r6 = check_residual_vs_features(
        extracted["raw_features"], extracted["residual_tokens"],
        extracted["modality_mask"], extracted["catalog"],
        extracted["catalog_labels"], modality_targets,
        modality_cache_targets=mod_cache_targets,
        min_target_stars=1_000,  # match Check 3 — see comment there.
    )
    print(f"  Check 6: {r6.status}  ({r6.metric})")
    r7 = check_cross_modal_retrieval(
        extracted["shared_tokens"], extracted["modality_mask"],
    )
    print(f"  Retrieval: {r7.status}  ({r7.metric})")
    r8 = check_shared_effective_rank(
        extracted["shared_tokens"], extracted["modality_mask"],
    )
    print(f"  Effective rank: {r8.status}  ({r8.metric})")
    r9 = check_shared_residual_cca(
        extracted["shared_tokens"], extracted["residual_tokens"],
        extracted["modality_mask"],
    )
    print(f"  Shared/residual CCA: {r9.status}  ({r9.metric})")

    # Concept-recovery probes — {logg, age, binarity, inclination} on the
    # pooled cross-modality concat ({shared, residual, full}); not split per
    # modality. DIAGNOSTIC: logg gating stays with Check 1 (r1).
    #
    # Save Checks 1-9 plots + UMAP NOW, BEFORE the slow / hang-prone
    # concept-recovery step. This way a hang in concept-recovery (which
    # cannot be caught by try/except — it never returns) still leaves
    # eval_plots/ on disk for downstream inspection.
    plot_dir_early = run_dir / "eval_plots"
    plot_dir_early.mkdir(exist_ok=True)
    _early_plot_paths: dict[str, list[Path]] = {
        r1.name: _plot_logg_calibration(r1, plot_dir_early),
        r2.name: _plot_similarity_histograms(r2, plot_dir_early),
        r3.name: _plot_residual_scatter(r3, plot_dir_early),
        r4.name: _plot_phase_diagram(r4, plot_dir_early),
        r5.name: _plot_phase_separation(r5, plot_dir_early),
        r6.name: _plot_residual_vs_features(r6, plot_dir_early),
        r7.name: _plot_cross_modal_retrieval(r7, plot_dir_early),
        r8.name: _plot_effective_rank(r8, plot_dir_early),
        r9.name: _plot_shared_residual_cca(r9, plot_dir_early),
    }
    try:
        _early_umap = _plot_shared_umap(extracted, plot_dir_early)
        _early_plot_paths[r2.name] = _early_plot_paths.get(r2.name, []) + _early_umap
    except Exception as _e:  # noqa: BLE001 — viz must never break the eval gate
        print(f"[eval] shared-token UMAP failed ({type(_e).__name__}: {_e})")
    print(f"[eval] alignment-check plots saved → {plot_dir_early}")

    # Also write a PARTIAL report+summary now (without concept recovery),
    # so a hang in the next block still leaves machine-readable artifacts
    # on disk. The final block overwrites these once r10 lands.
    try:
        _r10_stub = CheckResult(
            name="Check 10: concept recovery",
            status="SKIP",
            metric={"note": "deferred — full-set extraction pending"},
        )
        _early_results = [r1, r2, r3, r4, r5, r6, r7, r8, r9, _r10_stub]
        _early_overall = "PASS" if all(
            r.passed for r in _early_results if r.gates_overall
        ) else "FAIL"
        _early_metadata = {
            "run_name": run_dir.name,
            "checkpoint_path": str(ckpt_path),
            "option": train_cfg["option"],
            "d_shared": train_cfg["d_shared"],
            "d_res": train_cfg["d_res"],
            "modalities": list(extracted["shared_tokens"].keys()),
            "n_val": len(val_indices),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "concept_recovery_status": "pending (will be overwritten if it completes)",
        }
        _early_report = render_report(
            _early_results, _early_overall, run_dir, _early_plot_paths,
            _early_metadata,
        )
        (run_dir / "alignment_eval_report.md").write_text(_early_report)
        (run_dir / "alignment_eval_summary.json").write_text(
            json.dumps({
                "overall": _early_overall, "metadata": _early_metadata,
                "results": [{"name": r.name, "status": r.status,
                             "metric": r.metric, "threshold": r.threshold}
                            for r in _early_results],
            }, indent=2, default=str)
        )
        print(f"[eval] partial report + summary saved (pre concept-recovery)")
    except Exception as _e:  # noqa: BLE001 — early-write must not break eval
        print(f"[eval] early partial-report write failed ({type(_e).__name__}: {_e})")

    # Run on the FULL aligned set, not just the val fold: the check does its
    # own internal 80/20 probe split, and the rare-label concepts only have a
    # few hundred labelled stars in any single 145k fold (binarity 774,
    # inclination 222 in val) — too few to probe. The full aligned set lifts
    # those to ~5.0k / ~1.5k. raw_features is skipped (concept recovery never
    # uses it, and it would be ~22 GB over the 968k-star set).
    # Concept recovery is the slowest + historically the flakiest step
    # (~5min of full-set token extraction + Ridge probes; has hung in past
    # runs on some envs). Wrapped in try/except so an exception here does
    # NOT prevent the alignment plots + report from being saved — r10 falls
    # back to a SKIP CheckResult and the rest of the function continues.
    print("[eval] extracting tokens on the full aligned set for concept recovery...")
    t_cr = time.time()
    try:
        full_loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=False,
            collate_fn=collate_records, num_workers=num_workers, pin_memory=True,
        )
        extracted_cr = extract_tokens(module, full_loader, device, include_raw=False)
        print(f"[eval] full-set tokens extracted in {time.time() - t_cr:.1f}s "
              f"({len(extracted_cr['star_ids'])} stars)")
        logg_cr = extracted_cr["catalog"][:, logg_idx]
        concept_labels = _load_concept_labels(extracted_cr["star_ids"])
        concepts = {
            "logg":        {"values": logg_cr, "kind": "regression"},
            "age":         {"values": concept_labels["age"], "kind": "regression",
                            "min_stars": 800},
            "binarity":    {"values": concept_labels["binarity"], "kind": "classification",
                            "min_stars": 800},
            "inclination": {"values": concept_labels["inclination"], "kind": "regression",
                            "min_stars": 300},
        }
        # Full-coverage: also probe the age/binarity/inclination concepts
        # on the Kepler-label record set — labelled Kepler stars that
        # were dropped from the min2 master (Kepler is their only counted
        # survey). They still carry Kepler+Gaia encoder features, so a
        # K=2 forward pass is in-distribution. The check fits a SEPARATE
        # probe on the expanded union.
        cr_kwargs: dict[str, Any] = {}
        if full_coverage:
            kl_path = Path(KEPLER_LABEL_MASTER_PATH)
            if not kl_path.exists():
                print(f"[eval] kepler-label master absent — building {kl_path} ...")
                build_kepler_label_master(str(kl_path))
            print("[eval] full-coverage: extracting tokens on the Kepler-label set...")
            kl_dataset = MultimodalRecordDataset(
                cache_root=train_cfg["cache_root"],
                master_path=str(kl_path),
                anchor=train_cfg.get("anchor", "gaia_source_id"),
                mode="full",
                modalities=train_cfg.get("modalities"),
                cache_dirs=train_cfg.get("cache_dirs"),
                aux_enabled=bool(train_cfg.get("aux_enabled", False)),
                aux_stats_path=train_cfg.get("aux_stats_path"),
            )
            kl_loader = DataLoader(
                kl_dataset, batch_size=batch_size, shuffle=False,
                collate_fn=collate_records, num_workers=num_workers, pin_memory=True,
            )
            extracted_kl = extract_tokens(module, kl_loader, device, include_raw=False)
            # Drop Kepler-label stars already in the aligned set — keep
            # the expanded population a disjoint union (no double-counting).
            aligned_ids = set(extracted_cr["star_ids"])
            keep = np.array(
                [i for i, s in enumerate(extracted_kl["star_ids"])
                 if s not in aligned_ids], dtype=int)
            print(f"[eval]   Kepler-label set: {len(extracted_kl['star_ids'])} stars, "
                  f"{len(keep)} not already in the aligned set")
            extra_ids = [extracted_kl["star_ids"][i] for i in keep]
            extra_labels = _load_concept_labels(extra_ids)
            cr_kwargs = dict(
                extra_shared_tokens={m: t[keep] for m, t
                                     in extracted_kl["shared_tokens"].items()},
                extra_residual_tokens={m: t[keep] for m, t
                                       in extracted_kl["residual_tokens"].items()},
                extra_modality_mask={m: t[keep] for m, t
                                     in extracted_kl["modality_mask"].items()},
                extra_concepts={
                    "logg": np.full(len(extra_ids), np.nan),
                    "age": extra_labels["age"],
                    "binarity": extra_labels["binarity"],
                    "inclination": extra_labels["inclination"],
                },
            )

        r10 = check_concept_recovery(
            extracted_cr["shared_tokens"], extracted_cr["residual_tokens"],
            extracted_cr["modality_mask"], concepts, **cr_kwargs,
        )
        print(f"  Concept recovery: {r10.status}  ({r10.metric})")
    except Exception as _cr_e:  # noqa: BLE001 — plots/report must always save
        import traceback
        print(f"[eval] concept recovery failed ({type(_cr_e).__name__}: {_cr_e}); "
              f"r10 ← SKIP, alignment plots + report still saved.")
        traceback.print_exc()
        r10 = CheckResult(
            name="Check 10: concept recovery",
            status="SKIP",
            metric={"error": str(_cr_e)},
            diagnostics={"exception_type": type(_cr_e).__name__},
        )

    results = [r1, r2, r3, r4, r5, r6, r7, r8, r9, r10]

    # Overall (Checks 1-3): PASS iff every gating check passes.
    gating = [r for r in results if r.gates_overall]
    if gating and all(r.passed for r in gating):
        overall = "PASS"
    else:
        overall = "FAIL"

    # Plots
    plot_dir = run_dir / "eval_plots"
    plot_dir.mkdir(exist_ok=True)
    plot_paths: dict[str, list[Path]] = {
        r1.name: _plot_logg_calibration(r1, plot_dir),
        r2.name: _plot_similarity_histograms(r2, plot_dir),
        r3.name: _plot_residual_scatter(r3, plot_dir),
        r4.name: _plot_phase_diagram(r4, plot_dir),
        r5.name: _plot_phase_separation(r5, plot_dir),
        r6.name: _plot_residual_vs_features(r6, plot_dir),
        r7.name: _plot_cross_modal_retrieval(r7, plot_dir),
        r8.name: _plot_effective_rank(r8, plot_dir),
        r9.name: _plot_shared_residual_cca(r9, plot_dir),
        r10.name: [],  # concept-recovery matrix — no dedicated plot
    }
    # Shared-embedding UMAP — a visualization, not tied to a single check;
    # attach it to Check 2 (the other cross-modal-structure check) so it
    # lands in the report. Best-effort: a UMAP failure must not fail eval.
    try:
        umap_plots = _plot_shared_umap(extracted, plot_dir)
        plot_paths[r2.name] = plot_paths.get(r2.name, []) + umap_plots
    except Exception as e:  # noqa: BLE001 — viz must never break the eval gate
        print(f"[eval] shared-token UMAP failed ({type(e).__name__}: {e})")

    metadata = {
        "run_name": run_dir.name,
        "checkpoint_path": str(ckpt_path),
        "option": train_cfg["option"],
        "d_shared": train_cfg["d_shared"],
        "d_res": train_cfg["d_res"],
        "modalities": list(extracted["shared_tokens"].keys()),
        "n_val": len(val_indices),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    report_md = render_report(results, overall, run_dir, plot_paths, metadata)
    report_path = run_dir / "alignment_eval_report.md"
    report_path.write_text(report_md)
    print(f"[eval] report → {report_path}")

    # Persist machine-readable summary too.
    def _strip_arrays(obj):
        # Keep nested dicts (e.g. Check 3's per-target {tgt: {R2, n, status}})
        # but drop numpy arrays (e.g. effective_rank's explained_variance_ratio
        # vectors) so the JSON stays small.
        if isinstance(obj, dict):
            return {k: _strip_arrays(v) for k, v in obj.items()
                    if not isinstance(v, (np.ndarray,))}
        if isinstance(obj, list):
            return [_strip_arrays(x) for x in obj if not isinstance(x, (np.ndarray,))]
        return obj

    summary = {
        "overall": overall,
        "metadata": metadata,
        "results": [
            {
                "name": r.name, "status": r.status,
                "metric": r.metric, "threshold": r.threshold,
                "per_modality": _strip_arrays(r.per_modality),
            }
            for r in results
        ],
    }
    (run_dir / "alignment_eval_summary.json").write_text(json.dumps(summary, indent=2, default=str))

    return results, overall, report_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Stage 2 alignment evaluation.")
    parser.add_argument("--run-dir", required=True,
                        help="Training run directory (contains config.json + checkpoint).")
    parser.add_argument("--checkpoint", default="best_checkpoint.pt",
                        help="Checkpoint filename within run-dir.")
    parser.add_argument("--fold", default="val", choices=["val", "test"],
                        help="Which split to evaluate on.")
    parser.add_argument("--batch-size", type=int, default=256)
    # Default 0 — see the num_workers comment on evaluate(); >0 forks and can
    # deadlock the OpenMP checks. Overridable, but you probably do not want to.
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--full-coverage", action="store_true",
                        help="Also probe age/binarity/inclination on the full "
                             "labelled set (aligned ∪ Kepler-label stars "
                             "dropped from the min2 master).")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.is_dir():
        print(f"[eval] {run_dir} is not a directory", file=sys.stderr)
        sys.exit(2)

    _, overall, _ = evaluate(
        run_dir,
        checkpoint_name=args.checkpoint,
        fold=args.fold,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        full_coverage=args.full_coverage,
    )
    sys.exit(0 if overall == "PASS" else 1)


if __name__ == "__main__":
    main()
