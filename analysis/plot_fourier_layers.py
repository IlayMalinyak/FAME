"""Publication figures: Fourier modes at all three representation layers.

For each latent coordinate (Teff, [Fe/H], log g, log10 Prot, log10 age):
3 x 6 grid — rows = raw z_i / shared (64) / residual (192), columns = the six
modality blocks; each panel = the top-4 lattice mode shapes phi_n(x) on the
coordinate's conditional lattice, annotated with the Toeplitz R^2 and node
counts (prediction under translation symmetry: 1-2-3-4).

Outputs -> $FINAL_FIGS_DIR (default $FAME_DATA/multimodal_astro/plots/final_figs/)
  fig_fourier_layers.png (Teff) + fig_fourier_layers_<coord>.png
Run with PYTHONPATH=<repo root> (needs the alignment module for the backbone).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import MaxNLocator

from util.paths import FAME_DATA

RUN_DIR = Path("multimodal_alignment/logs/align_perceiver_min1_recon1pass_cov1")
ZI_NPZ = "binarity_raw_tokens_v3.npz"
SIGBAL_DUMP = "binarity_unified_flex_sigbal/predictions/predictions_zi_xgb.csv"
WAVE1A_CAND = "anomaly/overactive_wave1/candidates.csv"
BINARIES_PARQUET = Path("multimodal_alignment/labeled_datasets/binaries_dataset.parquet")
AGES_PARQUET = Path("multimodal_alignment/labeled_datasets/ages_dataset_reliable.parquet")
MASTER_PARQUET = Path(FAME_DATA, "multimodal/multimodal_df_min2.parquet")
OUT_DIR = Path(os.environ.get("FINAL_FIGS_DIR",
                    f"{FAME_DATA}/multimodal_astro/plots/final_figs"))

SEED = 0
BATCH = 1024
CLUSTER_PROB_MIN = 0.5

BLOCKS = ["kepler_lc", "lamost", "apogee", "tess_lc", "gaia", "galah"]
BLOCK_TITLES = {"kepler_lc": "Kepler LC", "lamost": "LAMOST",
                "apogee": "APOGEE", "tess_lc": "TESS LC", "gaia": "Gaia XP",
                "galah": "GALAH"}
ROWS = [("raw", "Raw $z_i$"), ("s", "Shared (64)"), ("r", "Residual (192)")]
MODE_COLORS = ["#2563eb", "#b45309", "#0e9f6e", "#7c3aed"]
INK, MUTED = "#1f2937", "#6b7280"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "figure.dpi": 150,
    "axes.grid": True, "grid.alpha": 0.18,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelsize": 15, "axes.labelweight": "bold",
    "axes.titlesize": 14, "axes.titleweight": "bold",
    "xtick.labelsize": 10, "ytick.labelsize": 10,
    "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK,
})


def count_nodes(phi: np.ndarray) -> int:
    s = np.sign(phi[np.abs(phi) > 1e-12])
    return int((s[1:] != s[:-1]).sum())


def toeplitz_r2(G: np.ndarray) -> float:
    n = len(G)
    lag = np.abs(np.arange(n)[None, :] - np.arange(n)[:, None])
    T = np.zeros_like(G)
    for l in np.unique(lag):
        m = lag == l
        T[m] = G[m].mean()
    return 1.0 - float(((G - T) ** 2).sum() / (G ** 2).sum())


def lattice_modes(F, xvals, lo, hi, nbins, min_per_bin):
    edges = np.linspace(lo, hi, nbins + 1)
    which = np.digitize(xvals, edges) - 1
    centers, W = [], []
    for bi in range(nbins):
        r = np.where(which == bi)[0]
        if len(r) < min_per_bin:
            continue
        centers.append(0.5 * (edges[bi] + edges[bi + 1]))
        W.append(F[r].mean(axis=0))
    if len(centers) < 10:
        return None
    centers = np.array(centers)
    W = np.stack(W)
    W = W - W.mean(axis=0)
    nb = len(centers)
    U, _, _ = np.linalg.svd(W, full_matrices=False)
    phi = U[:, :4] * np.sqrt(nb)
    return centers, phi, toeplitz_r2(W @ W.T)


def lattices(teff, logg, feh, logprot, logage) -> dict:
    """The per-coordinate lattice definitions (range, bins, conditioning
    slice). Module-level so other readouts (smoothctl_geometry) reuse
    the exact slices instead of copying them."""
    th_ok = np.isfinite(teff) & np.isfinite(logg) & np.isfinite(feh)
    ms = th_ok & (logg > 4.2) & (np.abs(feh) < 0.2)
    return {
        "teff": dict(
            xv=teff, rng=(4200, 6800), nbins=32, min_per_bin=50,
            slice=ms, xlabel=r"$T_{\rm eff}$ [K]",
            sub=r"$T_{\rm eff}$ lattice (MS dwarfs, $|$[Fe/H]$|<0.2$)",
            fname="fig_fourier_layers.png"),
        "feh": dict(
            xv=feh, rng=(-0.9, 0.45), nbins=27, min_per_bin=50,
            slice=th_ok & (logg > 4.2) & (teff > 5400) & (teff < 6200),
            xlabel="[Fe/H] [dex]",
            sub=r"[Fe/H] lattice ($T_{\rm eff}$ 5400–6200 K, log g$>$4.2)",
            fname="fig_fourier_layers_feh.png"),
        "logg": dict(
            xv=logg, rng=(3.5, 4.65), nbins=20, min_per_bin=50,
            slice=th_ok & (np.abs(feh) < 0.2) & (teff > 5000) & (teff < 6000),
            xlabel=r"$\log g$ [dex]",
            sub=r"$\log g$ lattice ($T_{\rm eff}$ 5000–6000 K, $|$[Fe/H]$|<0.2$)",
            fname="fig_fourier_layers_logg.png"),
        "logprot": dict(
            xv=logprot, rng=(0.15, 1.65), nbins=20, min_per_bin=25,
            slice=th_ok & (logg > 4.2) & (teff > 4000) & (teff < 6500)
            & np.isfinite(logprot),
            xlabel=r"$\log_{10} P_{\rm rot}$ [d]",
            sub=r"$\log_{10} P_{\rm rot}$ lattice (dwarfs, "
                r"$T_{\rm eff}$ 4000–6500 K) — sparse coverage",
            fname="fig_fourier_layers_logprot.png"),
        "logage": dict(
            xv=logage, rng=(-0.5, 1.1), nbins=20, min_per_bin=50,
            slice=np.isfinite(teff) & np.isfinite(logg) & (logg > 4.0)
            & (teff > 5600) & (teff < 6400) & np.isfinite(logage),
            xlabel=r"$\log_{10}$ age [Gyr]",
            sub=r"$\log_{10}$ age lattice ($T_{\rm eff}$ 5600–6400 K, "
                r"log g$>$4.0)",
            fname="fig_fourier_layers_logage.png"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=RUN_DIR)
    ap.add_argument("--checkpoint", default="best_checkpoint.pt")
    ap.add_argument("--coords", default="teff,feh,logg,logprot,logage")
    ap.add_argument("--title-suffix", default="",
                    help="appended to the suptitle after an em dash; mathtext "
                         r"allowed, e.g. 'no $L_{\rm{smooth}}$'")
    ap.add_argument("--out-name", default="",
                    help="output filename inside FINAL_FIGS_DIR. Only valid "
                         "with a single --coords entry (this script otherwise "
                         "writes one file per coordinate). Set it when "
                         "rendering a non-default arm so the default figure is "
                         "not overwritten.")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from multimodal_alignment.evaluation.evaluate_alignment import \
        _build_module_from_checkpoint
    from multimodal_alignment.evaluation.fine_tune.age_transformer import \
        RawStore

    raw = np.load(args.run_dir / ZI_NPZ, allow_pickle=True)
    mods = [str(m) for m in raw["mods"]]
    ids = raw["star_ids"].astype(np.int64)
    N = len(ids)
    masks = {m: raw[f"mask__{m}"].astype(bool) for m in mods}
    Z = {m: raw[f"z__{m}"] for m in mods}
    store = RawStore(raw, device)
    dataset_dims = {str(m): int(dd) for m, dd in zip(raw["mods"],
                                                     raw["mod_dims"])}
    ckpt = torch.load(str(args.run_dir / args.checkpoint), map_location="cpu",
                      weights_only=False)
    module = _build_module_from_checkpoint(ckpt, dataset_dims, device,
                                           attach_v1_backbone_shim=True)
    bb = module.latent_backbone.eval()

    b = (pd.read_parquet(BINARIES_PARQUET)
         .dropna(subset=["gaia_source_id"]).astype({"gaia_source_id": np.int64})
         .drop_duplicates("gaia_source_id").set_index("gaia_source_id")
         .reindex(ids))
    is_ref = ((b["n_binary_detections"].fillna(0) == 0)
              & b["operational_single"].fillna(False).astype(bool)).to_numpy()
    ch = lambda *cs: np.any(np.stack([(b[c].fillna(-1) == 1).to_numpy()
                                      for c in cs]), axis=0)
    binary_any = ch("channel_eclipsing_kepler", "channel_eclipsing_tess",
                    "channel_sb1_apogee", "channel_sb2_apogee",
                    "channel_sb2_galah", "channel_sb2_lamost",
                    "channel_astrometric_gaia", "channel_wide_gaia")
    ages = (pd.read_parquet(AGES_PARQUET)
            .dropna(subset=["gaia_source_id"]).astype({"gaia_source_id": np.int64})
            .drop_duplicates("gaia_source_id").set_index("gaia_source_id")
            .reindex(ids))
    cl = ages["hunt2023_cluster_name"].where(
        ages["hunt2023_membership_prob"].fillna(0) > CLUSTER_PROB_MIN)
    cl = cl.fillna(ages["chronoflow_cluster_name"].where(
        ages["chronoflow_membership_prob"].fillna(0) > CLUSTER_PROB_MIN))
    dump = pd.read_csv(args.run_dir / SIGBAL_DUMP,
                       usecols=["gaia_source_id", "channel", "class_label"])
    gold = np.isin(ids, dump.loc[(dump["channel"] == "unified_gold") &
                                 (dump["class_label"] == "single"),
                                 "gaia_source_id"].astype(np.int64).to_numpy())
    w1a = np.zeros(N, bool)
    if (args.run_dir / WAVE1A_CAND).exists():
        c = pd.read_csv(args.run_dir / WAVE1A_CAND)
        w1a = np.isin(ids, c.loc[(c["direction"] == "over_active") & c["clean"],
                                 "gaia_source_id"].astype(np.int64).to_numpy())
    clean = is_ref & ~(binary_any | gold | cl.notna().to_numpy() | w1a)

    master = (pd.read_parquet(MASTER_PARQUET, columns=[
        "gaia_source_id", "teff", "logg", "feh", "prot"])
        .drop_duplicates("gaia_source_id").set_index("gaia_source_id")
        .reindex(ids))
    teff = master["teff"].to_numpy()
    logg = master["logg"].to_numpy()
    feh = master["feh"].to_numpy()
    age_v = ages["age_consensus"].to_numpy() if "age_consensus" in ages \
        else np.full(N, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        logprot = np.where(master["prot"] > 0, np.log10(master["prot"]),
                           np.nan)
        logage = np.where(age_v > 0, np.log10(age_v), np.nan)
    th_ok = np.isfinite(teff) & np.isfinite(logg) & np.isfinite(feh)
    ms = th_ok & (logg > 4.2) & (np.abs(feh) < 0.2)

    LATTICES = lattices(teff, logg, feh, logprot, logage)
    coords = [c.strip() for c in args.coords.split(",") if c.strip()]
    if args.out_name and len(coords) != 1:
        raise SystemExit(
            f"--out-name is a single filename but --coords requests "
            f"{len(coords)} figures ({', '.join(coords)}); they would "
            f"overwrite each other. Pass one coordinate, or drop --out-name.")

    # ---- one backbone forward over the union of all lattice slices -----------
    union = np.zeros(N, bool)
    for cname in coords:
        L = LATTICES[cname]
        xv = L["xv"]
        union |= (clean & L["slice"] & np.isfinite(xv)
                  & (xv >= L["rng"][0]) & (xv < L["rng"][1]))
    idx_u = np.where(union)[0]
    pos_u = np.full(N, -1, np.int64)
    pos_u[idx_u] = np.arange(len(idx_u))
    print(f"[layers] union of lattice slices: {len(idx_u):,} stars; forwarding")
    S = {m: [] for m in mods}
    R = {m: [] for m in mods}
    with torch.no_grad():
        for i0 in range(0, len(idx_u), BATCH):
            z, mk, aux = store.batch(idx_u[i0:i0 + BATCH])
            s, r = bb(z, mk, aux)
            for m in mods:
                S[m].append(s[m].float().cpu().numpy())
                R[m].append(r[m].float().cpu().numpy())
    for m in mods:
        S[m] = np.concatenate(S[m])
        R[m] = np.concatenate(R[m])
    print("[layers] forward done")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for cname in coords:
        L = LATTICES[cname]
        xv = L["xv"]
        lo, hi = L["rng"]
        base = clean & L["slice"] & np.isfinite(xv) & (xv >= lo) & (xv < hi)
        # the annotations are the result; dump them so an ablation can be
        # tabulated without reading numbers off 18 panels
        tab = []
        fig, axes = plt.subplots(3, len(BLOCKS),
                                 figsize=(3.05 * len(BLOCKS), 8.6),
                                 sharex="col")
        for j, m in enumerate(BLOCKS):
            rows_m = np.where(base & masks[m])[0]
            xvals = xv[rows_m]
            um = pos_u[rows_m]
            feats = {"raw": Z[m][rows_m].astype(np.float32),
                     "s": S[m][um], "r": R[m][um]}
            for i, (rk, rname) in enumerate(ROWS):
                ax = axes[i, j]
                res = lattice_modes(feats[rk], xvals, lo, hi, L["nbins"],
                                    L["min_per_bin"])
                if res is None:
                    ax.text(0.5, 0.5, "insufficient\ncoverage",
                            transform=ax.transAxes, ha="center", va="center",
                            fontsize=11, color=MUTED)
                    ax.set_yticks([])
                    tab.append({"coord": cname, "layer": rk, "block": m,
                                "n_stars": len(rows_m), "n_bins": 0,
                                "r2_toep": np.nan, "nodes": ""})
                else:
                    centers, phi, r2 = res
                    nodes = [count_nodes(phi[:, n])
                             for n in range(phi.shape[1])]
                    tab.append({"coord": cname, "layer": rk, "block": m,
                                "n_stars": len(rows_m), "n_bins": len(centers),
                                "r2_toep": round(float(r2), 4),
                                "nodes": "·".join(str(n) for n in nodes)})
                    for n in range(min(4, phi.shape[1])):
                        ax.plot(centers, phi[:, n], "-", lw=1.9,
                                color=MODE_COLORS[n],
                                solid_capstyle="round")
                    ax.text(0.03, 0.965, rf"$R^2_{{\rm Toep}}={r2:.2f}$",
                            transform=ax.transAxes, fontsize=10.5, va="top",
                            color=INK)
                    ax.text(0.03, 0.055,
                            "nodes " + "·".join(str(n) for n in nodes),
                            transform=ax.transAxes, fontsize=9.5,
                            va="bottom", color=MUTED)
                    ax.margins(y=0.18)
                ax.xaxis.set_major_locator(MaxNLocator(4))
                if i == 0:
                    ax.set_title(BLOCK_TITLES[m], pad=8)
                if j == 0:
                    ax.set_ylabel(rname)
                if i == 2:
                    ax.set_xlabel(L["xlabel"])
        from matplotlib.lines import Line2D
        fig.legend(handles=[Line2D([], [], color=MODE_COLORS[n], lw=2.6,
                                   label=f"mode {n+1}") for n in range(4)],
                   frameon=False, fontsize=12, ncol=4, loc="lower center",
                   bbox_to_anchor=(0.5, -0.035))
        fig.suptitle("Translation Equivariance Across Representation Layers"
                     + (f" — {args.title_suffix}" if args.title_suffix else ""),
                     fontsize=20, fontweight="bold", y=1.02)
        fig.text(0.5, 0.975, L["sub"], ha="center", fontsize=13, color=MUTED)
        fig.tight_layout(rect=(0, 0.01, 1, 0.965))
        out = OUT_DIR / (args.out_name or L["fname"])
        fig.savefig(out, bbox_inches="tight", dpi=300)
        plt.close(fig)
        csv = out.with_suffix(".csv")
        pd.DataFrame(tab).to_csv(csv, index=False)
        print(f"[layers] wrote {out} and {csv.name}")


if __name__ == "__main__":
    main()
