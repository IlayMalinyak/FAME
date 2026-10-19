"""Money plot: the modality-AVERAGED shared token (one 64-d vector per star).

Each star's shared tokens (one per available modality, VICReg-aligned) are
averaged into a single 64-d vector: s_bar = mean_m s_m. On the clean-MS Teff
lattice we show, in one row:

  A. the Fourier mode shapes phi_n(Teff) (+ node counts, Toeplitz R^2)
  B. the PC1-PC2 manifold (bin means over the individual-star cloud)
  C. the PC2-PC3 Lissajous projection

Output -> /home/ilay.kamai/work/multimodal_astro/plots/final_figs/fig_money_shared.png
Run with PYTHONPATH=<repo root>.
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
from matplotlib.colors import ListedColormap

RUN_DIR = Path("multimodal_alignment/logs/align_perceiver_min1_recon1pass_cov1")
ZI_NPZ = "binarity_raw_tokens_v3.npz"
SIGBAL_DUMP = "binarity_unified_flex_sigbal/predictions/predictions_zi_xgb.csv"
WAVE1A_CAND = "anomaly/overactive_wave1/candidates.csv"
BINARIES_PARQUET = Path("multimodal_alignment/labeled_datasets/binaries_dataset.parquet")
AGES_PARQUET = Path("multimodal_alignment/labeled_datasets/ages_dataset_reliable.parquet")
MASTER_PARQUET = Path("/home/ilay.kamai/work/multimodal/multimodal_df_min2.parquet")
if not MASTER_PARQUET.exists():
    # The 2026-08 migration moved $HOME under /shared and left the old
    # /home/users prefix dead. Same file, same inode tree -- only the prefix
    # changed -- so rewrite it rather than hard-fail on a path that no longer
    # resolves. [[home-path-moved-to-shared]]
    _moved = Path(str(MASTER_PARQUET).replace(
        "/home/ilay.kamai",
        "/shared/cycle2_iit_perets_prj/users/ilay.kamai", 1))
    if _moved.exists():
        MASTER_PARQUET = _moved
OUT = Path(os.environ.get("FINAL_FIGS_DIR",
                    "/home/ilay.kamai/work/multimodal_astro/plots/final_figs")) / "fig_money_shared.png"

SEED = 0
LO, HI, NBINS = 4200, 6800, 32
MIN_PER_BIN = 50
BATCH = 1024
N_CLOUD = 6000
CLUSTER_PROB_MIN = 0.5

INK, MUTED = "#1f2937", "#9ca3af"
MODE_COLORS = ["#2563eb", "#b45309", "#0e9f6e", "#7c3aed"]
TEFF_CMAP = ListedColormap(plt.cm.plasma(np.linspace(0.02, 0.90, 256)))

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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=RUN_DIR)
    ap.add_argument("--checkpoint", default="best_checkpoint.pt")
    ap.add_argument("--title-suffix", default="",
                    help="appended to the suptitle after an em dash; mathtext "
                         r"allowed, e.g. 'no $L_{\rm{smooth}}$'")
    ap.add_argument("--out-name", default="",
                    help="output filename inside FINAL_FIGS_DIR "
                         "(default fig_money_shared.png). Set it when rendering "
                         "a non-default arm so the s1 figure is not overwritten.")
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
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
        "gaia_source_id", "teff", "logg", "feh"])
        .drop_duplicates("gaia_source_id").set_index("gaia_source_id")
        .reindex(ids))
    teff = master["teff"].to_numpy()
    logg = master["logg"].to_numpy()
    feh = master["feh"].to_numpy()
    ms = (np.isfinite(teff) & np.isfinite(logg) & (logg > 4.2)
          & np.isfinite(feh) & (np.abs(feh) < 0.2))
    sel = clean & ms & (teff >= LO) & (teff < HI)
    idx = np.where(sel)[0]
    print(f"[money] clean MS slice: {len(idx):,} stars; forwarding")

    # modality-averaged shared token: mean over PRESENT modalities per star
    Sbar = np.zeros((len(idx), 64), np.float64)
    cnt = np.zeros(len(idx), np.float64)
    with torch.no_grad():
        for i0 in range(0, len(idx), BATCH):
            rows = idx[i0:i0 + BATCH]
            z, mk, aux = store.batch(rows)
            s, _ = bb(z, mk, aux)
            for m in mods:
                pm = masks[m][rows]
                Sbar[i0:i0 + len(rows)][pm] += s[m].float().cpu().numpy()[pm]
                cnt[i0:i0 + len(rows)] += pm
    Sbar = (Sbar / np.maximum(cnt, 1)[:, None]).astype(np.float32)
    print(f"[money] averaged over {cnt.mean():.1f} modalities/star on average")

    # lattice
    edges = np.linspace(LO, HI, NBINS + 1)
    tv = teff[idx]
    which = np.digitize(tv, edges) - 1
    centers, W = [], []
    for bi in range(NBINS):
        r = np.where(which == bi)[0]
        if len(r) < MIN_PER_BIN:
            continue
        centers.append(0.5 * (edges[bi] + edges[bi + 1]))
        W.append(Sbar[r].mean(axis=0))
    centers = np.array(centers)
    W = np.stack(W)
    mu = W.mean(axis=0)
    Wc = W - mu
    nb = len(centers)
    r2 = toeplitz_r2(Wc @ Wc.T)
    U, Sv, Vt = np.linalg.svd(Wc, full_matrices=False)
    phi = U[:, :4] * np.sqrt(nb)
    nodes = [count_nodes(phi[:, n]) for n in range(4)]
    pcs = U * Sv
    cloud = (Sbar[rng.permutation(len(idx))[:N_CLOUD]] - mu) @ Vt.T
    print(f"[money] bins={nb} toepR2={r2:.2f} nodes={nodes}")

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))
    ax = axes[0]
    ax.margins(y=0.14)
    for n in range(4):
        ax.plot(centers, phi[:, n], "-", lw=2.0, color=MODE_COLORS[n],
                label=f"mode {n+1}", solid_capstyle="round")
    ax.text(0.03, 0.965, rf"$R^2_{{\rm Toep}}={r2:.2f}$" + "\n"
            + "nodes " + "·".join(str(n) for n in nodes),
            transform=ax.transAxes, fontsize=10.5, va="top", color=INK)
    ax.set_xlabel(r"$T_{\rm eff}$ [K]")
    ax.set_ylabel(r"mode shape $\varphi_n(T_{\rm eff})$")
    ax.set_title("Fourier modes")

    sc = None
    for k, (a, bq) in enumerate(((0, 1), (1, 2))):
        ax = axes[k + 1]
        ax.scatter(cloud[:, a], cloud[:, bq], s=3, color=MUTED, alpha=0.25,
                   linewidths=0, zorder=1, rasterized=True)
        ax.plot(pcs[:, a], pcs[:, bq], "-", color=INK, lw=0.9, zorder=2)
        sc = ax.scatter(pcs[:, a], pcs[:, bq], c=centers, cmap=TEFF_CMAP,
                        s=42, zorder=3, edgecolor="white", linewidth=0.6)
        ax.set_xlabel(f"PC{a+1}")
        ax.set_ylabel(f"PC{bq+1}")
        ax.set_title(f"PC{a+1}–PC{bq+1}")
    cb = fig.colorbar(sc, ax=axes[2], shrink=0.9, pad=0.03)
    cb.set_label(r"$T_{\rm eff}$ [K]", fontsize=11)
    cb.ax.tick_params(labelsize=9)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=MODE_COLORS[n], lw=2.4,
                               label=f"mode {n+1}") for n in range(4)],
               frameon=False, fontsize=10.5, ncol=4, loc="lower center",
               bbox_to_anchor=(0.22, -0.06))
    fig.suptitle("The Multimodal Shared Manifold "
                 "(shared tokens averaged across modalities)"
                 + (f" — {args.title_suffix}" if args.title_suffix else ""),
                 fontsize=17, fontweight="bold", y=1.06)
    fig.tight_layout()
    out = OUT.parent / args.out_name if args.out_name else OUT
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[money] wrote {out}")


if __name__ == "__main__":
    main()
