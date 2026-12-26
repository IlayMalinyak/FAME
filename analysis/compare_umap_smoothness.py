"""L_smooth ablation — what does the graph-Laplacian term do to the latent?

`alignment.vicreg_smoothness` (option_c.py::_laplacian_smoothness) builds a k-NN
graph over stars in PHYSICAL label space (smoothness_ref_labels = teff, logg) and
penalises the Gaussian-weighted Dirichlet energy of the pooled shared token over
that graph: physical neighbours are pulled to be latent neighbours.

TWO UMAPS SIDE BY SIDE CANNOT SETTLE THIS. UMAP is a non-linear embedding with
its own free parameters; two runs of it on the SAME data already look different,
so "the with-L_smooth panel looks cleaner" is not evidence. This script therefore
reports the quantity the term actually minimises, measured on held-out stars in
both arms, and uses the UMAP only to show what that number looks like:

  E / E_shuffled   the Dirichlet energy of the pooled shared token over the
                   (teff, logg) k-NN graph, divided by the same energy after
                   shuffling the latent across stars. The ratio is SCALE-FREE
                   (a model that simply shrinks its latent cannot win it) and
                   1.0 means "no more physically-smooth than noise". LOWER =
                   smoother. This is the loss term, evaluated out-of-sample.

  kNN dispersion   median |Δteff| (K) and |Δlogg| (dex) between a star and its k
                   nearest LATENT neighbours. Same idea in physical units, and
                   it does not assume the loss's own weighting.

  kNN R²           leave-one-out R² of predicting teff / logg from the mean of a
                   star's k latent neighbours. Answers "is the label actually
                   recoverable from latent locality", which is the thing a
                   smooth latent is supposed to buy.

⚠️ SEED. Best-checkpoint selection on this plateau is close to a random draw
so a with/without gap only means something
if it is bigger than the seed-to-seed gap in the same metric. Pass a second seed
of the SAME arm as a third run and compare the two gaps before claiming anything.

    python analysis/compare_umap_smoothness.py \
        --run "with L_smooth:multimodal_alignment/logs/<run>_pat60_s1" \
        --run "without L_smooth:multimodal_alignment/logs/<run>_pat60_s1_nosmooth" \
        --fold test

Outputs -> multimodal_alignment/plots/eval_labels/
    umap_smoothness_ablation{tag}.png          (--pdf for a vector copy too)
    umap_smoothness_ablation{tag}.csv      the metric table
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from util.paths import FAME_OUT

ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = Path(FAME_OUT) / "multimodal_alignment" / "plots" / "eval_labels"

INK, MUTED, GRID = "#16262e", "#5a6167", "#c8ccce"
CMAP = ListedColormap(plt.get_cmap("magma_r")(np.linspace(0.18, 0.90, 256)))

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm",
    "font.size": 13, "axes.linewidth": 1.4,
    "xtick.major.width": 1.2, "ytick.major.width": 1.2,
    "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK,
})


def load_run(run_dir: Path, fold: str) -> dict:
    # a run may also be given as the dump file itself (e.g. the published features_test_aircc.npz)
    f = run_dir if run_dir.suffix == ".npz" else run_dir / "features" / f"features_{fold}.npz"
    if not f.exists():
        raise SystemExit(
            f"missing {f}\nDump it first:\n"
            f"  python -m multimodal_alignment.scripts.dump_alignment_features "
            f"--run-dir {run_dir} --fold {fold} --no-umap")
    d = np.load(f, allow_pickle=True)
    labels = [str(s) for s in d["catalog_labels"]]
    return {"star_ids": d["star_ids"].astype(np.int64),
            "z": d["pooled_shared"].astype(np.float32),
            "cat": d["catalog"].astype(np.float32),
            "labels": labels,
            "n_present": d["n_present"]}


def dirichlet_ratio(z: np.ndarray, ref: np.ndarray, k: int, rng) -> tuple[float, float]:
    """Replicates option_c.py::_laplacian_smoothness in numpy, then divides by
    the same energy on a shuffled latent.

    The shuffle is the whole point: raw energy scales with the latent's own
    variance, so a model that shrinks its embedding would score "smoother"
    without organising anything. The ratio removes that.
    """
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k + 1).fit(ref)
    dist, idx = nn.kneighbors(ref)
    src = np.repeat(np.arange(len(ref)), k)
    dst = idx[:, 1:].ravel()
    d2 = (dist[:, 1:].ravel()) ** 2
    sigma = max(float(np.median(d2)), 1e-12)
    w = np.exp(-d2 / (2.0 * sigma))

    def energy(zz):
        diff2 = ((zz[src] - zz[dst]) ** 2).mean(axis=1)
        return float((w * diff2).sum() / max(w.sum(), 1e-12))

    e = energy(z)
    perm = rng.permutation(len(z))
    return e, energy(z[perm])


def latent_knn_stats(z: np.ndarray, targets: dict[str, np.ndarray],
                     k: int) -> dict[str, float]:
    """Dispersion and leave-one-out kNN R² of each physical label over the
    star's k nearest LATENT neighbours (the star itself excluded)."""
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k + 1).fit(z)
    _, idx = nn.kneighbors(z)
    nb = idx[:, 1:]
    out = {}
    for name, y in targets.items():
        ok = np.isfinite(y)
        nb_y = y[nb]
        valid = ok[:, None] & np.isfinite(nb_y)
        with np.errstate(invalid="ignore"):
            disp = np.nanmedian(np.abs(nb_y - y[:, None])[valid])
            pred = np.where(valid.any(axis=1),
                            np.nanmean(np.where(valid, nb_y, np.nan), axis=1),
                            np.nan)
        m = ok & np.isfinite(pred)
        r2 = 1.0 - np.sum((y[m] - pred[m]) ** 2) / np.sum((y[m] - y[m].mean()) ** 2)
        out[f"knn_disp_{name}"] = float(disp)
        out[f"knn_r2_{name}"] = float(r2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True,
                    metavar="LABEL:RUN_DIR",
                    help="repeat; the first is treated as the reference arm")
    ap.add_argument("--fold", default="test", choices=["all", "test", "val", "train"])
    ap.add_argument("--colour-by", nargs="+", default=["teff", "logg"],
                    help="catalog labels to colour the UMAPs by "
                         "(default = smoothness_ref_labels)")
    ap.add_argument("--k", type=int, default=8,
                    help="must match alignment.smoothness_k to reproduce the loss")
    ap.add_argument("--max-points", type=int, default=40000)
    ap.add_argument("--n-neighbors", type=int, default=30)
    ap.add_argument("--min-dist", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--metrics-in-title", action="store_true",
                    help="print E/E_shuf + kNN R2 + kNN dispersion in the panel "
                         "titles. OFF by default — the numbers live in the CSV.")
    ap.add_argument("--out-tag", default="")
    ap.add_argument("--panel-size", type=float, default=5.4,
                    help="inches per panel; raise it for a one-row figure")
    ap.add_argument("--point-size", type=float, default=2.0)
    ap.add_argument("--pdf", action="store_true",
                    help="also write a vector .pdf (PNG-only by default)")
    ap.add_argument("--exclude", default=None, metavar="NPY",
                    help="star ids to drop before subsampling, e.g. the alignment train/val draw "
                         "(exclude_alignment_train_val.npy)")
    ap.add_argument("--out-dir", default=None, help="default multimodal_alignment/plots/eval_labels")
    args = ap.parse_args()
    global OUT_DIR
    if args.out_dir:
        OUT_DIR = Path(args.out_dir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    runs = []
    for spec in args.run:
        if ":" not in spec:
            raise SystemExit(f"--run must be LABEL:RUN_DIR, got {spec!r}")
        lab, path = spec.split(":", 1)
        runs.append((lab, Path(path)))
    data = [(lab, load_run(p, args.fold)) for lab, p in runs]

    # ── the same stars in every arm ────────────────────────────────────────
    # Different runs can see different rows (a checkpoint may have been dumped
    # on a different fold size); comparing latent geometry across DIFFERENT star
    # sets would confound the ablation with sample composition.
    common = set(data[0][1]["star_ids"])
    for _, d in data[1:]:
        common &= set(d["star_ids"])
    common = np.array(sorted(common), dtype=np.int64)
    print(f"[cmp] {len(common):,} stars common to all {len(data)} arms "
          f"(fold={args.fold})")
    if args.exclude:
        ex = np.load(args.exclude)
        n0 = len(common)
        common = common[~np.isin(common, ex)]
        print(f"[cmp] --exclude removed {n0 - len(common):,} stars -> {len(common):,}")

    rng = np.random.RandomState(args.seed)
    if args.max_points and len(common) > args.max_points:
        common = np.sort(rng.choice(common, args.max_points, replace=False))
        print(f"[cmp] subsampled to {len(common):,} for UMAP/kNN")

    labels0 = data[0][1]["labels"]
    ref_cols = [labels0.index(c) for c in ["teff", "logg"]]
    col_idx = {c: labels0.index(c) for c in args.colour_by}

    # 🔑 metrics ALWAYS cover teff+logg regardless of --colour-by, so the CSV
    # stays comparable across invocations that only change what's plotted.
    stat_idx = dict(col_idx)
    for c in ("teff", "logg"):
        stat_idx.setdefault(c, labels0.index(c))

    # ── embedding cache ───────────────────────────────────────────────────
    # UMAP is the expensive step (~3 min/arm) and is INDEPENDENT of --colour-by,
    # so re-colouring the same panels should not pay for it twice. Keyed on
    # everything that changes the embedding — arms, fold, UMAP params, and the
    # exact star set — so a stale cache cannot silently plot the wrong run.
    # 🔑 PATHS only, never the display labels — a label is cosmetic and does not
    # change a single coordinate of the embedding, so retitling a panel must not
    # trigger a ~3 min/arm recompute.
    cache_key = "|".join([str(p) for _, p in runs] +
                         [args.fold, str(args.n_neighbors), str(args.min_dist),
                          str(args.seed), str(len(common)),
                          str(int(common[0])), str(int(common[-1]))])
    import hashlib
    cache_f = OUT_DIR / f"umap_smoothness_embeds_{hashlib.md5(cache_key.encode()).hexdigest()[:12]}.npz"
    cached = None
    if cache_f.exists():
        c = np.load(cache_f, allow_pickle=True)
        if str(c["key"]) == cache_key:
            cached = c
            print(f"[cmp] reusing cached UMAP embeddings -> {cache_f.name}")

    rows, embeds, colours = [], [], None
    for i_arm, (lab, d) in enumerate(data):
        order = np.argsort(d["star_ids"])
        pos = order[np.searchsorted(d["star_ids"][order], common)]
        z = d["z"][pos]
        cat = d["cat"][pos]

        # ref space for the Laplacian graph: z-scored (teff, logg), NaN-free.
        ref = cat[:, ref_cols]
        keep = np.isfinite(ref).all(axis=1)
        refs = (ref[keep] - np.nanmean(ref[keep], axis=0)) / np.nanstd(ref[keep], axis=0)
        e, e_shuf = dirichlet_ratio(z[keep], refs, args.k,
                                    np.random.RandomState(args.seed))

        targets = {c: cat[:, i] for c, i in stat_idx.items()}
        stats = latent_knn_stats(z, targets, args.k)
        rows.append({"arm": lab, "n_stars": len(z), "n_ref_ok": int(keep.sum()),
                     "dirichlet_E": e, "dirichlet_E_shuffled": e_shuf,
                     "E_over_shuffled": e / e_shuf, **stats})

        if cached is not None:
            emb = cached[f"emb{i_arm}"]
        else:
            import umap
            emb = umap.UMAP(n_neighbors=args.n_neighbors, min_dist=args.min_dist,
                            random_state=args.seed, verbose=False).fit_transform(z)
        embeds.append((lab, emb))
        if colours is None:
            colours = {c: cat[:, i] for c, i in col_idx.items()}

    if cached is None:
        np.savez_compressed(cache_f, key=cache_key,
                            **{f"emb{i}": e for i, (_, e) in enumerate(embeds)})
        print(f"[cmp] cached UMAP embeddings -> {cache_f.name}")

    tab = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tab.to_csv(OUT_DIR / f"umap_smoothness_ablation{args.out_tag}.csv", index=False)
    print(tab.to_string(index=False))

    ref_row = tab.iloc[0]
    for _, r in tab.iloc[1:].iterrows():
        d = (r["E_over_shuffled"] - ref_row["E_over_shuffled"]) / ref_row["E_over_shuffled"]
        print(f"[cmp] {r['arm']}: E/E_shuf {r['E_over_shuffled']:.4f} vs "
              f"{ref_row['E_over_shuffled']:.4f} ({d*+100:+.1f} % vs the first arm)")

    # ── figure: colour-by rows x arm columns ──────────────────────────────
    nrow, ncol = len(args.colour_by), len(embeds)
    fig, axes = plt.subplots(nrow, ncol,
                             figsize=(args.panel_size * ncol,
                                      args.panel_size * 0.93 * nrow),
                             squeeze=False)
    for j, (lab, emb) in enumerate(embeds):
        for i, c in enumerate(args.colour_by):
            ax = axes[i][j]
            v = colours[c]
            ok = np.isfinite(v)
            lo, hi = np.nanpercentile(v[ok], [2, 98])
            ax.scatter(emb[~ok, 0], emb[~ok, 1], s=args.point_size,
                       color="#e2e5e6",
                       linewidths=0, rasterized=True, zorder=1)
            sc = ax.scatter(emb[ok, 0], emb[ok, 1], s=args.point_size,
                            c=v[ok], cmap=CMAP,
                            vmin=lo, vmax=hi, alpha=0.55, linewidths=0,
                            rasterized=True, zorder=2)
            cb = fig.colorbar(sc, ax=ax, shrink=0.82, pad=0.02)
            cb.set_label(c, fontsize=12)
            cb.set_alpha(1.0)
            cb.outline.set_visible(False)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ("top", "right", "bottom", "left"):
                ax.spines[s].set_visible(False)
            if i == 0:
                # The three metrics are NOT in the panel title by default: they
                # are the quantitative result and belong in the CSV, where each
                # one can be defined. A number in a title has no room for its
                # definition, and E/E_shuf in particular is the loss term itself
                # — printing it on the figure invites reading it as independent
                # evidence. `--metrics-in-title` restores the old annotation.
                title = lab
                if args.metrics_in_title:
                    r = tab.iloc[j]
                    c0 = args.colour_by[0]
                    title = (f"{lab}\n"
                             f"E/E$_{{shuf}}$ {r['E_over_shuffled']:.3f}"
                             f"    kNN R² {c0} {r[f'knn_r2_{c0}']:.3f}"
                             f"    kNN |Δ{c0}| {r[f'knn_disp_{c0}']:.3g}")
                ax.set_title(title, fontsize=13.5, fontweight="bold", pad=10)
            if j == 0:
                ax.set_ylabel(f"coloured by {c}", fontsize=13.5, fontweight="bold")

    fig.suptitle(f"Shared latent with and without $L_{{\\rm{{smooth}}}}$  "
                 f"({len(common):,} {args.fold} stars, same stars in every panel)",
                 fontsize=16, fontweight="bold", y=1.005)
    fig.tight_layout()
    # PNG only by default; --pdf
    # opts back in for a vector copy.
    for ext in (("png", "pdf") if args.pdf else ("png",)):
        fig.savefig(OUT_DIR / f"umap_smoothness_ablation{args.out_tag}.{ext}",
                    dpi=200, bbox_inches="tight")
    plt.close(fig)
    exts = ".png/.pdf/.csv" if args.pdf else ".png/.csv"
    print(f"wrote {OUT_DIR}/umap_smoothness_ablation{args.out_tag}{exts}")


if __name__ == "__main__":
    main()
