"""Grand recovery estimation — direct-spectral phase diagram over ALL modality pairs.

Runs the direct-spectral estimator (CCA spectrum -> Delta_CA, SVD of
A = Sigma_yx Sigma_xx^{-1/2} -> Delta_CP, signal/nuisance split by
piecewise-linear elbow on a CV-ridge R^2 oracle) on the *frozen encoder
caches* of every unordered modality pair, then places each pair on the
(Delta_CA, Delta_CP) plane partitioned into the four recovery regimes:

    Both      Delta_CA > 1 and Delta_CP > 1
    CA only   Delta_CA > 1, Delta_CP <= 1     (contrastive yes, regression no)
    CP only   Delta_CA <= 1, Delta_CP > 1     (regression yes, contrastive no)
    Neither   signal subspace not separable from nuisance by either route

No spiked-covariance parameters are fit — kappa / nu / gamma are never
estimated. Everything comes from the two observed spectra plus the elbow.

Caches, master crossmatch and anchor are read from the alignment config, so
the pairs are scored on exactly the features the model is trained on (e.g.
`galah_abund_full_*` for GALAH, the old 3-label `apogee_full_*` for APOGEE).

Usage::

    python multimodal_alignment/analysis/phase_diagram_all_pairs.py
    python multimodal_alignment/analysis/phase_diagram_all_pairs.py --oracle logg,Age
    python multimodal_alignment/analysis/phase_diagram_all_pairs.py --n-samples 8000 --force
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from util.paths import load_yaml  # noqa: E402
from multimodal_alignment.alignment.phase_diagram import (  # noqa: E402
    estimate_phase_direct,
    regime_from_deltas,
)
from multimodal_alignment.dataset import (  # noqa: E402
    _CACHE_ID_TO_MASTER_COL,
    _ModalityCache,
    _cache_id_col,
    _resolve_catalog_col,
)

DEFAULT_CONFIG = (ROOT / "multimodal_alignment" / "configs"
                  / "alignment_perceiver_min1_recon1pass_cov1_galahabund.yaml")
DEFAULT_OUT = ROOT / "multimodal_alignment" / "plots" / "phase_diagram"

# Display names for the figure.
PRETTY = {
    "apogee": "APOGEE", "galah": "GALAH", "lamost": "LAMOST",
    "gaia": "Gaia XP", "kepler_lc": "Kepler LC", "tess_lc": "TESS LC",
}

SHORT = {
    "apogee": "APO", "galah": "GALAH", "lamost": "LAM",
    "gaia": "Gaia", "kepler_lc": "Kep", "tess_lc": "TESS",
}

REGIME_COLORS = {
    "Both": "#1b5e3f",
    "CA only": "#2c6fbb",
    "CP only": "#c1592f",
    "Neither": "#6b6b6b",
}


# ---------------------------------------------------------------------------
# Cache loading (mirrors MultimodalRecordDataset's bridging exactly)
# ---------------------------------------------------------------------------

def load_caches(cfg: dict, oracles: list[str], extra_labels: str | None = None):
    """Return (caches, catalog_df) using the config's cache_dirs + master.

    ``extra_labels`` is an optional parquet, keyed by the anchor, whose columns
    are left-joined onto the master — the route for oracles the min2 master does
    not carry (it has teff/logg/feh/prot but no age, so ages come from
    ``labeled_datasets/ages_dataset_reliable.parquet``).
    """
    tr = cfg["training"]
    anchor = tr.get("anchor", "gaia_source_id")
    master_path = Path(tr["master_path"])
    cache_dirs = tr["cache_dirs"]

    print(f"[cfg] anchor={anchor}  master={master_path.name}")
    catalog = pd.read_parquet(master_path)
    if catalog.index.name != anchor:
        catalog = catalog.set_index(anchor)
    catalog = catalog[~catalog.index.duplicated(keep="first")]
    print(f"[master] {len(catalog):,} rows")

    if extra_labels:
        ex = pd.read_parquet(extra_labels)
        if ex.index.name != anchor:
            ex = ex.set_index(anchor)
        ex = ex[~ex.index.duplicated(keep="first")]
        want = [c for c in ex.columns if c not in catalog.columns]
        catalog = catalog.join(ex[want], how="left")
        n_new = int(catalog.index.isin(ex.index).sum())
        print(f"[labels] {Path(extra_labels).name}: +{len(want)} cols, "
              f"{n_new:,}/{len(catalog):,} anchors matched")

    missing = [o for o in oracles if _resolve_catalog_col(catalog.columns, o) is None]
    if missing:
        raise SystemExit(f"oracle column(s) not found: {missing}")

    # Bridge maps {master_col: {native_id: anchor_id}} for non-anchor caches.
    id_maps: dict[str, dict] = {}
    for master_col in set(_CACHE_ID_TO_MASTER_COL.values()):
        if master_col == anchor or master_col not in catalog.columns:
            continue
        s = catalog[master_col].dropna()
        s = s[~s.index.duplicated()]
        seen: dict = {}
        for nat, aid in zip(s.to_numpy().tolist(), s.index.to_numpy().tolist()):
            seen.setdefault(nat, aid)
        id_maps[master_col] = seen

    caches: dict[str, _ModalityCache] = {}
    for mod, cdir in cache_dirs.items():
        cdir = Path(cdir)
        id_col = _cache_id_col(cdir)
        if id_col is None:
            raise SystemExit(f"{mod}: unreadable ids.parquet at {cdir}")
        master_col = _CACHE_ID_TO_MASTER_COL[id_col]
        id_to_anchor = None if master_col == anchor else id_maps.get(master_col)
        if master_col != anchor and id_to_anchor is None:
            raise SystemExit(f"{mod}: no {id_col}->{anchor} bridge in master")
        cache = _ModalityCache(cdir, id_col, id_to_anchor=id_to_anchor)
        caches[mod] = cache
        print(f"[cache] {mod:9s} {cdir.name:42s} "
              f"{len(cache._anchor_to_idx):>7,} anchors  dim={cache.dim}")
    return caches, catalog, anchor


def stack_features(cache: _ModalityCache, anchors: np.ndarray) -> np.ndarray:
    idx = np.array([cache._anchor_to_idx[int(a)] for a in anchors])
    feats = np.asarray(cache.features)  # materialise once; mmap fancy-index is slow
    return feats[idx].astype(np.float64)


# ---------------------------------------------------------------------------
# Estimation
# ---------------------------------------------------------------------------

def run_pair(mod_a, mod_b, caches, oracle_vals, anchors_all, args, out_dir):
    """Estimate one pair over ``args.n_repeats`` independent subsamples.

    A single draw is NOT decisive: Delta_CA sits within a percent of 1 for most
    pairs and the elbow's signal/nuisance cut can move by a component between
    draws, which swings Delta_CP hard. So every pair is estimated R times on
    disjointly-seeded subsamples and reported as a median + 16-84 percentile
    band, with the regime decided by majority vote and its vote share recorded.
    """
    a_ids = caches[mod_a].anchor_ids
    b_ids = caches[mod_b].anchor_ids
    common = np.array(sorted(a_ids & b_ids), dtype=np.int64)
    pos = pd.Index(anchors_all).get_indexer(common)
    keep = pos >= 0
    common, pos = common[keep], pos[keep]
    y_all = oracle_vals[pos]
    finite = np.isfinite(y_all)
    common, y_all = common[finite], y_all[finite]
    n_overlap = len(common)

    sig_src = ("v4|"  # v4 = r_hat / k counts, class derived from the medians
               f"{caches[mod_a].cache_dir.name}|{caches[mod_b].cache_dir.name}|"
               f"{args.oracle_current}|{args.n_samples}|{args.seed}|"
               f"{args.n_repeats}|{args.n_components}|{args.pca_prereduce}")
    sig = hashlib.md5(sig_src.encode()).hexdigest()[:12]
    res_path = out_dir / f"{mod_a}_x_{mod_b}__{args.oracle_current}_result.json"
    if res_path.exists() and not args.force:
        prev = json.loads(res_path.read_text())
        if prev.get("signature") == sig:
            print(f"  [skip] {mod_a} x {mod_b}: cached "
                  f"({prev['regime']} {prev.get('regime_votes', '')})")
            return prev

    if n_overlap < args.min_n:
        rec = {"pair_label": f"{mod_a} x {mod_b}", "mod_a": mod_a, "mod_b": mod_b,
               "n_overlap": n_overlap, "n_matched": 0, "regime": "skipped",
               "status": f"insufficient_overlap ({n_overlap} < {args.min_n})",
               "signature": sig}
        res_path.write_text(json.dumps(rec, indent=2))
        print(f"  [skip] {mod_a} x {mod_b}: {rec['status']}")
        return rec

    ca, cp, cp_ab, cp_ba, regimes, n_sig = [], [], [], [], [], []
    # r_hat / k per repeat: CCA, and CP in each direction. "sel" tracks the
    # direction that won Delta_CP on that draw, so the pair-level r_hat matches
    # the pair-level Delta_CP.
    rec_ca, rec_ab, rec_ba, rec_sel = [], [], [], []
    for r in range(args.n_repeats):
        seed_r = args.seed + 1000 * r
        rng = np.random.RandomState(seed_r)
        if n_overlap > args.n_samples:
            sel = np.sort(rng.choice(n_overlap, args.n_samples, replace=False))
        else:
            sel = np.arange(n_overlap)
        ids, y = common[sel], y_all[sel]
        est = estimate_phase_direct(
            stack_features(caches[mod_a], ids),
            stack_features(caches[mod_b], ids),
            y[:, None], name_a=mod_a, name_b=mod_b,
            n_components=args.n_components,
            pca_prereduce=args.pca_prereduce,
            seed=seed_r,
        )
        ca.append(est.delta_ca)
        cp.append(max(est.delta_cp_x_to_y, est.delta_cp_y_to_x))
        cp_ab.append(est.delta_cp_x_to_y)
        cp_ba.append(est.delta_cp_y_to_x)
        regimes.append(est.regime)
        n_sig.append(est.n_signal_cca)
        rec_ca.append((est.r_hat_ca, est.k_ca, est.recovery_class_ca))
        ab = (est.r_hat_cp_x_to_y, est.k_cp_x_to_y, est.recovery_class_cp_x_to_y)
        ba = (est.r_hat_cp_y_to_x, est.k_cp_y_to_x, est.recovery_class_cp_y_to_x)
        rec_ab.append(ab)
        rec_ba.append(ba)
        rec_sel.append(ab if est.delta_cp_x_to_y >= est.delta_cp_y_to_x else ba)

    ca, cp = np.array(ca, dtype=float), np.array(cp, dtype=float)
    cp_ab, cp_ba = np.array(cp_ab, dtype=float), np.array(cp_ba, dtype=float)
    votes = pd.Series(regimes).value_counts()
    regime = votes.index[0]
    q = lambda v, p: float(np.percentile(v[np.isfinite(v)], p)) if np.isfinite(v).any() else float("inf")

    # Per-direction stats. Delta_CP is directional (source -> target); Delta_CA
    # is symmetric, so both directions share the same x on the plane.
    def rec_stats(prefix, triples, deltas):
        """Representative (r_hat, k) over repeats + its recovery class.

        Taken from the single repeat whose Delta is closest to the reported
        median Delta -- i.e. the draw that defines the point plotted on the
        phase plane -- rather than from marginal medians of r_hat and k.

        Marginal medians can report a (r_hat, k) no draw actually produced:
        for lamost x tess_lc under age, median r_hat = median k = 4 (reading
        as full recovery) while only 3/7 draws were full and the median
        Delta_CP was 0.72. Sourcing everything from one draw keeps
        r_hat == k <=> Delta > 1 exact and keeps this figure consistent with
        the phase plane.

        Instability is carried by the 16-84 band on r_hat and by the class
        vote share, not hidden by the point estimate.
        """
        rh = np.array([t[0] for t in triples], dtype=float)
        kk = np.array([t[1] for t in triples], dtype=float)
        dv = np.asarray(deltas, dtype=float)
        ok = np.isfinite(dv)
        if ok.any():
            mid = int(np.arange(len(dv))[ok][
                np.argmin(np.abs(dv[ok] - np.median(dv[ok])))])
        else:  # every draw hit Delta = inf: fall back to the r_hat medoid
            mid = sorted(range(len(rh)), key=lambda i: (rh[i], kk[i]))[len(rh) // 2]
        med_r, med_k, headline = float(rh[mid]), float(kk[mid]), triples[mid][2]
        per_repeat = pd.Series([t[2] for t in triples])
        cv = per_repeat.value_counts()
        agreement = float((per_repeat == headline).mean())
        frac = rh / np.maximum(kk, 1)
        return {
            f"r_hat_{prefix}": med_r,
            f"r_hat_{prefix}_lo": float(np.percentile(rh, 16)),
            f"r_hat_{prefix}_hi": float(np.percentile(rh, 84)),
            f"k_{prefix}": med_k,
            f"k_{prefix}_lo": float(np.percentile(kk, 16)),
            f"k_{prefix}_hi": float(np.percentile(kk, 84)),
            f"recovered_frac_{prefix}": float(np.median(frac)),
            f"recovery_class_{prefix}": headline,
            f"recovery_agreement_{prefix}": agreement,
            f"recovery_votes_{prefix}": cv.to_dict(),
            f"r_hat_{prefix}_all": [int(t[0]) for t in triples],
            f"k_{prefix}_all": [int(t[1]) for t in triples],
        }

    rec_summary = {}
    for prefix, triples, deltas in (("ca", rec_ca, ca), ("cp_ab", rec_ab, cp_ab),
                                    ("cp_ba", rec_ba, cp_ba), ("cp", rec_sel, cp)):
        rec_summary.update(rec_stats(prefix, triples, deltas))

    dir_stats = {}
    for tag, vals in (("ab", cp_ab), ("ba", cp_ba)):
        dv = pd.Series([regime_from_deltas(c, v) for c, v in zip(ca, vals)]).value_counts()
        dir_stats[f"delta_cp_{tag}"] = q(vals, 50)
        dir_stats[f"delta_cp_{tag}_lo"] = q(vals, 16)
        dir_stats[f"delta_cp_{tag}_hi"] = q(vals, 84)
        dir_stats[f"regime_{tag}"] = dv.index[0]
        dir_stats[f"agreement_{tag}"] = float(dv.iloc[0] / args.n_repeats)

    rec = {
        "pair_label": f"{mod_a} x {mod_b}", "mod_a": mod_a, "mod_b": mod_b,
        "oracle": args.oracle_current,
        "n_overlap": n_overlap, "n_matched": int(min(n_overlap, args.n_samples)),
        "n_repeats": args.n_repeats,
        "delta_ca": q(ca, 50), "delta_ca_lo": q(ca, 16), "delta_ca_hi": q(ca, 84),
        "delta_cp": q(cp, 50), "delta_cp_lo": q(cp, 16), "delta_cp_hi": q(cp, 84),
        **dir_stats,
        **rec_summary,
        "regime": regime,
        "regime_agreement": float(votes.iloc[0] / args.n_repeats),
        "regime_votes": votes.to_dict(),
        "frac_ca_gt1": float((ca > 1).mean()), "frac_cp_gt1": float((cp > 1).mean()),
        "delta_ca_all": [float(v) for v in ca], "delta_cp_all": [float(v) for v in cp],
        "n_signal_cca_median": float(np.median(n_sig)),
        "selected_direction": mod_a if dir_stats["delta_cp_ab"] >= dir_stats["delta_cp_ba"] else mod_b,
        "cache_a": caches[mod_a].cache_dir.name,
        "cache_b": caches[mod_b].cache_dir.name,
        "dim_a": int(caches[mod_a].dim), "dim_b": int(caches[mod_b].dim),
        "n_components": args.n_components, "pca_prereduce": args.pca_prereduce,
        "n_samples": args.n_samples, "seed": args.seed,
        "signature": sig, "status": "ok",
    }
    res_path.write_text(json.dumps(rec, indent=2))
    print(f"  {mod_a} x {mod_b}: N={rec['n_matched']} (overlap {n_overlap:,})  "
          f"D_CA={rec['delta_ca']:.3f} [{rec['delta_ca_lo']:.3f},{rec['delta_ca_hi']:.3f}]  "
          f"D_CP={rec['delta_cp']:.3f} [{rec['delta_cp_lo']:.3f},{rec['delta_cp_hi']:.3f}]  "
          f"r_CA={rec['r_hat_ca']:.0f}/{rec['k_ca']:.0f} ({rec['recovery_class_ca']})  "
          f"r_CP={rec['r_hat_cp']:.0f}/{rec['k_cp']:.0f} ({rec['recovery_class_cp']})  "
          f"-> {regime} ({votes.iloc[0]}/{args.n_repeats})")
    return rec


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def _place_labels(ax, pts, texts, colors, fontsize=9.5, ring_scale=1.0,
                  weight="bold"):
    """Greedy leader-line label placement in axes (log) coordinates.

    `pts` are (log10 x, log10 y). Each label tries a ring of candidate offsets
    and keeps the first that collides with neither an already-placed label nor
    any data point.

    ``ring_scale`` (>1) pushes every candidate offset further from its point --
    needed whenever the markers or the label text grow, or labels end up sitting
    on top of their own dot. It used to be accepted and then silently ignored,
    so the caller had no way to make room.
    """
    (x0, x1), (y0, y1) = np.log10(ax.get_xlim()), np.log10(ax.get_ylim())
    sx, sy = x1 - x0, y1 - y0
    # Candidate offsets in axes-fraction units. A dense radius x angle sweep,
    # not a hand-written shortlist: with 14 long labels and several nearly
    # coincident points, a sparse ring runs out of slots and labels get dropped.
    # Ordered by (radius, verticality) so a label sits as close to its own dot
    # as it can and prefers a short horizontal leader over a long diagonal one.
    cands: list[tuple[float, float, float]] = []
    for rad in (0.034, 0.050, 0.068, 0.090, 0.115, 0.145, 0.180, 0.220,
                0.265, 0.315, 0.370, 0.430):
        for ang in range(0, 360, 12):
            t = np.radians(ang)
            dx, dy = rad * np.cos(t) * ring_scale, rad * np.sin(t) * ring_scale
            # cost: prefer near, then prefer sideways placement
            cands.append((rad + 0.045 * abs(np.sin(t)), dx, dy))
    cands.sort(key=lambda c: c[0])
    ring = [(dx, dy) for _, dx, dy in cands]
    placed: list[tuple[float, float, float, float]] = []
    # Keep-out box around each dot, scaled with the ring so bigger markers push
    # labels further out instead of being overdrawn by them.
    pad = 0.012 * ring_scale
    pt_boxes = [(px - pad * sx, py - pad * sy,
                 px + pad * sx, py + pad * sy) for px, py in pts]

    def overlaps(box, others):
        ax0, ay0, ax1, ay1 = box
        return any(not (ax1 < bx0 or ax0 > bx1 or ay1 < by0 or ay0 > by1)
                   for bx0, by0, bx1, by1 in others)

    def draw(i, lx, ly, ha):
        ax.annotate(
            texts[i], xy=(10 ** pts[i][0], 10 ** pts[i][1]),
            xytext=(10 ** lx, 10 ** ly), fontsize=fontsize, fontweight=weight,
            color="0.12", ha=ha, va="center", zorder=7,
            arrowprops=dict(arrowstyle="-", color=colors[i], lw=0.8,
                            alpha=0.75, shrinkA=0, shrinkB=4),
        )

    # Bold glyphs are ~7% wider than regular at the same point size; without
    # this the collision boxes under-estimate and labels overlap.
    wfac = 1.07 if weight == "bold" else 1.0
    unplaced: list[str] = []
    # Place the most hemmed-in points FIRST -- they have the fewest usable
    # slots, so letting an isolated point grab a spot early is what strands
    # them. (Plain top-down ordering was why the Delta~1 cluster lost labels.)
    P = np.asarray(pts, dtype=float)
    nrm = np.column_stack([P[:, 0] / sx, P[:, 1] / sy])
    dist = np.linalg.norm(nrm[:, None, :] - nrm[None, :, :], axis=-1)
    crowd = (dist < 0.16).sum(axis=1)                      # neighbours incl. self
    order = np.lexsort((-P[:, 1], -crowd))                 # crowded, then top-down
    for i in order:
        px, py = pts[i]
        # text width, data units
        w = (0.0088 * wfac * fontsize / 9.5 * len(texts[i]) + 0.012) * sx
        h = 0.030 * sy * fontsize / 9.5
        for dx, dy in ring:
            lx, ly = px + dx * sx, py + dy * sy
            ha = "left" if dx >= 0 else "right"
            bx0 = lx if ha == "left" else lx - w
            box = (bx0, ly - h / 2, bx0 + w, ly + h / 2)
            if box[0] < x0 or box[2] > x1 or box[1] < y0 or box[3] > y1:
                continue
            if overlaps(box, placed) or overlaps(box, pt_boxes):
                continue
            placed.append(box)
            draw(i, lx, ly, ha)
            break
        else:
            # No candidate fit. The label is dropped -- which is how a pair can
            # vanish from the figure entirely. That has always happened here;
            # it just used to happen SILENTLY. Forcing the label in instead
            # produces unreadable pile-ups in the Delta~1 cluster, so the drop
            # stays, but it is now reported.
            unplaced.append(texts[i])

    if unplaced:
        print(f"[labels] {len(unplaced)} label(s) had no clear slot and were "
              f"DROPPED from the panel:")
        for t in unplaced:
            print(f"[labels]   - {t}")


def _draw_phase_panel(ax, df: pd.DataFrame, fs_label: float = 9.5,
                      fs_corner: float = 15.0, marker_size: float = 150,
                      ring_scale: float = 1.0,
                      pad_frac: float = 0.18) -> pd.DataFrame:
    """Draw one Delta_CA-Delta_CP plane onto ``ax``. Returns the plotted rows.

    Shared by the single-oracle figure and the two-panel combined figure so
    the quadrants, clipping and label placement can never drift apart.
    """
    d = df[df.status == "ok"].copy()
    BIG = 1e3
    for c in ("delta_ca", "delta_ca_lo", "delta_ca_hi",
              "delta_cp", "delta_cp_lo", "delta_cp_hi"):
        d[c] = d[c].replace([np.inf], BIG).clip(1e-3, BIG)
    d["x"], d["y"] = d.delta_ca, d.delta_cp

    # Axis window: tight around the medians + their bands, always showing the
    # Delta = 1 crosshair with breathing room on both sides.
    lx, ly = np.log10(d.x), np.log10(d.y)

    # `pad_frac` buys whitespace at the edges for the leader labels: the points
    # occupy less of the frame, so the greedy placer has somewhere to put them.
    # Raise it whenever the label text grows.
    def window(lo_v, hi_v):
        lo, hi = float(np.log10(lo_v).min()), float(np.log10(hi_v).max())
        pad = max(pad_frac * (hi - lo), 0.10)
        lo, hi = lo - pad, hi + pad
        return min(lo, -0.14), max(hi, 0.14)

    xlo, xhi = window(d.delta_ca_lo, d.delta_ca_hi)
    ylo, yhi = window(d.delta_cp_lo, d.delta_cp_hi)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(10 ** xlo, 10 ** xhi); ax.set_ylim(10 ** ylo, 10 ** yhi)

    XL, XH, YL, YH = 10 ** xlo, 10 ** xhi, 10 ** ylo, 10 ** yhi
    ax.fill_between([XL, 1], YL, 1, color=REGIME_COLORS["Neither"], alpha=0.09, lw=0)
    ax.fill_between([1, XH], YL, 1, color=REGIME_COLORS["CA only"], alpha=0.12, lw=0)
    ax.fill_between([XL, 1], 1, YH, color=REGIME_COLORS["CP only"], alpha=0.12, lw=0)
    ax.fill_between([1, XH], 1, YH, color=REGIME_COLORS["Both"], alpha=0.14, lw=0)
    ax.axvline(1, color="0.25", lw=1.4, ls="--", zorder=2)
    ax.axhline(1, color="0.25", lw=1.4, ls="--", zorder=2)

    e = 0.018
    for (fx, fy), txt, ha, va in [
        ((e, e), "Neither", "left", "bottom"),
        ((1 - e, e), "CA only", "right", "bottom"),
        ((e, 1 - e), "CP only", "left", "top"),
        ((1 - e, 1 - e), "Both", "right", "top"),
    ]:
        ax.text(fx, fy, txt, transform=ax.transAxes, color=REGIME_COLORS[txt],
                fontsize=fs_corner, fontweight="bold", ha=ha, va=va,
                alpha=0.5, zorder=1)

    for _, r in d.iterrows():
        col = REGIME_COLORS[r.regime]
        ax.plot([r.delta_ca_lo, r.delta_ca_hi], [r.y, r.y],
                color=col, lw=1.5, alpha=0.45, solid_capstyle="butt", zorder=3)
        ax.plot([r.x, r.x], [r.delta_cp_lo, r.delta_cp_hi],
                color=col, lw=1.5, alpha=0.45, solid_capstyle="butt", zorder=3)
        # Unanimous pairs are filled; split votes are drawn hollow.
        unanimous = r.regime_agreement >= 0.999
        ax.scatter(r.x, r.y, s=marker_size, zorder=5, linewidth=1.6,
                   color=col if unanimous else "white",
                   edgecolor="white" if unanimous else col)

    _place_labels(
        ax,
        pts=list(zip(lx.to_numpy(), ly.to_numpy())),
        texts=[f"{PRETTY.get(a, a)}$\\times${PRETTY.get(b, b)}"
               + ("" if g >= 0.999 else f"  ({g:.0%})")
               for a, b, g in zip(d.mod_a, d.mod_b, d.regime_agreement)],
        colors=[REGIME_COLORS[g] for g in d.regime],
        fontsize=fs_label, ring_scale=ring_scale,
    )
    return d


def make_combined_figure(dfs: dict, out_path: Path, n_samples: int):
    """Two panels -- logg and Age -- sharing one legend.

    Axes are independent: the two oracles span very different Delta ranges
    (age Delta_CP reaches 0.07, logg reaches 4.5), and forcing a common window
    would squash both. The Delta = 1 crosshair is the common reference.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _pubstyle import set_pub_style
    set_pub_style()

    # Plain text, not mathtext: "$\log g$" renders italic serif and would not
    # match the bold "Age" beside it.
    panels = [("logg", "logg"), ("log_age_consensus", "Age")]
    fig, axes = plt.subplots(1, 2, figsize=(21.0, 9.6))

    drawn = {}
    for ax, (oracle, title) in zip(axes, panels):
        drawn[oracle] = _draw_phase_panel(
            ax, dfs[oracle], fs_label=15.0, fs_corner=24.0, marker_size=470,
            ring_scale=1.12)
        ax.set_title(title, fontsize=31, fontweight="bold", pad=14)
        ax.set_xlabel(r"$\Delta_{\mathrm{CA}}$   (contrastive alignment)",
                      fontsize=24, labelpad=10)
        ax.tick_params(labelsize=18)
    axes[0].set_ylabel(r"$\Delta_{\mathrm{CP}}$   (cross-modal prediction)",
                       fontsize=24, labelpad=10)

    fig.suptitle("Astrophysics modalities phase diagram", fontsize=37,
                 fontweight="bold", y=0.99)

    # One legend for both panels: every regime key is shown whether or not a
    # given panel happens to occupy it, so the two panels stay comparable.
    handles = [Line2D([], [], marker="o", ls="", color=REGIME_COLORS[k],
                      markeredgecolor="white", markersize=21, label=k)
               for k in ("Both", "CP only", "CA only", "Neither")]
    handles.append(Line2D([], [], marker="o", ls="", color="white",
                          markeredgecolor="0.35", markeredgewidth=1.8,
                          markersize=21, label="split vote (see %)"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.005),
               ncol=len(handles), fontsize=20, frameon=False,
               handletextpad=0.4, columnspacing=2.4)

    n_skip = int(sum((df.status != "ok").sum() for df in dfs.values()))
    n_rep = int(drawn["logg"].n_repeats.iloc[0])
    foot = (r"direct-spectral estimator: CCA spectrum $\to\Delta_{CA}$, "
            r"SVD-A $\to\Delta_{CP}$, elbow signal/nuisance split | "
            f"median of {n_rep} independent subsamples of n $\\leq$ "
            f"{n_samples:,} stars; bars = 16-84 pct")
    if n_skip:
        foot += f" | {n_skip // len(dfs)} pair skipped per panel: no overlap"
    fig.text(0.5, -0.045, foot, ha="center", fontsize=14.5, color="0.35")

    fig.tight_layout(rect=(0, 0.045, 1, 0.965))
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")  # the paper includes the PDF
    print(f"[fig] {out_path}")
    plt.close(fig)


def make_figure(df: pd.DataFrame, oracle: str, out_path: Path, n_samples: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _pubstyle import set_pub_style
    set_pub_style()

    fig, ax = plt.subplots(figsize=(8.6, 7.2))
    d = _draw_phase_panel(ax, df)

    ax.set_xlabel(r"$\Delta_{\mathrm{CA}}$   (contrastive alignment)")
    ax.set_ylabel(r"$\Delta_{\mathrm{CP}}$   (cross-modal prediction)")
    ax.set_title("Recovery regimes of the frozen modality encoders "
                 f"(oracle: {oracle})", fontsize=13)

    handles = [Line2D([], [], marker="o", ls="", color=REGIME_COLORS[k],
                      markeredgecolor="white", markersize=10, label=k)
               for k in ("Both", "CP only", "CA only", "Neither")
               if (d.regime == k).any()]
    if (d.regime_agreement < 0.999).any():
        handles.append(Line2D([], [], marker="o", ls="", color="white",
                              markeredgecolor="0.35", markeredgewidth=1.6,
                              markersize=10, label="split vote (see %)"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.10),
              ncol=len(handles), fontsize=10, frameon=False,
              handletextpad=0.3, columnspacing=1.6)

    n_skip = int((df.status != "ok").sum())
    n_rep = int(d.n_repeats.iloc[0])
    foot = (r"direct-spectral estimator: CCA spectrum $\to\Delta_{CA}$, "
            r"SVD-A $\to\Delta_{CP}$, elbow signal/nuisance split | "
            f"median of {n_rep} independent subsamples of n $\\leq$ {n_samples:,} "
            f"stars; bars = 16-84 pct")
    if n_skip:
        foot += f" | {n_skip} pair skipped: no overlap"
    fig.text(0.5, -0.035, foot, ha="center", fontsize=8, color="0.35")

    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    print(f"[fig] {out_path}")
    plt.close(fig)


def make_directional_figure(df: pd.DataFrame, oracle: str, out_path: Path,
                            n_samples: int):
    """Both CP directions per pair: 2 points per pair sharing the same x.

    Delta_CA is symmetric, so the two source directions of a pair sit in one
    vertical column; the connector shows how much the regime depends on which
    modality does the predicting.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _pubstyle import set_pub_style
    set_pub_style()

    d = df[df.status == "ok"].copy()
    BIG = 1e3
    rows = []
    for _, r in d.iterrows():
        for tag, src, tgt in (("ab", r.mod_a, r.mod_b), ("ba", r.mod_b, r.mod_a)):
            rows.append(dict(
                x=min(max(r.delta_ca, 1e-3), BIG),
                y=min(max(r[f"delta_cp_{tag}"], 1e-3), BIG),
                lo=min(max(r[f"delta_cp_{tag}_lo"], 1e-3), BIG),
                hi=min(max(r[f"delta_cp_{tag}_hi"], 1e-3), BIG),
                regime=r[f"regime_{tag}"], agree=r[f"agreement_{tag}"],
                src=src, tgt=tgt, pair=(r.mod_a, r.mod_b)))
    p = pd.DataFrame(rows)

    def window(lo_v, hi_v):
        lo, hi = float(np.log10(lo_v).min()), float(np.log10(hi_v).max())
        pad = max(0.16 * (hi - lo), 0.10)
        return min(lo - pad, -0.14), max(hi + pad, 0.14)
    xlo, xhi = window(d.delta_ca, d.delta_ca)
    ylo, yhi = window(p.lo, p.hi)

    fig, ax = plt.subplots(figsize=(10.0, 8.0))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(10 ** xlo, 10 ** xhi); ax.set_ylim(10 ** ylo, 10 ** yhi)
    XL, XH, YL, YH = 10 ** xlo, 10 ** xhi, 10 ** ylo, 10 ** yhi
    ax.fill_between([XL, 1], YL, 1, color=REGIME_COLORS["Neither"], alpha=0.09, lw=0)
    ax.fill_between([1, XH], YL, 1, color=REGIME_COLORS["CA only"], alpha=0.12, lw=0)
    ax.fill_between([XL, 1], 1, YH, color=REGIME_COLORS["CP only"], alpha=0.12, lw=0)
    ax.fill_between([1, XH], 1, YH, color=REGIME_COLORS["Both"], alpha=0.14, lw=0)
    ax.axvline(1, color="0.25", lw=1.4, ls="--", zorder=2)
    ax.axhline(1, color="0.25", lw=1.4, ls="--", zorder=2)

    e = 0.018
    for (fx, fy), txt, ha, va in [((e, e), "Neither", "left", "bottom"),
                                  ((1 - e, e), "CA only", "right", "bottom"),
                                  ((e, 1 - e), "CP only", "left", "top"),
                                  ((1 - e, 1 - e), "Both", "right", "top")]:
        ax.text(fx, fy, txt, transform=ax.transAxes, color=REGIME_COLORS[txt],
                fontsize=15, fontweight="bold", ha=ha, va=va, alpha=0.5, zorder=1)

    # Connector between the two directions of each pair.
    for _, g in p.groupby("pair"):
        if len(g) == 2:
            ax.plot(g.x.to_numpy(), g.y.to_numpy(), color="0.45", lw=0.9,
                    alpha=0.55, zorder=3)
    for _, r in p.iterrows():
        col = REGIME_COLORS[r.regime]
        ax.plot([r.x, r.x], [r.lo, r.hi], color=col, lw=1.3, alpha=0.4, zorder=3)
        unanimous = r.agree >= 0.999
        ax.scatter(r.x, r.y, s=120, zorder=5, linewidth=1.5,
                   color=col if unanimous else "white",
                   edgecolor="white" if unanimous else col)

    _place_labels(
        ax,
        pts=list(zip(np.log10(p.x.to_numpy()), np.log10(p.y.to_numpy()))),
        texts=[f"{SHORT.get(s, s)}$\\rightarrow${SHORT.get(t, t)}"
               + ("" if a >= 0.999 else f" ({a:.0%})")
               for s, t, a in zip(p.src, p.tgt, p.agree)],
        colors=[REGIME_COLORS[g] for g in p.regime],
        fontsize=8.5,
    )

    ax.set_xlabel(r"$\Delta_{\mathrm{CA}}$   (contrastive alignment, symmetric)")
    ax.set_ylabel(r"$\Delta_{\mathrm{CP}}$   (cross-modal prediction, source $\rightarrow$ target)")
    ax.set_title("Recovery regimes per prediction direction "
                 f"(oracle: {oracle})", fontsize=13)

    handles = [Line2D([], [], marker="o", ls="", color=REGIME_COLORS[k],
                      markeredgecolor="white", markersize=10, label=k)
               for k in ("Both", "CP only", "CA only", "Neither")
               if (p.regime == k).any()]
    handles.append(Line2D([], [], marker="o", ls="", color="white",
                          markeredgecolor="0.35", markeredgewidth=1.5,
                          markersize=10, label="split vote (see %)"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.09),
              ncol=len(handles), fontsize=10, frameon=False,
              handletextpad=0.3, columnspacing=1.6)

    n_rep = int(d.n_repeats.iloc[0])
    fig.text(0.5, -0.032,
             f"{len(p)} directions from {len(d)} pairs; the two directions of a "
             f"pair share one $\\Delta_{{CA}}$ (grey connector) | "
             f"median of {n_rep} subsamples of n $\\leq$ {n_samples:,} stars; "
             f"bars = 16-84 pct",
             ha="center", fontsize=8, color="0.35")

    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    print(f"[fig] {out_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------

RECOVERY_COLORS = {"full": "#1b5e3f", "partial": "#c1592f", "none": "#6b6b6b"}
RECOVERY_LABEL = {"full": r"$\hat r = k$", "partial": r"$0 < \hat r < k$",
                  "none": r"$\hat r = 0$"}


def _draw_recovery_panel(ax, d: pd.DataFrame, which: str, fs_note: float = 8.5,
                         bar_h: float = 0.62):
    """Draw one r_hat-of-k bar panel. ``d`` must already be in row order."""
    rh, kk = f"r_hat_{which}", f"k_{which}"
    cls, agr = f"recovery_class_{which}", f"recovery_agreement_{which}"
    y = np.arange(len(d))
    col = [RECOVERY_COLORS[c] for c in d[cls]]
    # The k bar is outlined in the class colour, not just filled: an r_hat = 0
    # row has a zero-length fill, so the outline is the only thing that shows
    # the class at all.
    ax.barh(y, d[kk], color="0.90", height=bar_h, zorder=1,
            edgecolor=col, linewidth=1.5)
    ax.barh(y, d[rh], color=col, height=bar_h, zorder=2)
    ax.hlines(y, d[f"{rh}_lo"], d[f"{rh}_hi"], color="0.25", lw=1.3,
              alpha=0.7, zorder=3)
    for i, (_, r) in enumerate(d.iterrows()):
        note = "" if r[agr] >= 0.999 else f"  ({r[agr]:.0%})"
        ax.text(max(r[kk], r[f"{rh}_hi"]) * 1.02 + 0.3, i,
                f"{r[rh]:.0f}/{r[kk]:.0f}{note}", va="center",
                fontsize=fs_note, color="0.3")
    ax.set_yticks(y)
    ax.set_ylim(-0.7, len(d) - 0.3)
    ax.grid(axis="x", alpha=0.25, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)


def make_combined_recovery_figure(dfs: dict, out_path: Path, n_samples: int):
    """2x2 r_hat figure: columns = oracle (logg | Age), rows = CA | CP side.

    The pair order and the x window are shared by all four panels so a row can
    be read straight across -- that is the whole point of putting them in one
    figure. This is the interior of ``phase_regimes_combined.png``: a bar that
    fills completely is exactly a point in that figure's Delta > 1 half-plane.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _pubstyle import set_pub_style
    set_pub_style()

    panels = [("logg", "logg"), ("log_age_consensus", "Age")]
    ok = {o: dfs[o][dfs[o].status == "ok"].copy() for o, _ in panels}

    # One row order for all four panels: least recovered at the bottom.
    key = None
    for o in ok:
        f = sum(ok[o][f"r_hat_{w}"] / ok[o][f"k_{w}"].replace(0, np.nan)
                for w in ("ca", "cp"))
        f.index = pd.MultiIndex.from_arrays([ok[o].mod_a, ok[o].mod_b])
        key = f if key is None else key.add(f, fill_value=0.0)
    order = key.sort_values(ascending=True).index
    for o in ok:
        ok[o] = (ok[o].set_index(["mod_a", "mod_b"]).reindex(order)
                 .reset_index())

    # x is shared within a row (so a row reads straight across the two oracles)
    # but not between rows -- the CA side reaches k = 8 and the CP side k = 5,
    # and a common window would leave the CP row mostly empty.
    x_hi = {w: max(float(max(d[f"k_{w}"].max(), d[f"r_hat_{w}_hi"].max()))
                   for d in ok.values()) * 1.28 + 1.1 for w in ("ca", "cp")}

    fig, axes = plt.subplots(2, 2, figsize=(19.0, 12.4), sharex="row")
    rows = [("ca", "CA side   (CCA spectrum)"),
            ("cp", "CP side   (SVD-A, best direction)")]
    for i, (which, row_label) in enumerate(rows):
        for j, (oracle, col_title) in enumerate(panels):
            ax = axes[i, j]
            _draw_recovery_panel(ax, ok[oracle], which, fs_note=11.5)
            ax.set_xlim(0, x_hi[which])
            ax.tick_params(axis="x", labelbottom=True)
            if j == 0:
                ax.set_yticklabels(
                    [f"{PRETTY.get(a, a)}$\\times${PRETTY.get(b, b)}"
                     for a, b in zip(ok[oracle].mod_a, ok[oracle].mod_b)],
                    fontsize=13.5)
            else:
                ax.set_yticklabels([])
            if i == 0:
                ax.set_title(col_title, fontsize=25, fontweight="bold", pad=14)
            # Each row carries its own x label: the two rows are on different
            # scales, so an unlabelled top row would invite a false comparison.
            ax.set_xlabel(r"components   ($\hat r$ recovered  of  $k$ signal)",
                          fontsize=17, labelpad=8)
            ax.tick_params(axis="x", labelsize=15)
        axes[i, 1].text(1.015, 0.5, row_label, transform=axes[i, 1].transAxes,
                        rotation=-90, va="center", ha="left", fontsize=17,
                        fontweight="bold", color="0.25")

    fig.suptitle("Astrophysics modalities: recovered signal components",
                 fontsize=30, fontweight="bold", y=0.985)

    # "none" is shown as an open square because that is how it appears in the
    # panels -- a zero-length fill leaves only the class-coloured outline.
    handles = [Line2D([], [], marker="s", ls="", markersize=16,
                      markerfacecolor=("0.90" if k == "none"
                                       else RECOVERY_COLORS[k]),
                      markeredgecolor=RECOVERY_COLORS[k], markeredgewidth=1.5,
                      label=RECOVERY_LABEL[k])
               for k in ("full", "partial", "none")]
    handles.append(Line2D([], [], marker="s", ls="", markersize=16,
                          markerfacecolor="0.90", markeredgecolor="0.75",
                          label=r"$k$ (elbow signal count)"))
    fig.legend(handles=handles, loc="lower center",
               bbox_to_anchor=(0.5, -0.005), ncol=len(handles), fontsize=17,
               frameon=False, handletextpad=0.4, columnspacing=2.4)

    n_rep = int(ok["logg"].n_repeats.iloc[0])
    fig.text(0.5, -0.038,
             f"{n_rep} independent subsamples of n $\\leq$ {n_samples:,} stars; "
             r"$\hat r/k$ from the draw at the median $\Delta$ (so $\hat r=k$ "
             r"$\Leftrightarrow\Delta>1$); bars = 16-84 pct on $\hat r$; "
             "% = class vote share when repeats disagree",
             ha="center", fontsize=12.5, color="0.35")

    fig.tight_layout(rect=(0, 0.04, 1, 0.955))
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    print(f"[fig] {out_path}")
    plt.close(fig)


def make_recovery_figure(df: pd.DataFrame, oracle: str, out_path: Path,
                         n_samples: int, which: str):
    """How many signal components clear the nuisance floor, per pair.

    ``which`` is "ca" (CCA spectrum) or "cp" (SVD-A, direction that won
    Delta_CP). The bar's full length is k, the elbow's signal-component count;
    the filled part is r_hat. r_hat = k is exactly the Delta > 1 condition, so
    this figure is the interior of the phase plane that the regime label
    collapses away.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _pubstyle import set_pub_style
    set_pub_style()

    d = df[df.status == "ok"].copy()
    rh, kk = f"r_hat_{which}", f"k_{which}"
    cls, agr = f"recovery_class_{which}", f"recovery_agreement_{which}"
    d = d.sort_values([rh, kk], ascending=[True, True]).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(7.8, 0.42 * len(d) + 2.3))
    y = np.arange(len(d))
    ax.barh(y, d[kk], color="0.88", height=0.62, zorder=1)
    ax.barh(y, d[rh], color=[RECOVERY_COLORS[c] for c in d[cls]],
            height=0.62, zorder=2)
    # 16-84 band on r_hat across the repeats.
    ax.hlines(y, d[f"{rh}_lo"], d[f"{rh}_hi"], color="0.25", lw=1.3,
              alpha=0.7, zorder=3)

    for i, r in d.iterrows():
        note = "" if r[agr] >= 0.999 else f"  ({r[agr]:.0%})"
        ax.text(max(r[kk], r[f'{rh}_hi']) * 1.02 + 0.3, i,
                f"{r[rh]:.0f}/{r[kk]:.0f}{note}", va="center", fontsize=8.5,
                color="0.3")

    ax.set_yticks(y)
    ax.set_yticklabels([f"{PRETTY.get(a, a)}$\\times${PRETTY.get(b, b)}"
                        for a, b in zip(d.mod_a, d.mod_b)], fontsize=9.5)
    ax.set_xlim(0, float(max(d[kk].max(), d[f"{rh}_hi"].max())) * 1.30 + 1.2)
    ax.set_ylim(-0.7, len(d) - 0.3)
    ax.set_xlabel(r"components  ($\hat r$ recovered  of  $k$ signal)")
    step = "CCA spectrum" if which == "ca" else "SVD-A, best direction"
    ax.set_title(f"Signal components above the nuisance floor — {step}\n"
                 f"(oracle: {oracle})", fontsize=12)
    ax.grid(axis="x", alpha=0.25, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)

    handles = [Line2D([], [], marker="s", ls="", color=RECOVERY_COLORS[k],
                      markersize=9, label=RECOVERY_LABEL[k])
               for k in ("full", "partial", "none") if (d[cls] == k).any()]
    handles.append(Line2D([], [], marker="s", ls="", color="0.88",
                          markersize=9, label=r"$k$ (elbow signal count)"))
    ax.legend(handles=handles, loc="lower right", fontsize=9, frameon=False,
              handletextpad=0.4)

    n_rep = int(d.n_repeats.iloc[0])
    fig.text(0.5, -0.02 - 0.006 * len(d),
             f"{n_rep} independent subsamples of n $\\leq$ {n_samples:,} stars; "
             r"$\hat r/k$ from the draw at the median $\Delta$ (so $\hat r=k$ "
             r"$\Leftrightarrow\Delta>1$); bars = 16-84 pct on $\hat r$; "
             "% = class vote share when repeats disagree",
             ha="center", fontsize=8, color="0.35")

    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    print(f"[fig] {out_path}")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--oracle", default="logg",
                   help="comma-separated catalog labels used as the R^2 oracle; "
                        "prefix a label with 'log10:' to log it first")
    p.add_argument("--extra-labels", default=None,
                   help="optional anchor-keyed parquet joined onto the master "
                        "(e.g. labeled_datasets/ages_dataset_reliable.parquet)")
    p.add_argument("--n-samples", type=int, default=5000)
    p.add_argument("--n-repeats", type=int, default=7,
                   help="independent subsamples per pair (median + 16-84 band)")
    p.add_argument("--min-n", type=int, default=300)
    p.add_argument("--n-components", type=int, default=50)
    p.add_argument("--pca-prereduce", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default=str(DEFAULT_OUT))
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    # An oracle may be given as "log10:<col>" — the log is taken before the
    # ridge oracle sees it (ages span 3 dex; a raw-linear age makes the R^2
    # elbow chase the giants).
    specs = []
    for tok in args.oracle.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok.startswith("log10:"):
            specs.append((f"log_{tok[6:]}", tok[6:], True))
        else:
            specs.append((tok, tok, False))
    cfg = load_yaml(args.config)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    caches, catalog, anchor = load_caches(cfg, [s[1] for s in specs],
                                          args.extra_labels)
    anchors_all = catalog.index.to_numpy()
    mods = sorted(caches.keys())
    print(f"[pairs] {len(list(itertools.combinations(mods, 2)))} unordered pairs "
          f"from {len(mods)} modalities")

    # Under $FAME_SKY_SPLIT only sky-train stars carry the oracle, so every draw is train-side
    from util.sky_split import table_sides
    sides = table_sides(anchors_all, "align")

    all_dfs = {}
    for oracle, raw_col, take_log in specs:
        col = _resolve_catalog_col(catalog.columns, raw_col)
        oracle_vals = catalog[col].to_numpy(dtype=float)
        if take_log:
            with np.errstate(divide="ignore", invalid="ignore"):
                oracle_vals = np.where(oracle_vals > 0, np.log10(oracle_vals), np.nan)
        if sides is not None:
            oracle_vals = np.where(np.asarray(sides) == "train", oracle_vals, np.nan)
        args.oracle_current = oracle
        print(f"\n=== oracle = {oracle} ({col}{', log10' if take_log else ''}), "
              f"{np.isfinite(oracle_vals).sum():,} labelled ===")

        rows = [run_pair(a, b, caches, oracle_vals, anchors_all, args, out_dir)
                for a, b in itertools.combinations(mods, 2)]
        df = pd.DataFrame(rows)
        df["oracle"] = oracle
        csv = out_dir / f"phase_pairs_{oracle}.csv"
        df.drop(columns=["delta_ca_all", "delta_cp_all"]
                + [c for c in df.columns if c.endswith("_all")],
                errors="ignore").to_csv(csv, index=False)
        print(f"[csv] {csv}")
        make_figure(df, oracle, out_dir / f"phase_regimes_{oracle}.png",
                    args.n_samples)
        make_directional_figure(
            df, oracle, out_dir / f"phase_regimes_directional_{oracle}.png",
            args.n_samples)
        for which in ("ca", "cp"):
            make_recovery_figure(
                df, oracle, out_dir / f"recovery_rhat_{which}_{oracle}.png",
                args.n_samples, which)
        ok = df[df.status == "ok"]
        for which in ("ca", "cp"):
            vc = ok[f"recovery_class_{which}"].value_counts()
            print(f"[r_hat {which.upper()}] " +
                  "  ".join(f"{k}={v}" for k, v in vc.items()))
        all_dfs[oracle] = df

    # Two-panel logg + Age figure, only when both oracles were run.
    if {"logg", "log_age_consensus"} <= set(all_dfs):
        make_combined_figure(all_dfs, out_dir / "phase_regimes_combined.png",
                             args.n_samples)
        make_combined_recovery_figure(
            all_dfs, out_dir / "recovery_rhat_combined.png", args.n_samples)


if __name__ == "__main__":
    main()
