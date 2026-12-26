"""Money plot as a 2-row L_smooth ablation: with (top) vs without (bottom).

Combines `fig_money_shared.png` and `money_shared_nosmooth.png` into one 2x3
figure with a single mode legend, a single Teff colourbar and per-row arm titles
in the style of `umap_smoothness_ablation_logg.png`:

    row 1   with $L_{\rm smooth}$      (the adopted encoder)
    row 2   without $L_{\rm smooth}$   (the ablation)

The three columns are exactly the single-arm figure's panels: the Fourier mode
shapes phi_n(Teff) on the clean-MS Teff lattice (annotated with R^2_Toep and the
node ladder), then the PC1-PC2 and PC2-PC3 projections of the modality-averaged
shared token s_bar = mean_m s_m.

Sample-matched BY CONSTRUCTION, and asserted: the ablation run dir's three
sample-defining inputs are symlinks to the control's, so both arms score the
identical clean-MS stars and land on the identical lattice bin centres. The
scatter cloud is drawn from the same 6,000 stars in both rows (rng re-seeded per
arm), so a visual difference is the latent, never the subsample.

PCs are sign-aligned row 2 -> row 1 per component: an SVD component's sign is
arbitrary, and without this the two rows can differ by a mirror flip that reads
as a result. Alignment multiplies phi, the bin trajectory and the cloud by the
same sign, so each row is still a self-consistent projection.

Outputs (plots/eval_labels/ + the encoder's final_figs_<tag>/):
  money_shared_smoothness.png
  money_shared_smoothness.csv    R^2_Toep + node ladder + n per arm

Run:  PYTHONPATH=. python analysis/plot_shared_money_ablation.py
"""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

from util.paths import FAME_OUT

from analysis.plot_shared_money import (AGES_PARQUET, BINARIES_PARQUET,
                                        CLUSTER_PROB_MIN, MASTER_PARQUET,
                                        SIGBAL_DUMP, WAVE1A_CAND, ZI_NPZ,
                                        count_nodes, toeplitz_r2)

ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOGS = Path(FAME_OUT) / 'multimodal_alignment' / 'logs'
BASE = 'fame'
OUT_DIR = Path(FAME_OUT) / 'multimodal_alignment' / 'plots' / 'eval_labels'
STEM = 'money_shared_smoothness'

SEED = 0
MIN_PER_BIN = 50
BATCH = 1024
N_CLOUD = 6000
D_SHARED = 64

# One lattice per label. The CONTROL is the point: the sweep axis has to be the
# only stellar parameter moving, so each label fixes the other one.
#   teff — swept across MS dwarfs, gravity held by logg > 4.2 (the published cut)
#   logg — swept at fixed Teff. Without the Teff window the clean sample runs
#          r(teff, logg) = +0.49 and the "logg" trajectory is largely the Teff
#          trajectory relabelled; [5000, 6000) K drops that to +0.06 while
#          keeping 31/32 bins populated (45,073 stars).
# The logg floor of 3.0 (not 1.5, where stars exist) is set by the same
# constraint: below it the Teff window empties and the correlation climbs.
LABELS = {
    'teff': dict(lo=4200, hi=6800, nbins=32, axis=r'$T_{\rm eff}$ [K]',
                 sym=r'T_{\rm eff}',
                 control=lambda V: (np.isfinite(V['teff']) & np.isfinite(V['logg'])
                                    & np.isfinite(V['feh']) & (np.abs(V['feh']) < 0.2)
                                    & (V['logg'] > 4.2)),
                 control_txt='logg > 4.2 (MS dwarfs), |[Fe/H]| < 0.2'),
    'logg': dict(lo=3.0, hi=4.7, nbins=32, axis=r'$\log g$ [dex]',
                 sym=r'\log g',
                 control=lambda V: (np.isfinite(V['teff']) & np.isfinite(V['logg'])
                                    & np.isfinite(V['feh']) & (np.abs(V['feh']) < 0.2)
                                    & (V['teff'] >= 5000) & (V['teff'] < 6000)),
                 control_txt='5000 <= Teff < 6000 K, |[Fe/H]| < 0.2'),
    # The three below reuse plot_fourier_layers.py's lattices verbatim (range,
    # bin count, min-per-bin and control cut) so the two figure families are
    # measuring the same slice of the HR diagram.
    'feh': dict(lo=-0.9, hi=0.45, nbins=27, axis='[Fe/H] [dex]',
                sym=r'{\rm [Fe/H]}',
                control=lambda V: (np.isfinite(V['teff']) & np.isfinite(V['logg'])
                                   & np.isfinite(V['feh']) & (V['logg'] > 4.2)
                                   & (V['teff'] > 5400) & (V['teff'] < 6200)),
                control_txt='5400 < Teff < 6200 K, logg > 4.2'),
    'logprot': dict(lo=0.15, hi=1.65, nbins=20, min_per_bin=25,
                    axis=r'$\log_{10} P_{\rm rot}$ [d]',
                    sym=r'\log_{10} P_{\rm rot}',
                    control=lambda V: (np.isfinite(V['teff']) & np.isfinite(V['logg'])
                                       & np.isfinite(V['feh']) & (V['logg'] > 4.2)
                                       & (V['teff'] > 4000) & (V['teff'] < 6500)),
                    control_txt='dwarfs, 4000 < Teff < 6500 K (sparse coverage)'),
    'logage': dict(lo=-0.5, hi=1.1, nbins=20,
                   axis=r'$\log_{10}$ age [Gyr]',
                   sym=r'\log_{10}\,{\rm age}',
                   control=lambda V: (np.isfinite(V['teff']) & np.isfinite(V['logg'])
                                      & (V['logg'] > 4.0)
                                      & (V['teff'] > 5600) & (V['teff'] < 6400)),
                   control_txt='5600 < Teff < 6400 K, logg > 4.0'),
}

INK, MUTED = '#1f2937', '#9ca3af'
MODE_COLORS = ['#2563eb', '#b45309', '#0e9f6e', '#7c3aed']
LAT_CMAP = ListedColormap(plt.cm.plasma(np.linspace(0.02, 0.90, 256)))

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['STIXGeneral', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'figure.dpi': 150,
    'axes.grid': True, 'grid.alpha': 0.18,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.labelsize': 19, 'axes.labelweight': 'bold',
    'axes.titlesize': 18, 'axes.titleweight': 'bold',
    'xtick.labelsize': 14, 'ytick.labelsize': 14,
    'text.color': INK, 'axes.labelcolor': INK,
    'xtick.color': INK, 'ytick.color': INK,
})


def final_dir(run_dir: Path) -> Path:
    env = os.environ.get('FINAL_FIGS_DIR')
    if env:
        return Path(env)
    tag = re.sub(r'^align_(perceiver_min1_recon1pass_cov1_*)?', '', run_dir.name)
    return Path(FAME_OUT) / 'multimodal_alignment' / 'plots' / f'final_figs_{tag or "untagged"}'


def clean_ms_slice(run_dir: Path, label: str = 'teff'):
    """The clean-single slice for `label`: sweep axis free, the other one fixed.

    For teff this is exactly the cut plot_shared_money uses (MS dwarfs); for
    logg the roles swap and Teff becomes the control. See LABELS.
    """
    raw = np.load(run_dir / ZI_NPZ, allow_pickle=True)
    mods = [str(m) for m in raw['mods']]
    ids = raw['star_ids'].astype(np.int64)
    N = len(ids)
    masks = {m: raw[f'mask__{m}'].astype(bool) for m in mods}

    b = (pd.read_parquet(BINARIES_PARQUET)
         .dropna(subset=['gaia_source_id']).astype({'gaia_source_id': np.int64})
         .drop_duplicates('gaia_source_id').set_index('gaia_source_id')
         .reindex(ids))
    is_ref = ((b['n_binary_detections'].fillna(0) == 0)
              & b['operational_single'].fillna(False).astype(bool)).to_numpy()
    ch = lambda *cs: np.any(np.stack([(b[c].fillna(-1) == 1).to_numpy()
                                      for c in cs]), axis=0)
    binary_any = ch('channel_eclipsing_kepler', 'channel_eclipsing_tess',
                    'channel_sb1_apogee', 'channel_sb2_apogee',
                    'channel_sb2_galah', 'channel_sb2_lamost',
                    'channel_astrometric_gaia', 'channel_wide_gaia')
    ages = (pd.read_parquet(AGES_PARQUET)
            .dropna(subset=['gaia_source_id']).astype({'gaia_source_id': np.int64})
            .drop_duplicates('gaia_source_id').set_index('gaia_source_id')
            .reindex(ids))
    cl = ages['hunt2023_cluster_name'].where(
        ages['hunt2023_membership_prob'].fillna(0) > CLUSTER_PROB_MIN)
    cl = cl.fillna(ages['chronoflow_cluster_name'].where(
        ages['chronoflow_membership_prob'].fillna(0) > CLUSTER_PROB_MIN))
    dump = pd.read_csv(run_dir / SIGBAL_DUMP,
                       usecols=['gaia_source_id', 'channel', 'class_label'])
    gold = np.isin(ids, dump.loc[(dump['channel'] == 'unified_gold')
                                 & (dump['class_label'] == 'single'),
                                 'gaia_source_id'].astype(np.int64).to_numpy())
    w1a = np.zeros(N, bool)
    if (run_dir / WAVE1A_CAND).exists():
        c = pd.read_csv(run_dir / WAVE1A_CAND)
        w1a = np.isin(ids, c.loc[(c['direction'] == 'over_active') & c['clean'],
                                 'gaia_source_id'].astype(np.int64).to_numpy())
    clean = is_ref & ~(binary_any | gold | cl.notna().to_numpy() | w1a)

    master = (pd.read_parquet(MASTER_PARQUET,
                              columns=['gaia_source_id', 'teff', 'logg', 'feh',
                                       'prot'])
              .drop_duplicates('gaia_source_id').set_index('gaia_source_id')
              .reindex(ids))
    teff, logg, feh = (master[c].to_numpy() for c in ('teff', 'logg', 'feh'))
    # Prot and age are not in the master table's physical-parameter columns the
    # way teff/logg/feh are: Prot rides along in master, age comes from the
    # ages parquet already loaded above for the cluster cut.
    age_v = (ages['age_consensus'].to_numpy() if 'age_consensus' in ages
             else np.full(N, np.nan))
    with np.errstate(divide='ignore', invalid='ignore'):
        logprot = np.where(master['prot'].to_numpy() > 0,
                           np.log10(master['prot'].to_numpy()), np.nan)
        logage = np.where(age_v > 0, np.log10(age_v), np.nan)
    V = {'teff': teff, 'logg': logg, 'feh': feh,
         'logprot': logprot, 'logage': logage}
    cfg = LABELS[label]
    with np.errstate(invalid='ignore'):
        ms = cfg['control'](V) & np.isfinite(V[label])
    v = V[label]
    idx = np.where(clean & ms & (v >= cfg['lo']) & (v < cfg['hi']))[0]
    # The control is only worth having if it actually decorrelates: report the
    # residual correlation so a silent confound cannot ride into the figure.
    ok_tl = np.isfinite(teff[idx]) & np.isfinite(logg[idx])
    r = (np.corrcoef(teff[idx][ok_tl], logg[idx][ok_tl])[0, 1]
         if ok_tl.sum() > 2 else np.nan)
    print(f'[money] {label}: {len(idx):,} stars | control {cfg["control_txt"]} '
          f'| residual r(teff,logg) = {r:+.3f}')
    return raw, mods, masks, idx, ids[idx], v[idx]


EXCLUDE = ROOT / 'docs' / 'leakfree_probe_rerun' / 'out' / 'exclude_alignment_train_val.npy'
CROSS_SIG = ('lamost', 'apogee', 'gaia')   # the R^2_Toep star set's exact survey signature


def cross_sig_leakfree_slice(run_dir: Path, label: str = 'teff'):
    """The R^2_Toep convention star set, read from the run's all-star dump.

    clean singles (analysis.gaussianity.sample) with exactly LAMOST+APOGEE+Gaia,
    the label's control cut and range, minus the 300k alignment train/val draw
    every published arm trained on. For teff this is cross_sig minus that draw
    (9,079 stars), asserted. Features are the dump's modality-averaged shared
    token, the same array R^2_Toep is scored on (analysis/toep_leakfree.py).
    """
    from analysis.gaussianity import sample
    from analysis.gaussianity.config import MODS
    from analysis.smoothctl_geometry import features as F
    d = run_dir / 'features_shared_all'
    assert (d / 'DUMP_ALL_DONE').exists(), f'{run_dir.name}: no finished all-star dump'
    fe = F.load(d / 'features_all.npz')
    ids, M = fe['ids'], fe['M']
    masks = {m: M[:, j] for j, m in enumerate(MODS)}
    S = sample.build(ids=ids, masks=masks, sidecar_dir=F.SIDECAR_DIR)
    V = {'teff': S['teff'], 'logg': S['logg'], 'feh': S['feh']}
    if label not in V:
        raise SystemExit(f'--star-set cross_sig_leakfree supports teff/logg/feh, not {label}')
    cfg = LABELS[label]
    sig = np.all([masks[m] == (m in CROSS_SIG) for m in MODS], axis=0)
    with np.errstate(invalid='ignore'):
        keep = (S['clean'] & sig & cfg['control'](V) & np.isfinite(V[label])
                & (V[label] >= cfg['lo']) & (V[label] < cfg['hi'])
                & ~np.isin(ids, np.load(EXCLUDE)))
    idx = np.where(keep)[0]
    if label == 'teff':
        ref = S['rows_cross_sig'][~np.isin(ids[S['rows_cross_sig']], np.load(EXCLUDE))]
        assert S['cross_sig_name'] == '+'.join(m for m in MODS if m in CROSS_SIG), S['cross_sig_name']
        assert np.array_equal(idx, ref), (len(idx), len(ref))
    print(f'[money] {label}: {len(idx):,} leak-free cross_sig stars | control {cfg["control_txt"]}')
    return fe['Sbar'][idx].astype(np.float32), ids[idx], V[label][idx]


def sky_test_slice(run_dir: Path, label: str = 'teff'):
    """Leak-free sky split: clean singles of the sky-test dump, the label's control cut.

    Same loader, star set and pooled shared token as the toep/fig1 row of
    analysis/smooth_latent_compare.py.
    Mixed survey availability, not the exact LAMOST+APOGEE+Gaia
    signature of the published figure; the test fold's largest exact signature has
    1,363 clean MS stars, too few for 32 bins of 50.
    """
    from analysis.gaussianity import sample
    from analysis.gaussianity.config import MODS
    from analysis.smooth_latent_compare import SIDECAR_DIR, load
    fe = load(run_dir.name)
    S = sample.build(ids=fe['ids'], masks={m: fe['M'][m] for m in MODS}, sidecar_dir=SIDECAR_DIR)
    V = {'teff': S['teff'], 'logg': S['logg'], 'feh': S['feh']}
    if label not in V:
        raise SystemExit(f'--star-set sky_test supports teff/logg/feh, not {label}')
    cfg = LABELS[label]
    with np.errstate(invalid='ignore'):
        idx = np.where(S['clean'] & cfg['control'](V) & np.isfinite(V[label])
                       & (V[label] >= cfg['lo']) & (V[label] < cfg['hi']))[0]
    print(f'[money] {label}: {len(idx):,} sky-test stars | control {cfg["control_txt"]}')
    return fe['shared'][idx], fe['ids'][idx], V[label][idx]


def shared_mean(run_dir: Path, ckpt: str, raw, mods, masks, idx, device):
    from multimodal_alignment.evaluation.evaluate_alignment import \
        _build_module_from_checkpoint
    from multimodal_alignment.evaluation.fine_tune.age_transformer import RawStore

    store = RawStore(raw, device)
    dims = {str(m): int(d) for m, d in zip(raw['mods'], raw['mod_dims'])}
    ck = torch.load(str(run_dir / ckpt), map_location='cpu', weights_only=False)
    module = _build_module_from_checkpoint(ck, dims, device,
                                          attach_v1_backbone_shim=True)
    bb = module.latent_backbone.eval()
    Sbar = np.zeros((len(idx), D_SHARED), np.float64)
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
    del module, bb
    torch.cuda.empty_cache()
    print(f'[money] {run_dir.name}: {cnt.mean():.2f} modalities/star averaged')
    return (Sbar / np.maximum(cnt, 1)[:, None]).astype(np.float32)


def lattice(Sbar, tv, label: str = 'teff'):
    """Bin-mean SVD on the label lattice -> modes, bin trajectory, star cloud."""
    cfg = LABELS[label]
    lo, hi, nbins = cfg['lo'], cfg['hi'], cfg['nbins']
    min_per_bin = cfg.get('min_per_bin', MIN_PER_BIN)
    edges = np.linspace(lo, hi, nbins + 1)
    which = np.digitize(tv, edges) - 1
    centers, W = [], []
    for bi in range(nbins):
        r = np.where(which == bi)[0]
        if len(r) < min_per_bin:
            continue
        centers.append(0.5 * (edges[bi] + edges[bi + 1]))
        W.append(Sbar[r].mean(axis=0))
    centers = np.array(centers)
    W = np.stack(W)
    mu = W.mean(axis=0)
    Wc = W - mu
    r2 = toeplitz_r2(Wc @ Wc.T)
    U, Sv, Vt = np.linalg.svd(Wc, full_matrices=False)
    phi = U[:, :4] * np.sqrt(len(centers))
    pcs = U * Sv
    rng = np.random.default_rng(SEED)          # same cloud stars in both rows
    cloud = (Sbar[rng.permutation(len(Sbar))[:N_CLOUD]] - mu) @ Vt.T
    return centers, phi, pcs, cloud, float(r2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--smooth-dir', default=str(LOGS / BASE))
    ap.add_argument('--nosmooth-dir', default=str(LOGS / f'{BASE}_no_smooth'))
    ap.add_argument('--checkpoint', default='best_checkpoint.pt')
    ap.add_argument('--label', default='teff', choices=sorted(LABELS),
                    help='the swept lattice axis; the other parameter is held')
    ap.add_argument('--out-tag', default='')
    ap.add_argument('--arm-labels', default='',
                    help='row titles for --smooth-dir and --nosmooth-dir, '
                         'separated by "|" (NOT a comma — titles routinely '
                         'contain one). Default keeps the published '
                         '"with/without L_smooth" pair, so existing calls are '
                         'unchanged; pass two titles to reuse the same 2-row '
                         'comparator for any other pair of arms.')
    ap.add_argument('--pc-pairs', default='1-2,2-3',
                    help='which PC projections to draw, as 1-based comma-'
                         'separated pairs. The default is the published pair '
                         'of columns; "1-2" alone drops the PC2-PC3 column. '
                         'Anything other than the default gets its own '
                         'filename suffix (e.g. _pc12) so a reduced render '
                         'cannot overwrite the published figure.')
    ap.add_argument('--formats', nargs='+', default=['png'], metavar='EXT',
                    help='output formats, e.g. --formats png pdf. PDF is vector '
                         '(the star cloud stays rasterised at --dpi, everything '
                         'else is curves) and is what the paper wants. Only the '
                         'extension changes, so a pdf render cannot clobber the '
                         'published png.')
    ap.add_argument('--star-set', default='raw', choices=['raw', 'cross_sig_leakfree', 'sky_test'],
                    help='raw = the published path (binarity token file, forward pass); '
                         'cross_sig_leakfree = the R^2_Toep convention set from the '
                         'all-star dump, written to eval_labels/cross_sig_leakfree/')
    ap.add_argument('--single-row', action='store_true',
                    help='draw only the --smooth-dir arm, one row, no arm title '
                         '(the main-text figure shows FAME alone)')
    args = ap.parse_args()
    cfg = LABELS[args.label]
    pc_pairs = tuple(tuple(int(v) - 1 for v in tok.split('-'))
                     for tok in args.pc_pairs.split(',') if tok.strip())
    if not pc_pairs or any(len(t) != 2 for t in pc_pairs):
        raise SystemExit('--pc-pairs wants comma-separated 1-based pairs, '
                         'e.g. "1-2,2-3" or "1-2"')
    pc_suffix = ('' if args.pc_pairs.replace(' ', '') == '1-2,2-3'
                 else '_pc' + ''.join(f'{a + 1}{b + 1}' for a, b in pc_pairs))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    titles = [t.strip() for t in args.arm_labels.split('|')] if args.arm_labels \
        else [r'with $L_{\rm smooth}$', r'without $L_{\rm smooth}$']
    if len(titles) != 2:
        raise SystemExit('--arm-labels needs exactly two titles separated by "|"')
    if titles[0] == titles[1]:
        raise SystemExit('the two row titles must differ (they key the results dict)')
    # row 1 = --smooth-dir: it is also what final_dir() derives the output
    # directory from, and the reference the row-2 PC signs are aligned to.
    arms = [(titles[0], Path(args.smooth_dir)),
            (titles[1], Path(args.nosmooth_dir))][:1 if args.single_row else 2]
    nrow = len(arms)

    res, rows, sids = {}, [], {}
    for lab, rd in arms:
        if args.star_set == 'cross_sig_leakfree':
            Sbar, sid, tv = cross_sig_leakfree_slice(rd, args.label)
            sids[lab] = sid
        elif args.star_set == 'sky_test':
            Sbar, sid, tv = sky_test_slice(rd, args.label)
            sids[lab] = sid
        else:
            raw, mods, masks, idx, sid, tv = clean_ms_slice(rd, args.label)
            sids[lab] = sid
            print(f'[money] {lab:24s} clean slice: {len(idx):,} stars')
            Sbar = shared_mean(rd, args.checkpoint, raw, mods, masks, idx, device)
        res[lab] = lattice(Sbar, tv, args.label)

    a, b = sids[arms[0][0]], sids[arms[-1][0]]
    if not np.array_equal(a, b):
        raise SystemExit(f'the two arms do not share a sample ({len(a):,} vs '
                         f'{len(b):,}) — the panels would not be comparable')
    ref, alt = res[arms[0][0]], res[arms[-1][0]]
    if not np.allclose(ref[0], alt[0]):
        raise SystemExit('lattice bin centres differ between arms — refusing to '
                         'draw a row-by-row comparison')

    # sign-align the ablation's components to the control's (SVD sign is arbitrary)
    sgn = np.sign([ref[1][:, n] @ alt[1][:, n] for n in range(4)])
    sgn[sgn == 0] = 1.0
    c2, phi2, pcs2, cloud2, r22 = alt
    # single row: ref is alt, sgn is all +1, so this is a no-op
    res[arms[-1][0]] = (c2, phi2 * sgn, pcs2 * np.r_[sgn, np.ones(pcs2.shape[1] - 4)],
                        cloud2 * np.r_[sgn, np.ones(cloud2.shape[1] - 4)], r22)
    print(f'[money] PC signs applied to row 2 ({arms[-1][0]}): {sgn.astype(int)}')

    # One column per PC pair, plus the mode-shape column. The width tracks the
    # column count so the panels keep the published aspect instead of being
    # stretched to fill a fixed canvas.
    ncol = 1 + len(pc_pairs)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 9.2 if nrow == 2 else 5.0), squeeze=False)
    sc = None
    for i, (lab, _) in enumerate(arms):
        centers, phi, pcs, cloud, r2 = res[lab]
        nodes = [count_nodes(phi[:, n]) for n in range(4)]
        rows.append({'arm': lab, 'label': args.label,
                     'control': cfg['control_txt'],
                     'n_stars': len(sids[lab]), 'n_bins': len(centers),
                     'r2_toep': round(r2, 4),
                     'nodes': '·'.join(str(n) for n in nodes)})

        ax = axes[i, 0]
        ax.margins(y=0.24)   # headroom for the R^2/nodes annotation, which the
                             # bigger type would otherwise lay over mode 4
        for n in range(4):
            ax.plot(centers, phi[:, n], '-', lw=2.6, color=MODE_COLORS[n],
                    solid_capstyle='round')
        ax.text(0.03, 0.965, rf'$R^2_{{\rm Toep}}={r2:.2f}$' + '\n'
                + 'nodes ' + '·'.join(str(n) for n in nodes),
                transform=ax.transAxes, fontsize=13.5, va='top', color=INK)
        ax.set_ylabel(rf'mode shape $\varphi_n({cfg["sym"]})$')
        if i == nrow - 1:
            ax.set_xlabel(cfg['axis'])

        for k, (p, q) in enumerate(pc_pairs):
            ax = axes[i, k + 1]
            ax.scatter(cloud[:, p], cloud[:, q], s=3, color=MUTED, alpha=0.25,
                       linewidths=0, zorder=1, rasterized=True)
            ax.plot(pcs[:, p], pcs[:, q], '-', color=INK, lw=1.3, zorder=2)
            sc = ax.scatter(pcs[:, p], pcs[:, q], c=centers, cmap=LAT_CMAP,
                            s=54, zorder=3, edgecolor='white', linewidth=0.8)
            ax.set_ylabel(f'PC{q + 1}')
            if i == nrow - 1:
                ax.set_xlabel(f'PC{p + 1}')

    titles = ['Fourier modes'] + [f'PC{p + 1}–PC{q + 1}' for p, q in pc_pairs]
    for j, t in enumerate(titles):
        axes[0, j].set_title(t, pad=8)

    # No suptitle — the caption carries it. The freed band at the top goes to
    # the rect, so row 1's arm title has the same clearance it had before.
    # h_pad opens a band between the rows wide enough that row 2's arm title
    # clears row 1's x tick labels — without it the two collide
    fig.tight_layout(rect=(0, 0.055, 0.93, 0.965) if nrow == 2 else (0, 0.10, 0.93, 1), h_pad=6.6)

    # one colourbar for both rows, one legend for the whole figure
    cax = fig.add_axes([0.945, 0.30, 0.017, 0.42])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label(cfg['axis'], fontsize=16)
    cb.ax.tick_params(labelsize=13)
    fig.legend(handles=[Line2D([], [], color=MODE_COLORS[n], lw=3.0,
                               label=f'mode {n + 1}') for n in range(4)],
               frameon=False, fontsize=15.5, ncol=4, loc='lower center',
               bbox_to_anchor=(0.46, -0.008))

    # per-row arm titles, centred over the row and placed from the real axes
    # geometry so they cannot drift when the layout changes
    for i, (lab, _) in enumerate(arms if nrow == 2 else []):
        bb_ = [axes[i, j].get_position() for j in range(ncol)]
        xc = 0.5 * (bb_[0].x0 + bb_[-1].x1)
        top = max(p.y1 for p in bb_)
        fig.text(xc, top + (0.056 if i == 0 else 0.014), lab, ha='center',
                 va='bottom', fontsize=19, fontweight='bold', color=INK)

    out_dir = OUT_DIR if args.star_set == 'raw' else OUT_DIR / args.star_set
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir if args.star_set == 'cross_sig_leakfree' else final_dir(Path(args.smooth_dir))
    final.mkdir(parents=True, exist_ok=True)
    # teff keeps the published filename untouched (collect_final_figs.sh looks
    # for it by name); every other label gets its own suffixed stem.
    stem = STEM + ('' if args.label == 'teff' else f'_{args.label}') + pc_suffix
    for ext in args.formats:
        name = f'{stem}{args.out_tag}.{ext.lstrip(".")}'
        fig.savefig(out_dir / name, bbox_inches='tight', dpi=300)
        if final != out_dir:
            (final / name).write_bytes((out_dir / name).read_bytes())
        print(f'[money] wrote {out_dir / name}')
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out_dir / f'{stem}{args.out_tag}.csv', index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f'[final_figs] {final}')


if __name__ == '__main__':
    main()
