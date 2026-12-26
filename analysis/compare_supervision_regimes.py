"""Summarise the TESS-sector parameter-recovery sweep across SUPERVISION REGIMES.

All four checkpoints (per model) share the same architecture, dataset and label
fraction (lf=100, i.e. all available labels); they differ only in *what* is
supervised:

    SSL          no supervised head            (lf0 of the precomp sweep)
    Prot         log_Prot head only            (the lf=1.00 prot-supervision run)
    logg         logg head only                (tess_logg100k_*)
    logg + Prot  both logg and log_Prot heads  (oodlbl_*_loggprot_lf100)

For each we probe the SAME three feature spaces with the SAME protocol used by
ood_combined_probes.py (Ridge, R², train_size 5000, 5 repeats):
    physics    = z_physics
    instrument = z_instrument
    combined   = [z_physics ‖ z_instrument]

The dotted ceilings (SSL / Supervised+SSL single-backbone) are read from the
arch-sweep `_large` summary at the same train_size, so each figure shares the
exact ceiling of the corresponding ood_<target>_<model>.png / arch-sweep figure.

One figure per (target, model) -> final_figs/lf_sweep/supervision_<target>_<model>.png
"""
from __future__ import annotations

import re
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)
from util.paths import FAME_DATA, FAME_OUT  # noqa: E402
from analysis.linear_probe_causalfm_protocol import (  # noqa: E402
    join_metadata, run_linear_probes, summarise, TARGET_SPECS)

INF = Path(FAME_OUT) / 'cache' / 'inference'
TEST_INDEX = INF / 'v2_test_50k.pkl'
ARCH_LARGE_CSV = INF / 'arch_sweep_large' / 'compare_summary.csv'
OUT_DIR = Path(FAME_DATA, 'causalFM/final_figs/lf_sweep')
OUT_DIR_NORECON = Path(FAME_DATA, 'causalFM/final_figs_no_recon/lf_sweep')

REG_TRAIN_SIZE = 5000
N_REPEATS = 5
SEED = 42

# which targets to render; is_log mirrors TARGET_SPECS (probe in log10 space).
TARGETS = {
    'logg':     {'is_log': False, 'title': r'$\log g$'},
    'log_Prot': {'is_log': True,  'title': r'$\log_{10} P_{\mathrm{rot}}$'},
    'Teff':     {'is_log': False, 'title': r'$T_{\mathrm{eff}}$'},
}

# regime order (left -> right) + display label + base bar color.
REGIMES = ['SSL', 'Prot', 'logg', 'logg+Prot']
REGIME_LABEL = {'SSL': 'SimCLR\n(no labels)', 'Prot': 'Prot', 'logg': r'$\log g$',
                'logg+Prot': r'$\log g$ + Prot'}
REGIME_COLOR = {'SSL': '#6c757d', 'Prot': '#264653',
                'logg': '#E9C46A', 'logg+Prot': '#E76F51'}

# regime -> cache dir name, per model. All at lf=100 (all available labels).
CACHES = {
    'dualformer': {
        'SSL':       'tess_dualformer_B_v2_lf0_precomp_100ep_125654123e79',
        'Prot':      'tess_dualformer_B_v2_lf100_precomp_100ep_091c0d11116a',
        'logg':      'tess_logg100k_dualformer_7236ff77b712',
        'logg+Prot': 'tess_causal_v2_oodlbl_dualformer_loggprot_lf100_44fb58ed58f9',
    },
    'simclr': {
        'SSL':       'tess_arch_simclr_v2_lf0_d3e71c764d8e',
        'Prot':      'tess_arch_simclr_v2_100ep_bfc7971f9fe2',
        'logg':      'tess_logg100k_simclr_a0b420ec6ba0',
        'logg+Prot': 'tess_causal_v2_oodlbl_simclr_loggprot_lf100_896ea47c3404',
    },
    # latentCausal v2heavy (latent-space factorization: simple shared stem + two encoder+DualFormer
    # branches; W256, ~38.3M, param-matched to causalFM/dualformer). simclr vs dualformer is the
    # SSL objective ONLY -> two separate model columns. Cache names are exp_name PREFIXES (hash
    # appended by infer_v2) -> resolved by glob in main(); regimes skip gracefully until trained.
    'latent_simclr': {
        'SSL':       'tess_arch_latent_causal_v2_heavy_simclr_ssl',
        'Prot':      'tess_arch_latent_causal_v2_heavy_simclr_prot',
        'logg':      'tess_arch_latent_causal_v2_heavy_simclr_logg',
        'logg+Prot': 'tess_arch_latent_causal_v2_heavy_simclr_loggprot',
    },
    'latent_dualformer': {
        'SSL':       'tess_arch_latent_causal_v2_heavy_dualformer_ssl',
        'Prot':      'tess_arch_latent_causal_v2_heavy_dualformer_prot',
        'logg':      'tess_arch_latent_causal_v2_heavy_dualformer_logg',
        'logg+Prot': 'tess_arch_latent_causal_v2_heavy_dualformer_loggprot',
    },
    # NO-ATTENTION LatentCausalFM (LatentCausalV2HeavyNoAttn, W304). z = pooled mixer tokens;
    # caches built from the depth dumps (physics = depth_latent_noattn_<r>/tokens, instrument =
    # _inst/tokens) -> tess_latent_noattn_<r> with z_physics/z_instrument so probe_cache reads it.
    'latent_noattn': {
        'SSL':       'tess_latent_noattn_ssl',
        'Prot':      'tess_latent_noattn_prot',
        'logg':      'tess_latent_noattn_logg',
        'logg+Prot': 'tess_latent_noattn_loggprot',
    },
    # FAITHFUL (DualFormer, NO Conformer mixer) — the mixer-free causal arm (W304, ~34.2M,
    # param-matched to the nostem/latent family). infer_v2 writes '<prefix>_<hash>' caches on the
    # frozen v2_test_50k set; resolved by glob (prefix=True) -> regimes skip until trained.
    'faithful': {
        'SSL':       'tess_arch_faithful_ssl',
        'Prot':      'tess_arch_faithful_prot',
        'logg':      'tess_arch_faithful_logg',
        'logg+Prot': 'tess_arch_faithful_loggprot',
    },
    # NON-CAUSAL Faithful = a SINGLE branch of the causal Faithful: the SAME mixer-free Faithful
    # backbone + one DualFormer with the DualFormer's OWN duality objective (NOT SimCLR), but the
    # causal framework REMOVED: ONE unified latent, no instrument branch / no recon. Single latent ->
    # only z_physics is populated (== the unified z; z_instrument mirrors it). Prefix-resolved.
    'faithful_nc': {
        'SSL':       'tess_arch_faithful_nc_ssl',
        'Prot':      'tess_arch_faithful_nc_prot',
        'logg':      'tess_arch_faithful_nc_logg',
        'logg+Prot': 'tess_arch_faithful_nc_loggprot',
    },
    # NO-STEM control = the apples-to-apples architecture twin of latent_noattn: SAME heavy
    # no-attention branches (CNN+Astro+Conformer mixer, no DualFormer) but use_stem:false, so the
    # branches read the RAW light curve directly (data-space). Isolates the stem-into-latent-space
    # effect. Cache keys are exp_name PREFIXES (infer_v2 appends the hash) -> resolved by glob in
    # main(); regimes skip gracefully until the tess_arch_nostem_noattn_simclr_* runs land + are
    # inferred. Sector counterpart to the tess_kepler_nostem_noattn_simclr_* sweep.
    'nostem_noattn': {
        'SSL':       'tess_arch_nostem_noattn_simclr_ssl',
        'Prot':      'tess_arch_nostem_noattn_simclr_prot',
        'logg':      'tess_arch_nostem_noattn_simclr_logg',
        'logg+Prot': 'tess_arch_nostem_noattn_simclr_loggprot',
    },
}

# --norecon (lambda_recon=0) counterpart. Caches are resolved by exp_name PREFIX
# (glob '<prefix>_<hash>') since the inference hash is only known after the run —
# the same exp names as the recon CACHES above with the norecon naming applied.
# SSL/Prot already exist from the norecon lf-sweep; logg/logg+Prot come from the
# new tess_logg100k_*_norecon / oodlbl_*_loggprot_lf100_norecon runs.
CACHE_PREFIX_NORECON = {
    'dualformer': {
        'SSL':       'tess_dualformer_B_v2_lf0_precomp_100ep_norecon',
        'Prot':      'tess_dualformer_B_v2_lf100_precomp_100ep_norecon',
        'logg':      'tess_logg100k_dualformer_norecon',
        'logg+Prot': 'tess_causal_v2_oodlbl_dualformer_loggprot_lf100_norecon',
    },
    'simclr': {
        'SSL':       'tess_arch_simclr_v2_lf0_norecon',
        'Prot':      'tess_arch_simclr_v2_100ep_norecon',
        'logg':      'tess_logg100k_simclr_norecon',
        'logg+Prot': 'tess_causal_v2_oodlbl_simclr_loggprot_lf100_norecon',
    },
}


# Runs inferred more than once: the hash that produced the paper's numbers (verified by
# reproducing the published values with analysis.probe_nsweep / disentangle_tests).
PAPER_CACHE_PIN = {'tess_arch_nostem_noattn_simclr_ssl': '8a02db0737a0',       # SSL curves 0.634 / 0.273
                   'tess_arch_nostem_noattn_simclr_loggprot': '46df68d07aaf'}  # Teff table 0.516


def resolve_cache(name_or_prefix: str, prefix: bool = False) -> Path | None:
    """Return the cache dir for an exact name, or (prefix=True) the unique
    '<prefix>_<hash>' match under INF. None if absent/ambiguous."""
    exact = INF / name_or_prefix
    if (exact / 'z_physics.npy').exists():
        return exact
    if not prefix:
        return exact  # caller checks existence
    cands = [p for p in sorted(INF.glob(f'{name_or_prefix}_*'))
             if (p / 'z_physics.npy').exists()]
    # A cache is '<prefix>_<hash>' (hash = a single token, no extra '_'). Prefer those over
    # sibling caches whose remainder carries an extra segment (e.g. '<prefix>_mi1_<hash>' when
    # prefix is the CLUB-less name) so a bare prefix never silently resolves to a _mi1 variant.
    pure = [p for p in cands if '_' not in p.name[len(name_or_prefix) + 1:]]
    if pure:
        cands = pure
    pin = PAPER_CACHE_PIN.get(name_or_prefix)
    if pin:
        return INF / f'{name_or_prefix}_{pin}'
    if len(cands) == 1:
        return cands[0]
    if len(cands) > 1:
        print(f"  [warn] {len(cands)} caches match '{name_or_prefix}_*'; "
              f"using newest: {cands[-1].name}", flush=True)
        return cands[-1]
    return None

def resolve_feat(cache, prefer=('z_physics.npy', 'z_backbone.npy', 'depth_tokens.npy')):
    """(dir, feature-file) for a sector cache name: exact, else its '<name>_<12-hex hash>'
    cache. Variant runs ('<name>_cinj_<hash>') never match; ties use PAPER_CACHE_PIN."""
    pick = lambda d: next((f for f in prefer if (d / f).exists()), None)
    if pick(INF / cache):
        return INF / cache, pick(INF / cache)
    pin = PAPER_CACHE_PIN.get(cache)
    cands = [INF / f'{cache}_{pin}'] if pin else \
        [p for p in sorted(INF.glob(f'{cache}_*')) if re.fullmatch(r'[0-9a-f]{12}', p.name[len(cache) + 1:])]
    cands = [p for p in cands if pick(p)]
    assert len(cands) <= 1, f'{cache}: {len(cands)} hashed caches, pin one in PAPER_CACHE_PIN'
    return (cands[0], pick(cands[0])) if cands else (None, None)

# single-backbone ceilings (from arch_sweep_large, branch physics, same N).
# NB the first element is the CSV-lookup key (arch.model) AND the ceil dict key;
# CEIL_DISPLAY maps it to the legend label (SSL -> SimCLR).
BASELINES = [('SSL', '#6D4C9F'), ('Supervised + SSL', '#3D6E8C')]
CEIL_DISPLAY = {'SSL': 'SimCLR', 'Supervised + SSL': 'Supervised + SimCLR'}
BRANCH_ORDER = ('physics', 'instrument', 'combined')
MODEL_TITLE = {'dualformer': 'DualFormer', 'simclr': 'SimCLR',
               'latent_simclr': 'latentCausal (SimCLR)',
               'latent_dualformer': 'latentCausal (DualFormer)',
               'latent_noattn': 'LatentCausalFM',
               'nostem_noattn': 'CausalFM'}
MODELS = ('dualformer', 'simclr', 'latent_simclr', 'latent_dualformer',
          'latent_noattn', 'nostem_noattn')

PUB_RC = {
    'font.family': 'serif', 'mathtext.fontset': 'cm', 'axes.unicode_minus': False,
    'font.size': 16, 'axes.titlesize': 18, 'axes.labelsize': 18,
    'xtick.labelsize': 14, 'ytick.labelsize': 15, 'legend.fontsize': 12,
    'axes.linewidth': 1.2, 'xtick.major.size': 5, 'ytick.major.size': 5,
    'xtick.major.width': 1.2, 'ytick.major.width': 1.2,
}


def _lighten(hex_color: str, frac: float = 0.55) -> str:
    h = hex_color.lstrip('#')
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return '#%02x%02x%02x' % tuple(int(c + (255 - c) * frac) for c in (r, g, b))


def _darken(hex_color: str, frac: float = 0.32) -> str:
    h = hex_color.lstrip('#')
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return '#%02x%02x%02x' % tuple(int(c * (1 - frac)) for c in (r, g, b))


def probe_cache(cdir: Path, test_df: pd.DataFrame, target: str,
                is_log: bool) -> dict[str, tuple[float, float]]:
    """target R² (mean,std) for physics / instrument / combined of one cache."""
    ids = pd.read_parquet(cdir / 'ids.parquet')
    df_meta = join_metadata({'ids': ids}, test_df)
    raw = df_meta[TARGET_SPECS[target]['col']].to_numpy()
    valid = np.isfinite(raw)
    if is_log:
        valid &= (raw > 0)
    # NB run_linear_probes does NOT transform the target (is_log there only
    # drives the mae_days side-metric); the log10 must be applied here, exactly
    # as analysis/linear_probe_causalfm_protocol.probe_cache does.
    y = np.log10(raw[valid]) if is_log else raw[valid]
    zp = np.load(cdir / 'z_physics.npy')
    zi = np.load(cdir / 'z_instrument.npy')
    feats = {'physics': zp, 'instrument': zi,
             'combined': np.concatenate([zp, zi], axis=1)}
    out = {}
    for branch, X in feats.items():
        scores = run_linear_probes(X[valid], y, [REG_TRAIN_SIZE],
                                   n_repeats=N_REPEATS, seed=SEED, is_log=is_log)
        summ = summarise(scores)
        sz = max(summ)
        out[branch] = (summ[sz]['r2_mean'], summ[sz]['r2_std'])
        print(f"  [{cdir.name[:38]:38s}] {branch:10s} "
              f"R2={summ[sz]['r2_mean']:+.4f}±{summ[sz]['r2_std']:.4f}", flush=True)
    return out


# The arch-sweep 'Supervised + SSL' model is Prot-supervised (Prot R²=0.79, logg=0.31 incidental),
# so it is NOT a valid supervised ceiling for logg. For the logg panel use the param-matched W448
# logg-SUPERVISED hybrid (depth_logg_vanilla_hybrid, pooled tokens = z_backbone) probed with the
# SAME protocol -> logg R²≈0.359, consistent with the depth figure (depth_compare_logg_supervised).
LOGG_HYBRID_CEIL = 'depth_logg_vanilla_hybrid'


def ceilings(target: str, test_df: pd.DataFrame | None = None) -> dict[str, tuple[float, str]]:
    arch = pd.read_csv(ARCH_LARGE_CSV)
    out = {}
    for name, color in BASELINES:
        m = arch[(arch.model == name) & (arch.target == target) &
                 (arch.branch == 'physics') & (arch.train_size == REG_TRAIN_SIZE)]
        if not m.empty:
            out[name] = (float(m.iloc[0]['r2_mean']), color)
    if target == 'logg' and test_df is not None:
        f = INF / LOGG_HYBRID_CEIL / 'depth_tokens.npy'
        if f.exists():
            ids = pd.read_parquet(INF / LOGG_HYBRID_CEIL / 'ids.parquet')
            y = join_metadata({'ids': ids}, test_df)[TARGET_SPECS['logg']['col']].to_numpy()
            v = np.isfinite(y)
            sc = run_linear_probes(np.load(f)[v], y[v], [REG_TRAIN_SIZE],
                                   n_repeats=N_REPEATS, seed=SEED, is_log=False)
            r2 = float(np.mean([t[0] for t in sc[REG_TRAIN_SIZE]]))
            col = dict(BASELINES).get('Supervised + SSL', '#3D6E8C')
            out['Supervised + SSL'] = (r2, col)
            print(f"  [ceiling override] logg Supervised+SSL -> {LOGG_HYBRID_CEIL} "
                  f"(logg-supervised W448) R²={r2:.4f}", flush=True)
        else:
            print(f"  [warn] {LOGG_HYBRID_CEIL} absent -> logg ceiling falls back to the "
                  f"Prot-hybrid CSV value (too low); train+extract the logg-hybrid", flush=True)
    return out


def plot(model: str, target: str, data: dict, ceil: dict, title: str) -> None:
    regimes = [r for r in REGIMES if r in data and data[r]]
    x = np.arange(len(regimes))
    w = 0.27
    offs = {'physics': -w, 'instrument': 0.0, 'combined': w}
    ekw = dict(ecolor='black', capsize=3, elinewidth=1.2)
    ybank = []
    with plt.rc_context(PUB_RC):
        fig, ax = plt.subplots(figsize=(8, 6))
        for xi, regime in zip(x, regimes):
            base = REGIME_COLOR[regime]
            for branch in BRANCH_ORDER:
                if branch not in data[regime]:
                    continue
                m, s = data[regime][branch]
                ybank += [m + s, m - s]
                if branch == 'physics':
                    ax.bar(xi + offs[branch], m, w, yerr=s, color=base,
                           edgecolor='white', linewidth=0.6, error_kw=ekw, zorder=3)
                elif branch == 'instrument':
                    ax.bar(xi + offs[branch], m, w, yerr=s, color=_lighten(base),
                           edgecolor='white', linewidth=0.0, hatch='///',
                           error_kw=ekw, zorder=3)
                else:
                    ax.bar(xi + offs[branch], m, w, yerr=s, color=_darken(base),
                           edgecolor='white', linewidth=0.6, error_kw=ekw, zorder=3)
        for name, _c in BASELINES:
            if name in ceil:
                val, col = ceil[name]
                ax.axhline(val, color=col, linestyle=':', linewidth=2.2,
                           alpha=0.95, zorder=2)
                ybank.append(val)

        ax.axhline(0, color='black', linewidth=0.8, zorder=2)
        ax.set_xticks(x)
        ax.set_xticklabels([REGIME_LABEL[r] for r in regimes])
        ax.set_xlabel('Supervision target')
        ax.set_ylabel(r'$R^2$')
        hi = max(ybank) if ybank else 1.0
        lo = min(0.0, min(ybank) if ybank else 0.0)
        ax.set_ylim(np.floor(lo * 10) / 10, np.ceil((hi + 0.05) * 10) / 10)
        ax.set_title(rf'{title} recovery  $\cdot$  {MODEL_TITLE[model]}', pad=8)
        ax.grid(True, axis='y', alpha=0.25, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        handles = [
            mpatches.Patch(facecolor='#555555', edgecolor='white', label='Physics'),
            mpatches.Patch(facecolor='#bcbcbc', edgecolor='white', hatch='///',
                           label='Instrument'),
            mpatches.Patch(facecolor='#2b2b2b', edgecolor='white', label='Combined'),
        ]
        for name, _c in BASELINES:
            if name in ceil:
                handles.append(Line2D([0], [0], color=ceil[name][1], linestyle=':',
                                      linewidth=2.2, label=CEIL_DISPLAY.get(name, name)))
        ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.01, 1.0),
                  borderaxespad=0.0, frameon=True, framealpha=0.92, fontsize=11)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out = OUT_DIR / f'supervision_{target}_{model}.png'
        fig.savefig(out, dpi=250, bbox_inches='tight', pad_inches=0.05)
        plt.close(fig)
    print(f"wrote {out}", flush=True)


def main() -> None:
    global OUT_DIR
    norecon = '--norecon' in sys.argv
    only = [a for a in sys.argv[1:] if not a.startswith('-')]
    targets = {t: c for t, c in TARGETS.items() if not only or t in only}
    if norecon:
        OUT_DIR = OUT_DIR_NORECON
        print("MODE: norecon (lambda_recon=0) -> caches by prefix, "
              f"figs -> {OUT_DIR}", flush=True)
    print(f"Loading test index {TEST_INDEX}", flush=True)
    test_df = pd.read_pickle(TEST_INDEX)
    for target, cfg in targets.items():
        ceil = ceilings(target, test_df)  # ceilings are recon-independent single-backbone
        for model in MODELS:
            if norecon and model not in CACHE_PREFIX_NORECON:
                continue  # no norecon variant defined for this model
            print(f"\n=== {model} · {target} ===", flush=True)
            data = {}
            for regime in REGIMES:
                # Resolve by prefix in both modes: exact names (with hash) hit the
                # exact branch in resolve_cache; hash-less prefixes (latent_causal)
                # glob to '<prefix>_<hash>'.
                name = (CACHE_PREFIX_NORECON[model][regime] if norecon
                        else CACHES[model][regime])
                cdir = resolve_cache(name, prefix=True)
                if cdir is None or not (cdir / 'z_physics.npy').exists():
                    print(f"  [skip] missing cache for {regime} ({name})", flush=True)
                    continue
                data[regime] = probe_cache(cdir, test_df, target, cfg['is_log'])
            if not data:
                print(f"  [skip] no caches for {model} · {target}; no figure", flush=True)
                continue
            plot(model, target, data, ceil, cfg['title'])


if __name__ == '__main__':
    main()
