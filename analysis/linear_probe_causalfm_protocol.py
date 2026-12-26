"""Linear probe on a v2 inference cache, using the causalFM protocol.

Byte-faithful port of causalFM/src/linear_probe.py:run_linear_probes so the
numbers we report can be directly compared to the values in causalFM's
linear_probe_results/.

Protocol (must NOT drift from causalFM):
  * Ridge(alpha=1.0)  — no RidgeCV, no StandardScaler. (causalFM scales only
    inside its MLP path; the ridge path consumes raw features.)
  * Fixed 80/20 train_pool / test split with rng=np.random.RandomState(42).
  * For each train_size in --train_sizes, sample `size` indices without
    replacement from the train pool, `n_repeats` times (seed=42+rep).
  * Score on the held-out 20% test set every time. R^2 + MAE + acc(<1σ);
    MAE-in-days computed via 10**y for log_Prot.
  * Target transforms:
        log_Prot  -> np.log10(Prot)   (Prot from test_index metadata, days)
        logg      -> raw catalog logg_gspphot (denormalised from BOUNDS)
        Teff      -> raw catalog teff_gspphot
    Other than log10(Prot), targets are passed through untransformed — matches
    causalFM.

Branches probed: z_physics, z_instrument, proj_physics, proj_instrument.
causalFM only probes the two emb1 branches ("physics" / "instrument"); the
proj branches are an additional MultiDESA-side check and are reported
separately. The two emb1 numbers are the apples-to-apples ones.

Per cache, writes:
  <cache>/causalfm_probe/<target>.json
  <cache>/causalfm_probe/<target>.csv
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)

from util.scalars import BOUNDS  # noqa: E402

BOUNDS_NORMALIZED_META_COLS = {
    'logg_gspphot': 'LOGG',
    'Tmag_abs':     'TMAG_ABS',
}

FEATURE_SPACES = ('z_physics', 'z_instrument', 'proj_physics', 'proj_instrument')

# Map our feature-space names to causalFM's branch convention so the
# `probe_metrics.json` we emit slots into causalFM's existing comparison tooling.
# For the V2-encoder baseline caches (infer_baselines.py: z_backbone[, z_proj])
# we map both to causalFM's `physics` slot so the comparison plot's per-model
# headline curve reads from a uniform branch name across all 5 sweep points.
CAUSALFM_BRANCH_NAMES = {
    'z_physics':       'physics',
    'z_instrument':    'instrument',
    'proj_physics':    'physics_proj',
    'proj_instrument': 'instrument_proj',
    'z_backbone':      'physics',
    'z_proj':          'physics_proj',
}


def discover_feature_spaces(cache_dir: Path) -> tuple:
    """Auto-discover which feature-space .npy files exist in the cache.

    Prefer the canonical 4-space V2 layout (z_physics + proj_*); fall back to
    the baseline layout (z_backbone[, z_proj]) for the supervised/SSL/hybrid
    caches written by `scripts/infer_baselines.py`.
    """
    canonical = [s for s in FEATURE_SPACES if (cache_dir / f'{s}.npy').exists()]
    if canonical:
        return tuple(canonical)
    fallback = []
    for name in ('z_backbone', 'z_proj'):
        if (cache_dir / f'{name}.npy').exists():
            fallback.append(name)
    if not fallback:
        raise FileNotFoundError(
            f"No feature-space .npy files in {cache_dir}; expected one of "
            f"{list(FEATURE_SPACES)} or z_backbone/z_proj"
        )
    return tuple(fallback)

TARGET_SPECS = {
    # name in causalFM       column in test_index   needs log10
    'log_Prot':  {'col': 'Prot',          'log10': True,  'positive_only': True},
    'logg':      {'col': 'logg_gspphot',  'log10': False, 'positive_only': False},
    'Teff':      {'col': 'teff_gspphot',  'log10': False, 'positive_only': False},
    # Held-out generalization targets: the models were never trained on any of
    # these (only Prot regression + sector classification). Tmag_abs is stored
    # BOUNDS-normalized in the test index → denormalized via the loop above.
    'Tmag_abs':  {'col': 'Tmag_abs',      'log10': False, 'positive_only': False},
}


# --------------------------------------------------------------------------
# IO

def load_cache(cache_dir: Path) -> dict:
    out = {
        'name': cache_dir.name,
        'dir': cache_dir,
        'metadata': json.loads((cache_dir / 'metadata.json').read_text()),
        'ids': pd.read_parquet(cache_dir / 'ids.parquet'),
    }
    spaces = discover_feature_spaces(cache_dir)
    out['_spaces'] = spaces
    for space in spaces:
        out[space] = np.load(cache_dir / f'{space}.npy')
    return out


def join_metadata(cache: dict, test_index: pd.DataFrame) -> pd.DataFrame:
    """Align test_index rows to cache rows (TIC join, first sector per TIC)."""
    ids = cache['ids'].reset_index(drop=True).copy()
    ids['_idx'] = np.arange(len(ids))

    cols = list(set(['TIC', 'Prot', 'Tmag', 'Tmag_abs',
                     'teff_gspphot', 'logg_gspphot', 'mh_gspphot']) & set(test_index.columns))
    meta = test_index[cols].copy()
    meta = meta.drop_duplicates(subset='TIC', keep='first')

    merged = ids.merge(meta, on='TIC', how='left').sort_values('_idx').reset_index(drop=True)
    assert len(merged) == len(ids), f"join lost rows: {len(merged)} vs {len(ids)}"

    # Denormalise BOUNDS-normalised columns so probe targets are in physical units
    for col, bkey in BOUNDS_NORMALIZED_META_COLS.items():
        if col in merged.columns:
            lo = BOUNDS[f'MIN_{bkey}']
            hi = BOUNDS[f'MAX_{bkey}']
            merged[col] = merged[col] * (hi - lo) + lo
    return merged


# --------------------------------------------------------------------------
# causalFM-faithful probe

def run_linear_probes(
    features: np.ndarray,
    targets: np.ndarray,
    train_sizes: List[int],
    n_repeats: int = 5,
    seed: int = 42,
    is_log: bool = False,
) -> Dict[int, List[Tuple[float, float, float, float]]]:
    """Exact port of causalFM/src/linear_probe.py:run_linear_probes (Ridge path).

    Returns scores: {size: [(r2, mae, acc_1std, mae_days), ...]}.
    """
    y = targets

    rng = np.random.RandomState(seed)
    n_total = len(features)
    idx_all = np.arange(n_total)
    rng.shuffle(idx_all)
    n_test = max(int(0.2 * n_total), 1)
    test_idx = idx_all[:n_test]
    train_pool = idx_all[n_test:]

    X_test, y_test = features[test_idx], y[test_idx]

    scores: Dict[int, List[Tuple[float, float, float, float]]] = {}
    for size in train_sizes:
        size_eff = size
        if size_eff > len(train_pool):
            size_eff = len(train_pool)
        scores[size_eff] = []
        for rep in range(n_repeats):
            rng_rep = np.random.RandomState(seed + rep)
            train_idx = rng_rep.choice(train_pool, size=size_eff, replace=False)
            X_train, y_train = features[train_idx], y[train_idx]

            clf = Ridge(alpha=1.0)
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)

            r2 = float(r2_score(y_test, y_pred))
            mae = float(mean_absolute_error(y_test, y_pred))
            mae_days = float(np.mean(np.abs(10 ** y_pred - 10 ** y_test))) if is_log else mae
            std_target = float(np.std(y_test)) if np.std(y_test) > 0 else 1.0
            acc_1std = float(np.mean(np.abs(y_pred - y_test) < std_target))
            scores[size_eff].append((r2, mae, acc_1std, mae_days))
    return scores


def summarise(scores: Dict[int, List[Tuple[float, float, float, float]]]) -> Dict:
    out = {}
    for sz, sc in scores.items():
        r2s = [s[0] for s in sc]
        maes = [s[1] for s in sc]
        accs = [s[2] for s in sc]
        days = [s[3] for s in sc]
        out[int(sz)] = {
            'r2_mean': float(np.mean(r2s)), 'r2_std': float(np.std(r2s)),
            'mae_mean': float(np.mean(maes)), 'mae_std': float(np.std(maes)),
            'acc_1std_mean': float(np.mean(accs)), 'acc_1std_std': float(np.std(accs)),
            'mae_days_mean': float(np.mean(days)), 'mae_days_std': float(np.std(days)),
        }
    return out


# --------------------------------------------------------------------------
# Main

def probe_cache(cache_dir: Path, test_index: pd.DataFrame, targets: List[str],
                train_sizes: List[int], n_repeats: int, seed: int) -> Dict:
    cache = load_cache(cache_dir)
    df_meta = join_metadata(cache, test_index)

    out_dir = cache_dir / 'causalfm_probe'
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}
    for target in targets:
        spec = TARGET_SPECS[target]
        col = spec['col']
        if col not in df_meta.columns:
            print(f"  [{target}] column {col} not in metadata; skipping")
            continue
        raw = df_meta[col].to_numpy()
        valid = np.isfinite(raw)
        if spec['positive_only']:
            valid &= raw > 0
        if spec['log10']:
            y_valid = np.log10(raw[valid])
        else:
            y_valid = raw[valid]
        print(f"  [{target}] {valid.sum()} valid samples (col={col}, log10={spec['log10']})")

        target_results = {'n_valid': int(valid.sum()), 'is_log': bool(spec['log10']),
                          'branches': {}}
        # causalFM-schema mirror: {branch: {ridge: {size: stats}}}, exactly like
        # causalFM/.../linear_probe_results/<target>/probe_metrics.json. Branch
        # names also follow causalFM convention (physics / instrument), with
        # proj_* renamed so causalFM tooling can ingest them too.
        causalfm_schema: dict = {}
        rows = []
        for space in cache['_spaces']:
            X = cache[space][valid]
            print(f"    [{space}] X={X.shape}", flush=True)
            scores = run_linear_probes(X, y_valid, train_sizes,
                                       n_repeats=n_repeats, seed=seed,
                                       is_log=spec['log10'])
            summary = summarise(scores)
            target_results['branches'][space] = summary
            for sz, agg in summary.items():
                rows.append({
                    'space': space, 'train_size': sz,
                    'r2_mean': agg['r2_mean'], 'r2_std': agg['r2_std'],
                    'mae_mean': agg['mae_mean'], 'mae_std': agg['mae_std'],
                    'acc_1std_mean': agg['acc_1std_mean'],
                    'mae_days_mean': agg['mae_days_mean'],
                })
                print(f"      N={sz:>6d}  R2={agg['r2_mean']:+.4f}±{agg['r2_std']:.4f}  "
                      f"MAE={agg['mae_mean']:.4f}  Acc(<1σ)={agg['acc_1std_mean']:.3f}",
                      flush=True)
        all_results[target] = target_results
        pd.DataFrame(rows).to_csv(out_dir / f'{target}.csv', index=False)
        (out_dir / f'{target}.json').write_text(json.dumps(target_results, indent=2))
        # causalFM-compatible probe_metrics.json at <cache>/causalfm_probe/<target>/
        for space, summary in target_results['branches'].items():
            branch_name = CAUSALFM_BRANCH_NAMES.get(space, space)
            causalfm_schema[branch_name] = {'ridge': {str(k): v for k, v in summary.items()}}
        target_subdir = out_dir / target
        target_subdir.mkdir(parents=True, exist_ok=True)
        (target_subdir / 'probe_metrics.json').write_text(
            json.dumps(causalfm_schema, indent=2))

    meta_out = {
        'cache': str(cache_dir),
        'cache_name': cache_dir.name,
        'checkpoint': cache['metadata'].get('checkpoint_path'),
        'checkpoint_hash': cache['metadata'].get('checkpoint_hash'),
        'exp_name': cache['metadata'].get('exp_name'),
        'n_samples_cache': len(cache['ids']),
        'train_sizes': train_sizes,
        'n_repeats': n_repeats,
        'seed': seed,
        'targets': all_results,
    }
    (out_dir / 'summary.json').write_text(json.dumps(meta_out, indent=2))
    print(f"  wrote {out_dir / 'summary.json'}")
    return meta_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True, help='Path to v2 inference cache dir.')
    ap.add_argument('--test_index', required=True, help='Pickled test-set DataFrame.')
    ap.add_argument('--targets', nargs='+', default=['log_Prot', 'logg', 'Teff'])
    ap.add_argument('--train_sizes', type=int, nargs='+',
                    default=[500, 1000, 5000, 10000, 25000])
    ap.add_argument('--n_repeats', type=int, default=5)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    print(f"Loading test index: {args.test_index}")
    test_df = pd.read_pickle(args.test_index)
    print(f"  {len(test_df)} rows")

    print(f"Probing cache: {args.cache}")
    probe_cache(Path(args.cache), test_df, args.targets,
                train_sizes=list(args.train_sizes),
                n_repeats=args.n_repeats, seed=args.seed)


if __name__ == '__main__':
    main()
