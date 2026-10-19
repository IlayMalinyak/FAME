from __future__ import annotations
import os
# os.system("pip install astropy statsmodels umap-learn seaborn transformers")
# Note: mamba-ssm installation is slow and optional - model falls back to LSTM
# IMPORTANT: If packages are missing, install them in your container build instead of runtime
import torch
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader, Subset
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import OneCycleLR, CosineAnnealingLR
from astropy.io import fits
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import matplotlib as mpl
import yaml
import json
from collections import OrderedDict
import datetime
import warnings
import random
from astropy.io import ascii
from tqdm import tqdm
warnings.filterwarnings('ignore', category=RuntimeWarning)

import sys
from os import path
ROOT_DIR = path.dirname(path.dirname(path.abspath(__file__)))
sys.path.append(ROOT_DIR)
print("running from ", ROOT_DIR) 

from transforms.transforms import *
from dataset.dataset import (
    LightCurveDataset,
    NeighborPairLightCurveDataset,
    ChronosLightCurveDataset,
    chronos_collate_fn,
)
from nn.astroconf import Astroconformer
from nn.models import *
from nn.lc_models import Chronos2LightCurveEncoder, ChronosSimSiam, ChronosForecastModel, DualFormerSimSiam
from nn.spectra_models import *
from nn.train import *
from nn.utils import init_model, load_checkpoints_ddp, load_scheduler
from nn.scheduler import WarmupScheduler
from nn.optim import QuantileLoss, CQR
from util.utils import *
from util.scalars import *
from util.plot_training import run_training_diagnostics
from util.plot_transform_steps import plot_real_lightcurve_transforms
from postprocess.unimodal import postprocess_lightcurve

MODELS = {'DoubleInputRegressor': DoubleInputRegressor,
 'ContrastiveViT': ContrastiveViT, 'ACFContrastiveViT': ACFContrastiveViT,
 'MambaConformerSimSiam': MambaConformerSimSiam}


# The cached dataframe (tess_df_cached.pkl) stores absolute HDF5 paths from
# the original cluster, where data lived under /home/ilay.kamai/work. On the
# new cluster the same data is mounted at /home/ilay.kamai/work, so
# every cached path needs the prefix rewritten before h5py.File() will
# succeed. _dp() and the remap in get_dfs() do that rewrite.
_DATA_ROOT_OLD = '/home/ilay.kamai/work'         # prefix in cached pkl paths
_DATA_ROOT = os.environ.get('TESS_DATA_ROOT', '/home/ilay.kamai/work')
_DATA_ROOT_DEFAULT = _DATA_ROOT_OLD              # source for the remap


def _dp(p: str) -> str:
    """Remap a hardcoded /home/ilay.kamai/work path to TESS_DATA_ROOT."""
    if isinstance(p, str) and p.startswith(_DATA_ROOT_DEFAULT):
        return _DATA_ROOT + p[len(_DATA_ROOT_DEFAULT):]
    return p


def read_df_cache(path: str):
    """Load a cached dataframe, preferring a .parquet twin over the .pkl.

    These caches were pickled under numpy 2.x. Any interpreter that resolves an
    older numpy first (user-site installs shadow the container's; the AION pins
    downgrade ~/.local to numpy 1.26 / pandas 2.1) cannot unpickle them - it
    dies with `No module named 'numpy._core.numeric'` before a single batch is
    read. Parquet carries no module references, so the twin loads under either
    numpy. Rebuild a twin with scripts/build_df_parquet_twins.py.
    """
    twin = os.path.splitext(path)[0] + '.parquet'
    if os.path.exists(twin):
        df = pd.read_parquet(twin)
        # parquet hands a pickled list-of-dicts back as an ndarray. Values are
        # identical, but restore the list so the twin is a strict drop-in for
        # any consumer that type-checks (tess_paths is the one such column).
        for c in df.columns:
            if df[c].dtype == object:
                first = next((v for v in df[c].to_numpy() if v is not None), None)
                if isinstance(first, np.ndarray):
                    df[c] = df[c].apply(
                        lambda v: v.tolist() if isinstance(v, np.ndarray) else v)
        return df
    print(f"[df-cache] no parquet twin for {os.path.basename(path)}; falling "
          "back to the pickle (breaks under numpy < 2 - see "
          "scripts/build_df_parquet_twins.py)")
    return pd.read_pickle(path)

# BOUNDS = {"MAX_PROT": 70, "MIN_PROT": 0, "MAX_LOGG" : 5.0, "MIN_LOGG" : 0,
#  "MAX_TMAG": 10, "MIN_TMAG": -7, "MAX_KMAG": 10, "MIN_KMAG": -7}

def plot_dataset_samples(dataset, n_samples):
    channels_names = ['Flux', 'Flux (mag norm)', 'ACF', 'FFT']
    for i in range(n_samples):
        data = dataset[i]
        x1, x2, y, mask1, mask2, final_info = data
        time = final_info['time']
        time = time - time[0]
        print(time.shape, x1.shape)
        fig, axes =plt.subplots(4,2, figsize=(16,9))
        for j in range(4):
            axes[j,0].plot(time, x1[j])
            axes[j,1].plot(time, x2[j])
            axes[j,0].set_ylim(-3, 3)
            axes[j,1].set_ylim(-3, 3)
            axes[j,0].set_ylabel(channels_names[j])
        fig.suptitle(f'TIC {final_info['ID']}, Prot: {final_info['Prot']*BOUNDS['MAX_PROT']:.2f}')
        plt.tight_layout()
        plt.savefig(_dp(f'/home/ilay.kamai/work/MultiDESA/images/example_tess_{i}.png'))
        plt.close()

def priority_merge_prot(dataframes, target_df):
    """
    Merge 'Prot' values from multiple dataframes into target dataframe in priority order,
    using 'KID' as the merge key. Much more efficient implementation.
    
    Args:
        dataframes: List of dataframes, each containing 'Prot' and 'KID' columns (in decreasing priority order)
        target_df: Target dataframe to merge 'Prot' values into (must contain 'KID' column)
    
    Returns:
        DataFrame with aggregated 'Prot' values merged into target_df
    """
    # Create a copy of the target dataframe
    result = target_df.copy()
    
    # Create an empty dataframe with just KID and Prot columns
    prot_values = pd.DataFrame({'KID': [], 'Prot': [], 'Prot_ref': []})
    
    # Process dataframes in priority order
    for df in dataframes:
        print(f"Processing dataframe with {len(df)} rows. currently have {len(prot_values)} prot values")
        # Extract just the KID and Prot columns
        current = df[['KID', 'Prot', 'Prot_ref']].copy()
        
        # Only add keys that aren't already in our prot_values dataframe
        missing_keys = current[~current['KID'].isin(prot_values['KID'])]
        
        # Concatenate with existing values
        prot_values = pd.concat([prot_values, missing_keys])
    
    # Merge the aggregated Prot values into the result dataframe
    result = result.merge(prot_values, on='KID', how='left')
    
    return result

def consistency_merge_prot(dataframes, target_df, tolerance=0.2, min_sources=2):
    """
    Merge Prot values by keeping only stars where at least `min_sources` catalogs
    agree within `tolerance`. Agreement is defined as relative difference less than
    or equal to `tolerance` with respect to the smaller absolute period.
    
    Args:
        dataframes: List of dataframes containing 'KID', 'Prot', 'Prot_ref'
        target_df: Dataframe providing the master list of KIDs
        tolerance: Allowed fractional difference (e.g., 0.2 for 20%)
        min_sources: Minimum number of agreeing catalogs required
    
    Returns:
        DataFrame containing only rows whose Prot estimates meet the agreement rule.
    """
    if not dataframes:
        warnings.warn("No period dataframes provided; returning empty merge.")
        return target_df.iloc[0:0]
    
    result = target_df.copy()
    prot_frames = []
    for df in dataframes:
        if 'Prot' not in df or 'KID' not in df:
            continue
        subset = df[['KID', 'Prot', 'Prot_ref']].dropna(subset=['KID', 'Prot']).copy()
        prot_frames.append(subset)
    
    if not prot_frames:
        warnings.warn("Period dataframes missing required columns; returning empty merge.")
        return result.iloc[0:0]
    
    combined = pd.concat(prot_frames, ignore_index=True)
    combined['KID'] = combined['KID'].astype(int)
    
    consistent_entries = []
    
    def is_consistent(a, b):
        denom = max(min(abs(a), abs(b)), 1e-8)
        return abs(a - b) / denom <= tolerance
    
    grouped = combined.groupby('KID')
    for kid, rows in grouped:
        records = rows.to_dict('records')
        consistent_subset = None
        for idx, rec in enumerate(records):
            subset = [rec]
            for jdx, other in enumerate(records):
                if idx == jdx:
                    continue
                if is_consistent(rec['Prot'], other['Prot']):
                    subset.append(other)
            if len(subset) >= min_sources:
                consistent_subset = subset
                break
        if not consistent_subset:
            continue
        prot_vals = [item['Prot'] for item in consistent_subset]
        refs = sorted({item['Prot_ref'] for item in consistent_subset})
        consistent_entries.append({
            'KID': kid,
            'Prot': float(np.mean(prot_vals)),
            'Prot_ref': ';'.join(refs),
            'Prot_n_sources': len(consistent_subset),
        })
    
    consistent_df = pd.DataFrame(consistent_entries)
    if consistent_df.empty:
        warnings.warn("No consistent Prot measurements found with current tolerance.")
        return result.iloc[0:0]
    
    merged = result.merge(consistent_df, on='KID', how='left')
    print(f"Consistency merge retained {len(merged)} samples out of {len(result)} total.")
    return merged

def get_prot_dfs():
    lightpred_df = pd.read_csv(_dp('/home/ilay.kamai/work/lightPred/tables/kepler_predictions_clean_seg_0_1_2_median.csv'))
    lightpred_df['Prot_ref'] = 'lightpred'
    lightpred_df.rename(columns={'predicted period': 'Prot'}, inplace=True)

    santos_df = pd.read_csv(_dp('/home/ilay.kamai/work/lightPred/tables/santos_periods_19_21.csv'), low_memory=False)
    santos_df['Prot_ref'] = 'santos'
    mcq14_df = pd.read_csv(_dp('/home/ilay.kamai/work/lightPred/tables/Table_1_Periodic.txt'))
    mcq14_df['Prot_ref'] = 'mcq14'
    reinhold_df = pd.read_csv(_dp('/home/ilay.kamai/work/lightPred/tables/reinhold2023.csv'), low_memory=False)
    reinhold_df['Prot_ref'] = 'reinhold'

    p_dfs = [lightpred_df, santos_df, mcq14_df, reinhold_df]
    return p_dfs

def get_variability_classes(df):
    # Create mapping dictionary for high-count classes (>50)
    high_count_classes = df['photometric_variability_class'].value_counts()
    high_count_classes = high_count_classes[high_count_classes > 50]

    # Create string to class mapping
    class_mapping = {}
    for i, class_name in enumerate(high_count_classes.index):
        class_mapping[class_name] = i

    # Add EB class from Flag_EB_Kepler
    # class_mapping['EB'] = len(class_mapping)  # Next available class number
    class_mapping['OTHER'] = len(class_mapping)  # For low-count classes

    print("Class mapping dictionary:")
    print(class_mapping)

    # Create the new classification column
    def assign_class(row):
        photo_class = row['photometric_variability_class']
        
        # Explicit NaN check
        if pd.isna(photo_class) or photo_class is None:
            return np.nan
        
        # Check if it's in high-count classes
        if photo_class in class_mapping:
            return class_mapping[photo_class]
        
        # Default to OTHER for any unrecognized class
        return class_mapping['OTHER']

    # Apply the classification
    df['var_class'] = df.apply(assign_class, axis=1)

    # Display results
    print("\nNew class distribution:")
    print(df['var_class'].value_counts().sort_index())
    print("max var class: ", df['var_class'].max())

    # Create reverse mapping for interpretation
    reverse_mapping = {v: k for k, v in class_mapping.items()}
    print("\nReverse mapping (class number -> class name):")
    print(reverse_mapping)
    return df, reverse_mapping

def plot_distributions(df, out_dir=_dp('/home/ilay.kamai/work/MultiDESA/images')):
    os.makedirs(out_dir, exist_ok=True)
    for col in ['Prot', 'Tmag', 'logg_gspphot']:
        if col in df.columns:
            data = df[col].dropna()
            if col == 'Prot':
                data = np.log10(data)
            if len(data) > 0:
                plt.figure(figsize=(8, 6))
                plt.hist(data, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
                plt.xlabel(col)
                plt.ylabel('Count')
                plt.title(f'Distribution of {col} before normalization')
                plt.tight_layout()
                plt.savefig(os.path.join(out_dir, f'{col}_raw_hist.png'))
                plt.close()
                print(f"Saved {col} distribution plot to {out_dir}")

def _dfs_cache_key(filter_df, n_samples, split_seed):
    return (f"dfs_seed{split_seed}_filter{int(bool(filter_df))}"
            f"_n{n_samples if n_samples else 'all'}")


def _load_dfs_cache(cache_dir, key):
    """Load a previously materialized (train, val, test, cls_dict) from parquet.

    get_dfs() spends most of its wall time in consistency_merge_prot(), a pure-Python
    double loop over every KID group; its result depends only on split_seed, so a run
    that calls get_dfs N times pays that cost N times for an identical answer. Opt in
    with TESS_DFS_CACHE=<dir>. Unset (the default) -> this never fires and behavior is
    byte-identical. Parquet, not pickle, so the twin loads under either numpy
    (see read_df_cache).
    """
    import json as _json
    meta_p = os.path.join(cache_dir, f"{key}_meta.json")
    if not os.path.exists(meta_p):
        return None
    try:
        with open(meta_p) as f:
            meta = _json.load(f)
        if meta.get('data_root') != _DATA_ROOT:
            print(f"[dfs-cache] IGNORING {key}: built for data_root "
                  f"{meta.get('data_root')} != {_DATA_ROOT}")
            return None
        parts = []
        for split in ('train', 'val', 'test'):
            p = os.path.join(cache_dir, f"{key}_{split}.parquet")
            if not os.path.exists(p):
                return None
            parts.append(pd.read_parquet(p))
        if [len(d) for d in parts] != meta['sizes']:
            print(f"[dfs-cache] IGNORING {key}: size mismatch "
                  f"{[len(d) for d in parts]} != {meta['sizes']}")
            return None
        # get_variability_classes returns INT keys (class number -> class name);
        # json stringifies them, so coerce back or the twin is not a drop-in.
        cls_dict = {(int(k) if str(k).lstrip('-').isdigit() else k): v
                    for k, v in meta['cls_dict'].items()}
        print(f"[dfs-cache] HIT {key}: train {len(parts[0])} / val {len(parts[1])} / "
              f"test {len(parts[2])} (skipped the catalog merges)")
        return parts[0], parts[1], parts[2], cls_dict
    except Exception as e:
        print(f"[dfs-cache] IGNORING {key}: {type(e).__name__}: {e}")
        return None


def _save_dfs_cache(cache_dir, key, train_df, val_df, test_df, cls_dict):
    """Write the cache atomically (temp + os.replace) so a second process racing on
    the same directory can never read a half-written parquet."""
    import json as _json
    try:
        os.makedirs(cache_dir, exist_ok=True)
        for split, d in (('train', train_df), ('val', val_df), ('test', test_df)):
            final = os.path.join(cache_dir, f"{key}_{split}.parquet")
            tmp = f"{final}.tmp{os.getpid()}"
            d.to_parquet(tmp, index=True)
            os.replace(tmp, final)
        meta = {'data_root': _DATA_ROOT,
                'sizes': [len(train_df), len(val_df), len(test_df)],
                'cls_dict': {str(k): v for k, v in (cls_dict or {}).items()}}
        final = os.path.join(cache_dir, f"{key}_meta.json")
        tmp = f"{final}.tmp{os.getpid()}"
        with open(tmp, 'w') as f:
            _json.dump(meta, f, indent=2)
        os.replace(tmp, final)
        print(f"[dfs-cache] WROTE {key} -> {cache_dir}")
    except Exception as e:
        print(f"[dfs-cache] failed to write {key}: {type(e).__name__}: {e}")


def get_dfs(filter_df=True, n_samples=None, split_seed=1234):
    # Optional materialized-split cache — see _load_dfs_cache. Off unless
    # TESS_DFS_CACHE is set, so every existing caller is unaffected.
    _dfs_cache_dir = os.environ.get('TESS_DFS_CACHE')
    _dfs_key = _dfs_cache_key(filter_df, n_samples, split_seed)
    if _dfs_cache_dir:
        _hit = _load_dfs_cache(_dfs_cache_dir, _dfs_key)
        if _hit is not None:
            return _hit
    # Load HDF5 Index
    print("Loading TESS HDF5 index...")
    # Load HDF5 Index with Caching
    print("Loading TESS HDF5 index...")
    hdf5_index_path = _dp('/home/ilay.kamai/work/tess/catalogs/tess_hdf5_index_enriched.csv')
    cache_path = _dp('/home/ilay.kamai/work/tess/catalogs/tess_df_cached.pkl')

    if os.path.exists(cache_path):
        print(f"Loading cached dataframe from {cache_path}...")
        tess_df = read_df_cache(cache_path)
        # The cached pickle stores absolute HDF5 paths from the original cluster.
        # Remap them to TESS_DATA_ROOT if it's been overridden.
        if _DATA_ROOT != _DATA_ROOT_DEFAULT and 'tess_paths' in tess_df.columns:
            print(f"Remapping cached tess_paths {_DATA_ROOT_DEFAULT} -> {_DATA_ROOT}")
            tess_df['tess_paths'] = tess_df['tess_paths'].astype(str).str.replace(
                _DATA_ROOT_DEFAULT, _DATA_ROOT, regex=False
            )
    else:
        print("Cache not found. Processing HDF5 index (this may take a while)...")
        if not os.path.exists(hdf5_index_path):
            raise FileNotFoundError(f"HDF5 index not found at {hdf5_index_path}")
    
        tess_df = pd.read_csv(hdf5_index_path)
    
        # Rename for compatibility
        tess_df.rename(columns={'TIC_ID': 'TIC', 'gaia_dr3_id': 'GaiaDR3'}, inplace=True)
    
        # Create tess_paths (JSON list of dicts)
        # Group by TIC and aggregate file pointers
        print("Grouping HDF5 index by TIC...")
        def create_json_paths(group):
            paths = []
            for _, row in group.iterrows():
                paths.append({
                    'path': row['file_path'],
                    'idx': int(row['row_idx']),
                    'sector': int(row['sector'])
                })
            return json.dumps(paths)

        # # Use GaiaDR3 as primary key for initial merge
        tess_agg = tess_df.groupby('TIC').apply(create_json_paths, include_groups=False).reset_index(name='tess_paths')
    
        # tess_agg now has [TIC, tess_paths]
    
        # Get Gaia ID for each TIC (taking the first one found)
        unique_ids = tess_df[['TIC', 'GaiaDR3', 'parallax', 
        'parallax_error', 'pmra', 'pmdec', 'ruwe', 'teff_gspphot',
         'logg_gspphot', 'mh_gspphot', 'distance_gspphot', 'ag_gspphot']].drop_duplicates('TIC')
        tess_df = tess_agg.merge(unique_ids, on='TIC')
        print("final tess df shape: ", tess_df.shape)
        
        print(f"Saving processed dataframe to cache: {cache_path}")
        tess_df.to_pickle(cache_path)
    
    # Load Catalogs
    # berger_cat = pd.read_csv(_dp('/home/ilay.kamai/work/lightPred/tables/berger_catalog_full.csv'))
    godoy_rivera = pd.read_csv(_dp('/home/ilay.kamai/work/lightPred/tables/GodoyRivera25_TableA1.csv'), low_memory=False)
    
    # Process GodoyRivera
    godoy_rivera, cls_dict = get_variability_classes(godoy_rivera)
    godoy_rivera.rename(columns={'KIC':'KID'}, inplace=True)
    
    # print("Merging with Godoy-Rivera catalog...")
    tess_df['GaiaDR3'] = pd.to_numeric(tess_df['GaiaDR3'], errors='coerce')
    godoy_rivera['GaiaDR3'] = pd.to_numeric(godoy_rivera['GaiaDR3'], errors='coerce')
    
    # Merge to get KID
    tess_df = tess_df.merge(godoy_rivera[['GaiaDR3', 'KID']], on='GaiaDR3', how='left')

    var_df = pd.read_csv(_dp('/home/ilay.kamai/work/tess/catalogs/tess_variables_Gao_2025.csv'))
    var_df.rename(columns={'ID':'TIC'}, inplace=True)
    tess_df = tess_df.merge(var_df[['TIC', 'Type']], on='TIC', how='left')
    print("number of variables: ", len(tess_df[tess_df['Type'].notna()]))
    tess_df.rename(columns={'Type':'target_Type'}, inplace=True)
    

    # Now we have KID, we can merge with Berger and others if needed
    tess_df['ID'] = tess_df['TIC'] # use TIC as ID for now, or KID? user said "KID would come from this merge"
    print("distance nans: ", tess_df['distance_gspphot'].isna().sum())
    print("parallax nans: ", tess_df['parallax'].isna().sum())

    fallback_dist = np.where(
    tess_df['parallax'] > 0,       # Condition: Parallax must be positive
    1000.0 / tess_df['parallax'],  # True: Calculate Distance
    np.nan                         # False: Set to NaN
    )

    # 2. Fill the NaNs in 'distance_gspphot' with 'fallback_dist'
    tess_df['distance_gspphot'] = tess_df['distance_gspphot'].fillna(
        pd.Series(fallback_dist, index=tess_df.index)
    )
    tess_df.loc[tess_df['distance_gspphot'] > 20000, 'distance_gspphot'] = 20000

    valid_mask = (tess_df['distance_gspphot'] > 0) & (tess_df['distance_gspphot'] < 20000)
    clean_median = tess_df.loc[valid_mask, 'distance_gspphot'].median()

    # --- Verification ---
    print("\nAFTER FILLING:")
    print("distance nans: ", tess_df['distance_gspphot'].isna().sum())
        
    # Add data_file_path for compatibility (alias tess_paths)
    tess_df['data_file_path'] = tess_df['tess_paths']

    p_dfs = get_prot_dfs()
    
    tess_df = consistency_merge_prot(p_dfs, tess_df, tolerance=0.2, min_sources=2)
    # kepler_df = priority_merge_prot(p_dfs, kepler_df)

    # kepler_df = kepler_df[kepler_df['Prot'].notna()] # only for Prot focus

    print("Prot not nans: ", tess_df['Prot'].notna().sum())

    clusters_prot = ascii.read(_dp('/home/ilay.kamai/work/lightPred/tables/chronoflow2025.txt')).to_pandas()
    clusters_prot.rename(columns={'Prot':'Prot_cluster'}, inplace=True)
    tess_df = tess_df.merge(clusters_prot, on='GaiaDR3', how='left')
    tess_df['Prot'] = tess_df['Prot'].fillna(tess_df['Prot_cluster'])
    print("Prot not nans after clusters: ", tess_df['Prot'].notna().sum())

    tars_df = pd.read_feather(_dp("/home/ilay.kamai/work/tess/catalogs/TARS.feather"))
    tars_df.rename(columns={'TICID':'TIC', 'adopted_period':'TARS_Prot', 'adopted_period_unc':'TARS_Prot_err'}, inplace=True)
    # Only merge the columns we need from TARS to avoid duplicates (Tmag, parallax, etc.)
    tars_merge_cols = ['TIC', 'TARS_Prot', 'TARS_Prot_err']
    tess_df = tess_df.merge(tars_df[tars_merge_cols], on='TIC', how='left')
    tess_df['Prot'] = tess_df['Prot'].fillna(tess_df['TARS_Prot'])
    print("Prot not nans after TARS: ", tess_df['Prot'].notna().sum())
    
    plot_distributions(tess_df)

    # Filter out stars with Prot=NaN. only for prot_filter experiments
    # tess_df = tess_df[tess_df['Prot'].notna()] 
    
    print("total number of samples: ", len(tess_df))
    print(tess_df.columns)
    print(tess_df['data_file_path'])

    # Compute Absolute Magnitude (must happen before BOUNDS normalization).
    if 'Tmag' in tess_df.columns and 'distance_gspphot' in tess_df.columns:
        valid_dist = tess_df['distance_gspphot'] > 0
        tess_df.loc[valid_dist, 'Tmag_abs'] = tess_df.loc[valid_dist, 'Tmag'] - 5 * np.log10(tess_df.loc[valid_dist, 'distance_gspphot']) + 5
        tess_df.loc[~valid_dist, 'Tmag_abs'] = np.nan
    else:
        tess_df['Tmag_abs'] = np.nan

    # BOUNDS normalization. Prot is intentionally NOT normalized here:
    # the dataset applies log10(Prot) per sample to match causalFM's
    # data/dataset_tess.py:531-536 (`label_val = np.log10(raw_prot)`).
    print("Parameter value ranges after normalization:")
    norm_cols = {
        'logg_gspphot': 'LOGG',
        'Tmag_abs':     'TMAG_ABS',
    }
    for col, bkey in norm_cols.items():
        if col in tess_df.columns:
            lo, hi = BOUNDS[f'MIN_{bkey}'], BOUNDS[f'MAX_{bkey}']
            tess_df[col] = (tess_df[col] - lo) / (hi - lo)
            print(f"{col}: {tess_df[col].min():.3f} to {tess_df[col].max():.3f}, NaNs: {tess_df[col].isna().sum()}")

    print("before split: ", len(tess_df))

    print(f"train/val/test split seed: {split_seed}")
    train_df, test_df = train_test_split(tess_df, test_size=0.2, random_state=split_seed)
    val_df, test_df = train_test_split(test_df, test_size=0.5, random_state=split_seed)
    print("variables in train/val/test: ",
     len(train_df[train_df['target_Type'].notna()]),
      len(val_df[val_df['target_Type'].notna()]),
     len(test_df[test_df['target_Type'].notna()]))
    print(train_df['target_Type'])
    if _dfs_cache_dir:
        _save_dfs_cache(_dfs_cache_dir, _dfs_key, train_df, val_df, test_df, cls_dict)
    return train_df, val_df, test_df, cls_dict


def compute_dataset_maxstd(df, npy_path, sample_limit=512):
    """
    Estimate the maximum standard deviation across a subset of the dataset before preprocessing.
    """
    if df is None or len(df) == 0:
        return 1.0
    sample_limit = max(1, int(sample_limit)) if sample_limit else len(df)
    max_std = None
    evaluated = 0

    for _, row in df.iterrows():
        if npy_path and str(npy_path).lower() != "none":
            file_path = os.path.join(npy_path, f"{int(row['ID'])}.npy")
            if not os.path.exists(file_path):
                continue
            try:
                flux = np.load(file_path)
            except Exception as exc:
                print(f"[maxstd] Failed to load {file_path}: {exc}")
                continue
        else:
            # Fallback: skip if we do not have numpy cache (reading FITS repeatedly is expensive)
            continue

        flux = np.asarray(flux).astype(np.float64).flatten()
        flux = flux[np.isfinite(flux)]
        if flux.size == 0:
            continue
        std_val = float(np.std(flux, ddof=1)) if flux.size > 1 else float(np.abs(flux[0]))
        max_std = std_val if (max_std is None or std_val > max_std) else max_std
        evaluated += 1
        if evaluated >= sample_limit:
            break

    if max_std is None:
        print("[maxstd] No valid samples found. Falling back to 1.0")
        return 1.0

    print(f"[maxstd] Computed max std {max_std:.6f} from {evaluated} samples")
    return max_std


def get_dataset(df, transforms, acf_transforms, args, resampler=None):
    dataset_cls = (
        NeighborPairLightCurveDataset if getattr(args, "pair_with_neighbors", False) else LightCurveDataset
    )
    kwargs = dict(
        df=df,
        transforms=transforms,
        target_transforms=transforms,
        acf_transforms=acf_transforms,
        npy_path=args.npy_path,
        seq_len=args.seq_len,
        use_acf=args.use_acf,
        use_fft=args.use_fft,
        labels=args.prediction_labels,
        dims=args.dims,
        acf_length=args.acf_length,
        crop_type=getattr(args, "crop_type", "non_overlap"),
        gap_threshold_days=args.gap_threshold_days,          # Time gap threshold
        min_sector_length=args.min_sector_length,
        pre_crop_transforms=resampler, # [NEW] Pass the resampler (or None)
    )
    if dataset_cls is NeighborPairLightCurveDataset:
        kwargs.update(
            pair_columns=getattr(args, "neighbor_pair_columns", None),
            neighbor_metric=getattr(args, "neighbor_pair_metric", "euclidean"),
            normalize_features=getattr(args, "neighbor_pair_normalize", True),
        )
    return dataset_cls(**kwargs)


def get_chronos_dataset(df, transforms, args):
    dataset_cls = (
        ChronosNeighborLightCurveDataset if getattr(args, "pair_with_neighbors", False) else ChronosLightCurveDataset
    )
    kwargs = dict(
        df=df,
        npy_path=args.npy_path,
        transforms=transforms,
        seq_len=args.seq_len,
        meta_labels=getattr(args, 'meta_labels', []),
        include_fft=args.use_fft,
        include_acf=args.use_acf,
        labels=args.prediction_labels if hasattr(args, 'prediction_labels') else None,
        forecast_length=getattr(args, 'forecast_length', 0),
    )
    if dataset_cls is ChronosNeighborLightCurveDataset:
        kwargs.update(
            pair_columns=getattr(args, "neighbor_pair_columns", None),
            neighbor_metric=getattr(args, "neighbor_pair_metric", "euclidean"),
            normalize_features=getattr(args, "neighbor_pair_normalize", True),
        )
    return dataset_cls(**kwargs)

def get_model(args, args_dir):

    using_vicreg = args.ssl_method == 'vicreg'

    if 'ContrastiveViT' in args.model_name:
        model_args = Container(**yaml.safe_load(open(args_dir, 'r'))[f'{args.model_name}'])
        assert model_args.meta_dim == len(args.meta_labels), 'inconsistent meta dims'
        conformer_args = Container(**yaml.safe_load(open(args_dir, 'r'))['Conformer'])
        if 'ACF' in args.model_name:
            cnn_args = Container(**yaml.safe_load(open(args_dir, 'r'))['CNNEncoder'])
            model = MODELS[args.model_name](model_args, transformer_args=conformer_args, cnn_args=cnn_args)
        else:
            model = MODELS[args.model_name](model_args, transformer_args=conformer_args)
        model = init_model(model, model_args)
        model_args = {'model_args': model_args.__dict__,
                    'conformer_args': conformer_args.__dict__,}
        return model, model_args

    elif args.model_name == 'MambaConformerSimSiam':
        model_args = Container(**yaml.safe_load(open(args_dir, 'r'))[args.model_name])
        if args.cls_idx != 'None':
            if len(args.prediction_labels) > args.cls_idx:
                model_args.num_cls = len(args.cls_dict)
        model = MODELS[args.model_name](model_args)
        model = init_model(model, model_args)

    elif args.model_name == 'ChronosLC':
        model_args_dict = yaml.safe_load(open(args_dir, 'r'))[args.model_name]
        model_args = Container(**model_args_dict)
        backbone = Chronos2LightCurveEncoder(model_args)
        model = MultiTaskSimSiam(backbone, model_args)
        return model, {'model_args': model_args.__dict__}

    elif args.model_name == 'ChronosForecast':
        model_args_dict = yaml.safe_load(open(args_dir, 'r'))[args.model_name]
        model_args = Container(**model_args_dict)
        model = ChronosForecastModel(model_args)
        return model, {'model_args': model_args.__dict__}

    elif args.model_name == 'DoubleInputRegressor':
        model_args =  Container(**yaml.safe_load(open(args_dir, 'r'))[args.model_name])
        if args.cls_idx != 'None':
            if len(args.prediction_labels) > args.cls_idx:
                model_args.num_cls = len(args.cls_dict)
        cnn_args = Container(**yaml.safe_load(open(args_dir, 'r'))['CNNEncoder'])
        astroconf_args = Container(**yaml.safe_load(open(args_dir, 'r'))['AstroConformer'])
        conformer_args = Container(**yaml.safe_load(open(args_dir, 'r'))['Conformer'])
        light_encoder1 = CNNEncoder(cnn_args)
        light_encoder2 = Astroconformer(astroconf_args)
        light_encoder2 = init_model(light_encoder2, astroconf_args)

        head_size = conformer_args.encoder_dim // conformer_args.num_heads
        rotary_ndims = int(head_size * 0.5)
        pe = RotaryEmbedding(rotary_ndims)
        mixer = ConformerEncoder(conformer_args)
        backbone = DoubleInputRegressor(light_encoder1, light_encoder2, model_args, mixer=mixer, rope=pe)
        ssl_method = getattr(args, 'ssl_method', 'contrastive')
        if ssl_method == 'vicreg' or using_vicreg:
             model = MultiTaskVicReg(backbone, model_args)
        elif ssl_method == 'dualformer':
            dualformer_args = Container(**yaml.safe_load(open(args_dir, 'r'))['DualFormerLC'])
            for attr in ['prediction_labels', 'meta_labels', 'num_cls']:
                if hasattr(model_args, attr) and not hasattr(dualformer_args, attr):
                    setattr(dualformer_args, attr, getattr(model_args, attr))
            model = DualFormerSimSiam(backbone, dualformer_args)
        else:
             model = MultiTaskSimSiam(backbone, model_args)
        model = init_model(model, model_args)

    elif args.model_name == 'MultiEncoder':
        model_args =  Container(**yaml.safe_load(open(args_dir, 'r'))[args.model_name])
        conformer_args = Container(**yaml.safe_load(open(args_dir, 'r'))['Conformer'])
        if args.cls_idx != 'None':
            if len(args.prediction_labels) > args.cls_idx:
                model_args.num_cls = len(args.cls_dict)
        backbone = MultiEncoder(model_args, conformer_args)
        model = MultiTaskSimSiam(backbone, model_args)
        model = init_model(model, model_args)
    else:
        raise NotImplementedError

    return model, model_args

def tess_collate_fn(batch):
    """Custom collate function for Kepler dataset with ACF targets"""
    x1_batch, x2_batch, y_batch, mask1_batch, mask2_batch, info_batch = zip(*batch)
    
    # Stack tensors
    x1_batch = torch.stack(x1_batch)
    x2_batch = torch.stack(x2_batch)
    y_batch = torch.stack(y_batch)
    
    # Handle masks (may be None)
    if mask1_batch[0] is not None:
        mask1_batch = torch.stack(mask1_batch)
    else:
        mask1_batch = None
        
    if mask2_batch[0] is not None:
        mask2_batch = torch.stack(mask2_batch)
    else:
        mask2_batch = None
    
    # Extract ACF targets from info
    acf_targets = []
    for info in info_batch:
        if 'acf_target' in info:
            acf_targets.append(info['acf_target'])
        else:
            # Create dummy ACF target if missing
            acf_targets.append(torch.zeros(34560))
    
    acf_targets = torch.stack(acf_targets)
    
    # [NEW] Extract and stack time arrays with robust padding/trimming
    target_len1 = x1_batch.shape[-1]
    target_len2 = x2_batch.shape[-1]
    time1_list = []
    time2_list = []
    for info in info_batch:
        # time1
        t1 = None
        if 'time' in info and isinstance(info['time'], np.ndarray):
            t1 = torch.from_numpy(info['time']).float()
        
        if t1 is None:
            t1 = torch.zeros(target_len1)
        elif t1.shape[-1] < target_len1:
            t1 = torch.nn.functional.pad(t1, (0, target_len1 - t1.shape[-1]), value=0)
        elif t1.shape[-1] > target_len1:
            t1 = t1[:target_len1]
        time1_list.append(t1)
            
        # time2
        t2 = None
        paired = info.get('paired_info', {})
        if 'time' in paired and isinstance(paired['time'], np.ndarray):
             t2 = torch.from_numpy(paired['time']).float()
        elif 'time' in info: # Fallback to same time if paired missing
             t2 = torch.from_numpy(info['time']).float()
             
        if t2 is None:
            t2 = torch.zeros(target_len2)
        elif t2.shape[-1] < target_len2:
            t2 = torch.nn.functional.pad(t2, (0, target_len2 - t2.shape[-1]), value=0)
        elif t2.shape[-1] > target_len2:
            t2 = t2[:target_len2]
        time2_list.append(t2)

    time1_batch = torch.stack(time1_list)
    time2_batch = torch.stack(time2_list)

    return {
        'x1': x1_batch,
        'x2': x2_batch, 
        'y': y_batch,
        'mask1': mask1_batch,
        'mask2': mask2_batch,
        'time1': time1_batch,
        'time2': time2_batch,
        'acf_target': acf_targets,
        'info': info_batch
    }

def test_dataset_samples(dataset, num_iters=100):
    channels_names = ['Flux (z-score)', 'Flux (median norm)', 'ACF', 'FFT']
    for i in range(num_iters):
        fig, ax = plt.subplots(1, 2, figsize=(16, 9))
        print(f"testing sample {i}")
        data, data2, y, _, _,  info = dataset[i]
        flux = data[0]
        flux2 = data2[0]
        print("stats flux: ", flux.max(), flux.min(), flux.mean(), np.median(flux), flux.std())
        print("stats flux2: ", flux2.max(), flux2.min(), flux2.mean(), np.median(flux2), flux2.std())
        time = info['time']
        sector = info['sector']
        print("sector: ", sector, " t0: ", time[0], ' dt: ', np.mean(time[1:] - time[:-1]))
        
        ax[0].plot(flux, label=channels_names[0], alpha=0.7)
        ax[1].plot(flux2, label=channels_names[0], alpha=0.7)
        
        if data.shape[0] > 1:
            for c in range(1, data.shape[0]):
                ax[0].plot(data[c], label=f'{channels_names[c]}', alpha=0.5)
                ax[1].plot(data2[c], label=f'{channels_names[c]}', alpha=0.5)
                ax[0].set_ylim(-5, 5)
                ax[1].set_ylim(-5, 5)
                
        ax[0].set_title(f"Sector1: {info['sector1']}")
        ax[0].legend()
        ax[1].set_title(f"Sector2: {info['sector2']}")
        ax[1].legend()
        fig.suptitle(f"Sample {i}: {info['ID']}")
        plt.savefig(_dp(f'/home/ilay.kamai/work/MultiDESA/images/tess_{i}.png'))
        plt.close()

def _extract_flux_sequences(view):
    labels = view['modality_labels']
    indices = [idx for idx, lbl in enumerate(labels) if lbl == 'flux']
    if not indices:
        return None, None
    seqs = view['sequences'][indices]
    star_ids = view['star_ids'][indices]
    return seqs, star_ids


def _validate_chronos_view(view, view_name):
    required_keys = {'sequences', 'masks', 'star_ids', 'modality_labels', 'star_ids_unique'}
    missing = required_keys - view.keys()
    if missing:
        raise ValueError(f"{view_name} missing keys: {missing}")
    sequences = view['sequences']
    masks = view['masks']
    star_ids = view['star_ids']
    if sequences.dim() != 2:
        raise ValueError(f"{view_name} sequences should be 2D; got {sequences.shape}")
    if masks.shape != sequences.shape:
        raise ValueError(f"{view_name} masks shape {masks.shape} != sequences {sequences.shape}")
    if star_ids.shape[0] != sequences.shape[0]:
        raise ValueError(f"{view_name} star_ids length mismatch")
    if not isinstance(view['modality_labels'], list):
        raise ValueError(f"{view_name} modality_labels should be list")
    return sequences, star_ids


def test_chronos_loader(dataloader, num_batches=2):
    checked = 0
    plot_dir = os.path.join(ROOT_DIR, 'images', 'chronos_debug')
    os.makedirs(plot_dir, exist_ok=True)
    for batch in dataloader:
        view1 = batch['x1']
        view2 = batch['x2']
        sequences1, star_ids1 = _validate_chronos_view(view1, 'x1')
        sequences2, star_ids2 = _validate_chronos_view(view2, 'x2')


        unique_stars = view1['star_ids_unique']
        flux_seq1, flux_ids1 = _extract_flux_sequences(view1)
        flux_seq2, flux_ids2 = _extract_flux_sequences(view2)
        forecast = batch.get('forecast')
        info_list = batch.get('info', [])
        if forecast is not None:
            required_forecast_keys = {'context', 'context_mask', 'target', 'target_mask', 'star_ids'}
            missing = required_forecast_keys - forecast.keys()
            if missing:
                raise ValueError(f"Forecast batch missing keys: {missing}")
            print(
                f"[Chronos dataset check] x1 sequences: {sequences1.shape}, "
                f"x2 sequences: {sequences2.shape}, "
                f"forecast context: {forecast['context'].shape}, "
                f"unique stars: {unique_stars.numel()}, "
                f"x1 modalities: {view1['modality_labels']}, "
                f"x2 modalities: {view2['modality_labels']}"
            )
            for idx, star_id in enumerate(forecast['star_ids'].tolist()):
                context = forecast['context'][idx].cpu().numpy()
                context_mask = forecast['context_mask'][idx].cpu().numpy()
                target = forecast['target'][idx].cpu().numpy()
                target_mask = forecast['target_mask'][idx].cpu().numpy()
                print(f"  Forecast star {star_id}: context valid {context_mask.mean():.3f}, target valid {target_mask.mean():.3f}")
                plt.figure(figsize=(10, 4))
                valid_context = context_mask > 0
                valid_target = target_mask > 0
                plt.plot(context, label='context', color='tab:blue', alpha=0.7)
                target_x = np.arange(len(context), len(context) + len(target))
                plt.plot(target_x[valid_target], target[valid_target], label='target', color='tab:orange')
                plt.axvline(len(context), color='gray', linestyle='--', alpha=0.5)
                plt.title(f'Forecast star {star_id}')
                plt.xlabel('Time index')
                plt.ylabel('Flux')
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(plot_dir, f'chronos_forecast_star{star_id}.png'))
                plt.close()
        else:
            print(
                f"[Chronos dataset check] x1 sequences: {sequences1.shape}, "
                f"x2 sequences: {sequences2.shape}, "
                f"unique stars: {unique_stars.numel()}, "
                f"x1 modalities: {view1['modality_labels']}, "
                f"x2 modalities: {view2['modality_labels']}"
            )
            if flux_seq1 is not None and flux_seq2 is not None:
                for idx in range(flux_seq1.size(0)):
                    star_id = int(flux_ids1[idx].item())
                    seq1 = flux_seq1[idx].cpu().numpy()
                    seq2_idx = (flux_ids2 == flux_ids1[idx]).nonzero(as_tuple=True)[0]
                    if seq2_idx.numel() == 0:
                        continue
                    seq2 = flux_seq2[seq2_idx[0]].cpu().numpy()
                    plt.figure(figsize=(10, 4))
                    plt.plot(seq1, label='view1', color='tab:blue', alpha=0.7)
                    plt.plot(seq2, label='view2', color='tab:orange', alpha=0.7)
                    plt.title(f'SimSiam views star {star_id}')
                    plt.xlabel('Time index')
                    plt.ylabel('Flux')
                    plt.legend()
                    plt.tight_layout()
                    plt.savefig(os.path.join(plot_dir, f'chronos_views_star{star_id}.png'))
                    plt.close()
        checked += 1
        if checked >= num_batches:
            break
    

if __name__ == "__main__":

    local_rank, world_size, gpus_per_node = setup()
    args_dir = _dp('/home/ilay.kamai/work/MultiDESA/configs/tess.yaml')
    data_args = Container(**yaml.safe_load(open(args_dir, 'r'))['Data'])
    # If loading checkpoint, use its directory as log_dir
    if data_args.load_checkpoint and hasattr(data_args, 'checkpoint_path') and data_args.checkpoint_path:
        checkpoint_dir = os.path.dirname(data_args.checkpoint_path)
        print(f"Loading checkpoint from {data_args.checkpoint_path}")
        print(f"Using checkpoint directory as log_dir: {checkpoint_dir}")
        data_args.log_dir = checkpoint_dir
    else:
        current_date = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M")
        os.makedirs(f"{data_args.log_dir}", exist_ok=True)
        os.makedirs(f"{data_args.log_dir}/{current_date}", exist_ok=True)
        data_args.log_dir = f"{data_args.log_dir}/{current_date}"

    # if data_args.test_run:
    #     datetime_dir = f"test_{current_date}"

    train_df, val_df, test_df, cls_dict = get_dfs(filter_df=False)
    cls_weight = torch.ones(len(cls_dict), device=local_rank)
    cls_weight[-1] = 0.01 # background class
    data_args.cls_dict = cls_dict
    max_std = getattr(data_args, 'max_std', None)
    
    # [NEW] Configurable Resampling
    resampler = None
    if getattr(data_args, 'resample_cadence', None) is not None:
        print(f"Using UniformResampler with {data_args.resample_cadence} min cadence")
        resampler = UniformResample(target_dt_minutes=data_args.resample_cadence, timestamp_key='time')
        # Update seq_len for 30-min cadence if specifically requested (approx 27 days)
        if int(data_args.resample_cadence) == 30:
             # Only override if it wasn't manually set to something else? 
             # For now, let's explicit override to 1300 as per plan
             print("Overriding seq_len to 1300 for 30-min cadence")
             data_args.seq_len = 1300

    if max_std is None:
        maxstd_sample_limit = getattr(data_args, "maxstd_sample_limit", 200000)
        max_std = compute_dataset_maxstd(train_df, data_args.npy_path, sample_limit=maxstd_sample_limit)
        data_args.max_std = max_std
    # Create transforms for input (normalized lightcurve only, no ACF/FFT)
    ls_spp = getattr(data_args, 'ls_samples_per_peak', 5)
    if data_args.preprocess_type == 'DESA':
        tess_transforms = Compose([
                                SigmaClip(sigma_upper=3.0, sigma_lower=10.0, max_iters=3, replace_with='median'),
                                ACF(max_lag_day=None, max_len=int(data_args.seq_len), normalize=False),
                                LombScargle(seq_len=int(data_args.seq_len), method='fast', normalize=False, max_freq=getattr(data_args, 'max_freq', None), samples_per_peak=ls_spp) if getattr(data_args, 'use_lombscargle', False) else FFT(seq_len=int(data_args.seq_len), normalize=False),
                                Normalize(['std', 'median_centered']),
                                ToTensor(), ])
    elif data_args.preprocess_type == 'astroconformer':
        tess_transforms = build_astroconformer_preprocess(use_quality_flag=False, use_acf=data_args.use_acf,
        acf_kwargs={'max_lag_day':None, 'max_len':int(data_args.seq_len), 'normalize':True})
    else:
        raise NotImplementedError ('only DESA or astroconformer preprocess are implemented')
    
    if data_args.acf_length  > 0:
        # Create separate transforms for ACF target computation (on full lightcurve)
        tess_acf_transforms = Compose([MovingAvg(25),
                                    Normalize(['std']),
                                    ACF(max_lag_day=data_args.acf_length//48,
                                    max_len=int(data_args.acf_length), day_cadence=1/48),
                                    ToTensor(), ])
    else:
        tess_acf_transforms = None
    
    using_chronos_ssl = data_args.model_name == 'ChronosLC'
    using_chronos_forecast = data_args.model_name == 'ChronosForecast'
    using_chronos = using_chronos_ssl or using_chronos_forecast
    print("using chronos: ", using_chronos)


    if using_chronos:
        print("creating chronos dataset")
        train_dataset = get_chronos_dataset(train_df, tess_transforms, data_args)
        val_dataset = get_chronos_dataset(val_df, tess_transforms, data_args)
        test_dataset = get_chronos_dataset(test_df, tess_transforms, data_args)
        collate_function = chronos_collate_fn
    else:
        print("creating regular dataset")
        train_dataset = get_dataset(train_df, tess_transforms, tess_acf_transforms, data_args, resampler=resampler)
        val_dataset = get_dataset(val_df, tess_transforms, tess_acf_transforms, data_args, resampler=resampler)
        test_dataset = get_dataset(test_df, tess_transforms, tess_acf_transforms, data_args, resampler=resampler)
        collate_function = tess_collate_fn

    if using_chronos:
        test_loader = DataLoader(val_dataset, batch_size=2, collate_fn=collate_function)
        test_chronos_loader(test_loader, num_batches=2)
    else:
        if hasattr(val_dataset, 'return_heavy_meta'):
             val_dataset.return_heavy_meta = True
        test_dataset_samples(val_dataset, num_iters=10)
        if hasattr(val_dataset, 'return_heavy_meta'):
             val_dataset.return_heavy_meta = False
    
    for i in range(5):
        print(f'---------{i}--------')
        d = train_dataset[i]
        print(d[0].shape)
    
    num_workers = getattr(data_args, 'num_workers', None)
    if num_workers is None:
        num_workers = infer_num_workers()
    print(f"Using {num_workers} dataloader workers per process")

    train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset, num_replicas=world_size, rank=local_rank)
    train_dataloader = DataLoader(train_dataset,
                                batch_size=int(data_args.batch_size), \
                                num_workers=num_workers,
                                collate_fn=collate_function,
                                sampler=train_sampler,
                                drop_last=True)


    val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, num_replicas=world_size, rank=local_rank)
    val_dataloader = DataLoader(val_dataset,
                                batch_size=int(data_args.batch_size),
                                collate_fn=collate_function,
                                sampler=val_sampler, \
                                num_workers=num_workers,
                                drop_last=True)

    test_sampler = torch.utils.data.distributed.DistributedSampler(test_dataset, num_replicas=world_size, rank=local_rank)
    test_dataloader = DataLoader(test_dataset,
                                batch_size=int(data_args.batch_size),
                                collate_fn=collate_function,
                                sampler=test_sampler, \
                                num_workers=num_workers,
                                drop_last=True)

    print("datasets sizes: ", len(train_dataset), len(val_dataset), len(test_dataset))
    # plot_dataset_samples(train_dataset, 10)
    
    model, model_args = get_model(data_args, args_dir)
    model = init_model(model, data_args)
    model = model.to(local_rank)
    model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)
    base_model = model.module if hasattr(model, 'module') else model
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Number of parameters in model: {num_params}")

    optim_args = Container(**yaml.safe_load(open(args_dir, 'r'))['Optimization'])

    if using_chronos_forecast:
        reg_loss_fn = None
        cls_loss_fn = None
        num_quantiles = len(getattr(base_model, 'quantiles', [])) or 1
    elif using_chronos_ssl:
        reg_loss_fn = CQR(quantiles=optim_args.quantiles, reduction='none')
        cls_loss_fn = None
        num_quantiles = len(optim_args.quantiles)
    else:
        reg_loss_fn = CQR(quantiles=optim_args.quantiles, reduction='none')
        cls_loss_fn = torch.nn.CrossEntropyLoss(weight=cls_weight, reduction='none')
        num_quantiles = len(optim_args.quantiles)

    optimizer = torch.optim.Adam(model.parameters(), lr=float(optim_args.max_lr), weight_decay=float(optim_args.weight_decay))

    if using_chronos_forecast:
        trainer = ChronosForecastTrainer(
            model=model,
            optimizer=optimizer,
            criterion=None,
            train_dataloader=train_dataloader,
            val_dataloader=val_dataloader,
            device=local_rank,
            num_quantiles=num_quantiles,
            log_path=data_args.log_dir,
            exp_name=f'{data_args.exp_name}_{data_args.model_name}',
        )
    elif getattr(data_args, 'ssl_method', 'contrastive') == 'dualformer':
        trainer = DualFormerTrainer(
            model=model,
            optimizer=optimizer,
            criterion=reg_loss_fn,
            train_dataloader=train_dataloader,
            val_dataloader=val_dataloader,
            device=local_rank,
            num_quantiles=num_quantiles,
            log_path=data_args.log_dir,
            output_dim=len(data_args.prediction_labels),
            use_meta=data_args.use_meta,
            meta_names=data_args.meta_labels,
            exp_name=f'{data_args.exp_name}_{data_args.model_name}',
            duality_type='quadratic',
            scheduler=None,
            scaler=None
        )
    else:
        trainer = ContrastiveTrainer(model=model, optimizer=optimizer,
                                criterion=reg_loss_fn, cls_criterion=cls_loss_fn,
                                output_dim=len(data_args.prediction_labels), scaler=None,
                                scheduler=None, train_dataloader=train_dataloader,
                                val_dataloader=val_dataloader,
                                device=local_rank, num_quantiles=num_quantiles,
                                log_path=data_args.log_dir, range_update=None,
                                lambda_inv=data_args.lambda_inv,
                                lambda_var=data_args.lambda_var,
                                lambda_cov=data_args.lambda_cov,
                                accumulation_step=1,
                                max_iter=np.inf,
                                val_max_iter=np.inf,
                                save_aux_loss=False,
                                cls_idx=data_args.cls_idx,
                                num_cls = len(data_args.cls_dict), 
                                ssl_weight=data_args.ssl_weight,
                                use_meta=data_args.use_meta,
                                meta_names=data_args.meta_labels,
                                prediction_labels=data_args.prediction_labels,
                                exp_name=f'{data_args.exp_name}_{data_args.model_name}',) 

    complete_config = {
    "data_args": data_args.__dict__,
    "model_args": model_args,
    "num_params": num_params,
    "model_structure": str(model),
    "trainer": trainer.__dict__,
    "reg_loss_fn": str(reg_loss_fn),
    "cls_loss_fn": str(cls_loss_fn),
    "optim_args": optim_args.__dict__,
    "optimizer": str(optimizer),
    "transforms": str(tess_transforms),
    }
    if data_args.load_checkpoint:
        mode = data_args.mode
        checkpoint_parent_dir = os.path.dirname(data_args.checkpoint_path)
        complete_config_path = os.path.join(checkpoint_parent_dir, f'{data_args.exp_name}_{data_args.model_name}_complete_config.yaml')
        if  os.path.exists(complete_config_path):
            with open(complete_config_path, 'r') as f:
                complete_config = json.load(f)
            print("Loading complete config from ", complete_config_path)
            data_args = Container(**complete_config['data_args'])
            data_args.mode = mode
            model_args = complete_config['model_args']
        
    config_save_path = f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_complete_config.yaml"
    if local_rank == 0:
        with open(config_save_path, "w") as config_file:
            json.dump(complete_config, config_file, indent=2, default=str)
        print(f"Configuration (with model structure) saved at {config_save_path}.")

    if dist.is_initialized():
        dist.barrier()

    if data_args.mode == 'train':

        fit_res = trainer.fit(num_epochs=data_args.num_epochs, device=local_rank,
                            early_stopping=40, best='loss', conf=True) 
        output_filename = f'{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_fitres.json'
        with open(output_filename, "w") as f:
            json.dump(fit_res, f, indent=2)
        fig, axes = plot_fit(fit_res, legend=data_args.exp_name, train_test_overlay=True)
        plt.savefig(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_fit.png")
        plt.clf()
        
        # Run training diagnostics (auxiliary losses + duality analysis)
        if local_rank == 0:
            diagnostics_dir = f"{data_args.log_dir}/diagnostics"
            svd_dir = f"{data_args.log_dir}/svd_features" if os.path.exists(f"{data_args.log_dir}/svd_features") else None
            run_training_diagnostics(output_filename, svd_dir, diagnostics_dir)
    
    if data_args.mode == 'postproccess':
        print(f"loading featuers and dataframe from {data_args.postprocess_dir}...")
        data_args.log_dir = data_args.postprocess_dir 
        features_test = np.load(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_features.npy")
        df = pd.read_csv(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_preds.csv")


    else:
        print("len val/test/train dataloader: ", len(val_dataloader), len(test_dataloader), len(train_dataloader))
        # trainer.val_max_iter = 300 # for CQR calibartion we dont need many samples
        preds_val, preds_cls_val, targets_val, features_val, info_val, val_loss = trainer.predict(val_dataloader, device=local_rank)
        preds, preds_cls, targets, features_test, info, test_loss = trainer.predict(test_dataloader, device=local_rank)
        print("targets: ", targets[:10])
        if world_size > 1:
            preds, targets, features_test, info = aggregate_predictions(
            preds, targets, features_test, info, device=local_rank
            )

        if local_rank == 0 and reg_loss_fn is not None:

            low_q = preds[:, :, 0] 
            high_q = preds[:, :, -1]
            coverage = np.mean((targets >= low_q) & (targets <= high_q))
            print('coverage: ', coverage)

            cqr_errs = reg_loss_fn.calibrate(preds_val, targets_val)
            print(targets.shape, preds.shape)
            preds_cqr = reg_loss_fn.predict(preds, cqr_errs)

            low_q = preds_cqr[:, :, 0]
            high_q = preds_cqr[:, :, -1]
            print(preds_cqr.shape)
            print(low_q[:10,0])
            print(high_q[:10,0])
            coverage = np.mean((targets >= low_q) & (targets <= high_q))
            print('coverage after calibration: ', coverage)
            # --- Save Test Set Results ---
            # Extract SVD features before passing to save_predictions_to_dataframe
            svd_features = {}
            for key in ['features_output_space', 'features_input_space', 'emb1', 'emb2', 'proj1', 'proj2', 'singular_values_1', 'singular_values_2']:
                if key in info:
                     if key in ['acf', 'fft']:
                        pass 
                     else:
                        svd_features[key] = info.pop(key)
            
            # Save Test SVD features
            if svd_features:
                svd_dir = f"{data_args.log_dir}/svd_features"
                os.makedirs(svd_dir, exist_ok=True)
                for key, value in svd_features.items():
                    np.save(f"{svd_dir}/{key}.npy", value)
                print(f"Saved Test SVD features to {svd_dir}/")

            df = save_predictions_to_dataframe(preds_cqr, targets, info,
                                                data_args.prediction_labels,
                                                optim_args.quantiles,
                                                cls_labels = [],
                                                preds_cls=None,
                                                cls_idx=0,
                                                id_name='APOGEE_ID')
            df.to_csv(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_preds.csv", index=False)
            print("df: ", df.head())
            print(f'predictions with shape: {df.shape} saved in', f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_preds.csv")

            
            # --- Save Validation Set Results (for Concept Analysis) ---
            print("\nSaving Validation Set Results...")
            
            # Extract SVD features from validation info
            svd_features_val = {}
            for key in ['features_output_space', 'features_input_space', 'emb1', 'emb2', 'proj1', 'proj2', 'singular_values_1', 'singular_values_2']:
                if key in info_val:
                    if key in ['acf', 'fft']:
                        pass
                    else:
                        svd_features_val[key] = info_val.pop(key)

            # Create Val DataFrame (using raw predictions)
            if world_size > 1:
                preds_val, targets_val, features_val, info_val = aggregate_predictions(
                     preds_val, targets_val, features_val, info_val, device=local_rank
                 )

            df_val = save_predictions_to_dataframe(preds_val, targets_val, info_val,
                                                data_args.prediction_labels,
                                                optim_args.quantiles,
                                                cls_labels = [],
                                                preds_cls=None,
                                                cls_idx=0,
                                                id_name='APOGEE_ID')
            df_val.to_csv(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_val_preds.csv", index=False)

            # Save Validation SVD features
            if svd_features_val:
                svd_dir_val = f"{data_args.log_dir}/svd_features_val"
                os.makedirs(svd_dir_val, exist_ok=True)
                for key, value in svd_features_val.items():
                    np.save(f"{svd_dir_val}/{key}.npy", value)
                print(f"Saved Validation SVD features to {svd_dir_val}/")


            np.save(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_features.npy", features_test)
            print(f"features with shape {features_test.shape} saved in ", f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_features.npy")

            if local_rank == 0:
                print("postprocessing...")
                umap_props = data_args.prediction_labels + ['Type']
                scatter_props = data_args.prediction_labels
                postprocess_lightcurve(df, features_test, umap_props=umap_props,
                 scatter_props=scatter_props, color_col=None, bounds=BOUNDS,
                save_dir=f'{data_args.log_dir}/figs_{data_args.model_name}')
                
                # Run analysis
                print("\n" + "="*80)
                print("RUNNING AUTOMATED ANALYSIS")
                print("="*80)
                
                analysis_dir = f'{data_args.log_dir}/analysis'
                
                # SVD Analysis
                try:
                    import sys
                    sys.path.append(_dp('/home/ilay.kamai/work/MultiDESA/analysis'))
                    from analyze_svd_features import run_svd_analysis
                    
                    run_svd_analysis(
                        svd_dir=f"{data_args.log_dir}/svd_features",
                        predictions_csv=f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_preds.csv",
                        output_dir=analysis_dir,
                        prop_cols=['Prot', 'logg', 'KMAG_ABS', 'TMAG_ABS']
                    )
                except Exception as e:
                    print(f"SVD analysis failed: {e}")
                    import traceback
                    traceback.print_exc()
                
                # Concept Analysis
                try:
                    from analyze_concepts import run_concept_analysis
                    
                    run_concept_analysis(
                        log_dir=data_args.log_dir,
                        output_dir=analysis_dir,
                        test_preds_csv=f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_preds.csv",
                        val_preds_csv=f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_val_preds.csv"
                    )
                except Exception as e:
                    print(f"Concept analysis failed: {e}")
                    import traceback
                    traceback.print_exc()

                # Isotropy Analysis (SIGReg)
                try:
                    sys.path.append(_dp('/home/ilay.kamai/work/MultiDESA/analysis'))
                    from analyze_isotropy import run_isotropy_analysis
                    
                    if hasattr(test_dataloader.dataset, 'return_heavy_meta'):
                         test_dataloader.dataset.return_heavy_meta = True
                    
                    run_isotropy_analysis(
                        trainer=trainer,
                        dataloaders={'Test': test_dataloader}, # Use Test dataloader as in Kepler
                        device=local_rank,
                        output_dir=f'{analysis_dir}/isotropy',
                        max_iter=getattr(data_args, 'isotropy_max_iter', None),
                        params=['snr', 'teff_gspphot', 'logg_gspphot', 'mh_gspphot', 'distance_gspphot', 'Tmag', 'Tmag_abs']
                    )
                except Exception as e:
                    print(f"Isotropy analysis failed: {e}")
                    import traceback
                    traceback.print_exc()
                
                print("\n" + "="*80)
                print("ALL ANALYSIS COMPLETE!")
                print(f"Results saved to: {analysis_dir}")
                print("="*80)

                


    
