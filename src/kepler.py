from __future__ import annotations
import os
# os.system("pip install astropy statsmodels umap-learn seaborn transformers")
# Note: mamba-ssm installation is slow and optional - model falls back to LSTM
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
    SlidingWindowLightCurveDataset,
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
from util.sky_split import sky_frames, ENV as SKY_ENV
from util.kepler_header import realign_kepler_header
from util.scalars import *
from util.plot_training import run_training_diagnostics
from util.plot_transform_steps import plot_real_lightcurve_transforms
from postprocess.unimodal import postprocess_lightcurve
from src.kepler_analysis_utils import run_analysis_pipeline
from util.paths import FAME_DATA, FAME_OUT, REPO, load_yaml

MODELS = {'DoubleInputRegressor': DoubleInputRegressor,
 'ContrastiveViT': ContrastiveViT, 'ACFContrastiveViT': ACFContrastiveViT,
 'MambaConformerSimSiam': MambaConformerSimSiam}

# BOUNDS = {"MAX_PROT": 70, "MIN_PROT": 0, "MAX_LOGG" : 5.0, "MIN_LOGG" : 0,
#         "MAX_TMAG_ABS": 10, "MIN_TMAG_ABS": -7, "MAX_KMAG_ABS": 10, "MIN_KMAG_ABS": -7}

def generate_transformation_plots(num_samples=5, npy_path=f'{FAME_DATA}/lightPred/data/raw_npy/', 
                                 df_path=f'{FAME_DATA}/lightPred/tables/all_kepler_samples.csv',
                                 output_dir=f'{FAME_OUT}/images/', 
                                 random_seed=42):
    """
    Generate transformation plots for random light curves from the dataset.
    
    Parameters:
    -----------
    num_samples : int
        Number of random light curves to plot
    npy_path : str 
        Path to directory containing .npy light curve files
    df_path : str
        Path to CSV file containing star metadata
    output_dir : str
        Directory to save plots 
    random_seed : int
        Random seed for reproducible sampling
    """
   
    
    
    # Set random seed
    random.seed(random_seed)
    np.random.seed(random_seed)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load the dataframe
    print(f"Loading star data from {df_path}...")
    try:
        df = pd.read_csv(df_path)
        print(f"Loaded {len(df)} stars from dataset")
    except Exception as e:
        print(f"Error loading dataframe: {e}")
        return
    
    # Randomly sample from dataframe first, then check for files
    print(f"Randomly sampling from {len(df)} stars...")
    sample_size = min(num_samples * 20, len(df))  # Sample 20x more than needed
    sampled_df = df.sample(n=sample_size, random_state=random_seed)
    
    # Filter for stars that have corresponding .npy files
    valid_stars = []
    print("Checking for available light curve files...")
    
    for _, row in tqdm(sampled_df.iterrows(), total=len(sampled_df)):
        file_path = os.path.join(npy_path, f"{int(row['KID'])}.npy")
        if os.path.exists(file_path):
            valid_stars.append(row)
        if len(valid_stars) >= num_samples:  # Stop once we have enough
            break
    
    print(f"Found {len(valid_stars)} stars with available light curve files")
    
    if len(valid_stars) < num_samples:
        print(f"Warning: Only {len(valid_stars)} valid stars found, using all available")
        num_samples = len(valid_stars)
    
    # Take the first num_samples (already randomized)
    sampled_stars = valid_stars[:num_samples]
    
    print(f"Generating transformation plots for {num_samples} random stars...")
    
    successful_plots = 0
    for i, star_row in enumerate(sampled_stars):
        kid = int(star_row['KID'])
        file_path = os.path.join(npy_path, f"{kid}.npy")
        
        try:
            # Load the light curve
            print(f"Processing star {kid} ({i+1}/{num_samples})...")
            flux = np.load(file_path)
            
            # Generate plots
            fig1, axes1, fig2, axes2 = plot_real_lightcurve_transforms(
                flux, star_id=f"KIC{kid}"
            )
            
            # Save plots
            steps_path = os.path.join(output_dir, f'astroconf_transforms_steps_{kid}.png')
            comparison_path = os.path.join(output_dir, f'astroconf_transforms_comparison_{kid}.png')
            
            fig1.savefig(steps_path, dpi=150, bbox_inches='tight')
            fig2.savefig(comparison_path, dpi=150, bbox_inches='tight')
            
            plt.close(fig1)
            plt.close(fig2)
            
            print(f"  Saved plots for KIC{kid}")
            successful_plots += 1
            
        except Exception as e:
            print(f"  Error processing star {kid}: {e}")
            continue
    
    print(f"Successfully generated plots for {successful_plots}/{num_samples} stars")
    print(f"Plots saved in: {output_dir}")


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
    tables_root = _resolve_kepler_path(
        f'{FAME_DATA}/lightPred/tables',
        f'{FAME_DATA}/lightPred/tables',
    )
    lightpred_df = pd.read_csv(os.path.join(tables_root, 'kepler_predictions_clean_seg_0_1_2_median.csv'))
    lightpred_df['Prot_ref'] = 'lightpred'
    lightpred_df.rename(columns={'predicted period': 'Prot'}, inplace=True)

    santos_df = pd.read_csv(os.path.join(tables_root, 'santos_periods_19_21.csv'))
    santos_df['Prot_ref'] = 'santos'
    mcq14_df = pd.read_csv(os.path.join(tables_root, 'Table_1_Periodic.txt'))
    mcq14_df['Prot_ref'] = 'mcq14'
    reinhold_df = pd.read_csv(os.path.join(tables_root, 'reinhold2023.csv'))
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
    df['target_var_class'] = df.apply(assign_class, axis=1)

    # Display results
    print("\nNew class distribution:")
    print(df['target_var_class'].value_counts().sort_index())
    print("max var class: ", df['target_var_class'].max())

    # Create reverse mapping for interpretation
    reverse_mapping = {v: k for k, v in class_mapping.items()}
    print("\nReverse mapping (class number -> class name):")
    print(reverse_mapping)
    return df, reverse_mapping

def _resolve_kepler_path(*candidates):
    for p in candidates:
        if p and os.path.exists(p):
            return p
    return None


def single_catalog_fallback(p_dfs, kepler_df, priority=('santos', 'mcq14', 'lightpred', 'reinhold')):
    """
    For rows in kepler_df with missing Prot_window, fill from the first catalog in
    `priority` that has a non-NaN entry for that KID. Records the source in
    `Prot_window_ref`. Existing `Prot_window` values are preserved.
    """
    if 'Prot_window' not in kepler_df.columns:
        kepler_df['Prot_window'] = kepler_df.get('Prot')
    if 'Prot_window_ref' not in kepler_df.columns:
        kepler_df['Prot_window_ref'] = pd.NA
    ref_to_df = {}
    for df in p_dfs:
        if df is None or len(df) == 0 or 'Prot_ref' not in df.columns:
            continue
        ref = df['Prot_ref'].iloc[0]
        ref_to_df[ref] = df
    for ref in priority:
        if ref not in ref_to_df:
            continue
        cat = ref_to_df[ref][['KID', 'Prot']].dropna(subset=['KID', 'Prot']).copy()
        cat = cat.drop_duplicates('KID')
        cat = cat.rename(columns={'Prot': f'Prot_{ref}'})
        kepler_df = kepler_df.merge(cat, on='KID', how='left')
        missing = kepler_df['Prot_window'].isna()
        fill_mask = missing & kepler_df[f'Prot_{ref}'].notna()
        kepler_df.loc[fill_mask, 'Prot_window'] = kepler_df.loc[fill_mask, f'Prot_{ref}']
        kepler_df.loc[fill_mask, 'Prot_window_ref'] = ref
    return kepler_df


def attach_lspeak(kepler_df, cache_path):
    """
    Merge LS-peak Prot cache (columns: KID, Prot_lspeak, Prot_lspeak_power) and use
    it to fill any remaining missing `Prot_window`. Stars whose LS-peak failed the
    power gate during precompute will not have an entry, leaving them at tier 0.
    """
    if cache_path is None or not os.path.exists(cache_path):
        print(f"[attach_lspeak] cache not found at {cache_path}; skipping")
        if 'Prot_lspeak' not in kepler_df.columns:
            kepler_df['Prot_lspeak'] = np.nan
        if 'Prot_lspeak_power' not in kepler_df.columns:
            kepler_df['Prot_lspeak_power'] = np.nan
        return kepler_df
    ls = pd.read_csv(cache_path)
    keep_cols = [c for c in ['KID', 'Prot_lspeak', 'Prot_lspeak_power'] if c in ls.columns]
    kepler_df = kepler_df.merge(ls[keep_cols], on='KID', how='left')
    if 'Prot_window' not in kepler_df.columns:
        kepler_df['Prot_window'] = np.nan
    missing = kepler_df['Prot_window'].isna()
    kepler_df.loc[missing, 'Prot_window'] = kepler_df.loc[missing, 'Prot_lspeak']
    return kepler_df


def merge_kepler_catalog(kepler_df, catalog_path,
                        bounds_max_prot=70.0,
                        min_prot_days=0.5):
    """
    Catalog-mode Prot scaffold (kepler_activity_v2).

    Replaces the legacy single_catalog_fallback / attach_lspeak / assign_prot_tier
    chain. For every star, take the canonical run's predicted Prot (median +
    80% CI) from `catalog_path` and write:

        Prot_window     = pred_Prot_q0.5 * bounds_max_prot, clipped to >= min_prot_days
        Prot_ci_width   = max(0, pred_Prot_q0.9 - pred_Prot_q0.1)   # BOUNDS scale

    The catalog has 100% Prot coverage by construction (model emits a pred for
    every star); CI width carries the "this is unreliable" signal that the
    legacy flag channels previously encoded coarsely.
    """
    cat = pd.read_csv(catalog_path,
                      usecols=['KID', 'pred_Prot_q0.100', 'pred_Prot_q0.500', 'pred_Prot_q0.900'])
    cat = cat.drop_duplicates('KID')
    cat['KID'] = cat['KID'].astype(int)
    kepler_df['KID'] = kepler_df['KID'].astype(int)
    n_before = len(kepler_df)
    kepler_df = kepler_df.merge(cat, on='KID', how='left')
    missing = kepler_df['pred_Prot_q0.500'].isna().sum()
    if missing:
        print(f"[merge_kepler_catalog] {missing}/{n_before} stars missing from catalog")

    prot_days = (kepler_df['pred_Prot_q0.500'].astype(float) * bounds_max_prot).clip(lower=min_prot_days)
    ci_width = (kepler_df['pred_Prot_q0.900'].astype(float)
                - kepler_df['pred_Prot_q0.100'].astype(float)).clip(lower=0.0)
    kepler_df['Prot_window'] = prot_days
    kepler_df['Prot_ci_width'] = ci_width
    return kepler_df


def assign_prot_tier(kepler_df,
                     consistency_col='Prot_consistency',
                     catalog_ref_col='Prot_window_ref',
                     lspeak_col='Prot_lspeak'):
    """
    Assign `prot_tier` ∈ {0,1,2,3} (none / ls_peak / single-catalog / consistency)
    and write three cumulative-threshold flag columns expected by ActivityProxy.
    """
    n = len(kepler_df)
    has_consistency = (kepler_df[consistency_col].notna().to_numpy()
                       if consistency_col in kepler_df.columns else np.zeros(n, dtype=bool))
    has_catalog = (kepler_df[catalog_ref_col].notna().to_numpy()
                   if catalog_ref_col in kepler_df.columns else np.zeros(n, dtype=bool))
    has_lspeak = (kepler_df[lspeak_col].notna().to_numpy()
                  if lspeak_col in kepler_df.columns else np.zeros(n, dtype=bool))
    tier = np.zeros(n, dtype=np.int8)
    tier[has_lspeak & ~has_catalog & ~has_consistency] = 1
    tier[has_catalog & ~has_consistency] = 2
    tier[has_consistency] = 3
    kepler_df['prot_tier'] = tier
    kepler_df['has_prot'] = (tier >= 1).astype(np.float32)
    kepler_df['has_catalog_prot'] = (tier >= 2).astype(np.float32)
    kepler_df['has_consensus_prot'] = (tier >= 3).astype(np.float32)
    return kepler_df


def get_dfs(filter_df=True, n_samples=None, prot_transform='bounds',
            activity_proxy_catalog_path=None, population_filter=None,
            core_prot_path=None, core_prot_test_frac=0.5, core_prot_seed=1234,
            core_prot_max_days=70.0,
            train_frac=1.0,
            prot_label_path=None, prot_label_col='adopted_Prot',
            prot_label_ci_col='CI80_rel', prot_label_max_ci=0.4):
    kepler_hdf5 = _resolve_kepler_path(
        f'{FAME_DATA}/kepler/tables/kepler_hdf5.csv',
        f'{FAME_DATA}/kepler/tables/kepler_hdf5.csv',
        f'{FAME_DATA}/lightPred/tables/kepler_dr25_meta_data.csv',
    )
    kepler_df = pd.read_csv(kepler_hdf5)
    print(f"[get_dfs] base table: {kepler_hdf5} ({len(kepler_df)} rows)")
    # header columns (KMAG -> kmag_abs label) are on the wrong row for ~half the stars; see util/kepler_header.py
    _meta = _resolve_kepler_path(f'{FAME_DATA}/lightPred/tables/kepler_dr25_meta_data.csv')
    kepler_df = realign_kepler_header(
        kepler_df, pd.read_csv(_meta, low_memory=False) if _meta and _meta != kepler_hdf5 else None)
    kepler_df['ID'] = kepler_df['KID']

    tables_root = _resolve_kepler_path(
        f'{FAME_DATA}/lightPred/tables',
        f'{FAME_DATA}/lightPred/tables',
    )
    berger_cat = pd.read_csv(os.path.join(tables_root, 'berger_catalog_full.csv'))
    godoy_rivera = pd.read_csv(os.path.join(tables_root, 'GodoyRivera25_TableA1.csv'))
    godoy_rivera, cls_dict = get_variability_classes(godoy_rivera)
    godoy_rivera.rename(columns={'logg_gspspec_calibrated': 'logg', 'mh_gspspec_calibrated': 'M/H',
    'Teff_gspspec': 'Teff', 'KIC':'KID'}, inplace=True)

    activity_path = _resolve_kepler_path(
        f'{FAME_DATA}/logs/activity_proxies/proxies_full_dist.csv',
        f'{FAME_DATA}/logs/activity_proxies/proxies_full_dist.csv',
    )
    kepler_df = kepler_df.merge(berger_cat[['KID', 'Teff', 'logg', 'FeH']], on='KID', how='left')
    _gr_cols = ['KID', 'target_var_class', 'distance']
    if 'flag_CMD' in godoy_rivera.columns:
        _gr_cols.append('flag_CMD')  # CMD evolutionary state, for the MS/giant population split
    kepler_df = kepler_df.merge(godoy_rivera[_gr_cols], on='KID', how='left')
    if activity_path is not None:
        activity_cat = pd.read_csv(activity_path)
        kepler_df = kepler_df.merge(activity_cat, on='KID', how='left')
    else:
        print("[get_dfs] activity_proxies catalog not found; skipping merge")
    kepler_df['kmag_abs'] = kepler_df['KMAG'] - 5 * np.log10(kepler_df['distance']) + 5

    p_dfs = get_prot_dfs()
    
    kepler_df = consistency_merge_prot(p_dfs, kepler_df, tolerance=0.2, min_sources=2)
    # kepler_df = priority_merge_prot(p_dfs, kepler_df)

    # kepler_df = kepler_df[kepler_df['Prot'].notna()] # only for Prot focus

    # Snapshot the consistency-tier Prot (training target stays tier 3 only).
    kepler_df['Prot_consistency'] = kepler_df['Prot']

    # --- optional: REPLACE the Prot target with an external rotation catalog ---
    # The default label path above is the 4-catalog consensus (>=2 of lightpred /
    # santos / mcq14 / reinhold agreeing within 20%), which is hardcoded in
    # get_prot_dfs(). `prot_label_path` swaps that target wholesale for a single
    # catalog, gated on a relative-uncertainty column.
    #
    # REPLACE, not merge: mixing consensus labels with a different catalog's
    # labels would mix two different systematics into one target and make the
    # result uninterpretable. Stars absent from the new catalog get Prot=NaN and
    # simply contribute no Prot supervision -- exactly what non-consensus stars
    # did before. logg / kmag_abs are untouched.
    #
    # Period must be in DAYS here: the BOUNDS/log10 transform below expects days.
    if prot_label_path:
        ext = pd.read_parquet(prot_label_path)
        for c in (prot_label_col, 'KID'):
            if c not in ext.columns:
                raise ValueError(f"prot_label_path {prot_label_path} lacks column '{c}' "
                                 f"(has: {sorted(ext.columns)[:20]}...)")
        n_raw = len(ext)
        ext['KID'] = pd.to_numeric(ext['KID'], errors='coerce').astype('Int64')
        ext = ext.dropna(subset=['KID', prot_label_col])

        if prot_label_ci_col and prot_label_max_ci is not None:
            if prot_label_ci_col not in ext.columns:
                raise ValueError(f"prot_label_path lacks CI column '{prot_label_ci_col}'")
            n_pre = len(ext)
            ext = ext[ext[prot_label_ci_col].astype(float) < float(prot_label_max_ci)]
            print(f"[get_dfs] prot-label quality cut {prot_label_ci_col} < "
                  f"{prot_label_max_ci}: {n_pre} -> {len(ext)}")

        ext = ext[ext[prot_label_col].astype(float) > 0]
        ext = ext.drop_duplicates('KID')
        new_map = {int(k): float(v) for k, v in zip(ext['KID'], ext[prot_label_col])}

        kid_int = pd.to_numeric(kepler_df['KID'], errors='coerce').astype('Int64')
        new_prot = kid_int.map(new_map)
        n_old = int(kepler_df['Prot'].notna().sum())
        kepler_df['Prot'] = new_prot.astype(float)          # wholesale replacement
        kepler_df['Prot_label_src'] = np.where(new_prot.notna(), 'external', '')
        n_new = int(kepler_df['Prot'].notna().sum())
        both = int((new_prot.notna() & kepler_df['Prot_consistency'].notna()).sum())
        print(f"[get_dfs] prot labels REPLACED from {prot_label_path}\n"
              f"          catalog rows {n_raw} -> {len(ext)} usable "
              f"({len(new_map)} unique KIDs)\n"
              f"          supervised stars in LC pool: {n_old} (consensus) -> {n_new} (external)\n"
              f"          overlap with old consensus labels: {both}")
        if n_new == 0:
            raise ValueError("prot_label_path matched 0 stars in the LC pool -- "
                             "check the KID column and the CI cut")

    if activity_proxy_catalog_path is not None:
        # New (v2): single high-quality scaffold from the canonical run's predictions
        # for every star, plus a per-star CI width meta scalar. No tier flags.
        kepler_df = merge_kepler_catalog(kepler_df, activity_proxy_catalog_path)
        print(f"[get_dfs] using catalog Prot_window from {activity_proxy_catalog_path}")
    else:
        # Legacy fallback chain: catalog -> LS-peak -> tier flags.
        kepler_df['Prot_window'] = kepler_df['Prot'].copy()
        kepler_df = single_catalog_fallback(
            p_dfs, kepler_df,
            priority=('santos', 'mcq14', 'lightpred', 'reinhold'),
        )
        lspeak_cache = _resolve_kepler_path(
            f'{FAME_DATA}/lightPred/tables/prot_lspeak_cache.csv',
            f'{FAME_DATA}/lightPred/tables/prot_lspeak_cache.csv',
        )
        kepler_df = attach_lspeak(kepler_df, lspeak_cache)
        kepler_df = assign_prot_tier(kepler_df)
        print("[get_dfs] Prot tier counts:")
        print(kepler_df['prot_tier'].value_counts().sort_index())

    # --- Population split by Godoy-Rivera CMD evolutionary state (optional) ---
    # 'giant_subgiant' -> keep flag_CMD in {Giant_Branch, Subgiant}
    # 'ms'/'rest'      -> keep everything else (incl. NaN / notinCMDsample / binaries)
    # The split is applied to the FULL star pool before the train/val/test split, so
    # each model sees only its own population (SSL + supervised heads both restricted).
    if population_filter:
        pf = str(population_filter).lower()
        evolved_classes = {'Giant_Branch', 'Subgiant'}
        if 'flag_CMD' in kepler_df.columns:
            is_evolved = kepler_df['flag_CMD'].isin(evolved_classes)
        else:
            raise KeyError("population_filter requested but flag_CMD missing from GodoyRivera merge")
        if pf in ('giant_subgiant', 'giants_subgiants', 'evolved', 'giant'):
            mask = is_evolved
        elif pf in ('ms', 'rest', 'dwarf', 'main_sequence'):
            mask = ~is_evolved
        else:
            raise ValueError(f"unknown population_filter={population_filter!r}")
        n_before = len(kepler_df)
        nprot_before = int(kepler_df['Prot'].notna().sum())
        kepler_df = kepler_df[mask].reset_index(drop=True)
        print(f"[get_dfs] population_filter={pf!r}: {n_before} -> {len(kepler_df)} stars "
              f"(surface Prot labels {nprot_before} -> {int(kepler_df['Prot'].notna().sum())})")

    # --- Inject asteroseismic CORE-rotation giant labels (optional; giant model) ---
    # Half the (LC-available, <= max_days) core-rotation giants become SUPERVISED Prot
    # targets forced into TRAIN; the other half are held out, forced into TEST. Core
    # rotation != surface rotation, so this measures whether a giant LC predicts core P.
    # Period is written in DAYS here so the BOUNDS normalization below scales it identically.
    kepler_df['is_core_giant'] = False
    kepler_df['core_split'] = ''
    if core_prot_path:
        core = pd.read_parquet(core_prot_path)
        core['KID'] = pd.to_numeric(core['KID'], errors='coerce').astype('Int64')
        core = core.dropna(subset=['KID', 'prot_core_days'])
        core = core[core['prot_core_days'] <= float(core_prot_max_days)]
        pool_kids = set(pd.to_numeric(kepler_df['KID'], errors='coerce').astype('Int64').dropna().tolist())
        core = core[core['KID'].isin(pool_kids)].drop_duplicates('KID').reset_index(drop=True)
        core_test = core.sample(frac=float(core_prot_test_frac), random_state=int(core_prot_seed))
        core_train = core.drop(core_test.index)
        train_map = {int(k): float(v) for k, v in zip(core_train['KID'], core_train['prot_core_days'])}
        test_map = {int(k): float(v) for k, v in zip(core_test['KID'], core_test['prot_core_days'])}
        all_map = {**train_map, **test_map}
        kid_int = pd.to_numeric(kepler_df['KID'], errors='coerce').astype('Int64')
        core_days = kid_int.map(all_map)
        is_core = core_days.notna()
        n_override = int((is_core & kepler_df['Prot'].notna()).sum())  # core stars that had a surface Prot
        kepler_df.loc[is_core, 'Prot'] = core_days[is_core].astype(float)
        kepler_df.loc[is_core, 'is_core_giant'] = True
        split_map = {**{k: 'train' for k in train_map}, **{k: 'test' for k in test_map}}
        kepler_df.loc[is_core, 'core_split'] = kid_int[is_core].map(split_map)
        print(f"[get_dfs] core-rotation injection: {len(core)} LC-available core giants "
              f"(<= {core_prot_max_days}d) -> train {len(core_train)} / test {len(core_test)} "
              f"(test_frac={core_prot_test_frac}, seed={core_prot_seed}); overrode surface Prot on {n_override}")

    print("total number of samples: ", len(kepler_df))
    print(kepler_df.columns)
    print(f"Parameter value ranges after normalization (prot_transform={prot_transform}):")
    for c in ['Prot', 'logg', 'kmag_abs']:
        if c == 'Prot' and prot_transform == 'log10':
            # TESS-Causal contract: log10(Prot) raw, no BOUNDS scaling.
            # Matches src/tess.py:432-444 + dataset/tess_triplet.py:304-313.
            valid = kepler_df[c].notna() & (kepler_df[c] > 0)
            kepler_df.loc[valid, c] = np.log10(kepler_df.loc[valid, c].astype(float))
            kepler_df.loc[~valid, c] = np.nan
        else:
            kepler_df[c] = (kepler_df[c] - BOUNDS[f'MIN_{c.upper()}']) / (BOUNDS[f'MAX_{c.upper()}'] - BOUNDS[f'MIN_{c.upper()}'])
        print(f"{c}: {kepler_df[c].min():.3f} to {kepler_df[c].max():.3f}, NaNs: {kepler_df[c].isna().sum()}")
    
    plt.hist(kepler_df['logg'])
    plt.xlabel('logg')
    plt.ylabel('pdf')
    plt.savefig(f'{FAME_OUT}/images/logg_hist.png')
    plt.close()
    plt.hist(kepler_df['Prot'])
    plt.xlabel('Prot')
    plt.ylabel('pdf')
    plt.savefig(f'{FAME_OUT}/images/Prot_hist.png')
    plt.close()
    plt.hist(kepler_df['kmag_abs'])
    plt.xlabel('kmag_abs')
    plt.ylabel('pdf')
    plt.savefig(f'{FAME_OUT}/images/kmag_abs_hist.png')
    plt.close()

    if kepler_df['is_core_giant'].any():
        # Force the core-rotation giants to their assigned split: train-half -> train,
        # test-half -> test (none in val). The rest split 80/10/10 as usual.
        is_ctr = (kepler_df['core_split'] == 'train').values
        is_cte = (kepler_df['core_split'] == 'test').values
        core_train_df = kepler_df[is_ctr]
        core_test_df = kepler_df[is_cte]
        rest_df = kepler_df[~(is_ctr | is_cte)]
        if os.environ.get(SKY_ENV):
            raise NotImplementedError("core-rotation giants are forced into train/test by a random draw; "
                                      "not supported with the sky split")
        train_df, test_df = train_test_split(rest_df, test_size=0.2, random_state=1234)
        val_df, test_df = train_test_split(test_df, test_size=0.5, random_state=1234)
        train_df = pd.concat([train_df, core_train_df])
        test_df = pd.concat([test_df, core_test_df])
        print(f"[get_dfs] core giants forced into splits: train+{len(core_train_df)} test+{len(core_test_df)}")
    else:
        _sky = sky_frames(kepler_df, 'kepler', 'KID')
        if _sky is not None:
            train_df, val_df, test_df = _sky
        else:
            train_df, test_df = train_test_split(kepler_df, test_size=0.2, random_state=1234)
            val_df, test_df = train_test_split(test_df, test_size=0.5, random_state=1234)
    if train_frac < 1.0:   # data-size sweep: seeded subset of the training split, val/test unchanged
        n0 = len(train_df); train_df = train_df.sample(frac=float(train_frac), random_state=1234)
        print(f"[get_dfs] train_frac={train_frac}: training split {n0} -> {len(train_df)} rows (val/test unchanged)")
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


def get_dataset(df, transforms, acf_transforms, args):
    dataset_cls = (
        NeighborPairLightCurveDataset if getattr(args, "pair_with_neighbors", False) else LightCurveDataset
    )
    # Catalog-mode (v2): single high-quality Prot scaffold + CI meta scalar; drop
    # the 3 flag broadcast channels. Legacy mode preserves the tier flag channels.
    catalog_mode = getattr(args, "activity_proxy_catalog_path", None) is not None
    flag_keys = () if catalog_mode else ('has_prot', 'has_catalog_prot', 'has_consensus_prot')
    kwargs = dict(
        df=df,
        transforms=transforms,
        target_transforms=transforms,
        acf_transforms=acf_transforms,
        npy_path=args.npy_path,
        seq_len=args.seq_len,
        use_acf=args.use_acf,
        use_fft=args.use_fft,
        use_activity_proxy=getattr(args, "use_activity_proxy", False),
        activity_proxy_flag_keys=flag_keys,
        meta_labels=getattr(args, "meta_labels", []),
        labels=args.prediction_labels,
        dims=args.dims,
        acf_length=args.acf_length,
        crop_type=getattr(args, "crop_type", "non_overlap"),
    )
    if dataset_cls is NeighborPairLightCurveDataset:
        kwargs.update(
            pair_columns=getattr(args, "neighbor_pair_columns", None),
            neighbor_metric=getattr(args, "neighbor_pair_metric", "euclidean"),
            normalize_features=getattr(args, "neighbor_pair_normalize", True),
        )
    return dataset_cls(**kwargs)


def get_sliding_dataset(df, transforms, acf_transforms, args, stride, max_windows=None):
    """Deterministic sliding-window dataset using the SAME preprocessing as get_dataset.

    One sample per (star, window); the same window is fed as both contrastive views,
    so per-window predictions are deterministic. Group by KID downstream to aggregate.
    """
    catalog_mode = getattr(args, "activity_proxy_catalog_path", None) is not None
    flag_keys = () if catalog_mode else ('has_prot', 'has_catalog_prot', 'has_consensus_prot')
    return SlidingWindowLightCurveDataset(
        df=df,
        transforms=transforms,
        target_transforms=transforms,
        acf_transforms=acf_transforms,
        npy_path=args.npy_path,
        seq_len=args.seq_len,
        use_acf=args.use_acf,
        use_fft=args.use_fft,
        use_activity_proxy=getattr(args, "use_activity_proxy", False),
        activity_proxy_flag_keys=flag_keys,
        meta_labels=getattr(args, "meta_labels", []),
        labels=args.prediction_labels,
        dims=args.dims,
        acf_length=args.acf_length,
        crop_type=getattr(args, "crop_type", "non_overlap"),
        stride=int(stride),
        max_windows=max_windows,
    )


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
        model_args = Container(**load_yaml(args_dir)[f'{args.model_name}'])
        assert model_args.meta_dim == len(args.meta_labels), 'inconsistent meta dims'
        conformer_args = Container(**load_yaml(args_dir)['Conformer'])
        if 'ACF' in args.model_name:
            cnn_args = Container(**load_yaml(args_dir)['CNNEncoder'])
            model = MODELS[args.model_name](model_args, transformer_args=conformer_args, cnn_args=cnn_args)
        else:
            model = MODELS[args.model_name](model_args, transformer_args=conformer_args)
        model = init_model(model, model_args)
        model_args = {'model_args': model_args.__dict__,
                    'conformer_args': conformer_args.__dict__,}
        return model, model_args

    elif args.model_name == 'MambaConformerSimSiam':
        model_args = Container(**load_yaml(args_dir)[args.model_name])
        if args.cls_idx != 'None':
            if len(args.prediction_labels) > args.cls_idx:
                model_args.num_cls = len(args.cls_dict)
        model = MODELS[args.model_name](model_args)
        model = init_model(model, model_args)

    elif args.model_name == 'ChronosLC':
        model_args_dict = load_yaml(args_dir)[args.model_name]
        model_args = Container(**model_args_dict)
        backbone = Chronos2LightCurveEncoder(model_args)
        model = MultiTaskSimSiam(backbone, model_args)
        return model, {'model_args': model_args.__dict__}

    elif args.model_name == 'ChronosForecast':
        model_args_dict = load_yaml(args_dir)[args.model_name]
        model_args = Container(**model_args_dict)
        model = ChronosForecastModel(model_args)
        return model, {'model_args': model_args.__dict__}

    elif args.model_name == 'DoubleInputRegressor':
        model_args =  Container(**load_yaml(args_dir)[args.model_name])
        if args.cls_idx != 'None':
            if len(args.prediction_labels) > args.cls_idx:
                model_args.num_cls = len(args.cls_dict)
        cnn_args = Container(**load_yaml(args_dir)['CNNEncoder'])
        astroconf_args = Container(**load_yaml(args_dir)['AstroConformer'])
        conformer_args = Container(**load_yaml(args_dir)['Conformer'])
        light_encoder1 = CNNEncoder(cnn_args)
        light_encoder2 = Astroconformer(astroconf_args)
        light_encoder2 = init_model(light_encoder2, astroconf_args)

        head_size = conformer_args.encoder_dim // conformer_args.num_heads
        rotary_ndims = int(head_size * 0.5)
        pe = RotaryEmbedding(rotary_ndims)
        mixer = ConformerEncoder(conformer_args)
        backbone = DoubleInputRegressor(light_encoder1, light_encoder2, model_args, mixer=mixer, rope=pe)
        
        # Select model wrapper based on ssl_method
        ssl_method = getattr(args, 'ssl_method', 'contrastive')
        if ssl_method == 'vicreg' or using_vicreg:  # Keep backward compatibility
            model = MultiTaskVicReg(backbone, model_args)
        elif ssl_method == 'dualformer':
            # Load DualFormer-specific config
            dualformer_args = Container(**load_yaml(args_dir)['DualFormerLC'])
            # Merge attributes from data-level `args` (e.g. meta_labels lives there,
            # not on the DoubleInputRegressor/MultiEncoder yaml block).
            for attr in ['prediction_labels', 'meta_labels', 'num_cls']:
                if not hasattr(dualformer_args, attr):
                    val = getattr(args, attr, None)
                    if val is None:
                        val = getattr(model_args, attr, None)
                    if val is not None:
                        setattr(dualformer_args, attr, val)
            model = DualFormerSimSiam(backbone, dualformer_args)
        else:  # Default to SimSiam/contrastive
            model = MultiTaskSimSiam(backbone, model_args)
        
        model = init_model(model, model_args)

    elif args.model_name == 'MultiEncoder':
        model_args =  Container(**load_yaml(args_dir)[args.model_name])
        conformer_args = Container(**load_yaml(args_dir)['Conformer'])
        if args.cls_idx != 'None':
            if len(args.prediction_labels) > args.cls_idx:
                model_args.num_cls = len(args.cls_dict)
        backbone = MultiEncoder(model_args, conformer_args)
        
        # Select model wrapper based on ssl_method for MultiEncoder too
        ssl_method = getattr(args, 'ssl_method', 'contrastive')
        if ssl_method == 'dualformer':
            dualformer_args = Container(**load_yaml(args_dir)['DualFormerLC'])
            for attr in ['prediction_labels', 'meta_labels', 'num_cls']:
                if hasattr(model_args, attr) and not hasattr(dualformer_args, attr):
                    setattr(dualformer_args, attr, getattr(model_args, attr))
            model = DualFormerSimSiam(backbone, dualformer_args)
        else:  # Default to SimSiam
            model = MultiTaskSimSiam(backbone, model_args)
        
        model = init_model(model, model_args)
    else:
        raise NotImplementedError

    return model, model_args

def kepler_collate_fn(batch):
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

    return {
        'x1': x1_batch,
        'x2': x2_batch,
        'y': y_batch,
        'mask1': mask1_batch,
        'mask2': mask2_batch,
        'acf_target': acf_targets,
        'info': info_batch
    }

def test_dataset_samples(dataset, num_iters=100):
    # Channel-stack order, matches dataset.py:transform_data:
    #   flux_std, flux_med, [proxy_long, proxy_mid], ACF, LS, [flag channels...]
    # In catalog-mode (kepler_activity_v2) the flag channels are empty -> 6 channels.
    channels_names = ['Flux (z-score)', 'Flux (median norm)',
                      'proxy_long', 'proxy_mid', 'ACF', 'LS']
    for fk in getattr(dataset, 'activity_proxy_flag_keys', ()) or ():
        channels_names.append(fk)
    for i in range(num_iters):
        fig, ax = plt.subplots(1, 2, figsize=(16, 9))
        print(f"testing sample {i}")
        data, data2, y, _, _,  info = dataset[i]
        flux = data[0]
        flux2 = data2[0]
        time = info.get('time')
        print("stats flux: ", flux.max(), flux.min(), flux.mean(), np.median(flux), flux.std())
        print("stats flux2: ", flux2.max(), flux2.min(), flux2.mean(), np.median(flux2), flux2.std())
        if time is not None and len(time) > 0:
            print('time first element: ', time[0])
        ax[0].plot(flux, label=channels_names[0], alpha=0.7)
        ax[1].plot(flux2, label=channels_names[0], alpha=0.7)
        
        if data.shape[0] > 1:
            for c in range(1, data.shape[0]):
                name = channels_names[c] if c < len(channels_names) else f'ch{c}'
                ax[0].plot(data[c], label=name, alpha=0.5)
                ax[1].plot(data2[c], label=name, alpha=0.5)
                
        ax[0].set_title(f"ID: {info['ID']}")
        ax[0].legend()
        ax[1].set_title(f"ID: {info['ID']}")
        ax[1].legend()
        fig.suptitle(f"Sample {i}: {info['ID']}")
        plt.savefig(f'{FAME_OUT}/images/kepler_{i}.png')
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

    # GPU-utilization knobs (see ~/gpu_utilization.md). Cheap, low-risk, global.
    torch.set_float32_matmul_precision('high')         # TF32 for residual fp32 matmul
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True              # autotune conv algos per shape
    torch.backends.cudnn.deterministic = False         # NEVER True in production

    local_rank, world_size, gpus_per_node = setup()

    # Parse CLI arguments
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('config', nargs='?', default=f'{REPO}/configs/encoders/kepler_leakfree.yaml',
                        help='Path to config YAML file')
    parser.add_argument('--full_dataset', '--full-dataset', action='store_true',
                        help='Run inference on the full dataset (train+val+test) instead of just val+test')
    parser.add_argument('--n_samples', type=int, default=0,
                        help='Limit dataset to first N samples (0 = no limit, useful for quick tests)')
    parser.add_argument('--sliding-window', '--sliding_window', action='store_true',
                        help='Deterministic sliding-window inference: tile each LC into '
                             'overlapping windows, feed each as both views, aggregate per-star '
                             '(mean/std/median of quantiles). See SlidingWindowLightCurveDataset.')
    parser.add_argument('--sliding-stride-days', '--sliding_stride_days', type=float, default=90.0,
                        help='Stride between sliding windows, in days (default 90).')
    parser.add_argument('--sliding-split', '--sliding_split', type=str, default='test',
                        choices=['test', 'val', 'full'],
                        help="Which split to slide over: 'test' (default, for validation), "
                             "'val', or 'full' (whole catalog).")
    parser.add_argument('--sliding-max-windows', '--sliding_max_windows', type=int, default=0,
                        help='Cap windows per star (0 = no cap).')
    cli_args, _ = parser.parse_known_args()
    args_dir = cli_args.config
    full_dataset_mode = cli_args.full_dataset
    n_samples_limit = cli_args.n_samples
    sliding_window_mode = cli_args.sliding_window
    sliding_stride_days = cli_args.sliding_stride_days
    sliding_split = cli_args.sliding_split
    sliding_max_windows = cli_args.sliding_max_windows if cli_args.sliding_max_windows > 0 else None
    if sliding_window_mode:
        print(f"*** SLIDING-WINDOW MODE: split={sliding_split}, stride={sliding_stride_days}d ***")
    if args_dir != f'{REPO}/configs/encoders/kepler_leakfree.yaml':
        print(f"Using config from CLI: {args_dir}")
    if full_dataset_mode:
        print("*** FULL DATASET MODE: will run inference on train+val+test ***")

    data_args = Container(**load_yaml(args_dir)['Data'])
    
    # If loading checkpoint, use its directory as log_dir
    if data_args.load_checkpoint and hasattr(data_args, 'checkpoint_path') and data_args.checkpoint_path:
        checkpoint_dir = os.path.dirname(data_args.checkpoint_path)
        print(f"Loading checkpoint from {data_args.checkpoint_path}")
        print(f"Using checkpoint directory as log_dir: {checkpoint_dir}")
        data_args.log_dir = checkpoint_dir
    else:
        # Create new timestamped directory for new runs
        current_date = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M")
        os.makedirs(f"{data_args.log_dir}", exist_ok=True)
        os.makedirs(f"{data_args.log_dir}/{current_date}", exist_ok=True)
        data_args.log_dir = f"{data_args.log_dir}/{current_date}"


    train_df, val_df, test_df, cls_dict = get_dfs(
        filter_df=False,
        prot_transform=getattr(data_args, 'prot_transform', 'bounds'),
        activity_proxy_catalog_path=getattr(data_args, 'activity_proxy_catalog_path', None),
        population_filter=getattr(data_args, 'population_filter', None),
        core_prot_path=getattr(data_args, 'core_prot_path', None),
        core_prot_test_frac=getattr(data_args, 'core_prot_test_frac', 0.5),
        core_prot_seed=getattr(data_args, 'core_prot_seed', 1234),
        core_prot_max_days=getattr(data_args, 'core_prot_max_days', 70.0),
        prot_label_path=getattr(data_args, 'prot_label_path', None),
        prot_label_col=getattr(data_args, 'prot_label_col', 'adopted_Prot'),
        prot_label_ci_col=getattr(data_args, 'prot_label_ci_col', 'CI80_rel'),
        prot_label_max_ci=getattr(data_args, 'prot_label_max_ci', 0.4),
        train_frac=getattr(data_args, 'train_frac', 1.0),
    )
    cls_weight = torch.ones(len(cls_dict), device=local_rank)
    cls_weight[-1] = 0.01 # background class
    data_args.cls_dict = cls_dict
    data_args.cls_weight = cls_weight.cpu().numpy()
    max_std = getattr(data_args, 'max_std', None)
    if max_std is None:
        maxstd_sample_limit = getattr(data_args, "maxstd_sample_limit", 200000)
        max_std = compute_dataset_maxstd(train_df, data_args.npy_path, sample_limit=maxstd_sample_limit)
        data_args.max_std = max_std
    # Create transforms for input (normalized lightcurve only, no ACF/FFT)
    if data_args.preprocess_type == 'DESA':
        steps = [MovingAvg(25)]
        if getattr(data_args, 'use_activity_proxy', False):
            steps.append(ActivityProxy(
                long_n_prot=getattr(data_args, 'activity_proxy_long_n_prot', 6.0),
                long_stride_in_prot=getattr(data_args, 'activity_proxy_long_stride_in_prot', 1.0),
                long_window_days=getattr(data_args, 'activity_proxy_long_days', 90.0),
                long_stride_days=getattr(data_args, 'activity_proxy_long_stride_days', 9.0),
                long_max_seq_fraction=getattr(data_args, 'activity_proxy_long_max_seq_fraction', 0.5),
                mid_n_prot=getattr(data_args, 'activity_proxy_mid_n_prot', 1.0),
                mid_stride_in_prot=getattr(data_args, 'activity_proxy_mid_stride_in_prot', 1.0),
                mid_detrend_points=getattr(data_args, 'activity_proxy_mid_detrend_points', 10),
                default_prot_days=getattr(data_args, 'activity_proxy_default_prot_days', 15.0),
                force_const_prot=getattr(data_args, 'activity_proxy_force_const_prot', None),
                prot_key=getattr(data_args, 'activity_proxy_prot_key', 'Prot_window'),
            ))
        steps += [
            ACF(max_lag_day=None, max_len=int(data_args.seq_len)),
            LombScargle(seq_len=int(data_args.seq_len), method='fast', normalize=True, max_freq=getattr(data_args, 'max_freq', None)) if getattr(data_args, 'use_lombscargle', False) else FFT(seq_len=int(data_args.seq_len), normalize=True),
            Normalize(['std', 'median']),
            ToTensor(),
        ]
        kepler_transforms = Compose(steps)
    elif data_args.preprocess_type == 'astroconformer':
        kepler_transforms = build_astroconformer_preprocess(use_quality_flag=False, use_acf=data_args.use_acf,
        acf_kwargs={'max_lag_day':None, 'max_len':int(data_args.seq_len), 'normalize':True})
    else:
        raise NotImplementedError ('only DESA or astroconformer preprocess are implemented')
    
    if data_args.acf_length  > 0:
        # Create separate transforms for ACF target computation (on full lightcurve)
        kepler_acf_transforms = Compose([MovingAvg(25),
                                    Normalize(['std']),
                                    ACF(max_lag_day=data_args.acf_length//48,
                                    max_len=int(data_args.acf_length), day_cadence=1/48),
                                    ToTensor(), ])
    else:
        kepler_acf_transforms = None
    
    # generate_transformation_plots()

    using_chronos_ssl = data_args.model_name == 'ChronosLC'
    using_chronos_forecast = data_args.model_name == 'ChronosForecast'
    using_chronos = using_chronos_ssl or using_chronos_forecast
    print("using chronos: ", using_chronos)


    # In full_dataset mode, merge all splits into one for inference
    if full_dataset_mode:
        full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
        if n_samples_limit > 0:
            full_df = full_df.iloc[:n_samples_limit].copy().reset_index(drop=True)
        print(f"Full dataset mode: {len(full_df)} stars (train={len(train_df)}, val={len(val_df)}, test={len(test_df)})")

    if using_chronos:
        print("creating chronos dataset")
        train_dataset = get_chronos_dataset(train_df, kepler_transforms, data_args)
        val_dataset = get_chronos_dataset(val_df, kepler_transforms, data_args)
        test_dataset = get_chronos_dataset(test_df, kepler_transforms, data_args)
        collate_function = chronos_collate_fn
    else:
        print("creating regular dataset")
        train_dataset = get_dataset(train_df, kepler_transforms, kepler_acf_transforms, data_args)
        val_dataset = get_dataset(val_df, kepler_transforms, kepler_acf_transforms, data_args)
        test_dataset = get_dataset(test_df, kepler_transforms, kepler_acf_transforms, data_args)
        collate_function = kepler_collate_fn

    if full_dataset_mode:
        if using_chronos:
            full_dataset = get_chronos_dataset(full_df, kepler_transforms, data_args)
        else:
            full_dataset = get_dataset(full_df, kepler_transforms, kepler_acf_transforms, data_args)
        print(f"Full dataset created: {len(full_dataset)} samples")

    if not full_dataset_mode:
        if using_chronos:
            test_loader = DataLoader(val_dataset, batch_size=2, collate_fn=collate_function)
            test_chronos_loader(test_loader, num_batches=2)
        else:
            test_dataset_samples(val_dataset, num_iters=10)
    
    # for i in range(5):
    #     print(f'---------{i}--------')
    #     d = train_dataset[i]
    # exit()
    
    num_workers = infer_num_workers()

    # GPU-utilization: pin_memory for fast H2D, persistent_workers to skip per-epoch
    # respawn, prefetch_factor=4 to keep the GPU fed (defaults to 2 which is often
    # too low for transforms with FFT/ACF/proxy work). See ~/gpu_utilization.md s.3.
    _dl_kwargs = dict(
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        prefetch_factor=4 if num_workers > 0 else None,
    )

    train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset, num_replicas=world_size, rank=local_rank)
    train_dataloader = DataLoader(train_dataset,
                                batch_size=int(data_args.batch_size), \
                                num_workers=num_workers,
                                collate_fn=collate_function,
                                sampler=train_sampler,
                                drop_last=True,
                                **_dl_kwargs)


    val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, num_replicas=world_size, rank=local_rank)
    val_dataloader = DataLoader(val_dataset,
                                batch_size=int(data_args.batch_size),
                                collate_fn=collate_function,
                                sampler=val_sampler, \
                                num_workers=num_workers,
                                drop_last=True,
                                **_dl_kwargs)

    test_sampler = torch.utils.data.distributed.DistributedSampler(test_dataset, num_replicas=world_size, rank=local_rank)
    test_dataloader = DataLoader(test_dataset,
                                batch_size=int(data_args.batch_size),
                                collate_fn=collate_function,
                                sampler=test_sampler, \
                                num_workers=num_workers,
                                drop_last=True,
                                **_dl_kwargs)

    if full_dataset_mode:
        full_sampler = torch.utils.data.distributed.DistributedSampler(full_dataset, num_replicas=world_size, rank=local_rank)
        full_dataloader = DataLoader(full_dataset,
                                    batch_size=int(data_args.batch_size),
                                    collate_fn=collate_function,
                                    sampler=full_sampler,
                                    num_workers=num_workers,
                                    drop_last=False,
                                    **_dl_kwargs)

    print("datasets sizes: ", len(train_dataset), len(val_dataset), len(test_dataset))
    
    model, model_args = get_model(data_args, args_dir)
    model = init_model(model, data_args)
    model = model.to(local_rank)
    # find_unused_parameters=True costs 10-30% per step (gpu_utilization.md s.5).
    # Kept True here because DualFormerSimSiam has conditional heads (regression /
    # autoregressive / classification) that can produce dead params depending on
    # config. Flip to False after a short canary run and verify no crash.
    model = DDP(
        model,
        device_ids=[local_rank],
        find_unused_parameters=True,
        gradient_as_bucket_view=True,   # skips a buffer copy in AllReduce; always safe
        broadcast_buffers=False,        # we don't rely on synced BN running stats
    )
    base_model = model.module if hasattr(model, 'module') else model
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Number of parameters in model: {num_params}")

    optim_args = Container(**load_yaml(args_dir)['Optimization'])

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

    # Select trainer based on model type and ssl_method
    ssl_method = getattr(data_args, 'ssl_method', 'contrastive')
    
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
    elif ssl_method == 'dualformer':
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
            duality_type='quadratic',  # MSE(emb1·proj1, emb2·proj2)
            ssl_objective=getattr(data_args, 'ssl_objective', 'duality'),  # SSL-objective ablation
            prediction_label_weights=getattr(optim_args, 'prediction_label_weights', None),
            scheduler=None,
            scaler=None,
            precision=getattr(data_args, 'precision', 'fp32'),
        )
    else:
        # Default to ContrastiveTrainer for 'contrastive' and 'vicreg'
        trainer = ContrastiveTrainer(model=model, optimizer=optimizer,
                                criterion=reg_loss_fn,
                                cls_criterion=cls_loss_fn,
                                output_dim=len(data_args.prediction_labels),
                                scaler=None,
                                scheduler=None,
                                train_dataloader=train_dataloader,
                                val_dataloader=val_dataloader,
                                device=local_rank,
                                num_quantiles=num_quantiles,
                                log_path=data_args.log_dir,
                                range_update=None,
                                accumulation_step=1,
                                max_iter=np.inf,
                                cls_idx=data_args.cls_idx,
                                num_cls = len(data_args.cls_dict),
                                ssl_weight=data_args.ssl_weight,
                                lambda_inv=data_args.lambda_inv,
                                lambda_var=data_args.lambda_var,
                                lambda_cov=data_args.lambda_cov,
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
    "transforms": str(kepler_transforms),
    }

    if data_args.load_checkpoint:
        mode = data_args.mode
        # Preserve current-run IO paths so they aren't clobbered by the stale paths
        # baked into older complete_config.yaml files.
        preserved = {
            'log_dir': data_args.log_dir,
            'npy_path': getattr(data_args, 'npy_path', None),
            'data_dir': getattr(data_args, 'data_dir', None),
            'checkpoint_path': data_args.checkpoint_path,
        }
        checkpoint_parent_dir = os.path.dirname(data_args.checkpoint_path)
        complete_config_path = os.path.join(checkpoint_parent_dir, f'{data_args.exp_name}_{data_args.model_name}_complete_config.yaml')
        if  os.path.exists(complete_config_path):
            with open(complete_config_path, 'r') as f:
                complete_config = json.load(f)
            print("Loading complete config from ", complete_config_path)
            data_args = Container(**complete_config['data_args'])
            data_args.mode = mode
            for k, v in preserved.items():
                if v is not None:
                    setattr(data_args, k, v)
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
                            early_stopping=getattr(data_args, 'early_stopping', 60),
                            best='loss', conf=True)
        if local_rank == 0:
            output_filename = f'{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_fitres.json'
            with open(output_filename, "w") as f:
                json.dump(fit_res, f, indent=2)
            fig, axes = plot_fit(fit_res, legend=data_args.exp_name, train_test_overlay=True)
            plt.savefig(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_fit.png")
            plt.clf()
            
            # Run training diagnostics (auxiliary losses + duality analysis)
            diagnostics_dir = f"{data_args.log_dir}/diagnostics"
            svd_dir = f"{data_args.log_dir}/svd_features" if os.path.exists(f"{data_args.log_dir}/svd_features") else None
            run_training_diagnostics(output_filename, svd_dir, diagnostics_dir)
    
    if data_args.mode == 'postproccess':
        print(f"loading featuers and dataframe from {data_args.postprocess_dir}...")
        data_args.log_dir = data_args.postprocess_dir 
        features_test = np.load(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_features.npy")
        df = pd.read_csv(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_preds.csv")


    elif sliding_window_mode:
        # Deterministic sliding-window inference. Tile each LC into overlapping windows
        # (stride = sliding_stride_days), feed each window as BOTH views, then aggregate
        # per-star: mean/std of the median prediction (epistemic) + median quantiles (CQR).
        import analysis.sliding_window_aggregate as swa

        stride_samples = int(round(sliding_stride_days * 48))  # 30-min Kepler cadence
        label = 'Prot' if 'Prot' in data_args.prediction_labels else data_args.prediction_labels[0]
        prot_transform = getattr(data_args, 'prot_transform', 'bounds')

        if sliding_split == 'full':
            slide_df = full_df if full_dataset_mode else pd.concat(
                [train_df, val_df, test_df], ignore_index=True)
        elif sliding_split == 'val':
            slide_df = val_df
        else:
            slide_df = test_df
        if n_samples_limit > 0:
            slide_df = slide_df.iloc[:n_samples_limit].copy().reset_index(drop=True)

        print(f"*** Sliding-window inference: split={sliding_split} ({len(slide_df)} stars), "
              f"stride={sliding_stride_days}d ({stride_samples} samples) ***")

        # Lightweight predict: 100k+ windows make the per-window SVD/emb/proj/feature
        # accumulation a memory+gather bomb, and we only need preds/targets/KID here.
        trainer.skip_feature_extraction = True

        def _slide_predict(df_split):
            ds = get_sliding_dataset(df_split, kepler_transforms, kepler_acf_transforms,
                                     data_args, stride=stride_samples,
                                     max_windows=sliding_max_windows)
            sampler = torch.utils.data.distributed.DistributedSampler(
                ds, num_replicas=world_size, rank=local_rank, shuffle=False)
            loader = DataLoader(ds, batch_size=int(data_args.batch_size),
                                collate_fn=collate_function, sampler=sampler,
                                num_workers=num_workers, drop_last=False, **_dl_kwargs)
            preds, _cls, targets, features, info, _loss = trainer.predict(
                loader, device=local_rank, load_best=False)
            if world_size > 1:
                preds, targets, features, info = aggregate_predictions(
                    preds, targets, features, info, device=local_rank)
            return preds, targets, info

        slide_preds, slide_targets, slide_info = _slide_predict(slide_df)
        # Always slide the val split too, for split-CQR calibration of the per-star intervals.
        val_preds, val_targets, val_info = _slide_predict(val_df)

        if local_rank == 0:
            for key in ['features_output_space', 'features_input_space', 'emb1', 'emb2',
                        'proj1', 'proj2', 'singular_values_1', 'singular_values_2', 'acf', 'fft']:
                slide_info.pop(key, None)
                val_info.pop(key, None)

            test_long = swa.windows_to_long_df(slide_preds, slide_targets, slide_info,
                                               optim_args.quantiles, data_args.prediction_labels, label)
            val_long = swa.windows_to_long_df(val_preds, val_targets, val_info,
                                              optim_args.quantiles, data_args.prediction_labels, label)

            tag = f"{data_args.exp_name}_{data_args.model_name}_sliding_{sliding_split}"
            test_long.to_csv(f"{data_args.log_dir}/{tag}_windows.csv", index=False)
            val_long.to_csv(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_sliding_val_windows.csv", index=False)
            print(f"[sliding] saved per-window predictions: {len(test_long)} (split), {len(val_long)} (val)")

            star_df, metrics = swa.run(test_long, val_long, optim_args.quantiles,
                                       data_args.prediction_labels, label=label,
                                       prot_transform=prot_transform)
            star_path = f"{data_args.log_dir}/{tag}_perstar.csv"
            star_df.to_csv(star_path, index=False)
            print(f"[sliding] saved {len(star_df)} per-star aggregates -> {star_path}")
            print("[sliding] metrics:")
            for k, v in metrics.items():
                print(f"    {k}: {v}")
            import json as _json
            with open(f"{data_args.log_dir}/{tag}_metrics.json", 'w') as _f:
                _json.dump(metrics, _f, indent=2)

    elif full_dataset_mode:
        # Full dataset inference mode: predict on all stars
        print(f"*** Full dataset inference: {len(full_dataset)} samples ***")
        print("Predicting on full dataset...")
        preds_full, preds_cls_full, targets_full, features_full, info_full, full_loss = trainer.predict(full_dataloader, device=local_rank, load_best=False)

        if world_size > 1:
            preds_full, targets_full, features_full, info_full = aggregate_predictions(
                preds_full, targets_full, features_full, info_full, device=local_rank
            )

        if local_rank == 0:
            print(f"Full dataset results: preds={preds_full.shape}, targets={targets_full.shape}, features={features_full.shape}")

            # Remove large arrays from info before saving
            for key in ['acf', 'fft', 'features_output_space', 'features_input_space',
                        'emb1', 'emb2', 'proj1', 'proj2', 'singular_values_1', 'singular_values_2']:
                info_full.pop(key, None)

            df_full = save_predictions_to_dataframe(preds_full, targets_full, info_full,
                                                    data_args.prediction_labels,
                                                    optim_args.quantiles,
                                                    cls_labels=[], preds_cls=None,
                                                    cls_idx=0, id_name='KID')
            # Same log10 -> days inversion as the test/val path above so the full
            # predictions CSV is unit-consistent across all three splits.
            _prot_transform_full = getattr(data_args, 'prot_transform', 'bounds')
            if _prot_transform_full == 'log10' and 'Prot' in data_args.prediction_labels:
                _q_cols_full = [f'pred_Prot_q{q:.3f}' for q in optim_args.quantiles]
                _prot_cols_full = ['target_Prot'] + [c for c in _q_cols_full if c in df_full.columns]
                for _c in _prot_cols_full:
                    df_full[_c] = np.power(10.0, df_full[_c].astype(float))
                print(f"[log10->days] inverted full Prot columns: {_prot_cols_full}")
            full_preds_path = f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_full_preds.csv"
            df_full.to_csv(full_preds_path, index=False)
            print(f"Full predictions ({len(df_full)} rows) saved to {full_preds_path}")

            full_features_path = f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_full_features.npy"
            np.save(full_features_path, features_full)
            print(f"Full features {features_full.shape} saved to {full_features_path}")

    else:
        print("len val/test/train dataloader: ", len(val_dataloader), len(test_dataloader), len(train_dataloader))
        # trainer.val_max_iter = 50 # Removed limit to get full validation set for concept extraction
        # Predict on Validation Set (Full)
        print("Predicting on Validation Set...")
        preds_val, preds_cls_val, targets_val, features_val, info_val, val_loss = trainer.predict(val_dataloader, device=local_rank)

        # Predict on Test Set (Full)
        print("Predicting on Test Set...")
        # trainer.val_max_iter = 50
        preds, preds_cls, targets, features_test, info, test_loss = trainer.predict(test_dataloader, device=local_rank)
        
        print("targets: ", targets[:10])
        
        if world_size > 1:
            # Aggregate Test Results
            preds, targets, features_test, info = aggregate_predictions(
                preds, targets, features_test, info, device=local_rank
            )
            # Aggregate Validation Results
            preds_val, targets_val, features_val, info_val = aggregate_predictions(
                preds_val, targets_val, features_val, info_val, device=local_rank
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
            for key in ['features_output_space', 'features_input_space', 'emb1', 'emb2', 'proj1', 'proj2', 'singular_values_1', 'singular_values_2', 'acf', 'fft']:
                if key in info:
                    if key in ['acf', 'fft']:
                        pass # Don't save ACFs/FFTs for now as they are too large
                        info.pop(key)
                    else:
                        svd_features[key] = info.pop(key)
            
            df = save_predictions_to_dataframe(preds_cqr, targets, info,
                                                data_args.prediction_labels,
                                                optim_args.quantiles,
                                                cls_labels = [],
                                                preds_cls=None,
                                                cls_idx=0,
                                                id_name='APOGEE_ID')
            # If we trained on log10(Prot), the saved targets/preds are in log10(days).
            # Invert to physical days so downstream (postprocess_lightcurve, isotropy,
            # concepts, plotting) sees the same units as the BOUNDS-trained canonical
            # runs. logg/kmag_abs remain BOUNDS-normalised and are handled by
            # bounds_for_post below.
            _prot_transform = getattr(data_args, 'prot_transform', 'bounds')
            if _prot_transform == 'log10' and 'Prot' in data_args.prediction_labels:
                _q_cols = [f'pred_Prot_q{q:.3f}' for q in optim_args.quantiles]
                _prot_cols = ['target_Prot'] + [c for c in _q_cols if c in df.columns]
                for _c in _prot_cols:
                    df[_c] = np.power(10.0, df[_c].astype(float))
                print(f"[log10->days] inverted Prot columns: {_prot_cols}")
            df.to_csv(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_preds.csv", index=False)
            
            # Save Test SVD features
            if svd_features:
                svd_dir = f"{data_args.log_dir}/svd_features"
                os.makedirs(svd_dir, exist_ok=True)
                for key, value in svd_features.items():
                    np.save(f"{svd_dir}/{key}.npy", value)
                print(f"Saved Test SVD features to {svd_dir}/")
                for key, value in svd_features.items():
                    print(f"  {key}: {value.shape if hasattr(value, 'shape') else type(value)}")

            # --- Save Validation Set Results (for Concept Analysis) ---
            print("\nSaving Validation Set Results...")
            # Ideally we calibrate validation preds too if we used them, but here raw is fine for concepts
            # Or we can just save the raw validation predictions/targets/info
            
            # Extract SVD features from validation info
            svd_features_val = {}
            for key in ['features_output_space', 'features_input_space', 'emb1', 'emb2', 'proj1', 'proj2', 'singular_values_1', 'singular_values_2']:
                if key in info_val:
                    svd_features_val[key] = info_val.pop(key)

            # Create Val DataFrame (using raw predictions, no CQR needed for feature analysis)
            # Re-shape preds_val to CQR shape for compatibility if needed, or just standard save
            # save_predictions_to_dataframe expects [N, Vars, Quantiles]
            df_val = save_predictions_to_dataframe(preds_val, targets_val, info_val,
                                                data_args.prediction_labels,
                                                optim_args.quantiles,
                                                cls_labels = [],
                                                preds_cls=None,
                                                cls_idx=0,
                                                id_name='APOGEE_ID')
            if _prot_transform == 'log10' and 'Prot' in data_args.prediction_labels:
                _q_cols_val = [f'pred_Prot_q{q:.3f}' for q in optim_args.quantiles]
                _prot_cols_val = ['target_Prot'] + [c for c in _q_cols_val if c in df_val.columns]
                for _c in _prot_cols_val:
                    df_val[_c] = np.power(10.0, df_val[_c].astype(float))
                print(f"[log10->days] inverted val Prot columns: {_prot_cols_val}")
            df_val.to_csv(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_val_preds.csv", index=False)

            # Save Validation SVD features
            if svd_features_val:
                svd_dir_val = f"{data_args.log_dir}/svd_features_val"
                os.makedirs(svd_dir_val, exist_ok=True)
                for key, value in svd_features_val.items():
                    np.save(f"{svd_dir_val}/{key}.npy", value)
                print(f"Saved Validation SVD features to {svd_dir_val}/")
                for key, value in svd_features_val.items():
                    print(f"  {key}: {value.shape if hasattr(value, 'shape') else type(value)}")
            
            print("df: ", df.head())
            print(f'predictions with shape: {df.shape} saved in', f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_preds.csv")

            np.save(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_features.npy", features_test)
            print(f"features with shape {features_test.shape} saved in ", f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_features.npy")

            if local_rank == 0:
                print("postprocessing...")
                umap_props = data_args.prediction_labels + ['var_class']
                scatter_props = data_args.prediction_labels
                # log10(Prot) runs: Prot columns already inverted to days above, so
                # drop Prot keys from BOUNDS to make scale_prop a no-op for Prot
                # (logg/kmag_abs are still BOUNDS-normalised and need the affine map).
                if _prot_transform == 'log10':
                    bounds_for_post = {k: v for k, v in BOUNDS.items()
                                       if k not in ('MAX_PROT', 'MIN_PROT')}
                else:
                    bounds_for_post = BOUNDS
                postprocess_lightcurve(df, features_test, umap_props=umap_props,
                 scatter_props=scatter_props, color_col=None, bounds=bounds_for_post,
                save_dir=f'{data_args.log_dir}/figs_{data_args.model_name}')
                # plot_umap mutates df in place with umap_x/umap_y; re-save so the
                # CSV on disk has them. Lets UMAPs be re-colored by any catalog
                # column later without re-running inference or re-fitting UMAP.
                if {'umap_x', 'umap_y'}.issubset(df.columns):
                    df.to_csv(f"{data_args.log_dir}/{data_args.exp_name}_{data_args.model_name}_preds.csv", index=False)
                    print(f"re-saved preds.csv with umap_x/umap_y ({len(df)} rows)")

            # Run analysis
            if local_rank == 0:
                print("\n" + "="*80)
                print("RUNNING AUTOMATED ANALYSIS")
                print("="*80)
                
                analysis_dir = f'{data_args.log_dir}/analysis'
                
                # SVD Analysis
                try:
                    import sys
                    sys.path.append(f'{REPO}/analysis')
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

                # Isotropy Analysis
                try:
                    sys.path.append(f'{REPO}/analysis')
                    from analyze_isotropy import run_isotropy_analysis
                    
                    # We pass the Test dataloader. The function will also plot a reference Isotropic Gaussian.
                    run_isotropy_analysis(
                        trainer=trainer,
                        dataloaders={'Test': test_dataloader},
                        device=local_rank,
                        output_dir=f'{analysis_dir}/isotropy',
                        max_iter=getattr(data_args, 'isotropy_max_iter', None),
                        params=['snr', 'Teff', 'logg', 'FeH', 'KMAG', 'kmag_abs']
                    )
                except Exception as e:
                    print(f"Isotropy analysis failed: {e}")
                    import traceback
                    traceback.print_exc()
                
                print("\n" + "="*80)
                print("ALL ANALYSIS COMPLETE!")
                print(f"Results saved to: {analysis_dir}")
                print("="*80)




    
