from __future__ import annotations
"""
Multimodal Dataset Framework

This module provides functionality to create a unified multimodal dataset that combines
light curve data (Kepler, TESS) and spectroscopic data (LAMOST, APOGEE, GALAH) using Gaia DR3
as the universal cross-matching identifier.

Main function:
    get_dfs(): Load and merge all modality DataFrames into unified multimodal dataset

Design decisions:
    - Primary identifier: Gaia DR3 source_id
    - Multiple observations: Create separate rows for each unique observation
    - Quality filtering: None applied; SNR stored in columns for downstream filtering
    - Modality combinations: All pairs included (LC+LC, LC+Spec, Spec+Spec)
"""

import pandas as pd
import numpy as np
import os
import json
from pathlib import Path
from typing import Optional, List, Dict, Tuple, Union
import warnings
os.system("pip install astroquery")
from astropy.coordinates import SkyCoord
from astropy import units as u
from astroquery.gaia import Gaia
from astropy.table import Table

# Type aliases
DataFrame = pd.DataFrame


def get_dfs(
    min_modalities: int = 1,
    cache_dir: str = '/home/ilay.kamai/work/multimodal',
    use_cache: bool = False,
    rebuild_crossmatch: bool = False
) -> DataFrame:
    """
    Load and merge all modality DataFrames into unified multimodal dataset.

    This is the main public API function that orchestrates the entire pipeline:
    1. Load individual modality dataframes (Kepler, TESS, LAMOST, APOGEE)
    2. Build/load Gaia cross-reference tables
    3. Merge on Gaia DR3 source_id
    4. Handle multi-observation cases (create separate rows)
    5. Add modality metadata
    6. Filter to objects with at least min_modalities
    7. Validate and cache result

    Parameters
    ----------
    min_modalities : int, default=1
        Minimum number of modalities required per object.
        Objects with fewer modalities will be filtered out.
    cache_dir : str, default='/home/ilay.kamai/work/multimodal'
        Directory for cached files (crossmatch tables and final dataframe)
    use_cache : bool, default=False
        If True, load cached multimodal dataframe if available.
        If False, rebuild from scratch.
    rebuild_crossmatch : bool, default=False
        If True, rebuild Gaia cross-match tables even if cached.

    Returns
    -------
    pd.DataFrame
        Unified multimodal dataframe with schema:
        - Core IDs: gaia_source_id, row_id, modalities, n_modalities
        - Survey IDs: KID, TIC, lamost_obsid, apogee_id, galah_sobject_id
        - File paths: kepler_path, tess_paths, lamost_path, apogee_path, galah_path
        - Parameters: teff, logg, feh, prot
        - Metadata: ra, dec, distance, kmag, kmag_abs
        - Quality: lamost_snr, apogee_snr, galah_snr, lamost_snr[g,u,r,i]
        - Flags: has_kepler, has_tess, has_lamost, has_apogee, has_galah, has_lc, has_spectra
        - Multi-obs: observation_index, total_observations

    Examples
    --------
    >>> # Get all objects with 2+ modalities
    >>> df = get_dfs(min_modalities=2)
    >>> print(f"Total objects: {df['gaia_source_id'].nunique()}")
    >>> print(f"Total rows: {len(df)}")

    >>> # Get only objects with 3+ modalities
    >>> df_rich = get_dfs(min_modalities=3)

    >>> # Force rebuild (ignore cache)
    >>> df_fresh = get_dfs(use_cache=False)
    """
    # Create cache directory if it doesn't exist
    cache_dir_path = Path(cache_dir)
    cache_dir_path.mkdir(parents=True, exist_ok=True)

    cache_file = cache_dir_path / f'multimodal_df_min{min_modalities}.parquet'

    # Check for cached dataframe
    if use_cache and cache_file.exists():
        print(f"Loading cached multimodal dataframe from {cache_file}")
        df = pd.read_parquet(cache_file)
        print(f"Loaded {len(df)} rows, {df['gaia_source_id'].nunique()} unique objects")
        _print_statistics(df)
        return df

    print("Building multimodal dataframe from scratch...")

    # Step 1: Load individual modality dataframes
    print("\n[1/8] Loading Kepler dataframe...")
    kepler_df = _load_kepler_df()
    print(f"  Loaded {len(kepler_df)} Kepler objects")

    print("\n[3/8] Loading LAMOST dataframe...")
    lamost_df = _load_lamost_df()
    print(f"  Loaded {len(lamost_df)} LAMOST observations")

    print("\n[4/8] Loading APOGEE dataframe...")
    apogee_df = _load_apogee_df()
    print(f"  Loaded {len(apogee_df)} APOGEE observations")

    print("\n[5/8] Loading GALAH dataframe...")
    galah_df = _load_galah_df()
    print(f"  Loaded {len(galah_df)} GALAH observations")

    print("\n[2/8] Loading TESS dataframe...")
    tess_df = _load_tess_df()
    print(f"  Loaded {len(tess_df)} TESS objects")


    # Step 3: Merge modalities on Gaia ID
    print("\n[6/8] Merging modalities on Gaia DR3 source_id...")
    merged_df = _merge_modalities(kepler_df, tess_df, lamost_df, apogee_df, galah_df)
    print(f"  Merged to {len(merged_df)} rows")

    # Step 4: Handle multi-observation cases
    print("\n[7/8] Handling multi-observation cases...")
    exploded_df = _explode_observations(merged_df)
    print(f"  Exploded to {len(exploded_df)} rows")

    # Step 5: Add modality metadata
    print("\n[8/8] Adding modality metadata and filtering...")
    final_df = _add_modality_columns(exploded_df)

    # Filter to min_modalities
    final_df = final_df[final_df['n_modalities'] >= min_modalities].copy()
    print(f"  Filtered to {len(final_df)} rows with {min_modalities}+ modalities")

    # Step 6: Add Gaia parameters (ruwe, extinction)
    final_df = _add_gaia_params(final_df)
    print("final_df columns: ", final_df.columns)

    # Select final columns in proper order
    final_columns = _get_final_column_order()
    final_df = final_df[[col for col in final_columns if col in final_df.columns]]

    # Sort and create row_id
    final_df = final_df.sort_values(['gaia_source_id', 'observation_index']).reset_index(drop=True)
    final_df.insert(0, 'row_id', range(len(final_df)))

    # Validate
    print("\nValidating dataframe...")
    validation_stats = _validate_df(final_df)

    # Save to cache
    print(f"\nSaving to cache: {cache_file}")
    print("final_df columns: ", final_df.columns)
    final_df.to_parquet(cache_file, index=False)

    # # Save statistics
    # stats_file = cache_dir_path / f'statistics_min{min_modalities}.json'
    # with open(stats_file, 'w') as f:
    #     json.dump(validation_stats, f, indent=2)

    print("\n" + "="*80)
    _print_statistics(final_df)
    print("="*80)

    return final_df


def _load_kepler_df() -> DataFrame:
    """
    Load Kepler dataframe with Gaia cross-match and stellar parameters.

    Returns
    -------
    pd.DataFrame
        Columns: gaia_source_id, KID, kepler_path, teff, logg, feh, prot,
                 ra, dec, distance, kmag, kmag_abs
    """
    print("  Loading base Kepler catalog...")
    kepler_df = pd.read_csv('/home/ilay.kamai/work/lightPred/tables/all_kepler_samples.csv')

    print("  Merging with Berger catalog (stellar parameters)...")
    berger_cat = pd.read_csv('/home/ilay.kamai/work/lightPred/tables/berger_catalog_full.csv')
    kepler_df = kepler_df.merge(berger_cat[['KID', 'Teff', 'logg', 'FeH']], on='KID', how='left')

    print("  Merging with Godoy-Rivera catalog (Gaia IDs, distance, coordinates)...")
    godoy_rivera = pd.read_csv('/home/ilay.kamai/work/lightPred/tables/GodoyRivera25_TableA1.csv')
    godoy_rivera.rename(columns={
        'logg_gspspec_calibrated': 'logg_gaia',
        'mh_gspspec_calibrated': 'feh_gaia',
        'Teff_gspspec': 'teff_gaia',
        'KIC': 'KID',
        'GaiaDR3': 'gaia_source_id'
    }, inplace=True)

    # Merge to get Gaia ID, distance, and coordinates
    # Cast to Int64 to prevent precision loss during merge
    godoy_rivera['gaia_source_id'] = godoy_rivera['gaia_source_id'].astype('Int64')
    kepler_df = kepler_df.merge(
        godoy_rivera[['KID', 'gaia_source_id', 'distance']],
        on='KID',
        how='left'
    )

    print("  Merging with Kepler DR25 metadata (magnitudes)...")
    kepler_meta = pd.read_csv('/home/ilay.kamai/work/lightPred/tables/kepler_dr25_meta_data.csv')
    kepler_df = kepler_df.merge(kepler_meta[['KID', 'KMAG', 'RA_OBJ', 'DEC_OBJ']], on='KID', how='left')

    # Calculate absolute magnitude
    kepler_df['kmag_abs'] = kepler_df['KMAG'] - 5 * np.log10(kepler_df['distance']) + 5
    kepler_df.rename(columns={'RA_OBJ':'ra', 'DEC_OBJ': 'dec'}, inplace=True)

    print("  Merging rotation period catalogs...")
    # Load rotation period dataframes
    p_dfs = _get_prot_dfs()
    kepler_df = _priority_merge_prot(p_dfs, kepler_df)

    # Normalize column names to lowercase
    kepler_df.rename(columns={
        'Teff': 'teff',
        'FeH': 'feh',
        'KMAG': 'kmag',
        'Prot': 'prot'
    }, inplace=True)

    # Construct file paths
    kepler_df['kepler_path'] = kepler_df['KID'].apply(
        lambda x: f'/home/ilay.kamai/work/lightPred/data/raw_npy/{int(x)}.npy'
    )

    # Filter to only rows with valid Gaia IDs
    kepler_df = kepler_df[kepler_df['gaia_source_id'].notna()].copy()

    # Select and order columns
    columns = ['gaia_source_id', 'KID', 'kepler_path', 'teff', 'logg', 'feh',
               'prot', 'ra', 'dec', 'distance', 'kmag', 'kmag_abs']
    kepler_df = kepler_df[[col for col in columns if col in kepler_df.columns]]

    kepler_df.rename(columns={'teff':'teff_kepler', 'logg':'logg_kepler', 'feh':'feh_kepler'}, inplace=True)

    print(f"  Loaded {len(kepler_df)} Kepler objects with Gaia IDs")

    return kepler_df


def _load_tess_df() -> DataFrame:
    """
    Load TESS dataframe from HDF5 index.
    
    Returns
    -------
    pd.DataFrame
        Columns: gaia_source_id, TIC, tess_paths
        
    Note: 
        - KID link and Berger parameters are removed as per new QLP/HDF5 workflow.
        - Parameters (teff/logg) are expected to come from other modalities (LAMOST/APOGEE).
        - tess_paths contains a JSON string of list of dicts:
          [{'path': str, 'idx': int, 'sector': int}, ...]
    """
    index_path = '/home/ilay.kamai/work/tess/catalogs/tess_hdf5_index_enriched.csv'
    # index_path = '/home/ilay.kamai/work/tess/catalogs/tess_df_cached.pkl'
    
    print(f"  Loading TESS HDF5 index from {index_path}...")
    
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"TESS HDF5 index not found at {index_path}. Run create_hdf5_index.py first.")
        
    # gaia_dr3_id MUST be read as nullable Int64, not the pandas-default
    # float64: the column has missing values, so default inference makes it
    # float64, which silently rounds the 19-digit Gaia source_ids (float64
    # carries only ~15-16 significant digits). A later .astype('Int64') cannot
    # undo it — the precision is already gone at read time.
    df = pd.read_csv(index_path, dtype={'gaia_dr3_id': 'Int64'})


    # Required columns: TIC_ID, gaia_dr3_id, file_path, row_idx, sector
    # Rename for consistency
    df.rename(columns={
        'TIC_ID': 'TIC',
        'gaia_dr3_id': 'gaia_source_id'
    }, inplace=True)
    
    # Filter valid Gaia IDs
    n_total = len(df)
    df = df[df['gaia_source_id'].notna()].copy()
    print(f"  Filtered {n_total} -> {len(df)} rows with valid Gaia IDs")
    
    df['gaia_source_id'] = df['gaia_source_id'].astype('Int64')
    
    # Group by TIC to aggregate multiple sectors
    print("  Aggregating sectors per TIC...")
    
    # Helper to serialize paths
    def serialize_paths(group):
        paths = []
        for _, row in group.iterrows():
            paths.append({
                'path': row['file_path'],
                'idx': int(row['row_idx']),
                'sector': int(row['sector']) if pd.notna(row.get('sector')) else -1
            })
        return json.dumps(paths)
    
    # We group by TIC and Gaia ID (they should be 1-to-1 usually)
    # Using groupby on ['TIC', 'gaia_source_id'] to keep both columns
    grouped = df.groupby(['TIC', 'gaia_source_id']).apply(serialize_paths).reset_index(name='tess_paths')
    
    # Select columns
    tess_df = grouped[['gaia_source_id', 'TIC', 'tess_paths']].copy()
    
    # Add placeholder columns for compatibility with _merge_modalities
    # Since we are not loading parameters from Berger catalog anymore
    tess_df['teff_tess'] = np.nan
    tess_df['logg_tess'] = np.nan
    tess_df['feh_tess'] = np.nan
    
    print(f"  Loaded {len(tess_df)} unique TESS objects with Gaia IDs")
    
    return tess_df


def _load_lamost_df() -> DataFrame:
    """
    Load LAMOST dataframe with exploded twin observations.

    Returns
    -------
    pd.DataFrame
        Columns: gaia_source_id, lamost_obsid, lamost_path, teff, logg, feh,
                 lamost_snr, lamost_snrg, lamost_snru, lamost_snrr, lamost_snri,
                 ra, dec, observation_index, total_observations
    """
    print("  Loading LAMOST catalog...")
    lamost_df = pd.read_parquet('/home/ilay.kamai/work/lamost/lamost_afgkm_teff_3000_7500_catalog_updated_twins.parquet')
    gaia_lamost_df = pd.read_csv('/home/ilay.kamai/work/lamost/lamost_dr8_afgkm_teff_3000_7500_gaia_dr3.csv')
    if 'gaia_source_id' in gaia_lamost_df.columns:
        gaia_lamost_df['gaia_source_id'] = gaia_lamost_df['gaia_source_id'].astype('Int64')
    lamost_df = lamost_df.merge(gaia_lamost_df, on='obsid', suffixes=('', '_gaia'))
    print(f"  Loaded {len(lamost_df)} LAMOST spectra")


    # Normalize column names to lowercase
    column_mapping = {c: f'lamost_{c}' for c in lamost_df.columns if 'snr' in c.lower()
    }
    lamost_df.rename(columns=column_mapping, inplace=True)

    # Construct file paths
    print("  Constructing LAMOST file paths...")
    lamost_df['lamost_path'] = lamost_df['obsid'].apply(
        lambda x: f'/home/ilay.kamai/work/lamost/data/{str(x)[:4]}/{x}.fits'
    )
    
    # Select and order final columns
    columns = [
        'gaia_source_id', 'obsid', 'lamost_path',
        'teff', 'logg', 'feh',
        'lamost_snr', 'lamost_snrg', 'lamost_snru', 'lamost_snrr', 'lamost_snri',
        'ra', 'dec',
    ]
    lamost_df = lamost_df[[col for col in columns if col in lamost_df.columns]]

    lamost_df.rename(columns={'teff':'teff_lamost', 'logg':'logg_lamost',
     'feh':'feh_lamost', 'obsid': 'lamost_obsid'}, inplace=True)

    # Filter to only rows with valid Gaia IDs
    n_before = len(lamost_df)
    lamost_df = lamost_df[lamost_df['gaia_source_id'].notna()].copy()
    print(f"  Matched {len(lamost_df)} LAMOST observations to Gaia ({n_before - len(lamost_df)} unmatched)")

    return lamost_df

def _load_galah_df() -> DataFrame:
    """
    Load GALAH DR4 dataframe with Gaia cross-match.

    Returns
    -------
    pd.DataFrame
        Columns: gaia_source_id, galah_sobject_id, galah_path, teff_galah,
                 logg_galah, feh_galah, galah_snr, ra, dec
    """
    from astropy.io import fits as astro_fits
    import h5py
    import glob

    cat_path = '/home/ilay.kamai/work/galah/data/galah_dr4_allstar_240705.fits'
    hdf5_dir = '/home/ilay.kamai/work/galah/data/hdf5'

    print("  Loading GALAH DR4 ALLSTAR catalog...")
    with astro_fits.open(cat_path) as hdul:
        data = hdul[1].data
        required_cols = ['sobject_id', 'gaiadr3_source_id', 'teff', 'logg', 'fe_h',
                         'ra', 'dec', 'snr_px_ccd1', 'snr_px_ccd2', 'snr_px_ccd3', 'snr_px_ccd4']
        available_cols = [c for c in required_cols if c in data.columns.names]

        dict_data = {}
        for col in available_cols:
            arr = data[col]
            if arr.dtype.byteorder == '>':
                arr = arr.byteswap().view(arr.dtype.newbyteorder('='))
            dict_data[col] = arr

        galah_df = pd.DataFrame(dict_data)

        for col in galah_df.select_dtypes([object]).columns:
            galah_df[col] = galah_df[col].apply(
                lambda x: x.decode('utf-8') if isinstance(x, bytes) else x
            )

    # Clean missing RA/DEC
    galah_df = galah_df.dropna(subset=['ra', 'dec']).copy()

    # Filter to locally available HDF5 spectra
    h5_files = glob.glob(os.path.join(hdf5_dir, '*.h5'))
    available_sobject_ids = set()
    for h5f in h5_files:
        try:
            with h5py.File(h5f, 'r') as f:
                available_sobject_ids.update(f.keys())
        except Exception:
            pass

    if available_sobject_ids:
        galah_df['sobject_id_str'] = galah_df['sobject_id'].astype(str).str.replace(r'\.0$', '', regex=True)
        initial_len = len(galah_df)
        galah_df = galah_df[galah_df['sobject_id_str'].isin(available_sobject_ids)].copy()
        galah_df = galah_df.drop(columns=['sobject_id_str'])
        print(f"  Filtered catalog from {initial_len} to {len(galah_df)} locally available samples")

    # Rename Gaia ID column
    galah_df.rename(columns={'gaiadr3_source_id': 'gaia_source_id'}, inplace=True)
    galah_df['gaia_source_id'] = galah_df['gaia_source_id'].astype('Int64')

    # Compute average SNR across CCD bands
    snr_cols = [c for c in ['snr_px_ccd1', 'snr_px_ccd2', 'snr_px_ccd3', 'snr_px_ccd4']
                if c in galah_df.columns]
    if snr_cols:
        galah_df['galah_snr'] = galah_df[snr_cols].mean(axis=1)

    # GALAH spectra are in HDF5 files indexed by healpix — store the hdf5 dir as path
    galah_df['galah_path'] = hdf5_dir

    # Select and rename columns
    columns = [
        'gaia_source_id', 'sobject_id', 'galah_path',
        'teff', 'logg', 'fe_h',
        'galah_snr',
        'ra', 'dec',
    ]
    galah_df = galah_df[[col for col in columns if col in galah_df.columns]]

    galah_df.rename(columns={
        'teff': 'teff_galah', 'logg': 'logg_galah',
        'fe_h': 'feh_galah', 'sobject_id': 'galah_sobject_id'
    }, inplace=True)

    # Filter to valid Gaia IDs
    n_before = len(galah_df)
    galah_df = galah_df[galah_df['gaia_source_id'].notna()].copy()
    print(f"  Matched {len(galah_df)} GALAH observations to Gaia ({n_before - len(galah_df)} unmatched)")

    return galah_df


def _load_apogee_df(filter=False) -> DataFrame:
    """
    Load APOGEE dataframe with Gaia cross-match.

    Returns
    -------
    pd.DataFrame
        Columns: gaia_source_id, apogee_id, apogee_path, teff, logg, feh,
                 apogee_snr, ra, dec
    """
    # 1. Load APOGEE catalog
    # 2. Normalize column names (TEFF -> teff, etc.)
    # 3. Construct file paths
    # 4. Perform Gaia cross-match via coordinates
    apogee_catalog = pd.read_csv('/home/ilay.kamai/work/apogee/allStar-dr17-synspec_rev1.csv')
    apogee_catalog = apogee_catalog[apogee_catalog['SNR'] > 0]
    apogee_catalog = apogee_catalog[(apogee_catalog['TEFF'] <= 7500) & (apogee_catalog['TEFF'] >= 3000)]
    apogee_catalog['APOGEE_ID'] = apogee_catalog['APOGEE_ID'].apply(
        lambda x: x[2:-1] if isinstance(x, str) and x.startswith("b'") and x.endswith("'") else x)


    apogee_catalog.columns = apogee_catalog.columns.str.lower()

    apogee_catalog.rename(columns={'gaiaedr3_source_id': 'gaia_source_id', 'snr': 'apogee_snr'}, inplace=True)
    apogee_catalog['gaia_source_id'] = apogee_catalog['gaia_source_id'].astype('Int64')

    apogee_catalog['apogee_path'] = apogee_catalog['apogee_id'].apply(
                                    lambda x: f"/home/ilay.kamai/work/apogee/data/aspcapStar-dr17-{x}.fits"
                                     )
    
    if filter:
        print("Filtering for existing spectra files...")
        def file_exists(apogee_id):
            spectra_filename = f"/home/ilay.kamai/work/apogee/data/aspcapStar-dr17-{apogee_id}.fits"
            return os.path.exists(spectra_filename)
    # Create boolean mask for existing files
        file_exists_mask = apogee_catalog['APOGEE_ID'].apply(file_exists)
        
        print(f"Original dataset size: {len(apogee_catalog)}")
        print(f"Files found: {file_exists_mask.sum()}")
        print(f"Files missing: {(~file_exists_mask).sum()}")
        
        # Filter the catalog
        apogee_catalog = apogee_catalog[file_exists_mask].copy()
        print(f"Filtered dataset size: {len(apogee_catalog)}")
    
    columns = [
        'gaia_source_id', 'apogee_id', 'apogee_path',
        'teff', 'logg', 'fe_h',
        'apogee_snr',
        'ra', 'dec',
        ]
    apogee_catalog = apogee_catalog[[col for col in columns if col in apogee_catalog.columns]]
    n_before = len(apogee_catalog)
    apogee_catalog = apogee_catalog[apogee_catalog['gaia_source_id'].notna()].copy()
    apogee_catalog.rename(columns={'teff':'teff_apogee', 'logg':'logg_apogee',
     'fe_h':'feh_apogee'}, inplace=True)
    print(f"  Matched {len(apogee_catalog)} APOGEE observations to Gaia ({n_before - len(apogee_catalog)} unmatched)")
    return apogee_catalog

def _coordinate_crossmatch(
    df: DataFrame,
    gaia_catalog: DataFrame,
    max_sep_arcsec: float = 2.0
) -> DataFrame:
    """
    Cross-match DataFrame with Gaia catalog using sky coordinates.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe with 'ra' and 'dec' columns (degrees)
    gaia_catalog : pd.DataFrame
        Gaia catalog with 'source_id', 'gaia_ra', 'gaia_dec' columns
    max_sep_arcsec : float, default=2.0
        Maximum matching radius in arcseconds

    Returns
    -------
    pd.DataFrame
        Input dataframe with added columns:
        - gaia_source_id: Matched Gaia DR3 source_id
        - match_separation: Angular separation in arcseconds
    """
    from astropy.coordinates import SkyCoord, match_coordinates_sky
    from astropy import units as u

    # Create SkyCoord objects for input catalog
    input_coords = SkyCoord(
        ra=df['ra'].values * u.deg,
        dec=df['dec'].values * u.deg,
        frame='icrs'
    )

    # Create SkyCoord objects for Gaia catalog
    gaia_coords = SkyCoord(
        ra=gaia_catalog['gaia_ra'].values * u.deg,
        dec=gaia_catalog['gaia_dec'].values * u.deg,
        frame='icrs'
    )

    # Perform cross-matching
    idx, sep2d, _ = match_coordinates_sky(input_coords, gaia_coords)

    # Convert separation to arcseconds
    sep_arcsec = sep2d.arcsec

    # Add Gaia source_id and separation to dataframe
    result = df.copy()
    result['gaia_source_id'] = gaia_catalog.iloc[idx]['source_id'].values
    result['match_separation'] = sep_arcsec

    # Filter by maximum separation
    result.loc[result['match_separation'] > max_sep_arcsec, 'gaia_source_id'] = np.nan

    # Add match quality flag
    result['match_quality'] = 'unmatched'
    result.loc[result['match_separation'] <= 1.0, 'match_quality'] = 'good'
    result.loc[(result['match_separation'] > 1.0) & (result['match_separation'] <= 2.0), 'match_quality'] = 'ok'

    print(f"    Match quality: {(result['match_quality'] == 'good').sum()} good, "
          f"{(result['match_quality'] == 'ok').sum()} ok, "
          f"{(result['match_quality'] == 'unmatched').sum()} unmatched")

    return result


def _build_gaia_crossref(
    cache_dir: str,
    rebuild: bool,
    kepler_df: DataFrame,
    tess_df: DataFrame,
    lamost_df: DataFrame,
    apogee_df: DataFrame
) -> Dict[str, DataFrame]:
    """
    Build or load Gaia DR3 cross-reference tables for all surveys.

    Parameters
    ----------
    cache_dir : str
        Directory to save/load crossmatch tables
    rebuild : bool
        If True, rebuild even if cache exists
    kepler_df, tess_df, lamost_df, apogee_df : pd.DataFrame
        Individual modality dataframes

    Returns
    -------
    dict
        Dictionary with keys 'kepler', 'tess', 'lamost', 'apogee'
        Each value is a DataFrame mapping survey IDs to gaia_source_id
    """
    crossmatch_dir = Path(cache_dir) / 'crossmatch'
    crossmatch_dir.mkdir(parents=True, exist_ok=True)

    crossref = {}

    # Kepler-Gaia: Already in Godoy-Rivera catalog
    kepler_file = crossmatch_dir / 'kepler_gaia.parquet'
    if not rebuild and kepler_file.exists():
        print("  Loading cached Kepler-Gaia crossmatch")
        crossref['kepler'] = pd.read_parquet(kepler_file)
    else:
        print("  Building Kepler-Gaia crossmatch")
        # TODO: Extract from Godoy-Rivera catalog
        crossref['kepler'] = kepler_df[['KID', 'gaia_source_id']].copy()
        crossref['kepler'].to_parquet(kepler_file)

    # TESS-Gaia: Inherit from Kepler via TIC-KIC mapping
    tess_file = crossmatch_dir / 'tess_gaia.parquet'
    if not rebuild and tess_file.exists():
        print("  Loading cached TESS-Gaia crossmatch")
        crossref['tess'] = pd.read_parquet(tess_file)
    else:
        print("  Building TESS-Gaia crossmatch")
        # TODO: Use TIC-KIC mapping
        crossref['tess'] = tess_df[['TIC', 'gaia_source_id']].copy()
        crossref['tess'].to_parquet(tess_file)

    # LAMOST-Gaia: Coordinate cross-match
    lamost_file = crossmatch_dir / 'lamost_gaia.parquet'
    if not rebuild and lamost_file.exists():
        print("  Loading cached LAMOST-Gaia crossmatch")
        crossref['lamost'] = pd.read_parquet(lamost_file)
    else:
        print("  Building LAMOST-Gaia crossmatch via coordinates")
        # TODO: Coordinate matching
        crossref['lamost'] = lamost_df[['obsid', 'gaia_source_id']].copy()
        crossref['lamost'].to_parquet(lamost_file)

    # APOGEE-Gaia: Coordinate cross-match
    apogee_file = crossmatch_dir / 'apogee_gaia.parquet'
    if not rebuild and apogee_file.exists():
        print("  Loading cached APOGEE-Gaia crossmatch")
        crossref['apogee'] = pd.read_parquet(apogee_file)
    else:
        print("  Building APOGEE-Gaia crossmatch via coordinates")
        # TODO: Coordinate matching
        crossref['apogee'] = apogee_df[['apogee_id', 'gaia_source_id']].copy()
        crossref['apogee'].to_parquet(apogee_file)

    return crossref


def _merge_modalities(
    kepler_df: DataFrame,
    tess_df: DataFrame,
    lamost_df: DataFrame,
    apogee_df: DataFrame,
    galah_df: DataFrame
) -> DataFrame:
    """
    Merge all modality dataframes on Gaia DR3 source_id.

    Uses hierarchical parameter reconciliation:
    - teff: APOGEE > GALAH > LAMOST > Kepler > TESS
    - logg: APOGEE > GALAH > LAMOST > Kepler > TESS
    - feh: APOGEE > GALAH > LAMOST > Kepler > TESS
    - ra/dec: Kepler > GALAH > LAMOST > APOGEE

    Parameters
    ----------
    kepler_df, tess_df, lamost_df, apogee_df, galah_df : pd.DataFrame
        Individual modality dataframes with gaia_source_id

    Returns
    -------
    pd.DataFrame
        Wide merged dataframe with all modality columns
    """
    # Rename RA/DEC columns to avoid conflicts and allow coalescing
    if 'ra' in kepler_df.columns:
        kepler_df = kepler_df.rename(columns={'ra': 'ra_kepler', 'dec': 'dec_kepler'})
    if 'ra' in lamost_df.columns:
        lamost_df = lamost_df.rename(columns={'ra': 'ra_lamost', 'dec': 'dec_lamost'})
    if 'ra' in apogee_df.columns:
        apogee_df = apogee_df.rename(columns={'ra': 'ra_apogee', 'dec': 'dec_apogee'})
    if 'ra' in galah_df.columns:
        galah_df = galah_df.rename(columns={'ra': 'ra_galah', 'dec': 'dec_galah'})

    # Perform outer joins on gaia_source_id
    print("  Merging Kepler...")
    merged = kepler_df.copy()

    print("  Merging TESS...")
    merged = merged.merge(tess_df, on='gaia_source_id', how='outer', suffixes=('', '_tess_dup'))

    print("  Merging LAMOST...")
    merged = merged.merge(lamost_df, on='gaia_source_id', how='outer', suffixes=('', '_lamost_dup'))

    print("  Merging APOGEE...")
    merged = merged.merge(apogee_df, on='gaia_source_id', how='outer', suffixes=('', '_apogee_dup'))

    print("  Merging GALAH...")
    merged = merged.merge(galah_df, on='gaia_source_id', how='outer', suffixes=('', '_galah_dup'))

    print(f"  Total rows after merge: {len(merged)}")

    # Reconcile stellar parameters with hierarchical priority
    print("  Reconciling stellar parameters...")

    # teff: APOGEE > GALAH > LAMOST > Kepler > TESS
    merged['teff'] = (
        merged['teff_apogee']
        .fillna(merged['teff_galah'])
        .fillna(merged['teff_lamost'])
        .fillna(merged['teff_kepler'])
        .fillna(merged['teff_tess'])
    )

    # logg: APOGEE > GALAH > LAMOST > Kepler > TESS
    merged['logg'] = (
        merged['logg_apogee']
        .fillna(merged['logg_galah'])
        .fillna(merged['logg_lamost'])
        .fillna(merged['logg_kepler'])
        .fillna(merged['logg_tess'])
    )

    # feh: APOGEE > GALAH > LAMOST > Kepler > TESS
    merged['feh'] = (
        merged['feh_apogee']
        .fillna(merged['feh_galah'])
        .fillna(merged['feh_lamost'])
        .fillna(merged['feh_kepler'])
        .fillna(merged['feh_tess'])
    )

    # Coalesce RA/DEC: Kepler > GALAH > LAMOST > APOGEE
    print("  Coalescing RA/DEC...")

    # Initialize with NaNs
    merged['ra'] = np.nan
    merged['dec'] = np.nan

    # Fill with Kepler
    if 'ra_kepler' in merged.columns:
        merged['ra'] = merged['ra'].fillna(merged['ra_kepler'])
        merged['dec'] = merged['dec'].fillna(merged['dec_kepler'])

    # Fill with GALAH
    if 'ra_galah' in merged.columns:
        merged['ra'] = merged['ra'].fillna(merged['ra_galah'])
        merged['dec'] = merged['dec'].fillna(merged['dec_galah'])

    # Fill with LAMOST
    if 'ra_lamost' in merged.columns:
        merged['ra'] = merged['ra'].fillna(merged['ra_lamost'])
        merged['dec'] = merged['dec'].fillna(merged['dec_lamost'])

    # Fill with APOGEE
    if 'ra_apogee' in merged.columns:
        merged['ra'] = merged['ra'].fillna(merged['ra_apogee'])
        merged['dec'] = merged['dec'].fillna(merged['dec_apogee'])

    # Drop intermediate columns with suffixes
    print("  Cleaning up intermediate columns...")
    cols_to_drop = [col for col in merged.columns if any(
        col.endswith(suffix) for suffix in ['_kepler', '_tess', '_lamost', '_apogee', '_galah', '_dup']
    )]
    # Keep original separated columns if needed? No, user wants single dataframe.
    # But wait, original code kept 'teff_kepler' etc?
    # Original code: 
    # cols_to_drop = [col for col in merged.columns if any(
    #    col.endswith(suffix) for suffix in ['_kepler', '_tess', '_lamost', '_apogee', '_dup']
    # )]
    # This effectively dropped ALL source-specific columns!
    # Checking `_load_kepler_df`, it renames `teff` to `teff_kepler`.
    # So if we drop `teff_kepler`, we lose the source info.
    # But `get_dfs` return docstring says: "Parameters: teff, logg, feh, prot" AND "teff, logg, feh, prot"
    # It does NOT explicitly list `teff_kepler`.
    # HOWEVER, valid columns list in `get_dfs` docstring is just a summary.
    # Let's look at `_load_kepler_df` again. It returns `teff_kepler` etc.
    # If `_merge_modalities` drops them, we only have `teff`.
    # Let's safely drop ONLY the `ra_`, `dec_` and `dup` columns, and maybe we should keep the source parameters if they were valuable?
    # The original code dropped ALL of them: 
    # `cols_to_drop = [col for col in merged.columns if any(col.endswith(suffix) ...)]`
    # So I will replicate that behavior for consistency, assuming the specific source params are not required or are redundant.
    # Wait, in `_load_kepler_df` at line 248:
    # `kepler_df.rename(columns={'teff':'teff_kepler', ...}, inplace=True)`
    # So `teff` column does NOT exist in `kepler_df` coming into merge. `teff_kepler` exists.
    # Then in `merge_modalities`: `merged['teff'] = ... fillna(...)` creates `teff`.
    # Then `cols_to_drop` drops `teff_kepler`.
    # This seems correct for creating a unified view.
    
    # But I must be careful NOT to drop 'kepler_path', 'tess_paths', etc. which do NOT end with `_kepler` (they contain it).
    # `endswith('_kepler')` matches `teff_kepler` but NOT `kepler_path`. Correct.
    
    merged = merged.drop(columns=cols_to_drop)
    print('merged columns : ', merged.columns)

    print(f"  Merged dataframe has {len(merged)} rows, {merged['gaia_source_id'].nunique()} unique objects")

    return merged


def _explode_observations(df: DataFrame) -> DataFrame:
    """
    Create separate rows for objects with multiple observations.

    Strategy:
    - LAMOST twins already create separate rows in _load_lamost_df()
    - TESS multi-sector data stored as list in tess_paths
    - For each Gaia ID with multiple LAMOST/APOGEE obs, create separate rows? 
    - Current implementation just passes through.
    
    Parameters
    ----------
    df : pd.DataFrame
        Merged dataframe from _merge_modalities()

    Returns
    -------
    pd.DataFrame
        Dataframe with separate rows for multi-observation objects
        Added columns: observation_index, total_observations
    """
    df = df.copy()
    df['observation_index'] = df.groupby('gaia_source_id').cumcount()
    df['total_observations'] = df.groupby('gaia_source_id')['gaia_source_id'].transform('count')
    return df




def _add_modality_columns(df: DataFrame) -> DataFrame:
    """
    Add modality metadata columns to dataframe.

    Adds:
    - modalities: Comma-separated string (e.g., "kepler,lamost")
    - n_modalities: Count of available modalities
    - has_kepler, has_tess, has_lamost, has_apogee, has_galah: Boolean flags
    - has_lc: True if Kepler OR TESS available
    - has_spectra: True if LAMOST OR APOGEE OR GALAH available

    Parameters
    ----------
    df : pd.DataFrame
        Merged dataframe

    Returns
    -------
    pd.DataFrame
        Dataframe with added modality columns
    """
    # Create binary indicator columns
    df['has_kepler'] = df['kepler_path'].notna()
    df['has_tess'] = df['tess_paths'].notna()
    df['has_lamost'] = df['lamost_path'].notna()
    df['has_apogee'] = df['apogee_path'].notna()
    df['has_galah'] = df['galah_path'].notna() if 'galah_path' in df.columns else False

    print("kepler: ", df['has_kepler'].sum())
    print("tess: ", df['has_tess'].sum())
    print("lamost: ", df['has_lamost'].sum())
    print("apogee: ", df['has_apogee'].sum())
    print("galah: ", df['has_galah'].sum())

    # Create aggregated flags
    df['has_lc'] = df['has_kepler'] | df['has_tess']
    df['has_spectra'] = df['has_lamost'] | df['has_apogee'] | df['has_galah']

    # Create modalities string
    def _make_modality_string(row):
        mods = []
        if row['has_kepler']:
            mods.append('kepler')
        if row['has_tess']:
            mods.append('tess')
        if row['has_lamost']:
            mods.append('lamost')
        if row['has_apogee']:
            mods.append('apogee')
        if row['has_galah']:
            mods.append('galah')
        return ','.join(mods)

    df['modalities'] = df.apply(_make_modality_string, axis=1)
    df['n_modalities'] = df['modalities'].str.count(',') + 1

    # Fix for empty modalities
    df.loc[df['modalities'] == '', 'n_modalities'] = 0

    return df


def _add_gaia_params(df: DataFrame) -> DataFrame:
    """
    Add Gaia parameters (ruwe, extinction, etc.) by querying the Gaia archive.
    """
    print("\n[Optional] Fetching additional Gaia parameters (ruwe, extinction)...")
    
    unique_ids = df['gaia_source_id'].dropna().unique().astype(int)
    print(f"  Querying Gaia archive for {len(unique_ids)} unique source IDs...")

    # Create upload table
    upload_table = Table({'source_id': unique_ids})

    # Define ADQL query
    query = """
    SELECT
        u.source_id,
        g.parallax, g.parallax_error, g.pmra, g.pmdec, g.ruwe,
        g.phot_g_mean_mag, g.phot_bp_mean_mag, g.phot_rp_mean_mag,
        g.radial_velocity, g.radial_velocity_error,
        g.phot_variable_flag, g.non_single_star, g.astrometric_excess_noise,
        ap.teff_gspphot, ap.logg_gspphot, ap.mh_gspphot, ap.distance_gspphot, ap.ag_gspphot
    FROM TAP_UPLOAD.my_list AS u
    JOIN gaiadr3.gaia_source AS g
        ON u.source_id = g.source_id
    LEFT JOIN gaiadr3.astrophysical_parameters AS ap
        ON u.source_id = ap.source_id
    """

    try:
        # Launch job
        job = Gaia.launch_job_async(
            query=query,
            upload_resource=upload_table,
            upload_table_name="my_list",
            verbose=False
        )
        results = job.get_results()
        
        # Convert to pandas
        gaia_params = results.to_pandas()
        
        # Rename source_id to gaia_source_id for merging
        gaia_params.rename(columns={'source_id': 'gaia_source_id'}, inplace=True)
        
        print(f"  Retrieved {len(gaia_params)} rows from Gaia archive")
        
        # Merge back
        df = df.merge(gaia_params, on='gaia_source_id', how='left')
        
    except Exception as e:
        print(f"  Warning: Failed to fetch Gaia parameters: {e}")
        print("  Continuing without additional Gaia parameters.")
        
    return df


def _validate_df(df: DataFrame) -> Dict:
    """
    Validate multimodal dataframe and compute statistics.

    Validation checks:
    - No rows with n_modalities < 2
    - No duplicate (gaia_source_id, observation_index) pairs
    - Parameter ranges are reasonable
    - Coordinates are valid

    Parameters
    ----------
    df : pd.DataFrame
        Final multimodal dataframe

    Returns
    -------
    dict
        Validation statistics and counts
    """
    stats = {}

    # Basic counts
    stats['total_rows'] = len(df)
    stats['unique_objects'] = df['gaia_source_id'].nunique()

    # Modality counts
    stats['modality_counts'] = {
        'kepler': int(df['has_kepler'].sum()),
        'tess': int(df['has_tess'].sum()),
        'lamost': int(df['has_lamost'].sum()),
        'apogee': int(df['has_apogee'].sum()),
        'galah': int(df['has_galah'].sum()),
    }

    # Combination counts
    stats['combination_counts'] = {
        'kepler+lamost': int((df['has_kepler'] & df['has_lamost']).sum()),
        'kepler+apogee': int((df['has_kepler'] & df['has_apogee']).sum()),
        'kepler+galah': int((df['has_kepler'] & df['has_galah']).sum()),
        'tess+lamost': int((df['has_tess'] & df['has_lamost']).sum()),
        'tess+apogee': int((df['has_tess'] & df['has_apogee']).sum()),
        'tess+galah': int((df['has_tess'] & df['has_galah']).sum()),
        'kepler+tess': int((df['has_kepler'] & df['has_tess']).sum()),
        'lamost+apogee': int((df['has_lamost'] & df['has_apogee']).sum()),
        'lamost+galah': int((df['has_lamost'] & df['has_galah']).sum()),
        'apogee+galah': int((df['has_apogee'] & df['has_galah']).sum()),
    }

    # N modalities distribution
    stats['n_modalities_distribution'] = df['n_modalities'].value_counts().to_dict()

    # Parameter coverage
    stats['parameter_coverage'] = {
        'teff': int(df['teff'].notna().sum()),
        'logg': int(df['logg'].notna().sum()),
        'feh': int(df['feh'].notna().sum()),
        'prot': int(df['prot'].notna().sum())
    }

    # Validation checks
    stats['validation'] = {
        'min_modalities_check': (df['n_modalities'] >= 2).all(),
        'no_duplicate_rows': not df.duplicated(subset=['gaia_source_id', 'observation_index']).any(),
        'valid_coordinates': ((df['dec'] >= -90) & (df['dec'] <= 90) &
                             (df['ra'] >= 0) & (df['ra'] <= 360)).all()
    }

    return stats


def _print_statistics(df: DataFrame):
    """Print summary statistics for multimodal dataframe."""
    print("\nMultimodal Dataset Statistics:")
    print(f"  Total rows: {len(df):,}")
    print(f"  Unique objects (Gaia IDs): {df['gaia_source_id'].nunique():,}")
    print(f"\nModality counts:")
    print(f"  Kepler:  {df['has_kepler'].sum():,}")
    print(f"  TESS:    {df['has_tess'].sum():,}")
    print(f"  LAMOST:  {df['has_lamost'].sum():,}")
    print(f"  APOGEE:  {df['has_apogee'].sum():,}")
    print(f"  GALAH:   {df['has_galah'].sum():,}")
    print(f"\nModality distribution:")
    print(df['n_modalities'].value_counts().sort_index())
    print(f"\nTop modality combinations:")
    print(df['modalities'].value_counts().head(10))


def _get_prot_dfs() -> List[DataFrame]:
    """
    Load rotation period dataframes from various catalogs.

    Returns
    -------
    list of pd.DataFrame
        List of dataframes with 'KID', 'Prot', 'Prot_ref' columns
    """
    lightpred_df = pd.read_csv('/home/ilay.kamai/work/lightPred/tables/kepler_predictions_clean_seg_0_1_2_median.csv')
    lightpred_df['Prot_ref'] = 'lightpred'
    lightpred_df.rename(columns={'predicted period': 'Prot'}, inplace=True)

    santos_df = pd.read_csv('/home/ilay.kamai/work/lightPred/tables/santos_periods_19_21.csv')
    santos_df['Prot_ref'] = 'santos'

    mcq14_df = pd.read_csv('/home/ilay.kamai/work/lightPred/tables/Table_1_Periodic.txt')
    mcq14_df['Prot_ref'] = 'mcq14'

    reinhold_df = pd.read_csv('/home/ilay.kamai/work/lightPred/tables/reinhold2023.csv')
    reinhold_df['Prot_ref'] = 'reinhold'

    return [lightpred_df, santos_df, mcq14_df, reinhold_df]


def _priority_merge_prot(dataframes: List[DataFrame], target_df: DataFrame) -> DataFrame:
    """
    Merge 'Prot' values from multiple dataframes into target dataframe in priority order.

    Parameters
    ----------
    dataframes : list of pd.DataFrame
        List of dataframes with 'Prot' and 'KID' columns (in decreasing priority order)
    target_df : pd.DataFrame
        Target dataframe to merge 'Prot' values into (must contain 'KID' column)

    Returns
    -------
    pd.DataFrame
        Target dataframe with added 'Prot' and 'Prot_ref' columns
    """
    result = target_df.copy()

    # Create an empty dataframe with just KID and Prot columns
    prot_values = pd.DataFrame({'KID': [], 'Prot': [], 'Prot_ref': []})

    # Process dataframes in priority order
    for df in dataframes:
        # Extract just the KID and Prot columns
        current = df[['KID', 'Prot', 'Prot_ref']].copy()

        # Only add keys that aren't already in our prot_values dataframe
        missing_keys = current[~current['KID'].isin(prot_values['KID'])]

        # Concatenate with existing values
        prot_values = pd.concat([prot_values, missing_keys], ignore_index=True)

    # Merge the aggregated Prot values into the result dataframe
    result = result.merge(prot_values, on='KID', how='left')

    return result


def _get_final_column_order() -> List[str]:
    """Get ordered list of columns for final dataframe."""
    return [
        # Will be added by get_dfs()
        'row_id',
        # Core identification
        'gaia_source_id',
        'modalities',
        'n_modalities',
        # Original survey IDs
        'KID',
        'TIC',
        'lamost_obsid',
        'apogee_id',
        'galah_sobject_id',
        # File paths
        'kepler_path',
        'tess_paths',
        'lamost_path',
        'apogee_path',
        'galah_path',
        # Stellar parameters
        'teff',
        'logg',
        'feh',
        'prot',
        # Coordinates and distance
        'ra',
        'dec',
        'distance',
        # Photometry
        'kmag',
        'kmag_abs',
        # Quality indicators
        'lamost_snr',
        'lamost_snrg',
        'lamost_snru',
        'lamost_snrr',
        'lamost_snri',
        'apogee_snr',
        'galah_snr',
        # Binary flags
        'has_kepler',
        'has_tess',
        'has_lamost',
        'has_apogee',
        'has_galah',
        'has_lc',
        'has_spectra',
        # Multi-observation metadata
        'observation_index',
        'total_observations',
        # Gaia parameters
        'ruwe',
        'ag_gspphot',
        'teff_gspphot',
        'logg_gspphot',
        'mh_gspphot',
        'distance_gspphot',
        'parallax',
        'parallax_error',
        'pmra',
        'pmdec',
        'phot_g_mean_mag', 'phot_bp_mean_mag', 'phot_rp_mean_mag',
        'radial_velocity', 'radial_velocity_error', 'phot_variable_flag',
        'non_single_star', 'astrometric_excess_noise',
    ]


# Convenience functions for common queries

def get_lc_spectra_pairs(df: DataFrame, lc_type: str = 'any') -> DataFrame:
    """
    Filter to objects with both light curve and spectroscopic data.

    Parameters
    ----------
    df : pd.DataFrame
        Multimodal dataframe from get_dfs()
    lc_type : str, default='any'
        Light curve type: 'kepler', 'tess', or 'any'

    Returns
    -------
    pd.DataFrame
        Filtered dataframe with LC+spectra pairs
    """
    if lc_type == 'kepler':
        mask = df['has_kepler'] & df['has_spectra']
    elif lc_type == 'tess':
        mask = df['has_tess'] & df['has_spectra']
    elif lc_type == 'any':
        mask = df['has_lc'] & df['has_spectra']
    else:
        raise ValueError(f"Invalid lc_type: {lc_type}")

    return df[mask].copy()


def get_specific_combination(df: DataFrame, modalities: List[str]) -> DataFrame:
    """
    Filter to objects with specific modality combination.

    Parameters
    ----------
    df : pd.DataFrame
        Multimodal dataframe from get_dfs()
    modalities : list of str
        List of modalities (e.g., ['kepler', 'lamost'])

    Returns
    -------
    pd.DataFrame
        Filtered dataframe
    """
    modality_str = ','.join(sorted(modalities))
    return df[df['modalities'] == modality_str].copy()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate multimodal dataframe")
    parser.add_argument('--min_modalities', type=int, default=1, help='Minimum number of modalities (default: 1)')
    parser.add_argument('--no-cache', action='store_true', help='Ignore cache')
    args = parser.parse_args()
    
    df = get_dfs(min_modalities=args.min_modalities, use_cache=not args.no_cache)
    print(f"Final dataframe shape: {df.shape}")
    print(df.head())
