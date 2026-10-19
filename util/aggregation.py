from __future__ import annotations
import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors

def aggregate_lamost_stars(lamost_catalog, coord_precision=6):
    """
    Aggregate LAMOST observations by star with twins and nearest SNR matching
    
    Parameters:
    -----------
    lamost_catalog : pd.DataFrame
        Raw LAMOST catalog with individual observations
    coord_precision : int
        Number of decimal places for coordinate rounding (default=6, ~0.1 arcsec)
    
    Returns:
    --------
    pd.DataFrame
        Aggregated dataframe with twins and nearest_snr_idx columns
    """
    
    print(f"Original catalog: {len(lamost_catalog)} observations")
    
    # Add index to track original observations
    df = lamost_catalog.copy()
    df['original_idx'] = df.index
    df['ra_rounded'] = df['ra'].round(coord_precision)
    df['dec_rounded'] = df['dec'].round(coord_precision)
    
    print("Finding best observation per star...")
    
    # Get index of observation with max SNR for each star
    best_idx = df.groupby(['ra_rounded', 'dec_rounded'])['snrg'].idxmax()
    
    # Create aggregated dataframe with best observations
    aggregated = df.loc[best_idx].copy()
    
    print("Creating twins information...")
    
    # Create function to get twins excluding the anchor observation
    def get_twins_excluding_anchor(group):
        # Get the observation with max SNR (this will be our anchor)
        anchor_idx = group['snrg'].idxmax()
        anchor_obsid = group.loc[anchor_idx, 'obsid']
        
        # Get all other observations (twins) excluding the anchor
        twins_mask = group.index != anchor_idx
        twins_group = group[twins_mask]
        
        if len(twins_group) == 0:
            # No twins - return empty lists
            return pd.Series({
                'twins_obsid': [],
                'twins_idx': [],
                'twins_snrg': [],
                'twins_teff': [],
                'twins_logg': [],
                'twins_feh': [],
                'twins_obsdate': []
            })
        else:
            # Return lists of twin data (excluding anchor)
            return pd.Series({
                'twins_obsid': twins_group['obsid'].tolist(),
                'twins_idx': twins_group['original_idx'].tolist(),
                'twins_snrg': twins_group['snrg'].tolist(),
                'twins_teff': twins_group['teff'].tolist(),
                'twins_logg': twins_group['logg'].tolist(),
                'twins_feh': twins_group['feh'].tolist(),
                'twins_obsdate': twins_group['obsdate'].tolist()
            })
    
    # Apply the function to each group
    twins_info = df.groupby(['ra_rounded', 'dec_rounded']).apply(get_twins_excluding_anchor).reset_index()
    
    # Merge twins info with aggregated data
    aggregated = aggregated.merge(twins_info, on=['ra_rounded', 'dec_rounded'], how='left')
    
    # Add number of twin observations (excluding anchor)
    aggregated['n_observations'] = aggregated['twins_obsid'].apply(len) + 1  # +1 for anchor itself
    
    # Rename twins_obsid to twins for clarity
    aggregated = aggregated.rename(columns={'twins_obsid': 'twins'})
    
    print("Finding nearest SNR matches...")
    
    # Find nearest SNR neighbor for each star (excluding itself)
    snr_values = aggregated['snrg'].values.reshape(-1, 1)
    
    # Use k=2 to get the closest neighbor (excluding self)
    nbrs = NearestNeighbors(n_neighbors=2, metric='euclidean').fit(snr_values)
    distances, indices = nbrs.kneighbors(snr_values)
    
    # Get the second closest (first is always self)
    nearest_indices = indices[:, 1]
    nearest_distances = distances[:, 1]
    
    # Map back to original indices in the aggregated dataframe
    aggregated['nearest_snr_idx'] = aggregated.iloc[nearest_indices].index.values
    aggregated['nearest_snr_distance'] = nearest_distances
    aggregated['nearest_snr_value'] = aggregated.iloc[nearest_indices]['snrg'].values
    
    # Clean up temporary columns
    aggregated = aggregated.drop(['ra_rounded', 'dec_rounded', 'original_idx'], axis=1)
    
    print(f"Aggregated catalog: {len(aggregated)} unique stars")
    print(f"Stars with twins (multiple observations): {(aggregated['twins'].apply(len) > 0).sum()}")
    print(f"Stars with no twins (single observations): {(aggregated['twins'].apply(len) == 0).sum()}")
    print(f"Max twins per star: {aggregated['twins'].apply(len).max()}")
    print(f"Mean total observations per star: {aggregated['n_observations'].mean():.2f}")
    
    return aggregated

def analyze_twins_and_nearest_snr(aggregated_df):
    """
    Analyze parameter consistency within twins and SNR similarity
    """
    print("\n=== TWINS ANALYSIS ===")
    
    # Filter stars with twins (empty twins list means no twins)
    multi_obs = aggregated_df[aggregated_df['twins'].apply(len) > 0].copy()
    
    if len(multi_obs) == 0:
        print("No stars with twins found.")
        return
    
    print(f"Analyzing {len(multi_obs)} stars with twins...")
    
    # Calculate parameter variations within twins
    param_variations = []
    
    for idx, row in multi_obs.iterrows():
        twins_data = {
            'star_idx': idx,
            'n_twins': len(row['twins']),
            'anchor_snrg': row['snrg']
        }
        
        # Calculate statistics for each parameter across twins (excluding anchor)
        for param in ['teff', 'logg', 'feh', 'snrg']:
            twin_param_key = f'twins_{param}' if param != 'snrg' else 'twins_snrg'
            
            if twin_param_key in row and len(row[twin_param_key]) > 0:
                values = np.array(row[twin_param_key])
                valid_values = values[~np.isnan(values)]
                
                if len(valid_values) > 0:
                    twins_data[f'{param}_std'] = np.std(valid_values) if len(valid_values) > 1 else 0.0
                    twins_data[f'{param}_range'] = np.max(valid_values) - np.min(valid_values) if len(valid_values) > 1 else 0.0
                    twins_data[f'{param}_mean'] = np.mean(valid_values)
                    twins_data[f'{param}_n_valid'] = len(valid_values)
                    
                    # Compare twins to anchor value
                    anchor_value = row[param]
                    if not np.isnan(anchor_value):
                        anchor_diffs = np.abs(valid_values - anchor_value)
                        twins_data[f'{param}_anchor_diff_mean'] = np.mean(anchor_diffs)
                        twins_data[f'{param}_anchor_diff_max'] = np.max(anchor_diffs)
                else:
                    twins_data[f'{param}_std'] = np.nan
                    twins_data[f'{param}_range'] = np.nan
                    twins_data[f'{param}_mean'] = np.nan
                    twins_data[f'{param}_n_valid'] = 0
                    twins_data[f'{param}_anchor_diff_mean'] = np.nan
                    twins_data[f'{param}_anchor_diff_max'] = np.nan
            else:
                twins_data[f'{param}_std'] = np.nan
                twins_data[f'{param}_range'] = np.nan
                twins_data[f'{param}_mean'] = np.nan
                twins_data[f'{param}_n_valid'] = 0
                twins_data[f'{param}_anchor_diff_mean'] = np.nan
                twins_data[f'{param}_anchor_diff_max'] = np.nan
        
        param_variations.append(twins_data)
    
    variations_df = pd.DataFrame(param_variations)
    
    print("\nParameter consistency within twins (excluding anchor):")
    for param in ['teff', 'logg', 'feh', 'snrg']:
        valid_stds = variations_df[f'{param}_std'].dropna()
        valid_ranges = variations_df[f'{param}_range'].dropna()
        valid_anchor_diffs = variations_df[f'{param}_anchor_diff_mean'].dropna()
        
        if len(valid_stds) > 0:
            print(f"\n{param.upper()}:")
            print(f"  Twin-to-twin std dev - Mean: {valid_stds.mean():.3f}, Median: {valid_stds.median():.3f}")
            print(f"  Twin-to-twin range - Mean: {valid_ranges.mean():.3f}, Median: {valid_ranges.median():.3f}")
            if len(valid_anchor_diffs) > 0:
                print(f"  Twin-to-anchor diff - Mean: {valid_anchor_diffs.mean():.3f}, Median: {valid_anchor_diffs.median():.3f}")
    
    # Find worst consistency cases
    print(f"\nWorst parameter consistency cases (twin-to-anchor differences):")
    for param in ['teff', 'logg', 'feh']:
        col_name = f'{param}_anchor_diff_mean'
        if col_name in variations_df.columns:
            worst_idx = variations_df[col_name].idxmax()
            if not pd.isna(worst_idx):
                worst_star = variations_df.loc[worst_idx]
                print(f"{param.upper()}: Star {worst_star['star_idx']} - mean diff={worst_star[col_name]:.3f}, max diff={worst_star[f'{param}_anchor_diff_max']:.3f}")
    
    print("\n=== NEAREST SNR ANALYSIS ===")
    
    # Analyze SNR similarities
    snr_diffs = aggregated_df['nearest_snr_distance']
    
    print(f"SNR distance to nearest neighbor:")
    print(f"  Mean: {snr_diffs.mean():.4f}")
    print(f"  Median: {snr_diffs.median():.4f}")
    print(f"  Min: {snr_diffs.min():.4f}")
    print(f"  Max: {snr_diffs.max():.4f}")
    print(f"  Std: {snr_diffs.std():.4f}")
    
    # Analyze parameter differences between nearest SNR neighbors
    param_diffs = {}
    
    for param in ['teff', 'logg', 'feh']:
        # Get parameter values for each star and its nearest SNR neighbor
        star_values = aggregated_df[param].values
        neighbor_indices = aggregated_df['nearest_snr_idx'].values
        neighbor_values = aggregated_df.iloc[neighbor_indices][param].values
        
        # Calculate differences (excluding NaN values)
        valid_mask = ~(np.isnan(star_values) | np.isnan(neighbor_values))
        if np.any(valid_mask):
            diffs = np.abs(star_values[valid_mask] - neighbor_values[valid_mask])
            param_diffs[param] = diffs
            
            print(f"\n{param.upper()} differences with nearest SNR neighbors:")
            print(f"  Mean: {diffs.mean():.4f}")
            print(f"  Median: {np.median(diffs):.4f}")
            print(f"  Min: {diffs.min():.4f}")
            print(f"  Max: {diffs.max():.4f}")
            print(f"  Std: {diffs.std():.4f}")
    
    # Correlation between SNR similarity and parameter similarity
    print(f"\n=== SNR vs PARAMETER SIMILARITY ===")
    
    for param in ['teff', 'logg', 'feh']:
        if param in param_diffs:
            # Get valid SNR distances for the same pairs
            star_values = aggregated_df[param].values
            neighbor_indices = aggregated_df['nearest_snr_idx'].values
            neighbor_values = aggregated_df.iloc[neighbor_indices][param].values
            
            valid_mask = ~(np.isnan(star_values) | np.isnan(neighbor_values))
            if np.any(valid_mask):
                snr_distances = aggregated_df['nearest_snr_distance'].values[valid_mask]
                param_differences = param_diffs[param]
                
                correlation = np.corrcoef(snr_distances, param_differences)[0, 1]
                print(f"{param.upper()} difference vs SNR distance correlation: {correlation:.4f}")
    
    return variations_df
