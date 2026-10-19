from __future__ import annotations
import matplotlib.pyplot as plt
import os
import umap
import numpy as np
from scipy.signal import savgol_filter as savgol
import os
os.system("pip install seaborn")
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd


from util.scalars import BOUNDS


def r2_score(targets, preds):
    ss_res = np.sum((targets - preds) ** 2)
    ss_tot = np.sum((targets - np.mean(targets)) ** 2)
    return 1 - ss_res / ss_tot

def scale_prop(arr, prop, bounds):
    if f'MIN_{prop.upper()}' in bounds.keys():
        min_val = bounds[f'MIN_{prop.upper()}']
        max_val = bounds[f'MAX_{prop.upper()}']
        arr = arr * (max_val - min_val) + min_val
    return arr

def get_scaled_predictions(df, prop_col, bounds=None):
    print(f"scaling {prop_col} with {bounds}")
    bounds = BOUNDS if bounds is None else bounds
    preds_median = scale_prop(df[f'pred_{prop_col}_q0.500'].values, prop_col, bounds) 
    preds_lower_80 = scale_prop(df[f'pred_{prop_col}_q0.100'].values, prop_col, bounds)
    preds_upper_80 = scale_prop(df[f'pred_{prop_col}_q0.900'].values, prop_col, bounds)
    preds_lower_50 = scale_prop(df[f'pred_{prop_col}_q0.250'].values, prop_col, bounds)
    preds_upper_50 = scale_prop(df[f'pred_{prop_col}_q0.750'].values, prop_col, bounds)

    print('after scaling: ', preds_median.min(), preds_median.max())

    sort_idx = np.argsort(preds_median)
    preds_median = preds_median[sort_idx]
    preds_lower_80 = preds_lower_80[sort_idx]
    preds_upper_80 = preds_upper_80[sort_idx]
    preds_lower_50 = preds_lower_50[sort_idx]
    preds_upper_50 = preds_upper_50[sort_idx]
    return preds_median, preds_lower_80, preds_upper_80, preds_lower_50, preds_upper_50, sort_idx

def get_metrics(targets, preds_median):
    avg_err = np.mean(np.abs(targets - preds_median))
    rms = np.sqrt(np.mean((targets - preds_median) ** 2))
    r_squared = r2_score(targets, preds_median)
    acc_10p = (np.abs(targets - preds_median) < (np.abs(targets) * 0.1)).sum() / len(targets)
    return avg_err, rms, r_squared, acc_10p

def plot_quantile_property(df, target_col, pred_col,
                        save_dir, scale_target=True,
                        color_col=None, bounds=None,
                        density=False, suffix=''):
    """
    Modified to return figure instead of showing/saving it
    """
    print(pred_col, "number of samples - ", len(df))
    df_clean = df.dropna(subset=[f'target_{target_col}'])
    targets = df_clean[f'target_{target_col}'].values
    bounds = BOUNDS if bounds is None else bounds

    # Get predictions for all quantiles
    (preds_median, preds_lower_80, preds_upper_80,
    preds_lower_50, preds_upper_50, sort_idx) = get_scaled_predictions(df_clean, pred_col, bounds)

    if scale_target:
        targets = scale_prop(targets, target_col, bounds) 
    targets = targets[sort_idx]
    
    # Calculate metrics using median predictions
    avg_err, rms, r_squared, acc_10p = get_metrics(targets, preds_median)
    # Calculate coverage
    coverage_80 = ((targets >= preds_lower_80) & (targets <= preds_upper_80)).sum() / len(targets)
    coverage_50 = ((targets >= preds_lower_50) & (targets <= preds_upper_50)).sum() / len(targets)

    print("metrics:\n ", "MAE:", avg_err, "RMSE:", rms, "R2:", r_squared, "ACC:", acc_10p,
        "80% coverage:", coverage_80, "50% coverage:", coverage_50)

    # Create figure
    if color_col is not None and color_col in df_clean.columns:
        print("using color column: ", color_col)
        color = df_clean[color_col].values[sort_idx]
        label = color_col
        if 'snr' in color_col.lower():
            color = np.log(color)
            label = f'log({color_col})'
    else:
        color = 'sandybrown'

    fig, ax = plt.subplots()
    if density:
        hb = ax.hexbin(preds_median, targets, gridsize=50, cmap='viridis', mincnt=1)
        plt.colorbar(hb, label='Counts')
    else:
        sc = ax.scatter(preds_median, targets, alpha=0.5, s=10, c=color)
        
        # Calculate appropriate window length for savgol filter
        # Must be odd and less than or equal to data length
        data_len = len(preds_median)
        print(f"DEBUG: data_len for savgol: {data_len}")
        
        if data_len > 3: # Need at least polyorder + some points
            window_len = min(21, data_len)
            if window_len % 2 == 0:
                window_len -= 1
            if window_len <= 1: # Window too small for smoothing
                 window_len = 0 
        else:
            window_len = 0
            
        print(f"DEBUG: using window_len: {window_len}")

        if window_len > 1:
            try:
                ax.plot(preds_median,
                        savgol(preds_lower_50, window_len, polyorder=1),
                        alpha=0.3,
                        color='red')
                ax.plot(preds_median,
                        savgol(preds_upper_50, window_len, polyorder=1),
                        alpha=0.3,
                        color='red',
                        label='50% confidence interval')
                ax.plot(preds_median,
                        savgol(preds_lower_80, window_len, polyorder=1),
                        alpha=0.3,
                        color='saddlebrown')
                ax.plot(preds_median,
                        savgol(preds_upper_80, window_len, polyorder=1),
                        alpha=0.3,
                        color='saddlebrown',
                        label='80% confidence interval')
            except Exception as e:
                print(f"Warning: savgol filter failed: {e}")
                # Fallback to plotting raw lines if filter fails
                ax.plot(preds_median, preds_lower_50, alpha=0.3, color='red', linestyle='--')
                ax.plot(preds_median, preds_upper_50, alpha=0.3, color='red', linestyle='--', label='50% CI')
                # Only label once in fallback too? 
                # Original code labeled upper_50 and upper_80.
        else:
             # Skip smoothing if data too small
            ax.plot(preds_median, preds_lower_50, alpha=0.3, color='red')
            ax.plot(preds_median, preds_upper_50, alpha=0.3, color='red', label='50% confidence interval')
            ax.plot(preds_median, preds_lower_80, alpha=0.3, color='saddlebrown')
            ax.plot(preds_median, preds_upper_80, alpha=0.3, color='saddlebrown', label='80% confidence interval')
        
        ax.legend(loc='best')

        if color_col is not None and color_col in df_clean.columns:
            plt.colorbar(sc, label=label)

    # Set equal aspect and limits
    data_min = min(np.min(preds_median), np.min(targets))
    data_max = max(np.max(preds_median), np.max(targets))
    padding = (data_max - data_min) * 0.05
    data_min -= padding
    data_max += padding

    ax.set_xlim(data_min, data_max)
    ax.set_ylim(data_min, data_max)
    ax.set_aspect('equal')

    # Diagonal line
    ax.plot([data_min, data_max], [data_min, data_max], 'k--', alpha=0.8)

    # Labels and title
    ax.set_xlabel(f'Predicted {pred_col}')
    ax.set_ylabel(f'Target {target_col}')
    ax.set_title(f'MAE: {avg_err:.3f}')
    

    plt.savefig(f'{save_dir}/predictions_{pred_col}_{suffix}.png')
    plt.close()


def scatter_mae_vs_snr(df, target_col, pred_col,
                        save_dir, scale_target=True,
                        snr_col='SNR', max_snr=np.inf, bins=10, bounds=None):

    df_clean = df.dropna(subset=[f'target_{target_col}'])
    targets = df_clean[f'target_{target_col}'].values
    bounds = BOUNDS if bounds is None else bounds

    # Get predictions for all quantiles
    (preds_median, preds_lower_80, preds_upper_80,
    preds_lower_50, preds_upper_50, sort_idx) = get_scaled_predictions(df_clean, pred_col, bounds)

    if scale_target:
        targets = scale_prop(targets, target_col, bounds) 
    targets = targets[sort_idx]
    
    mae = np.abs(targets - preds_median)

    if snr_col is not None:
        snr = df_clean[snr_col].values
        snr = snr[sort_idx]

        plt.scatter(snr, mae, alpha=0.4, s=10, color='skyblue')
        plt.yscale('log')
        plt.xscale('log')
        plt.xlabel('SNR')
        plt.ylabel(f'{target_col} Absolute Error')
        plt.savefig(f'{save_dir}/snr_vs_mae_scatter_{pred_col}.png')
        plt.close()

        # Box plot
        quantiles = np.linspace(0, 1, bins + 1)
        max_snr = min(snr.max(), max_snr)
        snr_bins = np.quantile(snr, quantiles)

        # Create bin labels
        bin_labels = [f'{snr_bins[i]:.0f}'
                    for i in range(len(snr_bins) - 1)]

        # Assign each point to a bin
        binned_data = []

        for i in range(len(snr_bins) - 1):
            mask = (snr >= snr_bins[i]) & (snr < snr_bins[i + 1])
            # For the last bin, include the right edge
            if i == len(snr_bins) - 2:
                mask = (snr >= snr_bins[i]) & (snr <= snr_bins[i + 1])
            binned_data.append(mae[mask])

        # Create the boxplots
        # Create the boxplots without any labels and with patch_artist=True
        bp1 = plt.boxplot(binned_data,
                        whis=1.5,
                        showfliers=False,
                        positions=np.arange(1, len(bin_labels) + 1) - 0.2,
                        widths=0.3,
                        patch_artist=True)  # Add this!



        for patch in bp1['boxes']:
            patch.set_facecolor('lightsalmon')
            patch.set_alpha(0.7)

        # Set x-axis labels manually
        plt.xticks(range(1, len(bin_labels) + 1), bin_labels)

        plt.xlabel('SNR bins')
        plt.ylabel(f'{target_col} Absolute Error')
        plt.legend()
        plt.savefig(f'{save_dir}/snr_vs_mae_box_{pred_col}.png')
        plt.close()

def plot_reconstruction(true, preds, info, losses, wv=None, id_name='APOGEE_ID', num_sampels=10,
                        savedir='figs', mask_gaps=True, zoom_width=500):
    """Reconstruction figures over REAL spectrum only.

    Spectra arrive zero-filled in the inter-chip/CCD gaps and zero-padded to
    max_len. That is 14% of an APOGEE target but ~70% of a GALAH one (three
    blocks of ~3963 / 2746 / 3313 px), so plotting the raw array mostly shows
    a model reproducing zeros. With mask_gaps=True the gap pixels are set to NaN
    (matplotlib breaks the line there) and the zoom panel auto-centres on the
    LONGEST contiguous valid run instead of the old hardcoded [1500:2000] —
    a window that lands inside GALAH's first gap and showed pure zeros.
    The title reports MSE over valid pixels, which is the honest number.
    """
    for i in range(num_sampels):
        fig, axes = plt.subplots(2,1)
        id = info[id_name][i]
        loss = losses[i]
        decode_sample = np.asarray(preds[i])
        true_sample = np.asarray(true[i])
        x = wv[i] if (wv is not None and len(wv) > 0) else np.arange(0, len(decode_sample))
        x = np.asarray(x)
        if len(x) < len(true_sample):
            true_sample = true_sample[:len(x)]
            decode_sample = decode_sample[:len(x)]
        elif len(x) > len(true_sample):
            x = x[:len(true_sample)]

        if mask_gaps:
            valid = np.isfinite(true_sample) & (true_sample != 0)
        else:
            valid = np.ones(len(true_sample), dtype=bool)
        if not valid.any():
            valid = np.ones(len(true_sample), dtype=bool)

        # NaN out the gaps so the line breaks instead of being dragged to zero
        true_plot = np.where(valid, true_sample, np.nan)
        decode_plot = np.where(valid, decode_sample, np.nan)

        # Zoom on the middle of the longest contiguous real-spectrum run
        vidx = np.flatnonzero(valid)
        runs = np.split(vidx, np.where(np.diff(vidx) != 1)[0] + 1)
        longest = max(runs, key=len)
        centre = (longest[0] + longest[-1]) // 2
        half = int(min(zoom_width // 2, max(len(longest) // 2, 1)))
        lo, hi = max(int(longest[0]), centre - half), min(int(longest[-1]) + 1, centre + half)

        mse_valid = float(np.mean((decode_sample[valid] - true_sample[valid]) ** 2))

        axes[0].plot(x, true_plot, alpha=0.5, label='Original Sample')
        axes[0].plot(x, decode_plot, alpha=0.3, label='Decoded Sample')
        axes[1].plot(x[lo:hi], true_sample[lo:hi], alpha=0.7, label='True Sample')
        axes[1].plot(x[lo:hi], decode_sample[lo:hi], alpha=0.5, label='Decoded Sample')
        fig.suptitle(f'id: {id}, loss: {loss:.5f} | valid-px MSE: {mse_valid:.5f} '
                     f'| real spectrum: {100*valid.mean():.0f}%')
        if wv is not None:
            fig.supxlabel('Wavelegnth (A)')
        fig.supylabel('Flux')
        plt.tight_layout()
        plt.legend()
        plt.savefig(f'{savedir}/reconstruction_sample_{i}.png')
        plt.close()

def plot_umap(
    df,
    features,
    prop_cols,
    bounds=None,
    save_dir="./",
    max_fit_samples: int | None = 100_000,
    max_plot_samples: int | None = 1000_000,
    random_state: int = 42,
):
    bounds = BOUNDS if bounds is None else bounds
    print("UMAP: df ,features - ", df.shape, features.shape)
    if 'umap_x' not in df.columns:
        reducer_standard = umap.UMAP(
            n_components=2,
            random_state=random_state,
        )
        if max_fit_samples is not None and len(features) > max_fit_samples:
            rng = np.random.default_rng(random_state)
            subset_idx = rng.choice(len(features), size=max_fit_samples, replace=False)
            reducer_standard.fit(features[subset_idx])
            umap_coords = reducer_standard.transform(features)
        else:
            umap_coords = reducer_standard.fit_transform(features)
        df['umap_x'] = umap_coords[:, 0]
        df['umap_y'] = umap_coords[:, 1]
    for prop_col in prop_cols:
        print(f'plotting umap with {prop_col} colors')
        
        # Determine which column to use
        col_name = None
        if f'target_{prop_col}' in df.columns:
            col_name = f'target_{prop_col}'
        elif prop_col in df.columns:
            col_name = prop_col
            
        if col_name is None:
            print(f"Skipping {prop_col}: neither '{prop_col}' nor 'target_{prop_col}' found in columns")
            print(list(df.columns))
            continue

        if 'snr' in prop_col.lower() or 'prot' in prop_col.lower():
            # Handle potentially missing or zero values for log
            vals = df[col_name].values
            # Avoid log(0) or log(negative)
            valid_mask = vals > 0
            color_full = np.full_like(vals, np.nan, dtype=float)
            color_full[valid_mask] = np.log(vals[valid_mask])
            label = f'log({prop_col})'
        elif not pd.api.types.is_numeric_dtype(df[col_name]):
            print(f"Encoding categorical column {col_name}")
            clean_col = df[col_name].fillna('Unknown').astype(str)
            codes, uniques = pd.factorize(clean_col)
            color_full = codes
            label = prop_col
            print(f"Classes: {uniques}")
        else:
            color_full = scale_prop(df[col_name], prop_col, bounds)
            label = prop_col
            
        if max_plot_samples is not None and len(df) > max_plot_samples:
            rng = np.random.default_rng(random_state)
            sample_idx = rng.choice(len(df), size=max_plot_samples, replace=False)
            plot_df = df.iloc[sample_idx]
            color = color_full[sample_idx]
        else:
            plot_df = df
            color = color_full

        plt.scatter(plot_df['umap_x'], plot_df['umap_y'], c=color, s=2, cmap='viridis')
        plt.colorbar(label=label)
        plt.xlabel('umap_x')
        plt.ylabel('umap_y')
        plt.savefig(f'{save_dir}/umap_{prop_col}.png')
        plt.close()
    
def plot_features(features, save_dir, sample_size=10):
    B, N = features.shape
    sample_size = min(sample_size, B)
    sample_indices = np.random.choice(B, size=sample_size, replace=False)
    sample_features = features[sample_indices]
    
    # Create a comprehensive figure with multiple subplots
    fig = plt.figure(figsize=(20, 16))
    
    
    # Stacked Line Plot - Shows feature profiles overlaid
    ax = plt.subplot(1, 2, 1)
    for i, sample_idx in enumerate(sample_indices):
        alpha = 0.7 - (i * 0.05)  # Gradually decrease opacity
        ax.plot(features[sample_idx], alpha=max(alpha, 0.2), linewidth=1.5)
    
    # Highlight the mean
    mean_features = np.mean(features, axis=0)
    ax.plot(mean_features, color='red', linewidth=3, label='Mean', alpha=0.9)
    ax.set_xlabel('Feature Index')
    ax.set_ylabel('Feature Value')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Sparsity Distribution
    ax2 = plt.subplot(1, 2, 2)
    sparsity_ratios = []
    for i in range(B):
        non_zero = np.count_nonzero(np.abs(features[i]) > 1e-8)  # Consider very small values as zero
        sparsity_ratios.append(non_zero / N)
    
    ax2.hist(sparsity_ratios, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    ax2.axvline(np.mean(sparsity_ratios), color='red', linestyle='--', linewidth=2, 
                label=f'Mean: {np.mean(sparsity_ratios):.3f}')
    ax2.set_title(f'Sparsity Distribution', fontweight='bold')
    ax2.set_xlabel('Non-zero Ratio')
    ax2.set_ylabel('Frequency')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/feature_analysis.png')
    plt.close()


def postprocess_spectra(df, features, prop_cols, save_dir, bounds=None, color_col=None, snr_col='SNR'):
    print("color column: ", color_col)
    os.makedirs(save_dir, exist_ok=True)
    for prop_col in prop_cols:
        if 'snr' in prop_col.lower():
            continue
        plot_quantile_property(df, prop_col, prop_col, save_dir=save_dir,
        bounds=bounds, color_col=color_col, suffix=f'scatter_{color_col}')
        plot_quantile_property(df, prop_col, prop_col, save_dir=save_dir,
        bounds=bounds, color_col=None, density=True, suffix=f'density')
        scatter_mae_vs_snr(df, prop_col, prop_col, save_dir=save_dir,
        bounds=bounds, snr_col=snr_col, bins=10)
        
    plot_umap(df, features, prop_cols, bounds, save_dir)
    plot_features(features, save_dir)


def postprocess_lightcurve(df, features, umap_props, scatter_props, save_dir, bounds=None, color_col=None):
    os.makedirs(save_dir, exist_ok=True)
    plot_umap(df, features, umap_props, bounds, save_dir)
    plot_features(features, save_dir)
    for prop_col in scatter_props:
        print("plotting quantile: ", prop_col)
        # Standard Scatter
        plot_quantile_property(df, prop_col, prop_col, save_dir=save_dir,
        bounds=bounds, color_col=color_col, suffix=f'scatter_{color_col}')
        # Density
        plot_quantile_property(df, prop_col, prop_col, save_dir=save_dir,
        bounds=bounds, color_col=None, density=True, suffix=f'density')
        
        # Uncertainty Colored Scatter
        # Check if necessary columns exist
        q90_col = f'pred_{prop_col}_q0.900'
        q10_col = f'pred_{prop_col}_q0.100'
        q75_col = f'pred_{prop_col}_q0.750'
        q25_col = f'pred_{prop_col}_q0.250'
        
        if all(c in df.columns for c in [q90_col, q10_col, q75_col, q25_col]):
            # Calculate widths
            width_80_col = f'{prop_col}_width_80'
            width_50_col = f'{prop_col}_width_50'
            
            # Calculate un-normalization factor (scale)
            scale = 1.0
            if bounds is not None:
                prop_upper = prop_col.upper()
                if f'MAX_{prop_upper}' in bounds and f'MIN_{prop_upper}' in bounds:
                     scale = bounds[f'MAX_{prop_upper}'] - bounds[f'MIN_{prop_upper}']
            
            # Widths in physical units (un-normalized)
            df[width_80_col] = (df[q90_col] - df[q10_col]) * scale
            df[width_50_col] = (df[q75_col] - df[q25_col]) * scale
            
            # Plot 80% Confidence Interval Width
            plot_quantile_property(df, prop_col, prop_col, save_dir=save_dir,
            bounds=bounds, color_col=width_80_col, suffix='uncertainty_80')
            
            # Plot 50% Confidence Interval Width
            plot_quantile_property(df, prop_col, prop_col, save_dir=save_dir,
            bounds=bounds, color_col=width_50_col, suffix='uncertainty_50')
        



