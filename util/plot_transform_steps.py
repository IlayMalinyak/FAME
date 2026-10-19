from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
try:
    from transforms.transforms import build_astroconformer_preprocess, FilterByQualityFlag, RollingSigmaClip, SavGolDetrendAdaptive, LinearGapFill, LogScaledStdNormalization, ACF
except ImportError:
    # If running from different directory
    import sys
    import os
    sys.path.append(os.path.dirname(__file__))
    from transforms.transforms import build_astroconformer_preprocess, FilterByQualityFlag, RollingSigmaClip, SavGolDetrendAdaptive, LinearGapFill, LogScaledStdNormalization, ACF

def plot_astroconformer_preprocessing_steps(data, mask=None, title_prefix="Light Curve",
                                                 figsize=(12, 18), use_acf=True):
    """
    Plot each step of the astroconformer preprocessing pipeline.
    
    Parameters:
    -----------
    data : array-like
        Raw light curve data
    mask : array-like, optional
        Quality mask for the data
    title_prefix : str, optional
        Prefix for subplot titles
    figsize : tuple, optional
        Figure size (width, height)
    use_acf : bool, optional
        Whether to include ACF computation in the pipeline
        
    Returns:
    --------
    fig : matplotlib.figure.Figure
        The figure object
    axes : array of matplotlib.axes.Axes
        Array of subplot axes
    """
    
    # Initialize transforms
    transforms = [
        FilterByQualityFlag(),
        RollingSigmaClip(),
        SavGolDetrendAdaptive(),
        LinearGapFill(),
    ]
    
    transform_names = [
        "Raw Data",
        "Quality Filter",
        "Sigma Clipping", 
        "SavGol Detrending",
        "Gap Filling",
    ]
    
    # Add ACF if requested (after gap filling, before normalization)
    if use_acf:
        acf_kwargs = {'max_lag_day': None, 'max_len': int(len(data)), 'normalize': True}
        transforms.append(ACF(**acf_kwargs))
        transform_names.append("ACF Computation")
    
    # Add final normalization step
    transforms.append(LogScaledStdNormalization())
    transform_names.append("Normalization")
    
    # Create figure with appropriate number of subplots
    n_plots = len(transform_names)
    fig, axes = plt.subplots(n_plots, 1, figsize=figsize)
    fig.suptitle(f'{title_prefix} - Astroconformer Preprocessing Steps', fontsize=40, fontweight='bold')
    
    # Track data through pipeline
    current_data = np.array(data)
    current_mask = mask
    info = {}
    
    # Plot raw data
    x = np.arange(len(current_data))
    if current_data.ndim > 1:
        # If multi-dimensional, plot first channel
        axes[0].plot(x, current_data[:, 0], 'b-', alpha=0.7, c='gray', linewidth=0.8)
        axes[0].set_title(f"Step 0: {transform_names[0]}", fontsize=14, fontweight='bold')
    else:
        axes[0].plot(x, current_data, 'b-', alpha=0.7, c='gray', linewidth=0.8)
        axes[0].set_title(f"Step 0: {transform_names[0]}", fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Flux', fontsize=30)
    axes[0].tick_params(axis='both', which='major', labelsize=20)
    axes[0].grid(True, alpha=0.3)
    
    # Apply each transform and plot
    for i, (transform, name) in enumerate(zip(transforms, transform_names[1:])):
        try:
            current_data, current_mask, info = transform(current_data, mask=current_mask, info=info)
            
            # Special handling for ACF output
            if isinstance(transform, ACF):
                # ACF returns autocorrelation values, plot them differently
                lag_x = np.arange(len(current_data))
                acf = info['acf'].squeeze()
                axes[i+1].plot(lag_x, acf, 'b-', alpha=0.7, c='red', linewidth=0.8)
                axes[i+1].set_ylabel('Autocorrelation', fontsize=30)
                axes[i+1].set_xlabel('Lag', fontsize=30)
                axes[i+1].set_ylim(-2,2)
            else:
                # Regular flux data plotting
                if current_data.ndim > 1:
                    # If multi-dimensional, plot first channel
                    axes[i+1].plot(x, current_data[:, 0], 'b-', alpha=0.7, c='gray', linewidth=0.8)
                else:
                    axes[i+1].plot(x, current_data, 'b-', alpha=0.7, c='gray', linewidth=0.8)
                axes[i+1].set_ylabel('Flux', fontsize=30)
                
            axes[i+1].set_title(f"Step {i+1}: {name}", fontsize=14, fontweight='bold')
            axes[i+1].tick_params(axis='both', which='major', labelsize=20)
            axes[i+1].grid(True, alpha=0.3)
            
        except Exception as e:
            # If transform fails, show error
            axes[i+1].text(0.5, 0.5, f'Transform failed:\n{str(e)}', 
                          transform=axes[i+1].transAxes, ha='center', va='center',
                          bbox=dict(boxstyle='round', facecolor='red', alpha=0.3))
            axes[i+1].set_title(f"Step {i+1}: {name} (FAILED)", fontsize=14, fontweight='bold')
            axes[i+1].set_ylabel('Flux', fontsize=12)
            axes[i+1].tick_params(axis='both', which='major', labelsize=11)
            break
    
    # Set x-label for bottom plot
    axes[-1].set_xlabel('Time Index', fontsize=30)
    
    plt.tight_layout()
    return fig, axes


def plot_astroconformer_preprocessing_comparison(data, mask=None, title_prefix="Light Curve", figsize=(15, 10)):
    """
    Plot before/after comparison of astroconformer preprocessing.
    
    Parameters:
    -----------
    data : array-like
        Raw light curve data
    mask : array-like, optional
        Quality mask for the data
    title_prefix : str, optional
        Prefix for subplot titles
    figsize : tuple, optional
        Figure size (width, height)
        
    Returns:
    --------
    fig : matplotlib.figure.Figure
        The figure object
    axes : array of matplotlib.axes.Axes
        Array of subplot axes
    """
    
    # Build full preprocessing pipeline
    preprocess_pipeline = build_astroconformer_preprocess()
    
    # Create figure
    fig, axes = plt.subplots(2, 1, figsize=figsize)
    fig.suptitle(f'{title_prefix} - Astroconformer Preprocessing Comparison', fontsize=16, fontweight='bold')
    
    # Plot original data
    x = np.arange(len(data))
    if data.ndim > 1:
        axes[0].plot(x, data[:, 0], 'b-', alpha=0.7, linewidth=0.8)
    else:
        axes[0].plot(x, data, 'b-', alpha=0.7, linewidth=0.8)
    axes[0].set_title('Original Light Curve')
    axes[0].set_ylabel('Flux')
    axes[0].grid(True, alpha=0.3)
    
    # Apply full preprocessing
    try:
        processed_data, processed_mask, info = preprocess_pipeline(data, mask=mask, info={})
        
        # Plot processed data
        if processed_data.ndim > 1:
            axes[1].plot(x, processed_data[:, 0], 'r-', alpha=0.7, linewidth=0.8)
        else:
            axes[1].plot(x, processed_data, 'r-', alpha=0.7, linewidth=0.8)
        axes[1].set_title('Fully Processed Light Curve')
        axes[1].set_ylabel('Flux')
        axes[1].grid(True, alpha=0.3)
        
        # Print info about processing
        print("Processing info:", info)
        
    except Exception as e:
        axes[1].text(0.5, 0.5, f'Preprocessing failed:\n{str(e)}', 
                    transform=axes[1].transAxes, ha='center', va='center',
                    bbox=dict(boxstyle='round', facecolor='red', alpha=0.3))
        axes[1].set_title('Preprocessing FAILED')
    
    axes[1].set_xlabel('Time Index')
    plt.tight_layout()
    return fig, axes


def plot_real_lightcurve_transforms(lightcurve_data, mask=None, star_id="Unknown", save_plots=False):
    """
    Convenient function to plot transformations for real light curve data.
    
    Parameters:
    -----------
    lightcurve_data : array-like
        Light curve flux values
    mask : array-like, optional
        Quality mask
    star_id : str, optional
        Identifier for the star (used in titles)
    save_plots : bool, optional
        Whether to save plots to files
        
    Returns:
    --------
    tuple of (fig1, axes1, fig2, axes2)
        The two figures and their axes
    """
    # Plot step-by-step transformations
    fig1, axes1 = plot_astroconformer_preprocessing_steps(
        lightcurve_data, mask=mask, title_prefix=f"Star {star_id}", figsize=(24,36), use_acf=True
    )
    
    # Plot before/after comparison
    fig2, axes2 = plot_astroconformer_preprocessing_comparison(
        lightcurve_data, mask=mask, title_prefix=f"Star {star_id}"
    )
    
    if save_plots:
        fig1.savefig(f'lightcurve_{star_id}_steps.png', dpi=150, bbox_inches='tight')
        fig2.savefig(f'lightcurve_{star_id}_comparison.png', dpi=150, bbox_inches='tight')
        print(f"Plots saved for star {star_id}")
    
    return fig1, axes1, fig2, axes2


if __name__ == "__main__":
    # Example usage with synthetic data
    np.random.seed(42)
    t = np.linspace(0, 10, 1000)
    # Create synthetic light curve with trend and noise
    flux = 1.0 + 0.1 * np.sin(2 * np.pi * t) + 0.05 * t + 0.02 * np.random.randn(len(t))
    
    # Add some quality issues
    mask = np.random.random(len(flux)) > 0.95  # 5% bad data
    flux[mask] = np.nan
    
    # Plot using convenience function
    fig1, axes1, fig2, axes2 = plot_real_lightcurve_transforms(flux, star_id="Synthetic_001")
    plt.show()