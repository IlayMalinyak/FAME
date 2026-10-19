"""
Training Diagnostics Plotting Utilities

This module provides functions for plotting training diagnostics including:
1. Auxiliary loss curves (Regression, Duality, Covariance)
2. Duality analysis (for DualFormer models)

These functions are called automatically after training in kepler.py and tess.py.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_auxiliary_losses(json_path: str, output_dir: str) -> None:
    """
    Plot auxiliary losses (Regression, Duality, Covariance) from fit results JSON.
    
    This function reads the fit results JSON file and generates a multi-panel plot
    showing the evolution of auxiliary losses during training:
    - aux_loss_1: Regression Loss (quantile regression)
    - aux_loss_2: Duality Loss (for DualFormer models)
    - aux_loss_3: Covariance Loss (for VicReg/contrastive models)
    
    Parameters
    ----------
    json_path : str
        Path to the fit results JSON file
    output_dir : str
        Directory where the plot will be saved
        
    Notes
    -----
    Only non-empty losses are plotted. Some training methods may not use all
    three auxiliary losses.
    """
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"[plot_auxiliary_losses] Warning: Could not load {json_path}: {e}")
        return
    
    # Extract losses
    losses = {
        'Regression': {'train': data.get('train_aux_loss_1', []), 'val': data.get('val_aux_loss_1', [])},
        'Duality': {'train': data.get('train_aux_loss_2', []), 'val': data.get('val_aux_loss_2', [])},
        'Covariance': {'train': data.get('train_aux_loss_3', []), 'val': data.get('val_aux_loss_3', [])}
    }
    
    # Filter out empty losses
    losses_to_plot = {name: loss_dict for name, loss_dict in losses.items() 
                      if loss_dict['train'] and len(loss_dict['train']) > 0}
    
    if not losses_to_plot:
        print("[plot_auxiliary_losses] Warning: No auxiliary losses found in fit results")
        return
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Create plot
    num_plots = len(losses_to_plot)
    fig, axes = plt.subplots(1, num_plots, figsize=(6 * num_plots, 5))
    
    # Handle single subplot case
    if num_plots == 1:
        axes = [axes]
    
    for ax, (name, loss_dict) in zip(axes, losses_to_plot.items()):
        epochs = np.arange(len(loss_dict['train'])) + 1
        ax.plot(epochs, loss_dict['train'], label='Train', linewidth=2)
        
        if loss_dict['val'] and len(loss_dict['val']) > 0:
            # If validation has different length, interpolate epochs
            val_epochs = np.linspace(1, len(loss_dict['train']), len(loss_dict['val']))
            ax.plot(val_epochs, loss_dict['val'], label='Val', linewidth=2)
        
        ax.set_title(f"{name} Loss", fontsize=14, fontweight='bold')
        ax.set_xlabel("Epoch", fontsize=12)
        ax.set_ylabel("Loss", fontsize=12)
        ax.set_yscale('log')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'auxiliary_loss_curves.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[plot_auxiliary_losses] Saved to {save_path}")


def plot_duality_analysis(svd_dir: str, output_dir: str) -> None:
    """
    Analyze and plot duality terms: (emb1 · proj1) vs (emb2 · proj2).
    
    This function loads SVD features and generates diagnostic plots showing
    the correlation between duality terms, which is important for understanding
    DualFormer training dynamics.
    
    Parameters
    ----------
    svd_dir : str
        Directory containing SVD features (emb1.npy, proj1.npy, emb2.npy, proj2.npy)
    output_dir : str
        Directory where plots and metrics will be saved
        
    Notes
    -----
    Requires emb1, proj1, emb2, and proj2 features. If any are missing, the
    function returns early without plotting.
    """
    svd_dir = Path(svd_dir)
    output_dir = Path(output_dir)
    
    if not svd_dir.exists():
        print(f"[plot_duality_analysis] SVD directory does not exist: {svd_dir}")
        return
    
    # Load features
    try:
        features = {}
        for key in ['emb1', 'proj1', 'emb2', 'proj2']:
            npy_path = svd_dir / f'{key}.npy'
            if not npy_path.exists():
                print(f"[plot_duality_analysis] Missing {key}.npy, skipping duality analysis")
                return
            features[key] = np.load(npy_path)
    except Exception as e:
        print(f"[plot_duality_analysis] Error loading features: {e}")
        return
    
    emb1 = features['emb1']
    proj1 = features['proj1']
    emb2 = features['emb2']
    proj2 = features['proj2']
    
    # Compute per-sample dot products (quadratic form)
    term1 = np.sum(emb1 * proj1, axis=1)
    term2 = np.sum(emb2 * proj2, axis=1)
    
    # Compute magnitudes for normalization
    norm_emb1 = np.linalg.norm(emb1, axis=1)
    norm_proj1 = np.linalg.norm(proj1, axis=1)
    norm_emb2 = np.linalg.norm(emb2, axis=1)
    norm_proj2 = np.linalg.norm(proj2, axis=1)
    
    # Cosine similarity
    cos1 = term1 / (norm_emb1 * norm_proj1 + 1e-8)
    cos2 = term2 / (norm_emb2 * norm_proj2 + 1e-8)
    
    # Statistics
    corr_coef = np.corrcoef(term1, term2)[0, 1]
    print("\n[plot_duality_analysis] --- Duality Analysis ---")
    print(f"  Term 1 (emb1 · proj1): Mean={term1.mean():.4f}, Std={term1.std():.4f}")
    print(f"  Term 2 (emb2 · proj2): Mean={term2.mean():.4f}, Std={term2.std():.4f}")
    print(f"  Correlation(Term1, Term2): {corr_coef:.4f}")
    print(f"  Cosine(emb1, proj1): Mean={cos1.mean():.4f}")
    print(f"  Cosine(emb2, proj2): Mean={cos2.mean():.4f}")
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save metrics
    rows = [
        {'Metric': 'Mean Dot Product', 'Term1': term1.mean(), 'Term2': term2.mean()},
        {'Metric': 'Std Dot Product', 'Term1': term1.std(), 'Term2': term2.std()},
        {'Metric': 'Mean Cosine', 'Term1': cos1.mean(), 'Term2': cos2.mean()}
    ]
    pd.DataFrame(rows).to_csv(output_dir / 'duality_metrics.csv', index=False)
    
    # Plot 1: Scatter of Term1 vs Term2
    plt.figure(figsize=(8, 8))
    plt.scatter(term1, term2, alpha=0.5, s=2)
    min_val = min(term1.min(), term2.min())
    max_val = max(term1.max(), term2.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Ideal Duality (y=x)')
    plt.xlabel('emb1 · proj1', fontsize=12)
    plt.ylabel('emb2 · proj2', fontsize=12)
    plt.title(f'Duality Terms Correlation (r={corr_coef:.3f})', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(output_dir / 'duality_correlation.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Plot 2: Distribution of Dot Products vs Cosines
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Dot Products
    sns.histplot(term1, color='blue', label='emb1 · proj1', ax=axes[0], kde=True, alpha=0.3)
    sns.histplot(term2, color='orange', label='emb2 · proj2', ax=axes[0], kde=True, alpha=0.3)
    axes[0].set_title('Distribution of Dot Products (Quadratic Form)', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Value', fontsize=12)
    axes[0].legend()
    
    # Cosines
    sns.histplot(cos1, color='blue', label='cos(emb1, proj1)', ax=axes[1], kde=True, alpha=0.3)
    sns.histplot(cos2, color='orange', label='cos(emb2, proj2)', ax=axes[1], kde=True, alpha=0.3)
    axes[1].set_title('Distribution of Cosine Similarities', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Cosine Similarity', fontsize=12)
    axes[1].axvline(0, color='red', linestyle='--', alpha=0.5)
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / 'duality_distributions.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[plot_duality_analysis] Saved plots to {output_dir}")


def run_training_diagnostics(
    fit_res_json: str,
    svd_dir: Optional[str] = None,
    output_dir: Optional[str] = None
) -> None:
    """
    Run all training diagnostic plots.
    
    This is the main entry point for generating training diagnostic plots.
    It calls both auxiliary loss plotting and duality analysis (if applicable).
    
    Parameters
    ----------
    fit_res_json : str
        Path to the fit results JSON file
    svd_dir : str, optional
        Directory containing SVD features for duality analysis
        If None, duality analysis is skipped
    output_dir : str, optional
        Directory where plots will be saved
        If None, uses the directory of fit_res_json
        
    Notes
    -----
    This function handles missing files gracefully and does not interrupt
    the training workflow if plotting fails.
    """
    # Determine output directory
    if output_dir is None:
        output_dir = os.path.dirname(fit_res_json)
    else:
        os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*80)
    print("RUNNING TRAINING DIAGNOSTICS")
    print("="*80)
    
    # Plot auxiliary losses
    plot_auxiliary_losses(fit_res_json, output_dir)
    
    # Plot duality analysis (if SVD features available)
    if svd_dir is not None and os.path.exists(svd_dir):
        plot_duality_analysis(svd_dir, output_dir)
    else:
        if svd_dir is not None:
            print(f"[run_training_diagnostics] SVD directory not found: {svd_dir}")
        print("[run_training_diagnostics] Skipping duality analysis")
    
    print("="*80)
    print("TRAINING DIAGNOSTICS COMPLETE")
    print(f"Results saved to: {output_dir}")
    print("="*80 + "\n")
