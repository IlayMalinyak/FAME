from __future__ import annotations

def run_analysis_pipeline(log_dir, local_rank, root_dir):
    """
    Run the full suite of analysis scripts on the experiment outputs.
    """
    if local_rank != 0:
        return
        
    print(f"\n=== Running Integrated Analysis Pipeline for {log_dir} ===")
    import subprocess
    from pathlib import Path
    import sys
    
    log_path = Path(log_dir)
    analysis_dir = Path(root_dir) / "analysis"
    
    # 1. Plot Losses
    # Look for any json file ending in fitres.json
    json_files = list(log_path.glob("*fitres.json"))
    if json_files:
        print(">> Running Loss Analysis...")
        try:
            subprocess.run([sys.executable, str(analysis_dir / "plot_losses.py"), 
                            "--json_path", str(json_files[0]),
                            "--output_dir", str(log_path / "loss_analysis")],
                           check=False)
        except Exception as e:
            print(f"Loss analysis failed: {e}")

    # 2. Concept Analysis (Linearity)
    svd_dir = log_path / "svd_features"
    if svd_dir.exists():
        print(">> Running Concept Analysis...")
        try:
            subprocess.run([sys.executable, str(analysis_dir / "analyze_concepts.py"),
                            "--log_dir", str(log_path),
                            "--output_dir", str(log_path / "concept_analysis")],
                           check=False)
        except Exception as e:
            print(f"Concept analysis failed: {e}")
            
    # 3. Duality Analysis (Orthogonality)
    if svd_dir.exists():
        print(">> Running Duality Analysis...")
        try:
            subprocess.run([sys.executable, str(analysis_dir / "analyze_duality.py"),
                            "--svd_dir", str(svd_dir),
                            "--output_dir", str(log_path / "duality_analysis")],
                           check=False)
        except Exception as e:
            print(f"Duality analysis failed: {e}")
            
    # 4. Projection Analysis (Commutativity)
    checkpoints = list(log_path.glob("*.pth"))
    if checkpoints:
        # Sort by modification time to get latest, or pick first
        checkpoint = checkpoints[0]
        print(f">> Running Projection Analysis on {checkpoint.name}...")
        try:
            subprocess.run([sys.executable, str(analysis_dir / "analyze_projections.py"),
                            "--checkpoint", str(checkpoint),
                            "--output_dir", str(log_path / "projection_analysis")],
                           check=False)
        except Exception as e:
            print(f"Projection analysis failed: {e}")

    # 5. SVD Feature Analysis (Eigenvalues, Angles, etc.)
    pred_files = list(log_path.glob("*_preds.csv"))
    if svd_dir.exists() and pred_files:
        print(">> Running SVD Feature Analysis...")
        try:
            subprocess.run([sys.executable, str(analysis_dir / "analyze_svd_features.py"),
                            "--svd_dir", str(svd_dir),
                            "--predictions_csv", str(pred_files[0]),
                            "--output_dir", str(log_path / "svd_analysis")],
                           check=False)
        except Exception as e:
            print(f"SVD Feature analysis failed: {e}")

    print("=== Analysis Pipeline Completed ===\n")

if __name__ == "__main__":
    # ... existing main execution ... (already ended by previous logic)
    pass
