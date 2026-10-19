"""
Encoder cache: content-addressed storage for frozen encoder latent vectors.

Cache layout:
    {cache_root}/{modality}_{checkpoint_hash}/
        features.npy       # (N, D) float32
        ids.parquet        # physical IDs for each row
        metadata.json      # encoder info, checkpoint hash, timestamp

Content addressing: the checkpoint file is hashed (SHA-256, first 12 chars)
so that re-running with a different checkpoint automatically creates a new
cache entry, and downstream stages can detect stale caches.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


def checkpoint_hash(checkpoint_path: str) -> str:
    """SHA-256 hash of a checkpoint file (first 12 hex chars)."""
    h = hashlib.sha256()
    with open(checkpoint_path, "rb") as f:
        # Read in 8MB chunks to avoid loading multi-GB files into memory
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()[:12]


def cache_key(modality: str, ckpt_path: str) -> str:
    """Deterministic cache directory name for a (modality, checkpoint) pair."""
    h = checkpoint_hash(ckpt_path)
    return f"{modality}_{h}"


class EncoderCache:
    """Read/write interface for cached encoder features.

    Parameters
    ----------
    cache_root : str
        Root directory for all caches.
    modality : str
        One of 'kepler', 'lamost', 'apogee', 'galah', 'tess'.
    checkpoint_path : str
        Path to the encoder checkpoint file.
    """

    def __init__(self, cache_root: str, modality: str, checkpoint_path: str):
        self.modality = modality
        self.checkpoint_path = checkpoint_path
        self._hash = checkpoint_hash(checkpoint_path)
        self._dir = Path(cache_root) / cache_key(modality, checkpoint_path)

    @property
    def exists(self) -> bool:
        return (self._dir / "features.npy").exists()

    @property
    def path(self) -> Path:
        return self._dir

    def save(
        self,
        features: np.ndarray,
        ids_df: pd.DataFrame,
        extra_metadata: Optional[dict] = None,
    ) -> None:
        """Persist features and IDs to disk.

        Parameters
        ----------
        features : np.ndarray
            (N, D) float32 array of encoder outputs.
        ids_df : pd.DataFrame
            DataFrame with physical IDs (KID, lamost_obsid, etc.) — one row
            per feature row, in the same order.
        extra_metadata : dict, optional
            Additional info to store (encoder class, config, etc.).
        """
        self._dir.mkdir(parents=True, exist_ok=True)
        np.save(self._dir / "features.npy", features.astype(np.float32))
        ids_df.to_parquet(self._dir / "ids.parquet", index=False)

        meta = {
            "modality": self.modality,
            "checkpoint_path": self.checkpoint_path,
            "checkpoint_hash": self._hash,
            "feature_shape": list(features.shape),
            "n_samples": int(features.shape[0]),
            "feature_dim": int(features.shape[1]),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        if extra_metadata:
            meta.update(extra_metadata)
        with open(self._dir / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2)

        print(f"Saved {self.modality} cache: {features.shape} -> {self._dir}")

    def load(self) -> tuple[np.ndarray, pd.DataFrame, dict]:
        """Load cached features, IDs, and metadata.

        Returns
        -------
        features : np.ndarray (N, D)
        ids_df : pd.DataFrame
        metadata : dict
        """
        features = np.load(self._dir / "features.npy")
        ids_df = pd.read_parquet(self._dir / "ids.parquet")
        with open(self._dir / "metadata.json") as f:
            metadata = json.load(f)
        return features, ids_df, metadata

    def load_features(self) -> np.ndarray:
        """Load only the feature array (faster for alignment training)."""
        return np.load(self._dir / "features.npy")

    def load_ids(self) -> pd.DataFrame:
        """Load only the ID mapping."""
        return pd.read_parquet(self._dir / "ids.parquet")


def list_caches(cache_root: str) -> list[dict]:
    """List all available caches with their metadata."""
    root = Path(cache_root)
    if not root.exists():
        return []
    results = []
    for d in sorted(root.iterdir()):
        meta_path = d / "metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                results.append(json.load(f))
    return results
