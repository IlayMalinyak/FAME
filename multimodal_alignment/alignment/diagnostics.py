"""Phase-diagram diagnostic for modality pairs (direct-spectral method).

Thin wrapper over :mod:`multimodal_alignment.alignment.phase_diagram`. Estimates Δ_CA and Δ_CP
directly from the CCA spectrum and the SVD of A = Σ_yx · Σ_xx^{-1/2}, classifies
signal/nuisance components via piecewise-linear elbow detection on a CV-Ridge
R² oracle, and selects the Option-B CP direction (source modality with higher
Δ_CP).

Spec reference: research_plan §4.3 (Algorithm 1) +
``/home/ilay.kamai/work/multimodal-ML/src/logs/PARAMETER_ESTIMATION.md``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from multimodal_alignment.alignment.phase_diagram import estimate_phase_direct


@dataclass
class PairDiagnostic:
    """Direct-spectral diagnostic result for one modality pair."""
    mod_a: str
    mod_b: str
    n_matched: int
    delta_ca: float
    delta_cp_a_to_b: float
    delta_cp_b_to_a: float
    regime: str
    selected_direction: str
    n_signal_cca: int
    elbow_strength_cca: float
    elbow_strength_cp_a_to_b: float
    elbow_strength_cp_b_to_a: float

    @property
    def delta_cp(self) -> float:
        return max(self.delta_cp_a_to_b, self.delta_cp_b_to_a)


def run_pair_diagnostic(
    z_a: np.ndarray,
    z_b: np.ndarray,
    y: np.ndarray,
    mod_a: str,
    mod_b: str,
    n_components: int = 50,
    pca_prereduce: int | None = 100,
) -> PairDiagnostic:
    """Run the direct-spectral diagnostic for one modality pair.

    Parameters
    ----------
    z_a, z_b
        Encoder outputs for matched stars, shape (N, d_a) / (N, d_b).
    y
        Shared label vector (e.g. logg). NaNs are dropped.
    mod_a, mod_b
        Modality names.
    n_components
        Number of CCA / SVD-A components to retain.
    pca_prereduce
        PCA-reduce each modality to this many dims before estimation.
    """
    y = np.asarray(y).astype(float)
    valid = np.isfinite(y)
    z_a, z_b, y = z_a[valid], z_b[valid], y[valid]

    est = estimate_phase_direct(
        z_a, z_b, y[:, None],
        name_a=mod_a, name_b=mod_b,
        n_components=n_components,
        pca_prereduce=pca_prereduce,
    )

    return PairDiagnostic(
        mod_a=mod_a,
        mod_b=mod_b,
        n_matched=est.n_matched,
        delta_ca=est.delta_ca,
        delta_cp_a_to_b=est.delta_cp_x_to_y,
        delta_cp_b_to_a=est.delta_cp_y_to_x,
        regime=est.regime,
        selected_direction=est.selected_direction,
        n_signal_cca=est.n_signal_cca,
        elbow_strength_cca=est.elbow_strength_cca,
        elbow_strength_cp_a_to_b=est.elbow_strength_cp_x_to_y,
        elbow_strength_cp_b_to_a=est.elbow_strength_cp_y_to_x,
    )


def run_all_diagnostics(
    embeddings: dict[str, np.ndarray],
    labels: np.ndarray,
    modality_names: list[str] | None = None,
    n_components: int = 50,
    pca_prereduce: int | None = 100,
) -> list[PairDiagnostic]:
    """Run diagnostics on all unordered modality pairs."""
    if modality_names is None:
        modality_names = sorted(embeddings.keys())

    results: list[PairDiagnostic] = []
    for i in range(len(modality_names)):
        for j in range(i + 1, len(modality_names)):
            mod_a, mod_b = modality_names[i], modality_names[j]
            if mod_a not in embeddings or mod_b not in embeddings:
                continue
            results.append(run_pair_diagnostic(
                embeddings[mod_a], embeddings[mod_b], labels,
                mod_a, mod_b,
                n_components=n_components,
                pca_prereduce=pca_prereduce,
            ))
    return results


def direction_selections_from_diagnostics(
    diagnostics: list[PairDiagnostic],
) -> dict[frozenset[str], str]:
    """Extract direction selections for Option B from diagnostic results."""
    return {
        frozenset({d.mod_a, d.mod_b}): d.selected_direction
        for d in diagnostics
    }
