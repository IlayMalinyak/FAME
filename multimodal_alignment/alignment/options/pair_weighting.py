"""Inverse-frequency modality-pair weighting — shared by the VICReg, DualFormer
and JEPA losses.

All three objectives sum a loss term over present modality pairs. Modality-pair
overlaps in the aligned set span ~90x (gaia/tess/lamost-heavy), so an unweighted
sum lets the abundant pairs dominate the gradient and starves the rare
cross-survey pairs. Weighting each pair term by the inverse of its global
frequency rebalances per-pair gradient.
"""
from __future__ import annotations


def pair_weights_from_counts(scheme: str, pair_count: dict) -> dict:
    """Map a ``{frozenset({mod_a, mod_b}): count}`` table to per-pair weights.

    Parameters
    ----------
    scheme : str
        ``'none'`` -> ``{}`` (uniform), ``'inverse'`` -> ``1/freq``,
        ``'inverse_sqrt'`` -> ``1/sqrt(freq)`` (gentler).
    pair_count : dict
        Modality-pair frequency table, e.g.
        ``ModalityPairBalancedSampler.pair_count``.

    Returns
    -------
    dict
        ``{frozenset: weight}``. Weights are *relative* — every loss divides by
        the sum of present-pair weights, so absolute scale is irrelevant. An
        empty dict means uniform weighting (every pair weight 1.0).
    """
    if scheme == "none" or not pair_count:
        return {}
    if scheme == "inverse":
        return {p: 1.0 / max(int(c), 1) for p, c in pair_count.items()}
    if scheme == "inverse_sqrt":
        return {p: 1.0 / max(int(c), 1) ** 0.5 for p, c in pair_count.items()}
    raise ValueError(f"unknown pair_weighting scheme: {scheme!r}")
