"""Stage 2: alignment evaluation.

Five checks; only 1, 2, 3, 5 gate progression to Stage 3+:
    Check 1 — logg recovery from each modality's shared token        (pass: R² ≥ 0.85)
    Check 2 — cross-modal token similarity                            (pass: mean cos ≥ 0.7
                                                                        AND var(within) ≤ var(between)/4)
    Check 3 — modality-specific residual preservation                 (pass: mean R² ≥ 0.7)
    Check 4 — phase-diagram regime per pair (post-alignment)          (DIAGNOSTIC, never gates)
    Check 5 — phase-diagram signal/noise separation                   (pass: per-pair ρ̄_top5 ≥ 0.7
                                                                        AND Δ_CA_res ≤ 0.5·Δ_CA_raw
                                                                        AND Δ_CP_res ≤ 0.5·Δ_CP_raw)

Spec: ``specs/prompts/03_alignment_training.md`` §"Stage 2 evaluation"; Check 5
added 2026-05-07 to make the phase-diagram a real gate alongside the
diagnostic-only Check 4.
"""
from multimodal_alignment.evaluation.types import CheckResult

__all__ = ["CheckResult"]
