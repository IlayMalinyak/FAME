"""Shared types for Stage 2 evaluation checks."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


CheckStatus = str  # one of "PASS", "FAIL", "SKIP", "DIAGNOSTIC"


@dataclass
class CheckResult:
    """Structured result of a single Stage 2 check.

    Attributes
    ----------
    name : str
        Human-readable name ("Check 1: logg recovery", ...).
    status : str
        "PASS", "FAIL", "SKIP", or "DIAGNOSTIC". Only PASS/FAIL count toward
        the overall gate; SKIP/DIAGNOSTIC are informational.
    metric : dict
        Headline numeric values used by the report (e.g. ``{"R2": 0.91}``).
    threshold : dict
        The numeric thresholds the check was evaluated against (for the report).
    per_modality : dict
        Per-modality breakdown: ``{modality_name: {"metric": ..., "n": ...,
        "status": "PASS"/"FAIL"/"SKIP"}}``. Empty for cross-modality checks.
    diagnostics : dict
        Anything else worth logging or plotting (arrays, histograms,
        per-pair Δ values). Not part of the pass/fail decision.
    """
    name: str
    status: CheckStatus
    metric: dict[str, float] = field(default_factory=dict)
    threshold: dict[str, float] = field(default_factory=dict)
    per_modality: dict[str, dict[str, Any]] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.status == "PASS"

    @property
    def gates_overall(self) -> bool:
        """Check 4 is diagnostic; the rest gate progression."""
        return self.status in ("PASS", "FAIL")
