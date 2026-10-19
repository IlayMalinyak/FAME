"""Stage 2 alignment-evaluation checks."""
from multimodal_alignment.evaluation.checks.check_logg_recovery import check_logg_recovery
from multimodal_alignment.evaluation.checks.check_concept_recovery import check_concept_recovery
from multimodal_alignment.evaluation.checks.check_cross_modal_similarity import (
    check_cross_modal_similarity,
)
from multimodal_alignment.evaluation.checks.check_residual_preservation import (
    check_residual_preservation,
)
from multimodal_alignment.evaluation.checks.check_phase_diagram import check_phase_diagram
from multimodal_alignment.evaluation.checks.check_phase_separation import (
    check_phase_separation, load_phase_baseline, top_k_cca_correlations,
)
from multimodal_alignment.evaluation.checks.check_residual_vs_features import (
    check_residual_vs_features,
)
from multimodal_alignment.evaluation.checks.check_cross_modal_retrieval import (
    check_cross_modal_retrieval,
)
from multimodal_alignment.evaluation.checks.check_shared_effective_rank import (
    check_shared_effective_rank,
)
from multimodal_alignment.evaluation.checks.check_shared_residual_cca import (
    check_shared_residual_cca,
)

__all__ = [
    "check_logg_recovery",
    "check_concept_recovery",
    "check_cross_modal_similarity",
    "check_residual_preservation",
    "check_phase_diagram",
    "check_phase_separation",
    "load_phase_baseline",
    "top_k_cca_correlations",
    "check_residual_vs_features",
    "check_cross_modal_retrieval",
    "check_shared_effective_rank",
    "check_shared_residual_cca",
]
