"""VICReg alignment loss (alignment v2; identical loss math to v1 Option C).

Re-export of :class:`OptionCLoss` under the v2 naming convention. With a
backbone, the invariance/variance/covariance terms are computed on the
``s_i`` produced from h_i (post-transformer); without a backbone they're
computed on the v1 ``s_i`` from raw encoder outputs.

Spec reference: ``specs/prompts/fixes/alignment_v2_shared_backbone.md``.
"""
from multimodal_alignment.alignment.options.option_c import OptionCLoss as VICRegLoss

__all__ = ["VICRegLoss"]
