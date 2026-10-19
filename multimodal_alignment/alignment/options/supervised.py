"""Supervised alignment loss (alignment v2; identical loss math to v1 Option A).

This module exists so v2 configs can use ``option=supervised`` consistently
with the new naming. The loss is unchanged from :class:`OptionALoss`; only
the import path differs. With a backbone, the heads operate on the
post-transformer token h_i instead of the raw encoder output, but the loss
formulation is the same.

Spec reference: ``specs/prompts/fixes/alignment_v2_shared_backbone.md``.
"""
from multimodal_alignment.alignment.options.option_a import OptionALoss as SupervisedLoss

__all__ = ["SupervisedLoss"]
