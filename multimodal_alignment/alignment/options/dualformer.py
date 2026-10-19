"""DualFormer (CausalFM duality) loss — alternative SSL objective.

Adapted from MultiDESA's CausalFM duality loss (``CausalDualFormerV2._duality_loss``
+ ``_cov_loss`` in ``MultiDESA/nn/causal_models.py``). Like VICReg, this is a
self-supervised alignment objective that consumes ``(s_a, s_b)`` and applies
three terms — but the alignment term is a **scalar duality** rather than full
vector invariance:

    duality:  MSE( <proj_a, s_a>,  <s_b, proj_b> )
    variance: ReLU(1 - std(<proj_a, s_a>)) + ReLU(1 - std(<s_b, proj_b>))
    covariance: off-diagonal Frobenius² penalty on cov(s_a) and cov(s_b)

``proj_i`` is a learnable per-modality linear projection of ``s_i`` (no bias),
held by the loss module. The duality term forces the per-sample dot products
``<proj_i, s_i>`` to agree across modalities — a soft, scalar-level form of
alignment that does not directly identify s_a and s_b vector-wise.

An optional residual supervision term (same as Supervised / JEPA) keeps
``r_i`` from collapsing.

Pair handling: if more than two modalities are present, the duality + cov
terms are averaged over all unordered pairs.

Spec reference: ``specs/prompts/fixes/alignment_v3_dual_stream_latents.md``
(this loss is loss-agnostic to the backbone — works with v1/v2/v2.1/v3).
"""
from __future__ import annotations

from itertools import combinations

import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F

from multimodal_alignment.alignment.module import AlignmentConfig, AlignmentOutput
from multimodal_alignment.alignment.options.pair_weighting import (
    pair_weights_from_counts)


class DualFormerLoss(nn.Module):
    """CausalFM duality loss on the shared tokens ``s_i``.

    Parameters
    ----------
    config : AlignmentConfig
    lambda_duality : float
        Weight on the scalar-duality MSE term (default 1.0).
    lambda_var : float
        Weight on the variance hinge on the duality scalars (default 1.0).
    lambda_cov : float
        Weight on the off-diagonal covariance penalty on ``s_i`` (default 1.0).
    lambda_res : float
        Weight on optional residual-supervision (default 0.5; matches JEPA).
    lambda_var_dim : float
        Weight on a VICReg-style **per-dimension** variance hinge applied to
        ``s_a`` and ``s_b`` themselves (default 0.0 — disabled). Independent of
        ``lambda_var``, which acts on the scalar duality output. Added so the
        loss can resist dimension collapse on the shared tokens directly.
    """

    def __init__(
        self,
        config: AlignmentConfig,
        lambda_duality: float = 1.0,
        lambda_var: float = 1.0,
        lambda_cov: float = 1.0,
        lambda_res: float = 0.5,
        lambda_var_dim: float = 0.0,
    ):
        super().__init__()
        self.config = config
        self.lambda_duality = lambda_duality
        self.lambda_var = lambda_var
        self.lambda_cov = lambda_cov
        self.lambda_res = lambda_res
        self.lambda_var_dim = lambda_var_dim
        self.pair_weighting = getattr(config, "pair_weighting", "none")
        # {frozenset({mod_a, mod_b}): weight} — populated by set_pair_weights().
        # Empty => every pair weight 1.0 => plain unweighted mean over pairs.
        self.pair_weights: dict[frozenset, float] = {}

        # Per-modality projection heads: proj_i = Linear(s_i), no bias.
        self.proj_heads = nn.ModuleDict()
        for mod_name in config.modality_dims:
            key = mod_name.replace(".", "_")
            self.proj_heads[key] = nn.Linear(
                config.d_shared, config.d_shared, bias=False,
            )

        # Optional residual supervision (same pattern as JEPA / Supervised).
        self.modality_targets = config.modality_specific_targets
        self.residual_probes = nn.ModuleDict()
        for mod_name, targets in self.modality_targets.items():
            if targets:
                key = mod_name.replace(".", "_")
                self.residual_probes[key] = nn.Linear(
                    config.d_res, len(targets)
                )

    def set_pair_weights(self, pair_count: dict) -> None:
        """Populate inverse-frequency modality-pair weights from a
        ``{frozenset({mod_a, mod_b}): count}`` table. No-op when
        ``pair_weighting='none'``."""
        self.pair_weights = pair_weights_from_counts(
            self.pair_weighting, pair_count)

    # ------------------------------------------------------------------
    # Core duality + cov terms (mirror CausalFM ``_duality_loss``/``_cov_loss``)
    # ------------------------------------------------------------------

    def _duality_pair(self, s_a: Tensor, s_b: Tensor, key_a: str, key_b: str
                      ) -> tuple[Tensor, Tensor]:
        """Compute (duality_diff_term, var_loss) for one pair (s_a, s_b).

        s_a, s_b: ``(B, d_shared)``. Both inputs are assumed to already be
        masked to rows where both modalities are present.
        """
        proj_a = self.proj_heads[key_a](s_a)
        proj_b = self.proj_heads[key_b](s_b)

        # Per-sample scalar: <proj, s>. Shape (B,).
        left = (proj_a * s_a).sum(dim=1)
        right = (s_b * proj_b).sum(dim=1)
        diff = left - right

        std_l = torch.sqrt(left.var(dim=0, unbiased=False) + 1e-4)
        std_r = torch.sqrt(right.var(dim=0, unbiased=False) + 1e-4)
        var_loss = F.relu(1.0 - std_l) + F.relu(1.0 - std_r)

        diff_term = (diff ** 2).mean()
        return diff_term, var_loss

    @staticmethod
    def _cov_pair(s_a: Tensor, s_b: Tensor) -> Tensor:
        """Off-diagonal covariance penalty on s_a and s_b (per pair)."""
        def _off_diag_cov(x: Tensor) -> Tensor:
            B, D = x.shape
            x = x - x.mean(dim=0, keepdim=True)
            cov = (x.T @ x) / max(B - 1, 1)
            mask = ~torch.eye(D, dtype=torch.bool, device=x.device)
            return (cov[mask] ** 2).sum() / D
        return _off_diag_cov(s_a) + _off_diag_cov(s_b)

    @staticmethod
    def _var_dim_pair(s_a: Tensor, s_b: Tensor) -> Tensor:
        """VICReg-style per-dimension variance hinge applied to s_a and s_b.

        For each modality, computes ``mean_d ReLU(1 - std_b(s[:, d]))`` —
        penalizes any dimension whose batch standard deviation drops below 1.
        Sum across the two modalities.
        """
        def _hinge(x: Tensor) -> Tensor:
            std = torch.sqrt(x.var(dim=0, unbiased=False) + 1e-4)  # (D,)
            return F.relu(1.0 - std).mean()
        return _hinge(s_a) + _hinge(s_b)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        alignment_output: AlignmentOutput,
        catalog: Tensor | None = None,
        catalog_labels: list[str] | None = None,
        **_unused,
    ) -> dict[str, Tensor]:
        """Compute total loss.

        Returns dict with keys
        ``{total, duality, variance, covariance, residual, variance_dim}``
        plus a per-``(modality, target)`` residual breakdown under keys
        ``residual/<mod>/<target>`` (diagnostic only — NOT part of ``total``;
        ``residual`` already aggregates them). The breakdown keys are stable
        across the run: every configured ``(mod, target)`` whose target is in
        ``catalog_labels`` is emitted every call (0.0 when that modality is
        absent from the batch), so CSV / accumulation shapes don't drift.
        ``variance_dim`` is always present (zero unless ``lambda_var_dim > 0``)
        so the dict shape is stable for downstream consumers; existing keys
        and their semantics are unchanged.
        """
        s_dict = alignment_output.shared_tokens
        m_dict = alignment_output.modality_mask
        r_dict = alignment_output.residual_tokens
        device = next(iter(s_dict.values())).device

        present_mods = list(s_dict.keys())

        duality_loss = torch.tensor(0.0, device=device)
        var_loss = torch.tensor(0.0, device=device)
        cov_loss = torch.tensor(0.0, device=device)
        var_dim_loss = torch.tensor(0.0, device=device)
        n_pairs = 0
        weight_sum = 0.0

        # Each pair weighted by its inverse modality-pair frequency
        # (self.pair_weights) so abundant pairs don't dominate; the terms below
        # are the weighted mean. Empty pair_weights => all weights 1.0 =>
        # plain unweighted mean (original behavior).
        for a, b in combinations(present_mods, 2):
            valid = m_dict[a] & m_dict[b]
            if valid.sum() < 2:  # need ≥ 2 samples for variance
                continue
            s_a = s_dict[a][valid]
            s_b = s_dict[b][valid]
            key_a = a.replace(".", "_")
            key_b = b.replace(".", "_")

            w = self.pair_weights.get(frozenset((a, b)), 1.0)
            diff_term, vterm = self._duality_pair(s_a, s_b, key_a, key_b)
            duality_loss = duality_loss + w * diff_term
            var_loss = var_loss + w * vterm
            cov_loss = cov_loss + w * self._cov_pair(s_a, s_b)
            if self.lambda_var_dim > 0:
                var_dim_loss = var_dim_loss + w * self._var_dim_pair(s_a, s_b)
            weight_sum += w
            n_pairs += 1

        if n_pairs > 0:
            duality_loss = duality_loss / weight_sum
            var_loss = var_loss / weight_sum
            cov_loss = cov_loss / weight_sum
            if self.lambda_var_dim > 0:
                var_dim_loss = var_dim_loss / weight_sum

        # Optional residual supervision (label regression on r_i).
        # `residual_terms` carries a per-(modality, target) breakdown for
        # logging — diagnostic only, detached, never folded into `total`.
        residual_loss = torch.tensor(0.0, device=device)
        residual_terms: dict[str, Tensor] = {}
        n_res = 0
        if catalog is not None and catalog_labels is not None:
            label_idx = {name: i for i, name in enumerate(catalog_labels)}
            # Pre-seed every computable (mod, target) key to 0.0 so the dict
            # shape is identical across batches even when a modality is fully
            # absent from this batch (stable CSV columns / val accumulation).
            for mod_name, targets_list in self.modality_targets.items():
                if mod_name.replace(".", "_") not in self.residual_probes:
                    continue
                for target_name in targets_list:
                    if target_name in label_idx:
                        residual_terms[f"residual/{mod_name}/{target_name}"] = (
                            torch.tensor(0.0, device=device)
                        )
            for mod_name in present_mods:
                key = mod_name.replace(".", "_")
                if mod_name not in self.modality_targets:
                    continue
                if key not in self.residual_probes:
                    continue
                r = r_dict[mod_name]
                m = m_dict[mod_name]
                targets_list = self.modality_targets[mod_name]
                pred = self.residual_probes[key](r)
                for j, target_name in enumerate(targets_list):
                    if target_name not in label_idx:
                        continue
                    tvals = catalog[:, label_idx[target_name]]
                    valid = m & ~torch.isnan(tvals)
                    if valid.sum() > 0:
                        loss = F.mse_loss(pred[valid, j], tvals[valid])
                        residual_loss = residual_loss + loss
                        residual_terms[f"residual/{mod_name}/{target_name}"] = (
                            loss.detach()
                        )
                        n_res += 1
        residual_loss = residual_loss / max(n_res, 1)

        total = (
            self.lambda_duality * duality_loss
            + self.lambda_var * var_loss
            + self.lambda_cov * cov_loss
            + self.lambda_var_dim * var_dim_loss
            + self.lambda_res * residual_loss
        )
        return {
            "total": total,
            "duality": duality_loss,
            "variance": var_loss,
            "covariance": cov_loss,
            "residual": residual_loss,
            "variance_dim": var_dim_loss,
            **residual_terms,
        }
