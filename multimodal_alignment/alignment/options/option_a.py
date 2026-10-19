"""
Option A: Physics-anchored alignment.

Shared heads regress logg (bilateral anchor). Residual heads predict
modality-specific labels. No cross-modal loss beyond shared targets.

Spec reference: research_plan §4.2 Option A.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from multimodal_alignment.alignment.module import AlignmentConfig, AlignmentOutput


class OptionALoss(nn.Module):
    """Physics-anchored loss for Option A.

    Parameters
    ----------
    config : AlignmentConfig
        Alignment configuration with shared_targets and modality_specific_targets.
    """

    def __init__(self, config: AlignmentConfig):
        super().__init__()
        self.config = config
        self.shared_targets = config.shared_targets
        self.modality_targets = config.modality_specific_targets

        # Per-modality shared linear probes: shared_token → shared target predictions
        self.shared_probes = nn.ModuleDict()
        for mod_name in config.modality_dims:
            key = mod_name.replace(".", "_")
            self.shared_probes[key] = nn.Linear(
                config.d_shared, len(self.shared_targets)
            )

        # Per-modality residual linear probes: residual_token → modality-specific predictions
        self.residual_probes = nn.ModuleDict()
        for mod_name, targets in self.modality_targets.items():
            if targets:
                key = mod_name.replace(".", "_")
                self.residual_probes[key] = nn.Linear(config.d_res, len(targets))

    def forward(
        self,
        alignment_output: AlignmentOutput,
        catalog: Tensor,
        catalog_labels: list[str],
    ) -> dict[str, Tensor]:
        """Compute Option A loss.

        Parameters
        ----------
        alignment_output : AlignmentOutput
        catalog : Tensor [B, n_labels] with NaN for missing
        catalog_labels : list[str] label names matching catalog columns

        Returns
        -------
        Dict with "total", "shared", "residual" loss tensors.
        """
        label_idx = {name: i for i, name in enumerate(catalog_labels)}
        total_shared = torch.tensor(0.0, device=catalog.device)
        total_residual = torch.tensor(0.0, device=catalog.device)
        n_shared = 0
        n_residual = 0

        for mod_name in alignment_output.shared_tokens:
            key = mod_name.replace(".", "_")
            s = alignment_output.shared_tokens[mod_name]      # [B, d_shared]
            m = alignment_output.modality_mask[mod_name]       # [B]

            # Shared loss: predict shared targets from shared token
            if key in self.shared_probes:
                pred = self.shared_probes[key](s)  # [B, n_shared_targets]
                for j, target_name in enumerate(self.shared_targets):
                    if target_name not in label_idx:
                        continue
                    target_vals = catalog[:, label_idx[target_name]]  # [B]
                    valid = m & ~torch.isnan(target_vals)
                    if valid.sum() > 0:
                        loss = torch.nn.functional.mse_loss(
                            pred[valid, j], target_vals[valid]
                        )
                        total_shared = total_shared + loss
                        n_shared += 1

            # Residual loss: predict modality-specific targets from residual token
            if mod_name in self.modality_targets and key in self.residual_probes:
                r = alignment_output.residual_tokens[mod_name]  # [B, d_res]
                targets_list = self.modality_targets[mod_name]
                pred_res = self.residual_probes[key](r)  # [B, n_mod_targets]
                for j, target_name in enumerate(targets_list):
                    if target_name not in label_idx:
                        continue
                    target_vals = catalog[:, label_idx[target_name]]
                    valid = m & ~torch.isnan(target_vals)
                    if valid.sum() > 0:
                        loss = torch.nn.functional.mse_loss(
                            pred_res[valid, j], target_vals[valid]
                        )
                        total_residual = total_residual + loss
                        n_residual += 1

        shared_loss = total_shared / max(n_shared, 1)
        residual_loss = total_residual / max(n_residual, 1)

        return {
            "total": shared_loss + residual_loss,
            "shared": shared_loss,
            "residual": residual_loss,
        }
