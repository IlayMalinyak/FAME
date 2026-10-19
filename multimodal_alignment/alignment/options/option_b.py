"""
Option B: Cross-prediction alignment.

One shared bottleneck per modality → multi-target expansion heads.
Per-pair direction selection via Algorithm 1. Residual heads with
optional modality-specific supervision.

Spec reference: research_plan §4.2 Option B, prompt 02.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from multimodal_alignment.alignment.module import AlignmentConfig, AlignmentModule, AlignmentOutput


class OptionBLoss(nn.Module):
    """Cross-prediction loss for Option B.

    Parameters
    ----------
    alignment_module : AlignmentModule
        The alignment module (needed for expansion heads and direction selections).
    config : AlignmentConfig
        Alignment configuration.
    """

    def __init__(self, alignment_module: AlignmentModule, config: AlignmentConfig):
        super().__init__()
        self.config = config
        # Store as plain object attribute to avoid nn.Module registration
        # (prevents duplicate params when combining with AlignmentModule in optimizer)
        object.__setattr__(self, '_alignment_module', alignment_module)

        # Optional residual supervision (same as Option A)
        self.residual_probes = nn.ModuleDict()
        for mod_name, targets in config.modality_specific_targets.items():
            if targets:
                key = mod_name.replace(".", "_")
                self.residual_probes[key] = nn.Linear(config.d_res, len(targets))

    def forward(
        self,
        alignment_output: AlignmentOutput,
        latents: dict[str, Tensor],
        catalog: Tensor | None = None,
        catalog_labels: list[str] | None = None,
    ) -> dict[str, Tensor]:
        """Compute Option B cross-prediction loss.

        Parameters
        ----------
        alignment_output : AlignmentOutput
        latents : dict[str, Tensor]
            Raw encoder outputs (targets for CP reconstruction).
        catalog : Tensor [B, n_labels], optional
            For residual supervision. NaN for missing.
        catalog_labels : list[str], optional

        Returns
        -------
        Dict with "total", "cp", "residual" loss tensors.
        """
        device = next(iter(alignment_output.shared_tokens.values())).device
        cp_loss = torch.tensor(0.0, device=device)
        n_cp = 0

        present_mods = list(alignment_output.shared_tokens.keys())
        directions = self._alignment_module.direction_selections

        for i, src in enumerate(present_mods):
            for tgt in present_mods:
                if src == tgt:
                    continue

                pair_key = frozenset({src, tgt})

                # If direction selections exist, only use the selected direction
                if directions and pair_key in directions:
                    if directions[pair_key] != src:
                        continue

                src_mask = alignment_output.modality_mask[src]  # [B]
                tgt_mask = alignment_output.modality_mask[tgt]  # [B]
                valid = src_mask & tgt_mask  # both present

                if valid.sum() == 0:
                    continue

                s_src = alignment_output.shared_tokens[src]  # [B, d_shared]
                z_tgt = latents[tgt].detach()                # [B, d_tgt] — target is frozen

                z_hat = self._alignment_module.predict_cross_modal(s_src, src, tgt)  # [B, d_tgt]

                loss = torch.nn.functional.mse_loss(
                    z_hat[valid], z_tgt[valid]
                )
                cp_loss = cp_loss + loss
                n_cp += 1

        cp_loss = cp_loss / max(n_cp, 1)

        # Optional residual supervision
        residual_loss = torch.tensor(0.0, device=device)
        n_res = 0
        if catalog is not None and catalog_labels is not None:
            label_idx = {name: i for i, name in enumerate(catalog_labels)}
            for mod_name in present_mods:
                key = mod_name.replace(".", "_")
                if mod_name not in self.config.modality_specific_targets:
                    continue
                if key not in self.residual_probes:
                    continue
                r = alignment_output.residual_tokens[mod_name]
                m = alignment_output.modality_mask[mod_name]
                targets_list = self.config.modality_specific_targets[mod_name]
                pred = self.residual_probes[key](r)
                for j, target_name in enumerate(targets_list):
                    if target_name not in label_idx:
                        continue
                    target_vals = catalog[:, label_idx[target_name]]
                    valid = m & ~torch.isnan(target_vals)
                    if valid.sum() > 0:
                        loss = torch.nn.functional.mse_loss(
                            pred[valid, j], target_vals[valid]
                        )
                        residual_loss = residual_loss + loss
                        n_res += 1

        residual_loss = residual_loss / max(n_res, 1)

        return {
            "total": cp_loss + 0.5 * residual_loss,
            "cp": cp_loss,
            "residual": residual_loss,
        }
