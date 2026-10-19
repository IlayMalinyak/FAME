from __future__ import annotations
import math
import os
import sys
from typing import Optional, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _maybe_append_chronos_path() -> None:
    """Ensure the cloned Chronos source tree is available on sys.path."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    chronos_src = os.path.join(repo_root, "chronos-forecasting", "src")
    if chronos_src not in sys.path:
        sys.path.append(chronos_src)


_maybe_append_chronos_path()

try:
    from chronos.chronos2.config import Chronos2CoreConfig  # noqa: E402
    from chronos.chronos2.model import Chronos2Model  # noqa: E402
    CHRONOS_AVAILABLE = True
except ImportError:
    print("Warning: Chronos modules not available. Chronos-related functionality will be disabled.")
    CHRONOS_AVAILABLE = False
    # Create dummy classes to avoid import errors
    class Chronos2CoreConfig:
        pass
    class Chronos2Model:
        pass


class Chronos2LightCurveEncoder(nn.Module):
    """Thin wrapper around Chronos-2 that exposes a pooled embedding for 1-D flux input."""

    def __init__(self, args):
        super().__init__()
        if not CHRONOS_AVAILABLE:
            raise ImportError("Chronos modules are not available. Please install required dependencies.")
        core_cfg_dict = getattr(args, "core", {})
        chronos_cfg_dict = getattr(args, "chronos", {})

        if not chronos_cfg_dict:
            raise ValueError("Chronos configuration missing under args.chronos")

        core_config = Chronos2CoreConfig(**core_cfg_dict)
        core_config.chronos_config = chronos_cfg_dict

        self.model = Chronos2Model(core_config)
        self.pooling = getattr(args, "pooling", "reg")
        print("pooling: ", self.pooling)
        self.freeze_encoder = getattr(args, "freeze_encoder", False)
        self.output_dim = core_config.d_model

        checkpoint_path = getattr(args, "checkpoint_path", "")
        if checkpoint_path:
            state_dict = torch.load(checkpoint_path, map_location="cpu")
            missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
            if missing or unexpected:
                print(f"Chronos checkpoint load - missing keys: {len(missing)}, unexpected keys: {len(unexpected)}")

        if self.freeze_encoder:
            self.model.requires_grad_(False)

    def _encode_sequences(
        self,
        sequences: torch.Tensor,
        masks: Optional[torch.Tensor],
        star_ids: Optional[torch.Tensor],
        modality_labels: list[str] | None,
        star_ids_unique: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if not torch.is_tensor(sequences):
            raise TypeError(f"Expected tensor for sequences, got {type(sequences)}")

        finite_mask = torch.isfinite(sequences)
        if masks is None:
            context_mask = finite_mask.to(sequences.dtype)
        else:
            context_mask = masks.to(sequences.dtype) * finite_mask.to(sequences.dtype)

        if not finite_mask.all():
            num_bad = int((~finite_mask).sum().item())
            # print(f"[ChronosEncoder] Detected {num_bad} non-finite values in sequences; replacing with zeros.")
            sequences = sequences.clone()
            sequences[~finite_mask] = 0.0

        patched_context, attention_mask, _ = self.model._prepare_patched_context(
            context=sequences, context_mask=context_mask
        )
        input_embeds = self.model.input_patch_embedding(patched_context)

        if self.model.chronos_config.use_reg_token:
            batch_size = sequences.size(0)
            reg_input_ids = torch.full(
                (batch_size, 1), self.model.config.reg_token_id, device=sequences.device, dtype=torch.long
            )
            reg_embeds = self.model.shared(reg_input_ids)
            input_embeds = torch.cat([input_embeds, reg_embeds], dim=-2)
            attention_mask = torch.cat(
                [attention_mask.to(self.model.dtype), torch.ones_like(reg_input_ids, dtype=self.model.dtype)], dim=-1
            )
        else:
            attention_mask = attention_mask.to(self.model.dtype)

        if star_ids is not None:
            group_ids = star_ids.to(sequences.device, dtype=torch.long)
        else:
            group_ids = torch.arange(sequences.size(0), device=sequences.device, dtype=torch.long)

        encoder_outputs = self.model.encoder(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            group_ids=group_ids,
            output_attentions=False,
        )

        hidden_states = encoder_outputs.last_hidden_state

        if self.model.chronos_config.use_reg_token and self.pooling == "reg":
            seq_embeddings = hidden_states[:, -1]
        elif self.pooling == "mean":
            seq_embeddings = hidden_states.mean(dim=1)
        elif self.pooling == 'none':
            seq_embeddings = hidden_states
        else:
            seq_embeddings = hidden_states[:, -1]

        if modality_labels:
            flux_entries = []
            for idx, (sid, label) in enumerate(zip(group_ids.tolist(), modality_labels)):
                if label == 'flux':
                    flux_entries.append((sid, idx))
            if star_ids_unique is None:
                star_ids_unique = torch.tensor(
                    [sid for sid, _ in flux_entries],
                    device=sequences.device,
                    dtype=torch.long,
                )
            ordered_indices = []
            lookup = {sid: idx for sid, idx in flux_entries}
            for sid in star_ids_unique.tolist():
                if sid in lookup:
                    ordered_indices.append(lookup[sid])
            if ordered_indices:
                return seq_embeddings[ordered_indices]

        return seq_embeddings

    def forward(self, x: torch.Tensor | dict, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: Tensor shaped (batch, channels, seq_len) or (batch, seq_len).
            mask: Optional tensor matching the flux sequence shape, where 1 indicates observed samples.

        Returns:
            torch.Tensor: Pooled Chronos representation of shape (batch, d_model).
        """
        if isinstance(x, dict):
            sequences = x['sequences']
            masks = x.get('masks')
            star_ids = x.get('star_ids')
            modality_labels = x.get('modality_labels')
            star_ids_unique = x.get('star_ids_unique')
            return self._encode_sequences(sequences, masks, star_ids, modality_labels, star_ids_unique)

        if x.dim() == 3:
            flux = x[:, 0]
        elif x.dim() == 2:
            flux = x
        else:
            raise ValueError(f"Unexpected input shape for Chronos encoder: {x.shape}")

        finite_mask = torch.isfinite(flux)
        if not finite_mask.all():
            num_bad = int((~finite_mask).sum().item())
            # print(f"[ChronosEncoder] Detected {num_bad} non-finite values in flux tensor; replacing with zeros.")
            flux = flux.clone()
            flux[~finite_mask] = 0.0

        if mask is not None:
            if mask.dim() == 3:
                context_mask = mask[:, 0]
            elif mask.dim() == 2:
                context_mask = mask
            else:
                raise ValueError(f"Unexpected mask shape for Chronos encoder: {mask.shape}")
            context_mask = context_mask * finite_mask.to(context_mask.dtype)
        else:
            context_mask = finite_mask.to(flux.dtype)

        patched_context, attention_mask, _ = self.model._prepare_patched_context(
            context=flux, context_mask=context_mask
        )
        input_embeds = self.model.input_patch_embedding(patched_context)

        if self.model.chronos_config.use_reg_token:
            batch_size = flux.size(0)
            reg_input_ids = torch.full(
                (batch_size, 1), self.model.config.reg_token_id, device=flux.device, dtype=torch.long
            )
            reg_embeds = self.model.shared(reg_input_ids)
            input_embeds = torch.cat([input_embeds, reg_embeds], dim=-2)
            attention_mask = torch.cat(
                [attention_mask.to(self.model.dtype), torch.ones_like(reg_input_ids, dtype=self.model.dtype)], dim=-1
            )
        else:
            attention_mask = attention_mask.to(self.model.dtype)

        group_ids = torch.arange(flux.size(0), device=flux.device, dtype=torch.long)
        encoder_outputs = self.model.encoder(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            group_ids=group_ids,
            output_attentions=False,
        )

        hidden_states = encoder_outputs.last_hidden_state

        # print("befor pooling: ", hidden_states.shape)

        if self.model.chronos_config.use_reg_token and self.pooling == "reg":
            pooled = hidden_states[:, -1]
        elif self.pooling == "mean":
            pooled = hidden_states.mean(dim=1)
        elif self.pooling == 'none':
            pooled = hidden_states
        else:
            pooled = hidden_states[:, -1]

        return pooled


class ChronosSimSiam(nn.Module):
    """SimSiam wrapper that uses Chronos encoder as the backbone."""

    def __init__(self, encoder: Chronos2LightCurveEncoder):
        super().__init__()
        from nn.simsiam import SimSiam  # Lazy import to avoid circular dependency

        self.encoder = encoder
        self.simsiam = SimSiam(self.encoder)
        self.output_dim = self.simsiam.output_dim

    def forward(self, x1, x2, meta=None):
        return self.simsiam(x1, x2)


class ChronosForecastModel(nn.Module):
    """Chronos forecasting head that returns quantile predictions and loss."""

    def __init__(self, args):
        super().__init__()
        core_cfg_dict = getattr(args, "core", {})
        chronos_cfg_dict = getattr(args, "chronos", {})

        if not chronos_cfg_dict:
            raise ValueError("Chronos configuration missing under args.chronos")

        core_config = Chronos2CoreConfig(**core_cfg_dict)
        core_config.chronos_config = chronos_cfg_dict

        self.model = Chronos2Model(core_config)

        checkpoint_path = getattr(args, "checkpoint_path", "")
        if checkpoint_path:
            state_dict = torch.load(checkpoint_path, map_location="cpu")
            missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
            if missing or unexpected:
                print(f"Chronos checkpoint load - missing keys: {len(missing)}, unexpected keys: {len(unexpected)}")

        if getattr(args, "load_checkpoint", False) and not checkpoint_path:
            raise ValueError("load_checkpoint=True but checkpoint_path is empty for ChronosForecastModel")

        self.max_output_patches = self.model.chronos_config.max_output_patches
        self.output_patch_size = self.model.chronos_config.output_patch_size
        self.quantiles = self.model.quantiles

    def forward(self, batch: dict) -> dict:
        context = batch['context']
        context_mask = batch.get('context_mask')
        target = batch.get('target')
        target_mask = batch.get('target_mask')

        if target is not None:
            forecast_length = target.shape[-1]
            num_output_patches = math.ceil(forecast_length / self.output_patch_size)
        else:
            num_output_patches = self.max_output_patches

        num_output_patches = max(1, min(num_output_patches, self.max_output_patches))

        outputs = self.model(
            context=context,
            context_mask=context_mask,
            num_output_patches=num_output_patches,
            future_target=target,
            future_target_mask=target_mask,
        )

        return {
            'loss': outputs.loss,
            'quantile_preds': outputs.quantile_preds,
            'raw': outputs,
        }


class DualViewLightCurveModel(nn.Module):
    """
    DualFormer-based model for light curve dual-view learning.
    
    This model uses cross-attention between two views of the same light curve
    (instead of contrastive learning) via DualFormer architecture.
    """
    def __init__(self, backbone, model_args):
        super().__init__()
        from nn.DualFormer.dual_attention import DualFormer  # Import here to avoid circular imports
        
        self.backbone = backbone
        self.model_args = model_args
        
        # Get backbone output dimension
        if hasattr(backbone, 'output_dim'):
            backbone_dim = backbone.output_dim
        else:
            backbone_dim = getattr(model_args, 'backbone_dim', 512)
        self.prediction_dim = getattr(
            model_args,
            "output_dim",
            len(getattr(model_args, "prediction_labels", ["Prot"])),
        )
        self.num_quantiles = getattr(model_args, "num_quantiles", 1)
        self.predict_both_views = getattr(model_args, "predict_both_views", True)
        
        # Meta dim determines latent_dim, which DualFormer.projection_heads /
        # prediction_heads must include — the concat happens inside dual_former.forward.
        self.use_meta = getattr(model_args, 'use_meta', False)
        meta_dim = len(getattr(model_args, 'meta_labels', [])) if self.use_meta else 0
        if self.use_meta and meta_dim == 0:
            self.use_meta = False
        latent_dim = (backbone_dim // 4) if self.use_meta else 0

        # DualFormer configuration
        dual_former_args = {
            'input_dim': backbone_dim,
            'embed_dim': getattr(model_args, 'embed_dim', 512),
            'output_dim': self.prediction_dim,
            'num_layers': getattr(model_args, 'num_layers', 4),
            'num_heads': getattr(model_args, 'num_heads', 8),
            'ffn_dim': getattr(model_args, 'ffn_dim', 2048),
            'dropout': getattr(model_args, 'dropout', 0.1),
            'attention_dropout': getattr(model_args, 'attention_dropout', 0.1),
            'activation': getattr(model_args, 'activation', 'gelu'),
            'bidirectional': True,
            'norm_first': True,
            'use_positional_encoding': getattr(model_args, 'use_positional_encoding', True),
            'max_seq_len': 5000,
            'pooling': getattr(model_args, 'pooling', 'mean'),
            'use_cls_token': False,
            'use_prediction_head': False,
            'latent_dim': latent_dim,
            'attention_type': getattr(model_args, 'attention_type', 'cross'),
            'num_modalities': 2,  # Two projection heads for asymmetric learning (better performance)
        }

        self.dual_former = DualFormer(**dual_former_args)

        if self.use_meta:
            self.meta_proj = nn.Linear(meta_dim, latent_dim)

        # Classification head if needed
        if hasattr(model_args, 'num_cls') and model_args.num_cls > 0:
            self.cls_head = nn.Linear(dual_former_args['embed_dim'] + latent_dim, model_args.num_cls)
        else:
            self.cls_head = None

        # emb/proj outputs have width embed_dim + latent_dim (DualFormer concats
        # latent_variables onto the pooled embedding before projection_heads).
        self.output_dim = dual_former_args['embed_dim'] + latent_dim
        self.prediction_head1 = self._make_prediction_head()
        self.prediction_head2 = self._make_prediction_head()
        self.shared_prediction_head = self._make_prediction_head()

    def _make_prediction_head(self):
        hidden = max(self.output_dim // 2, 32)
        return nn.Sequential(
            nn.LayerNorm(self.output_dim),
            nn.Linear(self.output_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, self.prediction_dim * self.num_quantiles),
        )

    def set_prediction_mode(self, predict_both_views: bool):
        self.predict_both_views = bool(predict_both_views)
        
    def forward(self, x1, x2, meta=None, return_features=False, time1=None, time2=None):
        """
        Forward pass through dual-view light curve model.
        
        Args:
            x1: First view of light curve [batch_size, channels, seq_len]
            x2: Second view of light curve [batch_size, channels, seq_len]  
            meta: Optional metadata [batch_size, meta_dim]
            return_features: Whether to return intermediate features
            time1: Optional time array for view 1 [batch_size, seq_len]
            time2: Optional time array for view 2 [batch_size, seq_len]
        """
        # [REMOVED] Redundant channel duplication that caused backbone mismatch
            
        # Extract features from both views using shared backbone
        # [NEW] Pass time if available. Check if backbone accepts kwargs or just handle standard call
        try:
            feat1 = self.backbone(x1, time=time1)
        except TypeError:
            feat1 = self.backbone(x1)
            
        try:
            feat2 = self.backbone(x2, time=time2)
        except TypeError:
            feat2 = self.backbone(x2)
        
        # Handle tuple outputs from backbone
        if isinstance(feat1, tuple):
            feat1 = feat1[0]
        if isinstance(feat2, tuple):
            feat2 = feat2[0]
            
        # Prepare features for DualFormer (needs sequence dimension)
        if feat1.dim() == 2:
            feat1 = feat1.unsqueeze(1)  # [batch, 1, embed_dim]
        if feat2.dim() == 2:
            feat2 = feat2.unsqueeze(1)  # [batch, 1, embed_dim]
            
        # Optional metadata integration
        latent_variables = None
        if self.use_meta and meta is not None:
            meta_features = self.meta_proj(meta)
            latent_variables = meta_features
            
        # DualFormer forward pass
        # Using mod_idx1=0, mod_idx2=1 (different projections) - experimentally better than shared
        dual_output = self.dual_former(
            x1=feat1,
            x2=feat2,
            latent_variables=latent_variables,
            output_attentions=False,
            output_hidden_states=False,
            mod_idx1=0,
            mod_idx2=1
        )
        
        # Extract outputs
        emb1 = dual_output['emb1']  # View 1 embedding
        emb2 = dual_output['emb2']  # View 2 embedding
        proj1 = dual_output['proj1']  # View 1 projection
        proj2 = dual_output['proj2']  # View 2 projection
        
        result = {
            'proj1': proj1,
            'proj2': proj2,
            'emb1': emb1,
            'emb2': emb2,
        }
        
        def flatten_emb(tensor):
            return tensor.mean(dim=1) if tensor.dim() > 2 else tensor

        # Use embeddings for predictions (standard SSL practice)
        emb1_flat = flatten_emb(emb1)
        emb2_flat = flatten_emb(emb2)

        if self.predict_both_views:
            pred1 = self.prediction_head1(emb1_flat).view(
                emb1_flat.size(0),
                self.prediction_dim,
                self.num_quantiles,
            )
            pred2 = self.prediction_head2(emb2_flat).view(
                emb2_flat.size(0),
                self.prediction_dim,
                self.num_quantiles,
            )
            result['pred1'] = pred1
            result['pred2'] = pred2
            result['regression'] = 0.5 * (pred1 + pred2)
        else:
            combined = 0.5 * (emb1_flat + emb2_flat)
            pred = self.shared_prediction_head(combined).view(
                combined.size(0),
                self.prediction_dim,
                self.num_quantiles,
            )
            result['pred1'] = pred
            result['regression'] = pred
            
        # Add classification predictions if classifier exists
        if self.cls_head is not None:
            cls_pred1 = self.cls_head(emb1)
            cls_pred2 = self.cls_head(emb2)
            result['cls_pred1'] = cls_pred1
            result['cls_pred2'] = cls_pred2
            
        if return_features:
            result['features1'] = feat1
            result['features2'] = feat2
            
        return result
        
        
class DualFormerSimSiam(nn.Module):
    """
    Wrapper that makes DualViewLightCurveModel compatible with existing SimSiam interface.
    This allows easy substitution in the scaling experiments.
    """
    def __init__(self, backbone, model_args):
        super().__init__()
        self.model = DualViewLightCurveModel(backbone, model_args)
        self.output_dim = self.model.output_dim

    @property
    def backbone(self):
        return self.model.backbone
        
    def forward(self, x1, x2, meta=None, time1=None, time2=None):
        """
        Forward pass compatible with SimSiam interface.
        
        Args:
            x1: First view of light curve
            x2: Second view of light curve
            meta: Optional metadata
            time1: Optional time array for view 1
            time2: Optional time array for view 2
        Returns:
            Dictionary with projections and predictions
        """
        return self.model(x1, x2, meta=meta, time1=time1, time2=time2)

    def set_prediction_mode(self, predict_both_views: bool):
        if hasattr(self.model, 'set_prediction_mode'):
            self.model.set_prediction_mode(predict_both_views)


class AutoregressiveViTLC(nn.Module):
    """
    Autoregressive Vision Transformer for Light Curves.
    
    This model treats light curves as sequences of patches and uses autoregressive 
    prediction as the self-supervised task - predicting the next patch given the previous ones.
    The final latent representation is used for regression tasks.
    """
    def __init__(self, args, transformer_args):
        super().__init__()
        
        # Extract key parameters
        self.seq_len = args.seq_len if hasattr(args, 'seq_len') else 1024
        self.patch_size = args.patch_size if hasattr(args, 'patch_size') else 16
        self.in_channels = args.in_channels
        self.dim = transformer_args.encoder_dim
        self.depth = args.num_layers
        self.heads = transformer_args.num_heads
        self.num_patches = self.seq_len // self.patch_size
        self.output_dim = args.output_dim
        self.num_quantiles = args.num_quantiles
        self.dropout_p = transformer_args.dropout_p
        
        # Meta data support
        self.meta_dim = getattr(args, 'meta_dim', 0)
        
        # Activation
        if args.activation == 'silu':
            self.activation = nn.SiLU()
        elif args.activation == 'sine':
            from nn.models import Sine
            self.activation = Sine(w0=args.sine_w0)
        else:
            self.activation = nn.ReLU()
        
        # Patch embedding layer
        self.patch_embed = nn.Conv1d(
            self.in_channels, 
            self.dim, 
            kernel_size=self.patch_size, 
            stride=self.patch_size
        )
        
        # Positional embeddings
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches + 1, self.dim) * 0.02)
        
        # CLS token for final representation
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.dim))
        
        # Meta encoder - assume scalars so input dim is 1 and meta_dim is number of meta variables
        if self.meta_dim > 0:
            self.meta_encoder = nn.Sequential(
                nn.Linear(1, self.dim // 2),
                nn.LayerNorm(self.dim // 2),
                self.activation,
                nn.Linear(self.dim // 2, self.dim),
            )
        
        # Transformer encoder layers with causal attention for autoregressive prediction
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.dim,
            nhead=self.heads,
            dim_feedforward=self.dim * 4,
            dropout=self.dropout_p,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=self.depth)
        
        # Autoregressive prediction head - predicts next patch
        self.ar_predictor = nn.Sequential(
            nn.LayerNorm(self.dim),
            nn.Linear(self.dim, self.dim * 2),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(self.dim * 2, self.patch_size * self.in_channels)
        )
        
        # Regression head - uses CLS token for final prediction
        self.regressor = nn.Sequential(
            nn.LayerNorm(self.dim),
            nn.Linear(self.dim, self.dim // 2),
            nn.BatchNorm1d(self.dim // 2),
            self.activation,
            nn.Dropout(self.dropout_p),
            nn.Linear(self.dim // 2, self.output_dim * self.num_quantiles)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize model weights"""
        # Initialize positional embeddings
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        
        # Initialize patch embedding
        nn.init.xavier_uniform_(self.patch_embed.weight)
        if self.patch_embed.bias is not None:
            nn.init.constant_(self.patch_embed.bias, 0)
    
    def create_causal_mask(self, seq_len):
        """Create causal mask for autoregressive prediction"""
        mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
        return mask
    
    def forward(self, x, meta=None, return_ar_loss=True):
        """
        Forward pass with autoregressive prediction and regression.
        
        Args:
            x: Input light curve [B, C, L] or [B, L]
            meta: Optional metadata [B, meta_dim]
            return_ar_loss: Whether to compute autoregressive loss
            
        Returns:
            Dictionary containing:
                - regression: Regression predictions [B, output_dim * num_quantiles]
                - ar_predictions: Autoregressive predictions [B, num_patches-1, patch_size * in_channels]
                - ar_targets: Autoregressive targets [B, num_patches-1, patch_size * in_channels]
                - cls_embedding: CLS token embedding [B, dim]
        """
        B = x.shape[0]
        
        # Handle input shape
        if len(x.shape) == 2:
            x = x.unsqueeze(1)  # [B, L] -> [B, 1, L]
        elif len(x.shape) == 3 and x.shape[-1] == 1:
            x = x.transpose(-1, -2)  # [B, L, 1] -> [B, 1, L]
        
        # Store original patches for autoregressive targets
        original_patches = x.unfold(2, self.patch_size, self.patch_size)  # [B, C, num_patches, patch_size]
        original_patches = original_patches.transpose(1, 2).contiguous()  # [B, num_patches, C, patch_size]
        original_patches = original_patches.view(B, self.num_patches, -1)  # [B, num_patches, C * patch_size]
        
        # Patchify: [B, C, L] -> [B, num_patches, dim]
        x_patches = self.patch_embed(x.float())  # [B, dim, num_patches]
        x_patches = x_patches.transpose(1, 2)  # [B, num_patches, dim]
        
        # Handle metadata
        if meta is not None and self.meta_dim > 0:
            assert meta.shape[1] == self.meta_dim, 'inconsistent meta shape'
            meta_embed = self.meta_encoder(meta.unsqueeze(-1))  # [B, meta_dim, dim]
            x_patches = torch.cat([meta_embed, x_patches], dim=1)  # [B, num_patches + meta_dim, dim]
            total_patches = self.num_patches + self.meta_dim
        else:
            total_patches = self.num_patches
        
        # Add CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)  # [B, 1, dim]
        x = torch.cat([cls_tokens, x_patches], dim=1)  # [B, total_patches + 1, dim]
        
        # Add positional embeddings (need to handle variable sequence length due to meta)
        pos_embed = self.pos_embed
        if x.shape[1] != pos_embed.shape[1]:
            # Interpolate positional embeddings if needed
            pos_embed = F.interpolate(
                pos_embed.transpose(1, 2),
                size=x.shape[1],
                mode='linear',
                align_corners=False
            ).transpose(1, 2)
        x = x + pos_embed
        
        # Create causal mask for autoregressive learning (only for patch positions, not CLS)
        seq_len = x.shape[1]
        causal_mask = self.create_causal_mask(seq_len).to(x.device)
        
        # Transformer encoding
        x_enc = self.transformer(x, mask=causal_mask)
        
        # Split CLS token and patch representations
        cls_output = x_enc[:, 0]  # [B, dim]
        
        if meta is not None and self.meta_dim > 0:
            patch_output = x_enc[:, 1 + self.meta_dim:]  # Skip CLS and meta tokens
        else:
            patch_output = x_enc[:, 1:]  # Skip CLS token only
        
        # Regression from CLS token
        regression_output = self.regressor(cls_output)
        # Reshape for CQR loss: [B, output_dim * num_quantiles] -> [B, output_dim, num_quantiles]
        regression_output = regression_output.view(B, self.output_dim, self.num_quantiles)
        
        result = {
            'regression': regression_output,
            'cls_embedding': cls_output,
        }
        
        if return_ar_loss and patch_output.shape[1] > 1:
            # Autoregressive prediction: predict next patch from current patch
            # Use all patches except the last one as input
            ar_input = patch_output[:, :-1]  # [B, num_patches-1, dim]
            ar_predictions = self.ar_predictor(ar_input)  # [B, num_patches-1, patch_size * in_channels]
            
            # Targets are the next patches (all patches except the first one)
            ar_targets = original_patches[:, 1:]  # [B, num_patches-1, patch_size * in_channels]
            
            result['ar_predictions'] = ar_predictions
            result['ar_targets'] = ar_targets
        
        return result
        
        
class AutoregressiveSimSiam(nn.Module):
    """
    Wrapper that makes AutoregressiveViTLC compatible with existing SimSiam interface.
    This allows easy substitution in the scaling experiments.
    """
    def __init__(self, backbone, model_args):
        super().__init__()
        self.backbone = backbone
        self.model_args = model_args
        self.output_dim = backbone.dim
        
        # Optional metadata integration
        self.use_meta = getattr(model_args, 'use_meta', False)
        
        # Classification head if needed
        if hasattr(model_args, 'num_cls') and model_args.num_cls > 0:
            self.cls_head = nn.Linear(self.output_dim, model_args.num_cls)
        else:
            self.cls_head = None
            
    def forward(self, x1, x2, meta=None):
        """
        Forward pass compatible with SimSiam interface.
        
        Args:
            x1: First view of light curve
            x2: Second view of light curve
            meta: Optional metadata
            
        Returns:
            Dictionary with autoregressive losses and regression predictions
        """
        # Process both views independently
        out1 = self.backbone(x1, meta=meta, return_ar_loss=True)
        out2 = self.backbone(x2, meta=meta, return_ar_loss=True)
        
        # Extract embeddings and predictions
        regression1 = out1['regression']
        regression2 = out2['regression']
        cls_emb1 = out1['cls_embedding']
        cls_emb2 = out2['cls_embedding']
        
        # Average regression predictions from both views
        regression_output = (regression1 + regression2) / 2
        
        result = {
            'regression': regression_output,
            'cls_emb1': cls_emb1,
            'cls_emb2': cls_emb2,
            'ar_predictions1': out1.get('ar_predictions'),
            'ar_targets1': out1.get('ar_targets'),
            'ar_predictions2': out2.get('ar_predictions'),
            'ar_targets2': out2.get('ar_targets'),
        }
        
        # Add classification predictions if classifier exists
        if self.cls_head is not None:
            cls_pred1 = self.cls_head(cls_emb1)
            cls_pred2 = self.cls_head(cls_emb2)
            result['cls_pred1'] = cls_pred1
            result['cls_pred2'] = cls_pred2
            
        return result
