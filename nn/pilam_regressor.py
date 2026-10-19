from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# Physical Bounds for Normalization
BOUNDS = {
    "MAX_PROT": 70.0, "MIN_PROT": 0.0,
    "MAX_INCLINATION": np.pi/2, "MIN_INCLINATION": 0.0, # Radians
    "MAX_SHEAR": 1.0, "MIN_SHEAR": -0.5, # Differential Rotation alpha
    "MAX_SPOT_MIN": 90.0, "MIN_SPOT_MIN": 0.0, # Degrees
    "MAX_SPOT_MAX": 90.0, "MIN_SPOT_MAX": 0.0, # Degrees
}

class PhysicsLayer(nn.Module):
    """
    Differentiable Physics Layer for PILAM.
    Reconstructs a 'Physics Skeleton' light curve from geometric parameters.
    """
    def __init__(self, seq_len=1024, t_max=100.0, flux_scale=0.1):
        super().__init__()
        # Fixed time grid (normalized 0-1 or physical days?)
        # Let's assume input is normalized time 0..1 representing t_max days
        self.register_buffer('t_grid', torch.linspace(0, t_max, seq_len))
        self.flux_scale = flux_scale

    def forward(self, P_rot, inc_rad, alpha, spot_lats, spot_weights, limb_u1=0.4, limb_u2=0.2):
        """
        Args:
            P_rot: (B, 1) Rotation period in days
            inc_rad: (B, 1) Inclination in radians
            alpha: (B, 1) Differential rotation shear
            spot_lats: (B, N_spots) Latitudes of sampled spots (radians)
            spot_weights: (B, N_spots) Weights/Area of sampled spots
        
        Returns:
            skeleton: (B, seq_len) Synthetic light curve
        """
        B, N = spot_lats.shape
        t = self.t_grid.unsqueeze(0).unsqueeze(1) # (1, 1, L)
        
        # Differential Rotation law: Omega(lat) = Omega_eq * (1 - alpha * sin^2(lat))
        Omega_eq = 2 * torch.pi / (P_rot + 1e-6) # (B, 1), avoid div zero
        Omega_lat = Omega_eq * (1 - alpha * torch.sin(spot_lats)**2) # (B, N)
        
        # Phase evolution: phi(t) = Omega_lat * t
        phi_t = Omega_lat.unsqueeze(-1) * t # (B, N, L)
        
        # Geometric factors
        cos_i = torch.cos(inc_rad).unsqueeze(1) # (B, 1)
        sin_i = torch.sin(inc_rad).unsqueeze(1)
        sin_lat = torch.sin(spot_lats).unsqueeze(-1) # (B, N, 1)
        cos_lat = torch.cos(spot_lats).unsqueeze(-1)
        
        # Calculate mu (cosine of angle to line of sight)
        # mu = cos(i)sin(lat) + sin(i)cos(lat)cos(phi(t))
        # cos_i: (B, 1, 1)
        # sin_lat: (B, N, 1)
        # phi_t: (B, N, L)
        mu = cos_i * sin_lat + sin_i * cos_lat * torch.cos(phi_t) # (B, N, L)
        
        # Visibility clipping (only visible if mu > 0)
        mu = F.relu(mu) # (B, N, L)
        
        # Weighted sum over spots (Simple skeleton model)
        # spot_weights: (B, N) -> (B, N, 1)
        dips = (spot_weights.unsqueeze(-1) * mu).sum(dim=1) # (B, L)
        
        # Invert to get Light Curve (Flux = 1 - dips)
        skeleton = 1.0 - dips * self.flux_scale
        
        return skeleton

class PILAMRegressor(nn.Module):
    """
    Physics-Informed Latitudinal Activity Model (PILAM).
    Backbone: DoubleInputRegressor (SimSiam/DualFormer compatible).
    """
    def __init__(self, encoder1, encoder2, args, mixer=nn.Identity(), rope=None):
        super().__init__()
        self.encoder1 = encoder1
        self.encoder2 = encoder2
        self.mixer = mixer
        self.rope = rope
        
        # Dimensionality handling for _split_inputs
        self.dims1 = float(self.encoder1.in_channels) if hasattr(self.encoder1, 'in_channels') else 1
        self.expected_in_channels = getattr(args, "in_channels", None)
        if self.expected_in_channels is not None:
            self.dims2 = max(self.expected_in_channels - int(self.dims1), 0)
        else:
            self.dims2 = None
        self.stacked_input = getattr(args, 'stacked_input', False)
        
        # Backbone Output Dim
        if getattr(self.encoder1, 'avg_output', True):
            self.backbone_dim = encoder1.output_dim + encoder2.output_dim
        else:
            self.backbone_dim = encoder1.output_dim
            
        # Dynamic Head sizing based on config labels
        self.num_quantiles = getattr(args, 'num_quantiles', 1)
        self.prediction_labels = getattr(args, 'prediction_labels', ['Prot', 'Inclination', 'Shear'])
        self.label_dim = len(self.prediction_labels)
        
        # User requested to avoid Sigmoid. Using standard Regressor MLP (Linear->GELU->Drop->Linear)
        self.geo_head = nn.Sequential(
            nn.Linear(self.backbone_dim, 512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, self.label_dim * self.num_quantiles) 
        )
        
        # 2. Profile Head (LAP): Discrete 9-degree bins
        # Output: num_spot_bins probabilities (logits)
        self.num_spot_bins = getattr(args, 'num_spot_bins', 10)
        self.lap_temperature = getattr(args, 'lap_temperature', 2.0)
        self.profile_head = nn.Sequential(
            nn.Linear(self.backbone_dim, 256),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(128, self.num_spot_bins)
        )

        # Physics Layer
        self.physics_layer = PhysicsLayer(seq_len=getattr(args, 'seq_len', 100))

    def _split_inputs(self, x1, x2):
        """
        Ensure both encoders receive tensors with the expected channel counts.
        """
        if not self.stacked_input:
            return x1, x2

        if x1 is None:
            raise ValueError("Expected stacked input tensor, but received None.")

        dim1_int = int(self.dims1)
        if dim1_int > 0:
            x1_split = x1[:, -dim1_int:, :]
        else:
            x1_split = x1

        remaining = x1[:, :-dim1_int, :] if dim1_int > 0 else x1

        if x2 is None:
            x2_split = remaining
        else:
            x2_split = x2

        if self.dims2 is not None:
            expected = int(self.dims2)
            if x2_split is None or x2_split.shape[1] == 0:
                x2_split = remaining[:, :expected, :]
            elif x2_split.shape[1] > expected:
                x2_split = x2_split[:, :expected, :]
            elif x2_split.shape[1] < expected:
                if remaining.shape[1] >= expected:
                    x2_split = remaining[:, :expected, :]
                else:
                    pad = torch.zeros(
                        x2_split.size(0),
                        expected - x2_split.shape[1],
                        x2_split.size(2),
                        device=x2_split.device,
                        dtype=x2_split.dtype,
                    )
                    x2_split = torch.cat([x2_split, pad], dim=1)
        return x1_split, x2_split

    def unscale_geometry(self, geo_norm):
        """
        Unscale normalized output (approx 0-1) to physical units.
        Handles dynamic labels and provides physical defaults for missing parameters.
        geo_norm shape: [B, self.label_dim] or [B, self.label_dim, num_quantiles]
        """
        # Defaults for Physics pass if labels are missing
        B = geo_norm.shape[0]
        Q = self.num_quantiles
        device = geo_norm.device
        
        # Initialize default tensors [B, 1, Q] or [B, 1]
        shape = (B, 1, Q) if Q > 1 else (B, 1)
        P_rot = torch.ones(shape, device=device) * 20.0 # Default 20 days
        cos_i = torch.ones(shape, device=device) * np.cos(np.pi/4) # Default 45 deg
        inc_rad = torch.ones(shape, device=device) * (np.pi/4)
        alpha = torch.zeros(shape, device=device) # Rigid rotation

        # Map normalized outputs to physical ones based on label list
        for i, label in enumerate(self.prediction_labels):
            val_norm = geo_norm[:, i:i+1] # [B, 1, Q] or [B, 1]

            if label == 'Prot':
                P_rot = val_norm * (BOUNDS['MAX_PROT'] - BOUNDS['MIN_PROT']) + BOUNDS['MIN_PROT']
            elif label == 'Inclination':
                # val_norm IS cos(i) directly (sigmoid output in [0,1] = cos(i) for i in [0,π/2])
                # cos(i) is uniform for isotropic inclination distribution, making MSE training balanced
                cos_i = val_norm.clamp(1e-6, 1.0 - 1e-6)  # Numerical safety for arccos
                inc_rad = torch.arccos(cos_i)
            elif label == 'Shear':
                alpha = val_norm * (BOUNDS['MAX_SHEAR'] - BOUNDS['MIN_SHEAR']) + BOUNDS['MIN_SHEAR']

        # Stability: P_rot must be > 0 for 1/P_rot in PhysicsLayer
        P_rot_clamped = torch.abs(P_rot) + 1e-2

        sin_i = torch.sin(inc_rad)  # Derived from cos(i) for physics layer compatibility
        return P_rot, P_rot_clamped, inc_rad, sin_i, alpha

    def forward(self, x1, x2=None, time=None, use_physics=True):
        # --- Input Splitting ---
        x1, x2 = self._split_inputs(x1, x2)
        
        # --- Encoders ---
        e1 = self.encoder1(x1)
        if isinstance(e1, tuple): e1 = e1[0]
        
        if x2 is not None:
             try:
                 e2 = self.encoder2(x2, time=time)
             except TypeError:
                 e2 = self.encoder2(x2)
             if isinstance(e2, tuple): e2 = e2[0]
             
             z = torch.cat([e1.nan_to_num(0), e2.nan_to_num(0)], dim=1)
        else:
             z = e1.nan_to_num(0)
             
        # Global Pooling
        if len(z.shape) == 3:
            z_vec = z.mean(dim=1)
        else:
            z_vec = z
            
        # --- Geometry Head (Normalized targets 0-1) ---
        geo_logits = self.geo_head(z_vec)
        if self.num_quantiles > 1:
             geo_norm = geo_logits.view(geo_logits.shape[0], self.label_dim, self.num_quantiles)
        else:
             geo_norm = geo_logits

        # Bounded activations: Sigmoid ensures outputs in [0,1] matching target normalization
        geo_norm = torch.sigmoid(geo_norm)

        # Unscale to Physical Units (handles both [B, 3] and [B, 3, Q])
        P_rot, P_rot_clamped, inc_rad, sin_i, alpha = self.unscale_geometry(geo_norm)

        # --- LAP Head ---
        lap_out_logits = self.profile_head(z_vec) / self.lap_temperature
        # Temperature-scaled logits for BCEWithLogitsLoss; apply sigmoid outside for predictions

        B = z_vec.shape[0]
        # Dummy spot params for physics layer (uniform 3-spot model)
        pi_k_dummy = torch.ones(B, 3, device=z_vec.device) / 3.0
        mu_k_dummy = torch.ones(B, 3, device=z_vec.device) * (np.pi / 4)

        result = {
            'P_rot': P_rot,     # Physical
            'sin_i': sin_i,     # Physical
            'inc_rad': inc_rad, # Physical
            'alpha': alpha,     # Physical
            'geo_norm': geo_norm, # Normalized (0-1) for Loss
            'lap_logits': lap_out_logits,
            'z': z_vec
        }

        # --- Physics Re-simulation ---
        if use_physics:
            if self.num_quantiles > 1:
                 median_idx = self.num_quantiles // 2
                 P_rot_clamped_med = P_rot_clamped[:, :, median_idx]
                 inc_rad_med = inc_rad[:, :, median_idx]
                 alpha_med = alpha[:, :, median_idx]

                 skeleton = self.physics_layer(
                     P_rot=P_rot_clamped_med,
                     inc_rad=inc_rad_med,
                     alpha=alpha_med,
                     spot_lats=mu_k_dummy,
                     spot_weights=pi_k_dummy
                 )
            else:
                 skeleton = self.physics_layer(
                     P_rot=P_rot_clamped,
                     inc_rad=inc_rad,
                     alpha=alpha,
                     spot_lats=mu_k_dummy,
                     spot_weights=pi_k_dummy
                 )
            result['skeleton'] = skeleton

        return result

class PILAMSslReg(PILAMRegressor):
    """
    PILAM with Self-Supervised Learning (SSL) representations.
    Supports 'vicreg' (standard projectors) or 'dualformer' (cross-attention).
    """
    def __init__(self, encoder1, encoder2, args, mixer=nn.Identity(), rope=None):
        super().__init__(encoder1, encoder2, args, mixer, rope)
        
        self.ssl_method = getattr(args, 'ssl_method', 'vicreg').lower()
        
        # VicReg Hyperparameters
        self.vicreg_lambda = getattr(args, 'vicreg_lambda', 25.0)
        self.vicreg_mu = getattr(args, 'vicreg_mu', 25.0)
        self.vicreg_nu = getattr(args, 'vicreg_nu', 1.0)
        self.vicreg_variance_eps = getattr(args, 'vicreg_variance_eps', 1e-4)
        
        # Projector for VicReg. Takes backbone_dim -> projector_dim
        # SSL Output Projector / Processor
        self.proj_dim = getattr(args, 'vicreg_proj_dim', 2048)
        self.vicreg_proj_type = getattr(args, 'vicreg_proj_type', 'modern')
        
        # DualFormer Loss Hyperparameters
        self.df_duality_type = getattr(args, 'df_duality_type', 'quadratic')
        self.df_lambda_var = getattr(args, 'df_lambda_var', 1.0)
        self.df_lambda_cov = getattr(args, 'df_lambda_cov', 0.0)
        
        if self.ssl_method == 'dualformer':
            from nn.DualFormer.dual_attention import DualFormer
            df_args = {
                'input_dim': self.backbone_dim,
                'embed_dim': self.backbone_dim,
                'output_dim': self.backbone_dim, 
                'num_layers': getattr(args, 'df_num_layers', 2),
                'num_heads': getattr(args, 'df_num_heads', 4),
                'ffn_dim': getattr(args, 'df_ffn_dim', 1024),
                'dropout': getattr(args, 'df_dropout', 0.1),
                'attention_dropout': getattr(args, 'df_attention_dropout', 0.1),
                'use_positional_encoding': False, # Since it's usually just pooled vectors here
                'pooling': 'none',
                'use_prediction_head': False,
            }
            self.dual_former = DualFormer(**df_args)
            self.projector = None
            
        else:
            # Standard VicReg Projection Head 
            if self.vicreg_proj_type == 'legacy':
                # Original architecture used in early benchmarks (e.g. pilam_baseline)
                self.projector = nn.Sequential(
                    nn.Linear(self.backbone_dim, self.proj_dim),
                    nn.LayerNorm(self.proj_dim),
                    nn.ReLU(),
                    nn.Linear(self.proj_dim, self.proj_dim)
                )
            else:
                # Modern deeper architecture with BatchNorm
                self.projector = nn.Sequential(
                    nn.Linear(self.backbone_dim, self.proj_dim),
                    nn.BatchNorm1d(self.proj_dim),
                    nn.ReLU(),
                    nn.Linear(self.proj_dim, self.proj_dim),
                    nn.BatchNorm1d(self.proj_dim),
                    nn.ReLU(),
                    nn.Linear(self.proj_dim, self.proj_dim)
                )
        
        self.meta_dim = getattr(args, 'meta_dim', 0)
        
        # Regressor Input Dim = Backbone + Meta
        self.regressor_input_dim = self.backbone_dim + self.meta_dim
        
        # Re-initialize Heads to match new input dim
        self.geo_head = nn.Sequential(
            nn.Linear(self.regressor_input_dim, 512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, self.label_dim * self.num_quantiles) 
        )
        
        self.lap_temperature = getattr(args, 'lap_temperature', 2.0)
        self.profile_head = nn.Sequential(
            nn.Linear(self.regressor_input_dim, 256),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(128, self.num_spot_bins)
        )

    def _vicreg_variance(self, z):
        if z.size(0) <= 1:
            return torch.zeros(1, device=z.device, dtype=z.dtype)
        std = torch.sqrt(z.var(dim=0) + 1e-4) # (D,)
        loss = torch.mean(F.relu(1 - std))
        return loss
    
    def _vicreg_covariance(self, z):
        if z.size(0) <= 1:
             return torch.zeros(1, device=z.device, dtype=z.dtype)
        batch_size = z.size(0)
        z = z - z.mean(dim=0)
        cov = (z.T @ z) / (batch_size - 1 + 1e-4) # (D, D)
        diag = torch.diagonal(cov)
        cov = cov - torch.diag(diag)
        return cov.pow(2).sum() / z.size(1)
    
    def _ssl_loss(self, z1, z2):
        invariance = F.mse_loss(z1, z2)
        variance = self._vicreg_variance(z1) + self._vicreg_variance(z2)
        covariance = self._vicreg_covariance(z1) + self._vicreg_covariance(z2)
        
        loss = (self.vicreg_lambda * invariance + 
                self.vicreg_mu * variance + 
                self.vicreg_nu * covariance)
        return loss, invariance, variance, covariance

    def _off_diagonal(self, x):
        n, m = x.shape
        assert n == m
        return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

    def _df_cov_loss(self, x, y):
        if x.dim() > 2:
            x = x.view(x.shape[0], -1)
        if y.dim() > 2:
            y = y.view(y.shape[0], -1)
        batch_size, num_features = x.shape
        x = x - x.mean(dim=0)
        y = y - y.mean(dim=0)
        denom = max(batch_size - 1, 1)
        cov_x = (x.T @ x) / denom
        cov_y = (y.T @ y) / denom
        cov_xy = (x.T @ y) / denom
        cov_loss = (
            self._off_diagonal(cov_x).pow_(2).sum().div(num_features)
            + self._off_diagonal(cov_y).pow_(2).sum().div(num_features)
            + self._off_diagonal(cov_xy).pow_(2).sum().div(num_features)
        )
        return cov_loss

    def _df_duality_loss(self, proj1, proj2, emb1, emb2):
        if self.df_duality_type == 'quadratic':
            left_side = torch.sum(proj1 * emb1, dim=1)
            right_side = torch.sum(emb2 * proj2, dim=1)
            diff = left_side - right_side
            
            std_1 = torch.sqrt(left_side.var(dim=0) + 1e-4)
            std_2 = torch.sqrt(right_side.var(dim=0) + 1e-4)
            var_loss = torch.mean(F.relu(1.0 - std_1)) + torch.mean(F.relu(1.0 - std_2))           
            
            duality = torch.mean(diff**2) + (self.df_lambda_var * var_loss)
            return duality, std_1.mean(), std_2.mean()
        elif self.df_duality_type == 'proj':
            return F.mse_loss(proj1, proj2), torch.tensor(0.0), torch.tensor(0.0)
        else:
            return torch.tensor(0.0), torch.tensor(0.0), torch.tensor(0.0)

    def encode_view(self, x1, x2, time=None):
        # reuse PILAMRegressor logic but just for encoding
        x1, x2 = self._split_inputs(x1, x2)
        
        e1 = self.encoder1(x1)
        if isinstance(e1, tuple): e1 = e1[0]
        
        if x2 is not None:
             try:
                 e2 = self.encoder2(x2, time=time)
             except TypeError:
                 e2 = self.encoder2(x2)
             if isinstance(e2, tuple): e2 = e2[0]
             
             z = torch.cat([e1.nan_to_num(0), e2.nan_to_num(0)], dim=1)
        else:
             z = e1.nan_to_num(0)
             
        # Global Pooling is expected by the standard dense regression heads
        if len(z.shape) == 3:
            z_vec = z.mean(dim=1)
        else:
            z_vec = z
            
        return z_vec

    def forward(self, x1, x2, meta=None, time=None, use_physics=True):
        """
        x1: View 1 inputs (Stacked [Flux, Time] if stacked_input=True)
        x2: View 2 inputs (Stacked [Flux, Time] if stacked_input=True) OR Spectra if multimodal
        meta: Metadata tensor (B, meta_dim)
        """
        # Encode View 1 (Lightcurve)
        z_v1 = self.encode_view(x1, None, time)
        
        # Encode View 2 (Lightcurve OR Spectra)
        if hasattr(self, 'spectra_encoder') and self.spectra_encoder is not None:
            # Multi-modal mode: x2 is spectra
            # SpectralViT optionally returns (x_enc, cls_output, patch_output) when return_tokens=True
            _, cls_output, _ = self.spectra_encoder(x2, return_tokens=True)
            z_v2 = cls_output 
            
            # Optional: Add projection head if dimensions don't match
            # For now, we assume SpectralViT dim matches Encoder1 dim in config
        else:
            z_v2 = self.encode_view(x2, None, time)
        
        if self.ssl_method == 'dualformer':
            # DualFormer expects sequential inputs, so we unsqueeze the feature dimension
            z_v1_seq = z_v1.unsqueeze(1)
            z_v2_seq = z_v2.unsqueeze(1)
            
            df_out = self.dual_former(
                x1=z_v1_seq, 
                x2=z_v2_seq,
                output_attentions=False,
                output_hidden_states=False,
                mod_idx1=0,
                mod_idx2=1
            )
            # Re-squeeze the sequences back into vectors
            z_v1 = df_out['emb1'].squeeze(1) if df_out['emb1'].dim() > 2 else df_out['emb1']
            z_v2 = df_out['emb2'].squeeze(1) if df_out['emb2'].dim() > 2 else df_out['emb2']
            p_v1 = df_out['proj1'].squeeze(1) if df_out['proj1'].dim() > 2 else df_out['proj1']
            p_v2 = df_out['proj2'].squeeze(1) if df_out['proj2'].dim() > 2 else df_out['proj2']
            
            # DualFormer SSL Loss
            duality_loss, std1, std2 = self._df_duality_loss(p_v1, p_v2, z_v1, z_v2)
            cov_loss = self._df_cov_loss(p_v1, p_v2)
            
            ssl_loss = duality_loss + (self.df_lambda_cov * cov_loss)
            inv = duality_loss
            var = (std1 + std2) / 2.0
            cov = cov_loss
            
        else:
            # Standard VicReg Projection
            p_v1 = self.projector(z_v1)
            p_v2 = self.projector(z_v2)
            
            # VicReg SSL Loss 
            ssl_loss, inv, var, cov = self._ssl_loss(p_v1, p_v2)
        
        # Fuse Latents for Regression
        z_fused = (z_v1 + z_v2) / 2.0
        
        # Inject Metadata
        if meta is not None and self.meta_dim > 0:
            if meta.dim() == 1: meta = meta.unsqueeze(1)
            # Ensure meta is on correct device
            if meta.device != z_fused.device:
                meta = meta.to(z_fused.device)
            z_reg = torch.cat([z_fused, meta], dim=1)
        else:
            z_reg = z_fused
            
        # Regression Heads
        geo_logits = self.geo_head(z_reg)
        if self.num_quantiles > 1:
             geo_norm = geo_logits.view(geo_logits.shape[0], self.label_dim, self.num_quantiles)
        else:
             geo_norm = geo_logits

        # Bounded activations: Sigmoid ensures outputs in [0,1] matching target normalization
        geo_norm = torch.sigmoid(geo_norm)

        lap_out_logits = self.profile_head(z_reg) / self.lap_temperature

        # Post-Processing (same as PILAMRegressor)
        P_rot, P_rot_clamped, inc_rad, sin_i, alpha = self.unscale_geometry(geo_norm)

        B = z_reg.shape[0]
        pi_k_dummy = torch.ones(B, 3, device=z_reg.device) / 3.0
        mu_k_dummy = torch.ones(B, 3, device=z_reg.device) * (np.pi/4)
        
        result = {
            'P_rot': P_rot,
            'sin_i': sin_i,
            'inc_rad': inc_rad,
            'alpha': alpha,
            'geo_norm': geo_norm,
            'lap_logits': lap_out_logits, # Raw logits for BCE loss
            'z': z_fused,
            'z_v1': z_v1,  # Per-view embeddings for consistency loss (avoids extra forward passes)
            'z_v2': z_v2,
            'ssl_loss': ssl_loss,
            'ssl_inv': inv,
            'ssl_var': var,
            'ssl_cov': cov
        }
        
        if use_physics:
            if self.num_quantiles > 1:
                 median_idx = self.num_quantiles // 2
                 P_rot_clamped_med = P_rot_clamped[:, :, median_idx] # [B, 1]
                 inc_rad_med = inc_rad[:, :, median_idx] # [B, 1]
                 alpha_med = alpha[:, :, median_idx] # [B, 1]
                 
                 skeleton = self.physics_layer(
                     P_rot=P_rot_clamped_med,
                     inc_rad=inc_rad_med,
                     alpha=alpha_med,
                     spot_lats=mu_k_dummy,
                     spot_weights=pi_k_dummy
                 )
            else:
                 skeleton = self.physics_layer(
                     P_rot=P_rot_clamped,
                     inc_rad=inc_rad,
                     alpha=alpha,
                     spot_lats=mu_k_dummy,
                     spot_weights=pi_k_dummy
                 )
            result['skeleton'] = skeleton
            
        return result

# Maintain backwards compatibility for imports
PILAMVicReg = PILAMSslReg
