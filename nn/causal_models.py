"""
Causal disentanglement models ported from CausalFM.

Separates stellar (intrinsic) features from instrumental (observational) effects
using contrastive learning with multiplicative reconstruction.
"""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

from nn.DualFormer.dual_attention import DualFormer
from nn.models import CNNEncoder, CNNDecoder, DoubleInputRegressor
from nn.astroconf import Astroconformer
from nn.Modules.conformer import ConformerEncoder
from nn.Modules.mhsa_pro import RotaryEmbedding
from nn.utils import init_model
from nn.smoothness import SmoothnessTerm, uniform_measure_weights
from util.utils import Container


# ──────────────────────────────────────────────────────────────
# Private building blocks (ported from CausalFM nn/blocks/)
# ──────────────────────────────────────────────────────────────

class _TimePositionalEncoding(nn.Module):
    """Sinusoidal time encoding for transformer layers."""
    def __init__(self, d_emb):
        super().__init__()
        self.d_emb = d_emb

    def forward(self, t):
        pe = torch.zeros(t.shape[0], t.shape[1], self.d_emb, device=t.device)
        div_term = torch.exp(
            torch.arange(0, self.d_emb, 2, device=t.device).float()
            * (-math.log(10000.0) / self.d_emb)
        )[None, None, :]
        t = t.unsqueeze(2)
        pe[:, :, 0::2] = torch.sin(t * div_term)
        pe[:, :, 1::2] = torch.cos(t * div_term)
        return pe


class _MHSA(nn.Module):
    """Multi-head self-attention using PyTorch SDPA."""
    def __init__(self, emb_d, num_heads):
        super().__init__()
        self.emb_d = emb_d
        self.num_heads = num_heads
        self.head_d = emb_d // num_heads
        self.QKV = nn.Linear(emb_d, 3 * emb_d)
        self.ffn = nn.Linear(emb_d, emb_d)

    def forward(self, x, t, mask=None):
        B, T, _ = x.shape
        qkv = self.QKV(x).reshape(B, T, self.num_heads, 3 * self.head_d).permute(0, 2, 1, 3)
        q, k, v = qkv.chunk(3, dim=-1)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)
        attn = attn.reshape(B, T, self.num_heads * self.head_d)
        return self.ffn(attn)


class _ConvFeedForward(nn.Module):
    def __init__(self, emb_d, hidden, dropout_p=0.1):
        super().__init__()
        self.convo1 = nn.Conv1d(emb_d, hidden, kernel_size=1, bias=False)
        self.convo2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding='same')
        self.convo3 = nn.Conv1d(hidden, emb_d, kernel_size=1, bias=False)
        self.swish1 = nn.SiLU()
        self.swish2 = nn.SiLU()
        self.norm = nn.BatchNorm1d(hidden)
        self.dropout = nn.Dropout(p=dropout_p)

    def forward(self, x):
        x = self.convo1(x.transpose(1, 2))
        x = self.swish1(x)
        x = self.convo2(x)
        x = self.norm(x)
        x = self.swish2(x)
        x = self.convo3(x)
        x = x.transpose(1, 2)
        return self.dropout(x)


class _TransformerLayer(nn.Module):
    def __init__(self, emb_d, num_heads, ffn_d, dropout_p):
        super().__init__()
        self.time_encoding = _TimePositionalEncoding(emb_d)
        self.attention = _MHSA(emb_d=emb_d, num_heads=num_heads)
        self.norm1 = nn.LayerNorm(emb_d)
        self.dropout1 = nn.Dropout(p=dropout_p)
        self.cffn = _ConvFeedForward(emb_d, ffn_d, dropout_p=dropout_p)
        self.norm2 = nn.LayerNorm(emb_d)

    def forward(self, x, t, mask=None):
        t = t - t[:, 0].unsqueeze(1)
        x = x + self.time_encoding(t)
        residual = x
        x = self.attention(x, t, mask=None)
        x = self.dropout1(x)
        x = self.norm1(x + residual)
        residual = x
        x = self.cffn(x)
        x = self.norm2(x + residual)
        return x


class _GatedConvolution(nn.Module):
    """Multi-scale gated convolution (kernels 3/7/15/111)."""
    def __init__(self, dims, dropout_p=0.3):
        super().__init__()
        self.pointwise1 = nn.Conv1d(dims, 4 * dims, kernel_size=1, bias=False)
        self.GLU = nn.GLU(dim=1)
        self.depthwise = nn.Conv1d(2 * dims, 2 * dims, kernel_size=3, stride=1, padding='same')
        self.BatchNorm = nn.BatchNorm1d(2 * dims)
        self.swish0 = nn.SiLU()
        self.depthwise1 = nn.Conv1d(2 * dims, 2 * dims, kernel_size=7, stride=1, padding='same')
        self.BatchNorm1 = nn.BatchNorm1d(2 * dims)
        self.swish01 = nn.SiLU()
        self.depthwise2 = nn.Conv1d(2 * dims, 2 * dims, kernel_size=15, stride=1, padding='same')
        self.BatchNorm2 = nn.BatchNorm1d(2 * dims)
        self.swish02 = nn.SiLU()
        self.longrange = nn.Conv1d(2 * dims, 2 * dims, kernel_size=111, stride=1, padding='same')
        self.batchNorm2 = nn.BatchNorm1d(2 * dims)
        self.swish = nn.SiLU()
        self.pointwise2 = nn.Conv1d(2 * dims, dims, kernel_size=1, bias=False)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, x):
        x = self.pointwise1(x.transpose(1, 2))
        x = self.GLU(x)
        x = self.swish0(self.BatchNorm(self.depthwise(x)))
        x = self.swish01(self.BatchNorm1(self.depthwise1(x)))
        x = self.swish02(self.BatchNorm2(self.depthwise2(x)))
        x = self.swish(self.batchNorm2(self.longrange(x)))
        x = self.pointwise2(x)
        x = self.dropout(x)
        return x.transpose(1, 2)


class _GatedConvolutionLSTM(nn.Module):
    """Gated convolution for LSTM branch (simpler, single depthwise)."""
    def __init__(self, dims, dropout_p=0.3):
        super().__init__()
        self.pointwise1 = nn.Conv1d(2 * dims, 4 * dims, kernel_size=1, bias=False)
        self.GLU = nn.GLU(dim=1)
        self.depthwise = nn.Conv1d(2 * dims, 2 * dims, kernel_size=3, stride=1, padding='same')
        self.BatchNorm = nn.BatchNorm1d(2 * dims)
        self.swish0 = nn.SiLU()
        self.pointwise2 = nn.Conv1d(2 * dims, dims, kernel_size=1, bias=False)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, x):
        x = self.pointwise1(x.transpose(1, 2))
        x = self.GLU(x)
        x = self.swish0(self.BatchNorm(self.depthwise(x)))
        x = self.pointwise2(x)
        x = self.dropout(x)
        return x.transpose(1, 2)


class _TemporalConvBlock(nn.Module):
    """Multi-scale depthwise-separable 1D CNN replacing LSTM (numerically stable)."""
    def __init__(self, dims, dropout_p=0.3):
        super().__init__()
        self.pointwise_in = nn.Conv1d(dims, 4 * dims, kernel_size=1, bias=False)
        self.GLU = nn.GLU(dim=1)
        # Depthwise convolutions (groups=channels) + pointwise mixing — parameter efficient
        self.dw_local = nn.Conv1d(2 * dims, 2 * dims, kernel_size=5, padding='same', groups=2 * dims)
        self.pw_local = nn.Conv1d(2 * dims, 2 * dims, kernel_size=1)
        self.bn_local = nn.BatchNorm1d(2 * dims)
        self.dw_mid = nn.Conv1d(2 * dims, 2 * dims, kernel_size=31, padding='same', groups=2 * dims)
        self.pw_mid = nn.Conv1d(2 * dims, 2 * dims, kernel_size=1)
        self.bn_mid = nn.BatchNorm1d(2 * dims)
        self.dw_long = nn.Conv1d(2 * dims, 2 * dims, kernel_size=127, padding='same', groups=2 * dims)
        self.pw_long = nn.Conv1d(2 * dims, 2 * dims, kernel_size=1)
        self.bn_long = nn.BatchNorm1d(2 * dims)
        self.pointwise_out = nn.Conv1d(2 * dims, dims, kernel_size=1, bias=False)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, x):
        # x: [B, T, C] -> conv needs [B, C, T]
        x = self.pointwise_in(x.transpose(1, 2))
        x = self.GLU(x)
        x = self.act(self.bn_local(self.pw_local(self.dw_local(x))))
        x = self.act(self.bn_mid(self.pw_mid(self.dw_mid(x))))
        x = self.act(self.bn_long(self.pw_long(self.dw_long(x))))
        x = self.pointwise_out(x)
        x = self.dropout(x)
        return x.transpose(1, 2)  # [B, T, C]


class _ConformerBlock(nn.Module):
    """Conformer block: temporal conv + gated conv + MHSA + gated conv."""
    def __init__(self, emb_d, num_heads, dropout_p, ffn_d):
        super().__init__()
        self.MHSA = _TransformerLayer(emb_d=emb_d, ffn_d=ffn_d, num_heads=num_heads, dropout_p=dropout_p)
        self.conv = _GatedConvolution(emb_d, dropout_p=dropout_p)
        self.temporal_conv = _TemporalConvBlock(emb_d, dropout_p=dropout_p)
        self.norm1 = nn.LayerNorm(emb_d)
        self.norm2 = nn.LayerNorm(emb_d)

    def forward(self, x, t, mask=None):
        old = self.temporal_conv(x)
        x = self.norm2(x + old)
        x = self.MHSA(x, t, mask)
        resid = x
        x = self.conv(x)
        x = self.norm1(x + resid)
        return x


# ──────────────────────────────────────────────────────────────
# Public modules
# ──────────────────────────────────────────────────────────────

class Encoder(nn.Module):
    """Conformer-based encoder for light curve data."""

    def __init__(self, seq_len, latent_size,
                 transformer_kwargs=None,
                 downsample_stride=1, in_channels=1):
        super().__init__()
        if transformer_kwargs is None:
            transformer_kwargs = {"emb": 128, "heads": 4, "layers": 4,
                                  "dropout_p": 0.05, "hidden": 512}

        emb_d = transformer_kwargs["emb"]
        num_heads = transformer_kwargs["heads"]
        layers = transformer_kwargs["layers"]
        dropout_p = transformer_kwargs["dropout_p"]
        ffn_d = transformer_kwargs["hidden"]
        self.downsample_stride = downsample_stride

        self.embed1 = nn.Conv1d(in_channels, emb_d, kernel_size=3,
                                stride=downsample_stride, padding=1)
        self.conformers = nn.ModuleList([
            _ConformerBlock(emb_d, num_heads, dropout_p, ffn_d)
            for _ in range(layers)
        ])
        self.fc1 = nn.Linear(emb_d, 20)
        self.fc2 = nn.Linear(20, latent_size)
        self.swish = nn.SiLU()
        self.norm0 = nn.LayerNorm(20)
        self.norm1 = nn.LayerNorm(latent_size)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, x, mask, time):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.embed1(x)          # [B, emb_d, T // stride]
        x = x.transpose(1, 2)       # [B, T', emb_d]
        if self.downsample_stride > 1:
            time = time[:, ::self.downsample_stride]
            if mask is not None:
                mask = mask[:, ::self.downsample_stride]
        for block in self.conformers:
            x = block(x, time)
        x = x.mean(dim=1)
        x = self.dropout(x)
        x = self.swish(self.norm0(self.fc1(x)))
        out = self.norm1(self.fc2(x))
        return torch.clamp(out, -50, 50)  # prevent downstream NaN propagation


class Decoder(nn.Module):
    """Multiplicative decoder: z_star * z_instrument -> reconstructed LC."""

    def __init__(self, seq_len, hidden_size, latent_size):
        super().__init__()
        self.star_proj = nn.Linear(latent_size, hidden_size)
        self.instrument_proj = nn.Linear(latent_size, hidden_size)
        self.decode1 = nn.Linear(hidden_size, hidden_size)
        self.decode2 = nn.Linear(hidden_size, hidden_size)
        self.decode3 = nn.Linear(hidden_size, hidden_size)
        self.decode4 = nn.Linear(hidden_size, seq_len)

    def forward(self, z_star, z_instrument, mask, time):
        star_features = F.relu(self.star_proj(z_star))
        instrument_features = F.relu(self.instrument_proj(z_instrument))
        z = star_features * instrument_features
        z = F.relu(self.decode1(z))
        z = F.relu(self.decode2(z))
        z = F.relu(self.decode3(z))
        return self.decode4(z)


class ProjectionHead(nn.Module):
    """SimCLR-style non-linear projection head."""

    def __init__(self, input_dim, hidden_dim=64, output_dim=64):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.layer2(F.relu(self.layer1(x)))


class CausalAutoencoderContrastive(nn.Module):
    """
    Dual-encoder model that separates stellar and instrumental effects
    via contrastive learning + multiplicative reconstruction.

    Triplet input: anchor, positive (same star/diff sector), negative (diff star/same sector).
    """

    def __init__(self, args):
        super().__init__()
        self.contrastive_temperature = args.contrastive_temperature
        transformer_kwargs = args.transformer_kwargs
        loss_args = args.loss_args

        seq_len = getattr(args, 'seq_len', 1000)
        downsample_stride = getattr(args, 'downsample_stride', 1)
        in_channels = getattr(args, 'in_channels', 1)
        self.in_channels = in_channels

        # Dual encoders
        self.encoder_star = Encoder(seq_len, args.latent_size, transformer_kwargs,
                                    downsample_stride=downsample_stride, in_channels=in_channels)
        self.encoder_instrument = Encoder(seq_len, args.latent_size, transformer_kwargs,
                                          downsample_stride=downsample_stride, in_channels=in_channels)

        # Multiplicative decoder
        self.decoder = Decoder(seq_len, args.latent_size * 2, args.latent_size)

        # Contrastive projection heads
        self.proj_head_star = ProjectionHead(args.latent_size, 64, 64)
        self.proj_head_instrument = ProjectionHead(args.latent_size, 64, 64)

        # Supervised heads
        num_cls = getattr(args, 'num_cls', 100)
        self.physics_output_dim = getattr(args, 'output_dim', 1)
        self.num_quantiles = getattr(args, 'num_quantiles', 1)
        physics_out = self.physics_output_dim * self.num_quantiles
        self.physics_head = nn.Linear(args.latent_size, physics_out) if args.use_physics_supervised else None
        self.instrument_head = nn.Linear(args.latent_size, num_cls) if args.use_instrument_supervised else None

        self.output_dim = args.latent_size

        # Loss weights
        self.lambda_reconstruction = loss_args['lambda_reconstruction']
        self.lambda_star_contrastive = loss_args['lambda_star_contrastive']
        self.lambda_instrument_contrastive = loss_args['lambda_instrument_contrastive']
        self.lambda_orthogonal = loss_args['lambda_orthogonal']

        # NLL loss (optional)
        self.use_nll_loss = loss_args.get('use_nll_loss', False)
        self.lambda_nll = loss_args.get('lambda_nll', 0.1)
        self.use_jepa_projection = loss_args.get('use_jepa_projection', False)

        if self.use_nll_loss:
            precision_hidden_dim = loss_args.get('precision_hidden_dim', 64)
            jepa_hidden_dim = loss_args.get('jepa_hidden_dim', 64)
            self.precision_head = nn.Sequential(
                nn.Linear(args.latent_size * 2, precision_hidden_dim),
                nn.ReLU(),
                nn.Linear(precision_hidden_dim, args.latent_size),
            )
            self.jepa_projector = nn.Sequential(
                nn.Linear(args.latent_size, jepa_hidden_dim),
                nn.ReLU(),
                nn.Linear(jepa_hidden_dim, args.latent_size),
            ) if self.use_jepa_projection else None

    def forward(self, anchor, physical=None, instrumental=None, **kwargs):
        B = anchor.size(0)
        seq_len = anchor.size(-1) if anchor.dim() >= 2 else 1000
        device = anchor.device

        mask = torch.ones(B, seq_len, device=device)
        time = torch.linspace(0, 1, seq_len, device=device).unsqueeze(0).expand(B, -1)

        # Reconstruction target = first channel
        if anchor.dim() == 3 and anchor.size(1) > 1:
            anchor_for_recon = anchor[:, 0, :]
        elif anchor.dim() == 3 and anchor.size(1) == 1:
            anchor_for_recon = anchor.squeeze(1)
        else:
            anchor_for_recon = anchor

        # Encode anchor
        z_star_anchor = self.encoder_star(anchor, mask, time)
        z_instrument_anchor = self.encoder_instrument(anchor, mask, time)

        # Reconstruct
        recon_anchor = self.decoder(z_star_anchor, z_instrument_anchor, mask, time)
        reconstruction_loss = F.mse_loss(
            recon_anchor * mask, anchor_for_recon * mask, reduction='sum'
        ) / mask.sum()

        # Orthogonal loss
        orthogonal_loss = self._orthogonal_loss(z_star_anchor, z_instrument_anchor)

        # Contrastive losses
        star_contrastive_loss = torch.tensor(0.0, device=device)
        instrument_contrastive_loss = torch.tensor(0.0, device=device)

        if physical is not None and instrumental is not None:
            z_star_physical = self.encoder_star(physical, mask, time)
            z_star_instrumental = self.encoder_star(instrumental, mask, time)
            z_instrument_physical = self.encoder_instrument(physical, mask, time)
            z_instrument_instrumental = self.encoder_instrument(instrumental, mask, time)

            # Project
            p_star_anchor = self.proj_head_star(z_star_anchor)
            p_star_physical = self.proj_head_star(z_star_physical)
            p_star_instrumental = self.proj_head_star(z_star_instrumental)

            p_inst_anchor = self.proj_head_instrument(z_instrument_anchor)
            p_inst_physical = self.proj_head_instrument(z_instrument_physical)
            p_inst_instrumental = self.proj_head_instrument(z_instrument_instrumental)

            # Star contrastive: anchor+physical=positive, instrumental=negative
            star_contrastive_loss = self._batch_contrastive(
                p_star_anchor, p_star_physical, p_star_instrumental
            )
            # Instrument contrastive: anchor+instrumental=positive, physical=negative
            instrument_contrastive_loss = self._batch_contrastive(
                p_inst_anchor, p_inst_instrumental, p_inst_physical
            )

        # NLL loss
        nll_loss_value = torch.tensor(0.0, device=device)
        if self.use_nll_loss and physical is not None:
            z_star_physical = self.encoder_star(physical, mask, time) if physical is not None else z_star_anchor
            z_instrument_physical = self.encoder_instrument(physical, mask, time) if physical is not None else z_instrument_anchor
            nll_loss_value = self._nll_loss(
                z_star_anchor, z_star_physical,
                z_instrument_anchor, z_instrument_physical,
            )

        # Supervised predictions
        pred_physics = self.physics_head(z_star_anchor) if self.physics_head is not None else None
        pred_instrument = self.instrument_head(z_instrument_anchor) if self.instrument_head is not None else None

        total_loss = (
            self.lambda_reconstruction * reconstruction_loss
            + self.lambda_star_contrastive * star_contrastive_loss
            + self.lambda_instrument_contrastive * instrument_contrastive_loss
            + self.lambda_orthogonal * orthogonal_loss
            + self.lambda_nll * nll_loss_value
        )

        return {
            'loss': total_loss,
            'physics_loss': star_contrastive_loss,
            'instrument_loss': instrument_contrastive_loss,
            'reconstruction_loss': reconstruction_loss,
            'orthogonal_loss': orthogonal_loss,
            'nll_loss': nll_loss_value,
            'z1': z_star_anchor,
            'z2': z_instrument_anchor,
            'pred_physics': pred_physics,
            'pred_instrument': pred_instrument,
            'decoded': recon_anchor,
        }

    # ── Loss helpers ──

    def _batch_contrastive(self, anchor, positives, negatives):
        """InfoNCE contrastive loss over the batch."""
        anchor = F.normalize(anchor, dim=1)
        positives = F.normalize(positives, dim=1)
        negatives = F.normalize(negatives, dim=1)
        T = self.contrastive_temperature
        pos_sims = torch.exp(torch.mm(anchor, positives.t()) / T)
        neg_sims = torch.exp(torch.mm(anchor, negatives.t()) / T)
        # Per-sample InfoNCE (diagonal positives)
        pos_diag = torch.diag(pos_sims)
        loss = -torch.log(pos_diag / (pos_diag + neg_sims.sum(dim=1)))
        return loss.mean()

    @staticmethod
    def _orthogonal_loss(z_star, z_instrument):
        z_star_n = F.normalize(z_star, dim=-1)
        z_inst_n = F.normalize(z_instrument, dim=-1)
        corr = torch.mm(z_star_n.t(), z_inst_n)
        return torch.mean(corr ** 2)

    def _nll_loss(self, z_a, z_b, z_inst_a, z_inst_b):
        combined = torch.cat([z_inst_a, z_inst_b], dim=-1)
        log_prec = torch.clamp(self.precision_head(combined), -10, 10)
        precision = torch.exp(log_prec) + 1e-6
        z_b_proj = self.jepa_projector(z_b) if self.use_jepa_projection and self.jepa_projector is not None else z_b
        diff = z_a - z_b_proj
        mahal = (diff ** 2 * precision).sum(dim=-1)
        logdet = log_prec.sum(dim=-1)
        return (0.5 * mahal - 0.5 * logdet).mean()


# ──────────────────────────────────────────────────────────────
# CausalDualFormer: DualFormer-based causal disentanglement
# ──────────────────────────────────────────────────────────────

class _CNNEmbedder(nn.Module):
    """Lightweight CNN that maps raw light curves [B, C, T] → [B, T', D]."""

    def __init__(self, in_channels, dims, kernel_sizes, strides, dropout_p=0.1):
        super().__init__()
        layers = []
        ch = in_channels
        for d, k, s in zip(dims, kernel_sizes, strides):
            layers.append(nn.Conv1d(ch, d, kernel_size=k, stride=s, padding=k // 2))
            layers.append(nn.BatchNorm1d(d))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout_p))
            ch = d
        self.net = nn.Sequential(*layers)
        self.output_dim = dims[-1]

    def forward(self, x):
        # x: [B, C, T] → [B, D, T'] → transpose → [B, T', D]
        return self.net(x).transpose(1, 2)


class CausalDualFormer(nn.Module):
    """
    Causal disentanglement using DualFormer cross-attention backbone.

    Architecture:
        - Shared CNN embedder maps raw LC [B, C, T] → [B, T', D]
        - Physics DualFormer: cross-attention(anchor, physical) → z_physics
        - Instrument DualFormer: cross-attention(anchor, instrumental) → z_instrument
        - Multiplicative decoder: z_physics * z_instrument → reconstructed LC
        - Contrastive + orthogonal + reconstruction losses

    Returns the same output dict as CausalAutoencoderContrastive.
    """

    def __init__(self, args):
        super().__init__()
        # ── CNN embedder ──
        cnn_dims = args.cnn_dims              # e.g. [64, 128, 256, 512]
        cnn_kernels = args.cnn_kernel_sizes   # e.g. [7, 5, 3, 3]
        cnn_strides = args.cnn_strides        # e.g. [2, 2, 2, 2]
        in_channels = args.cnn_in_channels    # e.g. 4
        self.shared_cnn = _CNNEmbedder(in_channels, cnn_dims, cnn_kernels, cnn_strides)

        embed_dim = args.embed_dim            # must equal cnn_dims[-1]
        assert embed_dim == cnn_dims[-1], (
            f"embed_dim ({embed_dim}) must equal last cnn_dims ({cnn_dims[-1]})"
        )

        # ── DualFormers ──
        df_kwargs = dict(
            input_dim=embed_dim,
            embed_dim=embed_dim,
            output_dim=embed_dim,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            ffn_dim=args.ffn_dim,
            dropout=args.dropout,
            activation="gelu",
            bidirectional=True,
            norm_first=True,
            pooling="mean",
            attention_type=getattr(args, 'attention_type', 'cross'),
        )
        self.physics_dual_former = DualFormer(**df_kwargs)
        self.instrument_dual_former = DualFormer(**df_kwargs)

        # ── Decoder (MLP, multiplicative) ──
        seq_len = args.seq_len
        decoder_hidden = getattr(args, 'decoder_hidden', embed_dim * 2)
        self.decoder = Decoder(seq_len, decoder_hidden, embed_dim)

        # ── Contrastive projection heads ──
        proj_dim = getattr(args, 'proj_dim', 128)
        self.proj_head_star = ProjectionHead(embed_dim, proj_dim, proj_dim)
        self.proj_head_instrument = ProjectionHead(embed_dim, proj_dim, proj_dim)

        # ── Supervised heads ──
        self.physics_output_dim = getattr(args, 'output_dim', 3)
        self.num_quantiles = getattr(args, 'num_quantiles', 3)
        physics_out = self.physics_output_dim * self.num_quantiles
        self.physics_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim // 2, physics_out),
        ) if getattr(args, 'use_physics_supervised', True) else None

        num_cls = getattr(args, 'num_cls', 100)
        self.instrument_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim // 2, num_cls),
        ) if getattr(args, 'use_instrument_supervised', True) else None

        self.output_dim = embed_dim

        # ── Loss config ──
        loss_args = getattr(args, 'loss_args', {})
        self.lambda_reconstruction = loss_args.get('lambda_reconstruction', 1.0)
        self.lambda_star_contrastive = loss_args.get('lambda_star_contrastive', 1.0)
        self.lambda_instrument_contrastive = loss_args.get('lambda_instrument_contrastive', 1.0)
        self.lambda_orthogonal = loss_args.get('lambda_orthogonal', 0.1)
        self.contrastive_temperature = getattr(args, 'contrastive_temperature', 0.1)

    def forward(self, anchor, physical=None, instrumental=None, **kwargs):
        device = anchor.device
        B = anchor.size(0)

        # Reconstruction target = first channel of anchor
        if anchor.dim() == 3 and anchor.size(1) > 1:
            anchor_for_recon = anchor[:, 0, :]
        elif anchor.dim() == 3 and anchor.size(1) == 1:
            anchor_for_recon = anchor.squeeze(1)
        else:
            anchor_for_recon = anchor

        # ── Embed through shared CNN ──
        emb_anchor = self.shared_cnn(anchor)                                # [B, T', D]
        emb_physical = self.shared_cnn(physical) if physical is not None else emb_anchor
        emb_instrumental = self.shared_cnn(instrumental) if instrumental is not None else emb_anchor

        # ── Physics branch: anchor × physical ──
        physics_out = self.physics_dual_former(emb_anchor, emb_physical)
        z_physics = physics_out['emb1']           # [B, D]
        z_physics_pos = physics_out['emb2']       # [B, D]

        # ── Instrument branch: anchor × instrumental ──
        instrument_out = self.instrument_dual_former(emb_anchor, emb_instrumental)
        z_instrument = instrument_out['emb1']     # [B, D]

        # ── Reconstruction (multiplicative decoder) ──
        seq_len = anchor_for_recon.size(-1)
        mask = torch.ones(B, seq_len, device=device)
        time = torch.linspace(0, 1, seq_len, device=device).unsqueeze(0).expand(B, -1)
        recon = self.decoder(z_physics, z_instrument, mask, time)
        reconstruction_loss = F.mse_loss(recon, anchor_for_recon)

        # ── Orthogonal loss ──
        orthogonal_loss = self._orthogonal_loss(z_physics, z_instrument)

        # ── Contrastive losses ──
        star_cl = torch.tensor(0.0, device=device)
        inst_cl = torch.tensor(0.0, device=device)
        if physical is not None and instrumental is not None:
            # Physics encoder: anchor≈physical (same star), ≠instrumental
            p_star_a = self.proj_head_star(z_physics)
            p_star_pos = self.proj_head_star(z_physics_pos)
            # Instrumental star encoding for the instrument view
            inst_star_out = self.physics_dual_former(emb_anchor, emb_instrumental)
            p_star_neg = self.proj_head_star(inst_star_out['emb2'])
            star_cl = self._batch_contrastive(p_star_a, p_star_pos, p_star_neg)

            # Instrument encoder: anchor≈instrumental (same sector), ≠physical
            p_inst_a = self.proj_head_instrument(z_instrument)
            p_inst_pos = self.proj_head_instrument(instrument_out['emb2'])
            phys_inst_out = self.instrument_dual_former(emb_anchor, emb_physical)
            p_inst_neg = self.proj_head_instrument(phys_inst_out['emb2'])
            inst_cl = self._batch_contrastive(p_inst_a, p_inst_pos, p_inst_neg)

        # ── Supervised predictions ──
        pred_physics = self.physics_head(z_physics) if self.physics_head is not None else None
        pred_instrument = self.instrument_head(z_instrument) if self.instrument_head is not None else None

        total_loss = (
            self.lambda_reconstruction * reconstruction_loss
            + self.lambda_star_contrastive * star_cl
            + self.lambda_instrument_contrastive * inst_cl
            + self.lambda_orthogonal * orthogonal_loss
        )

        return {
            'loss': total_loss,
            'physics_loss': star_cl,
            'instrument_loss': inst_cl,
            'reconstruction_loss': reconstruction_loss,
            'orthogonal_loss': orthogonal_loss,
            'nll_loss': torch.tensor(0.0, device=device),
            'z1': z_physics,
            'z2': z_instrument,
            'pred_physics': pred_physics,
            'pred_instrument': pred_instrument,
            'decoded': recon,
        }

    def _batch_contrastive(self, anchor, positives, negatives):
        """InfoNCE contrastive loss."""
        anchor = F.normalize(anchor, dim=1)
        positives = F.normalize(positives, dim=1)
        negatives = F.normalize(negatives, dim=1)
        T = self.contrastive_temperature
        pos_sims = torch.exp(torch.mm(anchor, positives.t()) / T)
        neg_sims = torch.exp(torch.mm(anchor, negatives.t()) / T)
        pos_diag = torch.diag(pos_sims)
        loss = -torch.log(pos_diag / (pos_diag + neg_sims.sum(dim=1)))
        return loss.mean()

    @staticmethod
    def _orthogonal_loss(z_star, z_instrument):
        z_star_n = F.normalize(z_star, dim=-1)
        z_inst_n = F.normalize(z_instrument, dim=-1)
        corr = torch.mm(z_star_n.t(), z_inst_n)
        return torch.mean(corr ** 2)


# ──────────────────────────────���───────────────────────────────
# CausalDualFormerV2: Separate DoubleInputRegressor encoders
#                     + bigger DualFormer + duality loss
# ──────��───────────────────────────────────────────────────────

class _Head(nn.Module):
    """Supervised head matching CausalFM/Head: Linear -> BN -> GELU -> Dropout -> Linear."""

    def __init__(self, in_features, out_features, dropout_p=0.1):
        super().__init__()
        self.regressor = nn.Sequential(
            nn.Linear(in_features, in_features // 2),
            nn.BatchNorm1d(in_features // 2),
            nn.GELU(),
            nn.Dropout(dropout_p),
            nn.Linear(in_features // 2, out_features),
        )

    def forward(self, x):
        return self.regressor(x.float())


class _DualBranchModel(nn.Module):
    """
    One causal branch: a single shared encoder is applied to both views,
    and the token-level outputs are fed to a DualFormer (mirrors causalFM
    UpdatedDualModel where create_double_input_model passes the same
    DoubleInputRegressor as encoder1 and encoder2).
    """

    def __init__(self, encoder1, encoder2, dual_former_kwargs):
        super().__init__()
        self.encoder1 = encoder1
        self.encoder2 = encoder2
        self.dual_former = DualFormer(**dual_former_kwargs)
        self.output_dim = self.dual_former.embed_dim

    def forward(self, x1, x2, latent_variables=None):
        z1 = self.encoder1(x1)
        z2 = self.encoder2(x2)
        if isinstance(z1, tuple):
            z1 = z1[1]
        if isinstance(z2, tuple):
            z2 = z2[1]
        return self.dual_former(z1, z2, latent_variables=latent_variables)


class TransformerMixer(nn.Module):
    """Drop-in alternative to the ConformerEncoder mixer in DoubleInputRegressor.

    Same call signature `mixer(x, rope)` as ConformerEncoder so DoubleInputRegressor is
    untouched; the `rope` arg is accepted and IGNORED (a plain pre-norm Transformer encoder,
    no RoPE/conv). Used ONLY when `mixer_type: transformer` is set in the config — the default
    stays `conformer`, so every existing config/checkpoint is byte-for-byte unaffected. This is
    a controlled A/B (is the logg washout the Conformer mixer specifically, or the objective?).
    """
    def __init__(self, d_model, nhead, num_layers, ffn_dim, dropout=0.1):
        super().__init__()
        layer = nn.TransformerEncoderLayer(d_model, nhead, ffn_dim, dropout=dropout,
                                           batch_first=True, activation='gelu', norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers)

    def forward(self, x, rope=None):
        return self.encoder(x)


def _make_double_input_encoder(config):
    """DoubleInputRegressor encoder: CNN + Astroconformer + mixer + RoPE.

    Mirrors causalFM `_make_encoder` for the `double_input` approach. The mixer is the
    ConformerEncoder by default; set top-level `mixer_type: transformer` to swap in
    `TransformerMixer` instead (backward compatible — absent key => conformer).
    """
    cnn_args = Container(**config['CNNEncoder'])
    astro_args = Container(**config['AstroConformer'])
    conformer_args = Container(**config['Conformer'])
    dir_args = Container(**config['DoubleInputRegressor'])

    cnn = CNNEncoder(cnn_args)
    astro = Astroconformer(astro_args)
    astro = init_model(astro, astro_args)

    head_size = conformer_args.encoder_dim // conformer_args.num_heads
    rotary_ndims = int(head_size * 0.5)
    rope = RotaryEmbedding(rotary_ndims)   # kept so DoubleInputRegressor.forward calls the mixer

    mixer_type = str(config.get('mixer_type', 'conformer')).lower()
    if mixer_type == 'transformer':
        ffn = int(getattr(conformer_args, 'ffn_dim', conformer_args.encoder_dim * 4))
        mixer = TransformerMixer(conformer_args.encoder_dim, conformer_args.num_heads,
                                 conformer_args.num_layers, ffn)
    else:
        mixer = ConformerEncoder(conformer_args)

    return DoubleInputRegressor(cnn, astro, dir_args, mixer=mixer, rope=rope)


class CausalDualFormerV2(nn.Module):
    """
    CausalFM-equivalent model. Two branches (physics, instrument), each with a
    shared DoubleInputRegressor encoder feeding a DualFormer cross-attention
    backbone. Reconstruction is multiplicative: per-branch pooled embeddings
    are projected along time, multiplied, and decoded by a CNN transposed-conv
    decoder. Supervised heads: physics regression (Prot) and instrument
    classification (sector).
    """

    def __init__(self, config):
        super().__init__()
        df_cfg = config['DualFormer']
        df_kwargs = dict(
            input_dim=df_cfg['input_dim'],
            embed_dim=df_cfg['embed_dim'],
            output_dim=df_cfg['embed_dim'],
            num_layers=df_cfg['num_layers'],
            num_heads=df_cfg['num_heads'],
            ffn_dim=df_cfg['ffn_dim'],
            dropout=df_cfg.get('dropout', 0.1),
            activation=df_cfg.get('activation', 'gelu'),
            bidirectional=True,
            norm_first=True,
            pooling='mean',
            attention_type=df_cfg.get('attention_type', 'cross'),
        )
        embed_dim = df_cfg['embed_dim']

        # Per-branch shared encoder: encoder1 and encoder2 in the DualFormer wrapper
        # are the SAME DoubleInputRegressor instance, matching CausalFM
        # create_double_input_model (line `physics_model, physics_model`).
        physics_encoder = _make_double_input_encoder(config)
        self.physics_branch = _DualBranchModel(physics_encoder, physics_encoder, df_kwargs)

        instrument_encoder = _make_double_input_encoder(config)
        self.instrument_branch = _DualBranchModel(instrument_encoder, instrument_encoder, df_kwargs)

        # Loss config (read early so we can branch architecture on objective)
        loss_cfg = config.get('Loss', {})
        self.objective = str(loss_cfg.get('objective', 'recon')).lower()
        if self.objective not in ('recon', 'simclr'):
            raise ValueError(f"Loss.objective must be 'recon' or 'simclr', got {self.objective!r}")

        # Multiplicative CNN decoder + projectors that expand pooled emb [B, D]
        # to [B, D, final_seq_len]. final_seq_len matches the CNN encoder downsampling.
        # Built for BOTH objectives: 'recon' uses it with VICReg-duality SSL; 'simclr'
        # keeps the SAME reconstruction anchor but swaps the SSL term to NT-Xent.
        cnn_args = Container(**config['CNNEncoder'])
        seq_len = config['Data']['seq_len']
        final_seq_len = seq_len // (2 ** cnn_args.num_layers)
        self.physics_projector = nn.Linear(1, final_seq_len)
        self.instrument_projector = nn.Linear(1, final_seq_len)
        self.decoder = CNNDecoder(cnn_args)
        self.project_before_decode = True

        if self.objective == 'recon':
            self.simclr_projector = None
            self.simclr_temperature = 0.5
        else:  # 'simclr' — reconstruction (above) + NT-Xent on physics emb1/emb2.
            simclr_hidden = int(loss_cfg.get('simclr_proj_hidden', 256))
            simclr_dim = int(loss_cfg.get('simclr_proj_dim', 128))
            self.simclr_temperature = float(loss_cfg.get('simclr_temperature', 0.5))
            self.simclr_projector = nn.Sequential(
                nn.Linear(embed_dim, simclr_hidden),
                nn.GELU(),
                nn.Linear(simclr_hidden, simclr_dim),
            )

        # Supervised heads
        self.physics_output_dim = config['Data'].get('output_dim', 1)
        self.num_quantiles = config['Data'].get('num_quantiles', 1)
        physics_out = self.physics_output_dim * self.num_quantiles
        self.physics_head = _Head(embed_dim, physics_out)

        num_cls = config['Data'].get('num_cls', 100)
        self.instrument_head = _Head(embed_dim, num_cls)

        self.output_dim = embed_dim

        # Loss weights
        self.lambda_reconstruction = loss_cfg.get('lambda_reconstruction', 1.0)
        self.lambda_duality = loss_cfg.get('lambda_duality', 1.0)
        self.lambda_var = loss_cfg.get('lambda_var', 1.0)
        self.lambda_cov = loss_cfg.get('lambda_cov', 0.0)
        self.lambda_simclr = loss_cfg.get('lambda_simclr', 1.0)  # weight on NT-Xent (simclr objective)
        # Explicit z_physics<->z_instrument cross-correlation penalty (the "decorr"
        # knob ported from the Hogg residual study). Added to total_loss for BOTH
        # objectives; lambda=0 is a no-op control. Acts on the two probed reps
        # (z1=physics emb1, z2=instrument emb1), draining shared (e.g. period)
        # content out of the instrument branch.
        self.lambda_decorrelation = loss_cfg.get('lambda_decorrelation', 0.0)

    def forward(self, anchor, physical=None, instrumental=None, **kwargs):
        device = anchor.device

        # Reconstruction target: std-normed flux (first channel of anchor).
        if anchor.dim() == 3 and anchor.size(1) > 1:
            anchor_for_recon = anchor[:, 0, :]
        elif anchor.dim() == 3 and anchor.size(1) == 1:
            anchor_for_recon = anchor.squeeze(1)
        else:
            anchor_for_recon = anchor

        if physical is None:
            physical = anchor
        if instrumental is None:
            instrumental = anchor

        out_physics = self.physics_branch(anchor, physical)
        out_instrument = self.instrument_branch(anchor, instrumental)

        z_physics = out_physics['emb1']
        z_instrument = out_instrument['emb1']

        # Heads on the pooled emb1 (mirrors CausalFM forward).
        pred_physics = self.physics_head(z_physics)
        pred_instrument = self.instrument_head(z_instrument)

        # ── Cross-branch decorrelation penalty (shared by both objectives) ──
        # Penalise correlation between the two probed reps z1/z2. lambda=0 -> no-op.
        if self.lambda_decorrelation > 0:
            zp_2d = z_physics.mean(dim=1) if z_physics.dim() == 3 else z_physics
            zi_2d = z_instrument.mean(dim=1) if z_instrument.dim() == 3 else z_instrument
            decorrelation_loss = self.cross_cov_decorrelation(zp_2d, zi_2d)
        else:
            decorrelation_loss = torch.zeros((), device=device)

        # ── Multiplicative reconstruction (CausalFM) — shared by both objectives ──
        # emb1 [B, D] -> [B, D, 1] -> projector -> [B, D, final_seq_len];
        # multiply elementwise, then CNNDecoder upsamples to ~seq_len.
        physics_proj = z_physics.unsqueeze(-1) if z_physics.dim() == 2 else z_physics
        instrument_proj = z_instrument.unsqueeze(-1) if z_instrument.dim() == 2 else z_instrument
        if self.project_before_decode:
            physics_proj = self.physics_projector(physics_proj)
            instrument_proj = self.instrument_projector(instrument_proj)
        tot_proj = physics_proj[:, :instrument_proj.shape[1]] * instrument_proj
        decoded = self.decoder(tot_proj)
        if decoded.dim() == 1:
            decoded = decoded.unsqueeze(0)

        target = anchor_for_recon
        if decoded.shape[-1] < target.shape[-1]:
            target = target[..., :decoded.shape[-1]]
        reconstruction_loss = F.mse_loss(decoded.float(), target.float())

        if self.objective == 'simclr':
            # SSL term = NT-Xent on physics-branch emb1 (anchor) vs emb2 (positive),
            # REPLACING the VICReg-duality SSL. Reconstruction is the shared anchor.
            z_phys_anchor = out_physics['emb1']
            z_phys_pos = out_physics['emb2']
            if z_phys_anchor.dim() == 3:
                z_phys_anchor = z_phys_anchor.mean(dim=1)
            if z_phys_pos.dim() == 3:
                z_phys_pos = z_phys_pos.mean(dim=1)
            p1 = self.simclr_projector(z_phys_anchor.float())
            p2 = self.simclr_projector(z_phys_pos.float())
            simclr_loss = self._nt_xent(p1, p2, self.simclr_temperature)
            zero = torch.tensor(0.0, device=device)
            total_loss = (
                self.lambda_reconstruction * reconstruction_loss
                + self.lambda_simclr * simclr_loss
                + self.lambda_decorrelation * decorrelation_loss
            )
            return {
                'loss': total_loss,
                'physics_loss': simclr_loss,
                'instrument_loss': zero,
                'reconstruction_loss': reconstruction_loss,
                'orthogonal_loss': zero,
                'duality_diff': zero,
                'duality_var': zero,
                'decorrelation_loss': decorrelation_loss,
                'nll_loss': zero,
                'z1': z_physics,
                'z2': z_instrument,
                'pred_physics': pred_physics,
                'pred_instrument': pred_instrument,
                'decoded': decoded,
            }

        # ── 'recon' objective: per-branch VICReg SSL ──
        # Per-branch SSL: (lambda_cov * cov + duality) / 2  (CausalFM intra_loss).
        physics_duality, p_diff, p_var = self._duality_loss(out_physics)
        instrument_duality, i_diff, i_var = self._duality_loss(out_instrument)

        p_cov = self._cov_loss(out_physics['proj1'], out_physics['proj2'])
        i_cov = self._cov_loss(out_instrument['proj1'], out_instrument['proj2'])

        physics_ssl = (self.lambda_cov * p_cov + physics_duality) / 2
        instrument_ssl = (self.lambda_cov * i_cov + instrument_duality) / 2

        total_loss = (
            physics_ssl + instrument_ssl
            + self.lambda_reconstruction * reconstruction_loss
            + self.lambda_decorrelation * decorrelation_loss
        )

        return {
            'loss': total_loss,
            'physics_loss': physics_ssl,
            'instrument_loss': instrument_ssl,
            'reconstruction_loss': reconstruction_loss,
            'orthogonal_loss': torch.tensor(0.0, device=device),
            'duality_diff': (p_diff + i_diff) / 2,
            'duality_var': (p_var + i_var) / 2,
            'decorrelation_loss': decorrelation_loss,
            'nll_loss': torch.tensor(0.0, device=device),
            'z1': z_physics,
            'z2': z_instrument,
            'pred_physics': pred_physics,
            'pred_instrument': pred_instrument,
            'decoded': decoded,
        }

    @staticmethod
    def _nt_xent(z1, z2, temperature):
        """SimCLR NT-Xent on a pair of projection batches [B, D]. In-batch negatives
        within the local rank (matches V2SimCLRModel in causalFM/src/v2_ssl.py)."""
        B = z1.shape[0]
        z = torch.cat([z1, z2], dim=0)
        z = F.normalize(z, dim=1)
        sim = torch.matmul(z, z.T) / temperature
        mask = torch.eye(2 * B, dtype=torch.bool, device=z.device)
        sim = sim.masked_fill(mask, float('-inf'))
        labels = torch.cat([torch.arange(B, 2 * B), torch.arange(B)], dim=0).to(z.device)
        return F.cross_entropy(sim, labels)

    @staticmethod
    def cross_cov_decorrelation(z1, z2, eps=1e-4):
        """MEAN squared cross-CORRELATION between two [B, D] reps, mean_ij Corr(z1_i, z2_j)^2.

        Ported verbatim from CausalAutoencoderContrastive.cross_cov_decorrelation
        (causalFM). Each feature is mean-centered + scaled to unit variance (true
        correlation -> scale-invariant), averaged over all D1*D2 cross-pairs so the
        term is bounded ~[0,1] and dimension-independent. Zero iff every z1 dim is
        uncorrelated with every z2 dim. Computed in fp32 for autocast stability."""
        z1 = z1.float()
        z2 = z2.float()
        n = z1.size(0)
        if n < 2:
            return torch.zeros((), device=z1.device)
        z1c = z1 - z1.mean(dim=0, keepdim=True)
        z2c = z2 - z2.mean(dim=0, keepdim=True)
        z1n = z1c / (z1c.std(dim=0, keepdim=True) + eps)
        z2n = z2c / (z2c.std(dim=0, keepdim=True) + eps)
        cross_corr = (z1n.t() @ z2n) / (n - 1)          # [D1, D2]
        return cross_corr.pow(2).mean()

    def _duality_loss(self, pred_dict):
        """CausalFM duality loss: <proj1, emb1> ~ <emb2, proj2> + variance hinge."""
        emb1, emb2 = pred_dict['emb1'], pred_dict['emb2']
        proj1, proj2 = pred_dict['proj1'], pred_dict['proj2']
        if proj1.dim() == 3:
            proj1 = proj1.sum(1)
            proj2 = proj2.sum(1)
            emb1 = emb1.sum(1)
            emb2 = emb2.sum(1)

        left_side = torch.sum(proj1 * emb1, dim=1)
        right_side = torch.sum(emb2 * proj2, dim=1)
        diff = left_side - right_side

        std_1 = torch.sqrt(left_side.var(dim=0) + 1e-4)
        std_2 = torch.sqrt(right_side.var(dim=0) + 1e-4)
        var_loss = torch.mean(F.relu(1.0 - std_1)) + torch.mean(F.relu(1.0 - std_2))

        diff_term = torch.mean(diff ** 2)
        total = self.lambda_duality * diff_term + self.lambda_var * var_loss
        return total, diff_term, var_loss

    @staticmethod
    def _cov_loss(x, y):
        """Off-diagonal covariance regularization (mirrors CausalFM Trainer._cov_loss)."""
        if x.dim() == 3:
            x = x.sum(1)
            y = y.sum(1)
        B, D = x.shape
        x = x - x.mean(dim=0)
        y = y - y.mean(dim=0)
        cov_x = (x.T @ x) / (B - 1)
        cov_y = (y.T @ y) / (B - 1)
        off_diag_x = cov_x.flatten()[:-1].view(D - 1, D + 1)[:, 1:].flatten()
        off_diag_y = cov_y.flatten()[:-1].view(D - 1, D + 1)[:, 1:].flatten()
        return (off_diag_x.pow(2).sum() + off_diag_y.pow(2).sum()) / D


class LatentCausalV2(nn.Module):
    """Latent-space causal factorization (TESS analog of the Hogg latent_causal model).

    Moves the causal factorization OUT of data space (CausalDualFormerV2's two encoders +
    two DualFormers) and INTO latent space: ONE unified DoubleInputRegressor encoder encodes
    the triplet; two CHEAP MLP latent branches map the pooled anchor/positive/negative
    embeddings to a physics code (z1) and an instrument code (z2); reconstruction is now of
    the ANCHOR EMBEDDING (multiplicative latent decoder over z1/z2), not the raw flux.

    Contrastive pairing mirrors the Hogg latent_causal model (in-batch NT-Xent, same as
    CausalDualFormerV2's simclr objective):
        physics:    NT-Xent(z_phys(anchor), z_phys(positive))    (positive = physical view)
        instrument: NT-Xent(z_inst(anchor), z_inst(negative))    (positive pair = instrumental view)

    One shared encoder => ~param-matched to the single-encoder vanilla SimCLR baseline
    (tess_arch_ssl_v2), ~1/3 the params of CausalDualFormerV2 (two encoders + two DualFormers).
    Probe reps z1/z2 are embed_dim-d (256), identical to CausalDualFormerV2, so the existing
    inference / linear-probe path consumes this model unchanged. Output-dict contract matches
    CausalDualFormerV2 exactly (TessCausalTrainer._compute_loss adds the supervised reg/cls).
    """

    def __init__(self, config):
        super().__init__()
        loss_cfg = config.get('Loss', {})
        embed_dim = config['DualFormer']['embed_dim']     # 256: encoder pooled-output dim & z dim

        # ── ONE unified encoder (the same DoubleInputRegressor the data-space branches use) ──
        self.encoder = _make_double_input_encoder(config)

        # ── two CHEAP MLP latent branches (kept small to param-match vanilla SimCLR) ──
        lc_cfg = config.get('LatentCausal', {})
        branch_hidden = int(lc_cfg.get('branch_hidden', embed_dim))
        latent_decoder_hidden = int(lc_cfg.get('latent_decoder_hidden', embed_dim))
        # stop-gradient on the recon target embedding (JEPA-style). Default False = plain
        # autoencoder of the embedding (contrastive terms anchor the encoder -> no collapse).
        self.detach_recon_target = bool(lc_cfg.get('detach_recon_target', False))

        self.physics_branch = self._make_branch(embed_dim, branch_hidden)
        self.instrument_branch = self._make_branch(embed_dim, branch_hidden)

        # ── multiplicative decoder reconstructing the pooled ANCHOR EMBEDDING [B, embed_dim] ──
        self.decoder = Decoder(embed_dim, latent_decoder_hidden, embed_dim)

        # ── contrastive projection heads (per branch; same dims as V2's simclr_projector) ──
        simclr_hidden = int(loss_cfg.get('simclr_proj_hidden', 256))
        simclr_dim = int(loss_cfg.get('simclr_proj_dim', 128))
        self.simclr_temperature = float(loss_cfg.get('simclr_temperature', 0.5))
        self.simclr_projector = self._make_projector(embed_dim, simclr_hidden, simclr_dim)
        self.simclr_projector_inst = self._make_projector(embed_dim, simclr_hidden, simclr_dim)

        # ── supervised heads (identical to CausalDualFormerV2) ──
        self.physics_output_dim = config['Data'].get('output_dim', 1)
        self.num_quantiles = config['Data'].get('num_quantiles', 1)
        self.physics_head = _Head(embed_dim, self.physics_output_dim * self.num_quantiles)
        num_cls = config['Data'].get('num_cls', 100)
        self.instrument_head = _Head(embed_dim, num_cls)

        self.output_dim = embed_dim

        # loss weights (same knob names as CausalDualFormerV2)
        self.lambda_reconstruction = loss_cfg.get('lambda_reconstruction', 1.0)
        self.lambda_simclr = loss_cfg.get('lambda_simclr', 1.0)
        self.lambda_decorrelation = loss_cfg.get('lambda_decorrelation', 0.0)

    @staticmethod
    def _make_branch(dim, hidden):
        return nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim), nn.LayerNorm(dim))

    @staticmethod
    def _make_projector(dim, hidden, out):
        return nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, out))

    @staticmethod
    def _pool(x):
        """DoubleInputRegressor returns (pooled[B,D], seq[B,L,D]); take the pooled vector."""
        if isinstance(x, tuple):
            x = x[0]
        if x.dim() == 3:
            x = x.mean(dim=1)
        return x

    def forward(self, anchor, physical=None, instrumental=None, **kwargs):
        device = anchor.device
        if physical is None:
            physical = anchor
        if instrumental is None:
            instrumental = anchor

        e_a = self._pool(self.encoder(anchor))
        e_p = self._pool(self.encoder(physical))
        e_n = self._pool(self.encoder(instrumental))

        z_phys = self.physics_branch(e_a)        # z1 (probe physics)
        z_inst = self.instrument_branch(e_a)     # z2 (probe instrument)
        z_phys_pos = self.physics_branch(e_p)
        z_inst_neg = self.instrument_branch(e_n)

        pred_physics = self.physics_head(z_phys)
        pred_instrument = self.instrument_head(z_inst)

        # reconstruct the pooled ANCHOR EMBEDDING from its factorized codes
        recon_e = self.decoder(z_phys, z_inst, None, None)
        target_e = e_a.detach() if self.detach_recon_target else e_a
        reconstruction_loss = F.mse_loss(recon_e.float(), target_e.float())

        phys_nt = CausalDualFormerV2._nt_xent(
            self.simclr_projector(z_phys.float()),
            self.simclr_projector(z_phys_pos.float()), self.simclr_temperature)
        inst_nt = CausalDualFormerV2._nt_xent(
            self.simclr_projector_inst(z_inst.float()),
            self.simclr_projector_inst(z_inst_neg.float()), self.simclr_temperature)
        simclr_loss = phys_nt + inst_nt

        if self.lambda_decorrelation > 0:
            decorrelation_loss = CausalDualFormerV2.cross_cov_decorrelation(z_phys, z_inst)
        else:
            decorrelation_loss = torch.zeros((), device=device)

        total_loss = (
            self.lambda_reconstruction * reconstruction_loss
            + self.lambda_simclr * simclr_loss
            + self.lambda_decorrelation * decorrelation_loss
        )
        zero = torch.tensor(0.0, device=device)
        return {
            'loss': total_loss,
            'physics_loss': phys_nt,
            'instrument_loss': inst_nt,
            'reconstruction_loss': reconstruction_loss,
            'orthogonal_loss': zero,
            'duality_diff': zero,
            'duality_var': zero,
            'decorrelation_loss': decorrelation_loss,
            'nll_loss': zero,
            'z1': z_phys,
            'z2': z_inst,
            'pred_physics': pred_physics,
            'pred_instrument': pred_instrument,
            'decoded': recon_e,
        }


class LatentCausalV2Heavy(nn.Module):
    """Latent-space causal factorization, HEAVY-BRANCH variant (TESS port of the Hogg
    `latent_causal_heavy` winner; fixes LatentCausalV2's flawed v1 topology).

    LatentCausalV2 (v1) puts the HEAVY encoder in the SHARED position and uses cheap MLP
    branches. The Hogg sweep proved this fails to disentangle: a heavy shared encoder driven
    by the physics contrastive learns instrument-invariance and DISCARDS the nuisance before
    the cheap branches ever see it (instrument NT-Xent stuck at chance, instrument-id probe
    at chance, period leak total). v2heavy FLIPS the capacity:

      - SIMPLE shared stem: a per-timestep 1x1-conv MLP, [B, C_in, T] -> [B, stem_ch, T].
        kernel_size=1 => NO temporal mixing, so it CANNOT form a period/temporal invariance,
        and it has NO pairwise loss of its own. Too simple to discard the nuisance => the
        sector signal survives into both heavy branches. (Mirrors Hogg's 592-param stem.)
      - TWO HEAVY branches, each a FULL causalFM branch = `_make_double_input_encoder`
        (DoubleInputRegressor, ~12.4M) + a DualFormer cross-attention (~6.5M), i.e. a
        `_DualBranchModel`, rebuilt with in_channels = stem_ch. The DualFormer cross-attends
        the anchor view against the paired view and emits emb1/emb2/proj1/proj2 — EXACTLY the
        structure every CausalDualFormerV2 branch has. The branch pairing keeps the latent
        causal split:
            physics    branch: cross-attend (stem(anchor), stem(positive))  -> physics code z1
            instrument branch: cross-attend (stem(anchor), stem(negative))  -> instrument code z2
      - Reconstruction of the pooled anchor STEM embedding e_a = mean_T(stem(anchor)).

    OBJECTIVE SWITCH (`Loss.objective`), the ONLY difference between the two latent sweeps —
    the architecture (stem + 2 encoder+DualFormer branches) is identical, mirroring how
    CausalDualFormerV2's simclr/dualformer share one architecture and differ only in the SSL
    term:
      - 'simclr':     per-branch NT-Xent(emb1, emb2)   (SimCLR contrastive on the dual outputs)
      - 'dualformer': per-branch causalFM duality loss  <proj1,emb1> ~ <emb2,proj2> + variance
                      hinge (+ optional off-diagonal covariance). NOT VICReg.

    With the DualFormer present each branch is ~19M at W256, so the two branches alone ~= the
    whole CausalDualFormerV2 (38.57M) — the model is param-matched to the causalFM/dualformer
    baselines at W256 with NO width bump; the simple shared stem is the only structural
    difference from data-space causalFM. z1/z2 are embed_dim-d (256, = DualFormer.embed_dim),
    so the inference + linear-probe path is unchanged. Output-dict contract matches
    CausalDualFormerV2 exactly (TessCausalTrainer._compute_loss adds the supervised
    reg(Prot/logg)/cls(sector)).
    """

    def __init__(self, config):
        super().__init__()
        loss_cfg = config.get('Loss', {})
        lc_cfg = config.get('LatentCausal', {})
        df_cfg = config['DualFormer']
        # z/projector/decoder/head dim = the DualFormer output (== embed_dim). With the
        # DualFormer present each branch is ~19M at W256, so no width bump is needed to
        # param-match the causalFM/dualformer baselines (the two branches alone ~= V2).
        embed_dim = int(df_cfg['embed_dim'])

        # objective switch — the ONLY difference between the simclr & dualformer sweeps.
        self.objective = str(loss_cfg.get('objective', 'simclr')).lower()
        if self.objective not in ('simclr', 'dualformer'):
            raise ValueError(f"Loss.objective must be 'simclr' or 'dualformer', got {self.objective!r}")

        in_ch = int(config['DoubleInputRegressor'].get('in_channels', 4))
        stem_ch = int(lc_cfg.get('stem_channels', 16))
        stem_hidden = int(lc_cfg.get('stem_hidden', 32))
        latent_decoder_hidden = int(lc_cfg.get('latent_decoder_hidden', embed_dim))
        self.detach_recon_target = bool(lc_cfg.get('detach_recon_target', False))

        # ── SIMPLE shared stem: per-timestep MLP (kernel=1 => no temporal mixing, no pairwise loss) ──
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, stem_hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(stem_hidden, stem_ch, kernel_size=1),
        )
        self.stem_ch = stem_ch

        # ── TWO HEAVY branches = encoder(stem_ch) + DualFormer cross-attention (== a causalFM
        #    branch / _DualBranchModel). Same shared-encoder-within-branch pattern as V2
        #    (encoder1 IS encoder2). df_kwargs mirror CausalDualFormerV2.__init__. ──
        df_kwargs = dict(
            input_dim=df_cfg['input_dim'],
            embed_dim=embed_dim,
            output_dim=embed_dim,
            num_layers=df_cfg['num_layers'],
            num_heads=df_cfg['num_heads'],
            ffn_dim=df_cfg['ffn_dim'],
            dropout=df_cfg.get('dropout', 0.1),
            activation=df_cfg.get('activation', 'gelu'),
            bidirectional=True,
            norm_first=True,
            pooling='mean',
            attention_type=df_cfg.get('attention_type', 'cross'),
        )
        branch_cfg = self._encoder_cfg_for_channels(config, stem_ch)
        physics_encoder = _make_double_input_encoder(branch_cfg)
        instrument_encoder = _make_double_input_encoder(branch_cfg)
        self.physics_branch = _DualBranchModel(physics_encoder, physics_encoder, df_kwargs)
        self.instrument_branch = _DualBranchModel(instrument_encoder, instrument_encoder, df_kwargs)

        # ── multiplicative decoder reconstructing the pooled anchor STEM embedding [B, stem_ch] ──
        self.decoder = Decoder(stem_ch, latent_decoder_hidden, embed_dim)

        # ── 'simclr' objective: per-branch NT-Xent projection heads (unused for 'dualformer',
        #    which reads the DualFormer's own proj1/proj2 in the duality loss) ──
        if self.objective == 'simclr':
            simclr_hidden = int(loss_cfg.get('simclr_proj_hidden', 256))
            simclr_dim = int(loss_cfg.get('simclr_proj_dim', 128))
            self.simclr_temperature = float(loss_cfg.get('simclr_temperature', 0.5))
            self.simclr_projector = self._make_projector(embed_dim, simclr_hidden, simclr_dim)
            self.simclr_projector_inst = self._make_projector(embed_dim, simclr_hidden, simclr_dim)
        else:
            self.simclr_projector = None
            self.simclr_projector_inst = None
            self.simclr_temperature = 0.5

        # ── supervised heads (identical to CausalDualFormerV2 / LatentCausalV2) ──
        self.physics_output_dim = config['Data'].get('output_dim', 1)
        self.num_quantiles = config['Data'].get('num_quantiles', 1)
        self.physics_head = _Head(embed_dim, self.physics_output_dim * self.num_quantiles)
        num_cls = config['Data'].get('num_cls', 100)
        self.instrument_head = _Head(embed_dim, num_cls)

        self.output_dim = embed_dim
        # loss weights (same knob names as CausalDualFormerV2)
        self.lambda_reconstruction = loss_cfg.get('lambda_reconstruction', 1.0)
        self.lambda_simclr = loss_cfg.get('lambda_simclr', 1.0)        # 'simclr' objective
        self.lambda_duality = loss_cfg.get('lambda_duality', 1.0)      # 'dualformer' objective
        self.lambda_var = loss_cfg.get('lambda_var', 1.0)             # 'dualformer' objective
        self.lambda_cov = loss_cfg.get('lambda_cov', 0.0)             # 'dualformer' objective
        self.lambda_decorrelation = loss_cfg.get('lambda_decorrelation', 0.0)

    @staticmethod
    def _encoder_cfg_for_channels(config, stem_ch):
        """Deep-copy the config and point the branch encoders at stem_ch input channels.
        DoubleInputRegressor is channel-disjoint (CNN gets dims1, Astro gets the rest); split
        stem_ch evenly. Safe because both sub-encoders use load_checkpoint:false (fresh init)."""
        import copy
        c = copy.deepcopy(config)
        cnn_in = stem_ch // 2
        astro_in = stem_ch - cnn_in
        c['DoubleInputRegressor']['in_channels'] = stem_ch
        c['CNNEncoder']['in_channels'] = cnn_in
        c['AstroConformer']['in_channels'] = astro_in
        return c

    @staticmethod
    def _make_projector(dim, hidden, out):
        return nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, out))

    @staticmethod
    def _pool(x):
        """DoubleInputRegressor returns (pooled[B,D], tokens[B,L,D]); take the pooled vector."""
        if isinstance(x, tuple):
            x = x[0]
        if x.dim() == 3:
            x = x.mean(dim=1)
        return x

    @staticmethod
    def _pool2d(x):
        """Collapse a [B, L, D] DualFormer output to [B, D]; pass [B, D] through."""
        return x.mean(dim=1) if x.dim() == 3 else x

    def forward(self, anchor, physical=None, instrumental=None, **kwargs):
        device = anchor.device
        if physical is None:
            physical = anchor
        if instrumental is None:
            instrumental = anchor

        s_a = self.stem(anchor)
        s_p = self.stem(physical)
        s_n = self.stem(instrumental)
        e_a = s_a.mean(dim=2)                     # pooled stem embedding [B, stem_ch] = recon target

        # Each branch cross-attends the anchor view against its paired view (DualFormer),
        # emitting emb1 (anchor side) / emb2 (paired side) / proj1 / proj2. The latent causal
        # split lives in WHICH view is paired: physics<->positive, instrument<->negative.
        out_phys = self.physics_branch(s_a, s_p)
        out_inst = self.instrument_branch(s_a, s_n)

        z_phys = self._pool2d(out_phys['emb1'])        # z1 (probe physics)
        z_inst = self._pool2d(out_inst['emb1'])        # z2 (probe instrument)

        pred_physics = self.physics_head(z_phys)
        pred_instrument = self.instrument_head(z_inst)

        recon_e = self.decoder(z_phys, z_inst, None, None)
        target_e = e_a.detach() if self.detach_recon_target else e_a
        reconstruction_loss = F.mse_loss(recon_e.float(), target_e.float())

        if self.lambda_decorrelation > 0:
            decorrelation_loss = CausalDualFormerV2.cross_cov_decorrelation(z_phys, z_inst)
        else:
            decorrelation_loss = torch.zeros((), device=device)

        zero = torch.tensor(0.0, device=device)

        if self.objective == 'simclr':
            # SSL term = per-branch NT-Xent on the DualFormer dual outputs (emb1 vs emb2).
            phys_nt = CausalDualFormerV2._nt_xent(
                self.simclr_projector(self._pool2d(out_phys['emb1']).float()),
                self.simclr_projector(self._pool2d(out_phys['emb2']).float()),
                self.simclr_temperature)
            inst_nt = CausalDualFormerV2._nt_xent(
                self.simclr_projector_inst(self._pool2d(out_inst['emb1']).float()),
                self.simclr_projector_inst(self._pool2d(out_inst['emb2']).float()),
                self.simclr_temperature)
            simclr_loss = phys_nt + inst_nt
            total_loss = (
                self.lambda_reconstruction * reconstruction_loss
                + self.lambda_simclr * simclr_loss
                + self.lambda_decorrelation * decorrelation_loss
            )
            physics_loss, instrument_loss = phys_nt, inst_nt
            duality_diff = duality_var = zero
        else:  # 'dualformer': per-branch causalFM duality loss on emb1/emb2/proj1/proj2.
            physics_duality, p_diff, p_var = CausalDualFormerV2._duality_loss(self, out_phys)
            instrument_duality, i_diff, i_var = CausalDualFormerV2._duality_loss(self, out_inst)
            p_cov = CausalDualFormerV2._cov_loss(out_phys['proj1'], out_phys['proj2'])
            i_cov = CausalDualFormerV2._cov_loss(out_inst['proj1'], out_inst['proj2'])
            physics_loss = (self.lambda_cov * p_cov + physics_duality) / 2
            instrument_loss = (self.lambda_cov * i_cov + instrument_duality) / 2
            total_loss = (
                physics_loss + instrument_loss
                + self.lambda_reconstruction * reconstruction_loss
                + self.lambda_decorrelation * decorrelation_loss
            )
            duality_diff = (p_diff + i_diff) / 2
            duality_var = (p_var + i_var) / 2

        return {
            'loss': total_loss,
            'physics_loss': physics_loss,
            'instrument_loss': instrument_loss,
            'reconstruction_loss': reconstruction_loss,
            'orthogonal_loss': zero,
            'duality_diff': duality_diff,
            'duality_var': duality_var,
            'decorrelation_loss': decorrelation_loss,
            'nll_loss': zero,
            'z1': z_phys,
            'z2': z_inst,
            'pred_physics': pred_physics,
            'pred_instrument': pred_instrument,
            'decoded': recon_e,
        }


def _jepa_act(loss_cfg):
    """JEPA projector/predictor activation from Loss.jepa_activation (default gelu)."""
    jact = str(loss_cfg.get('jepa_activation', 'gelu')).lower()
    if jact not in ('relu', 'gelu'):
        raise ValueError(f"Loss.jepa_activation must be relu|gelu, got {jact!r}")
    return nn.ReLU(inplace=True) if jact == 'relu' else nn.GELU()


class _BYOLMixin:
    """BYOL machinery shared by SingleBackboneModel and LatentCausalV2HeavyNoAttn.

    One implementation so the vanilla<->causal JEPA contrast is objective-controlled:
    both arms run EMA-target + predictor BYOL with identical loss, momentum ramp and
    update placement, and differ ONLY in structure (which modules form the online
    network, and whether an instrument branch exists alongside).

    `_build_byol` takes the online modules to mirror, so the vanilla arm mirrors its
    single backbone and the causal arm mirrors stem + physics_encoder (its physics
    path). Target params are frozen; the optimizer's requires_grad filter excludes
    them, and they are never in the autograd graph.
    """

    def _build_byol(self, feat, loss_cfg, online_named):
        jph = int(loss_cfg.get('jepa_proj_hidden', 256))
        jpd = int(loss_cfg.get('jepa_proj_dim', 128))
        # predictor hidden defaults to the projector hidden.
        jpr = int(loss_cfg.get('jepa_predictor_hidden', jph))
        # JEPA projector/predictor activation (Loss.jepa_activation: relu|gelu).
        # Default GELU; older JEPA runs used ReLU(inplace=True) and pin `jepa_activation: relu`.
        # Parameter-free, so checkpoints from either activation load unchanged.
        jact = str(loss_cfg.get('jepa_activation', 'gelu')).lower()
        if jact not in ('relu', 'gelu'):
            raise ValueError(f"Loss.jepa_activation must be relu|gelu, got {jact!r}")

        def _act():
            return nn.ReLU(inplace=True) if jact == 'relu' else nn.GELU()
        self.jepa_projector = nn.Sequential(
            nn.Linear(feat, jph), nn.BatchNorm1d(jph), _act(), nn.Linear(jph, jpd))
        self.jepa_predictor = nn.Sequential(
            nn.Linear(jpd, jpr), nn.BatchNorm1d(jpr), _act(), nn.Linear(jpr, jpd))
        pairs = []
        for name, mod in online_named:
            tgt_name = f'jepa_target_{name}'
            setattr(self, tgt_name, copy.deepcopy(mod).requires_grad_(False))
            pairs.append((name, tgt_name))
        self.jepa_target_projector = copy.deepcopy(self.jepa_projector).requires_grad_(False)
        pairs.append(('jepa_projector', 'jepa_target_projector'))
        self._byol_pairs = pairs
        self.m_base = float(loss_cfg.get('jepa_ema_momentum', 0.996))
        # m_final defaults to the base momentum: the cosine EMA ramp is off unless
        # jepa_ema_momentum_final is set (configs that want the ramp set it to 1.0).
        self.m_final = float(loss_cfg.get('jepa_ema_momentum_final', self.m_base))
        # Alternative names for the same quantities, read by the trainer's ramp guard.
        self.jepa_ema_momentum = self.jepa_ema_momentum_base = self.m_base
        self.jepa_ema_momentum_final = self.m_final
        self.jepa_symmetric = bool(loss_cfg.get('jepa_symmetric', False))
        self.lambda_jepa = float(loss_cfg.get('lambda_jepa', 1.0))
        # lambda_var 0 = pure BYOL (EMA + predictor already prevent collapse); the
        # hinge is logged either way as a free collapse monitor.
        self.lambda_var = float(loss_cfg.get('lambda_var', 0.0))
        # persistent so the ramp resumes correctly after a requeue
        self.register_buffer('_jepa_ema_step', torch.zeros((), dtype=torch.long),
                             persistent=True)
        self._jepa_ema_total_steps = None

    def set_ema_total_steps(self, n):
        """Trainer hook: total optimizer steps = len(train_loader) * num_epochs.

        Sets the horizon of the momentum cosine ramp (m_base -> m_final). A no-op
        unless BYOL is active; with m_final == m_base the ramp is off.
        """
        if getattr(self, '_is_byol', False):
            self._jepa_ema_total_steps = int(n) if n and int(n) > 0 else None

    def _current_ema_momentum(self):
        base, final, tot = self.m_base, self.m_final, self._jepa_ema_total_steps
        if final == base or not tot:
            return base
        p = min(1.0, float(self._jepa_ema_step.item()) / tot)
        self._jepa_ema_step += 1
        return final - (final - base) * (math.cos(math.pi * p) + 1.0) / 2.0

    @torch.no_grad()
    def _byol_ema_update(self):
        m = self._current_ema_momentum()
        for onl_name, tgt_name in self._byol_pairs:
            onl, tgt = getattr(self, onl_name), getattr(self, tgt_name)
            for po, pt in zip(onl.parameters(), tgt.parameters()):
                pt.mul_(m).add_(po.detach(), alpha=1 - m)
            for bo, bt in zip(onl.buffers(), tgt.buffers()):   # BN running stats too
                bt.copy_(bo)

    @staticmethod
    def _byol_loss(pred, target):
        pred = F.normalize(pred.float(), dim=-1)
        target = F.normalize(target.detach().float(), dim=-1)
        return (2 - 2 * (pred * target).sum(-1)).mean()

    @staticmethod
    def _var_hinge(z):
        """VICReg-style variance hinge, kept as a collapse monitor."""
        std = torch.sqrt(z.float().var(dim=0) + 1e-4)
        return F.relu(1.0 - std).mean()


class LatentCausalV2HeavyNoAttn(_BYOLMixin, nn.Module):
    """NO-ATTENTION variant of LatentCausalV2Heavy — drops the per-branch DualFormer entirely.

    This is the pre-refactor 25M topology (the one whose logg-supervised depth probe rose
    monotonically to logg R^2 0.35, beating the vanilla ceiling), made width-scalable. The
    layer-wise probes showed the DualFormer cross-attention is the logg KILLER: with it,
    logg-supervised recovers only ~0.09 (vs 0.33 here); the Astroconformer makes the signal
    non-linearly-decodable and it's the CONFORMER MIXER inside the encoder — NOT cross-attention
    — that restores it. So we keep stem + heavy DoubleInputRegressor (CNN + Astro + Conformer
    mixer) and read z = the POOLED MIXER-OUTPUT tokens directly; no DualFormer.

      - SIMPLE shared stem: per-timestep 1x1-conv MLP [B, C_in, T] -> [B, stem_ch, T] (no mixing).
      - TWO HEAVY branches, each a `_make_double_input_encoder` rebuilt for in_channels=stem_ch.
        Each branch is applied to a single view (NOT cross-attention):
            physics    z1 = pool(encoder_phys(stem(anchor)));   z1_pos = pool(encoder_phys(stem(positive)))
            instrument z2 = pool(encoder_inst(stem(anchor)));    z2_neg = pool(encoder_inst(stem(negative)))
      - SSL = per-branch SimCLR NT-Xent: physics(z1, z1_pos) pulls together same-star crops;
        instrument(z2, z2_neg) pulls anchor to its NEGATIVE (the instrument-invariance pairing,
        mirroring the data-space causal split).
      - Reconstruction of the pooled anchor stem embedding e_a = mean_T(stem(anchor)).

    z dim = the encoder output_dim (= CNNEncoder.output_dim, e.g. 304 -> scale to hit ~35M via
    `encoder_dims` / `num_layers`). OBJECTIVE SWITCH (`Loss.objective`), like LatentCausalV2Heavy:
      - 'simclr'    : per-branch NT-Xent(z_anchor, z_paired) on the pooled mixer tokens.
      - 'dualformer': per-branch scalar duality <A z1, z1> ~ <B z2, z2> + variance hinge (+ optional
                      cov), applied to the SAME pooled mixer tokens. The duality needs only the two
                      views and two linear projections A, B -- NOT the cross-attention. The soft
                      single-scalar constraint is deliberate: it coexists with the recon / causal
                      split / supervised heads instead of forcing full-vector view collapse the way
                      a hard VICReg/BYOL invariance would. Reuses CausalDualFormerV2._duality_loss /
                      _cov_loss verbatim (unbound), so the shared DualFormer code is untouched.
    Output-dict contract matches CausalDualFormerV2 / LatentCausalV2Heavy exactly, so trainer +
    infer + depth-probe (--arch latent_causal) are unchanged.
    """

    def __init__(self, config):
        super().__init__()
        loss_cfg = config.get('Loss', {})
        lc_cfg = config.get('LatentCausal', {})
        self.objective = str(loss_cfg.get('objective', 'simclr')).lower()
        if self.objective not in ('simclr', 'dualformer', 'vicreg', 'jepa', 'byol'):
            raise ValueError(
                "Loss.objective must be 'simclr'|'dualformer'|'vicreg'|'jepa'|'byol', "
                f"got {self.objective!r}")
        # 'byol' is the OBJECTIVE-CONTROLLED counterpart of SingleBackboneModel's
        # baseline_mode='jepa': the physics branch runs the SAME BYOL as the vanilla
        # arm (shared _BYOLMixin -- EMA target + predictor, identical loss, ramp and
        # update placement), while the instrument branch keeps NT-Xent (it is only a
        # nuisance certificate). Use it when the vanilla<->causal JEPA contrast must
        # isolate STRUCTURE. 'jepa' is the older, EMA-free per-branch predictor +
        # variance hinge and is left byte-identical so its checkpoints still load.

        in_ch = int(config['DoubleInputRegressor'].get('in_channels', 4))
        stem_ch = int(lc_cfg.get('stem_channels', 16))
        stem_hidden = int(lc_cfg.get('stem_hidden', 32))
        self.detach_recon_target = bool(lc_cfg.get('detach_recon_target', False))
        # use_stem=False is the apples-to-apples ARCHITECTURE CONTROL: drop the shared
        # latent stem so the two heavy branches consume the RAW light curve directly
        # (data-space), identical to the latent model in every other respect (same heavy
        # CNN+Astro+Conformer branches, NO DualFormer). Isolates the stem's latent-
        # embedding effect (latent vs no-stem) without the DualFormer confound that
        # separates this topology from the vanilla causalFM. Default True = unchanged.
        self.use_stem = bool(lc_cfg.get('use_stem', True))

        if self.use_stem:
            # ── SIMPLE shared stem (identical to LatentCausalV2Heavy) ──
            self.stem = nn.Sequential(
                nn.Conv1d(in_ch, stem_hidden, kernel_size=1),
                nn.GELU(),
                nn.Conv1d(stem_hidden, stem_ch, kernel_size=1),
            )
            branch_ch = stem_ch
        else:
            # ── NO-STEM control: branches see the raw input; recon target = pooled raw ──
            self.stem = nn.Identity()
            branch_ch = in_ch
        self.stem_ch = branch_ch   # recon-target channel dim (= raw in_ch when no stem)

        # ── Witness feed: the instrument
        # branch additionally sees the per-(sector, healpix) common-mode template
        # concatenated as extra input channels — [anchor ‖ template] — so z_inst
        # can represent the anchor's OWN systematics component (CPM-in-latent-
        # space). Physics branch untouched. Raw-space only: with a shared stem the
        # two branches could not take different channel counts, so witness
        # requires use_stem=False (our nostem arms). 0 = baseline, byte-identical.
        self.witness_channels = int(lc_cfg.get('witness_channels', 0))
        if self.witness_channels > 0 and self.use_stem:
            raise ValueError(
                'LatentCausal.witness_channels > 0 requires use_stem: false '
                '(the shared stem cannot serve branches with different in_channels)')
        self._witness_warned = False

        # ── TWO HEAVY branches = bare DoubleInputRegressor (NO DualFormer) ──
        branch_cfg = LatentCausalV2Heavy._encoder_cfg_for_channels(config, branch_ch)
        self.physics_encoder = _make_double_input_encoder(branch_cfg)
        inst_cfg = (LatentCausalV2Heavy._encoder_cfg_for_channels(
                        config, branch_ch + self.witness_channels)
                    if self.witness_channels > 0 else branch_cfg)
        self.instrument_encoder = _make_double_input_encoder(inst_cfg)
        embed_dim = int(self.physics_encoder.output_dim)   # pooled mixer-output dim (= encoder_dim)
        self.output_dim = embed_dim

        # ── multiplicative decoder reconstructing the pooled anchor STEM embedding [B, branch_ch] ──
        latent_decoder_hidden = int(lc_cfg.get('latent_decoder_hidden', embed_dim))
        self.decoder = Decoder(branch_ch, latent_decoder_hidden, embed_dim)

        # ── SSL projection heads, per objective ──
        #   'simclr'    : per-branch NT-Xent MLP projectors (anchor vs paired view).
        #   'dualformer': per-branch pair of LINEAR (no-bias) duality projections A, B, mirroring
        #                 DualFormer.projection_heads. The scalar duality <A z1, z1> ~ <B z2, z2>
        #                 needs only the two views + two projections -- the two heads supply the
        #                 asymmetry the two cross-attention directions used to. (Building heads only
        #                 for the active objective keeps the simclr state_dict byte-identical to the
        #                 pre-change class => existing simclr checkpoints load unchanged.)
        self.simclr_temperature = float(loss_cfg.get('simclr_temperature', 0.5))
        # Default every SSL head to None; build only the active objective's heads so each
        # objective's state_dict stays minimal and existing checkpoints load unchanged.
        self.simclr_projector = self.simclr_projector_inst = None
        self.duality_proj_phys = self.duality_proj_inst = None
        self.jepa_predictor_phys = self.jepa_predictor_inst = None
        self._is_byol = (self.objective == 'byol')
        self._byol_pairs = []
        if self.objective == 'byol':
            # physics branch -> BYOL; instrument branch -> NT-Xent (unchanged).
            simclr_hidden = int(loss_cfg.get('simclr_proj_hidden', 256))
            simclr_dim = int(loss_cfg.get('simclr_proj_dim', 128))
            self.simclr_projector_inst = LatentCausalV2Heavy._make_projector(
                embed_dim, simclr_hidden, simclr_dim)
            # The online physics path is stem -> physics_encoder -> pool, so the EMA
            # target mirrors BOTH (the stem is shared with the instrument branch, but
            # only its physics-side copy is frozen here). use_stem=False -> Identity,
            # which deep-copies to a no-param module.
            self._build_byol(embed_dim, loss_cfg,
                             [('stem', self.stem),
                              ('physics_encoder', self.physics_encoder)])
        elif self.objective == 'simclr':
            simclr_hidden = int(loss_cfg.get('simclr_proj_hidden', 256))
            simclr_dim = int(loss_cfg.get('simclr_proj_dim', 128))
            self.simclr_projector = LatentCausalV2Heavy._make_projector(embed_dim, simclr_hidden, simclr_dim)
            self.simclr_projector_inst = LatentCausalV2Heavy._make_projector(embed_dim, simclr_hidden, simclr_dim)
        elif self.objective == 'dualformer':
            self.duality_proj_phys = nn.ModuleList(
                [nn.Linear(embed_dim, embed_dim, bias=False) for _ in range(2)])
            self.duality_proj_inst = nn.ModuleList(
                [nn.Linear(embed_dim, embed_dim, bias=False) for _ in range(2)])
        elif self.objective == 'jepa':
            # JEPA predictor: z_anchor -> z_hat_paired in the SAME embedding space.
            # 2-layer MLP per branch; no EMA target (target is stop-grad in forward).
            # Mirrors multimodal_alignment/alignment/options/jepa.py::_build_predictor.
            jepa_hidden = int(loss_cfg.get('jepa_predictor_hidden', embed_dim * 2))

            def _pred():
                return nn.Sequential(
                    nn.Linear(embed_dim, jepa_hidden), nn.GELU(),
                    nn.Linear(jepa_hidden, embed_dim))
            self.jepa_predictor_phys = _pred()
            self.jepa_predictor_inst = _pred()
        # 'vicreg' builds NO SSL heads -- the inv/var/cov terms apply directly on z.

        # ── supervised heads ──
        self.physics_output_dim = config['Data'].get('output_dim', 1)
        self.num_quantiles = config['Data'].get('num_quantiles', 1)
        self.physics_head = _Head(embed_dim, self.physics_output_dim * self.num_quantiles)
        num_cls = config['Data'].get('num_cls', 100)
        self.instrument_head = _Head(embed_dim, num_cls)

        # loss weights (same knob names as the other latent models)
        self.lambda_reconstruction = loss_cfg.get('lambda_reconstruction', 1.0)
        self.lambda_simclr = loss_cfg.get('lambda_simclr', 1.0)        # 'simclr' objective
        self.lambda_duality = loss_cfg.get('lambda_duality', 1.0)      # 'dualformer' objective
        self.lambda_var = loss_cfg.get('lambda_var', 1.0)             # 'dualformer' var hinge / vicreg / jepa
        self.lambda_cov = loss_cfg.get('lambda_cov', 0.0)             # 'dualformer' / vicreg covariance
        self.lambda_invariance = loss_cfg.get('lambda_invariance', 25.0)  # 'vicreg'/'jepa' invariance
        self.lambda_decorrelation = loss_cfg.get('lambda_decorrelation', 0.0)
        # Task 2: which parts of the physics branch see the degraded view
        self.aug_scope = (config.get('NoiseAug', {}) or {}).get(
            'scope', 'contrastive_only')
        # Weak manifold regularization (graph-Laplacian smoothness over fixed
        # physical labels, nn/smoothness.py) on the PHYSICS BRANCH ONLY — the labels
        # are physical coordinates, so the prior belongs to z_phys; z_inst must stay
        # free to encode the instrument. A missing/disabled `Smooth` block makes this
        # a plain zero added to the total, i.e. the baseline arms stay bit-identical
        # (SmoothnessTerm holds no parameters, so the state_dict is untouched).
        self.smooth = SmoothnessTerm(config.get('Smooth'))
        if self.smooth:
            print(f"[smooth] (physics branch) {self.smooth!r}", flush=True)
        # Scale anchor for the smoothness term under a contrastive objective.
        # Only active when Loss.lambda_var/lambda_cov > 0, so every existing
        # simclr config (both 0.0) is bit-identical. NB lambda_var DEFAULTS to 1.0
        # in this class, so a simclr config must set lambda_var: 0.0 explicitly.
        self.vicreg_measure = str(loss_cfg.get('vicreg_measure', 'sample'))
        if self.vicreg_measure not in ('sample', 'uniform'):
            raise ValueError(f"vicreg_measure={self.vicreg_measure!r}")

    def forward(self, anchor, physical=None, instrumental=None,
                anchor_phys=None, physical_phys=None,
                anchor_witness=None, instrumental_witness=None,
                smooth_ref=None, **kwargs):
        """anchor_phys / physical_phys: brightness-degraded copies of the two
        physics-branch views (Task 2). When given, the physics CONTRASTIVE term
        is computed on them while the instrument branch keeps the clean views -
        loss-level scoping, so the imposed noise-level invariance constrains
        only the physics branch. With `aug_scope='physics_branch'` the
        supervised head and the reconstruction also run off the degraded anchor;
        the default keeps them on the clean one, which is the literal reading of
        "the noised views enter ONLY the physics-branch contrastive term".

        anchor_witness / instrumental_witness: per-(sector, healpix) common-mode
        templates for the two instrument-branch views (witness_channels > 0).
        Concatenated channel-wise onto THAT BRANCH's inputs only. Missing
        witnesses fall back to zeros (warn-once) so witness-unaware callers
        (e.g. plain feature extraction) still run; training passes them always.
        """
        device = anchor.device
        if physical is None:
            physical = anchor
        if instrumental is None:
            instrumental = anchor

        s_a = self.stem(anchor)
        s_p = self.stem(physical if physical_phys is None else physical_phys)
        s_n = self.stem(instrumental)
        e_a = s_a.mean(dim=2)                       # pooled stem embedding [B, stem_ch] = recon target

        # instrument-branch inputs: [view ‖ witness template] when witness-fed
        i_a, i_n = s_a, s_n
        if self.witness_channels > 0:
            if anchor_witness is None:
                if not self._witness_warned:
                    print('[witness] WARNING: witness_channels > 0 but no '
                          'anchor_witness passed — instrument branch runs on '
                          'ZERO templates (expected only for witness-unaware '
                          'extraction, never in training)', flush=True)
                    self._witness_warned = True
                anchor_witness = anchor.new_zeros(
                    anchor.shape[0], self.witness_channels, anchor.shape[2])
            if instrumental_witness is None:
                instrumental_witness = anchor_witness
            i_a = torch.cat([s_a, anchor_witness], dim=1)
            i_n = torch.cat([s_n, instrumental_witness], dim=1)

        # heavy encoders applied per view; z = pooled mixer-output tokens (NO cross-attention).
        z_phys = LatentCausalV2Heavy._pool(self.physics_encoder(s_a))       # z1 (probe physics)
        z_inst = LatentCausalV2Heavy._pool(self.instrument_encoder(i_a))    # z2 (probe instrument)
        z_phys_pos = LatentCausalV2Heavy._pool(self.physics_encoder(s_p))
        z_inst_neg = LatentCausalV2Heavy._pool(self.instrument_encoder(i_n))

        # the degraded anchor feeds the physics contrastive term only
        z_phys_ssl = z_phys
        if anchor_phys is not None:
            z_phys_ssl = LatentCausalV2Heavy._pool(
                self.physics_encoder(self.stem(anchor_phys)))
            if getattr(self, 'aug_scope', 'contrastive_only') == 'physics_branch':
                z_phys = z_phys_ssl        # head + recon + probe features too

        pred_physics = self.physics_head(z_phys)
        pred_instrument = self.instrument_head(z_inst)

        recon_e = self.decoder(z_phys, z_inst, None, None)
        target_e = e_a.detach() if self.detach_recon_target else e_a
        reconstruction_loss = F.mse_loss(recon_e.float(), target_e.float())

        if self.lambda_decorrelation > 0:
            decorrelation_loss = CausalDualFormerV2.cross_cov_decorrelation(z_phys, z_inst)
        else:
            decorrelation_loss = torch.zeros((), device=device)

        zero = torch.tensor(0.0, device=device)
        if self.objective == 'simclr':
            phys_nt = CausalDualFormerV2._nt_xent(
                self.simclr_projector(z_phys_ssl.float()),
                self.simclr_projector(z_phys_pos.float()), self.simclr_temperature)
            inst_nt = CausalDualFormerV2._nt_xent(
                self.simclr_projector_inst(z_inst.float()),
                self.simclr_projector_inst(z_inst_neg.float()), self.simclr_temperature)
            physics_loss, instrument_loss = phys_nt, inst_nt
            total_loss = (
                self.lambda_reconstruction * reconstruction_loss
                + self.lambda_simclr * (phys_nt + inst_nt)
                + self.lambda_decorrelation * decorrelation_loss
            )
            duality_diff = duality_var = zero
        elif self.objective == 'vicreg':
            # VICReg on the SAME view pairings as the causal split (physics: anchor<->positive,
            # instrument: anchor<->negative). Non-contrastive: invariance MSE pulls the pair
            # together; variance hinge + off-diagonal covariance prevent collapse / redundancy
            # (no in-batch negatives). Math = multimodal_alignment .../option_c.py::_vicreg_loss.
            # SVICReg: density-normalized statistics when vicreg_measure='uniform',
            # using the SAME in-batch kernel density the alpha=1 smoothness graph
            # normalizes by (one density estimate for the whole objective).
            _wv = None
            if self.vicreg_measure == 'uniform':
                _wv, _vm = uniform_measure_weights(smooth_ref, eps=self.smooth.eps)
            if _wv is not None:
                p_inv, p_var, p_cov = self._vicreg_terms(
                    z_phys_ssl[_vm].float(), z_phys_pos[_vm].float(), _wv)
                i_inv, i_var, i_cov = self._vicreg_terms(
                    z_inst[_vm].float(), z_inst_neg[_vm].float(), _wv)
            else:
                p_inv, p_var, p_cov = self._vicreg_terms(z_phys_ssl.float(), z_phys_pos.float())
                i_inv, i_var, i_cov = self._vicreg_terms(z_inst.float(), z_inst_neg.float())
            physics_loss = (self.lambda_invariance * p_inv
                            + self.lambda_var * p_var + self.lambda_cov * p_cov)
            instrument_loss = (self.lambda_invariance * i_inv
                               + self.lambda_var * i_var + self.lambda_cov * i_cov)
            total_loss = (
                self.lambda_reconstruction * reconstruction_loss
                + physics_loss + instrument_loss
                + self.lambda_decorrelation * decorrelation_loss
            )
            duality_diff = (p_inv + i_inv) / 2     # monitor: invariance MSE
            duality_var = (p_var + i_var) / 2      # monitor: variance hinge (collapse alarm)
        elif self.objective == 'byol':
            # Physics branch = BYOL, identical to the vanilla arm (same _BYOLMixin):
            # the online net predicts the EMA-TARGET embedding of the same star's
            # other-sector view. Instrument branch keeps NT-Xent over the naive
            # instrument pair. Direction is asymmetric (predict the positive from the
            # anchor) = the cross-prediction lever.
            if self.training and torch.is_grad_enabled():
                self._byol_ema_update()
            paired_raw = physical if physical_phys is None else physical_phys
            p_pred = self.jepa_predictor(self.jepa_projector(z_phys_ssl.float()))
            with torch.no_grad():
                t_emb = LatentCausalV2Heavy._pool(
                    self.jepa_target_physics_encoder(self.jepa_target_stem(paired_raw)))
                t_proj = self.jepa_target_projector(t_emb.float())
            p_inv = self._byol_loss(p_pred, t_proj)
            if self.jepa_symmetric:
                r_pred = self.jepa_predictor(self.jepa_projector(z_phys_pos.float()))
                with torch.no_grad():
                    a_raw = anchor if anchor_phys is None else anchor_phys
                    r_emb = LatentCausalV2Heavy._pool(
                        self.jepa_target_physics_encoder(self.jepa_target_stem(a_raw)))
                    r_proj = self.jepa_target_projector(r_emb.float())
                p_inv = 0.5 * (p_inv + self._byol_loss(r_pred, r_proj))
            p_var = self._var_hinge(p_pred)
            physics_loss = self.lambda_jepa * p_inv + self.lambda_var * p_var
            instrument_loss = CausalDualFormerV2._nt_xent(
                self.simclr_projector_inst(z_inst.float()),
                self.simclr_projector_inst(z_inst_neg.float()), self.simclr_temperature)
            total_loss = (
                self.lambda_reconstruction * reconstruction_loss
                + physics_loss + instrument_loss
                + self.lambda_decorrelation * decorrelation_loss
            )
            duality_diff = p_inv      # monitor: BYOL invariance
            duality_var = p_var       # monitor: variance hinge (collapse alarm)
        elif self.objective == 'jepa':
            # JEPA: predict the STOP-GRAD paired-view embedding from the anchor embedding via a
            # per-branch predictor MLP (no EMA target). physics: predict positive from anchor;
            # instrument: predict negative from anchor. A variance hinge on the online embeddings
            # guards against EMA-free collapse (set Loss.lambda_var: 0 for pure BYOL-style JEPA).
            p_pred = self.jepa_predictor_phys(z_phys_ssl.float())
            i_pred = self.jepa_predictor_inst(z_inst.float())
            p_inv = F.mse_loss(p_pred, z_phys_pos.detach().float())
            i_inv = F.mse_loss(i_pred, z_inst_neg.detach().float())
            _, p_var, _ = self._vicreg_terms(z_phys.float(), z_phys_pos.float())
            _, i_var, _ = self._vicreg_terms(z_inst.float(), z_inst_neg.float())
            physics_loss = self.lambda_invariance * p_inv + self.lambda_var * p_var
            instrument_loss = self.lambda_invariance * i_inv + self.lambda_var * i_var
            total_loss = (
                self.lambda_reconstruction * reconstruction_loss
                + physics_loss + instrument_loss
                + self.lambda_decorrelation * decorrelation_loss
            )
            duality_diff = (p_inv + i_inv) / 2     # monitor: prediction MSE
            duality_var = (p_var + i_var) / 2      # monitor: variance hinge (collapse alarm)
        else:  # 'dualformer': scalar duality + cov on the pooled mixer tokens (NO cross-attention).
            # Same view pairing as the simclr branch / data-space causal split:
            #   physics    branch: (anchor, positive)   instrument branch: (anchor, negative)
            # emb1 = anchor side (= the probed z), emb2 = paired side; proj1/proj2 = linear A/B.
            out_phys = {'emb1': z_phys_ssl, 'emb2': z_phys_pos,
                        'proj1': self.duality_proj_phys[0](z_phys_ssl),
                        'proj2': self.duality_proj_phys[1](z_phys_pos)}
            out_inst = {'emb1': z_inst, 'emb2': z_inst_neg,
                        'proj1': self.duality_proj_inst[0](z_inst),
                        'proj2': self.duality_proj_inst[1](z_inst_neg)}
            physics_duality, p_diff, p_var = CausalDualFormerV2._duality_loss(self, out_phys)
            instrument_duality, i_diff, i_var = CausalDualFormerV2._duality_loss(self, out_inst)
            p_cov = CausalDualFormerV2._cov_loss(out_phys['proj1'], out_phys['proj2'])
            i_cov = CausalDualFormerV2._cov_loss(out_inst['proj1'], out_inst['proj2'])
            physics_loss = (self.lambda_cov * p_cov + physics_duality) / 2
            instrument_loss = (self.lambda_cov * i_cov + instrument_duality) / 2
            total_loss = (
                physics_loss + instrument_loss
                + self.lambda_reconstruction * reconstruction_loss
                + self.lambda_decorrelation * decorrelation_loss
            )
            duality_diff = (p_diff + i_diff) / 2
            duality_var = (p_var + i_var) / 2

        # ── VICReg scale anchor on the probed physics embedding ──
        # Under `objective: simclr` these are OFF by default (lambda 0.0). Turned
        # on, they pin per-dimension std >= 1 so the smoothness term below can be
        # FAME's verbatim Dirichlet energy instead of a batch-standardized proxy.
        # 'uniform' reweights the statistics by 1/q from the SAME in-batch kernel
        # density the alpha=1 graph normalizes by.
        var_loss = cov_loss = zero
        if self.objective == 'simclr' and (self.lambda_var > 0 or self.lambda_cov > 0):
            _w = None
            if self.vicreg_measure == 'uniform':
                _w, _wv = uniform_measure_weights(smooth_ref, eps=self.smooth.eps)
                if _w is not None:
                    v_, c_ = LatentCausalV2HeavyNoAttn._var_cov(z_phys[_wv].float(), _w)
                else:
                    v_, c_ = LatentCausalV2HeavyNoAttn._var_cov(z_phys.float())
            else:
                v_, c_ = LatentCausalV2HeavyNoAttn._var_cov(z_phys.float())
            var_loss, cov_loss = v_, c_
            total_loss = total_loss + self.lambda_var * var_loss + self.lambda_cov * cov_loss
            duality_var = var_loss          # collapse alarm in the standard slot

        # Weak manifold regularization on the CLEAN, probed physics embedding —
        # the same z_phys the hybrid arm's supervised head reads, so the two
        # regimes differ in the TERM and nothing else. Inert (exact zero, no
        # grad) when the batch carries no reference labels.
        smoothness_loss, smooth_diag = self.smooth(z_phys, smooth_ref)
        total_loss = total_loss + self.smooth.weight * smoothness_loss

        return {
            'loss': total_loss,
            'physics_loss': physics_loss,
            'instrument_loss': instrument_loss,
            'reconstruction_loss': reconstruction_loss,
            'orthogonal_loss': zero,
            'duality_diff': duality_diff,
            'duality_var': duality_var,
            'decorrelation_loss': decorrelation_loss,
            'smoothness_loss': smoothness_loss.detach() if torch.is_tensor(smoothness_loss) else smoothness_loss,
            'z_std': z_phys.detach().float().std(dim=0).mean(),
            'nll_loss': zero,
            'z1': z_phys,
            'z2': z_inst,
            'pred_physics': pred_physics,
            'pred_instrument': pred_instrument,
            'decoded': recon_e,
            **smooth_diag,
        }

    @staticmethod
    def _off_diag(x):
        """Flattened off-diagonal elements of a square matrix (VICReg covariance)."""
        n = x.shape[0]
        return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

    @staticmethod
    def _var_cov(z, w=None):
        """VICReg variance hinge + covariance penalty on a SINGLE embedding.

        This is the scale anchor L_smooth needs. NT-Xent acts on the PROJECTOR
        output through a cosine and leaves ||z|| entirely free, so an
        unnormalized Dirichlet energy on z is minimized by shrinking z --
        collapse, rewarded. The hinge pins per-dimension std >= 1 and is EXACTLY
        INERT above that (relu(1 - std) = 0), so in the healthy regime it costs
        nothing and only engages if the embedding actually starts to contract.

        ``w`` [N] (summing to 1) makes the statistics density-normalized, i.e.
        computed under the UNIFORM measure rather than the sampling measure —
        FAME's ``vicreg_measure: 'uniform'``. That is the same correction alpha=1
        applies to the graph, so with both on, the whole objective is consistent
        about which measure it is estimating under. w=None reproduces the plain
        batch statistics bit-for-bit.

        Math identical to multimodal_alignment/.../option_c.py::_vicreg_loss
        (both the unweighted and the w-weighted branches).
        """
        N, D = z.shape
        off = LatentCausalV2HeavyNoAttn._off_diag
        if w is None:
            std = torch.sqrt(z.var(dim=0) + 1e-4)
            zc = z - z.mean(dim=0)
            cov_m = (zc.T @ zc) / max(N - 1, 1)
        else:
            # No (N-1) Bessel factor: the weights already sum to 1. Matches FAME.
            wv = (w.to(z.dtype) / w.sum().clamp_min(1e-12)).unsqueeze(1)
            mu = (wv * z).sum(dim=0)
            zc = z - mu
            cov_m = zc.T @ (wv * zc)
            std = torch.sqrt(cov_m.diagonal() + 1e-4)
        var = F.relu(1.0 - std).mean()
        cov = off(cov_m).pow(2).sum() / D
        return var, cov

    @staticmethod
    def _vicreg_terms(z_a, z_b, w=None):
        """Canonical VICReg invariance / variance / covariance on a positive pair [N, D].
        Math identical to multimodal_alignment/alignment/options/option_c.py::_vicreg_loss,
        including its w-weighted branch.

        ``w`` [N] (renormalised here) makes the variance/covariance statistics
        density-normalized, i.e. estimated under the UNIFORM measure rather than
        the sampling measure — FAME's ``vicreg_measure: 'uniform'``, and the same
        correction alpha=1 applies to the smoothness graph, so with both on the
        whole objective is consistent about which measure it estimates under.
        The INVARIANCE term is never weighted (FAME does not weight it either).
        w=None reproduces the batch statistics bit-for-bit.

        The weighted covariance carries no (N-1) Bessel factor — the weights
        already sum to 1 — which differs from the unweighted path by N/(N-1).
        """
        N, D = z_a.shape
        inv = F.mse_loss(z_a, z_b)
        off = LatentCausalV2HeavyNoAttn._off_diag
        if w is None:
            std_a = torch.sqrt(z_a.var(dim=0) + 1e-4)
            std_b = torch.sqrt(z_b.var(dim=0) + 1e-4)
            za = z_a - z_a.mean(dim=0)
            zb = z_b - z_b.mean(dim=0)
            cov_a = (za.T @ za) / max(N - 1, 1)
            cov_b = (zb.T @ zb) / max(N - 1, 1)
        else:
            wv = (w.to(z_a.dtype) / w.sum().clamp_min(1e-12)).unsqueeze(1)
            za = z_a - (wv * z_a).sum(dim=0)
            zb = z_b - (wv * z_b).sum(dim=0)
            cov_a = za.T @ (wv * za)
            cov_b = zb.T @ (wv * zb)
            std_a = torch.sqrt(cov_a.diagonal() + 1e-4)
            std_b = torch.sqrt(cov_b.diagonal() + 1e-4)
        var = (F.relu(1.0 - std_a).mean() + F.relu(1.0 - std_b).mean()) / 2
        cov = (off(cov_a).pow(2).sum() / D + off(cov_b).pow(2).sum() / D) / 2
        return inv, var, cov


class TraitJepaModel(nn.Module):
    """TraitJEPA: latent-factorization certificate for the CROSS-SECTOR-shared
    correlated nuisance (supersedes NoiseJepaModel's input-space design).

    DIAGNOSIS. Every causal arm certifies the sector-specific common mode with
    same-sector negatives — all fail, because the binding nuisance is the
    STAR-BOUND susceptibility trait: shared BETWEEN the same star's sectors, so
    it sits inside the physics pair and CA promotes it (testbed P1). Stage 0
    proved a different-star pair cannot certify it (star-conditional, theta~90
    in any global basis). The certificate must catch content that is
    (i) cross-sector-shared like physics but (ii) instrument-coupled unlike
    physics. (ii) needs instrument-side information: the witness template T
    (per sector x healpix common-mode shape), processed JOINTLY and NONLINEARLY
    with the star's curve x — P3b: the bilinear trait response beta*t*g has
    zero linear cross-view covariance, so no x-only branch can see it.

    ARCHITECTURE (nostem latentCausal family, param-matched ~35.5M like the
    witness arm; NO stem, raw inputs):
      physics tower: enc_p(x [4,T]) -> pool -> z_phys (304)   [probe feature]
      trait tower:   enc_t([x||T] [8,T]) -> pool -> LINEAR BOTTLENECK ->
                     z_trait (16; the factor-model trait is ~1-D per star, so
                     tiny capacity is principled and cannot swallow physics)

    OBJECTIVES:
      1. trait certificate = cross-sector JEPA on the trait tower:
         q_tt(z_trait(x_A||T_A)) predicts sg(EMA trait tower(x_B||T_B)).
         The only content stable across two DIFFERENT instrument realizations
         of the same star, extractable from the (x,T) joint channel at 16 dims,
         is how the star responds to the instrument — the trait.
      2. physics JEPA with EXPLAINING-AWAY ROUTING (the cleaning; replaces
         subtraction/orthogonality): the prediction of the sector-B target is
         ADDITIVE over branches, zhat = q_p(g_p(z_phys_A)) + q_t(z_trait_A),
         loss = BYOL(zhat, sg(EMA g_p(EMA enc_p(x_B)))). Cross-sector content
         the trait route explains stops exerting gradient pressure on z_phys —
         content is ROUTED, not deleted; no hard constraint (ld100 record), no
         input subtraction (manifestation differs per star; here the trait code
         is computed from the anchor itself). Same competition mechanism as the
         round-1 witness recon win, lifted into the JEPA prediction.
      3. multiplicative recon competition (lineage): Decoder(z_phys,
         expand(z_trait)) reconstructs the pooled raw anchor e_a [B,4] —
         second routing pathway (the one with empirical support).

    Output contract matches the family: z1 = z_phys, z2 = z_trait,
    physics_loss = physics JEPA, instrument_loss = trait JEPA,
    reconstruction_loss = recon, duality_diff/var = physics JEPA / var alarm.
    Witness kwargs: anchor_witness (T_A) and physical_witness (T_B) — the
    dataset emits both; missing witnesses fall back to zeros warn-once
    (witness-unaware extraction only)."""

    def __init__(self, config):
        super().__init__()
        loss_cfg = config.get('Loss', {})
        tj_cfg = config.get('TraitJepa', {}) or {}
        lc_cfg = config.get('LatentCausal', {}) or {}
        in_ch = int(config['DoubleInputRegressor'].get('in_channels', 4))
        self.witness_channels = int(lc_cfg.get('witness_channels', 4))
        self._witness_warned = False

        branch_cfg = LatentCausalV2Heavy._encoder_cfg_for_channels(config, in_ch)
        self.physics_encoder = _make_double_input_encoder(branch_cfg)
        trait_cfg = LatentCausalV2Heavy._encoder_cfg_for_channels(
            config, in_ch + self.witness_channels)
        self.trait_encoder = _make_double_input_encoder(trait_cfg)
        embed_dim = int(self.physics_encoder.output_dim)
        self.output_dim = embed_dim
        self.trait_dim = int(tj_cfg.get('trait_dim', 16))
        self.trait_bottleneck = nn.Linear(embed_dim, self.trait_dim)

        # ── physics JEPA heads (BYOL projector/predictor family) ──
        ph = int(loss_cfg.get('jepa_proj_hidden', 256))
        pdim = int(loss_cfg.get('jepa_proj_dim', 128))
        self.jepa_projector = nn.Sequential(
            nn.Linear(embed_dim, ph), nn.BatchNorm1d(ph), _jepa_act(loss_cfg),
            nn.Linear(ph, pdim),
        )
        pred_hidden = int(loss_cfg.get('jepa_predictor_hidden', ph))
        self.jepa_predictor = nn.Sequential(
            nn.Linear(pdim, pred_hidden), nn.BatchNorm1d(pred_hidden), _jepa_act(loss_cfg),
            nn.Linear(pred_hidden, pdim),
        )
        # trait ROUTE into the physics prediction (the explaining-away term).
        # ZERO-INIT last layer: routing contributes nothing at step 0 and
        # phases in as the trait certificate trains.
        self.trait_route = nn.Sequential(
            nn.Linear(self.trait_dim, pred_hidden), nn.GELU(),
            nn.Linear(pred_hidden, pdim),
        )
        nn.init.zeros_(self.trait_route[-1].weight)
        nn.init.zeros_(self.trait_route[-1].bias)
        # trait JEPA predictor (16-d BYOL)
        tt_hidden = int(tj_cfg.get('trait_pred_hidden', 64))
        self.trait_predictor = nn.Sequential(
            nn.Linear(self.trait_dim, tt_hidden), nn.GELU(),
            nn.Linear(tt_hidden, self.trait_dim),
        )

        # ── EMA targets: physics tower + projector, trait tower + bottleneck ──
        self.jepa_target_backbone = copy.deepcopy(self.physics_encoder)
        self.jepa_target_projector = copy.deepcopy(self.jepa_projector)
        self.target_trait_encoder = copy.deepcopy(self.trait_encoder)
        self.target_trait_bottleneck = copy.deepcopy(self.trait_bottleneck)
        for mod in (self.jepa_target_backbone, self.jepa_target_projector,
                    self.target_trait_encoder, self.target_trait_bottleneck):
            for p in mod.parameters():
                p.requires_grad_(False)
        self.jepa_ema_momentum = float(loss_cfg.get('jepa_ema_momentum', 0.996))

        # ── multiplicative recon competition (lineage Decoder) ──
        self.trait_to_latent = nn.Linear(self.trait_dim, embed_dim)
        latent_decoder_hidden = int(lc_cfg.get('latent_decoder_hidden', embed_dim))
        self.decoder = Decoder(in_ch, latent_decoder_hidden, embed_dim)

        self.lambda_jepa = float(loss_cfg.get('lambda_jepa', 1.0))
        self.lambda_trait = float(tj_cfg.get('lambda_trait', 1.0))
        self.lambda_reconstruction = float(loss_cfg.get('lambda_reconstruction', 1.0))
        self.lambda_var = float(loss_cfg.get('lambda_var', 0.0))

    @staticmethod
    def _pool(o):
        f = o[0] if isinstance(o, tuple) else o
        return f.mean(dim=1) if f.dim() == 3 else f

    @staticmethod
    def _byol_loss(pred, target):
        p = F.normalize(pred.float(), dim=-1)
        t = F.normalize(target.float(), dim=-1)
        return (2.0 - 2.0 * (p * t).sum(dim=-1)).mean()

    def _witness_or_zeros(self, x, witness):
        if witness is None:
            if not self._witness_warned:
                print('[trait-jepa] WARNING: no witness template passed — trait '
                      'tower runs on ZERO templates (expected only for '
                      'witness-unaware extraction, never in training)', flush=True)
                self._witness_warned = True
            witness = x.new_zeros(x.shape[0], self.witness_channels, x.shape[2])
        return witness

    def trait_code(self, x, witness):
        """z_trait for one view: bottleneck(pool(enc_t([x || T])))."""
        t = self._witness_or_zeros(x, witness)
        return self.trait_bottleneck(
            self._pool(self.trait_encoder(torch.cat([x, t], dim=1))).float())

    @torch.no_grad()
    def _ema_update(self):
        m = self.jepa_ema_momentum
        for onl, tgt in ((self.physics_encoder, self.jepa_target_backbone),
                         (self.jepa_projector, self.jepa_target_projector),
                         (self.trait_encoder, self.target_trait_encoder),
                         (self.trait_bottleneck, self.target_trait_bottleneck)):
            for po, pt in zip(onl.parameters(), tgt.parameters()):
                pt.mul_(m).add_(po.detach(), alpha=1.0 - m)
            for bo, bt in zip(onl.buffers(), tgt.buffers()):
                bt.copy_(bo)

    def forward(self, anchor, physical=None, instrumental=None,
                anchor_witness=None, physical_witness=None, **kwargs):
        device = anchor.device
        zero = torch.zeros((), device=device)
        x = anchor.float()
        e_a = x.mean(dim=2)                                    # [B, in_ch] recon target

        z_phys = self._pool(self.physics_encoder(x))           # z1 (probe physics)
        z_trait = self.trait_code(x, anchor_witness)           # z2 (16-d certificate)

        recon = self.decoder(z_phys.float(), self.trait_to_latent(z_trait), None, None)
        reconstruction_loss = F.mse_loss(recon.float(), e_a)

        jepa_loss = trait_loss = duality_var = zero
        if physical is not None:
            if self.training and torch.is_grad_enabled():
                self._ema_update()
            x_b = physical.float()
            with torch.no_grad():
                target_p = self.jepa_target_projector(
                    self._pool(self.jepa_target_backbone(x_b)).float())
                t_b = self._witness_or_zeros(x_b, physical_witness)
                target_t = self.target_trait_bottleneck(
                    self._pool(self.target_trait_encoder(
                        torch.cat([x_b, t_b], dim=1))).float())
            # explaining-away routing: additive prediction over the two branches
            pred = (self.jepa_predictor(self.jepa_projector(z_phys.float()))
                    + self.trait_route(z_trait))
            jepa_loss = self._byol_loss(pred, target_p)
            trait_loss = self._byol_loss(self.trait_predictor(z_trait), target_t)
            duality_var = F.relu(1.0 - torch.sqrt(z_phys.float().var(dim=0) + 1e-4)).mean()

        loss = (self.lambda_jepa * jepa_loss
                + self.lambda_trait * trait_loss
                + self.lambda_reconstruction * reconstruction_loss
                + self.lambda_var * duality_var)

        return {
            'loss': loss,
            'physics_loss': jepa_loss,
            'instrument_loss': trait_loss,
            'reconstruction_loss': reconstruction_loss,
            'orthogonal_loss': zero,
            'duality_diff': jepa_loss.detach() if jepa_loss.requires_grad else jepa_loss,
            'duality_var': duality_var.detach() if duality_var.requires_grad else duality_var,
            'decorrelation_loss': zero,
            'nll_loss': zero,
            'z1': z_phys,
            'z2': z_trait,
            'pred_physics': None,
            'pred_instrument': None,
            'decoded': recon,
        }


class NoiseJepaModel(nn.Module):
    """NoiseJEPA: physics JEPA + two-head nuisance certificate + input-space cleaning.

    The third arm of the CP program:

      PHYSICS branch = byte-identical to the vanilla-JEPA arm (SingleBackboneModel
        baseline_mode='jepa'): W448 backbone -> projector -> predictor, BYOL loss
        against EMA-target embeddings of the same star's OTHER-sector view,
        anchor->other-sector direction only. The ONLY change: it consumes the
        CLEANED anchor (below), so vanilla-JEPA vs NoiseJEPA isolates the
        noise-removal step exactly.

      NUISANCE branch = the double certificate (P3d: a cert built from one
        ranking inherits that ranking's blindness; the union over two rankings is
        regime-agnostic). Encoder over nuisance pairs (partner = different star,
        SAME sector, >24 deg, Tmag-matched — shares ONLY the sector common mode)
        with TWO heads of maximally separated whitening power:
          (a) contrastive head: NT-Xent(z_n(anchor), z_n(partner)) — correlation-
              ranked (p~1), the CCA analog;
          (b) prediction head = a DECODER to input space, trained to predict the
              PARTNER's light curve from the anchor's nuisance code — covariance-
              ranked in RAW data space (p=0), the cross-cov-SVD analog. Only the
              shared component is predictable, so decoder(z_n(x)) is a per-star
              estimate of x's own common-mode/systematics component (CPM logic).

      CLEANING = input-space subtraction: x_clean = x - decoder(z_n(x)).detach().
        Input-space because the testbed showed input deflation works where latent
        conditioning fails; LEARNED and STAR-CONDITIONAL because Stage 0 showed a
        global linear certificate cannot see the star-conditional trait (theta~90
        in any global basis) — the nuisance encoder sees the anchor's own LC, so
        its estimate is conditioned on the star. detach() => physics gradients
        never touch the nuisance branch: it is trained by its two heads alone (no
        ld100-style adversarial stripping of sector-timescale physics). The
        decoder's LAST LAYER IS ZERO-INIT, so cleaning phases in smoothly as the
        certificate trains (subtraction is exactly 0 at step 0).

    Probe contract: z1 = pooled physics_backbone(anchor_clean) (the physics rep),
    z2 = pooled noise_encoder(anchor) (the certificate rep). Both depend only on
    the anchor — no partner needed at inference. Trainer/infer output-dict keys:
    physics_loss = JEPA, instrument_loss = nuisance NT-Xent, reconstruction_loss
    = partner-prediction MSE, duality_diff/var = JEPA loss / variance alarm.
    """

    def __init__(self, config):
        super().__init__()
        loss_cfg = config.get('Loss', {})
        nj_cfg = config.get('NoiseJepa', {}) or {}
        feat = int(config['DoubleInputRegressor']['feature_dim'])
        in_ch = int(config['DoubleInputRegressor'].get('in_channels', 4))
        seq_len = int(config['Data'].get('seq_len', 1000))
        self.in_ch, self.seq_len = in_ch, seq_len

        # ── physics branch: backbone + JEPA heads, mirroring SingleBackboneModel jepa ──
        self.physics_backbone = _make_double_input_encoder(config)
        ph = int(loss_cfg.get('jepa_proj_hidden', 256))
        pdim = int(loss_cfg.get('jepa_proj_dim', 128))
        self.jepa_projector = nn.Sequential(
            nn.Linear(feat, ph), nn.BatchNorm1d(ph), _jepa_act(loss_cfg),
            nn.Linear(ph, pdim),
        )
        pred_hidden = int(loss_cfg.get('jepa_predictor_hidden', ph))
        self.jepa_predictor = nn.Sequential(
            nn.Linear(pdim, pred_hidden), nn.BatchNorm1d(pred_hidden), _jepa_act(loss_cfg),
            nn.Linear(pred_hidden, pdim),
        )
        self.jepa_target_backbone = copy.deepcopy(self.physics_backbone)
        self.jepa_target_projector = copy.deepcopy(self.jepa_projector)
        for p in self.jepa_target_backbone.parameters():
            p.requires_grad_(False)
        for p in self.jepa_target_projector.parameters():
            p.requires_grad_(False)
        self.jepa_ema_momentum = float(loss_cfg.get('jepa_ema_momentum', 0.996))
        self.jepa_symmetric = bool(loss_cfg.get('jepa_symmetric', False))

        # ── nuisance branch: encoder (same W448 family) + two heads ──
        self.noise_encoder = _make_double_input_encoder(config)
        n_hidden = int(nj_cfg.get('proj_hidden', 256))
        n_dim = int(nj_cfg.get('proj_dim', 128))
        self.noise_projector = nn.Sequential(          # head (a): contrastive
            nn.Linear(feat, n_hidden), nn.BatchNorm1d(n_hidden), nn.ReLU(inplace=True),
            nn.Linear(n_hidden, n_dim),
        )
        self.noise_temperature = float(nj_cfg.get('temperature', 0.5))
        dec_hidden = int(nj_cfg.get('decoder_hidden', 1024))
        self.noise_decoder = nn.Sequential(            # head (b): predict partner LC
            nn.Linear(feat, dec_hidden), nn.GELU(),
            nn.Linear(dec_hidden, in_ch * seq_len),
        )
        # zero-init the decoder output => noise estimate == 0 at step 0, so the
        # physics branch starts on the RAW anchor and cleaning phases in as the
        # certificate trains (no warmup schedule plumbing needed).
        nn.init.zeros_(self.noise_decoder[-1].weight)
        nn.init.zeros_(self.noise_decoder[-1].bias)
        self.subtract_noise = bool(nj_cfg.get('subtract', True))

        # loss weights
        self.lambda_jepa = float(loss_cfg.get('lambda_jepa', 1.0))
        self.lambda_var = float(loss_cfg.get('lambda_var', 0.0))
        self.lambda_noise_nt = float(nj_cfg.get('lambda_contrastive', 1.0))
        self.lambda_noise_pred = float(nj_cfg.get('lambda_predictive', 1.0))

        self.output_dim = feat

    @staticmethod
    def _pool(o):
        f = o[0] if isinstance(o, tuple) else o
        return f.mean(dim=1) if f.dim() == 3 else f

    @staticmethod
    def _byol_loss(pred, target):
        """BYOL regression loss 2 - 2*cos on l2-normalized vectors (scale-free)."""
        p = F.normalize(pred.float(), dim=-1)
        t = F.normalize(target.float(), dim=-1)
        return (2.0 - 2.0 * (p * t).sum(dim=-1)).mean()

    @torch.no_grad()
    def _jepa_ema_update(self):
        """Same rule/placement as SingleBackboneModel._jepa_ema_update."""
        m = self.jepa_ema_momentum
        for onl, tgt in ((self.physics_backbone, self.jepa_target_backbone),
                         (self.jepa_projector, self.jepa_target_projector)):
            for po, pt in zip(onl.parameters(), tgt.parameters()):
                pt.mul_(m).add_(po.detach(), alpha=1.0 - m)
            for bo, bt in zip(onl.buffers(), tgt.buffers()):
                bt.copy_(bo)

    def _noise_estimate(self, z_n):
        """Decoder head: nuisance code -> input-space common-mode estimate."""
        return self.noise_decoder(z_n.float()).view(-1, self.in_ch, self.seq_len)

    def clean(self, x):
        """x - detached common-mode estimate (identity when subtract=False).
        Anchor-only — the inference path (infer_v2) calls this + physics_backbone."""
        z_n = self._pool(self.noise_encoder(x))
        est = self._noise_estimate(z_n)
        x_clean = x - est.detach() if self.subtract_noise else x
        return x_clean, z_n, est

    def forward(self, anchor, physical=None, instrumental=None,
                noise_partner=None, **kwargs):
        device = anchor.device
        zero = torch.zeros((), device=device)

        # nuisance code + cleaning for the anchor (grads flow to the nuisance
        # branch ONLY through its own heads below — cleaning is detached).
        anchor_clean, z_nuis, noise_est = self.clean(anchor.float())
        z = self._pool(self.physics_backbone(anchor_clean))     # z1 (probe physics)

        loss = zero
        jepa_loss = duality_var = zero
        if physical is not None:
            if self.training and torch.is_grad_enabled():
                self._jepa_ema_update()
            with torch.no_grad():                    # clean the positive too
                z_np = self._pool(self.noise_encoder(physical.float()))
                positive_clean = (physical.float() - self._noise_estimate(z_np)
                                  if self.subtract_noise else physical.float())
                target = self.jepa_target_projector(
                    self._pool(self.jepa_target_backbone(positive_clean)).float())
            pred_a = self.jepa_predictor(self.jepa_projector(z.float()))
            jepa_loss = self._byol_loss(pred_a, target)
            if self.jepa_symmetric:
                zp = self._pool(self.physics_backbone(positive_clean))
                pred_p = self.jepa_predictor(self.jepa_projector(zp.float()))
                with torch.no_grad():
                    target_a = self.jepa_target_projector(
                        self._pool(self.jepa_target_backbone(anchor_clean.detach())).float())
                jepa_loss = 0.5 * (jepa_loss + self._byol_loss(pred_p, target_a))
            duality_var = F.relu(1.0 - torch.sqrt(z.float().var(dim=0) + 1e-4)).mean()
            loss = loss + self.lambda_jepa * jepa_loss + self.lambda_var * duality_var

        nt_loss = pred_mse = zero
        if noise_partner is not None:
            partner = noise_partner.float()
            z_nuis_p = self._pool(self.noise_encoder(partner))
            nt_loss = CausalDualFormerV2._nt_xent(
                self.noise_projector(z_nuis.float()),
                self.noise_projector(z_nuis_p.float()), self.noise_temperature)
            # anchor -> partner direction ONLY (covariance ranking is asymmetric;
            # partner variance never enters this direction's ranking).
            pred_mse = F.mse_loss(noise_est.float(), partner)
            loss = loss + (self.lambda_noise_nt * nt_loss
                           + self.lambda_noise_pred * pred_mse)

        return {
            'loss': loss,
            'physics_loss': jepa_loss,
            'instrument_loss': nt_loss,
            'reconstruction_loss': pred_mse,
            'orthogonal_loss': zero,
            'duality_diff': jepa_loss.detach() if jepa_loss.requires_grad else jepa_loss,
            'duality_var': duality_var.detach() if duality_var.requires_grad else duality_var,
            'decorrelation_loss': zero,
            'nll_loss': zero,
            'z1': z,
            'z2': z_nuis,
            'pred_physics': None,
            'pred_instrument': None,
            'decoded': noise_est,
        }


# ──────────────────────────────────────────────────────────────
# CausalDualFormerFaithful: byte-faithful causalFM port at 512-dim.
# ──────────────────────────────────────────────────────────────
# Differences from CausalDualFormerV2:
#   • The DoubleInputRegressor here does NOT apply a Conformer mixer / RoPE
#     after the CNN+Astroconformer concat — it just returns the concatenated
#     token sequence. This matches causalFM/nn/models.py:DoubleInputRegressor
#     forward(), where `physics_model.mixer = ...` is *attached but unused*.
#   • Same shared-encoder-within-branch pattern as V2 (encoder1 IS encoder2 in
#     _DualBranchModel) — verified faithful to causalFM's create_double_input_model.
#   • Sized to 512-dim (vs V2's 512 — same; vs causalFM's 256).
#   • CNN skip-connections are inherited from MultiDESA's CNNEncoder (already
#     present, used inside ConvBlock when in_channels != out_channels).


class _FaithfulDoubleInputEncoder(nn.Module):
    """Faithful port of causalFM/nn/models.py:DoubleInputRegressor.

    Two channel-disjoint encoders (CNN + Astroconformer) processed in parallel,
    concatenated along the *time* dim, with NO Conformer mixer / RoPE on top —
    mirroring causalFM's actual forward path (mixer/rope are dead code there).
    """

    def __init__(self, encoder1, encoder2, args):
        super().__init__()
        self.encoder1 = encoder1   # CNN
        self.encoder2 = encoder2   # Astroconformer
        self.dims1 = encoder1.in_channels
        self.stacked_input = getattr(args, 'stacked_input', True)
        self.output_dim = encoder1.output_dim + encoder2.output_dim

    def forward(self, x1, x2=None):
        # Channel split when stacked_input: last dims1 channels → CNN, rest → Astro
        if self.stacked_input and (x2 is None):
            x1, x2 = x1[:, -self.dims1:, :], x1[:, :-self.dims1, :]
        z1 = self.encoder1(x1)
        if isinstance(z1, tuple):
            z1 = z1[0]
        z2 = self.encoder2(x2)
        if isinstance(z2, tuple):
            z2 = z2[0]
        if z1.dim() == 3 and z2.dim() == 2:
            z2 = z2.unsqueeze(1)
        elif z1.dim() == 2 and z2.dim() == 3:
            z1 = z1.unsqueeze(1)
        x = torch.cat([z1.nan_to_num(0), z2.nan_to_num(0)], dim=1)
        # Return (out, x) tuple to match the [1]-indexing in _DualBranchModel.forward.
        # `out` would be a regressor-Identity in causalFM; we just return x twice.
        return x, x


def _make_faithful_encoder(config):
    """Build a `_FaithfulDoubleInputEncoder` from the per-section configs.

    Mirrors causalFM/src/causal_tess.py:_make_encoder for `approach='double_input'`,
    minus the (dead-code) mixer / rope attachment.
    """
    cnn_args = Container(**config['CNNEncoder'])
    astro_args = Container(**config['AstroConformer'])
    dir_args = Container(**config['DoubleInputRegressor'])

    cnn = CNNEncoder(cnn_args)
    astro = Astroconformer(astro_args)
    astro = init_model(astro, astro_args)

    return _FaithfulDoubleInputEncoder(cnn, astro, dir_args)


class SingleBackboneModel(_BYOLMixin, nn.Module):
    """Param-matched single-backbone baseline (SSL / Supervised / Hybrid).

    Uses the SAME DoubleInputRegressor encoder primitive as CausalDualFormerV2
    (`_make_double_input_encoder`) but WITHOUT the dual-branch split / DualFormer
    mixer. To param-match the ~38M dual-branch causal models the encoder width is
    scaled up in the config (W=448; arch_sweep `_large` recipe) — i.e. identical
    architecture family, bigger dim. Mirrors scripts/infer_baselines.py classes so
    the trained weights probe identically (z_backbone = mean-pooled encoder out).

    `Data.baseline_mode` in {'ssl','supervised','hybrid','jepa','jepa_hybrid','vicreg'}:
      ssl         -> NT-Xent(anchor, positive) only       (use_physics_supervised: False)
      supervised  -> regression head on anchor only       (use_physics_supervised: True)
      hybrid      -> NT-Xent + regression head            (use_physics_supervised: True)
      jepa        -> BYOL: EMA target + predictor, cross-sector prediction, no head
      jepa_hybrid -> BYOL + regression head               (use_physics_supervised: True)
      vicreg      -> VICReg(anchor, positive) on z DIRECTLY: invariance MSE +
                     variance hinge + off-diagonal covariance, no projector and no
                     in-batch negatives. This is the UNIFIED-EMBEDDING control for
                     LatentCausalV2HeavyNoAttn(objective='vicreg') -- same objective,
                     same view pairing, one embedding instead of a phys/inst split.
                     With Loss.vicreg_measure='uniform' the var/cov statistics are
                     density-normalized (1/q) and with a Smooth block the pair
                     becomes SVICReg = smoothed VICReg.

    NB the two 'JEPA's in this repo are NOT the same objective: this one is BYOL
    (EMA target network + predictor, lambda_var 0), while
    LatentCausalV2HeavyNoAttn(objective='jepa') is a per-branch predictor onto a
    stop-grad paired embedding with a variance hinge and NO EMA. A vanilla<->causal
    JEPA contrast therefore mixes structure with JEPA flavor - state the caveat
    (LatentCausalV2HeavyNoAttn(objective='byol') is the objective-matched causal arm).

    'jepa' is the CP (predict) counterpart of 'ssl' (CA/align) on the SAME data and
    backbone — the objective is the ONLY delta vs the ssl arm. Motivated by the
    phase diagnostic (analysis/phase_diagnostic_sector.py): TESS-sector sits in the
    "CP only" quadrant (Δ_CA=0.92<1<Δ_CP=1.23), i.e. alignment promotes the shared
    star-bound nuisance (ν̂ 0.90→0.98 in the vanilla-ssl embedding) while a
    covariance-ranked prediction objective should not. Online path: backbone →
    jepa_projector → jepa_predictor; target path: EMA copies of backbone+projector
    (no grads, momentum-updated at the start of each training forward = post-step
    of the previous iteration). Loss = 2−2·cos(pred(anchor), EMA-target(positive)),
    ANCHOR SECTOR → OTHER SECTOR only by default (the CP ranking is asymmetric —
    partner variance never enters the anchor→partner direction; set
    Loss.jepa_symmetric: true to average both directions). No stop-grad-only
    SimSiam variant: the EMA target is what licenses lambda_var: 0 (pure BYOL);
    duality_var still reports the VICReg variance hinge as a collapse ALARM, and
    Loss.lambda_var > 0 turns it into a penalty without code changes.
    Probe features are unchanged: z = pooled ONLINE backbone(anchor), and
    self.projector stays None so infer_v2's SingleBackboneModel branch reads
    z_physics = z_backbone exactly as for the ssl arm. The EMA copies double the
    state_dict size but add ZERO trainable capacity (optimizer filters
    requires_grad); the online encoder is byte-identically the W448 ssl backbone.

    Returns the SAME output-dict contract as CausalDualFormerV2 so the existing
    Trainer / _compute_loss / metric buffers consume it unchanged. The supervised
    regression loss itself is added by Trainer._compute_loss from `pred_physics`.
    """

    def __init__(self, config):
        super().__init__()
        self.backbone = _make_double_input_encoder(config)
        feat = int(config['DoubleInputRegressor']['feature_dim'])
        loss_cfg = config.get('Loss', {})
        self.baseline_mode = str(config['Data'].get('baseline_mode', 'ssl')).lower()
        if self.baseline_mode not in ('ssl', 'supervised', 'hybrid', 'jepa',
                                      'jepa_hybrid', 'vicreg'):
            raise ValueError(f"Data.baseline_mode must be ssl|supervised|hybrid|jepa|"
                             f"jepa_hybrid|vicreg, got {self.baseline_mode!r}")
        self._is_vicreg = self.baseline_mode == 'vicreg'
        # VICReg weights, same knob names and defaults as the causal class so the
        # two arms are configured identically.
        self.lambda_invariance = float(loss_cfg.get('lambda_invariance', 25.0))
        self.simclr_temperature = float(loss_cfg.get('simclr_temperature', 0.5))
        self._is_jepa = self.baseline_mode in ('jepa', 'jepa_hybrid')

        # 'vicreg' deliberately builds NO projector: the terms act on z itself,
        # exactly as LatentCausalV2HeavyNoAttn(objective='vicreg') does, and
        # scripts/infer_*.py read `z_backbone` when `projector is None`.
        if self.baseline_mode in ('ssl', 'hybrid'):
            ph = int(loss_cfg.get('simclr_proj_hidden', 256))
            pdim = int(loss_cfg.get('simclr_proj_dim', 128))
            self.projector = nn.Sequential(
                nn.Linear(feat, ph), nn.BatchNorm1d(ph), nn.ReLU(inplace=True),
                nn.Linear(ph, pdim),
            )
        else:
            # NOTE: kept None under the jepa modes on purpose - scripts/infer_*.py
            # read `z_backbone` when `projector is None`, which is what the probe wants.
            self.projector = None

        # ── BYOL / JEPA head stack (baseline_mode: jepa | jepa_hybrid) ──
        # Online: projector + predictor. Target: EMA copies of backbone+projector with
        # NO predictor (the predictor asymmetry is what prevents collapse). Built only
        # under the jepa modes, so ssl/supervised/hybrid state_dicts stay byte-identical.
        self._is_byol = self._is_jepa
        if self._is_jepa:
            self._build_byol(feat, loss_cfg, [('backbone', self.backbone)])
        else:
            self.jepa_projector = self.jepa_predictor = None
            self.jepa_target_backbone = self.jepa_target_projector = None
            self._byol_pairs = []

        if self.baseline_mode in ('supervised', 'hybrid', 'jepa_hybrid'):
            out_dim = (int(config['Data'].get('output_dim', 1))
                       * int(config['Data'].get('num_quantiles', 1)))
            self.physics_head = nn.Sequential(
                nn.Linear(feat, feat // 2), nn.GELU(), nn.Dropout(0.1),
                nn.Linear(feat // 2, out_dim),
            )
        else:
            self.physics_head = None

        # Task 2 (brightness-degradation invariance): which parts of the single
        # backbone see the degraded view. Same knob/semantics as
        # LatentCausalV2HeavyNoAttn - 'contrastive_only' keeps the supervised head
        # and the probed z on the CLEAN anchor.
        self.aug_scope = (config.get('NoiseAug', {}) or {}).get(
            'scope', 'contrastive_only')
        # Which POSITIVE the degraded anchor is paired with. Default: the DEGRADED
        # positive (physical_phys) for every SSL/JEPA/VICReg term, the same pairing the
        # causal physics branch uses on both sides; NoiseAug.single_backbone_clean_positive:
        # true pairs the degraded anchor with the CLEAN positive instead.
        self.clean_positive = bool((config.get('NoiseAug', {}) or {}).get(
            'single_backbone_clean_positive', False))

        # Weak manifold regularization (nn/smoothness.py) on the single backbone
        # embedding -- the vanilla analogue of the causal arm's z_phys, and the
        # same z the probe reads. Disabled/absent `Smooth` block => plain zero.
        self.smooth = SmoothnessTerm(config.get('Smooth'))
        if self.smooth:
            print(f"[smooth] {self.smooth!r}", flush=True)
        # See LatentCausalV2HeavyNoAttn: scale anchor for the smoothness term.
        # Off unless Loss.lambda_var/lambda_cov > 0.
        self.lambda_var = float(loss_cfg.get('lambda_var', 0.0))
        self.lambda_cov = float(loss_cfg.get('lambda_cov', 0.0))
        self.vicreg_measure = str(loss_cfg.get('vicreg_measure', 'sample'))
        if self.vicreg_measure not in ('sample', 'uniform'):
            raise ValueError(f"vicreg_measure={self.vicreg_measure!r}")

        self.output_dim = feat

        # Reconstruction control (is the Kepler gain the split or the recon
        # loss?): the SAME Decoder and target as the no-stem causal arm
        # (LatentCausalV2HeavyNoAttn, use_stem false) - pooled raw anchor [B, C_in]
        # from z, fed to both decoder inputs since there is one embedding. Opt-in, so
        # the existing configs (lambda_reconstruction 1.0, never used here) and their
        # checkpoints are unchanged.
        self.decoder = None
        if bool(loss_cfg.get('single_backbone_recon', False)):
            self.lambda_reconstruction = float(loss_cfg.get('lambda_reconstruction', 1.0))
            in_ch = int(config['DoubleInputRegressor'].get('in_channels', 4))
            hidden = int(config.get('LatentCausal', {}).get('latent_decoder_hidden', feat))
            self.decoder = Decoder(in_ch, hidden, feat)

    @staticmethod
    def _pool(o):
        f = o[0] if isinstance(o, tuple) else o
        return f.mean(dim=1) if f.dim() == 3 else f

    def forward(self, anchor, physical=None, instrumental=None,
                anchor_phys=None, physical_phys=None, smooth_ref=None, **kwargs):
        """anchor_phys / physical_phys: brightness-degraded copies of the two views
        (Task 2). The single backbone has no physics/instrument split, so the
        degraded views feed the SSL/JEPA term and — under the default
        aug_scope='contrastive_only' — the supervised head and the probed z stay on
        the CLEAN anchor. Validation never passes them (the dataset builds them for
        the train split only).
        """
        device = anchor.device
        zero = torch.zeros((), device=device)
        z = self._pool(self.backbone(anchor))            # [B, feat] = z_backbone

        # the degraded anchor feeds the SSL/JEPA term only
        z_ssl = z
        if anchor_phys is not None:
            z_ssl = self._pool(self.backbone(anchor_phys))
            if getattr(self, 'aug_scope', 'contrastive_only') == 'physics_branch':
                z = z_ssl                                # head + probe features too
        paired = (physical if (physical_phys is None or self.clean_positive)
                  else physical_phys)

        ssl_loss = zero
        inv_term = zero
        var_term = zero
        loss = zero
        if self._is_jepa and paired is not None:
            # BYOL: the online net predicts the EMA-target embedding of the SAME star's
            # other-sector view. Direction is asymmetric (predict the positive from the
            # anchor) = the cross-prediction lever; jepa_symmetric averages both ways.
            if self.training and torch.is_grad_enabled():
                self._byol_ema_update()
            pred = self.jepa_predictor(self.jepa_projector(z_ssl.float()))
            with torch.no_grad():
                tgt = self.jepa_target_projector(
                    self._pool(self.jepa_target_backbone(paired)).float())
            inv_term = self._byol_loss(pred, tgt)
            if self.jepa_symmetric:
                zp_online = self._pool(self.backbone(paired))
                pred_r = self.jepa_predictor(self.jepa_projector(zp_online.float()))
                with torch.no_grad():
                    tgt_r = self.jepa_target_projector(
                        self._pool(self.jepa_target_backbone(anchor_phys
                                                             if anchor_phys is not None
                                                             else anchor)).float())
                inv_term = 0.5 * (inv_term + self._byol_loss(pred_r, tgt_r))
            # Collapse-alarm hinge on the online anchor embedding z (as in
            # NoiseJepa/TraitJepa) rather than on the predictor output (the causal 'byol' arm).
            # Only the logged duality_var differs while Loss.lambda_var = 0 (every
            # existing jepa config); it becomes a loss change if lambda_var > 0.
            var_term = self._var_hinge(z)
            ssl_loss = self.lambda_jepa * inv_term + self.lambda_var * var_term
            loss = loss + ssl_loss
        elif self._is_vicreg and paired is not None:
            # VICReg on the SAME view pairing as the causal arm's physics branch
            # (anchor <-> other-sector positive). Non-contrastive: the invariance
            # MSE pulls the pair together while the variance hinge and the
            # off-diagonal covariance prevent collapse / redundancy, so unlike
            # NT-Xent this objective PINS the embedding scale -- which is what
            # lets the smoothness term below be FAME's verbatim Dirichlet energy.
            zp = self._pool(self.backbone(paired))
            _w = None
            if self.vicreg_measure == 'uniform':
                _w, _vm = uniform_measure_weights(smooth_ref, eps=self.smooth.eps)
            if _w is not None:
                inv_term, var_term, cov_term = LatentCausalV2HeavyNoAttn._vicreg_terms(
                    z_ssl[_vm].float(), zp[_vm].float(), _w)
            else:
                inv_term, var_term, cov_term = LatentCausalV2HeavyNoAttn._vicreg_terms(
                    z_ssl.float(), zp.float())
            ssl_loss = (self.lambda_invariance * inv_term
                        + self.lambda_var * var_term
                        + self.lambda_cov * cov_term)
            loss = loss + ssl_loss
        elif self.projector is not None and paired is not None:
            zp = self._pool(self.backbone(paired))
            ssl_loss = CausalDualFormerV2._nt_xent(
                self.projector(z_ssl.float()), self.projector(zp.float()),
                self.simclr_temperature)
            loss = loss + ssl_loss

        pred_physics = self.physics_head(z.float()) if self.physics_head is not None else None

        reconstruction_loss = zero
        if self.decoder is not None:
            reconstruction_loss = F.mse_loss(self.decoder(z, z, None, None).float(),
                                             anchor.mean(dim=2).float())
            loss = loss + self.lambda_reconstruction * reconstruction_loss

        # VICReg scale anchor on the probed embedding — see
        # LatentCausalV2HeavyNoAttn. Off by default (lambda 0.0).
        var_term_vc = cov_term_vc = zero
        if (not self._is_jepa and not self._is_vicreg
                and (self.lambda_var > 0 or self.lambda_cov > 0)):
            _w = None
            if self.vicreg_measure == 'uniform':
                _w, _wv = uniform_measure_weights(smooth_ref, eps=self.smooth.eps)
            if _w is not None:
                var_term_vc, cov_term_vc = LatentCausalV2HeavyNoAttn._var_cov(z[_wv].float(), _w)
            else:
                var_term_vc, cov_term_vc = LatentCausalV2HeavyNoAttn._var_cov(z.float())
            loss = loss + self.lambda_var * var_term_vc + self.lambda_cov * cov_term_vc
            var_term = var_term_vc

        # Weak manifold regularization on the CLEAN, probed embedding (never the
        # degraded view). Inert when the batch carries no reference labels.
        smoothness_loss, smooth_diag = self.smooth(z, smooth_ref)
        loss = loss + self.smooth.weight * smoothness_loss

        return {
            'loss': loss,
            'physics_loss': ssl_loss,
            'instrument_loss': zero,
            'reconstruction_loss': reconstruction_loss,
            'orthogonal_loss': zero,
            'duality_diff': inv_term,
            'duality_var': var_term,
            'decorrelation_loss': zero,
            'smoothness_loss': smoothness_loss.detach() if torch.is_tensor(smoothness_loss) else smoothness_loss,
            'z_std': z.detach().float().std(dim=0).mean(),
            'nll_loss': zero,
            'z1': z,
            'z2': z,
            'pred_physics': pred_physics,
            'pred_instrument': None,
            'decoded': None,
            **smooth_diag,
        }


class SingleBranchDualFormer(nn.Module):
    """Non-causal single-branch DualFormer baseline — the DualFormer analog of
    SingleBackboneModel (the 'vanilla' arm of the 3-way ablation).

    ONE DoubleInputRegressor encoder + ONE DualFormer that cross-attends the anchor
    against its POSITIVE view (same-star crop). There is NO causal physics/instrument
    split and NO instrument branch — it is the plain, non-causal DualFormer. SSL = the
    DualFormer duality objective (lambda_duality*diff + lambda_var*var + lambda_cov*cov),
    identical to CausalDualFormerV2's per-branch SSL (methods reused verbatim). Supervised
    regression head on the anchor-side pooled DualFormer embedding. NO reconstruction
    (mirrors vanillaSimCLR/SingleBackboneModel, which is SSL + supervised only).

    Output-dict contract matches CausalDualFormerV2 so TessCausalTrainer._compute_loss
    consumes it unchanged; pred_instrument=None (set use_instrument_supervised: false).
    """

    def __init__(self, config):
        super().__init__()
        df_cfg = config['DualFormer']
        loss_cfg = config.get('Loss', {})
        embed_dim = int(df_cfg['embed_dim'])
        df_kwargs = dict(
            input_dim=df_cfg['input_dim'],
            embed_dim=embed_dim,
            output_dim=embed_dim,
            num_layers=df_cfg['num_layers'],
            num_heads=df_cfg['num_heads'],
            ffn_dim=df_cfg['ffn_dim'],
            dropout=df_cfg.get('dropout', 0.1),
            activation=df_cfg.get('activation', 'gelu'),
            bidirectional=True,
            norm_first=True,
            pooling='mean',
            attention_type=df_cfg.get('attention_type', 'cross'),
        )
        # Shared encoder for both views (encoder1 IS encoder2), same as CausalDualFormerV2.
        encoder = _make_double_input_encoder(config)
        self.branch = _DualBranchModel(encoder, encoder, df_kwargs)

        self.physics_output_dim = config['Data'].get('output_dim', 1)
        self.num_quantiles = config['Data'].get('num_quantiles', 1)
        self.physics_head = _Head(embed_dim, self.physics_output_dim * self.num_quantiles)
        self.output_dim = embed_dim

        # duality-objective weights (L_duality + L_var + L_cov); same knob names as V2.
        self.lambda_duality = loss_cfg.get('lambda_duality', 1.0)
        self.lambda_var = loss_cfg.get('lambda_var', 1.0)
        self.lambda_cov = loss_cfg.get('lambda_cov', 0.0)

    @staticmethod
    def _pool2d(x):
        return x.mean(dim=1) if x.dim() == 3 else x

    def forward(self, anchor, physical=None, instrumental=None, **kwargs):
        device = anchor.device
        zero = torch.zeros((), device=device)
        if physical is None:
            physical = anchor
        out = self.branch(anchor, physical)          # DualFormer dict: emb1/emb2/proj1/proj2
        z = self._pool2d(out['emb1'])                # anchor-side pooled embedding = probe z
        pred_physics = self.physics_head(z)

        # per-branch duality SSL = (lambda_cov*cov + duality)/1 (single branch).
        duality, diff, var = CausalDualFormerV2._duality_loss(self, out)
        cov = CausalDualFormerV2._cov_loss(out['proj1'], out['proj2'])
        ssl = self.lambda_cov * cov + duality
        total_loss = ssl

        return {
            'loss': total_loss,
            'physics_loss': ssl,
            'instrument_loss': zero,
            'reconstruction_loss': zero,
            'orthogonal_loss': zero,
            'duality_diff': diff,
            'duality_var': var,
            'decorrelation_loss': zero,
            'nll_loss': zero,
            'z1': z,
            'z2': z,
            'pred_physics': pred_physics,
            'pred_instrument': None,
            'decoded': None,
        }


class SingleBranchDualFormerFaithful(nn.Module):
    """Non-causal Faithful — a SINGLE branch of `CausalDualFormerFaithful`.

    Take the causal Faithful model and keep exactly ONE branch: the same mixer-free
    Faithful backbone (`_make_faithful_encoder`) + one DualFormer, trained with the
    DualFormer's OWN duality (VICReg-style) objective — identical to the per-branch SSL
    inside CausalDualFormerFaithful. The causal framework is removed: NO physics/
    instrument split, NO instrument (sector) branch, NO multiplicative reconstruction
    (that term is inherently cross-branch), NO decorrelation. ONE branch → ONE unified
    latent z.

    It is the mixer-free (Faithful) twin of `SingleBranchDualFormer`, which uses the
    same duality objective but the mixer-FULL `_make_double_input_encoder`. SSL =
    lambda_cov*cov + duality (same knobs as CausalDualFormerV2's per-branch SSL, methods
    reused verbatim). Supervised regression head on the anchor-side pooled embedding;
    whether its loss is applied is gated by the trainer's use_physics_supervised /
    label_fraction (SSL arm: use_physics_supervised false). pred_instrument=None (no
    sector head) — set use_instrument_supervised: false, since the causal instrument
    branch is exactly what this ablation removes.

    Output-dict contract matches CausalDualFormerV2 so TessCausalTrainer._compute_loss
    consumes it unchanged.
    """

    def __init__(self, config):
        super().__init__()
        df_cfg = config['DualFormer']
        loss_cfg = config.get('Loss', {})
        embed_dim = int(df_cfg['embed_dim'])
        df_kwargs = dict(
            input_dim=df_cfg['input_dim'],
            embed_dim=embed_dim,
            output_dim=embed_dim,
            num_layers=df_cfg['num_layers'],
            num_heads=df_cfg['num_heads'],
            ffn_dim=df_cfg['ffn_dim'],
            dropout=df_cfg.get('dropout', 0.1),
            activation=df_cfg.get('activation', 'gelu'),
            bidirectional=True,
            norm_first=True,
            pooling='mean',
            attention_type=df_cfg.get('attention_type', 'cross'),
        )
        # Shared mixer-free Faithful encoder for both views (encoder1 IS encoder2),
        # same primitive the causal CausalDualFormerFaithful uses inside each branch.
        encoder = _make_faithful_encoder(config)
        self.branch = _DualBranchModel(encoder, encoder, df_kwargs)

        self.physics_output_dim = config['Data'].get('output_dim', 1)
        self.num_quantiles = config['Data'].get('num_quantiles', 1)
        self.physics_head = _Head(embed_dim, self.physics_output_dim * self.num_quantiles)
        self.output_dim = embed_dim

        # duality-objective weights (L_duality + L_var + L_cov); same knob names as V2.
        self.lambda_duality = loss_cfg.get('lambda_duality', 1.0)
        self.lambda_var = loss_cfg.get('lambda_var', 1.0)
        self.lambda_cov = loss_cfg.get('lambda_cov', 0.0)

    @staticmethod
    def _pool2d(x):
        return x.mean(dim=1) if x.dim() == 3 else x

    def forward(self, anchor, physical=None, instrumental=None, **kwargs):
        device = anchor.device
        zero = torch.zeros((), device=device)
        if physical is None:
            physical = anchor
        out = self.branch(anchor, physical)          # DualFormer dict: emb1/emb2/proj1/proj2
        z = self._pool2d(out['emb1'])                # anchor-side pooled embedding = probe z
        pred_physics = self.physics_head(z)

        # per-branch duality SSL = lambda_cov*cov + duality (single branch; the DualFormer
        # objective the causal Faithful uses per branch — NT-Xent is NOT used here).
        duality, diff, var = CausalDualFormerV2._duality_loss(self, out)
        cov = CausalDualFormerV2._cov_loss(out['proj1'], out['proj2'])
        ssl = self.lambda_cov * cov + duality
        total_loss = ssl

        return {
            'loss': total_loss,
            'physics_loss': ssl,
            'instrument_loss': zero,
            'reconstruction_loss': zero,
            'orthogonal_loss': zero,
            'duality_diff': diff,
            'duality_var': var,
            'decorrelation_loss': zero,
            'nll_loss': zero,
            'z1': z,
            'z2': z,
            'pred_physics': pred_physics,
            'pred_instrument': None,
            'decoded': None,
        }


class CausalDualFormerFaithful(nn.Module):
    """Byte-faithful port of causalFM `CausalFM` model (sized to 512-dim).

    Sharing pattern (matches causalFM exactly):
      • Within each branch: a single `_FaithfulDoubleInputEncoder` instance is
        passed twice into `_DualBranchModel(encoder, encoder, …)` — encoder1 and
        encoder2 alias the same module → shared weights.
      • Across branches (physics vs instrument): two independent encoders +
        two independent DualFormer instances.

    Topology: anchor → physics_branch + instrument_branch → emb1 vectors →
    multiplicative interaction (phys_proj * inst_proj) → CNNDecoder reconstructs
    `anchor[:, 0, :]`. Supervised heads on each branch's `emb1`.
    """

    def __init__(self, config):
        super().__init__()
        df_cfg = config['DualFormer']
        df_kwargs = dict(
            input_dim=df_cfg['input_dim'],
            embed_dim=df_cfg['embed_dim'],
            output_dim=df_cfg['embed_dim'],
            num_layers=df_cfg['num_layers'],
            num_heads=df_cfg['num_heads'],
            ffn_dim=df_cfg['ffn_dim'],
            dropout=df_cfg.get('dropout', 0.1),
            activation=df_cfg.get('activation', 'gelu'),
            bidirectional=True,
            norm_first=True,
            pooling='mean',
            attention_type=df_cfg.get('attention_type', 'cross'),
        )
        embed_dim = df_cfg['embed_dim']

        # Shared-within-branch encoder pattern.
        physics_encoder = _make_faithful_encoder(config)
        self.physics_branch = _DualBranchModel(physics_encoder, physics_encoder, df_kwargs)

        instrument_encoder = _make_faithful_encoder(config)
        self.instrument_branch = _DualBranchModel(instrument_encoder, instrument_encoder, df_kwargs)

        # Multiplicative reconstruction.
        cnn_args = Container(**config['CNNEncoder'])
        seq_len = config['Data']['seq_len']
        final_seq_len = seq_len // (2 ** cnn_args.num_layers)
        self.physics_projector = nn.Linear(1, final_seq_len)
        self.instrument_projector = nn.Linear(1, final_seq_len)
        self.decoder = CNNDecoder(cnn_args)
        self.project_before_decode = True

        # Supervised heads.
        self.physics_output_dim = config['Data'].get('output_dim', 1)
        self.num_quantiles = config['Data'].get('num_quantiles', 1)
        physics_out = self.physics_output_dim * self.num_quantiles
        self.physics_head = _Head(embed_dim, physics_out)
        num_cls = config['Data'].get('num_cls', 100)
        self.instrument_head = _Head(embed_dim, num_cls)

        self.output_dim = embed_dim

        # Loss config.
        loss_cfg = config.get('Loss', {})
        self.lambda_reconstruction = loss_cfg.get('lambda_reconstruction', 1.0)
        self.lambda_duality = loss_cfg.get('lambda_duality', 1.0)
        self.lambda_var = loss_cfg.get('lambda_var', 1.0)
        self.lambda_cov = loss_cfg.get('lambda_cov', 0.0)

    def forward(self, anchor, physical=None, instrumental=None, **kwargs):
        device = anchor.device

        # Reconstruction target = std-normalized flux (channel 0 of the 4-channel anchor).
        if anchor.dim() == 3 and anchor.size(1) > 1:
            anchor_for_recon = anchor[:, 0, :]
        elif anchor.dim() == 3 and anchor.size(1) == 1:
            anchor_for_recon = anchor.squeeze(1)
        else:
            anchor_for_recon = anchor

        if physical is None:
            physical = anchor
        if instrumental is None:
            instrumental = anchor

        out_physics = self.physics_branch(anchor, physical)
        out_instrument = self.instrument_branch(anchor, instrumental)

        z_physics = out_physics['emb1']
        z_instrument = out_instrument['emb1']

        # Heads on the pooled emb1 (mirrors causalFM CausalFM.forward).
        pred_physics = self.physics_head(z_physics)
        pred_instrument = self.instrument_head(z_instrument)

        # Multiplicative reconstruction:
        # emb1 [B, D] -> [B, D, 1] -> projector -> [B, D, final_seq_len]
        # multiply elementwise -> CNNDecoder -> ~[B, seq_len].
        physics_proj = z_physics.unsqueeze(-1) if z_physics.dim() == 2 else z_physics
        instrument_proj = z_instrument.unsqueeze(-1) if z_instrument.dim() == 2 else z_instrument
        if self.project_before_decode:
            physics_proj = self.physics_projector(physics_proj)
            instrument_proj = self.instrument_projector(instrument_proj)
        tot_proj = physics_proj[:, :instrument_proj.shape[1]] * instrument_proj
        decoded = self.decoder(tot_proj)
        if decoded.dim() == 1:
            decoded = decoded.unsqueeze(0)

        target = anchor_for_recon
        if decoded.shape[-1] < target.shape[-1]:
            target = target[..., :decoded.shape[-1]]
        reconstruction_loss = F.mse_loss(decoded.float(), target.float())

        # Per-branch SSL: (lambda_cov * cov + duality) / 2  (CausalFM intra_loss).
        physics_duality, p_diff, p_var = self._duality_loss(out_physics)
        instrument_duality, i_diff, i_var = self._duality_loss(out_instrument)

        p_cov = CausalDualFormerV2._cov_loss(out_physics['proj1'], out_physics['proj2'])
        i_cov = CausalDualFormerV2._cov_loss(out_instrument['proj1'], out_instrument['proj2'])

        physics_ssl = (self.lambda_cov * p_cov + physics_duality) / 2
        instrument_ssl = (self.lambda_cov * i_cov + instrument_duality) / 2

        total_loss = (
            physics_ssl + instrument_ssl
            + self.lambda_reconstruction * reconstruction_loss
        )

        return {
            'loss': total_loss,
            'physics_loss': physics_ssl,
            'instrument_loss': instrument_ssl,
            'reconstruction_loss': reconstruction_loss,
            'orthogonal_loss': torch.tensor(0.0, device=device),
            'duality_diff': (p_diff + i_diff) / 2,
            'duality_var': (p_var + i_var) / 2,
            'nll_loss': torch.tensor(0.0, device=device),
            'z1': z_physics,
            'z2': z_instrument,
            'pred_physics': pred_physics,
            'pred_instrument': pred_instrument,
            'decoded': decoded,
        }

    # Reuse the V2 duality formula (same identity check).
    _duality_loss = CausalDualFormerV2._duality_loss
