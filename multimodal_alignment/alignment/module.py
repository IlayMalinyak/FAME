"""
AlignmentModule: maps per-modality encoder latents to (shared_token, residual_token)
pairs via small MLPs. Supports three training objectives (Options A, B, C) selected
by config, all sharing the same AlignmentOutput interface.

"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

from multimodal_alignment.alignment.backbone import Backbone, BackboneConfig
from multimodal_alignment.alignment.latent_backbone import DualStreamBackbone, LatentBackboneConfig


# ---------------------------------------------------------------------------
# Output interface (shared by all options)
# ---------------------------------------------------------------------------

@dataclass
class AlignmentOutput:
    """Output of the alignment module for a batch of stars.

    shared_tokens:   {modality_name: [B, d_shared]}   — aligned physics tokens
    residual_tokens: {modality_name: [B, d_res]}       — modality-specific tokens
    modality_mask:   {modality_name: [B] bool}         — which stars have this modality
    """
    shared_tokens: dict[str, Tensor]
    residual_tokens: dict[str, Tensor]
    modality_mask: dict[str, Tensor]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class V12Config:
    """v12 learned-truth config — alignment-stage semi-supervised residual.

    When AlignmentConfig.v12 is None, OptionCLoss takes the v11 path (point
    Linear heads, MSE loss) — bit-identical to pre-v12 behavior. When set,
    residual_probes become quantile heads (Linear(d_res, n_t * n_quantiles))
    and v12-listed targets use the CQR + learned-truth loss branch; non-v12
    targets use MSE on the median quantile (also bit-identical to v11 since
    n_quantiles=1 collapses to the original Linear).
    """
    enabled: bool = False
    # Flat list of target NAMES that get the v12 (CQR + learned-truth) loss
    # branch. Any (modality, target) pair in modality_specific_targets where
    # target ∈ this list uses v12; others stay on MSE-on-median.
    targets: list[str] = field(default_factory=list)
    n_quantiles: int = 3
    quantiles: list[float] = field(default_factory=lambda: [0.05, 0.5, 0.95])
    warmup_epochs: int = 30
    refresh_every: int = 10
    teacher: str = "snapshot"             # only "snapshot" implemented in phase 1
    # Layered admission cap (overwhelm-prevention; replaces the v0
    # `gate_quantile` width-only gate). All three apply per-(mod, target)
    # per-refresh; the most restrictive wins.
    # 1. Confidence ranking: only consider the top fraction of the
    #    remaining (not-yet-admitted) unlabeled pool by adjusted CQR width.
    gate_top_k_pct: float = 0.05
    # 2. Per-refresh cap: at most this fraction × n_GT_train new admissions
    #    per refresh. Bounds how much pseudo-label mass any single refresh
    #    can dump into the residual loss.
    max_new_admissions_per_refresh: float = 0.5
    # 3. Cumulative ceiling: total pseudo-labels (across all refreshes ever)
    #    for this (mod, target) never exceed this fraction × n_GT_train.
    #    Defends against pathological growth even with many refreshes.
    max_cumulative_admissions: float = 2.0
    lambda_learned: float = 1.0           # learned-truth loss weight
    cal_frac: float = 0.10
    audit_frac: float = 0.10
    persist_admissions: bool = True       # monotonic; never evict admitted stars
    conformal_alpha: float = 0.10         # CQR target coverage = 1 - alpha
    state_path: Optional[str] = None      # None → <log_dir>/<exp>/v12_state.pt


@dataclass
class AlignmentConfig:
    """Configuration for the alignment module."""
    # v1 option labels: A, B, C. v2 labels: supervised, jepa, vicreg.
    option: str = "A"
    d_shared: int = 64
    d_res: int = 192
    hidden_dim: int = 512
    n_layers: int = 2
    activation: str = "gelu"
    dropout: float = 0.1

    # Per-modality encoder output dimensions
    modality_dims: dict[str, int] = field(default_factory=lambda: {
        "kepler_lc": 512,
        "lamost": 2048,
        "apogee": 1024,
    })

    # v2: shared transformer backbone (None → v1 path: per-modality MLP heads
    # operate on raw frozen encoder output).
    backbone: BackboneConfig | None = None
    # v3: dual-stream backbone with shared latents. Mutually exclusive with
    # backbone — when set, the module uses DualStreamBackbone which produces
    # (s_i, r_i) directly and AlignmentModule's per-modality heads are skipped.
    latent_backbone: LatentBackboneConfig | None = None
    # Aux side-channel injection for the pure v1 path (no backbone, no
    # latent_backbone). When >0, the per-star aux vector is concatenated to
    # every modality's raw encoder features before the projection heads, so a
    # backbone-free model still sees the same gaia_aux+kinematics side info the
    # latent backbone gets as an extra token. 0 ⇒ no injection (unchanged).
    # Only applied on the raw-feature v1 path; the backbone/latent_backbone
    # paths handle aux themselves and ignore this knob.
    aux_inject_dim: int = 0

    # Option A: physics-anchored targets
    shared_targets: list[str] = field(default_factory=lambda: ["logg"])
    modality_specific_targets: dict[str, list[str]] = field(default_factory=lambda: {
        "kepler_lc": ["Prot", "kmag_abs"],
        "lamost": ["teff", "feh"],
        "apogee": ["teff", "feh"],
    })

    # Option B: cross-prediction
    direction_selection_subsample_size: int = 5000
    diagnostic_label: str = "logg"

    # Residual-supervision normalization. False (default) = one loss term per
    # (modality, target), so a modality with many targets dominates the mean.
    # True = mean within a modality first, then across modalities, making each
    # modality's weight independent of how many targets it carries.
    residual_per_modality_norm: bool = False

    # Option C: VICReg
    vicreg_invariance: float = 25.0
    vicreg_variance: float = 25.0
    vicreg_covariance: float = 1.0
    # Cross-stream redundancy penalty: minimize the Centered Kernel Alignment
    # (CKA) between each modality's shared and residual tokens so the two
    # streams carry distinct information. 0.0 reproduces vanilla VICReg.
    vicreg_cross_stream: float = 0.0
    # CKA kernel: "linear" penalizes linear redundancy (drives the CCA
    # diagnostic toward its noise floor); "rbf" penalizes full statistical
    # dependence — a zero-mutual-information criterion that also catches
    # nonlinear redundancy.
    cross_stream_kernel: str = "linear"
    # Inverse-frequency modality-pair weighting, used by the VICReg / DualFormer
    # / JEPA losses (all sum over modality pairs). Modality pairs span ~90x in
    # frequency (gaia/tess/lamost-heavy); without it the abundant pairs dominate
    # the gradient. "inverse" => weight 1/freq, "inverse_sqrt" => 1/sqrt(freq)
    # (gentler, complements the pair-balanced sampler), "none" => uniform.
    pair_weighting: str = "none"
    # Graph-Laplacian smoothness: penalize the Dirichlet energy of the pooled
    # per-star shared token over a k-NN graph built in a FIXED physical-label
    # space (smoothness_ref_labels). Keeps physical neighbours as embedding
    # neighbours so the shared space stays a coherent manifold when trained to
    # convergence instead of fragmenting. 0.0 reproduces vanilla VICReg.
    vicreg_smoothness: float = 0.0
    smoothness_k: int = 8
    smoothness_ref_labels: list[str] = field(
        default_factory=lambda: ["teff", "logg", "feh"])
    # --- density-normalised smoothness prior (alpha=1) ---
    # smooth_graph:
    #   "knn_alpha0" (default) = the shipped estimator: per-batch k-NN graph,
    #                Gaussian weights with the median-squared-edge bandwidth,
    #                global sum(w) normalisation. Bit-identical to before.
    #   "eps_alpha0" = fixed-bandwidth Gaussian kernel K_ab = exp(-d^2/2eps^2)
    #                truncated at 3 eps, zero diagonal, global sum(K)
    #                normalisation (un-normalised graph Laplacian).
    #   "eps_alpha1" = the same kernel divided by q_a q_b (Coifman-Lafon
    #                alpha=1), q = the precomputed sampling density under the
    #                training sampler's measure (smooth_density_path).
    # smooth_eps: the frozen bandwidth in min-max label units (from the
    #   precompute artifact; required for the eps_* modes).
    # smooth_density_path: .npz {star_ids, q, eps} written by
    #   scripts/precompute_smooth_density.py (required for eps_alpha1 and for
    #   vicreg_measure == "uniform").
    # vicreg_measure:
    #   "sample" (default) = batch-average VICReg variance/covariance (the
    #            integrals are against the sampling density p).
    #   "uniform" = importance-weight the variance/covariance statistics by
    #            1/q (clamped at 20, renormalised) so they approximate the
    #            uniform-measure integrals. The invariance term is untouched.
    smooth_graph: str = "knn_alpha0"
    smooth_eps: float = 0.0
    smooth_density_path: Optional[str] = None
    vicreg_measure: str = "sample"
    # --- label-free smoothness controls ---
    # smooth_graph additionally accepts:
    #   "table_alpha1"  = alpha=1 eps-kernel over FIXED non-label coordinates
    #                     read from smooth_graph_table_path (permuted-label
    #                     null, or the frozen-input z_i manifold).
    #   "latent_alpha1" = alpha=1 kernel over the detached shared token itself
    #                     with an in-batch bandwidth set so the median star has
    #                     smooth_latent_count neighbours inside 3 eps.
    # The node set (finite teff, logg) and vicreg_measure are unchanged.
    smooth_graph_table_path: Optional[str] = None
    smooth_latent_count: float = 10.0
    # MSE head on the pooled shared token predicting
    # the smoothness coordinates (smoothness_ref_labels, min-max units like
    # L_res). 0.0 = no head (every existing run).
    shared_coord_weight: float = 0.0
    # L_res heads read the SHARED token instead of
    # the residual one, so a d_res=0 (vanilla) encoder can carry FAME's
    # residual supervision. False = every existing run.
    residual_from_shared: bool = False
    # Defaults reproduce plain VICReg.
    # vicreg_expander_dim > 0: invariance/variance/covariance act on an MLP expander of
    # the shared token (canonical VICReg, Bardes+ 2022) instead of on the token itself.
    vicreg_expander_dim: int = 0
    # "jepa": the invariance term becomes a per-ordered-pair prediction of the other
    # modality's token (EMA target when jepa_ema_momentum > 0; BYOL, Grill+ 2020).
    pair_objective: str = "vicreg"
    # pair_objective jepa only: z-score the target per dimension over the batch stars that have the target modality,
    # so the prediction loss does not grow with the token variance (targets are normalised in BYOL, Grill+ 2020).
    jepa_target_standardize: bool = False
    # The per-pair predictors let each modality keep its own frame.
    # jepa_shared_predictor = one predictor for every ordered pair, so all targets must agree.
    # jepa_token_invariance = weight of a direct MSE between the two shared tokens, next to the prediction.
    jepa_shared_predictor: bool | str = False  # "target" = one predictor per target modality
    # Predictor hidden width = jepa_predictor_hidden_mult x d_shared (BYOL default 2, i.e. 64 -> 128 -> 64).
    jepa_predictor_hidden_mult: float = 2.0
    jepa_token_invariance: float = 0.0
    # Astrometry as a seventh modality ("astrometry") with its own shared and residual token.
    # It is no longer an input of the other modalities (backbone aux_dim forced to 0).
    # A star has the astrometry modality iff its has-kinematics indicator (aux dim 12) is 1.
    aux_as_modality: bool = False
    # The astrometry token is present for every star (kinematics are median-imputed and flagged
    # inside the 13-d vector). False = the old rule, token only where the has-kinematics flag is 1.
    aux_always_present: bool = False

    # v12: alignment-stage learned-truth on residual supervision. None →
    # pre-v12 behavior (point Linear heads, MSE residual loss). See V12Config.
    v12: Optional[V12Config] = None


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

def _get_activation(name: str) -> nn.Module:
    return {"gelu": nn.GELU(), "relu": nn.ReLU(), "silu": nn.SiLU()}[name]


def _build_mlp(
    in_dim: int, out_dim: int, hidden_dim: int,
    n_layers: int = 2, activation: str = "gelu", dropout: float = 0.1,
) -> nn.Sequential:
    """Small MLP projection head."""
    if n_layers == 1:
        return nn.Sequential(nn.Linear(in_dim, out_dim))

    layers: list[nn.Module] = [
        nn.Linear(in_dim, hidden_dim),
        _get_activation(activation),
        nn.Dropout(dropout),
    ]
    for _ in range(n_layers - 2):
        layers += [
            nn.Linear(hidden_dim, hidden_dim),
            _get_activation(activation),
            nn.Dropout(dropout),
        ]
    layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)


# ---------------------------------------------------------------------------
# AlignmentModule
# ---------------------------------------------------------------------------

class AlignmentModule(nn.Module):
    """Maps per-modality encoder latents → (shared_token, residual_token) pairs.

    Parameters
    ----------
    config : AlignmentConfig
        Full configuration including option selection and dimensions.
    """

    def __init__(self, config: AlignmentConfig):
        super().__init__()
        self.config = config

        if config.backbone is not None and config.latent_backbone is not None:
            raise ValueError(
                "AlignmentConfig: backbone (v2) and latent_backbone (v3) are "
                "mutually exclusive — pass at most one."
            )

        # v3 path: dual-stream backbone with shared latents. Produces
        # (s_i, r_i) directly; v1/v2 per-modality heads are not built.
        self.latent_backbone: DualStreamBackbone | None = None
        if config.aux_as_modality:
            config.modality_dims = {**config.modality_dims, "astrometry": 13}
            if config.latent_backbone is not None:
                config.latent_backbone.modality_dims = dict(config.modality_dims)
                config.latent_backbone.aux_dim = 0
                config.latent_backbone.aux_to_residual = False
            else:
                # Backbone-free (vanilla) runs take astrometry as a seventh head on the 13-d vector,
                # not concatenated onto every survey's input (that copy lets tokens match through astrometry).
                assert config.backbone is None, "aux_as_modality: latent_backbone or no backbone"
                config.aux_inject_dim = 0
        if config.latent_backbone is not None:
            lb_cfg = config.latent_backbone
            if not lb_cfg.modality_dims:
                lb_cfg.modality_dims = dict(config.modality_dims)
            # Keep the alignment config's d_shared/d_res in sync with the
            # latent backbone's so downstream consumers stay consistent.
            lb_cfg.d_shared = config.d_shared
            lb_cfg.d_res = config.d_res
            self.latent_backbone = DualStreamBackbone(lb_cfg)
            self.latent_backbone.aux_always_present = config.aux_always_present  # read by AgeTransformer._cls_feature

        # v2 backbone (optional). When present, shared/residual heads operate on
        # the post-backbone token h_i (dim d_model) instead of the raw encoder
        # output z_i. v1 path: backbone=None, heads operate on z_i.
        self.backbone: Backbone | None = None
        if config.backbone is not None:
            # Auto-fill modality_dims on the backbone config from the alignment
            # config so the caller doesn't have to specify them twice.
            if not config.backbone.modality_dims:
                config.backbone.modality_dims = dict(config.modality_dims)
            self.backbone = Backbone(config.backbone)

        # In the v3 path the latent backbone outputs (s_i, r_i) itself, so we
        # do not build per-modality heads. v1 + v2 paths build them as before.
        if self.latent_backbone is None:
            head_input_dim = (
                self.backbone.d_model if self.backbone is not None
                else None  # per-modality below
            )

            # Per-modality shared projection heads: P_i: x_i → shared_token
            self.shared_heads = nn.ModuleDict()
            # Per-modality residual extraction heads: Q_i: x_i → residual_token
            self.residual_heads = nn.ModuleDict()

            for mod_name, latent_dim in config.modality_dims.items():
                key = mod_name.replace(".", "_")  # ModuleDict key safety
                in_dim = head_input_dim if head_input_dim is not None else latent_dim
                # Pure v1 path (backbone is None): widen the head input to take
                # the concatenated aux side-channel. No-op when aux_inject_dim=0.
                if self.backbone is None and config.aux_inject_dim > 0:
                    in_dim += config.aux_inject_dim
                self.shared_heads[key] = _build_mlp(
                    in_dim, config.d_shared, config.hidden_dim,
                    config.n_layers, config.activation, config.dropout,
                )
                # d_res=0 (the naive single-latent baselines) means "no
                # residual stream". Keep the head in the ModuleDict so every
                # consumer — the forward below, the v1 backbone shim, the eval
                # extractors — stays key-complete and returns a [B, 0] tensor,
                # but collapse it to one Linear so the dead hidden layer does
                # not add ~3.4M never-updated parameters to the model.
                self.residual_heads[key] = _build_mlp(
                    in_dim, config.d_res, config.hidden_dim,
                    1 if config.d_res == 0 else config.n_layers,
                    config.activation, config.dropout,
                )

            # v1 Option B: per-(source, target) expansion heads g_{i->j} on the
            # raw encoder output. v2 JEPA uses a different predictor (built into
            # the JEPA loss module), so these are skipped when backbone is set.
            if config.option == "B" and self.backbone is None:
                self.expansion_heads = nn.ModuleDict()
                for src in config.modality_dims:
                    for tgt in config.modality_dims:
                        if src == tgt:
                            continue
                        pair_key = f"{src.replace('.','_')}_to_{tgt.replace('.','_')}"
                        tgt_dim = config.modality_dims[tgt]
                        self.expansion_heads[pair_key] = _build_mlp(
                            config.d_shared, tgt_dim, config.hidden_dim,
                            config.n_layers, config.activation, config.dropout,
                        )
        # Direction selections (used by both v1 Option B and v2 JEPA):
        # Maps frozenset({src, tgt}) → selected source modality name.
        self._direction_selections: dict[frozenset[str], str] = {}

    def forward(
        self,
        latents: dict[str, Tensor],
        mask: dict[str, Tensor],
        aux: Optional[Tensor] = None,
    ) -> AlignmentOutput:
        """Forward pass through per-modality projection heads.

        Parameters
        ----------
        latents : dict[str, Tensor]
            {modality_name: [B, d_encoder_i]} — raw encoder outputs.
            Only present modalities should be included.
        mask : dict[str, Tensor]
            {modality_name: [B] bool} — per-sample presence for each modality.

        Returns
        -------
        AlignmentOutput with shared_tokens, residual_tokens, modality_mask.
        """
        shared_tokens = {}
        residual_tokens = {}
        modality_mask = {}

        # v3 path: dual-stream backbone produces (s_i, r_i) directly.
        # v2 path: run backbone first, then heads operate on h_i.
        # v1 path: heads operate directly on the raw frozen z_i.
        if self.config.aux_as_modality:
            latents = {**latents, "astrometry": aux}
            mask = {**mask, "astrometry": torch.ones_like(aux[:, 12], dtype=torch.bool)
                    if self.config.aux_always_present else aux[:, 12] > 0.5}
            aux = None
        if self.latent_backbone is not None:
            backbone_inputs = {
                m: latents[m] for m in self.config.modality_dims if m in latents
            }
            backbone_masks = {m: mask[m] for m in backbone_inputs}
            s_dict, r_dict = self.latent_backbone(
                backbone_inputs, backbone_masks, aux=aux,
            )
            for mod_name in self.config.modality_dims:
                if mod_name not in s_dict or mod_name not in mask:
                    continue
                m = mask[mod_name]
                s = s_dict[mod_name] * m.unsqueeze(-1).float()
                r = r_dict[mod_name] * m.unsqueeze(-1).float()
                shared_tokens[mod_name] = s
                residual_tokens[mod_name] = r
                modality_mask[mod_name] = m
            return AlignmentOutput(
                shared_tokens=shared_tokens,
                residual_tokens=residual_tokens,
                modality_mask=modality_mask,
            )

        if self.backbone is not None:
            backbone_inputs = {
                m: latents[m] for m in self.config.modality_dims if m in latents
            }
            backbone_masks = {m: mask[m] for m in backbone_inputs}
            head_inputs = self.backbone(backbone_inputs, backbone_masks)
        else:
            # Pure v1 path: raw encoder features, optionally with the per-star
            # aux vector concatenated onto every modality so a backbone-free
            # model sees the same side-channel the latent backbone gets.
            inject_aux = self.config.aux_inject_dim > 0 and aux is not None
            head_inputs = {}
            for m in self.config.modality_dims:
                if m not in latents:
                    continue
                x = latents[m]
                if inject_aux:
                    x = torch.cat([x, aux], dim=-1)
                head_inputs[m] = x

        for mod_name in self.config.modality_dims:
            key = mod_name.replace(".", "_")
            if mod_name not in head_inputs or mod_name not in mask:
                continue

            x = head_inputs[mod_name]   # [B, d_model] (v2) or [B, d_encoder_i] (v1)
            m = mask[mod_name]          # [B] bool

            s = self.shared_heads[key](x)    # [B, d_shared]
            r = self.residual_heads[key](x)  # [B, d_res]

            # Zero out tokens for absent stars (mask=False)
            s = s * m.unsqueeze(-1).float()
            r = r * m.unsqueeze(-1).float()

            shared_tokens[mod_name] = s
            residual_tokens[mod_name] = r
            modality_mask[mod_name] = m

        return AlignmentOutput(
            shared_tokens=shared_tokens,
            residual_tokens=residual_tokens,
            modality_mask=modality_mask,
        )

    # ------------------------------------------------------------------
    # Option B: cross-prediction helpers
    # ------------------------------------------------------------------

    def predict_cross_modal(
        self, shared_token: Tensor, src_mod: str, tgt_mod: str,
    ) -> Tensor:
        """Expand a shared token to predict the target modality's embedding.

        Used by Option B's CP loss.
        """
        pair_key = f"{src_mod.replace('.','_')}_to_{tgt_mod.replace('.','_')}"
        return self.expansion_heads[pair_key](shared_token)

    def set_direction_selections(self, selections: dict[frozenset[str], str]):
        """Set the per-pair direction selections from Algorithm 1."""
        self._direction_selections = selections

    @property
    def direction_selections(self) -> dict[frozenset[str], str]:
        return self._direction_selections

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @property
    def modality_names(self) -> list[str]:
        return list(self.config.modality_dims.keys())

    @property
    def total_token_dim(self) -> int:
        return self.config.d_shared + self.config.d_res

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
