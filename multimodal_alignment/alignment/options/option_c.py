"""
Option C: VICReg contrastive baseline.

Standard VICReg (invariance + variance + covariance) on cross-modality
positive pairs. Residual heads supervised on modality-specific labels.

"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from multimodal_alignment.alignment.module import AlignmentConfig, AlignmentOutput
from multimodal_alignment.alignment.options.pair_weighting import (
    pair_weights_from_counts)
from multimodal_alignment.alignment.options.jepa import _build_predictor
from nn.optim import CQR


def _off_diagonal(x: Tensor) -> Tensor:
    """Return flattened off-diagonal elements of a square matrix."""
    n = x.shape[0]
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


class OptionCLoss(nn.Module):
    """VICReg loss for Option C.

    Parameters
    ----------
    config : AlignmentConfig
        Alignment configuration with VICReg hyperparameters.
    """

    def __init__(self, config: AlignmentConfig):
        super().__init__()
        self.config = config
        self.inv_weight = config.vicreg_invariance
        self.var_weight = config.vicreg_variance
        self.cov_weight = config.vicreg_covariance
        self.cross_stream_weight = getattr(config, "vicreg_cross_stream", 0.0)
        self.cross_stream_kernel = getattr(config, "cross_stream_kernel", "linear")
        self.pair_weighting = getattr(config, "pair_weighting", "none")
        # {frozenset({mod_a, mod_b}): weight} — populated by set_pair_weights().
        # Empty => every pair gets weight 1.0 => plain unweighted VICReg.
        self.pair_weights: dict[frozenset, float] = {}
        # The smoothness term always reads the token, never the expander.
        # One expander for all modalities, 2 linear layers of width vicreg_expander_dim.
        ed = int(getattr(config, "vicreg_expander_dim", 0) or 0)
        self.expander = nn.Sequential(
            nn.Linear(config.d_shared, ed), nn.BatchNorm1d(ed), nn.ReLU(),
            nn.Linear(ed, ed)) if ed > 0 else None
        self.pair_objective = str(getattr(config, "pair_objective", "vicreg"))
        if self.pair_objective not in ("vicreg", "jepa"):
            raise ValueError(f"pair_objective={self.pair_objective!r}")
        # BYOL predictor (Linear, BatchNorm, GELU, Linear; hidden 2 x d_shared).
        # jepa_shared_predictor: the same module under every key, so checkpoints and the scorecard keep their layout.
        # jepa_shared_predictor "target": one module per target modality, shared by its five sources.
        mk = lambda: _build_predictor(config.d_shared, hidden_mult=float(getattr(config, "jepa_predictor_hidden_mult", 2.0)), norm="batchnorm")
        sp = getattr(config, "jepa_shared_predictor", False)
        if sp not in (False, True, "target"):
            raise ValueError(f"jepa_shared_predictor={sp!r}")
        one = mk() if sp is True else None
        per_target = {b: mk() for b in config.modality_dims} if sp == "target" else {}
        self.predictors = nn.ModuleDict({
            f"{a}_to_{b}".replace(".", "_"): one or per_target.get(b) or mk()
            for a in config.modality_dims for b in config.modality_dims
            if a != b}) if self.pair_objective == "jepa" else None
        self.jepa_token_invariance = float(getattr(config, "jepa_token_invariance", 0.0) or 0.0)
        self.jepa_target_standardize = bool(getattr(config, "jepa_target_standardize", False))

        # Graph-Laplacian smoothness: pull physical-neighbour stars to
        # neighbouring shared tokens so the manifold cannot crystallise into
        # fragments when trained to convergence. 0.0 => vanilla VICReg.
        self.smooth_weight = getattr(config, "vicreg_smoothness", 0.0)
        self.smooth_k = getattr(config, "smoothness_k", 8)
        self.smooth_ref_labels = getattr(
            config, "smoothness_ref_labels", ["teff", "logg", "feh"])
        # Density-normalised smoothness prior (alpha=1 study). Defaults
        # reproduce the shipped estimator bit-for-bit; see AlignmentConfig.
        self.smooth_graph = str(getattr(config, "smooth_graph", "knn_alpha0"))
        self.smooth_eps = float(getattr(config, "smooth_eps", 0.0) or 0.0)
        self.vicreg_measure = str(getattr(config, "vicreg_measure", "sample"))
        if self.smooth_graph not in ("knn_alpha0", "eps_alpha0", "eps_alpha1",
                                     "table_alpha1", "latent_alpha1"):
            raise ValueError(f"smooth_graph={self.smooth_graph!r}")
        # Label-free smoothness controls. Same node set, same
        # alpha=1 Dirichlet functional and normalisation as eps_alpha1; only
        # the space the edges are defined in changes:
        #   table_alpha1  : fixed per-star coordinates from a SmoothGraphTable
        #                   (permuted (teff, logg) null, or the frozen-input
        #                   z_i manifold), attached by the trainer.
        #   latent_alpha1 : the detached pooled shared token itself, in-batch
        #                   bandwidth (median count-th NN distance / 3) and
        #                   in-batch alpha=1 density.
        self.smooth_latent_count = float(
            getattr(config, "smooth_latent_count", 10.0) or 10.0)
        self.graph_table = None
        # Direct regression of the graph coordinates from the
        # pooled shared token (the "why a Laplacian, not a head?" control).
        self.coord_weight = float(getattr(config, "shared_coord_weight", 0.0) or 0.0)
        if self.coord_weight > 0.0:
            self.coord_head = nn.Linear(config.d_shared, len(self.smooth_ref_labels))
        if self.vicreg_measure not in ("sample", "uniform"):
            raise ValueError(f"vicreg_measure={self.vicreg_measure!r}")
        if self.smooth_graph.startswith("eps_") and not self.smooth_eps > 0:
            raise ValueError("smooth_graph eps_* modes need smooth_eps > 0 "
                             "(take it from the density precompute artifact)")
        # q table is attached by the trainer (SmoothDensityTable); the loss
        # only ever receives the per-batch q tensor through forward(q=...).
        self.density_table = None

        # v12: alignment-stage learned-truth (see V12Config). When config.v12
        # is None or disabled, n_quantiles=1 collapses the head shape to
        # Linear(d_res, n_targets) — bit-identical to pre-v12 behavior.
        self.v12 = getattr(config, "v12", None)
        v12_on = self.v12 is not None and self.v12.enabled
        self.n_quantiles = self.v12.n_quantiles if v12_on else 1
        # Median quantile index — used by the v11/non-v12 MSE path.
        # n_q=1 → 0; n_q=3 with [0.05, 0.5, 0.95] → 1 (the median).
        self.median_q_idx = self.n_quantiles // 2
        self.v12_target_set = set(self.v12.targets) if v12_on else set()
        self.lambda_learned = self.v12.lambda_learned if v12_on else 0.0
        # CQR pinball losses — only constructed when v12 is active (else unused).
        # reduction='mean' for GT slice (uniform per-sample weight); reduction
        # other than 'mean'/'sum' returns per-sample loss [N] for the learned
        # slice, which we then re-weight by CQR-width-derived weights.
        if v12_on:
            self.cqr_loss_mean = CQR(self.v12.quantiles, reduction="mean")
            self.cqr_loss_per_sample = CQR(self.v12.quantiles, reduction="none")
        else:
            self.cqr_loss_mean = None
            self.cqr_loss_per_sample = None

        # Optional residual supervision. Head output dim = n_targets *
        # n_quantiles; forward reshapes to [B, n_targets, n_quantiles]. When
        # n_quantiles=1 this is the v11 Linear(d_res, n_targets) unchanged.
        self.residual_probes = nn.ModuleDict()
        # Heads read the shared token (vanilla arm, d_res=0).
        self.residual_from_shared = bool(getattr(config, "residual_from_shared", False))
        d_head = config.d_shared if self.residual_from_shared else config.d_res
        for mod_name, targets in config.modality_specific_targets.items():
            if targets:
                key = mod_name.replace(".", "_")
                self.residual_probes[key] = nn.Linear(
                    d_head, len(targets) * self.n_quantiles
                )

        # Normalize the residual loss per MODALITY rather than per
        # (modality, target). Default False = original behaviour.
        self.residual_per_modality_norm = bool(
            getattr(config, "residual_per_modality_norm", False))

        # Fail fast on a target the dataset cannot supply. forward() skips
        # unknown names with a bare `continue`, so a typo or a label missing
        # from CATALOG_LABELS otherwise trains silently with no gradient and
        # no warning — the head is even allocated at the right width.
        from multimodal_alignment.dataset import CATALOG_LABELS
        unknown = {
            mod: [t for t in targets if t not in CATALOG_LABELS]
            for mod, targets in config.modality_specific_targets.items()
            if targets and any(t not in CATALOG_LABELS for t in targets)
        }
        if unknown:
            raise ValueError(
                f"modality_specific_targets reference labels absent from "
                f"dataset.CATALOG_LABELS: {unknown}. These would be silently "
                f"skipped in the residual loss. Add them to CATALOG_LABELS "
                f"(and LABEL_BOUNDS) or remove them from the config."
            )

    def set_pair_weights(self, pair_count: dict) -> None:
        """Populate inverse-frequency modality-pair weights from a
        ``{frozenset({mod_a, mod_b}): count}`` table (e.g.
        ``ModalityPairBalancedSampler.pair_count``). No-op when
        ``pair_weighting='none'``."""
        self.pair_weights = pair_weights_from_counts(
            self.pair_weighting, pair_count)

    @staticmethod
    def _centered_rbf_gram(x: Tensor) -> Tensor:
        """Centered RBF Gram matrix with the median-distance bandwidth."""
        d2 = torch.cdist(x, x).pow(2)
        sigma = d2.detach().median().clamp_min(1e-12)
        k = torch.exp(-d2 / (2.0 * sigma))
        n = k.shape[0]
        h = torch.eye(n, device=k.device, dtype=k.dtype) - 1.0 / n
        return h @ k @ h

    def _cka_loss(self, s: Tensor, r: Tensor) -> Tensor:
        """Cross-stream redundancy between a modality's shared and residual
        tokens, measured by Centered Kernel Alignment (CKA).

        CKA is a scale-free dependence score in ``[0, 1]`` — the normalized
        Hilbert-Schmidt Independence Criterion ``HSIC(s, r) / sqrt(HSIC(s, s)
        · HSIC(r, r))``. ``0`` means the streams share no kernel-detectable
        information; ``1`` means one is a deterministic function of the other.

        - ``linear`` kernel: CKA is ``0`` iff shared and residual are linearly
          uncorrelated — i.e. all canonical correlations vanish — so it drives
          the CCA diagnostic toward its noise floor.
        - ``rbf`` kernel: CKA is ``0`` iff they are statistically independent
          (the RBF kernel is characteristic), a genuine zero-mutual-information
          criterion that also catches nonlinear redundancy. One keyword swap,
          no extra parameters or networks.

        Because CKA is a ratio of same-degree statistics it is invariant to the
        scale of either stream, so — unlike a raw cross-covariance penalty — it
        cannot be minimized by shrinking token variance, and the loss weight
        behaves predictably (the term is bounded by 1).
        """
        eps = 1e-8
        s = s - s.mean(dim=0, keepdim=True)
        r = r - r.mean(dim=0, keepdim=True)
        if self.cross_stream_kernel == "rbf":
            k_s = self._centered_rbf_gram(s)
            k_r = self._centered_rbf_gram(r)
            hsic = (k_s * k_r).sum()
            norm = k_s.norm() * k_r.norm()
        else:  # linear kernel — feature-space form (cheap when N >> d)
            hsic = (s.T @ r).pow(2).sum()
            norm = (s.T @ s).norm() * (r.T @ r).norm()
        return hsic / (norm + eps)

    @staticmethod
    def _knn_edges(ref: Tensor, k: int) -> tuple[Tensor, Tensor, Tensor]:
        """k-NN edge list in a fixed reference space.

        ``ref`` is constant catalog data (not a model output), so the graph it
        induces cannot be collapsed away by the embedding — this is the
        structural analog of a stop-gradient on the target. Returns
        ``(src, dst, edge_d2)`` flattened over the ``k`` edges of each node.
        """
        with torch.no_grad():
            d2 = torch.cdist(ref, ref).pow(2)
            d2.fill_diagonal_(float("inf"))           # forbid self-edges
            nn_idx = d2.topk(k, dim=1, largest=False).indices    # [n, k]
            src = torch.arange(
                ref.shape[0], device=ref.device).repeat_interleave(k)
            dst = nn_idx.reshape(-1)
            edge_d2 = d2[src, dst]
        return src, dst, edge_d2

    def _laplacian_smoothness(self, z: Tensor, ref: Tensor) -> Tensor:
        """Gaussian-weighted Dirichlet energy of shared tokens ``z`` over a
        k-NN graph built in physical-label space ``ref``.

        Edge weights use the median-distance bandwidth, so it is a proper
        smoothness functional rather than a raw distance sum; the per-dimension
        mean of the squared difference keeps the term on the same scale as the
        VICReg invariance MSE.
        """
        k = min(self.smooth_k, z.shape[0] - 1)
        if k < 1:
            return z.new_zeros(())
        src, dst, edge_d2 = self._knn_edges(ref, k)
        sigma = edge_d2.median().clamp_min(1e-12)
        w = torch.exp(-edge_d2 / (2.0 * sigma))               # [n*k]
        diff2 = (z[src] - z[dst]).pow(2).mean(dim=1)          # per-dim MSE
        return (w * diff2).sum() / w.sum().clamp_min(1e-12)

    def _eps_kernel_smoothness(self, z: Tensor, ref: Tensor,
                               q: Tensor | None) -> tuple[Tensor, dict]:
        """Fixed-bandwidth Gaussian-kernel Dirichlet energy of the pooled
        shared tokens ``z`` over label space ``ref`` (alpha=1 study).

            K_ab = exp(-|c_a-c_b|^2 / 2 eps^2) * [|c_a-c_b| < 3 eps],  K_aa = 0
            alpha=1:  K_ab <- K_ab / (q_a q_b)
            L = sum_ab K_ab |s_a-s_b|^2 / (d_s * sum_ab K_ab)

        The global ``sum(K)`` denominator is a scale-setter only (keeps
        lambda_smooth = 1 commensurate with the kNN estimator); it does not
        change the density exponent of the continuum limit. Computed in fp32
        with explicit pairwise differences (no cdist backward). Returns the
        loss and per-batch graph diagnostics (fraction of valid stars with no
        in-batch neighbour, mean neighbour count)."""
        eps = self.smooth_eps
        with torch.autocast("cuda", enabled=False):
            c = ref.float()
            s = z.float()
            with torch.no_grad():
                D2 = (c[:, None, :] - c[None, :, :]).pow(2).sum(-1)
                K = torch.exp(-D2 / (2.0 * eps * eps)) * (D2 < (3.0 * eps) ** 2)
                K = K - torch.diag_embed(K.diagonal())
                n_nbr = (K > 0).sum(dim=1)
                if self.smooth_graph == "eps_alpha1":
                    if q is None:
                        raise ValueError("eps_alpha1 needs the per-batch q")
                    qf = q.float()
                    K = K / (qf[:, None] * qf[None, :])
                ksum = K.sum().clamp_min(1e-8)
            S2 = (s[:, None, :] - s[None, :, :]).pow(2).sum(-1)
            loss = (K * S2).sum() / (s.shape[1] * ksum)
        diag = {
            "smooth_zero_nbr_frac": (n_nbr == 0).float().mean().detach(),
            "smooth_mean_nbr": n_nbr.float().mean().detach(),
        }
        return loss, diag

    def _table_kernel_smoothness(self, z: Tensor,
                                 graph: dict) -> tuple[Tensor, dict]:
        """alpha=1 Dirichlet energy over a graph defined by FIXED per-star
        coordinates that are not the physical labels (smooth_graph ==
        "table_alpha1").

            K_ab = sum_{b in blocks shared by a and b}
                     exp(-|c^b_a - c^b_b|^2 / 2 eps_b^2) [|.| < 3 eps_b]
                     / (q^b_a q^b_b),                      K_aa = 0
            L    = sum_ab K_ab |s_a - s_b|^2 / (d_s sum_ab K_ab)

        One block reproduces `_eps_kernel_smoothness` exactly (same kernel,
        truncation, alpha=1 division and global normalisation). With several
        blocks (one per input modality) a pair is joined through every
        modality the two stars share; each block's q is normalised to
        measure-weighted mean 1 by the precompute, so the blocks are
        commensurate."""
        n = z.shape[0]
        with torch.autocast("cuda", enabled=False):
            s = z.float()
            with torch.no_grad():
                K = torch.zeros(n, n, device=z.device)
                nbr = torch.zeros(n, n, dtype=torch.bool, device=z.device)
                for _b, (c, q, eps) in graph.items():
                    c = c.float()
                    q = q.float()
                    has = torch.isfinite(c).all(dim=1) & torch.isfinite(q)
                    if int(has.sum()) < 2:
                        continue
                    c0 = torch.where(has[:, None], c, torch.zeros_like(c))
                    D2 = (c0[:, None, :] - c0[None, :, :]).pow(2).sum(-1)
                    Kb = (torch.exp(-D2 / (2.0 * eps * eps))
                          * (D2 < (3.0 * eps) ** 2)
                          * (has[:, None] & has[None, :]))
                    Kb = Kb - torch.diag_embed(Kb.diagonal())
                    nbr |= Kb > 0
                    q1 = torch.where(has, q, torch.ones_like(q))
                    K = K + Kb / (q1[:, None] * q1[None, :])
                n_nbr = nbr.sum(dim=1)
                ksum = K.sum().clamp_min(1e-8)
            S2 = (s[:, None, :] - s[None, :, :]).pow(2).sum(-1)
            loss = (K * S2).sum() / (s.shape[1] * ksum)
        diag = {
            "smooth_zero_nbr_frac": (n_nbr == 0).float().mean().detach(),
            "smooth_mean_nbr": n_nbr.float().mean().detach(),
        }
        return loss, diag

    def _latent_kernel_smoothness(self, z: Tensor) -> tuple[Tensor, dict]:
        """alpha=1 Dirichlet energy over a graph built on the (detached)
        pooled shared token itself (smooth_graph == "latent_alpha1").

        No external coordinates at all. The latent's scale moves during
        training, so a frozen eps is meaningless; the bandwidth is set per
        batch by the same rule FAME's eps was chosen with ("count10": the
        median star has `smooth_latent_count` neighbours inside 3 eps):
            eps_t = median_a( distance to a's k-th in-batch neighbour ) / 3.
        alpha=1 uses the in-batch kernel density, Coifman-Lafon's empirical
        estimator q_a = sum_b k(a, b) including the self term k(a, a) = 1
        (the latent has no precomputable global density). The graph is a
        fixed input for the step (no gradient through c, eps or q)."""
        n = z.shape[0]
        k = int(min(max(round(self.smooth_latent_count), 1), n - 1))
        with torch.autocast("cuda", enabled=False):
            s = z.float()
            with torch.no_grad():
                c = s.detach()
                D2 = (c[:, None, :] - c[None, :, :]).pow(2).sum(-1)
                D = D2.clamp_min(0).sqrt()
                Doff = D + torch.diag_embed(
                    torch.full((n,), float("inf"), device=z.device))
                r_k = Doff.kthvalue(k, dim=1).values
                # (1 + 1e-6): the 3-eps truncation is strict, so the median
                # star's k-th neighbour must fall just inside the cut.
                eps = (r_k.median() * (1.0 + 1e-6) / 3.0).clamp_min(1e-12)
                K = torch.exp(-D2 / (2.0 * eps * eps)) * (D2 < (3.0 * eps) ** 2)
                K = K - torch.diag_embed(K.diagonal())
                n_nbr = (K > 0).sum(dim=1)
                q = 1.0 + K.sum(dim=1)
                K = K / (q[:, None] * q[None, :])
                ksum = K.sum().clamp_min(1e-8)
            S2 = (s[:, None, :] - s[None, :, :]).pow(2).sum(-1)
            loss = (K * S2).sum() / (s.shape[1] * ksum)
        diag = {
            "smooth_zero_nbr_frac": (n_nbr == 0).float().mean().detach(),
            "smooth_mean_nbr": n_nbr.float().mean().detach(),
            "smooth_eps_eff": eps.detach(),
        }
        return loss, diag

    def _vicreg_loss(self, z_a: Tensor, z_b: Tensor,
                     w: Tensor | None = None) -> dict[str, Tensor]:
        """Compute VICReg loss between two sets of embeddings.

        Parameters
        ----------
        z_a, z_b : Tensor [N, D] — matched pairs (same star, different modality)
        w : Tensor [N], optional
            Importance weights for the variance/covariance statistics
            (``vicreg_measure == "uniform"``: w = 1/q clamped, renormalised
            here to sum 1). None reproduces the batch-average statistics
            bit-for-bit. The invariance term is never weighted.
        """
        N, D = z_a.shape

        # Invariance: MSE between matched pairs
        inv_loss = torch.nn.functional.mse_loss(z_a, z_b)

        if w is None:
            # Variance: hinge loss to keep std >= 1 per dimension
            std_a = torch.sqrt(z_a.var(dim=0) + 1e-4)
            std_b = torch.sqrt(z_b.var(dim=0) + 1e-4)
            var_loss = (torch.relu(1.0 - std_a).mean() + torch.relu(1.0 - std_b).mean()) / 2

            # Covariance: off-diagonal elements of the covariance matrix should be 0
            z_a_centered = z_a - z_a.mean(dim=0)
            z_b_centered = z_b - z_b.mean(dim=0)
            cov_a = (z_a_centered.T @ z_a_centered) / max(N - 1, 1)
            cov_b = (z_b_centered.T @ z_b_centered) / max(N - 1, 1)
            cov_loss = (
                _off_diagonal(cov_a).pow(2).sum() / D
                + _off_diagonal(cov_b).pow(2).sum() / D
            ) / 2
        else:
            # Uniform-measure statistics: weighted mean / variance / covariance
            # with the same hinge and off-diagonal functional forms. The
            # weighted covariance has no (N-1) Bessel factor — the weights
            # already sum to 1 — which differs from the unweighted path by
            # N/(N-1) (< 0.5% at the batch sizes used).
            w = (w.to(z_a.dtype) / w.sum()).unsqueeze(1)          # [N,1]
            mu_a = (w * z_a).sum(dim=0)
            mu_b = (w * z_b).sum(dim=0)
            z_a_centered = z_a - mu_a
            z_b_centered = z_b - mu_b
            cov_a = z_a_centered.T @ (w * z_a_centered)
            cov_b = z_b_centered.T @ (w * z_b_centered)
            std_a = torch.sqrt(cov_a.diagonal() + 1e-4)
            std_b = torch.sqrt(cov_b.diagonal() + 1e-4)
            var_loss = (torch.relu(1.0 - std_a).mean() + torch.relu(1.0 - std_b).mean()) / 2
            cov_loss = (
                _off_diagonal(cov_a).pow(2).sum() / D
                + _off_diagonal(cov_b).pow(2).sum() / D
            ) / 2

        total = (
            self.inv_weight * inv_loss
            + self.var_weight * var_loss
            + self.cov_weight * cov_loss
        )

        return {
            "invariance": inv_loss,
            "variance": var_loss,
            "covariance": cov_loss,
            "vicreg": total,
        }

    def forward(
        self,
        alignment_output: AlignmentOutput,
        catalog: Tensor | None = None,
        catalog_labels: list[str] | None = None,
        learned_truth: dict | None = None,
        v12_active: bool = False,
        q: Tensor | None = None,
        graph: dict | None = None,
        target_shared: dict[str, Tensor] | None = None,
    ) -> dict[str, Tensor]:
        """Compute Option C VICReg loss over all modality pairs.

        ``target_shared`` : {modality: [B, d_shared]} from the EMA copy of the module; only read
        when ``pair_objective == "jepa"`` (None = the online tokens, detached).

        ``graph`` : {block: (c [B,d], q [B], eps)}, optional — the per-star
        label-free graph coordinates (SmoothGraphTable.lookup). Required when
        ``smooth_graph == "table_alpha1"``; ignored otherwise.

        ``q`` : Tensor [B], optional — the precomputed sampling density per
        star (SmoothDensityTable.lookup). Required when ``smooth_graph ==
        "eps_alpha1"`` or ``vicreg_measure == "uniform"``; ignored otherwise.

        Parameters
        ----------
        alignment_output : AlignmentOutput
        catalog : Tensor [B, n_labels], optional
        catalog_labels : list[str], optional
        learned_truth : dict, optional
            v12 frozen pseudo-labels per (modality, target). Schema:
            ``{mod_name: {target_name: {"label": [B], "mask": [B] bool,
            "weight": [B]}}}``. ``mask=True`` for stars admitted to the
            learned-truth pool at any prior refresh; ``label`` is the frozen
            teacher prediction (normalized); ``weight`` is the CQR-width-derived
            sample weight in [0, 1]. None → no learned-truth contribution.
        v12_active : bool
            True iff the trainer wants the v12 learned-truth term added this
            step (typically: ``epoch >= v12.warmup_epochs and at least one
            admission exists``). When False, residual loss falls back to
            pure-GT supervision (the v11 path) regardless of learned_truth.

        Returns
        -------
        Dict with "total", "vicreg", "residual" and component losses. When
        v12 is active, also includes per-(mod, target) diagnostic scalars:
        ``residual_gt_<mod>_<target>``, ``residual_learned_<mod>_<target>``,
        ``n_learned_<mod>_<target>``.
        """
        first_shared = next(iter(alignment_output.shared_tokens.values()))
        device = first_shared.device
        B = first_shared.shape[0]
        vicreg_total = torch.tensor(0.0, device=device)
        vicreg_inv = torch.tensor(0.0, device=device)
        vicreg_var = torch.tensor(0.0, device=device)
        vicreg_cov = torch.tensor(0.0, device=device)
        cross_stream = torch.tensor(0.0, device=device)
        n_pairs = 0
        n_cross = 0

        present_mods = list(alignment_output.shared_tokens.keys())

        # Cross-stream redundancy: per-modality CKA between shared and residual
        # tokens, penalized so the two streams carry distinct information.
        # Computed over rows where the modality is present.
        if self.cross_stream_weight > 0.0:
            for mod_name in present_mods:
                m = alignment_output.modality_mask[mod_name]
                if m.sum() < 2:
                    continue
                s = alignment_output.shared_tokens[mod_name][m]
                r = alignment_output.residual_tokens[mod_name][m]
                cross_stream = cross_stream + self._cka_loss(s, r)
                n_cross += 1
        cross_stream = cross_stream / max(n_cross, 1)

        # VICReg over all pairs of present modalities. Each pair is weighted by
        # its inverse modality-pair frequency (self.pair_weights) so abundant
        # pairs (gaia/tess/lamost) don't drown out rare cross-survey pairs; the
        # result is the weighted mean. Empty pair_weights => all weights 1.0 =>
        # plain unweighted mean (original behavior).
        weight_sum = 0.0
        for i in range(len(present_mods)):
            for j in range(i + 1, len(present_mods)):
                mod_a = present_mods[i]
                mod_b = present_mods[j]

                mask_a = alignment_output.modality_mask[mod_a]
                mask_b = alignment_output.modality_mask[mod_b]
                valid = mask_a & mask_b

                if valid.sum() < 2:  # need at least 2 for variance
                    continue

                s_a = alignment_output.shared_tokens[mod_a][valid]
                s_b = alignment_output.shared_tokens[mod_b][valid]

                # A pair the sampler never counted (astrometry pairs, aux_as_modality) takes the smallest
                # counted weight, since astrometry is present for 94% of stars and its pairs are the most abundant.
                w = self.pair_weights.get(frozenset((mod_a, mod_b)),
                                          min(self.pair_weights.values(), default=1.0))
                w_rows = None
                if self.vicreg_measure == "uniform":
                    if q is None:
                        raise ValueError("vicreg_measure='uniform' needs q")
                    w_rows = (1.0 / q[valid].float()).clamp(max=20.0)
                if self.expander is not None:
                    pair_loss = self._vicreg_loss(
                        self.expander(s_a), self.expander(s_b), w=w_rows)
                else:
                    pair_loss = self._vicreg_loss(s_a, s_b, w=w_rows)
                if self.predictors is not None:
                    # Prediction replaces equality; variance/covariance keep their weights.
                    tgt = target_shared or alignment_output.shared_tokens
                    def pred(s, x, y):
                        t = tgt[y].detach().float()
                        if self.jepa_target_standardize:
                            ty = t[alignment_output.modality_mask[y]]
                            t = (t - ty.mean(0)) / (ty.std(0) + 1e-4)
                        k = f"{x}_to_{y}".replace(".", "_")
                        return torch.nn.functional.mse_loss(self.predictors[k](s).float(), t[valid])
                    pair_loss["invariance"] = (
                        pred(s_a, mod_a, mod_b) + pred(s_b, mod_b, mod_a)) / 2
                    if self.jepa_token_invariance > 0:  # direct agreement of the two tokens (12g repair)
                        pair_loss["invariance"] = pair_loss["invariance"] + self.jepa_token_invariance * (
                            torch.nn.functional.mse_loss(s_a.float(), s_b.float()))
                    pair_loss["vicreg"] = (
                        self.inv_weight * pair_loss["invariance"]
                        + self.var_weight * pair_loss["variance"]
                        + self.cov_weight * pair_loss["covariance"])
                vicreg_total = vicreg_total + w * pair_loss["vicreg"]
                vicreg_inv = vicreg_inv + w * pair_loss["invariance"]
                vicreg_var = vicreg_var + w * pair_loss["variance"]
                vicreg_cov = vicreg_cov + w * pair_loss["covariance"]
                weight_sum += w
                n_pairs += 1

        denom = weight_sum if weight_sum > 0 else 1.0
        vicreg_total = vicreg_total / denom
        vicreg_inv = vicreg_inv / denom
        vicreg_var = vicreg_var / denom
        vicreg_cov = vicreg_cov / denom

        # Residual supervision. When self.v12 is None or n_quantiles == 1 the
        # head output is [B, n_targets] (reshaped to [B, n_targets, 1]) and the
        # non-v12 branch reduces to MSE on pred[:, k, 0] == pred[:, k] — the
        # v11 path bit-identically.
        residual_loss = torch.tensor(0.0, device=device)
        learned_loss_accum = torch.tensor(0.0, device=device)
        n_res = 0
        # Pre-populate per-(mod, v12-target) diagnostic keys with zeros so the
        # output dict's schema is deterministic across batches (a batch where
        # a particular pair has no GT-labelled stars and no admitted stars
        # still emits the key, just with value 0). The CSV logger relies on
        # this for a fixed-column schema.
        per_target_diag: dict[str, Tensor] = {}
        if self.v12 is not None and self.v12.enabled:
            zero = torch.tensor(0.0, device=device)
            for mod_name, targets_list in (
                self.config.modality_specific_targets.items()
            ):
                for target_name in targets_list:
                    if target_name not in self.v12_target_set:
                        continue
                    per_target_diag[
                        f"residual_gt_{mod_name}_{target_name}"
                    ] = zero
                    per_target_diag[
                        f"residual_learned_{mod_name}_{target_name}"
                    ] = zero
                    per_target_diag[
                        f"n_learned_{mod_name}_{target_name}"
                    ] = zero
        if catalog is not None and catalog_labels is not None:
            label_idx = {name: i for i, name in enumerate(catalog_labels)}
            for mod_name in present_mods:
                key = mod_name.replace(".", "_")
                if mod_name not in self.config.modality_specific_targets:
                    continue
                if key not in self.residual_probes:
                    continue
                r = (alignment_output.shared_tokens if self.residual_from_shared
                     else alignment_output.residual_tokens)[mod_name]
                m = alignment_output.modality_mask[mod_name]
                targets_list = self.config.modality_specific_targets[mod_name]
                pred_flat = self.residual_probes[key](r)  # [B, n_t * n_q]
                pred = pred_flat.view(
                    pred_flat.shape[0], len(targets_list), self.n_quantiles
                )                                          # [B, n_t, n_q]
                # Per-modality accumulator. With residual_per_modality_norm the
                # modality contributes ONE mean-over-its-targets term, so a
                # modality with 13 targets (galah + abundances) does not swamp
                # one with 1-2. Off => the original sum-over-(mod,target).
                mod_loss = torch.tensor(0.0, device=device)
                mod_n = 0
                for k, target_name in enumerate(targets_list):
                    if target_name not in label_idx:
                        continue
                    target_vals = catalog[:, label_idx[target_name]]
                    valid_mask = m & ~torch.isnan(target_vals)
                    if valid_mask.sum() == 0:
                        continue

                    use_v12 = (
                        self.v12 is not None
                        and self.v12.enabled
                        and target_name in self.v12_target_set
                    )

                    if use_v12:
                        # GT slice: full CQR pinball loss over all n_quantiles.
                        # CQR expects preds [N, n_labels, n_q] + target [N, n_labels];
                        # n_labels=1 here since we loop per-target.
                        pred_gt = pred[valid_mask, k, :].unsqueeze(1)  # [N, 1, n_q]
                        tgt_gt = target_vals[valid_mask].unsqueeze(1)  # [N, 1]
                        gt_loss = self.cqr_loss_mean(pred_gt, tgt_gt)
                        mod_loss = mod_loss + gt_loss
                        mod_n += 1
                        per_target_diag[
                            f"residual_gt_{mod_name}_{target_name}"
                        ] = gt_loss.detach()
                    else:
                        # Non-v12 path: MSE on median quantile only. When
                        # n_quantiles=1, median_q_idx=0 and this is exactly
                        # v11's mse_loss(pred[valid_mask, k], target_vals[...]).
                        pred_med = pred[valid_mask, k, self.median_q_idx]
                        gt_loss = torch.nn.functional.mse_loss(
                            pred_med, target_vals[valid_mask]
                        )
                        mod_loss = mod_loss + gt_loss
                        mod_n += 1

                    # Learned-truth contribution (v12 only). Skipped entirely if
                    # v12 inactive, no learned_truth dict, or no admissions for
                    # this (mod, target).
                    if (use_v12 and v12_active and learned_truth is not None
                            and mod_name in learned_truth
                            and target_name in learned_truth[mod_name]):
                        lt = learned_truth[mod_name][target_name]
                        lt_mask = lt["mask"] & m  # belt-and-suspenders
                        n_admitted = int(lt_mask.sum().item())
                        per_target_diag[
                            f"n_learned_{mod_name}_{target_name}"
                        ] = torch.tensor(float(n_admitted), device=device)
                        if n_admitted > 0:
                            pred_lt = pred[lt_mask, k, :].unsqueeze(1)
                            tgt_lt = lt["label"][lt_mask].unsqueeze(1)
                            w_lt = lt["weight"][lt_mask]                 # [N]
                            # Per-sample CQR loss: shape [N] after our
                            # internal reduce-over-quantiles-and-pairs.
                            per_sample = self.cqr_loss_per_sample(pred_lt, tgt_lt)
                            # Defensive flatten — CQR with reduction=None can
                            # return [N], [N, 1], or [N, n_pairs] depending on
                            # the impl. Mean over trailing dims gives [N].
                            if per_sample.ndim > 1:
                                per_sample = per_sample.flatten(1).mean(dim=1)
                            w_sum = w_lt.sum().clamp_min(1e-8)
                            lt_loss = (per_sample * w_lt).sum() / w_sum
                            learned_loss_accum = (
                                learned_loss_accum + lt_loss
                            )
                            per_target_diag[
                                f"residual_learned_{mod_name}_{target_name}"
                            ] = lt_loss.detach()

                # Flush this modality's accumulator.
                if mod_n > 0:
                    if self.residual_per_modality_norm:
                        # One term per MODALITY: mean over its own targets, so
                        # the residual loss is a mean over modalities and the
                        # per-modality weight is independent of target count.
                        residual_loss = residual_loss + mod_loss / mod_n
                        n_res += 1
                    else:
                        # Original behaviour: one term per (modality, target).
                        residual_loss = residual_loss + mod_loss
                        n_res += mod_n

        residual_loss = residual_loss / max(n_res, 1)
        residual_gt_only = residual_loss.detach().clone()
        # Mean-normalize learned loss the same way (one contribution per
        # (mod, target) with admissions) so it's on a comparable scale to GT.
        n_learned = sum(
            1 for k in per_target_diag
            if k.startswith("residual_learned_")
        )
        if n_learned > 0:
            learned_loss_accum = learned_loss_accum / n_learned
        residual_learned_mean = learned_loss_accum.detach().clone()
        residual_loss = residual_loss + self.lambda_learned * learned_loss_accum

        # Laplacian smoothness on the pooled per-star shared token.
        # VICReg's variance + covariance terms are equally well satisfied by a
        # whitened cluster-mixture (a fragmented embedding) as by a coherent
        # manifold — they constrain pair invariance and per-dimension moments
        # but not global geometry. This term penalizes the Dirichlet energy of
        # the shared embedding over a k-NN graph built in a FIXED physical-label
        # space, making a coherent manifold the preferred minimum so training
        # to convergence no longer fragments.
        smoothness = torch.tensor(0.0, device=device)
        coord_loss = torch.tensor(0.0, device=device)
        smooth_diag: dict[str, Tensor] = {}
        if ((self.smooth_weight > 0.0 or self.coord_weight > 0.0)
                and catalog is not None and catalog_labels is not None):
            # Pool per-modality shared tokens into one token per star. The
            # invariance term already drives matched modalities together, so
            # the masked mean is a stable per-star representative.
            z_sum = torch.zeros(B, self.config.d_shared, device=device)
            cnt = torch.zeros(B, 1, device=device)
            for mod_name in present_mods:
                m = alignment_output.modality_mask[mod_name].unsqueeze(1).float()
                z_sum = z_sum + alignment_output.shared_tokens[mod_name] * m
                cnt = cnt + m
            z_star = z_sum / cnt.clamp_min(1.0)              # [B, d_shared]

        if (self.coord_weight > 0.0
                and catalog is not None and catalog_labels is not None):
            # Same node set as the Laplacian (finite coordinates, >=1 modality).
            ref = catalog[:, [catalog_labels.index(c) for c in self.smooth_ref_labels]]
            ok = torch.isfinite(ref).all(dim=1) & (cnt.squeeze(1) > 0)
            if int(ok.sum()) > 0:
                coord_loss = torch.nn.functional.mse_loss(
                    self.coord_head(z_star[ok]).float(), ref[ok].float())

        if (self.smooth_weight > 0.0
                and catalog is not None and catalog_labels is not None):
            ref_idx = [catalog_labels.index(c) for c in self.smooth_ref_labels
                       if c in catalog_labels]
            if ref_idx:
                ref = catalog[:, ref_idx]                    # [B, n_ref]
                ok = torch.isfinite(ref).all(dim=1) & (cnt.squeeze(1) > 0)
                if int(ok.sum()) >= self.smooth_k + 1:
                    if self.smooth_graph == "knn_alpha0":
                        smoothness = self._laplacian_smoothness(
                            z_star[ok], ref[ok])
                    elif self.smooth_graph == "table_alpha1":
                        # Node set = FAME's (finite teff, logg) stars, so the
                        # control differs from eps_alpha1 ONLY in its edges.
                        if graph is None:
                            raise ValueError("table_alpha1 needs graph=")
                        smoothness, smooth_diag = self._table_kernel_smoothness(
                            z_star[ok],
                            {b: (c[ok], qb[ok], e)
                             for b, (c, qb, e) in graph.items()})
                        smooth_diag["smooth_n_valid"] = ok.sum().float()
                    elif self.smooth_graph == "latent_alpha1":
                        smoothness, smooth_diag = self._latent_kernel_smoothness(
                            z_star[ok])
                        smooth_diag["smooth_n_valid"] = ok.sum().float()
                    else:
                        smoothness, smooth_diag = self._eps_kernel_smoothness(
                            z_star[ok], ref[ok],
                            q[ok] if q is not None else None)
                        smooth_diag["smooth_n_valid"] = ok.sum().float()

        out = {
            "total": (vicreg_total + residual_loss
                      + self.cross_stream_weight * cross_stream
                      + self.smooth_weight * smoothness
                      + self.coord_weight * coord_loss),
            "vicreg": vicreg_total,
            "vicreg_inv": vicreg_inv,
            "vicreg_var": vicreg_var,
            "vicreg_cov": vicreg_cov,
            "vicreg_cross_stream": cross_stream,
            "vicreg_smoothness": smoothness,
            "residual": residual_loss,
        }
        if self.coord_weight > 0.0:
            out["shared_coord"] = coord_loss
        if self.smooth_graph != "knn_alpha0":
            # eps-graph diagnostics: always present in eps_* modes so the CSV
            # schema is fixed for the run (zeros when the term was skipped).
            out["smooth_zero_nbr_frac"] = smooth_diag.get(
                "smooth_zero_nbr_frac", torch.tensor(0.0, device=device))
            out["smooth_mean_nbr"] = smooth_diag.get(
                "smooth_mean_nbr", torch.tensor(0.0, device=device))
            out["smooth_n_valid"] = smooth_diag.get(
                "smooth_n_valid", torch.tensor(0.0, device=device))
        if self.smooth_graph == "latent_alpha1":
            out["smooth_eps_eff"] = smooth_diag.get(
                "smooth_eps_eff", torch.tensor(0.0, device=device))
        # v12 diagnostics: only emit when v12 is on, otherwise the output dict
        # is byte-identical to v11.
        if self.v12 is not None and self.v12.enabled:
            out["residual_gt"] = residual_gt_only
            out["residual_learned"] = residual_learned_mean
            out.update(per_target_diag)
        return out
