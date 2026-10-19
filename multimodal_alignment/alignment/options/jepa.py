"""JEPA-with-bottleneck loss (alignment v2, replaces v1 Option B).

For each (source, target) modality pair the network's shared bottleneck
``s_a`` is mapped through a small predictor MLP to ``ẑ_b``, which is
regressed (MSE) against ``sg(s_b)`` — the target's bottleneck token, with
gradient stopped on the target side so only the source path receives
training signal. This is JEPA's defining stop-grad-on-aligned-embedding
pattern, applied at the ``d_shared``-dim bottleneck rather than the full
post-transformer ``d_model``-dim hidden state. The bottleneck step is a
deliberate enhancement over strict I-JEPA: it forces compression of
cross-modally-predictable signal into a low-rank shared subspace, which is
what downstream consumers (SAE, concept directions) need.

Target encoder: by default there is **no** EMA — the target is the online
network's own ``s_b`` with a stop-grad. That variant has no anti-collapse
term at all (``s_i = const`` is its global minimum) and did collapse in
``align_vanilla_jepa`` (R@1 0.0002, effective rank 0.075). Passing
``target_shared`` (the trainer builds it from a momentum copy of the
alignment module when ``jepa_ema_momentum > 0``) restores the canonical
I-JEPA / BYOL recipe — momentum target + asymmetric predictor + stop-grad —
which is what actually keeps the representation from collapsing.

Per-pair direction selection by Algorithm 1 (carries over from v1) picks
the source modality with higher Δ_CP for each unordered pair.

An optional residual supervision term keeps ``r_i`` from collapsing to
noise (same modality-specific label probes as Supervised). Default weight
``λ_res = 0.5``.

Spec reference: ``specs/prompts/fixes/alignment_v2_shared_backbone.md``.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from multimodal_alignment.alignment.module import AlignmentConfig, AlignmentOutput
from multimodal_alignment.alignment.options.pair_weighting import (
    pair_weights_from_counts)


def _build_predictor(d_shared: int, hidden_mult: float = 2.0,
                     dropout: float = 0.0, norm: str = "none") -> nn.Sequential:
    """Small MLP s_a → ẑ_b in the shared bottleneck space.

    ``norm="batchnorm"`` inserts BatchNorm1d after the hidden Linear, i.e.
    BYOL's actual predictor (Linear → BN → act → Linear). Together with the
    stop-grad and the EMA target this is the configuration BYOL's ablations
    found resists collapse; the normalization-free variant (``"none"``, the
    default, unchanged from before) has nothing stopping the tokens from
    shrinking uniformly, since the MSE objective is not scale-invariant.
    """
    h = max(int(d_shared * hidden_mult), d_shared)
    layers: list[nn.Module] = [nn.Linear(d_shared, h)]
    if norm == "batchnorm":
        layers.append(nn.BatchNorm1d(h))
    elif norm != "none":
        raise ValueError(
            f"jepa_predictor_norm must be 'none' or 'batchnorm', got {norm!r}")
    layers += [nn.GELU(), nn.Dropout(dropout), nn.Linear(h, d_shared)]
    return nn.Sequential(*layers)


class _TransformerPredictor(nn.Module):
    """Small-transformer predictor ``s_a → ẑ_b`` in the shared bottleneck.

    The bottleneck token ``s_a`` (dim ``d_shared``) is reshaped into
    ``n_tokens`` sub-tokens of width ``d_shared // n_tokens``, given learnable
    positional embeddings, passed through ``n_layers`` pre-norm transformer
    encoder layers, then flattened back and linearly projected to ``d_shared``.
    Reshaping is what gives self-attention something to mix over — a literal
    1-token transformer would just be an MLP.
    """

    def __init__(
        self,
        d_shared: int,
        n_tokens: int = 8,
        n_layers: int = 2,
        n_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        if d_shared % n_tokens != 0:
            raise ValueError(
                f"d_shared={d_shared} must be divisible by "
                f"jepa_predictor_n_tokens={n_tokens}"
            )
        d_tok = d_shared // n_tokens
        if d_tok % n_heads != 0:
            raise ValueError(
                f"sub-token width d_shared//n_tokens={d_tok} must be divisible "
                f"by jepa_predictor_n_heads={n_heads}"
            )
        self.n_tokens = n_tokens
        self.d_tok = d_tok
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, d_tok))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_tok,
            nhead=n_heads,
            dim_feedforward=max(int(d_tok * mlp_ratio), d_tok),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        # enable_nested_tensor=False: norm_first layers can't use the nested-
        # tensor fast path anyway, and leaving it True spams a warning per
        # predictor (20 of them) at construction.
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=n_layers, enable_nested_tensor=False,
        )
        self.out = nn.Linear(d_shared, d_shared)

    def forward(self, x: Tensor) -> Tensor:           # x: (B, d_shared)
        B = x.shape[0]
        t = x.view(B, self.n_tokens, self.d_tok) + self.pos
        t = self.encoder(t)
        return self.out(t.reshape(B, -1))


class JEPALoss(nn.Module):
    """JEPA-with-bottleneck loss for alignment v2.

    Parameters
    ----------
    config : AlignmentConfig
        Alignment configuration with ``d_shared``, ``modality_dims``, etc.
    lambda_res : float
        Weight on the optional residual-supervision term. Default 0.5.
    predictor_type : str
        ``"mlp"`` (default) — the 2-layer MLP predictor; ``"transformer"`` —
        the small-transformer predictor (:class:`_TransformerPredictor`).
    predictor_hidden_mult : float
        MLP predictor: hidden dim = ``predictor_hidden_mult * d_shared``.
        Transformer predictor: reused as the encoder-layer ``mlp_ratio``.
    predictor_dropout : float
        Dropout in the predictor (both types).
    predictor_norm : str
        MLP predictor only. ``"none"`` (default) or ``"batchnorm"`` — see
        :func:`_build_predictor`. The transformer predictor is already
        pre-norm, so this knob does not apply to it.
    predictor_n_tokens, predictor_n_layers, predictor_n_heads : int
        Transformer-predictor only. ``d_shared`` is reshaped into
        ``predictor_n_tokens`` sub-tokens; ``predictor_n_layers`` encoder
        layers; ``predictor_n_heads`` attention heads. Ignored for ``"mlp"``.
    """

    def __init__(
        self,
        config: AlignmentConfig,
        lambda_res: float = 0.5,
        predictor_type: str = "mlp",
        predictor_hidden_mult: float = 2.0,
        predictor_dropout: float = 0.0,
        predictor_n_tokens: int = 8,
        predictor_n_layers: int = 2,
        predictor_n_heads: int = 4,
        predictor_norm: str = "none",
    ):
        super().__init__()
        self.config = config
        self.lambda_res = lambda_res
        if predictor_type not in ("mlp", "transformer"):
            raise ValueError(
                f"predictor_type must be 'mlp' or 'transformer', got {predictor_type!r}"
            )
        self.predictor_type = predictor_type
        # BatchNorm needs >1 row to compute batch statistics; torch raises on a
        # 1-row batch in training mode. Used by forward() to skip pairs that are
        # present in only one star of the batch.
        self.predictor_needs_batch_stats = (
            predictor_type == "mlp" and predictor_norm == "batchnorm"
        )

        def _new_predictor() -> nn.Module:
            if predictor_type == "mlp":
                return _build_predictor(
                    config.d_shared,
                    hidden_mult=predictor_hidden_mult,
                    dropout=predictor_dropout,
                    norm=predictor_norm,
                )
            return _TransformerPredictor(
                config.d_shared,
                n_tokens=predictor_n_tokens,
                n_layers=predictor_n_layers,
                n_heads=predictor_n_heads,
                mlp_ratio=predictor_hidden_mult,
                dropout=predictor_dropout,
            )

        # One predictor per ordered (src, tgt) pair so each direction can learn
        # its own asymmetric mapping. Direction selection (Algorithm 1) picks
        # which direction is actually used at training time.
        self.predictors = nn.ModuleDict()
        for src in config.modality_dims:
            for tgt in config.modality_dims:
                if src == tgt:
                    continue
                pair_key = f"{src.replace('.','_')}_to_{tgt.replace('.','_')}"
                self.predictors[pair_key] = _new_predictor()

        # Optional residual supervision (same as Option A / Supervised).
        self.modality_targets = config.modality_specific_targets
        self.residual_probes = nn.ModuleDict()
        for mod_name, targets in self.modality_targets.items():
            if targets:
                key = mod_name.replace(".", "_")
                self.residual_probes[key] = nn.Linear(
                    config.d_res, len(targets)
                )

        self.pair_weighting = getattr(config, "pair_weighting", "none")
        # {frozenset({src, tgt}): weight} — populated by set_pair_weights().
        # Empty => every pair weight 1.0 => plain unweighted mean over pairs.
        self.pair_weights: dict[frozenset, float] = {}

    def set_pair_weights(self, pair_count: dict) -> None:
        """Populate inverse-frequency modality-pair weights from a
        ``{frozenset({mod_a, mod_b}): count}`` table. No-op when
        ``pair_weighting='none'``."""
        self.pair_weights = pair_weights_from_counts(
            self.pair_weighting, pair_count)

    def predict_cross_modal(self, s_src: Tensor, src: str, tgt: str) -> Tensor:
        pair_key = f"{src.replace('.','_')}_to_{tgt.replace('.','_')}"
        return self.predictors[pair_key](s_src)

    def forward(
        self,
        alignment_output: AlignmentOutput,
        catalog: Tensor | None,
        catalog_labels: list[str] | None,
        direction_selections: dict[frozenset[str], str] | None = None,
        target_shared: dict[str, Tensor] | None = None,
    ) -> dict[str, Tensor]:
        """Compute JEPA-with-bottleneck loss.

        Parameters
        ----------
        alignment_output : AlignmentOutput
            Contains shared_tokens and residual_tokens per present modality.
        catalog : Tensor [B, n_labels], optional
            For optional residual supervision. NaN for missing.
        catalog_labels : list[str], optional
            Names of catalog columns matching ``catalog``.
        direction_selections : dict, optional
            ``{frozenset({src, tgt}): selected_source_modality}`` from
            Algorithm 1. If provided, only the selected direction is used per
            pair. If None, both directions are used (and averaged).
        target_shared : dict, optional
            ``{modality: [B, d_shared]}`` from a momentum (EMA) copy of the
            alignment module. When given, these are the regression targets
            (canonical I-JEPA); when None the targets are the online network's
            own ``s_b.detach()`` (the original, collapse-prone variant).
        """
        device = next(iter(alignment_output.shared_tokens.values())).device
        jepa_loss = torch.tensor(0.0, device=device)
        n_pairs = 0
        weight_sum = 0.0

        present_mods = list(alignment_output.shared_tokens.keys())

        # Each directed pair is weighted by its inverse modality-pair frequency
        # (self.pair_weights, keyed by the unordered pair) so abundant pairs
        # don't dominate; jepa_loss is the weighted mean. Empty pair_weights =>
        # all weights 1.0 => plain unweighted mean (original behavior).
        for src in present_mods:
            for tgt in present_mods:
                if src == tgt:
                    continue

                pair_key = frozenset({src, tgt})
                if direction_selections and pair_key in direction_selections:
                    if direction_selections[pair_key] != src:
                        continue

                src_mask = alignment_output.modality_mask[src]
                tgt_mask = alignment_output.modality_mask[tgt]
                valid = src_mask & tgt_mask
                # Rare modality pairs (apogee<->galah and friends) occasionally
                # land a batch where exactly one star has both modalities. A
                # BatchNorm predictor cannot consume that 1-row batch, so those
                # pairs are dropped from the step; the MSE of a single row is
                # noise anyway. Threshold stays at 1 for the norm-free
                # predictor so the default path is bit-identical to before.
                min_valid = 2 if self.predictor_needs_batch_stats else 1
                if valid.sum() < min_valid:
                    continue

                s_src = alignment_output.shared_tokens[src]
                # stop-grad on the target side. With an EMA target encoder the
                # target comes from the momentum copy (already grad-free);
                # without one it is the online net's own token, detached.
                if target_shared is not None and tgt in target_shared:
                    s_tgt = target_shared[tgt].detach()
                else:
                    s_tgt = alignment_output.shared_tokens[tgt].detach()

                w = self.pair_weights.get(pair_key, 1.0)
                # Predict on the PRESENT rows only. The heads zero out absent
                # modalities, so passing the full batch would feed the
                # predictor a pile of zero rows — row-wise for a plain MLP
                # (identical result, wasted compute), but it would corrupt the
                # batch statistics of a BatchNorm predictor, where roughly half
                # the rows are absent on the min1 population.
                z_hat = self.predict_cross_modal(s_src[valid], src, tgt)
                loss = torch.nn.functional.mse_loss(z_hat, s_tgt[valid])
                jepa_loss = jepa_loss + w * loss
                weight_sum += w
                n_pairs += 1

        jepa_loss = jepa_loss / (weight_sum if weight_sum > 0 else 1.0)

        # Optional residual supervision (label regression on r_i).
        residual_loss = torch.tensor(0.0, device=device)
        n_res = 0
        if catalog is not None and catalog_labels is not None:
            label_idx = {name: i for i, name in enumerate(catalog_labels)}
            for mod_name in present_mods:
                key = mod_name.replace(".", "_")
                if mod_name not in self.modality_targets:
                    continue
                if key not in self.residual_probes:
                    continue
                r = alignment_output.residual_tokens[mod_name]
                m = alignment_output.modality_mask[mod_name]
                targets_list = self.modality_targets[mod_name]
                pred = self.residual_probes[key](r)
                for j, target_name in enumerate(targets_list):
                    if target_name not in label_idx:
                        continue
                    tvals = catalog[:, label_idx[target_name]]
                    valid = m & ~torch.isnan(tvals)
                    if valid.sum() > 0:
                        loss = torch.nn.functional.mse_loss(
                            pred[valid, j], tvals[valid]
                        )
                        residual_loss = residual_loss + loss
                        n_res += 1
        residual_loss = residual_loss / max(n_res, 1)

        # Collapse monitor. JEPA's degenerate optimum is s_i = const, which
        # drives every per-dimension std to 0 while `jepa` looks great. This
        # is the only column that distinguishes "learned" from "collapsed",
        # so it is logged every step rather than left to post-hoc eval.
        tok_src = target_shared if target_shared is not None else (
            alignment_output.shared_tokens)
        std_accum = torch.tensor(0.0, device=device)
        n_std = 0
        for mod_name in present_mods:
            if mod_name not in tok_src:
                continue
            m = alignment_output.modality_mask[mod_name]
            if m.sum() < 2:
                continue
            std_accum = std_accum + tok_src[mod_name][m].detach().std(dim=0).mean()
            n_std += 1
        target_std = std_accum / max(n_std, 1)

        total = jepa_loss + self.lambda_res * residual_loss
        return {
            "total": total,
            "jepa": jepa_loss,
            "residual": residual_loss,
            "target_std": target_std,
        }
