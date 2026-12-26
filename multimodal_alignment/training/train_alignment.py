"""
Alignment training loop for Options A, B, C.

Trains AlignmentModule projection heads with frozen encoder features.
Fully resumable checkpoints, all loss terms logged individually.

Usage:
    python -m multimodal_alignment.training.train_alignment --config configs/training/alignment_default.yaml
    python -m multimodal_alignment.training.train_alignment --option A --smoke-test
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from multimodal_alignment.alignment.module import (
    AlignmentModule, AlignmentConfig, AlignmentOutput, V12Config,
)
from multimodal_alignment.alignment.backbone import BackboneConfig
from multimodal_alignment.alignment.latent_backbone import (
    LatentBackboneConfig, remap_legacy_state_dict)
from multimodal_alignment.alignment.v12_learned_truth import (
    LearnedTruthState, V12SplitsSpec, make_v12_splits,
    save_splits, load_splits, refresh_learned_truth,
)
from multimodal_alignment.alignment.options.option_a import OptionALoss
from multimodal_alignment.alignment.options.option_b import OptionBLoss
from multimodal_alignment.alignment.options.option_c import OptionCLoss
from multimodal_alignment.alignment.options.jepa import JEPALoss
from multimodal_alignment.alignment.options.supervised import SupervisedLoss
from multimodal_alignment.alignment.options.vicreg import VICRegLoss
from multimodal_alignment.alignment.diagnostics import (
    run_all_diagnostics, direction_selections_from_diagnostics,
)
from multimodal_alignment.dataset import (
    MultimodalRecordDataset, collate_records, MODALITY_NAMES, CATALOG_LABELS,
    _resolve_catalog_col, _DERIVED_LABELS, AUX_DIM,
)
from util.paths import load_yaml
from util.sky_split import align_split, ENV as SKY_ENV
from multimodal_alignment.training.sampling import (
    ModalityPairBalancedSampler, subsample_indices,
    build_stratified_min1_subset, MixedModalitySampler,
)
from multimodal_alignment.alignment.recon import ReconDecoder, mask_features


# ---------------------------------------------------------------------------
# Distributed (multi-GPU / multi-node) helpers. Single-GPU path is unaffected:
# every distributed branch is gated on world_size > 1. We use manual gradient
# all-reduce rather than DistributedDataParallel so that the loss module's
# parameters (residual_probes) and the separately-invoked recon_decoder are all
# synced — DDP would only hook modules whose .forward() is the compute path, and
# recon_decoder.forward_loss() / loss_module() are called outside a single graph.
# ---------------------------------------------------------------------------

def _dist_info() -> tuple[int, int, int]:
    """(rank, world_size, local_rank) from torchrun or SLURM srun env."""
    rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", 0)))
    world = int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", 1)))
    local = int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", 0)))
    return rank, world, local


def _maybe_init_distributed() -> tuple[int, int, int]:
    rank, world, local = _dist_info()
    if world > 1:
        import torch.distributed as dist
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl", rank=rank, world_size=world)
        if torch.cuda.is_available():
            torch.cuda.set_device(local)
    return rank, world, local


def _broadcast_params(modules, src: int = 0) -> None:
    """Make every rank's params + buffers identical to src's (start-of-run)."""
    import torch.distributed as dist
    for m in modules:
        if m is None:
            continue
        for p in list(m.parameters()) + list(m.buffers()):
            dist.broadcast(p.data, src=src)


def _allreduce_grads(params, world: int) -> None:
    """Average gradients across ranks in-place (DDP-equivalent for SGD).

    CRITICAL for multi-node correctness: every rank MUST issue the same number
    of collectives, in the same order, or NCCL desyncs and the whole job hangs
    until the 600s watchdog aborts it. With the n>=1 dataset, per-modality params (recon-decoder heads,
    residual probes) only receive a grad when that modality appears in the LOCAL
    batch — so `if p.grad is not None` would skip a *different* subset on each
    rank → off-by-one collective counts → hang. Instead we all-reduce EVERY
    param's grad, materializing a zero grad where it's missing. That matches DDP
    semantics exactly: an absent grad contributes zero to the sum, and we always
    divide by `world` (the mean is over the global batch, not the present subset).
    """
    import torch.distributed as dist
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        p.grad /= world


class _NullLogger:
    """No-op logger for non-rank-0 processes (CSV written once, by rank 0)."""
    def log(self, row):  # noqa: D401
        pass

    def close(self):
        pass


# v1 → v2 option-name aliases. v1 config files use {A, B, C}; v2 configs use
# {supervised, jepa, vicreg}. Internally we normalize to the v2 names except
# where backbone=None (then we keep the v1 loss classes for bit-for-bit
# reproducibility of the v1 K×L runs).
V1_OPTIONS = {"A", "B", "C"}
V2_OPTIONS = {"supervised", "jepa", "vicreg"}
V1_TO_V2 = {"A": "supervised", "B": "jepa", "C": "vicreg"}
V2_TO_V1 = {v: k for k, v in V1_TO_V2.items()}


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
MASTER_SEED = 42


def seed_everything(seed: int = MASTER_SEED):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Training config
# ---------------------------------------------------------------------------

def default_train_config() -> dict:
    return {
        "option": "A",
        "lr": 1e-4,
        "final_lr": 1e-5,
        "weight_decay": 1e-4,
        "warmup_steps": 1000,
        "batch_size": 256,
        "max_epochs": 100,
        "early_stopping_patience": 5,
        # Val-loss key monitored for early-stop + best-checkpoint selection.
        # "total" = the full training loss. A "+"-joined key list sums those
        # components instead — e.g. "vicreg_inv+vicreg_var" selects on
        # alignment quality and excludes the VICReg covariance regularizer,
        # which is unsatisfiable at d_shared>>effective-rank, rises every
        # epoch, dominates "total", and otherwise freezes the checkpoint early.
        "early_stop_metric": "total",
        "checkpoint_every_steps": 1000,
        "max_wallclock_hours": 24,
        "precision": "bf16",
        "num_workers": 4,
        "log_every_steps": 50,
        "seed": MASTER_SEED,
        # Alignment dims
        "d_shared": 64,
        "d_res": 192,
        "hidden_dim": 512,
        "n_layers": 2,
        "dropout": 0.1,
        # Data
        "cache_root": "data/encoder_cache",
        "master_path": "data/master_crossmatch.parquet",
        "splits_dir": "data/splits",
        "modalities": None,  # None → all available; list → restrict (Stage 1.10 K×L)
        "anchor": "gaia_source_id",  # crossmatch column the dataset keys on
        "cache_dirs": None,          # explicit per-modality cache dirs (deterministic)
        "subsample_size": None,      # fixed seeded train subsample (sweep: 200000)
        "subsample_seed": 42,
        # Output
        "log_dir": "logs/alignment",
        "exp_name": None,  # auto-generated if None
    }


# ---------------------------------------------------------------------------
# CSV Logger
# ---------------------------------------------------------------------------

class CSVLogger:
    """Append-only CSV logger for loss terms."""

    def __init__(self, path: str, fieldnames: list[str]):
        self.path = path
        self.fieldnames = ["step", "epoch", "wallclock_s"] + fieldnames
        self._file = open(path, "a", newline="")
        self._writer = csv.DictWriter(self._file, self.fieldnames)
        if os.path.getsize(path) == 0:
            self._writer.writeheader()
            self._file.flush()

    def log(self, row: dict):
        self._writer.writerow({k: row.get(k, "") for k in self.fieldnames})
        self._file.flush()

    def close(self):
        self._file.close()


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def ema_update(ema_module: AlignmentModule, module: AlignmentModule, m: float):
    """In-place momentum update of the JEPA target encoder.

    ``theta_target <- m * theta_target + (1 - m) * theta_online`` over
    parameters; buffers are copied outright (they are running statistics, not
    learned weights). Matches the BYOL / I-JEPA target-encoder update.
    """
    for p_t, p_o in zip(ema_module.parameters(), module.parameters()):
        p_t.mul_(m).add_(p_o.detach(), alpha=1.0 - m)
    for b_t, b_o in zip(ema_module.buffers(), module.buffers()):
        b_t.copy_(b_o)


def ema_momentum_at(step: int, total_steps: int, base: float,
                    final: float | None) -> float:
    """Cosine ramp of the EMA momentum from ``base`` to ``final``.

    ``final=None`` ⇒ constant ``base``. I-JEPA/BYOL ramp toward 1.0 so the
    target hardens as training converges; a constant momentum is the simpler
    (and here, default) choice.
    """
    if final is None or total_steps <= 0:
        return base
    frac = min(max(step / float(total_steps), 0.0), 1.0)
    return final - (final - base) * (math.cos(math.pi * frac) + 1.0) / 2.0


def save_checkpoint(
    path: str,
    module: AlignmentModule,
    loss_module: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler,
    epoch: int,
    global_step: int,
    best_val_loss: float,
    patience_counter: int,
    config: dict,
    ema_module: AlignmentModule | None = None,
):
    torch.save({
        "module_state_dict": module.state_dict(),
        # JEPA momentum target encoder. Absent for every other option and for
        # pre-EMA checkpoints; load_checkpoint tolerates both.
        "ema_module_state_dict": (
            ema_module.state_dict() if ema_module is not None else None),
        "loss_module_state_dict": loss_module.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "scaler_state_dict": scaler.state_dict() if scaler else None,
        "epoch": epoch,
        "global_step": global_step,
        "best_val_loss": best_val_loss,
        "patience_counter": patience_counter,
        "config": config,
        "rng_state": torch.random.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy_rng_state": np.random.get_state(),
    }, path)


def load_checkpoint(path: str, module, loss_module, optimizer, scheduler, scaler,
                    ema_module=None):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    module.load_state_dict(remap_legacy_state_dict(ckpt["module_state_dict"]))
    if ema_module is not None:
        ema_sd = ckpt.get("ema_module_state_dict")
        if ema_sd is None:
            # Resuming a pre-EMA (or non-JEPA) checkpoint: seed the target from
            # the online weights rather than silently keeping a random target,
            # which would inject a huge spurious JEPA loss on the first step.
            print("[ema] no ema_module_state_dict in checkpoint — "
                  "seeding target encoder from the online weights")
            ema_module.load_state_dict(
                remap_legacy_state_dict(ckpt["module_state_dict"]))
        else:
            ema_module.load_state_dict(remap_legacy_state_dict(ema_sd))
    loss_module.load_state_dict(ckpt["loss_module_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler and ckpt["scheduler_state_dict"]:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if scaler and ckpt["scaler_state_dict"]:
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    # Restore RNG states for exact reproducibility
    torch.random.set_rng_state(ckpt["rng_state"])
    if ckpt["cuda_rng_state"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(ckpt["cuda_rng_state"])
    np.random.set_state(ckpt["numpy_rng_state"])
    return ckpt["epoch"], ckpt["global_step"], ckpt["best_val_loss"], ckpt["patience_counter"]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_exclude_star_ids(path: str) -> set[int]:
    """Star ids that must never be seen in training or validation.

    Written for the held-out-edge transitivity experiment: to test whether the
    shared space can carry a LAMOST label to a Kepler-only input through OTHER
    surveys, every star that carries BOTH Kepler and LAMOST is removed from the
    alignment run, so that edge is never observed. Kepler-only and LAMOST-only
    stars stay, which is what makes the removed pair transitive-only.

    Accepts one id per line (.txt), a .npy int array, or a .parquet with a
    `gaia_source_id` column.
    """
    p = Path(path)
    if p.suffix == ".npy":
        return set(int(v) for v in np.load(p).tolist())
    if p.suffix == ".parquet":
        import pandas as pd
        return set(int(v) for v in
                   pd.read_parquet(p)["gaia_source_id"].tolist())
    with open(p) as f:
        return set(int(line.strip()) for line in f if line.strip())


def load_split_kids(splits_dir: str, fold: str) -> set[int]:
    path = os.path.join(splits_dir, f"multimodal_{fold}.txt")
    with open(path) as f:
        return set(int(line.strip()) for line in f if line.strip())


def make_split_subset(dataset: MultimodalRecordDataset, kid_set: set[int]) -> Subset:
    indices = [i for i, kid in enumerate(dataset.kids) if kid in kid_set]
    return Subset(dataset, indices)


# ---------------------------------------------------------------------------
# Option B: direction selection from cached features
# ---------------------------------------------------------------------------

def run_direction_selection(
    dataset: MultimodalRecordDataset,
    train_kids: set[int],
    config: dict,
    device: torch.device,
) -> dict[frozenset[str], str]:
    """Run Algorithm 1 on a subsample to select CP directions for Option B."""
    subsample_size = config.get("direction_selection_subsample_size", 5000)

    # Collect features for multi-modal stars
    all_kids = [k for k in dataset.kids if k in train_kids]
    rng = np.random.RandomState(config["seed"])
    sample_kids = rng.choice(all_kids, min(subsample_size, len(all_kids)), replace=False)

    embeddings: dict[str, list] = {}
    labels: list = []

    for kid in sample_kids:
        rec = dataset._build_record(int(kid))
        logg = rec["catalog"].get("logg")
        if logg is None:
            continue

        has_any = False
        for mod_name in dataset.modality_dims:
            t = rec["modalities"].get(mod_name)
            if t is not None:
                if mod_name not in embeddings:
                    embeddings[mod_name] = []
                embeddings[mod_name].append(t.numpy())
                has_any = True
            else:
                if mod_name not in embeddings:
                    embeddings[mod_name] = []
                embeddings[mod_name].append(None)

        if has_any:
            labels.append(logg)

    # Build aligned arrays per pair
    labels_arr = np.array(labels)
    clean_embeddings = {}
    for mod_name in embeddings:
        vecs = embeddings[mod_name]
        # Only keep indices where this modality is present
        clean_embeddings[mod_name] = vecs

    # Run diagnostics on pairs where both modalities have enough overlap
    from multimodal_alignment.alignment.diagnostics import run_pair_diagnostic
    mod_names = list(dataset.modality_dims.keys())
    results = []

    for i in range(len(mod_names)):
        for j in range(i + 1, len(mod_names)):
            ma, mb = mod_names[i], mod_names[j]
            if ma not in embeddings or mb not in embeddings:
                continue
            # Get indices where both are present
            valid_idx = []
            for k in range(len(labels)):
                if (embeddings[ma][k] is not None and
                    embeddings[mb][k] is not None):
                    valid_idx.append(k)

            if len(valid_idx) < 100:
                continue

            z_a = np.stack([embeddings[ma][k] for k in valid_idx])
            z_b = np.stack([embeddings[mb][k] for k in valid_idx])
            y = labels_arr[valid_idx]

            diag = run_pair_diagnostic(z_a, z_b, y, ma, mb)
            results.append(diag)
            print(f"  Direction selection {ma}↔{mb}: "
                  f"Δ_CA={diag.delta_ca:.3f}, Δ_CP={diag.delta_cp:.3f}, "
                  f"regime={diag.regime}, selected={diag.selected_direction}")

    return direction_selections_from_diagnostics(results)


# ---------------------------------------------------------------------------
# Training step
# ---------------------------------------------------------------------------

def train_one_step(
    module: AlignmentModule,
    loss_module: nn.Module,
    batch: dict,
    option: str,
    device: torch.device,
    scaler=None,
    direction_selections: dict | None = None,
    learned_truth: dict | None = None,
    v12_active: bool = False,
    recon: ReconDecoder | None = None,
    recon_cfg: dict | None = None,
    ema_module: AlignmentModule | None = None,
) -> dict[str, float]:
    """Run one training step, return all loss terms as floats.

    ``learned_truth`` and ``v12_active`` are only consumed by the v12-aware
    losses (option ``C`` / ``vicreg``). When None/False (the default) the
    behavior is bit-identical to pre-v12 — every other option path ignores
    these kwargs.

    ``recon`` + ``recon_cfg`` add the residual masked-reconstruction SSL term.
    When ``recon`` is None (default) the path is bit-identical to before. With
    ``recon_cfg["mode"] == "two_pass"`` the clean pass feeds the main losses and
    a SECOND masked pass feeds recon only (shared/VICReg path untouched); with
    ``"single_pass"`` one masked pass feeds everything.

    ``ema_module`` is the JEPA momentum target encoder. When given, its shared
    tokens (computed under ``no_grad`` on the SAME inputs the online module
    saw) are the regression targets — canonical I-JEPA. None (default) keeps
    the original self-target-with-stop-grad behavior; ignored by every option
    other than ``jepa``.
    """
    recon_on = recon is not None and bool(recon_cfg) and recon_cfg.get("enabled")
    # Build latents and mask dicts from batch
    latents = {}
    mask = {}
    for i, mod_name in enumerate(MODALITY_NAMES):
        t = batch["modalities"][mod_name]
        if t is None:
            continue
        latents[mod_name] = t.to(device)
        mask[mod_name] = batch["modality_mask"][:, i].to(device)

    catalog = batch["catalog"].to(device)
    aux = batch.get("aux")
    if aux is not None:
        aux = aux.to(device)
    # alpha=1 study: per-star sampling density (fixed input, no grad). None
    # unless the trainer attached a SmoothDensityTable to the loss module.
    q = None
    _tbl = getattr(loss_module, "density_table", None)
    if _tbl is not None:
        q = _tbl.lookup(batch["star_ids"], device)
    # label-free smoothness controls: per-star graph coordinates (fixed input).
    graph = None
    _gtbl = getattr(loss_module, "graph_table", None)
    if _gtbl is not None:
        graph = _gtbl.lookup(batch["star_ids"], device)

    use_amp = scaler is not None
    with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
        recon_residual = None
        masked_dims = None
        # Inputs the ONLINE module sees — the EMA target must see the same
        # ones, else the JEPA target is computed on a different view.
        online_latents = latents
        if recon_on:
            masked_latents, masked_dims = mask_features(
                latents, float(recon_cfg.get("mask_ratio", 0.6)))
            if recon_cfg.get("mode", "two_pass") == "single_pass":
                # #3: one masked pass feeds VICReg + supervision + recon.
                output = module(masked_latents, mask, aux=aux)
                recon_residual = output.residual_tokens
                online_latents = masked_latents
            else:
                # #2: clean pass for the main losses; separate masked pass
                # for recon only, so the shared/VICReg path is untouched.
                output = module(latents, mask, aux=aux)
                output_masked = module(masked_latents, mask, aux=aux)
                recon_residual = output_masked.residual_tokens
        else:
            output = module(latents, mask, aux=aux)

        target_shared = None
        if ema_module is not None:
            with torch.no_grad():
                target_shared = ema_module(
                    online_latents, mask, aux=aux).shared_tokens
        # v1 loss dispatch.
        if option == "A":
            losses = loss_module(output, catalog, CATALOG_LABELS)
        elif option == "B":
            losses = loss_module(output, latents, catalog, CATALOG_LABELS)
        elif option == "C":
            losses = loss_module(
                output, catalog, CATALOG_LABELS,
                learned_truth=learned_truth, v12_active=v12_active, q=q,
                graph=graph, target_shared=target_shared,
            )
        # v2 loss dispatch.
        elif option == "supervised":
            losses = loss_module(output, catalog, CATALOG_LABELS)
        elif option == "jepa":
            losses = loss_module(
                output, catalog, CATALOG_LABELS,
                direction_selections=direction_selections,
                target_shared=target_shared,
            )
        elif option == "vicreg":
            losses = loss_module(
                output, catalog, CATALOG_LABELS,
                learned_truth=learned_truth, v12_active=v12_active, q=q,
                graph=graph, target_shared=target_shared,
            )
        elif option == "dualformer":
            losses = loss_module(output, catalog, CATALOG_LABELS)
        else:
            raise ValueError(f"Unknown option: {option}")

        if recon_on:
            recon_loss = recon.forward_loss(
                recon_residual, latents, mask, masked_dims)
            losses = dict(losses)
            losses["recon"] = recon_loss
            losses["total"] = (losses["total"]
                               + float(recon_cfg.get("lambda", 1.0)) * recon_loss)

        # "total_nocov" = total with the (lambda_cov-weighted) VICReg covariance
        # regularizer removed — the cov term is batch-statistics-dependent and
        # inflates "total" (it drove the immediate-overfit best=ep0 on the 8M run),
        # so this column shows the TRUE optimization dynamic the other terms follow.
        # Only defined where a raw covariance term + its weight exist (VICReg path).
        if "vicreg_cov" in losses and "total" in losses:
            cov_w = getattr(loss_module, "cov_weight",
                            getattr(loss_module, "lambda_cov", 1.0))
            losses = dict(losses)
            losses["total_nocov"] = losses["total"] - cov_w * losses["vicreg_cov"]

    return losses


@torch.no_grad()
def validate(
    module: AlignmentModule,
    loss_module: nn.Module,
    val_loader: DataLoader,
    option: str,
    device: torch.device,
    direction_selections: dict | None = None,
    recon: ReconDecoder | None = None,
    recon_cfg: dict | None = None,
    ema_module: AlignmentModule | None = None,
) -> dict[str, float]:
    """Run validation, return averaged loss terms."""
    module.eval()
    loss_module.eval()

    accum = {}
    n_batches = 0

    for batch in val_loader:
        if batch is None:
            continue
        losses = train_one_step(
            module, loss_module, batch, option, device,
            direction_selections=direction_selections,
            recon=recon, recon_cfg=recon_cfg, ema_module=ema_module,
        )
        for k, v in losses.items():
            if k not in accum:
                accum[k] = 0.0
            accum[k] += v.item()
        n_batches += 1

    module.train()
    loss_module.train()

    if n_batches == 0:
        return {"total": float("inf")}
    return {k: v / n_batches for k, v in accum.items()}


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train(config: dict, resume_from: str | None = None):
    """Main training entrypoint."""
    seed_everything(config["seed"])

    # Distributed setup (no-op when launched on a single GPU: world_size == 1).
    rank, world_size, local_rank = _maybe_init_distributed()
    is_main = rank == 0

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")
    if is_main:
        print(f"Device: {device} | world_size={world_size}")

    # Setup log directory. exp_name must be identical across ranks; if it's
    # auto-timestamped, compute on rank 0 and broadcast so every rank agrees.
    if config["exp_name"] is None:
        ts = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        config["exp_name"] = f"option_{config['option']}_{ts}"
    if world_size > 1:
        import torch.distributed as dist
        _obj = [config["exp_name"]]
        dist.broadcast_object_list(_obj, src=0)
        config["exp_name"] = _obj[0]
    log_dir = Path(config["log_dir"]) / config["exp_name"]
    if is_main:
        log_dir.mkdir(parents=True, exist_ok=True)
        with open(log_dir / "config.json", "w") as f:
            json.dump(config, f, indent=2)
        print(f"Log dir: {log_dir}")

    # Load dataset
    dataset_mode = config.get("mode", "aligned")
    dataset = MultimodalRecordDataset(
        cache_root=config["cache_root"],
        master_path=config["master_path"],
        anchor=config["anchor"],
        mode=dataset_mode,
        modalities=config.get("modalities"),
        cache_dirs=config.get("cache_dirs"),
        aux_enabled=bool(config.get("aux_enabled", False)),
        aux_stats_path=config.get("aux_stats_path"),
        kinematics_path=config.get("kinematics_path"),
        abundance_labels_path=config.get("abundance_labels_path"),
        prot_labels_path=config.get("prot_labels_path"),
        prot_labels_col=config.get("prot_labels_col", "adopted_Prot"),
        prot_labels_ci_col=config.get("prot_labels_ci_col", "CI80_rel"),
        prot_labels_max_ci=config.get("prot_labels_max_ci", 0.4),
    )

    # ---- held-out edge (Experiment 2). Default: nothing excluded, no-op. ----
    exclude_idx: set[int] = set()
    if config.get("exclude_star_ids_path"):
        want = load_exclude_star_ids(config["exclude_star_ids_path"])
        exclude_idx = {i for i, sid in enumerate(dataset.ids)
                       if int(sid) in want}
        config["exclude_n_ids"] = len(want)
        config["exclude_n_rows"] = len(exclude_idx)
        print(f"[exclude] {config['exclude_star_ids_path']}: {len(want):,} ids "
              f"-> {len(exclude_idx):,} of {len(dataset.ids):,} dataset rows "
              f"removed from BOTH train and val")
        if not exclude_idx:
            raise SystemExit(
                "[fatal] exclude_star_ids_path matched ZERO dataset rows. A "
                "silent no-op here would train the ablated arm on the full "
                "graph and read as 'transitivity works'.")
        if is_main:
            # config.json was dumped before the dataset existed; rewrite it so
            # the run records how many rows the exclusion actually removed.
            with open(log_dir / "config.json", "w") as f:
                json.dump(config, f, indent=2)

    subset_spec = config.get("subset_spec")
    if subset_spec is not None:
        # n>=1 residual-SSL: build a fixed stratified subset (multimodal +
        # unimodal of every kind), carve an internal train/val split from it
        # (the persisted aligned splits don't cover single-modality stars), and
        # sample it with a uni/multi-aware sampler.
        #   size: <int>  -> stratified subset of that many stars (the study runs)
        #   size: "full" / null / >= pool -> ALL stars (the 8M full-cache run)
        _sz = subset_spec.get("size")
        if _sz in (None, "full", "all") or int(_sz) >= len(dataset.ids):
            all_subset = [i for i in range(len(dataset.ids))
                          if i not in exclude_idx]
            print(f"Full min1 set: {len(all_subset):,} stars (no stratified cap)")
        else:
            # exclusion is applied to the POOL, before the draw, so the subset
            # keeps its full `size` and the ablated arm differs from the
            # control in structure only (see build_stratified_min1_subset).
            all_subset = build_stratified_min1_subset(
                dataset,
                size=int(_sz),
                uni_frac=float(subset_spec.get("uni_frac", 0.5)),
                seed=int(subset_spec.get("seed", 42)),
                exclude=exclude_idx or None,
            )
        _sky = align_split(dataset.ids, all_subset)
        if _sky is not None:
            # leak-free retrain: sides come from the audited table, split_seed / val_frac are ignored
            train_indices, val_indices = _sky
        else:
            rng = np.random.RandomState(int(subset_spec.get("split_seed", 1)))
            perm = rng.permutation(len(all_subset))
            n_val = int(round(len(all_subset) * float(subset_spec.get("val_frac", 0.03))))
            val_indices = [all_subset[i] for i in perm[:n_val]]
            train_indices = [all_subset[i] for i in perm[n_val:]]
        if subset_spec.get("train_subsample") is not None:
            # Data-scaling arms: a stratified sub-draw of the
            # train split above, so the arm's stars are a SUBSET of the full
            # draw (the leak-free probe excludes exactly that draw) and val is
            # unchanged. Uniform without replacement, so the modality mix of
            # the full train split is kept (re-running the stratified builder
            # on this pool raised the unimodal share 14.7% -> 22.1% at 100k).
            _tr = set(train_indices)
            _rng = np.random.RandomState(int(subset_spec.get("seed", 42)))
            train_indices = [train_indices[i] for i in np.sort(_rng.choice(
                len(train_indices), int(subset_spec["train_subsample"]),
                replace=False))]
            assert set(train_indices) <= _tr
            print(f"[train_subsample] {len(train_indices):,} of {len(_tr):,} "
                  "train stars (nested; val unchanged)")
        val_subset = Subset(dataset, val_indices)
        train_kids = {int(dataset.ids[i]) for i in train_indices}
        n_uni = sum(1 for i in train_indices
                    if sum(m in dataset._caches and dataset._caches[m].has(dataset.ids[i])
                           for m in MODALITY_NAMES) == 1)
        print(f"Stratified min1 subset: {len(all_subset)} stars "
              f"(uni_frac={subset_spec.get('uni_frac', 0.5)}); "
              f"Train: {len(train_indices)} (~{n_uni} unimodal), "
              f"Val: {len(val_subset)}")
        train_sampler = MixedModalitySampler(
            dataset, train_indices,
            uni_frac=subset_spec.get("sampler_uni_frac", subset_spec.get("uni_frac", 0.5)),
            num_samples=(len(train_indices) // world_size if world_size > 1
                         else None),
            seed=config["seed"] + rank)
    else:
        if os.environ.get(SKY_ENV):
            raise SystemExit("[fatal] the sky split is wired for subset_spec runs only; "
                             "splits_dir txt lists are random splits")
        # Load splits (gaia_source_id lists)
        train_kids = load_split_kids(config["splits_dir"], "train")
        val_kids = load_split_kids(config["splits_dir"], "val")

        # Train: dataset indices for the train split → fixed seeded subsample
        # (sweep: ~200k) → modality-pair-balanced sampler.
        id_to_idx = {sid: i for i, sid in enumerate(dataset.ids)}
        train_indices = [id_to_idx[s] for s in sorted(train_kids)
                         if s in id_to_idx and id_to_idx[s] not in exclude_idx]
        val_kids = {s for s in val_kids
                    if id_to_idx.get(s, -1) not in exclude_idx}
        sub = subsample_indices(len(train_indices), config.get("subsample_size"),
                                config["subsample_seed"])
        train_indices = [train_indices[p] for p in sub.tolist()]
        val_subset = make_split_subset(dataset, val_kids)
        print(f"Train: {len(train_indices)} "
              f"(subsample_size={config.get('subsample_size')}), Val: {len(val_subset)}")

        train_sampler = ModalityPairBalancedSampler(
            dataset, train_indices,
            num_samples=(len(train_indices) // world_size if world_size > 1
                         else None),
            seed=config["seed"] + rank)
    train_loader = DataLoader(
        dataset, batch_size=config["batch_size"], sampler=train_sampler,
        collate_fn=collate_records, num_workers=config["num_workers"],
        pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_subset, batch_size=config["batch_size"], shuffle=False,
        collate_fn=collate_records, num_workers=config["num_workers"],
        pin_memory=True,
    )

    # Build alignment module — optionally with a v2 backbone or v3 latent backbone.
    backbone_cfg = None
    if "backbone" in config and config["backbone"]:
        bb = config["backbone"]
        backbone_cfg = BackboneConfig(
            d_model=bb.get("d_model", 256),
            n_layers=bb.get("n_layers", 2),
            n_heads=bb.get("n_heads", 8),
            mlp_ratio=bb.get("mlp_ratio", 4.0),
            attn_dropout=bb.get("attn_dropout", 0.1),
            mlp_dropout=bb.get("mlp_dropout", 0.1),
            mixing_scale=bb.get("mixing_scale", 1.0),
            mixing_scale_learnable=bb.get("mixing_scale_learnable", False),
            modality_dims=dict(dataset.modality_dims),
        )
    latent_backbone_cfg = None
    if "latent_backbone" in config and config["latent_backbone"]:
        lb = config["latent_backbone"]
        latent_backbone_cfg = LatentBackboneConfig(
            d_model=lb.get("d_model", 256),
            L_mod=lb.get("L_mod", 2),
            K=lb.get("K", 4),
            d_lat=lb.get("d_lat", 32),
            L_enc=lb.get("L_enc", 2),
            L_dec=lb.get("L_dec", 1),
            n_heads_enc=lb.get("n_heads_enc", 4),
            n_heads_dec=lb.get("n_heads_dec", 4),
            mlp_ratio=lb.get("mlp_ratio", 4.0),
            attn_dropout=lb.get("attn_dropout", 0.1),
            mlp_dropout=lb.get("mlp_dropout", 0.1),
            modality_dims=dict(dataset.modality_dims),
            aux_dim=int(lb.get("aux_dim", 0)),
            # astro_perceiver extensions (default 0/False ⇒ exact v11 backbone)
            L_self=int(lb.get("L_self", 0)),
            n_heads_self=int(lb.get("n_heads_self", 4)),
            fixed_decoder_queries=bool(lb.get("fixed_decoder_queries", False)),
            separate_passes=bool(lb.get("separate_passes", False)),
            aux_to_residual=bool(lb.get("aux_to_residual", False)),
        )
    # Optional supervision-target overrides from the YAML `alignment` block.
    # Absent → AlignmentConfig's dataclass defaults apply.
    target_kwargs = {}
    if config.get("shared_targets") is not None:
        target_kwargs["shared_targets"] = config["shared_targets"]
    if config.get("modality_specific_targets") is not None:
        target_kwargs["modality_specific_targets"] = config["modality_specific_targets"]
    for k in ("vicreg_invariance", "vicreg_variance", "vicreg_covariance",
              "vicreg_cross_stream", "cross_stream_kernel",
              "pair_weighting", "residual_per_modality_norm",
              "vicreg_smoothness", "smoothness_k", "smoothness_ref_labels",
              "smooth_graph", "smooth_eps", "smooth_density_path",
              "vicreg_measure", "smooth_graph_table_path",
              "smooth_latent_count", "shared_coord_weight",
              "residual_from_shared", "vicreg_expander_dim", "pair_objective", "jepa_target_standardize", "aux_as_modality", "aux_always_present", "jepa_shared_predictor", "jepa_token_invariance", "jepa_predictor_hidden_mult"):
        if config.get(k) is not None:
            target_kwargs[k] = config[k]

    # v12: alignment-stage learned-truth on residual supervision. Absent
    # `v12:` block → AlignmentConfig.v12 stays None → bit-identical to v11.
    v12_block = config.get("v12")
    if v12_block is not None:
        target_kwargs["v12"] = V12Config(
            enabled=bool(v12_block.get("enabled", False)),
            targets=list(v12_block.get("targets", [])),
            n_quantiles=int(v12_block.get("n_quantiles", 3)),
            quantiles=list(v12_block.get("quantiles", [0.05, 0.5, 0.95])),
            warmup_epochs=int(v12_block.get("warmup_epochs", 30)),
            refresh_every=int(v12_block.get("refresh_every", 10)),
            teacher=str(v12_block.get("teacher", "snapshot")),
            gate_top_k_pct=float(v12_block.get("gate_top_k_pct", 0.05)),
            max_new_admissions_per_refresh=float(
                v12_block.get("max_new_admissions_per_refresh", 0.5)),
            max_cumulative_admissions=float(
                v12_block.get("max_cumulative_admissions", 2.0)),
            lambda_learned=float(v12_block.get("lambda_learned", 1.0)),
            cal_frac=float(v12_block.get("cal_frac", 0.10)),
            audit_frac=float(v12_block.get("audit_frac", 0.10)),
            persist_admissions=bool(
                v12_block.get("persist_admissions", True)),
            conformal_alpha=float(v12_block.get("conformal_alpha", 0.10)),
            state_path=v12_block.get("state_path"),
        )

    # Pure v1 path (no backbone, no latent_backbone): if aux is enabled, inject
    # it by concatenation onto every modality's raw features so a backbone-free
    # baseline (e.g. vanilla VICReg) sees the same side-channel as astro_perceiver.
    # The backbone/latent_backbone paths handle aux internally and ignore this.
    aux_inject_dim = 0
    if (backbone_cfg is None and latent_backbone_cfg is None
            and bool(config.get("aux_enabled", False)) and not config.get("aux_as_modality")):
        aux_inject_dim = AUX_DIM

    alignment_config = AlignmentConfig(
        option=config["option"],
        d_shared=config["d_shared"],
        d_res=config["d_res"],
        hidden_dim=config["hidden_dim"],
        n_layers=config["n_layers"],
        dropout=config["dropout"],
        modality_dims=dataset.modality_dims,
        backbone=backbone_cfg,
        latent_backbone=latent_backbone_cfg,
        aux_inject_dim=aux_inject_dim,
        **target_kwargs,
    )
    if aux_inject_dim > 0:
        print(f"Pure v1 path: injecting {aux_inject_dim}-d aux into every "
              f"modality's projection-head input.")
    module = AlignmentModule(alignment_config).to(device)
    if module.backbone is not None:
        bb_str = f" (backbone: {module.backbone.num_parameters():,})"
    elif module.latent_backbone is not None:
        bb_str = f" (latent_backbone: {module.latent_backbone.num_parameters():,})"
    else:
        bb_str = ""
    print(f"AlignmentModule: {module.num_parameters():,} params{bb_str}")

    # Build loss module — v1 dispatch first, then v2.
    option = config["option"]
    direction_selections = None  # JEPA / Option B fill this in below
    ema_module = None            # JEPA momentum target encoder (opt-in)
    ema_base = 0.0
    if option == "A":
        loss_module = OptionALoss(alignment_config).to(device)
    elif option == "B":
        loss_module = OptionBLoss(module, alignment_config).to(device)
        print("Running direction selection (Algorithm 1)...")
        directions = run_direction_selection(dataset, train_kids, config, device)
        module.set_direction_selections(directions)
        dir_save = {str(sorted(k)): v for k, v in directions.items()}
        with open(log_dir / "direction_selections.json", "w") as f:
            json.dump(dir_save, f, indent=2)
    elif option == "C":
        loss_module = OptionCLoss(alignment_config).to(device)
    elif option == "supervised":
        loss_module = SupervisedLoss(alignment_config).to(device)
    elif option == "jepa":
        loss_module = JEPALoss(
            alignment_config,
            lambda_res=config.get("jepa_lambda_res", 0.5),
            predictor_type=config.get("jepa_predictor_type", "mlp"),
            predictor_hidden_mult=config.get("jepa_predictor_hidden_mult", 2.0),
            predictor_dropout=config.get("jepa_predictor_dropout", 0.0),
            predictor_n_tokens=config.get("jepa_predictor_n_tokens", 8),
            predictor_n_layers=config.get("jepa_predictor_n_layers", 2),
            predictor_n_heads=config.get("jepa_predictor_n_heads", 4),
            predictor_norm=config.get("jepa_predictor_norm", "none"),
        ).to(device)
        print(
            f"JEPA predictor: {config.get('jepa_predictor_type', 'mlp')}"
        )
        print("Running direction selection (Algorithm 1) for JEPA...")
        directions = run_direction_selection(dataset, train_kids, config, device)
        direction_selections = directions
        module.set_direction_selections(directions)
        dir_save = {str(sorted(k)): v for k, v in directions.items()}
        with open(log_dir / "direction_selections.json", "w") as f:
            json.dump(dir_save, f, indent=2)
    elif option == "vicreg":
        loss_module = VICRegLoss(alignment_config).to(device)
    elif option == "dualformer":
        from multimodal_alignment.alignment.options.dualformer import DualFormerLoss
        loss_module = DualFormerLoss(
            alignment_config,
            lambda_duality=config.get("df_lambda_duality", 1.0),
            lambda_var=config.get("df_lambda_var", 1.0),
            lambda_cov=config.get("df_lambda_cov", 1.0),
            lambda_res=config.get("df_lambda_res", 0.5),
            lambda_var_dim=config.get("df_lambda_var_dim", 0.0),
        ).to(device)
    else:
        raise ValueError(f"Unknown option: {option}")

    if option == "jepa" or getattr(loss_module, "predictors", None) is not None:
        # Momentum (EMA) target encoder. Without it the target is the online
        # net's own token with a stop-grad and the objective has NO
        # anti-collapse term at all — `s_i = const` is its global minimum, and
        # align_vanilla_jepa duly collapsed (R@1 0.0002). 0 / null keeps that
        # legacy behavior; >0 is the canonical I-JEPA recipe.
        ema_base = float(config.get("jepa_ema_momentum", 0.0) or 0.0)
        if ema_base > 0.0:
            import copy as _copy
            ema_module = _copy.deepcopy(module).to(device)
            for p in ema_module.parameters():
                p.requires_grad_(False)
            ema_module.eval()
            ema_final = config.get("jepa_ema_momentum_final")
            print(f"JEPA EMA target encoder: momentum {ema_base}"
                  + (f" -> {ema_final} (cosine)" if ema_final else " (constant)"))
        else:
            print("JEPA EMA target encoder: DISABLED (self-target + stop-grad; "
                  "no anti-collapse term)")

    # Inverse-frequency modality-pair weights for the VICReg loss (Option C /
    # vicreg) — derived from the pair-balanced sampler's frequency table so the
    # abundant gaia/tess/lamost pairs don't dominate the gradient. No-op for
    # other losses and when vicreg_pair_weighting='none'.
    if hasattr(loss_module, "set_pair_weights"):
        loss_module.set_pair_weights(getattr(train_sampler, "pair_count", {}))
        if loss_module.pair_weights:
            _w = list(loss_module.pair_weights.values())
            print(f"VICReg pair weighting: {loss_module.pair_weighting} "
                  f"({len(_w)} pairs, weight range {min(_w):.3e}..{max(_w):.3e})")

    # alpha=1 smoothness study: attach the precomputed sampling density q.
    # Needed by smooth_graph=eps_alpha1 and vicreg_measure=uniform; harmless
    # otherwise. q is a fixed input (never requires grad).
    _sg = str(config.get("smooth_graph", "knn_alpha0") or "knn_alpha0")
    _vm = str(config.get("vicreg_measure", "sample") or "sample")
    _dp = config.get("smooth_density_path")
    if _sg == "eps_alpha1" or _vm == "uniform" or _dp:
        from multimodal_alignment.alignment.density import SmoothDensityTable
        if not _dp:
            raise ValueError(f"smooth_graph={_sg} / vicreg_measure={_vm} need "
                             "smooth_density_path")
        _table = SmoothDensityTable(_dp)
        _cfg_eps = float(config.get("smooth_eps", 0.0) or 0.0)
        if _sg.startswith("eps_") and abs(_cfg_eps - _table.eps) > 1e-6 * _table.eps:
            raise ValueError(f"smooth_eps in config ({_cfg_eps}) != eps in the "
                             f"density artifact ({_table.eps}); the two must "
                             "be frozen together")
        loss_module.density_table = _table
        if is_main:
            print(f"Smooth density table: {_table}")
    if _sg == "table_alpha1":
        from multimodal_alignment.alignment.density import SmoothGraphTable
        _gp = config.get("smooth_graph_table_path")
        if not _gp:
            raise ValueError("smooth_graph=table_alpha1 needs "
                             "smooth_graph_table_path")
        loss_module.graph_table = SmoothGraphTable(_gp)
        if is_main:
            print(f"Smooth graph table: {loss_module.graph_table}")
    elif config.get("smooth_graph_table_path"):
        raise ValueError("smooth_graph_table_path is set but smooth_graph="
                         f"{_sg} would ignore it")
    if _sg != "knn_alpha0" or _vm != "sample":
        if is_main:
            print(f"Smoothness prior: smooth_graph={_sg} eps="
                  f"{config.get('smooth_eps')} vicreg_measure={_vm}")

    # Residual masked-reconstruction SSL head (n>=1 study). Attached to the
    # loss module so it is checkpointed (loss_module.state_dict) and optimized
    # (loss_module.parameters, gathered into `all_params` below) with no extra
    # plumbing. Absent `recon:` block ⇒ recon stays None ⇒ behavior unchanged.
    recon_cfg = config.get("recon")
    recon_decoder: ReconDecoder | None = None
    if recon_cfg is not None and recon_cfg.get("enabled"):
        recon_decoder = ReconDecoder(
            dict(dataset.modality_dims),
            d_res=config["d_res"],
            hidden=int(recon_cfg.get("hidden", 256)),
        ).to(device)
        loss_module.recon_decoder = recon_decoder  # register for ckpt + optim
        print(f"Residual masked-recon SSL: mode={recon_cfg.get('mode', 'two_pass')}, "
              f"mask_ratio={recon_cfg.get('mask_ratio', 0.6)}, "
              f"lambda={recon_cfg.get('lambda', 1.0)}, "
              f"{sum(p.numel() for p in recon_decoder.parameters()):,} decoder params")

    loss_params = sum(p.numel() for p in loss_module.parameters())
    print(f"Loss module: {loss_params:,} params")

    # Resolve v12 config once, used by both the v12 init block below and the
    # loss_fields extension further down. Both sites guard on `v12_on`.
    v12_cfg = alignment_config.v12 if hasattr(alignment_config, "v12") else None
    v12_on = v12_cfg is not None and v12_cfg.enabled

    # -------------------------------------------------------------------
    # v12 learned-truth initialization (no-op when v12 disabled / absent).
    # Carves cal + audit slices per (mod, target), builds the persistent
    # LearnedTruthState, prepares a sequential refresh_loader over the
    # subsampled train set, and sets up the audit-CSV logger.
    # -------------------------------------------------------------------
    v12_state: LearnedTruthState | None = None
    v12_splits: V12SplitsSpec | None = None
    v12_refresh_loader: DataLoader | None = None
    v12_audit_logger: CSVLogger | None = None
    v12_target_pairs: list[tuple[str, str]] = []
    if v12_on:
        v12_target_set = set(v12_cfg.targets)
        # Eligible (mod, target) pairs = those in v12_cfg.targets AND in the
        # alignment_config.modality_specific_targets map.
        for mod_name, tlist in alignment_config.modality_specific_targets.items():
            for tname in tlist:
                if tname in v12_target_set:
                    v12_target_pairs.append((mod_name, tname))

        # Effective training pool: the SUBSAMPLED train set (after
        # subsample_indices), not raw train_kids. Cal/audit/unlabeled are
        # carved from within this pool so a star never moves split.
        effective_train_ids = {
            int(dataset.ids[i]) for i in train_indices
        }
        print(f"v12: {len(effective_train_ids):,} effective train stars, "
              f"{len(v12_target_pairs)} (mod, target) pairs")

        # For each (mod, target): label_ids = stars with modality cache
        # present AND catalog label non-NaN AND in the effective train pool.
        # Uses the dataset's alias + derived-label resolvers so the result
        # matches what the per-record loader actually delivers.
        label_ids_per_target: dict[tuple[str, str], np.ndarray] = {}
        catalog_columns = dataset._catalog_df.columns
        for (mod_name, tname) in v12_target_pairs:
            if mod_name not in dataset._caches:
                # Modality cache absent — skip; nothing to supervise on.
                continue
            cache_anchors = dataset._caches[mod_name].anchor_ids
            if tname in _DERIVED_LABELS:
                src_label, _fn = _DERIVED_LABELS[tname]
                src_col = _resolve_catalog_col(catalog_columns, src_label)
                if src_col is None:
                    continue
                # log_Prot is only valid where Prot > 0 (log10 of non-positive
                # is undefined). Match dataset.py:558-562 semantics exactly.
                col_series = dataset._catalog_df[src_col]
                labeled_mask = col_series.notna() & (col_series > 0)
            else:
                col = _resolve_catalog_col(catalog_columns, tname)
                if col is None:
                    continue
                labeled_mask = dataset._catalog_df[col].notna()
            labeled_anchors = set(
                int(x) for x in dataset._catalog_df.index[labeled_mask]
            )
            ids = sorted(cache_anchors & labeled_anchors & effective_train_ids)
            label_ids_per_target[(mod_name, tname)] = np.asarray(
                ids, dtype=np.int64)
            print(f"  v12 ({mod_name}, {tname}): "
                  f"cache_present={len(cache_anchors):,}  "
                  f"label_in_master={len(labeled_anchors):,}  "
                  f"⇒ effective_train_labeled={len(ids):,}")

        # Splits: load if exists (resume), otherwise carve + save.
        splits_path = log_dir / "v12_splits.json"
        if splits_path.exists():
            v12_splits = load_splits(splits_path, v12_target_pairs)
            print(f"v12: loaded existing splits from {splits_path}")
        else:
            v12_splits = make_v12_splits(
                label_ids_per_target,
                cal_frac=v12_cfg.cal_frac,
                audit_frac=v12_cfg.audit_frac,
                seed=int(config["subsample_seed"]),
            )
            save_splits(v12_splits, splits_path)
            print(f"v12: carved + saved splits to {splits_path}")

        # Persistent learned-truth state. Auto-loads any prior admissions
        # from disk so a resumed run picks up where it stopped.
        state_path = (Path(v12_cfg.state_path) if v12_cfg.state_path
                      else log_dir / "v12_state.pt")
        v12_state = LearnedTruthState(state_path, v12_target_pairs)
        n_prior = sum(v12_state.n_admitted(m, t) for (m, t) in v12_target_pairs)
        if n_prior > 0:
            print(f"v12: resumed state with {n_prior:,} prior admissions "
                  f"across {len(v12_target_pairs)} (mod, target) pairs")

        # Sequential loader for refresh-time inference over the subsampled
        # train pool. shuffle=False, num_workers same as train_loader.
        from torch.utils.data import SequentialSampler  # local import — small
        v12_refresh_subset = Subset(dataset, train_indices)
        v12_refresh_loader = DataLoader(
            v12_refresh_subset, batch_size=config["batch_size"],
            sampler=SequentialSampler(v12_refresh_subset),
            collate_fn=collate_records, num_workers=config["num_workers"],
            pin_memory=True, drop_last=False,
        )

        # Per-refresh metrics CSV — one row per refresh, flat schema built
        # from refresh_learned_truth()'s metric keys.
        audit_fields = ["refresh_idx", "epoch", "wallclock_s"]
        for (m, t) in v12_target_pairs:
            tag = f"{m}__{t}"
            audit_fields.extend([
                f"audit_r2__{tag}", f"q_hat__{tag}",
                f"n_cal__{tag}", f"n_audit__{tag}",
                f"n_unlabeled__{tag}",
                f"n_gt_train__{tag}",
                f"per_refresh_cap__{tag}", f"cumulative_cap__{tag}",
                f"admit_limit__{tag}",
                f"n_admitted_new__{tag}",
                f"n_admitted_total__{tag}",
            ])
        v12_audit_logger = CSVLogger(
            str(log_dir / "v12_audit.csv"), audit_fields)

    # Optimizer
    all_params = list(module.parameters()) + list(loss_module.parameters())
    # Sync every rank's weights to rank 0's so all ranks start identical
    # (loss_module includes the attached recon_decoder, so it's covered).
    if world_size > 1:
        _broadcast_params([module, loss_module], src=0)
    optimizer = torch.optim.AdamW(
        all_params, lr=config["lr"], weight_decay=config["weight_decay"],
    )

    # Scheduler: linear warmup + cosine decay
    total_steps = len(train_loader) * config["max_epochs"]
    warmup_steps = config["warmup_steps"]

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
        min_factor = config["final_lr"] / config["lr"]
        return min_factor + (1.0 - min_factor) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # AMP scaler
    use_amp = config["precision"] == "bf16" and torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    # Determine loss term names for logging
    if option == "A":
        loss_fields = ["total", "shared", "residual"]
    elif option == "B":
        loss_fields = ["total", "cp", "residual"]
    elif option == "C":
        loss_fields = ["total", "total_nocov", "vicreg", "vicreg_inv", "vicreg_var",
                       "vicreg_cov", "vicreg_cross_stream", "vicreg_smoothness",
                       "residual"]
    elif option == "supervised":
        loss_fields = ["total", "shared", "residual"]
    elif option == "jepa":
        # target_std is the collapse monitor — see JEPALoss.forward. It goes in
        # the summary line because a JEPA run that has collapsed still shows a
        # beautifully falling `jepa` loss.
        loss_fields = ["total", "jepa", "residual", "target_std"]
    elif option == "vicreg":
        loss_fields = ["total", "total_nocov", "vicreg", "vicreg_inv", "vicreg_var",
                       "vicreg_cov", "vicreg_cross_stream", "vicreg_smoothness",
                       "residual"]
    elif option == "dualformer":
        loss_fields = ["total", "duality", "variance", "covariance", "residual"]
        # Append variance_dim only when explicitly enabled, so existing
        # configs (df_lambda_var_dim absent or 0) keep an identical CSV
        # schema and resume cleanly from old checkpoints + log files.
        if config.get("df_lambda_var_dim", 0.0) > 0:
            loss_fields.append("variance_dim")

    # `summary_fields` is the compact set echoed to the .out each epoch.
    # `loss_fields` may carry extra diagnostic columns that go to the CSV
    # only — for dualformer, a per-(modality, target) residual breakdown so
    # we can see which modality's residual supervision is the bottleneck.
    # Filtered by CATALOG_LABELS so every appended key is one DualFormerLoss
    # actually emits (it skips targets absent from catalog_labels).
    # Residual masked-recon SSL term column (no-op when recon disabled).
    if recon_decoder is not None:
        loss_fields.append("recon")
    if float(config.get("shared_coord_weight", 0.0) or 0.0) > 0.0:
        loss_fields.append("shared_coord")
    # eps-graph diagnostics (alpha=1 study): only in the eps_* modes so every
    # existing config keeps its CSV schema.
    if (option in ("C", "vicreg")
            and str(config.get("smooth_graph", "knn_alpha0") or "knn_alpha0")
            != "knn_alpha0"):
        loss_fields += ["smooth_zero_nbr_frac", "smooth_mean_nbr",
                        "smooth_n_valid"]
        if str(config.get("smooth_graph")) == "latent_alpha1":
            loss_fields.append("smooth_eps_eff")

    summary_fields = list(loss_fields)
    if option == "dualformer":
        for mod_name, targets in alignment_config.modality_specific_targets.items():
            for target_name in targets:
                if target_name in CATALOG_LABELS:
                    loss_fields.append(f"residual/{mod_name}/{target_name}")

    # v12 diagnostic columns (option=C/vicreg only; OptionCLoss pre-populates
    # zero tensors so the CSV schema stays in sync every batch). v12_cfg /
    # v12_on were resolved earlier (above the v12 init block).
    if v12_on and option in ("C", "vicreg"):
        loss_fields.extend(["residual_gt", "residual_learned"])
        v12_target_set = set(v12_cfg.targets)
        for mod_name, tlist in alignment_config.modality_specific_targets.items():
            for target_name in tlist:
                if target_name not in v12_target_set:
                    continue
                loss_fields.append(f"residual_gt_{mod_name}_{target_name}")
                loss_fields.append(f"residual_learned_{mod_name}_{target_name}")
                loss_fields.append(f"n_learned_{mod_name}_{target_name}")

    if is_main:
        train_logger = CSVLogger(
            str(log_dir / "train_losses.csv"),
            loss_fields + ["lr", "grad_norm"],
        )
        val_logger = CSVLogger(
            str(log_dir / "val_losses.csv"),
            loss_fields,
        )
    else:
        train_logger = _NullLogger()
        val_logger = _NullLogger()
    # Gradient-norm ratio of the smoothness term vs the invariance term over
    # the first GRAD_RATIO_STEPS optimizer steps (alpha=1 study, Task 4).
    # Two extra autograd.grad calls per step for those steps only; the
    # optimizer step itself is untouched. Written to grad_ratio.csv.
    GRAD_RATIO_STEPS = int(config.get("grad_ratio_steps", 500))
    grad_logger = None
    if (is_main and option in ("C", "vicreg")
            and getattr(loss_module, "smooth_weight", 0.0) > 0.0):
        grad_logger = CSVLogger(
            str(log_dir / "grad_ratio.csv"),
            ["gnorm_smooth", "gnorm_inv", "gnorm_total", "ratio_smooth_inv",
             "loss_smooth", "loss_inv"])

    # Resume
    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")
    patience_counter = 0

    ckpt_path = log_dir / "latest_checkpoint.pt"
    if resume_from:
        ckpt_path = Path(resume_from)
    if ckpt_path.exists():
        # Guard against resuming into an architecturally incompatible
        # checkpoint. A changed modality set / residual-target map / backbone
        # shape yields a different module + loss state_dict, and
        # load_checkpoint would die with a cryptic "Missing key(s)". Compare
        # the architecture-affecting config fields up front and fail loudly
        # with an actionable message instead.
        _ckpt_cfg = torch.load(
            str(ckpt_path), map_location="cpu", weights_only=False,
        ).get("config", {})
        _arch_keys = (
            "option", "modalities", "modality_specific_targets",
            "shared_targets", "latent_backbone", "backbone",
            "d_shared", "d_res", "hidden_dim", "n_layers",
        )
        _mismatch = [k for k in _arch_keys if _ckpt_cfg.get(k) != config.get(k)]
        if _mismatch:
            raise RuntimeError(
                f"Checkpoint {ckpt_path} is architecturally incompatible with "
                f"the current config (differs on: {_mismatch}). Resuming across "
                f"an architecture change is not supported — archive the old log "
                f"dir (e.g. `mv {log_dir} {log_dir}.old`) or launch with a fresh "
                f"--exp-name."
            )
        print(f"Resuming from {ckpt_path}")
        start_epoch, global_step, best_val_loss, patience_counter = load_checkpoint(
            str(ckpt_path), module, loss_module, optimizer, scheduler, scaler,
            ema_module=ema_module,
        )
        start_epoch += 1  # resume from next epoch
        print(f"  Resumed at epoch {start_epoch}, step {global_step}, best_val={best_val_loss:.6f}")

    # Training loop
    wall_start = time.time()
    max_wall = config["max_wallclock_hours"] * 3600

    print(f"\nStarting training: option={option}, epochs={config['max_epochs']}, "
          f"batch_size={config['batch_size']}")
    print(f"Steps/epoch: {len(train_loader)}, total_steps: {total_steps}")
    print(f"Early-stop / best-checkpoint metric: {config['early_stop_metric']}")

    for epoch in range(start_epoch, config["max_epochs"]):
        module.train()
        loss_module.train()
        train_sampler.set_epoch(epoch)  # vary the pair-balanced draw per epoch
        epoch_losses = {}
        epoch_steps = 0

        for batch in train_loader:
            if batch is None:
                continue

            # Wallclock check
            elapsed = time.time() - wall_start
            if elapsed > max_wall:
                print(f"\nWallclock limit ({config['max_wallclock_hours']}h) reached at "
                      f"epoch {epoch}, step {global_step}. Saving and stopping.")
                save_checkpoint(
                    str(log_dir / "latest_checkpoint.pt"),
                    module, loss_module, optimizer, scheduler, scaler,
                    epoch, global_step, best_val_loss, patience_counter, config,
                    ema_module=ema_module,
                )
                return

            optimizer.zero_grad()

            # v12 per-batch wiring: build learned_truth dict from the
            # in-process state and decide whether to add the learned-truth
            # loss term this step. No-op when v12 disabled.
            v12_active = False
            v12_lt_dict: dict | None = None
            if v12_state is not None:
                v12_active = epoch >= v12_cfg.warmup_epochs
                if v12_active:
                    star_ids = batch["star_ids"]
                    v12_lt_dict = {}
                    for (mod_name, tname) in v12_target_pairs:
                        bt = v12_state.get_batch_tensors(
                            mod_name, tname, star_ids, device)
                        if bt is None:
                            continue
                        v12_lt_dict.setdefault(mod_name, {})[tname] = bt
                    if not v12_lt_dict:
                        v12_lt_dict = None

            losses = train_one_step(
                module, loss_module, batch, option, device, scaler,
                direction_selections=direction_selections,
                learned_truth=v12_lt_dict, v12_active=v12_active,
                recon=recon_decoder, recon_cfg=recon_cfg,
                ema_module=ema_module,
            )

            loss = losses["total"]
            if not loss.requires_grad:
                # No loss term survived this batch (e.g. a JEPA batch where every
                # modality pair was too sparse to score). Nothing to backprop;
                # skipping beats a "does not require grad" crash mid-run.
                print(f"  [warn] step {global_step}: loss has no grad_fn, "
                      "skipping optimizer step")
                scheduler.step()
                global_step += 1
                epoch_steps += 1
                continue
            if (grad_logger is not None and global_step < GRAD_RATIO_STEPS
                    and "vicreg_smoothness" in losses):
                _gp = [p for p in all_params if p.requires_grad]

                def _gnorm(term):
                    if not (torch.is_tensor(term) and term.requires_grad):
                        return 0.0
                    gs = torch.autograd.grad(term, _gp, retain_graph=True,
                                             allow_unused=True)
                    return float(torch.sqrt(sum(
                        (g.float() ** 2).sum() for g in gs if g is not None)))

                _ls = loss_module.smooth_weight * losses["vicreg_smoothness"]
                _li = loss_module.inv_weight * losses["vicreg_inv"]
                _gs, _gi, _gt = _gnorm(_ls), _gnorm(_li), _gnorm(loss)
                grad_logger.log({
                    "step": global_step, "epoch": epoch,
                    "wallclock_s": f"{time.time() - wall_start:.1f}",
                    "gnorm_smooth": f"{_gs:.6e}", "gnorm_inv": f"{_gi:.6e}",
                    "gnorm_total": f"{_gt:.6e}",
                    "ratio_smooth_inv": f"{_gs / max(_gi, 1e-30):.6e}",
                    "loss_smooth": f"{float(_ls.detach()):.6e}",
                    "loss_inv": f"{float(_li.detach()):.6e}"})
            if scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if world_size > 1:
                    _allreduce_grads(all_params, world_size)
                grad_norm = torch.nn.utils.clip_grad_norm_(all_params, 1.0).item()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if world_size > 1:
                    _allreduce_grads(all_params, world_size)
                grad_norm = torch.nn.utils.clip_grad_norm_(all_params, 1.0).item()
                optimizer.step()

            scheduler.step()
            global_step += 1
            epoch_steps += 1

            # JEPA momentum target: update AFTER the online step, so the
            # target always trails the online weights by one update.
            if ema_module is not None:
                ema_update(ema_module, module, ema_momentum_at(
                    global_step, total_steps, ema_base,
                    config.get("jepa_ema_momentum_final")))

            # Accumulate epoch losses
            for k, v in losses.items():
                if k not in epoch_losses:
                    epoch_losses[k] = 0.0
                epoch_losses[k] += v.item()

            # Log
            if global_step % config["log_every_steps"] == 0:
                row = {
                    "step": global_step,
                    "epoch": epoch,
                    "wallclock_s": f"{time.time() - wall_start:.1f}",
                    "lr": f"{scheduler.get_last_lr()[0]:.2e}",
                    "grad_norm": f"{grad_norm:.4f}",
                }
                for k in loss_fields:
                    row[k] = f"{losses[k].item():.6f}"
                train_logger.log(row)

            # Periodic checkpoint (rank 0 only — single shared file)
            if is_main and global_step % config["checkpoint_every_steps"] == 0:
                save_checkpoint(
                    str(log_dir / "latest_checkpoint.pt"),
                    module, loss_module, optimizer, scheduler, scaler,
                    epoch, global_step, best_val_loss, patience_counter, config,
                    ema_module=ema_module,
                )

            # Hard step cap (smoke runs)
            max_steps = config.get("max_steps")
            if max_steps is not None and global_step >= max_steps:
                if is_main:
                    print(f"\nReached --max-steps {max_steps}; stopping.")
                    save_checkpoint(
                        str(log_dir / "latest_checkpoint.pt"),
                        module, loss_module, optimizer, scheduler, scaler,
                        epoch, global_step, best_val_loss, patience_counter, config,
                        ema_module=ema_module,
                    )
                if world_size > 1:
                    import torch.distributed as dist
                    dist.barrier()
                    dist.destroy_process_group()
                return

        # End of epoch: validate on rank 0 and broadcast so every rank runs the
        # same deterministic early-stop (weights are kept bit-identical across
        # ranks by the per-step grad all-reduce, so the decision is consistent).
        avg_train = {k: v / max(epoch_steps, 1) for k, v in epoch_losses.items()}
        if is_main:
            val_losses = validate(
                module, loss_module, val_loader, option, device,
                direction_selections=direction_selections,
                recon=recon_decoder, recon_cfg=recon_cfg,
                ema_module=ema_module,
            )
        else:
            val_losses = None
        if world_size > 1:
            import torch.distributed as dist
            _vl = [val_losses]
            dist.broadcast_object_list(_vl, src=0)
            val_losses = _vl[0]

        # Log validation
        val_row = {
            "step": global_step,
            "epoch": epoch,
            "wallclock_s": f"{time.time() - wall_start:.1f}",
        }
        for k in loss_fields:
            val_row[k] = f"{val_losses.get(k, 0):.6f}"
        val_logger.log(val_row)

        train_str = " | ".join(f"{k}={avg_train.get(k,0):.4f}" for k in summary_fields)
        val_str = " | ".join(f"{k}={val_losses.get(k,0):.4f}" for k in summary_fields)
        elapsed_min = (time.time() - wall_start) / 60
        if is_main:
            print(f"Epoch {epoch:3d} | train: {train_str} | val: {val_str} | "
                  f"lr={scheduler.get_last_lr()[0]:.2e} | {elapsed_min:.1f}m")
            _tbl = getattr(loss_module, "density_table", None)
            if _tbl is not None:
                print(f"  density q: fallback (q=1) fraction so far "
                      f"{_tbl.fallback_fraction:.4%} of {_tbl.n_lookups:,} lookups")
            _gtbl = getattr(loss_module, "graph_table", None)
            if _gtbl is not None:
                print(f"  graph table: star-not-in-table fraction so far "
                      f"{_gtbl.fallback_fraction:.4%} of {_gtbl.n_lookups:,} lookups")

        # v12 refresh: snapshot teacher, conformal cal, audit eval, gate +
        # admit. Trigger: warmup_epochs done AND on a refresh_every boundary,
        # OR (catch-up) post-warmup with no admissions yet (handles resume
        # after a refresh-time crash — without this, missing refresh #0
        # would silently push the first admission to the next cadence
        # boundary).
        if v12_state is not None:
            epochs_done = epoch + 1
            past_warmup = epochs_done >= v12_cfg.warmup_epochs
            on_cadence = past_warmup and (
                (epochs_done - v12_cfg.warmup_epochs)
                % v12_cfg.refresh_every == 0
            )
            no_admissions = sum(
                v12_state.n_admitted(m, t) for (m, t) in v12_target_pairs
            ) == 0
            catchup = past_warmup and no_admissions and not on_cadence
            if on_cadence or catchup:
                refresh_idx = (
                    (epochs_done - v12_cfg.warmup_epochs)
                    // v12_cfg.refresh_every
                )
                if catchup:
                    print(f"[v12] catch-up refresh — post-warmup with no "
                          f"prior admissions (epoch {epoch})")
                print(f"[v12] refresh #{refresh_idx} at epoch {epoch} — "
                      f"snapshot teacher, conformal cal, audit, gate + admit ...")
                t_refresh = time.time()
                module.eval()
                loss_module.eval()
                try:
                    audit_metrics = refresh_learned_truth(
                        alignment_module=module,
                        loss_module=loss_module,
                        refresh_loader=v12_refresh_loader,
                        splits=v12_splits,
                        v12_config=v12_cfg,
                        modality_specific_targets=(
                            alignment_config.modality_specific_targets),
                        catalog_labels=CATALOG_LABELS,
                        state=v12_state,
                        refresh_idx=refresh_idx,
                        device=device,
                    )
                finally:
                    module.train()
                    loss_module.train()
                audit_metrics["epoch"] = float(epoch)
                audit_metrics["wallclock_s"] = float(time.time() - wall_start)
                # Format row for the audit logger (string-valued cells, like
                # the existing train/val loggers).
                row = {}
                for k in v12_audit_logger.fieldnames:
                    v = audit_metrics.get(k, float("nan"))
                    row[k] = f"{v:.6f}" if isinstance(v, float) else str(v)
                v12_audit_logger.log(row)
                # Echo a one-line per-target summary to .out.
                summary = " | ".join(
                    f"{m}.{t}: r2={audit_metrics.get(f'audit_r2__{m}__{t}', float('nan')):.3f} "
                    f"n_adm={int(audit_metrics.get(f'n_admitted_total__{m}__{t}', 0))}"
                    for (m, t) in v12_target_pairs
                )
                print(f"[v12] refresh #{refresh_idx} done in "
                      f"{time.time() - t_refresh:.1f}s | {summary}")

        # Early stopping + best-checkpoint selection — monitored metric is
        # config-driven (see default_train_config "early_stop_metric").
        es_keys = str(config["early_stop_metric"]).split("+")
        missing = [k for k in es_keys if k not in val_losses]
        if missing:
            raise KeyError(
                f"early_stop_metric '{config['early_stop_metric']}' references "
                f"unknown val-loss keys {missing}; available: {sorted(val_losses)}")
        val_total = sum(float(val_losses[k]) for k in es_keys)
        if val_total < best_val_loss:
            best_val_loss = val_total
            patience_counter = 0
            if is_main:  # single shared best_checkpoint.pt
                save_checkpoint(
                    str(log_dir / "best_checkpoint.pt"),
                    module, loss_module, optimizer, scheduler, scaler,
                    epoch, global_step, best_val_loss, patience_counter, config,
                    ema_module=ema_module,
                )
        else:
            patience_counter += 1
            if patience_counter >= config["early_stopping_patience"]:
                if is_main:
                    print(f"\nEarly stopping at epoch {epoch} (patience={config['early_stopping_patience']})")
                break

        # Save latest checkpoint every epoch (rank 0 only)
        if is_main:
            save_checkpoint(
                str(log_dir / "latest_checkpoint.pt"),
                module, loss_module, optimizer, scheduler, scaler,
                epoch, global_step, best_val_loss, patience_counter, config,
                ema_module=ema_module,
            )
            # Named snapshots (0-based `epoch`, as in val_losses.csv). Default off.
            if epoch in (config.get("save_epochs") or ()):
                save_checkpoint(
                    str(log_dir / f"checkpoint_ep{epoch}.pt"),
                    module, loss_module, optimizer, scheduler, scaler,
                    epoch, global_step, best_val_loss, patience_counter, config,
                    ema_module=ema_module,
                )

    train_logger.close()
    val_logger.close()
    if v12_audit_logger is not None:
        v12_audit_logger.close()

    elapsed_total = (time.time() - wall_start) / 3600
    if is_main:
        print(f"\nTraining complete. {elapsed_total:.2f}h, {global_step} steps, "
              f"best_val_loss={best_val_loss:.6f}")
        print(f"Checkpoints: {log_dir}")

    # Sync + tear down the process group BEFORE the (rank-0-only, multi-minute)
    # Stage 2 eval. If non-main ranks instead waited on an NCCL barrier while
    # rank 0 evaluated, that wait blows the 600s NCCL watchdog and SIGABRTs them
    # (the post-eval token extraction + checks can take >10 min).
    # Stage 2 is single-rank inference and issues no collectives, so it is safe
    # to run after teardown; the other ranks just fall through and exit.
    if world_size > 1:
        import torch.distributed as dist
        dist.barrier()
        dist.destroy_process_group()

    # Automatic post-run Stage 2 evaluation on the best checkpoint: the gating
    # checks (logg recovery / cross-modal similarity / residual preservation)
    # plus the diagnostics (residual-vs-feature ceiling, cross-modal retrieval,
    # shared-token effective rank) and the shared-embedding UMAP. Best-effort —
    # an eval failure must not change the training job's exit code.
    best_ckpt = log_dir / "best_checkpoint.pt"
    if os.environ.get("FAME_SKIP_POST_EVAL"):  # its concept recovery is OOM-killed at 100G, which fails the job
        print("[post-eval] skipped (FAME_SKIP_POST_EVAL)")
    elif is_main and best_ckpt.exists():
        print("\n[post-eval] running Stage 2 evaluation on best_checkpoint.pt ...")
        try:
            from multimodal_alignment.evaluation.evaluate_alignment import evaluate as _evaluate
            _, _overall, _report = _evaluate(
                log_dir, checkpoint_name="best_checkpoint.pt", fold="val",
            )
            print(f"[post-eval] OVERALL={_overall}  report → {_report}")
        except Exception as e:  # noqa: BLE001 — eval must not fail the job
            import traceback
            print(f"[post-eval] evaluation failed ({type(e).__name__}: {e})")
            traceback.print_exc()
    elif is_main:
        print("[post-eval] no best_checkpoint.pt — skipping Stage 2 evaluation")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train alignment module")
    parser.add_argument(
        "--option", type=str, default="A",
        choices=["A", "B", "C", "supervised", "jepa", "vicreg", "dualformer"],
        help="v1 (A/B/C) or v2 (supervised/jepa/vicreg) loss to use.",
    )
    parser.add_argument("--config", type=str, default=None,
                        help="Path to YAML config (overrides defaults)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Run 5 steps only for smoke testing")
    parser.add_argument("--exp-name", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument(
        "--modalities", nargs="+", default=None,
        help="Restrict to a subset of modalities (e.g. --modalities kepler_lc lamost). "
             "Default loads every cache present in cache_root.",
    )
    parser.add_argument(
        "--max-steps", type=int, default=None,
        help="Hard cap on training steps; useful for finite smoke runs.",
    )
    parser.add_argument(
        "--d-shared", type=int, default=None,
        help="Override shared-token dim (default 64). Stage 1.7 SAE assumes 64; "
             "non-default dims require a matching SAE config downstream.",
    )
    parser.add_argument(
        "--d-res", type=int, default=None,
        help="Override residual-token dim (default 192). Stage 1.7 SAE assumes 192.",
    )
    args = parser.parse_args()

    config = default_train_config()
    config["option"] = args.option

    if args.config:
        file_config = load_yaml(args.config)
        if "training" in file_config:
            config.update(file_config["training"])
        if "alignment" in file_config:
            for k in ["d_shared", "d_res", "hidden_dim", "n_layers", "dropout",
                       "direction_selection_subsample_size",
                       "jepa_lambda_res", "jepa_predictor_type",
                       "jepa_predictor_hidden_mult", "jepa_predictor_dropout",
                       "jepa_predictor_n_tokens", "jepa_predictor_n_layers",
                       "jepa_predictor_n_heads",
                       "jepa_ema_momentum", "jepa_ema_momentum_final",
                       "jepa_predictor_norm",
                       "df_lambda_duality", "df_lambda_var", "df_lambda_cov",
                       "df_lambda_res", "df_lambda_var_dim",
                       "vicreg_invariance", "vicreg_variance", "vicreg_covariance",
                       "vicreg_cross_stream", "cross_stream_kernel",
                       "pair_weighting",
                       "vicreg_smoothness", "smoothness_k", "smoothness_ref_labels",
                       "smooth_graph", "smooth_eps", "smooth_density_path",
                       "vicreg_measure", "smooth_graph_table_path",
                       "smooth_latent_count", "shared_coord_weight",
                       "residual_from_shared", "vicreg_expander_dim", "pair_objective", "jepa_target_standardize", "aux_as_modality", "aux_always_present", "jepa_shared_predictor", "jepa_token_invariance", "jepa_predictor_hidden_mult",
                       "shared_targets", "modality_specific_targets",
                       "v12"]:
                if k in file_config["alignment"]:
                    config[k] = file_config["alignment"][k]
        if "backbone" in file_config:
            config["backbone"] = file_config["backbone"]
        if "latent_backbone" in file_config:
            config["latent_backbone"] = file_config["latent_backbone"]

    # CLI overrides
    if args.exp_name:
        config["exp_name"] = args.exp_name
    if args.batch_size:
        config["batch_size"] = args.batch_size
    if args.max_epochs:
        config["max_epochs"] = args.max_epochs
    if args.lr:
        config["lr"] = args.lr
    if args.modalities:
        config["modalities"] = list(args.modalities)
    if args.max_steps is not None:
        config["max_steps"] = args.max_steps
    if args.d_shared is not None:
        config["d_shared"] = args.d_shared
    if args.d_res is not None:
        config["d_res"] = args.d_res

    if args.smoke_test:
        config["max_epochs"] = 1
        config["batch_size"] = 16
        config["checkpoint_every_steps"] = 3
        config["log_every_steps"] = 1
        config["warmup_steps"] = 2
        config["early_stopping_patience"] = 999
        config["num_workers"] = 0
        if config["exp_name"] is None:
            config["exp_name"] = f"smoke_test_{config['option']}"

    train(config, resume_from=args.resume)


if __name__ == "__main__":
    main()
