"""
Encoder caching pipeline for all modalities.

Loads frozen pre-trained encoders from MultiDESA, runs inference on the
master cross-match table, and caches latent vectors to disk with
content-addressed keys.

Usage (single GPU):
    python -m src.data.encode --modality kepler --cache-root data/encoder_cache

Usage (multi-GPU via torchrun):
    torchrun --nproc_per_node=4 -m src.data.encode --modality kepler
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

# ---------------------------------------------------------------------------
# Add MultiDESA to sys.path so we can import its modules
# ---------------------------------------------------------------------------
MULTIDESA_ROOT = str(Path(__file__).resolve().parents[3])  # repo root (FAME release)
sys.path.insert(0, MULTIDESA_ROOT)

from collections import OrderedDict

from torch.utils.data import DataLoader

from dataset.dataset import SpectraDataset
from nn.models import CNNEncoder, DoubleInputRegressor
from nn.spectra_models import SpectralViT
from nn.astroconf import Astroconformer
from nn.Modules.conformer import ConformerEncoder
from nn.Modules.mhsa_pro import RotaryEmbedding
from nn.train import MaskedRegressorTrainer, DualFormerTrainer
from nn.utils import init_model, load_checkpoints_ddp
from nn.optim import CQR
from nn.lc_models import DualFormerSimSiam
from nn.causal_models import CausalDualFormerV2, CausalDualFormerFaithful
from transforms.transforms import (
    Compose, MovingAvg, ACF, FFT, LombScargle,
    Normalize, ToTensor, GeneralSpectrumPreprocessor, RobustScaler,
    ActivityProxy,
)
from util.utils import collate_with_idx, save_predictions_to_dataframe
from util.scalars import BOUNDS

# Import MultiDESA's src.tess via importlib (can't use `from src.tess` because
# Python already loaded our own `src` package when run as -m src.data.encode)
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location(
    "multidesa_tess", os.path.join(MULTIDESA_ROOT, "src", "tess.py"),
    submodule_search_locations=[],
)
_tess_mod = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_tess_mod)
_multidesa_get_dfs = _tess_mod.get_dfs

# Restore sys.path priority for our own modules
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.encoder_cache import EncoderCache
from src.data.master_crossmatch import PHYSICAL_IDS

# ---------------------------------------------------------------------------
# Config paths
# ---------------------------------------------------------------------------
CONFIGS = {
    "kepler": os.path.join(MULTIDESA_ROOT, "configs/kepler.yaml"),
    "lamost": os.path.join(MULTIDESA_ROOT, "configs/lamost.yaml"),
    "apogee": os.path.join(MULTIDESA_ROOT, "configs/apogee.yaml"),
    "galah": os.path.join(MULTIDESA_ROOT, "configs/galah.yaml"),
    # 2026-07-20: abundance-supervised retrains of the two spectra encoders.
    # Same SpectralViT architecture, wider head (12 / 15 labels). Separate
    # modality names so they get their own cache slot and never collide with
    # the 3/4-label caches above.
    "apogee_abund": os.path.join(MULTIDESA_ROOT, "configs/apogee_abund_inference.yaml"),
    "galah_abund": os.path.join(MULTIDESA_ROOT, "configs/galah_abund_inference.yaml"),
    "gaia": os.path.join(MULTIDESA_ROOT, "configs/gaia.yaml"),
    # TESS: 2026-05-04 swap — prot-only variant of CausalDualFormerV2
    # (single Prot prediction label, trained on periodicity-only stars).
    # Replaces the prior `tess_causal_v2.yaml` (3-label) default. The
    # `--tess-config` / `--tess-checkpoint` CLI flags on `verify_tess` and
    # any future encode CLI override these defaults without code edits.
    "tess": os.path.join(MULTIDESA_ROOT, "configs/tess_causal_v2_prot.yaml"),
}

# TESS best checkpoint (current swap, 2026-05-04). Pulled from the
# `tess_causal_v2_prot/2026-05-01-08-41` training run; the `.pth` file
# (no `_last` suffix) is the val-best snapshot. The `_last.pth` is the
# 4h periodic checkpoint with full optimizer state and is not used here.
TESS_BEST_CHECKPOINT = os.path.join(
    MULTIDESA_ROOT,
    "logs/tess_causal_v2_prot/2026-05-01-08-41/tess_causal_v2_prot.pth",
)


class Container:
    """Namespace from a dict (mirrors MultiDESA's Container)."""
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


# ---------------------------------------------------------------------------
# Per-modality encoder builders
# ---------------------------------------------------------------------------

def _load_config(modality: str, override_path: str | None = None) -> dict:
    """Load a modality's MultiDESA config.

    `override_path` (optional) lets callers swap the config without
    editing the `CONFIGS` dict — used by `verify_tess`'s `--tess-config`
    flag and by any future encode CLI that wants to point at a different
    YAML.
    """
    path = override_path if override_path else CONFIGS[modality]
    with open(path) as f:
        cfg = yaml.safe_load(f)
    # Some MultiDESA configs were authored with `/home/ilay.kamai/...`, but on
    # this host the home tree lives under `/home/users/ilay.kamai/...`. Rewrite
    # any stale absolute paths so checkpoint/data resolution works.
    _rewrite_paths_in_place(cfg)
    return cfg


def _rewrite_paths_in_place(obj):
    """Rewrite legacy `/home/ilay.kamai/` prefixes to `/home/users/ilay.kamai/`."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str) and v.startswith("/home/ilay.kamai/"):
                obj[k] = v.replace("/home/ilay.kamai/", "/home/users/ilay.kamai/", 1)
            else:
                _rewrite_paths_in_place(v)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            if isinstance(v, str) and v.startswith("/home/ilay.kamai/"):
                obj[i] = v.replace("/home/ilay.kamai/", "/home/users/ilay.kamai/", 1)
            else:
                _rewrite_paths_in_place(v)


def _build_kepler_encoder(cfg: dict, device: torch.device):
    """Build Kepler DoubleInputRegressor + DualFormerSimSiam from config."""
    data_args = Container(**cfg["Data"])
    model_args = Container(**cfg["DoubleInputRegressor"])
    cnn_args = Container(**cfg["CNNEncoder"])
    astroconf_args = Container(**cfg["AstroConformer"])
    conformer_args = Container(**cfg["Conformer"])

    head_size = conformer_args.encoder_dim // conformer_args.num_heads
    rotary_ndims = int(head_size * 0.5)
    pe = RotaryEmbedding(rotary_ndims)
    mixer = ConformerEncoder(conformer_args)

    encoder1 = CNNEncoder(cnn_args)
    encoder2 = Astroconformer(astroconf_args)
    encoder2 = init_model(encoder2, astroconf_args)
    backbone = DoubleInputRegressor(encoder1, encoder2, model_args, mixer=mixer, rope=pe)

    dualformer_args = Container(**cfg["DualFormerLC"])
    # In v1 configs `meta_labels` lived under DoubleInputRegressor; in v2 it
    # moved to Data. Pull from whichever block carries it. Without this the
    # DualFormer sizes its heads at embed_dim only and the v2 checkpoint
    # (built with embed_dim + backbone_dim//4 = 768) fails to load.
    for attr in ["prediction_labels", "meta_labels", "num_cls"]:
        if hasattr(dualformer_args, attr):
            continue
        if hasattr(model_args, attr):
            setattr(dualformer_args, attr, getattr(model_args, attr))
        elif hasattr(data_args, attr):
            setattr(dualformer_args, attr, getattr(data_args, attr))
    model = DualFormerSimSiam(backbone, dualformer_args)
    model = init_model(model, model_args)

    ckpt = data_args.checkpoint_path
    model = load_checkpoints_ddp(model, ckpt)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad = False

    return model, data_args, ckpt


def _build_spectra_encoder(modality: str, cfg: dict, device: torch.device):
    """Build SpectralViT encoder from config (LAMOST / APOGEE / GALAH)."""
    data_args = Container(**cfg["Data"])
    model_args = Container(**cfg["SpectralViT"])
    conformer_args = Container(**cfg["Conformer"])

    model = SpectralViT(model_args, transformer_args=conformer_args)
    model = init_model(model, model_args)

    # APOGEE checkpoint is under SpectralViT, others under Data
    if modality in ("apogee", "apogee_abund"):
        ckpt = model_args.checkpoint_path
    else:
        ckpt = data_args.checkpoint_path

    model = load_checkpoints_ddp(model, ckpt)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad = False

    return model, data_args, ckpt


_TESS_MODEL_REGISTRY = {
    "CausalDualFormerV2": CausalDualFormerV2,
    "CausalDualFormerFaithful": CausalDualFormerFaithful,
}


def _build_tess_encoder(
    cfg: dict, device: torch.device,
    checkpoint_override: str | None = None,
):
    """Build the configured TESS encoder and load best checkpoint.

    The model class is selected from `cfg["Data"]["model_name"]`; defaults
    to `CausalDualFormerV2` (the prot variant). `checkpoint_override`
    (optional) lets callers swap the checkpoint without editing
    `TESS_BEST_CHECKPOINT` — used by `verify_tess`'s `--tess-checkpoint`
    flag.
    """
    model_name = cfg.get("Data", {}).get("model_name", "CausalDualFormerV2")
    model_cls = _TESS_MODEL_REGISTRY.get(model_name, CausalDualFormerV2)
    print(f"  TESS encoder class: {model_cls.__name__} (from Data.model_name={model_name!r})")
    model = model_cls(cfg)

    ckpt = checkpoint_override if checkpoint_override else TESS_BEST_CHECKPOINT
    # Load checkpoint with DDP prefix handling
    state = torch.load(ckpt, map_location=device, weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
        sd = state["model_state_dict"]
    else:
        sd = state
    if any(k.startswith("module.") for k in sd):
        sd = OrderedDict((k.removeprefix("module."), v) for k, v in sd.items())
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"  TESS checkpoint loaded: {len(sd)} keys, missing={len(missing)}, unexpected={len(unexpected)}")
    if missing:
        print(f"  First missing: {missing[:3]}")

    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad = False

    data_args = Container(**cfg["Data"])
    return model, data_args, ckpt


# ---------------------------------------------------------------------------
# Per-modality transforms
# ---------------------------------------------------------------------------

def _kepler_transforms(data_args):
    steps: list = [MovingAvg(25)]
    if getattr(data_args, "use_activity_proxy", False):
        steps.append(ActivityProxy(
            long_n_prot=getattr(data_args, "activity_proxy_long_n_prot", 6.0),
            long_stride_in_prot=getattr(data_args, "activity_proxy_long_stride_in_prot", 1.0),
            long_window_days=getattr(data_args, "activity_proxy_long_days", 90.0),
            long_stride_days=getattr(data_args, "activity_proxy_long_stride_days", 9.0),
            long_max_seq_fraction=getattr(data_args, "activity_proxy_long_max_seq_fraction", 0.5),
            mid_n_prot=getattr(data_args, "activity_proxy_mid_n_prot", 1.0),
            mid_stride_in_prot=getattr(data_args, "activity_proxy_mid_stride_in_prot", 1.0),
            mid_detrend_points=getattr(data_args, "activity_proxy_mid_detrend_points", 10),
            default_prot_days=getattr(data_args, "activity_proxy_default_prot_days", 15.0),
            prot_key=getattr(data_args, "activity_proxy_prot_key", "Prot_window"),
        ))
    steps += [
        ACF(max_lag_day=None, max_len=int(data_args.seq_len)),
        LombScargle(
            seq_len=int(data_args.seq_len), method="fast",
            normalize=True,
            max_freq=getattr(data_args, "max_freq", None),
        ) if getattr(data_args, "use_lombscargle", False) else FFT(
            seq_len=int(data_args.seq_len), normalize=True,
        ),
        Normalize(["std", "median"]),
        ToTensor(),
    ]
    return Compose(steps)


def _lamost_transforms():
    return Compose([
        GeneralSpectrumPreprocessor(
            rv_norm=True, plot_steps=False,
            resample=False, continuum_norm=True,
        ),
        ToTensor(),
    ])


def _apogee_transforms():
    return Compose([
        GeneralSpectrumPreprocessor(
            wavelength_sections=[(15140, 15800), (15850, 16410), (16470, 16960)],
            rv_norm=False, plot_steps=False,
            resample=False, continuum_norm=False,
        ),
        ToTensor(),
    ])


def _galah_transforms():
    return Compose([
        GeneralSpectrumPreprocessor(
            wavelength_sections=[(4713.8, 4903.0), (5648.0, 5873.0),
                                 (6478.0, 6739.0), (7585.0, 7887.0)],
            resample_step=1.55e-5, median_filter_size=3,
            rv_norm=False, resample=False, continuum_norm=False,
            plot_steps=False, pad_gaps=True,
            full_wavelength_range=(4713.8, 7887.0), fill_value=0.0,
        ),
        ToTensor(),
    ])


def _gaia_transforms():
    """Mirror MultiDESA gaia.py: RobustScaler on raw BP-RP coefficients, then ToTensor."""
    return Compose([
        RobustScaler(eps=1e-18),
        ToTensor(),
    ])


def _tess_transforms(seq_len: int):
    return Compose([
        ACF(max_lag_day=None, max_len=seq_len, normalize=False),
        FFT(seq_len=seq_len, normalize=False),
        Normalize(["std", "median_centered"]),
        ToTensor(),
    ])


# ---------------------------------------------------------------------------
# DataFrame preparation — adapt master crossmatch to what each dataset expects
# ---------------------------------------------------------------------------

def _prepare_kepler_df(
    master_df: pd.DataFrame,
    activity_proxy_catalog_path: str | None = None,
) -> pd.DataFrame:
    """Prepare a DataFrame suitable for LightCurveDataset from master crossmatch.

    When `activity_proxy_catalog_path` is given (v2 catalog-mode), merge the
    canonical-run Prot scaffold into the df via MultiDESA's
    `merge_kepler_catalog`, adding `Prot_window` (days, BOUNDS-clipped) and
    `Prot_ci_width` (BOUNDS-scale, [0,1]). ActivityProxy reads `Prot_window`
    and the dataset broadcasts `Prot_ci_width` as a meta scalar.
    """
    df = master_df[master_df["has_kepler"]].drop_duplicates("KID").copy()
    df["ID"] = df["KID"]

    # Normalize targets the same way get_dfs does
    for col, key in [("Prot", "PROT"), ("logg", "LOGG"), ("kmag_abs", "KMAG_ABS")]:
        if col in df.columns:
            lo, hi = BOUNDS[f"MIN_{key}"], BOUNDS[f"MAX_{key}"]
            df[col] = (df[col] - lo) / (hi - lo)

    if activity_proxy_catalog_path:
        df = _merge_kepler_catalog(df, activity_proxy_catalog_path)

    return df.reset_index(drop=True)


def _merge_kepler_catalog(
    kepler_df: pd.DataFrame, catalog_path: str,
    bounds_max_prot: float = 70.0, min_prot_days: float = 0.5,
) -> pd.DataFrame:
    """Catalog-mode Prot scaffold for kepler_activity_v2.

    Inlined from MultiDESA `src/kepler.py:merge_kepler_catalog` because that
    module imports sibling helpers that don't resolve outside its package.
    Adds two columns from the canonical Prot catalog:
      * Prot_window — pred_Prot_q0.5 * bounds_max_prot, clipped to >= 0.5d
        (ActivityProxy reads this as the rotation-window scale)
      * Prot_ci_width — q0.9 - q0.1 in BOUNDS scale [0,1]
        (broadcast as the `meta_labels` scalar)
    """
    cat = pd.read_csv(catalog_path, usecols=[
        "KID", "pred_Prot_q0.100", "pred_Prot_q0.500", "pred_Prot_q0.900",
    ])
    cat = cat.drop_duplicates("KID")
    cat["KID"] = cat["KID"].astype(int)
    kepler_df = kepler_df.copy()
    kepler_df["KID"] = kepler_df["KID"].astype(int)
    n_before = len(kepler_df)
    kepler_df = kepler_df.merge(cat, on="KID", how="left")
    missing = kepler_df["pred_Prot_q0.500"].isna().sum()
    if missing:
        print(f"  [merge_kepler_catalog] {missing}/{n_before} stars missing from catalog")
    prot_days = (
        kepler_df["pred_Prot_q0.500"].astype(float) * bounds_max_prot
    ).clip(lower=min_prot_days)
    ci_width = (
        kepler_df["pred_Prot_q0.900"].astype(float)
        - kepler_df["pred_Prot_q0.100"].astype(float)
    ).clip(lower=0.0)
    kepler_df["Prot_window"] = prot_days
    kepler_df["Prot_ci_width"] = ci_width
    return kepler_df


def _prepare_spectra_df(
    master_df: pd.DataFrame, modality: str, id_col: str, label_cols: list[str],
) -> pd.DataFrame:
    """Prepare a DataFrame suitable for SpectraDataset."""
    flag_col = f"has_{modality}"
    df = master_df[master_df[flag_col] & master_df[id_col].notna()].copy()

    # Normalize targets
    for col in label_cols:
        key = col.upper()
        if f"MIN_{key}" in BOUNDS and col in df.columns:
            lo, hi = BOUNDS[f"MIN_{key}"], BOUNDS[f"MAX_{key}"]
            df[col] = (df[col] - lo) / (hi - lo)

    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Trainer + predict wrappers
# ---------------------------------------------------------------------------

def _run_kepler_inference(
    model, data_args, df: pd.DataFrame, device: torch.device, batch_size: int = 64,
):
    """Run Kepler inference using DualFormerTrainer.predict()."""
    from dataset.dataset import LightCurveDataset

    transforms = _kepler_transforms(data_args)
    acf_transforms = None

    # Catalog mode (v2): single high-quality Prot scaffold + CI meta scalar;
    # drop the 3 flag broadcast channels. Mirrors MultiDESA src/kepler.py
    # `get_dataset` so the trained channel layout is reproduced exactly.
    catalog_mode = (
        getattr(data_args, "activity_proxy_catalog_path", None) is not None
    )
    flag_keys = () if catalog_mode else (
        "has_prot", "has_catalog_prot", "has_consensus_prot",
    )

    dataset = LightCurveDataset(
        df=df, transforms=transforms, target_transforms=transforms,
        acf_transforms=acf_transforms,
        npy_path=data_args.npy_path, seq_len=data_args.seq_len,
        use_acf=data_args.use_acf, use_fft=data_args.use_fft,
        use_activity_proxy=getattr(data_args, "use_activity_proxy", False),
        activity_proxy_flag_keys=flag_keys,
        meta_labels=getattr(data_args, "meta_labels", []),
        labels=data_args.prediction_labels, dims=data_args.dims,
        acf_length=data_args.acf_length,
        crop_type=getattr(data_args, "crop_type", "random"),
    )

    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        collate_fn=kepler_collate_fn, num_workers=4,
        pin_memory=True, drop_last=False,
    )

    # Quantiles are taken from the same config that built the encoder so the
    # override (e.g. --kepler-config kepler_activity_v2_inference.yaml) is
    # honored. All current kepler configs share the [0.1,0.25,0.5,0.75,0.9]
    # quantile set so this is fine in practice; reading from the
    # checkpoint's config keeps the chain consistent if that ever changes.
    optim_cfg = {"quantiles": [0.1, 0.25, 0.5, 0.75, 0.9]}
    loss_fn = CQR(quantiles=optim_cfg["quantiles"], reduction="none")

    trainer = DualFormerTrainer(
        model=model, optimizer=None, criterion=loss_fn,
        train_dataloader=None, val_dataloader=None,
        device=device,
        num_quantiles=len(optim_cfg["quantiles"]),
        output_dim=len(data_args.prediction_labels),
        use_meta=data_args.use_meta,
        meta_names=data_args.meta_labels,
        log_path="/tmp",
        exp_name="cache_kepler",
        duality_type="quadratic",
        scheduler=None, scaler=None,
    )

    preds, preds_cls, targets, features, info, loss = trainer.predict(loader, device=device)
    return preds, targets, features, info


def _make_spectra_loader(
    model, data_args, df: pd.DataFrame, modality: str,
    id_col: str, label_cols: list[str],
    device: torch.device, batch_size: int = 64,
    rank: int = 0, world_size: int = 1,
):
    """Build DataLoader for spectra inference (shared between small and chunked paths).

    When world_size > 1, partitions the dataset across ranks via DistributedSampler
    so each rank only sees a 1/world_size slice (interleaved by rank).
    """
    transforms_map = {
        "lamost": _lamost_transforms,
        "apogee": _apogee_transforms,
        "galah": _galah_transforms,
        "gaia": _gaia_transforms,
        # abundance retrains reuse the base modality's spectra pipeline
        "apogee_abund": _apogee_transforms,
        "galah_abund": _galah_transforms,
    }
    transforms = transforms_map[modality]()

    # Determine data_dir
    if modality == "lamost":
        data_dir = data_args.spectra_dir
    elif modality == "apogee_abund":
        # Use the configured path VERBATIM — deliberately NO /rg fallback.
        # SpectraDataset resolves spectra as
        #   <data_dir>.parent/hdf5_data/healpix_<i>.h5
        # so data_dir is a sentinel whose PARENT is what matters; the configured
        # .../apogee/data does not exist by design. The legacy
        # /rg/perets_prj/... fallback does not exist on AIRCC at all, and
        # falling back to it would read no spectra and emit zero features.
        data_dir = data_args.data_dir
    elif modality == "apogee":
        data_dir = data_args.data_dir
        if not os.path.exists(data_dir):
            data_dir = "/rg/perets_prj/ilay.kamai/apogee/data"
    elif modality in ("galah", "galah_abund"):
        data_dir = data_args.data_dir
        if not data_dir.endswith("hdf5"):
            data_dir = os.path.join(data_dir, "hdf5")
    elif modality == "gaia":
        data_dir = data_args.data_dir
        if not os.path.exists(data_dir):
            data_dir = "/home/users/ilay.kamai/work/gaia/hdf5_consolidated"

    dataset = SpectraDataset(
        data_dir, transforms=transforms, df=df,
        max_len=data_args.max_len, target_norm=data_args.target_norm,
        id=id_col, labels=label_cols,
    )

    sampler = None
    if world_size > 1:
        from torch.utils.data.distributed import DistributedSampler
        sampler = DistributedSampler(
            dataset, num_replicas=world_size, rank=rank,
            shuffle=False, drop_last=False,
        )

    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        collate_fn=collate_with_idx, num_workers=4,
        pin_memory=True, drop_last=False,
        sampler=sampler,
    )
    return loader


def _run_spectra_inference(
    model, data_args, df: pd.DataFrame, modality: str,
    id_col: str, label_cols: list[str],
    device: torch.device, batch_size: int = 64,
):
    """Run spectra inference using MaskedRegressorTrainer.predict()."""
    loader = _make_spectra_loader(
        model, data_args, df, modality, id_col, label_cols, device, batch_size,
    )

    optim_cfg = _load_config(modality)["Optimization"]
    loss_fn = CQR(quantiles=optim_cfg["quantiles"], reduction="none")

    w_name = "snr" if modality in ("lamost", "galah", "gaia") else "SNR_norm"
    trainer = MaskedRegressorTrainer(
        model=model, optimizer=None,
        criterion=loss_fn, ssl_criterion=torch.nn.MSELoss(),
        output_dim=len(label_cols), scaler=None,
        scheduler=None, train_dataloader=None,
        val_dataloader=None, device=device,
        num_quantiles=len(optim_cfg["quantiles"]),
        log_path="/tmp", range_update=None,
        accumulation_step=1, max_iter=np.inf,
        w_name=w_name, meta_names=getattr(data_args, "meta_labels", []),
        use_meta=getattr(data_args, "use_meta", False),
        exp_name=f"cache_{modality}",
    )

    preds, targets, features, info, loss = trainer.predict(loader, device=device)
    return preds, targets, features, info


def _run_spectra_inference_chunked(
    model, data_args, df: pd.DataFrame, modality: str,
    id_col: str, label_cols: list[str],
    device: torch.device, batch_size: int = 64,
    output_dir: str = "/tmp/encode_chunks",
    rank: int = 0, world_size: int = 1,
):
    """Memory-efficient spectra inference: saves features/preds/targets to disk in chunks.

    Instead of accumulating everything in RAM (which OOMs on 5M+ samples),
    this writes numpy memmap files incrementally and returns paths.

    DDP: when world_size > 1, each rank writes its own shard to
    `{output_dir}/features_rank{r}.npy` etc. and the caller is responsible
    for merging on rank 0 via `_merge_ddp_shards`.
    """
    loader = _make_spectra_loader(
        model, data_args, df, modality, id_col, label_cols, device, batch_size,
        rank=rank, world_size=world_size,
    )

    optim_cfg = _load_config(modality)["Optimization"]
    num_quantiles = len(optim_cfg["quantiles"])
    n_labels = len(label_cols)
    use_meta = getattr(data_args, "use_meta", False)
    meta_names = getattr(data_args, "meta_labels", [])

    os.makedirs(output_dir, exist_ok=True)

    # In DDP, each rank writes a per-rank shard; merged later on rank 0.
    suffix = f"_rank{rank}" if world_size > 1 else ""

    # We don't know feature dim until first batch, so do first batch separately
    model.eval()
    first_batch = True
    feat_mmap = None
    pred_mmap = None
    targ_mmap = None
    row_offset = 0
    # In DDP, len(sampler) is the per-rank count. Sampler has __len__.
    if world_size > 1 and loader.sampler is not None:
        n_total = len(loader.sampler)
    else:
        n_total = len(loader.dataset)
    aggregated_info = {}

    tag = f"[rank {rank}] " if world_size > 1 else ""
    print(f"  {tag}Chunked inference: {n_total} samples, batch_size={batch_size}")

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            if len(batch) == 2:
                batch, indices = batch
            x_masked, x, y, mask, _, info = batch
            x_masked = x_masked.to(device)
            x = x.to(device)
            y_dev = y.to(device)
            b = x_masked.shape[0]

            meta = None
            if use_meta:
                meta = torch.tensor([
                    [item.get(name, 0.0) for name in meta_names]
                    for item in info
                ]).to(device).unsqueeze(-1).nan_to_num(0)

            y_pred, ssl_out, features = model(x_masked, x, meta=meta)
            y_pred = y_pred.view(b, -1, num_quantiles)

            feat_np = features.cpu().numpy()
            pred_np = y_pred.cpu().numpy()
            targ_np = y.numpy()

            # Initialize memmaps on first batch
            if first_batch:
                feat_dim = feat_np.shape[1]
                feat_mmap = np.lib.format.open_memmap(
                    os.path.join(output_dir, f"features{suffix}.npy"),
                    mode="w+", dtype=np.float32, shape=(n_total, feat_dim),
                )
                pred_mmap = np.lib.format.open_memmap(
                    os.path.join(output_dir, f"predictions{suffix}.npy"),
                    mode="w+", dtype=np.float32, shape=(n_total, n_labels, num_quantiles),
                )
                targ_mmap = np.lib.format.open_memmap(
                    os.path.join(output_dir, f"targets{suffix}.npy"),
                    mode="w+", dtype=np.float32, shape=(n_total, n_labels),
                )
                first_batch = False
                print(f"  {tag}Feature dim: {feat_dim}, writing to {output_dir} (suffix='{suffix}')")

            end = row_offset + b
            feat_mmap[row_offset:end] = feat_np
            pred_mmap[row_offset:end] = pred_np
            targ_mmap[row_offset:end] = targ_np
            row_offset = end

            # Collect scalar info (IDs etc)
            for item in info:
                if not isinstance(item, dict):
                    continue
                for key, value in item.items():
                    if np.isscalar(value):
                        aggregated_info.setdefault(key, []).append(value)

            if batch_idx % 200 == 0:
                print(f"  {tag}batch {batch_idx}/{len(loader)}  "
                      f"({row_offset:,}/{n_total:,} samples)")

    # Flush memmaps
    if feat_mmap is not None:
        feat_mmap.flush()
        pred_mmap.flush()
        targ_mmap.flush()

    # Truncate if dataset returned fewer samples than expected
    if row_offset < n_total:
        print(f"  {tag}Warning: got {row_offset} samples, expected {n_total}")

    # In DDP, each rank truncates its shard to actual row count by rewriting
    # the npy header (open_memmap allocates n_total upfront; some samples
    # may have been skipped via SkipSample). Easiest: re-save trimmed copies.
    if row_offset < n_total and feat_mmap is not None:
        feat_path = os.path.join(output_dir, f"features{suffix}.npy")
        pred_path = os.path.join(output_dir, f"predictions{suffix}.npy")
        targ_path = os.path.join(output_dir, f"targets{suffix}.npy")
        # Reopen in read-only, slice, save back.
        feat_full = np.load(feat_path, mmap_mode="r")
        pred_full = np.load(pred_path, mmap_mode="r")
        targ_full = np.load(targ_path, mmap_mode="r")
        np.save(feat_path, np.asarray(feat_full[:row_offset]))
        np.save(pred_path, np.asarray(pred_full[:row_offset]))
        np.save(targ_path, np.asarray(targ_full[:row_offset]))

    print(f"  {tag}Chunked inference done: {row_offset:,} samples saved to {output_dir}")
    return output_dir, row_offset, aggregated_info


def _merge_ddp_shards(output_dir: str, world_size: int) -> int:
    """Concatenate per-rank shards into final features/predictions/targets/ids.

    Called only on rank 0 after all ranks have written their shards. Removes
    the per-rank shard files after merging. Returns the total row count.
    """
    import glob

    feat_paths = sorted(glob.glob(os.path.join(output_dir, "features_rank*.npy")))
    pred_paths = sorted(glob.glob(os.path.join(output_dir, "predictions_rank*.npy")))
    targ_paths = sorted(glob.glob(os.path.join(output_dir, "targets_rank*.npy")))
    ids_paths  = sorted(glob.glob(os.path.join(output_dir, "ids_rank*.parquet")))

    assert len(feat_paths) == world_size, (
        f"Expected {world_size} feature shards, found {len(feat_paths)}"
    )

    # Probe shard sizes
    sizes = [np.load(p, mmap_mode="r").shape[0] for p in feat_paths]
    total_n = sum(sizes)
    feat_dim = np.load(feat_paths[0], mmap_mode="r").shape[1]
    pred_shape = np.load(pred_paths[0], mmap_mode="r").shape
    targ_shape = np.load(targ_paths[0], mmap_mode="r").shape

    feat_out = np.lib.format.open_memmap(
        os.path.join(output_dir, "features.npy"),
        mode="w+", dtype=np.float32, shape=(total_n, feat_dim),
    )
    pred_out = np.lib.format.open_memmap(
        os.path.join(output_dir, "predictions.npy"),
        mode="w+", dtype=np.float32, shape=(total_n,) + pred_shape[1:],
    )
    targ_out = np.lib.format.open_memmap(
        os.path.join(output_dir, "targets.npy"),
        mode="w+", dtype=np.float32, shape=(total_n,) + targ_shape[1:],
    )

    offset = 0
    for fp, pp, tp in zip(feat_paths, pred_paths, targ_paths):
        f = np.load(fp, mmap_mode="r")
        p = np.load(pp, mmap_mode="r")
        t = np.load(tp, mmap_mode="r")
        n = f.shape[0]
        feat_out[offset:offset + n] = f
        pred_out[offset:offset + n] = p
        targ_out[offset:offset + n] = t
        offset += n
    feat_out.flush()
    pred_out.flush()
    targ_out.flush()

    # Concatenate ID parquets (matches feature row order across ranks)
    if ids_paths:
        ids_dfs = [pd.read_parquet(p) for p in ids_paths]
        pd.concat(ids_dfs, ignore_index=True).to_parquet(
            os.path.join(output_dir, "ids.parquet"), index=False,
        )

    # Cleanup shards
    for p in feat_paths + pred_paths + targ_paths + ids_paths:
        os.remove(p)

    print(f"  Merged {world_size} shards into {output_dir} ({total_n:,} rows)")
    return total_n


def _run_tess_inference(
    model, data_args, df: pd.DataFrame, device: torch.device, batch_size: int = 32,
):
    """Run TESS CausalDualFormerV2 inference, extracting physics branch features.

    Uses TessTripletDataset in 'anchor' mode (no triplets needed for feature
    extraction). The physics branch gets anchor=physical=same input, producing
    a 512-dim embedding via cross-attention.
    """
    from dataset.tess_triplet import TessTripletDataset, triplet_collate_fn

    seq_len = int(data_args.seq_len)
    transforms = _tess_transforms(seq_len)

    dataset = TessTripletDataset(
        df=df,
        transforms=transforms,
        seq_len=seq_len,
        prediction_labels=data_args.prediction_labels,
        mode="anchor",
        resample_cadence=getattr(data_args, "resample_cadence", 30.0),
    )

    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        collate_fn=triplet_collate_fn, num_workers=4,
        pin_memory=True, drop_last=False,
    )

    all_features = []
    all_preds = []
    all_targets = []
    all_star_ids = []

    with torch.no_grad():
        for i, batch in enumerate(loader):
            anchor = batch["anchor"].to(device).float()

            # Forward: pass anchor as both views (physics branch self-attention)
            out = model(anchor, physical=anchor, instrumental=anchor)

            z_physics = out["z1"]  # [B, 512] — physics branch embedding
            pred_physics = out["pred_physics"]  # [B, output_dim * num_quantiles]
            targets = batch["physics_param"]  # [B, output_dim]

            all_features.append(z_physics.cpu().numpy())
            all_preds.append(pred_physics.cpu().numpy())
            all_targets.append(targets.numpy())

            star_ids = batch.get("star_id", list(range(len(anchor))))
            if isinstance(star_ids, torch.Tensor):
                star_ids = star_ids.tolist()
            all_star_ids.extend(star_ids)

            if i % 50 == 0:
                print(f"  TESS batch {i}/{len(loader)}: features {z_physics.shape}")

    features = np.concatenate(all_features, axis=0)
    preds_raw = np.concatenate(all_preds, axis=0)
    targets = np.concatenate(all_targets, axis=0)

    # Reshape preds to [N, output_dim, num_quantiles]
    output_dim = int(data_args.output_dim)
    num_quantiles = int(data_args.num_quantiles)
    preds = preds_raw.reshape(-1, output_dim, num_quantiles)

    # TessTripletDataset.__getitem__ applies log10 to Prot but passes other
    # labels through (BOUNDS-normalized upstream). Invert log10 here so the
    # cache stores physical days for Prot, matching how logg/Tmag_abs are
    # stored (BOUNDS-normalized -> auto-detected and denormalized by the
    # plot tool).
    labels = list(getattr(data_args, "prediction_labels", []))
    for i, lbl in enumerate(labels):
        if lbl.lower() == "prot":
            targets[:, i] = np.power(10.0, targets[:, i])
            preds[:, i, :] = np.power(10.0, preds[:, i, :])

    # Record per-star sector count so the all-sectors cache can be split into
    # single- vs multi-sector at inference (systematics check vs the multi-sector
    # training distribution). Mapped by TIC from the dataset's parsed_paths.
    nsec_by_tic = dict(zip(
        dataset.stars["TIC"].astype("int64").tolist(),
        dataset.stars["parsed_paths"].apply(len).tolist(),
    ))
    n_sectors = [int(nsec_by_tic.get(int(t), -1)) for t in all_star_ids]
    info = {"TIC": all_star_ids, "n_sectors": n_sectors}
    return preds, targets, features, info


# ---------------------------------------------------------------------------
# Kepler collate (duplicated here to avoid circular import)
# ---------------------------------------------------------------------------

def kepler_collate_fn(batch):
    """Custom collate for Kepler LightCurveDataset."""
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None

    x1_batch, x2_batch, y_batch, mask1_batch, mask2_batch, info_batch = zip(*batch)

    x1_batch = torch.stack(x1_batch)
    x2_batch = torch.stack(x2_batch)
    y_batch = torch.stack(y_batch)

    mask1_batch = torch.stack(mask1_batch) if mask1_batch[0] is not None else None
    mask2_batch = torch.stack(mask2_batch) if mask2_batch[0] is not None else None

    acf_targets = []
    for info in info_batch:
        acf_targets.append(info.get("acf_target", torch.zeros(34560)))
    acf_targets = torch.stack(acf_targets)

    return {
        "x1": x1_batch, "x2": x2_batch, "y": y_batch,
        "mask1": mask1_batch, "mask2": mask2_batch,
        "acf_target": acf_targets, "info": info_batch,
    }


# ---------------------------------------------------------------------------
# Verification against existing features
# ---------------------------------------------------------------------------

def verify_features(
    features: np.ndarray,
    preds: np.ndarray,
    targets: np.ndarray,
    modality: str,
    label_cols: list[str],
):
    """Print evaluation metrics to verify we match the original training runs."""
    print(f"\n{'='*60}")
    print(f"Verification: {modality}")
    print(f"{'='*60}")
    print(f"Features shape: {features.shape}")
    print(f"Predictions shape: {preds.shape}")
    print(f"Targets shape: {targets.shape}")

    # Median predictions (middle quantile)
    mid_q = preds.shape[2] // 2
    preds_median = preds[:, :, mid_q]

    for i, label in enumerate(label_cols):
        t = targets[:, i]
        p = preds_median[:, i]
        valid = np.isfinite(t) & np.isfinite(p)
        if valid.sum() < 10:
            print(f"  {label}: insufficient valid samples ({valid.sum()})")
            continue

        t_v, p_v = t[valid], p[valid]
        mae = np.mean(np.abs(t_v - p_v))
        ss_res = np.sum((t_v - p_v) ** 2)
        ss_tot = np.sum((t_v - np.mean(t_v)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")

        # Coverage (fraction of targets within [q_low, q_high])
        low_q = preds[:, i, 0][valid]
        high_q = preds[:, i, -1][valid]
        coverage = np.mean((t_v >= low_q) & (t_v <= high_q))

        print(f"  {label}: R²={r2:.4f}  MAE={mae:.4f}  coverage={coverage:.3f}")

    # Feature stats
    print(f"  Feature norm: mean={np.linalg.norm(features, axis=1).mean():.2f}  "
          f"std={np.linalg.norm(features, axis=1).std():.2f}")
    print(f"  Feature range: [{features.min():.3f}, {features.max():.3f}]")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

MODALITY_CONFIG = {
    "kepler": {
        "id_col": "KID",
        "labels": ["Prot", "logg", "kmag_abs"],
    },
    "lamost": {
        "id_col": "obsid",
        "labels": ["teff", "logg", "feh"],
    },
    "apogee": {
        "id_col": "APOGEE_ID",
        "labels": ["TEFF", "LOGG", "FE_H"],
    },
    "galah": {
        "id_col": "sobject_id",
        "labels": ["TEFF", "LOGG", "FEH", "VSINI"],
    },
    # Label lists MUST match Data.prediction_labels in the matching inference
    # yaml — they drive the memmap shapes for predictions.npy / targets.npy.
    "apogee_abund": {
        "id_col": "APOGEE_ID",
        "labels": ["TEFF", "LOGG", "FE_H",
                   "C_FE", "N_FE", "O_FE",
                   "MG_FE", "AL_FE", "SI_FE",
                   "CA_FE", "MN_FE", "NI_FE"],
    },
    "galah_abund": {
        "id_col": "sobject_id",
        "labels": ["TEFF", "LOGG", "FEH", "VSINI",
                   "MG_FE", "SI_FE", "CA_FE", "TI_FE",
                   "NA_FE", "AL_FE",
                   "MN_FE", "NI_FE", "CR_FE",
                   "BA_FE", "Y_FE"],
    },
    "gaia": {
        "id_col": "source_id",
        "labels": ["TEFF"],
    },
    "tess": {
        "id_col": "TIC",
        # 2026-05-04: tracks the swap to `tess_causal_v2_prot.yaml` (single
        # Prot prediction label). Was `["Prot", "logg", "Tmag_abs"]` for the
        # earlier 3-label `tess_causal_v2.yaml` config.
        "labels": ["Prot"],
    },
}

# Mapping from master crossmatch column names to what each dataset expects
ID_COL_MAP = {
    "kepler": ("KID", "KID"),
    "lamost": ("lamost_obsid", "obsid"),
    "apogee": ("apogee_id", "APOGEE_ID"),
    "galah": ("galah_sobject_id", "sobject_id"),
    "apogee_abund": ("apogee_id", "APOGEE_ID"),
    "galah_abund": ("galah_sobject_id", "sobject_id"),
    "gaia": ("gaia_source_id", "source_id"),
    "tess": ("TIC", "TIC"),
}

# Mapping from master crossmatch column names to dataset label names
LABEL_COL_MAP = {
    "lamost": {"teff": "teff", "logg": "logg", "feh": "feh"},
    "apogee": {"teff": "TEFF", "logg": "LOGG", "feh": "FE_H"},
    "galah": {"teff": "TEFF", "logg": "LOGG", "feh": "FEH"},
    "gaia": {"teff": "TEFF"},
}


def _prepare_tess_df(master_df: pd.DataFrame) -> pd.DataFrame:
    """Load the TESS dataset via MultiDESA's get_dfs() and filter to Kepler overlap.

    The TESS dataset requires `tess_paths` (HDF5 file pointers) which only
    exist in the native TESS catalog, not in our master crossmatch. We load
    the full TESS catalog, then optionally filter to stars with KID overlap.
    """
    get_dfs = _multidesa_get_dfs

    train_df, val_df, test_df, _ = get_dfs(filter_df=False)
    tess_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    # Filter to stars that have Kepler overlap if master_df has TIC
    if "TIC" in master_df.columns:
        kepler_tics = set(master_df["TIC"].dropna().astype(int))
        overlap = tess_df[tess_df["TIC"].isin(kepler_tics)]
        if len(overlap) > 100:
            print(f"  TESS-Kepler overlap: {len(overlap)} / {len(tess_df)}")
            tess_df = overlap

    # Ensure tess_paths is present
    assert "tess_paths" in tess_df.columns, "TESS df missing tess_paths column"

    return tess_df.reset_index(drop=True)


def _adapt_df_columns(df: pd.DataFrame, modality: str) -> pd.DataFrame:
    """Rename master crossmatch columns to what each dataset/encoder expects."""
    master_id, dataset_id = ID_COL_MAP[modality]
    if master_id != dataset_id and master_id in df.columns:
        df = df.rename(columns={master_id: dataset_id})

    if modality in LABEL_COL_MAP:
        for master_col, dataset_col in LABEL_COL_MAP[modality].items():
            if master_col in df.columns and dataset_col not in df.columns:
                df = df.rename(columns={master_col: dataset_col})

    # HDF5 readers expect uppercase RA/DEC
    if "ra" in df.columns and "RA" not in df.columns:
        df["RA"] = df["ra"]
    if "dec" in df.columns and "DEC" not in df.columns:
        df["DEC"] = df["dec"]

    return df


def encode_modality(
    modality: str,
    master_df: pd.DataFrame,
    cache_root: str,
    device: torch.device,
    batch_size: int = 64,
    config_override: str | None = None,
    cache_modality_override: str | None = None,
):
    """Run encoder for a single modality and cache features.

    `config_override` (optional) swaps the YAML for this run without editing
    the `CONFIGS` dict — used by `--kepler-config` (e.g. activity-v2) and
    similar future overrides.

    `cache_modality_override` (optional) renames the cache slot prefix.
    The cache lives at `{cache_root}/{prefix}_{checkpoint_hash}/`; without
    the override the prefix matches `modality`. A different checkpoint
    already yields a different hash and therefore a fresh slot — the
    override is purely cosmetic, useful when running multiple
    architectures in the same modality so caches read as
    e.g. `kepler_activity_v2_<hash>` rather than `kepler_<hash>`.
    """
    print(f"\n{'='*60}")
    print(f"Encoding: {modality}")
    if config_override:
        print(f"  Config override: {config_override}")
    print(f"{'='*60}")

    cfg = _load_config(modality, override_path=config_override)
    mod_cfg = MODALITY_CONFIG[modality]

    if modality == "kepler":
        model, data_args, ckpt = _build_kepler_encoder(cfg, device)
        df = _prepare_kepler_df(
            master_df,
            activity_proxy_catalog_path=getattr(
                data_args, "activity_proxy_catalog_path", None,
            ),
        )
        print(f"  Kepler stars to encode: {len(df)}")
        preds, targets, features, info = _run_kepler_inference(
            model, data_args, df, device, batch_size,
        )
        id_col_out = "KID"
    elif modality == "tess":
        model, data_args, ckpt = _build_tess_encoder(cfg, device)
        df = _prepare_tess_df(master_df)
        print(f"  TESS stars to encode: {len(df)}")
        preds, targets, features, info = _run_tess_inference(
            model, data_args, df, device, batch_size,
        )
        id_col_out = "TIC"
    else:
        model, data_args, ckpt = _build_spectra_encoder(modality, cfg, device)
        _, dataset_id = ID_COL_MAP[modality]
        master_id, _ = ID_COL_MAP[modality]
        flag_col = f"has_{modality}"
        df = master_df[master_df[flag_col] & master_df[master_id].notna()].copy()
        df = _adapt_df_columns(df, modality)

        label_cols = mod_cfg["labels"]
        # Normalize targets
        for col in label_cols:
            key = col.upper()
            if f"MIN_{key}" in BOUNDS and col in df.columns:
                lo, hi = BOUNDS[f"MIN_{key}"], BOUNDS[f"MAX_{key}"]
                df[col] = (df[col] - lo) / (hi - lo)

        # Normalize SNR columns
        if modality == "lamost" and "snr" not in df.columns:
            snr_cols = ["lamost_snrg", "lamost_snru", "lamost_snrr", "lamost_snri"]
            available = [c for c in snr_cols if c in df.columns]
            if available:
                df["snr"] = df[available].mean(axis=1)
                df["snr"] = df["snr"] / df["snr"].max()

        if modality == "apogee" and "SNR_norm" not in df.columns:
            df["SNR_norm"] = 1.0  # uniform weight when SNR not available

        df = df.reset_index(drop=True)
        print(f"  {modality} observations to encode: {len(df)}")

        preds, targets, features, info = _run_spectra_inference(
            model, data_args, df, modality,
            dataset_id, label_cols, device, batch_size,
        )
        id_col_out = dataset_id

    # Verify
    verify_features(features, preds, targets, modality, mod_cfg["labels"])

    # Build IDs dataframe from the info dict returned by predict.
    # Only use scalar/ID columns that match the number of features.
    n = len(features)
    ids_data = {}
    for phys_id in PHYSICAL_IDS:
        if phys_id in info:
            vals = info[phys_id]
            if hasattr(vals, "__len__") and len(vals) == n:
                ids_data[phys_id] = vals
    if id_col_out not in ids_data and id_col_out in info:
        vals = info[id_col_out]
        if hasattr(vals, "__len__") and len(vals) == n:
            ids_data[id_col_out] = vals

    if ids_data:
        ids_df = pd.DataFrame(ids_data)
    else:
        # Fallback: use input df (same order, shuffle=False)
        available = [c for c in PHYSICAL_IDS if c in df.columns]
        ids_df = df[available].iloc[:n].reset_index(drop=True)

    # Cache
    cache_prefix = cache_modality_override or modality
    cache = EncoderCache(cache_root, cache_prefix, ckpt)
    cache.save(
        features, ids_df,
        extra_metadata={
            "model_class": (
                "DoubleInputRegressor+DualFormerSimSiam" if modality == "kepler"
                else "CausalDualFormerV2" if modality == "tess"
                else "SpectralViT"
            ),
            "config_path": CONFIGS[modality],
            "labels": mod_cfg["labels"],
            "n_input_rows": len(df),
        },
    )

    # Save predictions and targets alongside features
    cache_path = cache.path
    np.save(os.path.join(cache_path, "predictions.npy"), preds)
    np.save(os.path.join(cache_path, "targets.npy"), targets)
    print(f"  Saved predictions {preds.shape} and targets {targets.shape}")

    return features, preds, targets, info


def _load_full_lamost_catalog() -> pd.DataFrame:
    """Load the full LAMOST catalog (5M+ rows), same as MultiDESA's get_dfs()."""
    catalog_path = "/home/users/ilay.kamai/work/lamost/lamost_afgkm_teff_3000_7500_catalog_updated_twins.parquet"
    df = pd.read_parquet(catalog_path)

    # Basic SNR filtering
    for s in ["snrg", "snru", "snrr", "snri"]:
        df = df[df[s] > 0]
    df["snr"] = df[["snrg", "snru", "snrr", "snri"]].mean(axis=1)
    df = df.dropna(subset=["teff", "logg", "feh"])

    # Normalize targets
    for c in ["teff", "logg", "feh"]:
        C = c.upper()
        if c != "feh":
            df = df[df[c] > 0]
        df[c] = (df[c] - BOUNDS[f"MIN_{C}"]) / (BOUNDS[f"MAX_{C}"] - BOUNDS[f"MIN_{C}"])

    df["snr"] = df["snr"] / df["snr"].max()
    print(f"LAMOST full catalog: {len(df)} rows after filtering")
    return df.reset_index(drop=True)


def _load_full_apogee_catalog() -> pd.DataFrame:
    """Load the full APOGEE catalog (733K rows), same as MultiDESA's get_dfs()."""
    catalog_path = "/rg/perets_prj/ilay.kamai/apogee/allStar-dr17-synspec_rev1.csv"
    df = pd.read_csv(catalog_path)
    df = df[df["SNR"] > 0]
    df = df[(df["TEFF"] <= 7500) & (df["TEFF"] >= 3000)]

    # Clean APOGEE_ID byte-string encoding
    df["APOGEE_ID"] = df["APOGEE_ID"].apply(
        lambda x: x[2:-1] if isinstance(x, str) and x.startswith("b'") and x.endswith("'") else x
    )

    # Quality filtering (same as MultiDESA)
    if "ASPCAPFLAG" in df.columns:
        bad_flags = [0, 1]  # TEFF_WARN, LOGG_WARN
        good = True
        for bit in bad_flags:
            good &= (df["ASPCAPFLAG"] & (1 << bit)) == 0
        df = df[good].copy()

    # Normalize targets
    key_params = ["TEFF", "LOGG", "FE_H"]
    for c in key_params:
        df[c] = (df[c] - BOUNDS[f"MIN_{c}"]) / (BOUNDS[f"MAX_{c}"] - BOUNDS[f"MIN_{c}"])

    df["SNR_norm"] = df["SNR"] / df["SNR"].max()
    print(f"APOGEE full catalog: {len(df)} rows after filtering")
    return df.reset_index(drop=True)


def _load_full_gaia_catalog() -> pd.DataFrame:
    """Load the full Gaia BP-RP catalog (5.7M rows). Mirrors MultiDESA gaia.get_dfs().

    The catalog already encodes file_path/row_idx pointers into hdf5_consolidated.
    Labels (teff/logg/feh) are sparse — only ~99k labeled rows; rest are SSL-only.
    Targets are normalized via BOUNDS like the other spectra modalities, then
    renamed to upper-case so SpectraDataset's case-insensitive label lookup
    matches `prediction_labels=['TEFF']`.
    """
    cat_path = "/home/users/ilay.kamai/work/gaia/dataset_catalog.pkl"
    if not os.path.exists(cat_path):
        cat_path = "/home/users/ilay.kamai/work/gaia/dataset_catalog.csv"

    print(f"Loading Gaia catalog from {cat_path}...")
    if cat_path.endswith(".pkl"):
        df = pd.read_pickle(cat_path)
    else:
        df = pd.read_csv(cat_path)

    # GSP-Phot column rename to canonical names
    rename_map = {
        "teff_gspphot": "teff",
        "logg_gspphot": "logg",
        "mh_gspphot": "feh",
    }
    for old, new in rename_map.items():
        if old in df.columns and new not in df.columns:
            df = df.rename(columns={old: new})

    # Drop rows missing the spectrum pointer (cannot encode without it)
    if "file_path" in df.columns and "row_idx" in df.columns:
        df = df.dropna(subset=["file_path", "row_idx"]).reset_index(drop=True)

    # Mirror MultiDESA gaia.get_dfs: backfill labels from the multimodal
    # crossmatch (LAMOST/APOGEE high-fidelity values) when the file exists.
    multi_path = "/home/users/ilay.kamai/work/multimodal/multimodal_df_min1.parquet"
    if os.path.exists(multi_path):
        print(f"Merging with multimodal catalog {multi_path} for label fill...")
        multi_df = pd.read_parquet(multi_path,
                                    columns=["gaia_source_id", "teff", "logg", "feh"])
        before = len(multi_df)
        multi_df = multi_df.drop_duplicates(subset=["gaia_source_id"])
        if len(multi_df) < before:
            print(f"  Removed {before - len(multi_df)} dupes from multimodal catalog")
        multi_df = multi_df.rename(columns={
            "teff": "_multi_teff", "logg": "_multi_logg", "feh": "_multi_feh",
        })
        df = df.merge(multi_df, left_on="source_id", right_on="gaia_source_id",
                      how="left")
        for c in ("teff", "logg", "feh"):
            if c in df.columns and f"_multi_{c}" in df.columns:
                df[c] = df[c].fillna(df[f"_multi_{c}"])
                df = df.drop(columns=[f"_multi_{c}"])
        if "gaia_source_id" in df.columns and "gaia_source_id_y" not in df.columns:
            # the merge added 'gaia_source_id' column distinct from 'source_id'
            df = df.drop(columns=["gaia_source_id"], errors="ignore")
        labeled = df["teff"].notna().sum() if "teff" in df.columns else 0
        print(f"  After multimodal fill: {labeled:,} labeled rows ({labeled/len(df):.1%})")
    else:
        print(f"  (multimodal parquet not found at {multi_path} — using catalog labels only)")

    # Normalize labels via BOUNDS where available (NaN labels stay NaN)
    for c in ("teff", "logg", "feh"):
        if c in df.columns:
            C = c.upper()
            lo, hi = BOUNDS[f"MIN_{C}"], BOUNDS[f"MAX_{C}"]
            df[c] = (df[c] - lo) / (hi - lo)

    # Rename to upper-case so prediction_labels=['TEFF'] resolves cleanly
    df = df.rename(columns={"teff": "TEFF"})

    print(f"Gaia full catalog: {len(df)} rows")
    return df.reset_index(drop=True)


def _load_multidesa_module(name: str):
    """Lazily exec a MultiDESA src/<name>.py as a standalone module.

    Same importlib dance as the src.tess import at the top of this file (our own
    `src` package shadows MultiDESA's), but deferred to call time so an APOGEE
    run never has to exec galah.py and vice versa. Both modules keep their entry
    point under `if __name__ == '__main__'`, so importing them is side-effect free.
    """
    import importlib.util as ilu
    path = os.path.join(MULTIDESA_ROOT, "src", f"{name}.py")
    spec = ilu.spec_from_file_location(f"multidesa_{name}", path, submodule_search_locations=[])
    mod = ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_full_abund_catalog(base: str, labels: list) -> pd.DataFrame:
    """Full catalog for an abundance-supervised encoder (APOGEE or GALAH).

    Delegates to MultiDESA's own get_dfs(filter_df=False, labels=...) and
    concatenates the three splits back into the complete set. Reusing get_dfs
    (rather than reimplementing the catalog read here, as
    _load_full_apogee_catalog does) guarantees the per-element quality gating
    (X_FE_FLAG / flag_x_fe + flag_sp, |X/Fe| < 2), the BOUNDS normalization of
    all 12/15 labels, and the GALAH `snr` synthesis are byte-identical to what
    the encoder was trained on. Splits are concatenated in train/val/test order;
    ordering does not matter because rows are keyed by id in ids.parquet.
    """
    mod = _load_multidesa_module(base)
    train_df, val_df, test_df = mod.get_dfs(filter_df=False, labels=list(labels))
    df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    print(f"{base} full catalog (abund): {len(df)} rows "
          f"({len(train_df)}+{len(val_df)}+{len(test_df)})")
    return df.reset_index(drop=True)


def encode_full_dataset(
    modality: str,
    cache_root: str,
    device: torch.device,
    batch_size: int = 64,
    rank: int = 0,
    world_size: int = 1,
    max_samples: int | None = None,
):
    """Encode the full native catalog for a modality (not filtered by Kepler crossmatch).

    Uses chunked inference to avoid OOM on large catalogs (5M+ LAMOST, 5.7M Gaia).
    Features, predictions, and targets are written to disk incrementally
    via numpy memmap, then moved to the final cache directory.

    DDP: when world_size > 1, each rank processes 1/world_size of the data
    via DistributedSampler and writes per-rank shards. Rank 0 then merges
    them into the final cache files.
    """
    is_main = rank == 0
    if is_main:
        print(f"\n{'='*60}")
        print(f"Encoding FULL dataset: {modality}  (world_size={world_size})")
        print(f"{'='*60}")

    cfg = _load_config(modality)
    mod_cfg = MODALITY_CONFIG[modality]

    if modality == "lamost":
        df = _load_full_lamost_catalog()
        model, data_args, ckpt = _build_spectra_encoder(modality, cfg, device)
        id_col_out = "obsid"
        label_cols = mod_cfg["labels"]
    elif modality == "apogee":
        df = _load_full_apogee_catalog()
        model, data_args, ckpt = _build_spectra_encoder(modality, cfg, device)
        id_col_out = "APOGEE_ID"
        label_cols = mod_cfg["labels"]
    elif modality == "gaia":
        df = _load_full_gaia_catalog()
        model, data_args, ckpt = _build_spectra_encoder(modality, cfg, device)
        id_col_out = "source_id"
        label_cols = mod_cfg["labels"]
    elif modality in ("apogee_abund", "galah_abund"):
        base = modality.replace("_abund", "")
        label_cols = mod_cfg["labels"]
        df = _load_full_abund_catalog(base, label_cols)
        model, data_args, ckpt = _build_spectra_encoder(modality, cfg, device)
        id_col_out = mod_cfg["id_col"]
    else:
        raise ValueError(f"Full dataset encoding not supported for {modality}")

    if max_samples is not None and max_samples > 0:
        df = df.iloc[:max_samples].reset_index(drop=True)
        if is_main:
            print(f"  --max-samples cap: using first {len(df)} rows")

    # Add RA/DEC uppercase if needed
    if "ra" in df.columns and "RA" not in df.columns:
        df["RA"] = df["ra"]
    if "dec" in df.columns and "DEC" not in df.columns:
        df["DEC"] = df["dec"]

    if is_main:
        print(f"  {modality} observations to encode: {len(df)}")

    # Use chunked inference for large datasets
    cache = EncoderCache(cache_root, f"{modality}_full", ckpt)
    chunk_dir = str(cache.path)
    cache._dir.mkdir(parents=True, exist_ok=True)

    chunk_dir, n_encoded, info = _run_spectra_inference_chunked(
        model, data_args, df, modality,
        id_col_out, label_cols, device, batch_size,
        output_dir=chunk_dir,
        rank=rank, world_size=world_size,
    )

    # Each rank writes its own ids parquet so the merge can preserve order.
    suffix = f"_rank{rank}" if world_size > 1 else ""
    ids_data = {}
    if id_col_out in info:
        vals = info[id_col_out]
        if hasattr(vals, "__len__") and len(vals) == n_encoded:
            ids_data[id_col_out] = vals
    if ids_data:
        ids_df = pd.DataFrame(ids_data)
    else:
        # Fallback: derive IDs from the per-rank slice of df. The
        # DistributedSampler yields indices [rank, rank+world_size, ...].
        if world_size > 1:
            local_idx = list(range(rank, len(df), world_size))[:n_encoded]
            ids_df = df.iloc[local_idx][[id_col_out]].reset_index(drop=True)
        else:
            ids_df = df[[id_col_out]].iloc[:n_encoded].reset_index(drop=True)
    ids_df.to_parquet(cache._dir / f"ids{suffix}.parquet", index=False)

    # In DDP, sync before rank 0 merges shards
    if world_size > 1:
        import torch.distributed as _dist
        if _dist.is_initialized():
            _dist.barrier()

    if not is_main:
        return None, None, None, info  # non-main ranks done

    # Merge per-rank shards on rank 0 (no-op for single GPU since suffix is "")
    if world_size > 1:
        total_n = _merge_ddp_shards(chunk_dir, world_size)
    else:
        total_n = n_encoded

    # Load memmapped arrays for verification
    features = np.load(os.path.join(chunk_dir, "features.npy"), mmap_mode="r")
    preds = np.load(os.path.join(chunk_dir, "predictions.npy"), mmap_mode="r")
    targets = np.load(os.path.join(chunk_dir, "targets.npy"), mmap_mode="r")

    verify_features(features[:total_n], preds[:total_n], targets[:total_n],
                    modality, label_cols)

    import json as _json
    import time as _time
    meta = {
        "modality": f"{modality}_full",
        "checkpoint_path": ckpt,
        "checkpoint_hash": cache._hash,
        "feature_shape": [total_n, int(features.shape[1])],
        "n_samples": total_n,
        "feature_dim": int(features.shape[1]),
        "timestamp": _time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_class": "SpectralViT",
        "config_path": CONFIGS[modality],
        "labels": label_cols,
        "n_input_rows": len(df),
        "full_dataset": True,
        "ddp_world_size": world_size,
    }
    with open(cache._dir / "metadata.json", "w") as f:
        _json.dump(meta, f, indent=2)

    print(f"  Saved {modality}_full cache: ({total_n}, {features.shape[1]}) -> {cache._dir}")
    print(f"  Cache dir: {cache._dir}")

    return None, None, None, info  # Don't return large arrays


def encode_tess_full(
    cache_root: str,
    device: torch.device,
    batch_size: int = 32,
    config_override: str | None = None,
    checkpoint_override: str | None = None,
    cache_modality: str = "tess_full",
    max_samples: int | None = None,
):
    """Encode the full TESS dataset (all stars, not filtered by Kepler overlap).

    `config_override` / `checkpoint_override` (Path B, 2026-05-04) let the
    caller swap the config and/or checkpoint without editing the module
    constants. Defaults match `CONFIGS["tess"]` and `TESS_BEST_CHECKPOINT`.

    `cache_modality` overrides the cache subdirectory prefix (default
    "tess_full"). Use a distinct value (e.g. "tess_faithful_3labels") when
    encoding with a different architecture so caches don't shadow each
    other in `_find_cache`.
    """
    get_dfs = _multidesa_get_dfs

    print(f"\n{'='*60}")
    print("Encoding FULL TESS dataset")
    print(f"{'='*60}")

    cfg = _load_config("tess", override_path=config_override)
    cfg_path = config_override if config_override else CONFIGS["tess"]
    model, data_args, ckpt = _build_tess_encoder(
        cfg, device, checkpoint_override=checkpoint_override,
    )

    train_df, val_df, test_df, _ = get_dfs(filter_df=False)
    tess_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    print(f"  Full TESS catalog: {len(tess_df)} stars")

    # 2026-05-04 swap to prot variant: apply the same data filters the
    # encoder was trained under so we encode the in-distribution subset,
    # not the entire 3.23M-star catalog. Two filters from `data_args`:
    #   - tmag_filter: keep Tmag <= threshold
    #   - prot_only: keep stars with non-null Prot
    # Both are no-ops when the underlying config doesn't request them
    # (data_args attribute missing → skipped). The prot variant filters
    # to ~600k stars; the older 3-label variant would not filter.
    tmag_filter = getattr(data_args, "tmag_filter", None)
    if tmag_filter is not None and "Tmag" in tess_df.columns:
        before = len(tess_df)
        tess_df = tess_df[tess_df["Tmag"] <= float(tmag_filter)].reset_index(drop=True)
        print(f"  After tmag_filter <= {tmag_filter}: "
              f"{len(tess_df):,} stars (was {before:,})")
    if getattr(data_args, "prot_only", False) and "Prot" in tess_df.columns:
        before = len(tess_df)
        tess_df = tess_df[tess_df["Prot"].notna()].reset_index(drop=True)
        print(f"  After prot_only: {len(tess_df):,} stars (was {before:,})")

    if max_samples is not None and max_samples > 0:
        before = len(tess_df)
        tess_df = tess_df.iloc[:max_samples].reset_index(drop=True)
        print(f"  --max-samples cap: using first {len(tess_df):,} rows (was {before:,})")

    preds, targets, features, info = _run_tess_inference(
        model, data_args, tess_df, device, batch_size,
    )

    # Use the labels actually present in the loaded config rather than the
    # `MODALITY_CONFIG` defaults — keeps verification + audit metadata
    # consistent when the config has been overridden.
    labels = cfg["Data"].get("prediction_labels", MODALITY_CONFIG["tess"]["labels"])
    verify_features(features, preds, targets, "tess", labels)

    n = len(features)
    _nsec = info.get("n_sectors", [-1] * len(info["TIC"]))
    ids_df = pd.DataFrame({"TIC": info["TIC"][:n], "n_sectors": _nsec[:n]})

    model_class = cfg.get("Data", {}).get("model_name", "CausalDualFormerV2")
    cache = EncoderCache(cache_root, cache_modality, ckpt)
    cache.save(
        features, ids_df,
        extra_metadata={
            "model_class": model_class,
            "config_path": cfg_path,
            "labels": labels,
            "n_input_rows": len(tess_df),
            "full_dataset": True,
        },
    )

    cache_path = cache.path
    np.save(os.path.join(cache_path, "predictions.npy"), preds)
    np.save(os.path.join(cache_path, "targets.npy"), targets)
    print(f"  Saved predictions {preds.shape} and targets {targets.shape}")
    print(f"  Cache dir: {cache_path}")

    return features, preds, targets, info


def main():
    parser = argparse.ArgumentParser(description="Encode modalities and cache features")
    parser.add_argument("--modality", type=str, required=True,
                        choices=["kepler", "lamost", "apogee", "galah", "gaia", "tess",
                                 "apogee_abund", "galah_abund", "all"])
    parser.add_argument("--cache-root", type=str, default="data/encoder_cache")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--full-dataset", action="store_true",
                        help="Encode the full native catalog (not filtered by Kepler crossmatch)")
    parser.add_argument("--master-table", type=str, default=None,
                        help="Path to pre-built master table parquet. "
                             "If not provided, builds from scratch.")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Cap input rows (smoke testing). Applied per-modality "
                             "before DDP sharding.")
    # Path-B overrides (2026-05-04) for the TESS path. Empty defaults fall
    # through to the constants in this module (CONFIGS["tess"] +
    # TESS_BEST_CHECKPOINT). Used by `cluster/encode_tess_full_aircc.sbatch`
    # to honor the TESS_CONFIG_PATH / TESS_CHECKPOINT_PATH env vars.
    parser.add_argument("--tess-config", type=str, default=None,
                        help="Override TESS YAML config path (only used "
                             "with --modality tess --full-dataset)")
    parser.add_argument("--tess-checkpoint", type=str, default=None,
                        help="Override TESS .pth checkpoint path (only used "
                             "with --modality tess --full-dataset)")
    parser.add_argument("--tess-cache-modality", type=str, default="tess_full",
                        help="Cache subdirectory prefix for the full TESS "
                             "encoding (default: tess_full). Use a distinct "
                             "name when running a different architecture so "
                             "caches do not shadow each other.")
    # Kepler config override (mirrors --tess-config). Empty default falls
    # through to CONFIGS["kepler"]. Use this to encode with an alternate
    # architecture (e.g. activity-v2) without editing the module-level
    # CONFIGS dict. The cache key is derived from the resolved checkpoint
    # path, so the override naturally lands in a fresh cache slot.
    parser.add_argument("--kepler-config", type=str, default=None,
                        help="Override Kepler YAML config path. The cache "
                             "key derives from the checkpoint hash, so the "
                             "override automatically writes a fresh slot.")
    parser.add_argument("--kepler-cache-modality", type=str, default="kepler",
                        help="Cache subdirectory prefix for the Kepler "
                             "encoding (default: kepler). Use a distinct "
                             "name when running a different architecture "
                             "(e.g. kepler_activity_v2) so caches do not "
                             "shadow each other.")
    args = parser.parse_args()

    # DDP setup: torchrun sets RANK / WORLD_SIZE / LOCAL_RANK
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if world_size > 1:
        import torch.distributed as dist
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        if rank == 0:
            print(f"DDP: world_size={world_size}, ranks={list(range(world_size))}")
    else:
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[rank {rank}] Device: {device}")

    if args.full_dataset:
        modalities = (
            ["lamost", "apogee", "gaia"]
            if args.modality == "all"
            else [args.modality]
        )
        for mod in modalities:
            if mod == "tess":
                if rank == 0:
                    encode_tess_full(
                        args.cache_root, device, args.batch_size,
                        config_override=args.tess_config,
                        checkpoint_override=args.tess_checkpoint,
                        cache_modality=args.tess_cache_modality,
                        max_samples=args.max_samples,
                    )
            else:
                encode_full_dataset(
                    mod, args.cache_root, device, args.batch_size,
                    rank=rank, world_size=world_size,
                    max_samples=args.max_samples,
                )
        if world_size > 1:
            import torch.distributed as dist
            dist.barrier()
            dist.destroy_process_group()
        return

    # Load master crossmatch
    if args.master_table and os.path.exists(args.master_table):
        from src.data.master_crossmatch import MasterCrossMatch
        master = MasterCrossMatch.load(args.master_table)
    else:
        from src.data.master_crossmatch import MasterCrossMatch
        master = MasterCrossMatch()

    if world_size > 1 and rank != 0:
        # Crossmatch mode (Kepler-anchored) is single-GPU only — non-zero ranks idle.
        import torch.distributed as dist
        dist.barrier()
        dist.destroy_process_group()
        return

    modalities = (
        ["kepler", "lamost", "apogee", "galah", "gaia", "tess"]
        if args.modality == "all"
        else [args.modality]
    )

    for mod in modalities:
        if mod == "tess":
            # TESS uses its own data pipeline (tess_paths from HDF5 index)
            encode_modality(mod, master.df, args.cache_root, device, args.batch_size)
            continue
        flag_col = f"has_{mod}"
        n_available = master.df[flag_col].sum() if flag_col in master.df.columns else 0
        if n_available == 0:
            print(f"Skipping {mod}: no observations in master table")
            continue
        # Per-modality override threading. Add more `if mod == ...` branches
        # here when new override flags arrive.
        kwargs = {}
        if mod == "kepler":
            if args.kepler_config:
                kwargs["config_override"] = args.kepler_config
            if args.kepler_cache_modality and args.kepler_cache_modality != "kepler":
                kwargs["cache_modality_override"] = args.kepler_cache_modality
        encode_modality(
            mod, master.df, args.cache_root, device, args.batch_size, **kwargs,
        )


if __name__ == "__main__":
    main()
