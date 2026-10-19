"""
CausalFM approach for TESS: causal disentanglement of stellar vs instrumental effects.

Uses triplet contrastive learning (anchor + positive=same star diff sector +
negative=diff star same sector) with multiplicative reconstruction.
"""
from __future__ import annotations
import os, sys
print(f"[tess_causal] entered: pid={os.getpid()} rank={os.environ.get('RANK','?')} local_rank={os.environ.get('LOCAL_RANK','?')} host={os.uname().nodename}", flush=True)
import json
import signal
import time
print("[tess_causal] importing torch...", flush=True)
import torch
print(f"[tess_causal] torch {torch.__version__} cuda_available={torch.cuda.is_available()} device_count={torch.cuda.device_count()}", flush=True)
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import OneCycleLR
import numpy as np
import pandas as pd
import yaml
import datetime
import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT_DIR)
print("running from", ROOT_DIR)

from transforms.transforms import (
    Compose, SigmaClip, ACF, FFT, LombScargle, Normalize, ToTensor,
)
from dataset.tess_triplet import TessTripletDataset, triplet_collate_fn
from dataset.tess_kepler_pair import TessKeplerPairDataset
from dataset.kepler_quarter import KeplerQuarterDataset
from dataset.tess_stitch import TessStitchDataset
from dataset.tess_revisit import TessRevisitDataset
from nn.causal_models import CausalAutoencoderContrastive, CausalDualFormer, CausalDualFormerV2, CausalDualFormerFaithful, SingleBackboneModel, SingleBranchDualFormer, SingleBranchDualFormerFaithful, LatentCausalV2, LatentCausalV2Heavy, LatentCausalV2HeavyNoAttn, NoiseJepaModel, TraitJepaModel
from nn.club import CLUBGaussian, CLUBCategorical
from nn.train import Trainer
from util.utils import Container, set_seed, setup

# Reuse data-loading helpers from src/tess.py
from src.tess import get_dfs, compute_dataset_maxstd, read_df_cache


# ──────────────────────────────────────────────────────────────
# Trainer
# ──────────────────────────────────────────────────────────────
class TessCausalTrainer(Trainer):
    """Trainer for causal disentanglement models on TESS triplet data."""

    # Per-loss-term metric keys. We accumulate one running sum per key per
    # split (train/val); on_epoch_end() emits the epoch averages.
    _METRIC_KEYS = (
        'loss',                # full optimised objective
        'physics_loss',        # SSL: (lambda_cov*cov + duality)/2 for physics branch
        'instrument_loss',     # same for instrument branch
        'reconstruction_loss', # MSE on flux
        'duality_diff',        # (p_diff + i_diff)/2  (squared <p1,e1>-<e2,p2>)
        'duality_var',         # variance hinge
        'decorrelation_loss',  # lambda_decorrelation * mean Corr(z_phys, z_inst)^2
        'smoothness_loss',     # weak manifold reg: graph-Laplacian Dirichlet energy
        'smooth_raw',          # ... UNSCALED (the return is x world_size when gathering)
        'smooth_n_valid',      # graph nodes per batch (stars with >=1 ref label)
        'smooth_mean_nbr',     # effective neighbours -- 0 here means the term never fired
        'smooth_w1coord',      # share of edge weight from 1-shared-coordinate pairs
        'smooth_w3coord',      # ... and from full-coordinate pairs
        'z_std',               # mean per-dim std of the PROBED z -- the collapse alarm
        'reg_loss',            # supervised physics regression
        'cls_loss',            # supervised sector classification
    )

    def __init__(self, use_physics_supervised=True,
                 use_instrument_supervised=True,
                 lambda_recon=1.0,
                 lambda_reg=1.0,
                 lambda_mi=0.0,
                 lambda_llh=1.0,
                 mi_hidden=256,
                 mi_lr=1e-3,
                 num_sectors=100,
                 num_quantiles=1,
                 output_dim_physics=3,
                 # MERGE-DECISION: AIRCC cace9d6 default 1800 s; Athena/base 4*3600 (checkpoint cadence only)
                 ckpt_interval_seconds=1800,   # 30 min: dense resume points for spot preemption
                 train_autocast_dtype=torch.bfloat16,
                 val_autocast_dtype=torch.bfloat16,
                 **kwargs):
        super().__init__(**kwargs)
        self.use_physics_supervised = use_physics_supervised
        self.use_instrument_supervised = use_instrument_supervised
        self.lambda_recon = lambda_recon
        # ── Label-targeted CLUB factorization (default lambda_mi=0.0 = OFF =
        # byte-identical to prior behavior). When > 0, minimize I(z_phys ; sector)
        # and I(z_inst ; physics_param) with CLUB upper bounds — the stable,
        # bounded replacement for gradient-ascent wrong-label heads. The two
        # variational q-nets are TRAINER-OWNED (not model submodules), so they are
        # excluded from the main optimizer and trained by a separate q-optimizer
        # via a per-step MLE update on detached z (see _club_step). Built lazily on
        # the first train batch (z dim read from out['z1']). fp32 inside the
        # estimators (this model is bf16-fragile). Per-rank estimators (no DDP sync)
        # — acceptable for an MI critic; the encoder gradient it induces IS
        # DDP-averaged through the main loss.backward().
        self.lambda_mi = float(lambda_mi)
        self.lambda_llh = float(lambda_llh)
        self.mi_hidden = int(mi_hidden)
        self.mi_lr = float(mi_lr)
        self.num_sectors = int(num_sectors)
        self.club_sector = None   # CLUBCategorical(z_dim, num_sectors)  q(sector | z_phys)
        self.club_phys = None     # CLUBGaussian(z_dim, output_dim_physics)  q(phys | z_inst)
        self.club_optimizer = None
        self._last_mi = 0.0
        self._last_llh = 0.0
        # Weight on the supervised physics-regression term in the optimised
        # objective. Config-driven via Loss.lambda_reg; default 1.0 keeps the
        # original behaviour (reg_loss was added unweighted).
        self.lambda_reg = lambda_reg
        self.num_quantiles = num_quantiles
        self.output_dim_physics = output_dim_physics
        # Autocast dtypes; None = full fp32. Run 5304 trained AND validated in
        # fp32 (bf16 autocast was added in the 2026-05-14 util pass). This model
        # is bf16-fragile in the multiplicative decoder + sector head, so a
        # faithful resume of 5304 needs fp32 for both.
        self.train_autocast_dtype = train_autocast_dtype
        self.val_autocast_dtype = val_autocast_dtype

        # Time-based checkpoint cadence (default 4h; matches CLAUDE.md contract).
        self.ckpt_interval_seconds = float(ckpt_interval_seconds)
        self._last_time_ckpt = time.time()

        # Carried-forward val reg_loss for epochs where validation is skipped
        # (so best='reg_loss' early stopping has a value to compare against).
        self._prev_val_reg_loss = float('inf')
        self._prev_val_physics_loss = float('inf')  # contrastive (SSL) val loss

        # Per-term metric history (epoch-mean lists). Loaded from existing
        # metrics JSON on resume so curves stay continuous.
        self.metrics_history = {
            split: {k: [] for k in self._METRIC_KEYS}
            for split in ('train', 'val')
        }
        self.metrics_history['train']['r2'] = []  # list of per-label R² lists
        self.metrics_history['val']['r2'] = []
        self.metrics_history['epochs'] = []
        self._reset_metric_buffers()

    def _reset_metric_buffers(self):
        self._metric_buf = {
            split: {k: [] for k in self._METRIC_KEYS}
            for split in ('train', 'val')
        }
        self._metric_buf['train']['r2'] = []  # list of (r2_vec, batch_size)
        self._metric_buf['val']['r2'] = []
        # Clear the global-R² accumulator too, or a training run would sum every
        # validation epoch together. Harmless in --validate-only (one eval_epoch per
        # process) but wrong the moment global_r2() is read during training.
        self._global_r2_acc = None

    def _record_batch_metrics(self, split, out, reg_loss, cls_loss, r2_scaled, batch_size):
        """Buffer per-batch loss components for later epoch-mean aggregation."""
        if batch_size <= 0:
            return
        buf = self._metric_buf[split]
        buf['loss'].append(float(out['loss'].detach().item()))
        buf['physics_loss'].append(float(out.get('physics_loss', 0.0).item() if torch.is_tensor(out.get('physics_loss', 0.0)) else float(out.get('physics_loss', 0.0))))
        buf['instrument_loss'].append(float(out.get('instrument_loss', 0.0).item() if torch.is_tensor(out.get('instrument_loss', 0.0)) else float(out.get('instrument_loss', 0.0))))
        buf['reconstruction_loss'].append(float(out.get('reconstruction_loss', 0.0).item() if torch.is_tensor(out.get('reconstruction_loss', 0.0)) else float(out.get('reconstruction_loss', 0.0))))
        buf['duality_diff'].append(float(out.get('duality_diff', 0.0).item() if torch.is_tensor(out.get('duality_diff', 0.0)) else float(out.get('duality_diff', 0.0))))
        buf['duality_var'].append(float(out.get('duality_var', 0.0).item() if torch.is_tensor(out.get('duality_var', 0.0)) else float(out.get('duality_var', 0.0))))
        buf['decorrelation_loss'].append(float(out.get('decorrelation_loss', 0.0).item() if torch.is_tensor(out.get('decorrelation_loss', 0.0)) else float(out.get('decorrelation_loss', 0.0))))
        for _k in ('smoothness_loss', 'smooth_raw', 'smooth_n_valid',
                   'smooth_mean_nbr', 'smooth_w1coord', 'smooth_w3coord', 'z_std'):
            _v = out.get(_k, 0.0)
            buf[_k].append(float(_v.item()) if torch.is_tensor(_v) else float(_v))
        buf['reg_loss'].append(float(reg_loss.item()) if torch.is_tensor(reg_loss) else float(reg_loss))
        buf['cls_loss'].append(float(cls_loss.item()) if torch.is_tensor(cls_loss) else float(cls_loss))
        # r2_scaled is r2 * batch_size; recover unscaled
        if torch.is_tensor(r2_scaled):
            r2 = (r2_scaled / max(batch_size, 1)).detach().cpu().tolist()
            buf['r2'].append((r2, batch_size))

    def _accumulate_global_r2(self, out, physics_y):
        """Accumulate per-label sums for a DATASET-level R².

        _compute_loss returns a per-BATCH R² measured against that batch's OWN mean
        (its comment says "batch-level approximation"), and the epoch value is a
        batch-size-weighted mean of those. That estimator is badly biased whenever a
        label is sparse within a batch — ss_tot is taken over however many valid rows
        the batch happened to contain — and the bias depends on batch_size, so the
        numbers are NOT comparable across configs with different Data.batch_size.
        Measured on the real label distributions with one fixed simulated predictor:
        logg on the dwarf-pure test half reads −5.99 at bs=32 but −3.21 at bs=128
        (global truth −2.71); log_Prot on the giant-inclusive half reads 0.39 at
        bs=32 vs 0.75 at bs=128 (global truth 0.77). These accumulators give the
        unbiased global value; the per-batch r2 is left untouched.
        """
        if not self.use_physics_supervised or out.get('pred_physics') is None:
            return
        pred = out['pred_physics']
        B = pred.shape[0]
        pred_median = pred.view(B, self.output_dim_physics,
                                self.num_quantiles)[:, :, self.num_quantiles // 2]
        target = physics_y
        valid = ~torch.isnan(target)
        g = getattr(self, '_global_r2_acc', None)
        if g is None:
            g = {k: torch.zeros(self.output_dim_physics, dtype=torch.float64,
                                device=target.device)
                 for k in ('n', 'sum_t', 'sum_t2', 'ss_res')}
            self._global_r2_acc = g
        t = torch.where(valid, target, torch.zeros_like(target)).double()
        p = torch.where(valid, pred_median.detach().float(),
                        torch.zeros_like(pred_median).float()).double()
        v = valid.double()
        g['n'] += v.sum(0)
        g['sum_t'] += t.sum(0)
        g['sum_t2'] += (t * t).sum(0)
        g['ss_res'] += ((t - p) ** 2 * v).sum(0)

    def global_r2(self):
        """(r2_per_label, n_per_label) over the whole eval set, or None if unused."""
        g = getattr(self, '_global_r2_acc', None)
        if g is None:
            return None, None
        acc = {}
        for k, v in g.items():
            v = v.clone()
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(v, op=torch.distributed.ReduceOp.SUM)
            acc[k] = v
        n = acc['n']
        ss_tot = acc['sum_t2'] - (acc['sum_t'] ** 2) / n.clamp(min=1)
        r2 = 1.0 - acc['ss_res'] / ss_tot.clamp(min=1e-12)
        counts = [int(c) for c in n.tolist()]
        vals = [float(x) if c > 1 else None for x, c in zip(r2.tolist(), counts)]
        return vals, counts

    @staticmethod
    def _ddp_mean(value, device):
        """All-reduce mean across DDP ranks; no-op if DDP isn't initialised."""
        if torch.distributed.is_initialized():
            t = torch.tensor(float(value), device=device, dtype=torch.float64)
            torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.AVG)
            return float(t.item())
        return float(value)

    def _finalise_epoch_metrics(self, epoch):
        """Compute per-term epoch means (DDP-averaged) and append to history."""
        device = self.device if isinstance(self.device, torch.device) else torch.device(self.device) if isinstance(self.device, (str, int)) else torch.device('cpu')
        for split in ('train', 'val'):
            buf = self._metric_buf[split]
            for k in self._METRIC_KEYS:
                vals = buf[k]
                local_mean = float(np.mean(vals)) if vals else 0.0
                self.metrics_history[split][k].append(self._ddp_mean(local_mean, device))
            # R² weighted by batch size (NaN-safe for empty splits)
            r2_entries = buf['r2']
            if r2_entries:
                arr = np.array([v for v, _ in r2_entries], dtype=np.float64)  # [n_batches, n_labels]
                w = np.array([n for _, n in r2_entries], dtype=np.float64)
                wmean = (arr * w[:, None]).sum(0) / max(w.sum(), 1.0)
                # DDP mean per label
                wmean = [self._ddp_mean(v, device) for v in wmean.tolist()]
            else:
                wmean = [0.0] * self.output_dim_physics
            self.metrics_history[split]['r2'].append(wmean)
        self.metrics_history['epochs'].append(int(epoch))

    def _val_objective(self, best, val_loss, val_acc):
        """Add 'reg_loss' mode: select the best checkpoint / drive early stopping
        on the supervised regression loss alone, not the full SSL+recon+supervised
        objective. Reads the val batch buffer populated during eval_epoch — this
        runs before on_epoch_end clears the buffers."""
        if best == 'reg_loss':
            vals = self._metric_buf['val']['reg_loss']
            if vals:
                device = self.device if isinstance(self.device, torch.device) \
                    else torch.device('cpu') if self.device == 'cpu' \
                    else torch.device(self.device)
                self._prev_val_reg_loss = self._ddp_mean(float(np.mean(vals)), device)
            return self._prev_val_reg_loss
        if best == 'physics_loss':
            # Contrastive (NT-Xent) val loss for the physics branch — the SSL
            # objective. Lets a pure-contrastive run (e.g. lf0) checkpoint /
            # early-stop on the actual SSL loss instead of the total val loss
            # (which is contaminated by the sector-cls term and, at lf0, can
            # min early then diverge -> a weak saved checkpoint).
            vals = self._metric_buf['val']['physics_loss']
            if vals:
                device = self.device if isinstance(self.device, torch.device) \
                    else torch.device('cpu') if self.device == 'cpu' \
                    else torch.device(self.device)
                self._prev_val_physics_loss = self._ddp_mean(float(np.mean(vals)), device)
            return self._prev_val_physics_loss
        return super()._val_objective(best, val_loss, val_acc)

    def _is_main_proc(self):
        return (torch.distributed.is_initialized() and torch.distributed.get_rank() == 0) \
               or not torch.distributed.is_initialized()

    def _write_metrics_json(self):
        if not self._is_main_proc():
            return
        path = os.path.join(self.log_path, f'{self.exp_name}_metrics.json')
        tmp = path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(self.metrics_history, f, indent=2)
        os.replace(tmp, path)

    def load_metrics_history(self):
        """Restore per-term curves from metrics JSON if present (called on resume)."""
        path = os.path.join(self.log_path, f'{self.exp_name}_metrics.json')
        if os.path.exists(path):
            try:
                with open(path) as f:
                    self.metrics_history = json.load(f)
                # Backward-compat: a JSON written before a metric key existed
                # (e.g. 'decorrelation_loss') lacks that key; backfill it with
                # zeros to the current curve length so _finalise_epoch_metrics'
                # append() doesn't KeyError when resuming a pre-change run.
                for split in ('train', 'val'):
                    split_hist = self.metrics_history.setdefault(split, {})
                    n = len(split_hist.get('loss', []))
                    for k in self._METRIC_KEYS:
                        if k not in split_hist:
                            split_hist[k] = [0.0] * n
                print(f"[resume] Loaded metrics history with {len(self.metrics_history.get('epochs', []))} epochs")
            except Exception as e:
                print(f"[resume] Failed to load metrics history ({e}); starting fresh")

    def on_epoch_end(self, epoch):
        """Finalise per-term metrics, dump them, and time-based ckpt every 4h."""
        # Aggregate batch buffers into epoch means before they're cleared.
        try:
            self._finalise_epoch_metrics(epoch)
        finally:
            self._reset_metric_buffers()

        if self._is_main_proc():
            self._write_metrics_json()

            # Time-based full checkpoint (every ckpt_interval_seconds, default 4h).
            now = time.time()
            if now - self._last_time_ckpt >= self.ckpt_interval_seconds:
                p = _save_full_checkpoint(
                    self.model, self.optimizer, self.scheduler,
                    epoch, self.log_path, self.exp_name)
                self._last_time_ckpt = now
                print(f"  [4h-checkpoint] saved at epoch {epoch} → {p}")

    def _unpack_batch(self, batch, device):
        anchor = batch['anchor'].to(device)
        physical = batch['positive'].to(device) if 'positive' in batch else None
        instrumental = batch['negative'].to(device) if 'negative' in batch else None
        physics_y = batch['physics_param'].to(device)        # [B, num_labels]
        instrument_y = batch['anchor_instrument'].to(device)  # [B]
        return anchor, physical, instrumental, physics_y, instrument_y

    @staticmethod
    def _aug_views(batch, device):
        """Task 2: the brightness-degraded physics-branch views, if the dataset
        produced them. Absent -> baseline behaviour, byte-identical."""
        keymap = {'anchor_phys': 'anchor_phys', 'positive_phys': 'physical_phys'}
        return {kw: batch[k].to(device).float()
                for k, kw in keymap.items() if k in batch}

    @staticmethod
    def _noise_views(batch, device):
        """NoiseJEPA nuisance partner (same-sector far Tmag-matched star), if
        the dataset produced it. Train AND eval — an input pairing."""
        if 'noise_partner' not in batch:
            return {}
        return {'noise_partner': batch['noise_partner'].to(device).float()}

    @staticmethod
    def _ref_views(batch, device):
        """Smoothness reference coordinates, if the dataset produced them.
        Train AND eval — the term is part of this arm's objective, so
        best-checkpoint selection must see it too."""
        if 'smooth_ref' not in batch:
            return {}
        return {'smooth_ref': batch['smooth_ref'].to(device).float()}

    @staticmethod
    def _witness_views(batch, device):
        """Witness templates for the instrument-branch views, if the dataset
        produced them. Passed at train AND eval — the witness is an INPUT of
        the instrument branch, not an augmentation. Absent -> baseline."""
        keymap = {'anchor_witness': 'anchor_witness',
                  'positive_witness': 'physical_witness',
                  'negative_witness': 'instrumental_witness'}
        return {kw: batch[k].to(device).float()
                for k, kw in keymap.items() if k in batch}

    def _maybe_build_club(self, z):
        """Lazily construct the CLUB q-nets + their optimizer once z's dim/device are known."""
        if self.club_sector is not None:
            return
        z_dim = z.shape[-1]
        dev = z.device
        self.club_sector = CLUBCategorical(z_dim, self.num_sectors, self.mi_hidden).to(dev)
        self.club_phys = CLUBGaussian(z_dim, self.output_dim_physics, self.mi_hidden).to(dev)
        from itertools import chain
        self.club_optimizer = torch.optim.Adam(
            chain(self.club_sector.parameters(), self.club_phys.parameters()), lr=self.mi_lr)
        print(f"  [CLUB] built q-nets: sector q(sector|z_phys) {z_dim}->{self.num_sectors}, "
              f"phys q(phys|z_inst) {z_dim}->{self.output_dim_physics} "
              f"(hidden={self.mi_hidden}, lr={self.mi_lr})")

    def _club_step(self, out, physics_y, instrument_y):
        """Train the CLUB variational q-nets by MLE on DETACHED z (own optimizer).

        Cheap: detaching z cuts the graph at the encoder, so this backward only
        touches the small q-net MLPs, never the ~100M encoder. Must run in train
        only (never eval)."""
        self._maybe_build_club(out['z1'])
        z1 = out['z1'].detach().float()   # z_phys
        z2 = out['z2'].detach().float()   # z_inst
        self.club_optimizer.zero_grad()
        llh = (self.club_sector.learning_loss(z1, instrument_y)      # -log q(sector | z_phys)
               + self.club_phys.learning_loss(z2, physics_y))        # -log q(phys | z_inst), NaN-masked
        (self.lambda_llh * llh).backward()
        self.club_optimizer.step()
        self._last_llh = float(llh.detach().item())

    def _compute_loss(self, out, anchor, physics_y, instrument_y):
        """Aggregate model SSL losses + optional supervised losses.

        Returns (total_loss, reg_loss, cls_loss, r2_per_label)
        where r2_per_label is a tensor of shape [output_dim_physics].
        """
        loss = out['loss']
        reg_loss = torch.tensor(0.0, device=loss.device)
        cls_loss = torch.tensor(0.0, device=loss.device)
        r2 = torch.zeros(self.output_dim_physics, device=loss.device)

        if self.use_physics_supervised and out.get('pred_physics') is not None:
            pred = out['pred_physics']  # [B, output_dim * num_quantiles]
            B = pred.shape[0]
            pred = pred.view(B, self.output_dim_physics, self.num_quantiles)
            pred_median = pred[:, :, self.num_quantiles // 2]  # [B, output_dim]
            target = physics_y  # [B, output_dim]

            valid = ~torch.isnan(target)
            if valid.any():
                target_safe = torch.where(valid, target, torch.zeros_like(target))
                reg_loss = ((pred_median - target_safe) ** 2 * valid.float()).sum() / valid.sum().clamp(min=1)
                loss = loss + self.lambda_reg * reg_loss
            elif not loss.requires_grad:
                # Pure-supervised batch (no SSL term) with ZERO labeled samples in
                # this minibatch (happens at partial label fractions, e.g. Prot-only
                # ~22%): `loss` is then a constant with no grad_fn so backward() would
                # raise, and skipping backward on only some DDP ranks would deadlock
                # the all-reduce. Add a grad-connected zero so every rank runs
                # backward with exactly zero gradient (no parameter update effect).
                loss = loss + 0.0 * pred_median.sum()

            # Per-label R² (batch-level approximation)
            for j in range(self.output_dim_physics):
                mask = valid[:, j]
                if mask.sum() > 1:
                    t = target[mask, j]
                    p = pred_median[mask, j].detach()
                    ss_res = ((t - p) ** 2).sum()
                    ss_tot = ((t - t.mean()) ** 2).sum()
                    r2[j] = 1.0 - ss_res / ss_tot.clamp(min=1e-8)

        if self.use_instrument_supervised and out.get('pred_instrument') is not None:
            cls_loss = F.cross_entropy(out['pred_instrument'].float(), instrument_y)
            loss = loss + cls_loss

        # ── Label-targeted CLUB MI penalty: push the ENCODER to minimize
        # I(z_phys ; sector) + I(z_inst ; physics) via the CLUB upper bounds. The
        # q-nets are trained separately (_club_step); here they act as frozen
        # critics (their grads from this term are never applied by the main
        # optimizer — they aren't in it). Skipped until lazily built (first train
        # batch) so validate-only and batch 0 stay clean. fp32 inside the estimators.
        if self.lambda_mi > 0 and self.club_sector is not None:
            mi = (self.club_sector.mi_est(out['z1'], instrument_y)
                  + self.club_phys.mi_est(out['z2'], physics_y))
            loss = loss + self.lambda_mi * mi
            self._last_mi = float(mi.detach().item())

        # Scale r2 by batch size so that Trainer's sum/total gives weighted mean R²
        B = physics_y.shape[0]
        return loss, reg_loss, cls_loss, r2 * B

    def train_batch(self, batch, batch_idx, device):
        anchor, physical, instrumental, physics_y, instrument_y = \
            self._unpack_batch(batch, device)

        # bf16 autocast over forward + loss — biggest B200 lever (gpu_utilization.md
        # §1). bf16 keeps fp32's dynamic range so no GradScaler; backward/clip/step
        # stay OUTSIDE the autocast region. None = full fp32 (faithful 5304 resume).
        import contextlib
        _ac = (torch.autocast('cuda', dtype=self.train_autocast_dtype)
               if self.train_autocast_dtype is not None
               else contextlib.nullcontext())
        with _ac:
            out = self.model(anchor.float(), physical.float() if physical is not None else None,
                             instrumental.float() if instrumental is not None else None,
                             **self._aug_views(batch, device),
                             **self._witness_views(batch, device),
                             **self._noise_views(batch, device),
                             **self._ref_views(batch, device))
            loss, reg_loss, cls_loss, r2 = self._compute_loss(out, anchor, physics_y, instrument_y)

        # NaN/Inf detection — skip batch instead of silently zeroing
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"  WARNING batch {batch_idx}: NaN/Inf loss detected! "
                  f"recon={out['reconstruction_loss'].item():.5f}  "
                  f"star_cl={out['physics_loss'].item():.5f}  "
                  f"inst_cl={out['instrument_loss'].item():.5f}  "
                  f"orth={out['orthogonal_loss'].item():.5f}")
            if self.scheduler is not None:
                self.scheduler.step()
            return torch.tensor(0.0, device=device), r2, anchor

        loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        if torch.isnan(grad_norm) or torch.isinf(grad_norm):
            print(f"  WARNING batch {batch_idx}: NaN/Inf gradients, skipping step")
            self.optimizer.zero_grad()
            if self.scheduler is not None:
                self.scheduler.step()
            return loss.detach(), r2, anchor

        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()

        # CLUB q-net MLE update (label-targeted factorization). No-op when
        # lambda_mi=0. Runs AFTER the main step: this batch's encoder used the
        # q from the previous step (1-step-stale, standard for CLUB); the detached
        # z makes this a cheap q-only backward. Skipped if the main step was
        # skipped for NaN above (early returns).
        if self.lambda_mi > 0:
            self._club_step(out, physics_y, instrument_y)

        self.train_aux_loss_1.append(out['reconstruction_loss'].item())
        self.train_aux_loss_2.append(out['physics_loss'].item())
        self._record_batch_metrics('train', out, reg_loss, cls_loss, r2, physics_y.shape[0])

        if batch_idx % 50 == 0:
            msg = (f"  batch {batch_idx}: loss={loss.item():.5f}  "
                   f"recon={out['reconstruction_loss'].item():.5f}  "
                   f"phys={out['physics_loss'].item():.5f}  "
                   f"inst={out['instrument_loss'].item():.5f}")
            if 'duality_diff' in out:
                msg += f"  diff={out['duality_diff'].item():.5f}  var={out['duality_var'].item():.5f}"
            else:
                msg += f"  orth={out['orthogonal_loss'].item():.5f}"
            m = self.model.module if hasattr(self.model, 'module') else self.model
            if getattr(m, 'smooth', None) and 'smoothness_loss' in out:
                msg += (f"  smooth={out.get('smooth_raw', out['smoothness_loss']).item():.5f}"
                        f"  nvalid={out['smooth_n_valid'].item():.0f}"
                        f"  nbr={out['smooth_mean_nbr'].item():.1f}"
                        f"  w1c={out['smooth_w1coord'].item():.2f}")
            if 'z_std' in out:
                msg += f"  zstd={out['z_std'].item():.3f}"
            msg += f"  reg={reg_loss.item():.5f}  cls={cls_loss.item():.5f}  R2={r2.tolist()}"
            if self.lambda_mi > 0:
                msg += f"  mi={self._last_mi:.5f}  llh={self._last_llh:.5f}"
            print(msg)

        return loss, r2, anchor

    def eval_batch(self, batch, batch_idx, device):
        import contextlib
        _ac = (torch.autocast('cuda', dtype=self.val_autocast_dtype)
               if self.val_autocast_dtype is not None
               else contextlib.nullcontext())
        with torch.no_grad(), _ac:
            anchor, physical, instrumental, physics_y, instrument_y = \
                self._unpack_batch(batch, device)
            out = self.model(anchor.float(),
                             physical.float() if physical is not None else None,
                             instrumental.float() if instrumental is not None else None,
                             **self._witness_views(batch, device),
                             **self._noise_views(batch, device),
                             **self._ref_views(batch, device))
            loss, reg_loss, cls_loss, r2 = self._compute_loss(out, anchor, physics_y, instrument_y)

        if not (torch.isnan(loss) or torch.isinf(loss)):
            self.val_aux_loss_1.append(out['reconstruction_loss'].item())
            self.val_aux_loss_2.append(out['physics_loss'].item())
            self._record_batch_metrics('val', out, reg_loss, cls_loss, r2, physics_y.shape[0])
            # Batch-size-independent companion to the per-batch r2 above.
            self._accumulate_global_r2(out, physics_y)
        else:
            loss = torch.tensor(0.0, device=device)

        return loss, r2, anchor


# ──────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────
def filter_tmag(df, tmag_max):
    """Keep only stars with Tmag < tmag_max."""
    if 'Tmag' not in df.columns:
        print("WARNING: 'Tmag' column not found, skipping filter")
        return df
    before = len(df)
    df = df[df['Tmag'] < tmag_max].copy()
    print(f"  Tmag < {tmag_max} filter: {before} -> {len(df)}")
    return df


# Reference coordinates the weak-manifold-regularization graph is built in.
# label -> (dataframe column, take log10 first)
_SMOOTH_REF_COLS = {
    'teff':     ('teff_gspphot', False),
    'logg':     ('logg_gspphot', False),
    'feh':      ('mh_gspphot',   False),
    'log_prot': ('Prot',         True),
}


def _build_smooth_ref_spec(train_df, smooth_cfg):
    """Fit the graph reference space on the TRAIN split and return the per-column
    transform the dataset applies verbatim to train AND val.

    Robust standardization (median, 1.4826 * MAD) rather than mean/std: Teff runs
    to 37,500 K on this population and a handful of hot stars would otherwise set
    the scale of the whole axis, squashing the cool dwarfs the graph is meant to
    resolve. The three axes must be commensurate because a pair's distance is the
    MEAN over the coordinates it shares (nn/smoothness.py).

    `Prot` here is already the reliable-period consensus column built by
    src/tess.py::get_dfs: >=2-of-4 catalogue agreement within 20%
    (consistency_merge_prot), then filled from chronoflow2025 cluster periods,
    then from TARS `adopted_period`. There is no separate "reliable" flag to
    apply -- that IS the column, and stars outside those three sources are NaN.

    Fails loudly rather than silently degrading: a reference axis that is empty,
    or a population where almost nothing carries a label, makes the term inert
    while the run still looks healthy. That failure mode has bitten this repo
    before (silent zero-fallbacks, the INC_FALLBACK export leak), so it aborts.
    """
    labels = list(smooth_cfg.get('ref_labels', ['teff', 'logg', 'log_prot']))
    spec = []
    finite_any = np.zeros(len(train_df), dtype=bool)
    for lbl in labels:
        if lbl not in _SMOOTH_REF_COLS:
            raise KeyError(f"Smooth.ref_labels: unknown label {lbl!r}; "
                           f"known: {sorted(_SMOOTH_REF_COLS)}")
        col, do_log = _SMOOTH_REF_COLS[lbl]
        if col not in train_df.columns:
            raise KeyError(f"Smooth.ref_labels wants {lbl!r} -> column {col!r}, "
                           f"which is not in the training df")
        v = pd.to_numeric(train_df[col], errors='coerce').to_numpy(dtype=float)
        if do_log:
            with np.errstate(divide='ignore', invalid='ignore'):
                v = np.where(v > 0, np.log10(v), np.nan)
        ok = np.isfinite(v)
        finite_any |= ok
        frac = float(ok.mean())
        if ok.sum() < 1000:
            raise ValueError(
                f"Smooth reference axis {lbl!r} (col {col!r}) has only "
                f"{int(ok.sum())} finite values in the training split - the axis "
                f"would be dead. Check Data.label_fraction: at label_fraction=0.0 "
                f"the semi-supervised sampler draws ONLY Prot-NaN stars, which "
                f"empties the log_prot axis entirely.")
        med = float(np.median(v[ok]))
        mad = float(np.median(np.abs(v[ok] - med))) * 1.4826
        if not mad > 0:
            raise ValueError(f"Smooth reference axis {lbl!r} has zero MAD "
                             f"(median={med}) - degenerate, refusing to divide")
        spec.append({'label': lbl, 'col': col, 'log10': do_log,
                     'center': med, 'scale': mad})
        print(f"[smooth] ref axis {lbl:9s} (col={col:14s}) finite {frac:6.2%}  "
              f"median={med:.4g}  MAD*1.4826={mad:.4g}", flush=True)

    frac_any = float(finite_any.mean())
    if frac_any < 0.10:
        raise ValueError(
            f"Only {frac_any:.2%} of training stars carry ANY of {labels} - the "
            f"smoothness graph would almost never have two nodes and the term "
            f"would be inert. Refusing to run a no-op experiment.")
    print(f"[smooth] {frac_any:.2%} of training stars carry >=1 reference "
          f"coordinate", flush=True)
    return spec


def _load_pair_dfs(path):
    """Load the TESS<->Kepler pairs parquet (built by
    scripts/build_tess_kepler_pairs.py) and split by its 'split' column.
    Returns (train_df, val_df, test_df, cls_dict) to mirror get_dfs()."""
    df = pd.read_parquet(path)
    parts = {s: df[df['split'] == s].reset_index(drop=True)
             for s in ('train', 'val', 'test')}
    print(f"[pair] loaded {len(df)} stars from {path} -> "
          f"train {len(parts['train'])} / val {len(parts['val'])} / test {len(parts['test'])}")
    return parts['train'], parts['val'], parts['test'], {}


def _load_quarter_dfs(path):
    """Load the Kepler-quarter dataset pkl (built by
    scripts/build_kepler_quarter_dataset.py) and split by its 'split' column.
    Instrument = Kepler quarter chunk; mirrors _load_pair_dfs. Returns
    (train_df, val_df, test_df, cls_dict) to mirror get_dfs()."""
    df = read_df_cache(path)
    parts = {s: df[df['split'] == s].reset_index(drop=True)
             for s in ('train', 'val', 'test')}
    print(f"[quarter] loaded {len(df)} stars from {path} -> "
          f"train {len(parts['train'])} / val {len(parts['val'])} / test {len(parts['test'])}")
    return parts['train'], parts['val'], parts['test'], {}


def print_dataset_stats(df, prediction_labels, split_name=""):
    """Print sample counts and label availability."""
    col_map = {'logg': 'logg_gspphot', 'teff': 'teff_gspphot', 'feh': 'mh_gspphot'}
    prefix = f"[{split_name}] " if split_name else ""
    print(f"{prefix}Total samples: {len(df)}")
    for lbl in (prediction_labels or []):
        col = col_map.get(lbl.lower(), lbl)
        if col in df.columns:
            n = df[col].notna().sum()
            print(f"{prefix}  {lbl} (col={col}): {n} valid ({n/len(df)*100:.1f}%)")


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
def _load_checkpoint(model, checkpoint_path, device):
    """Load checkpoint with DDP prefix handling. Returns resume_epoch."""
    import json as _json
    from collections import OrderedDict

    print(f"Loading checkpoint: {checkpoint_path}")
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Extract state dict
    if isinstance(state, dict) and 'model_state_dict' in state:
        sd = state['model_state_dict']
    else:
        sd = state

    # Strip DDP 'module.' prefix if present
    if any(k.startswith('module.') for k in sd):
        sd = OrderedDict((k.removeprefix('module.'), v) for k, v in sd.items())

    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"  Loaded: {len(sd)} keys, missing={len(missing)}, unexpected={len(unexpected)}")
    if missing:
        print(f"  First missing: {missing[:3]}")
    if unexpected:
        print(f"  First unexpected: {unexpected[:3]}")

    # Determine resume epoch: prefer checkpoint-stored epoch over JSON
    # Checkpoint stores the epoch number that completed, so resume from epoch+1
    resume_epoch = 0
    if isinstance(state, dict) and 'epoch' in state:
        resume_epoch = state['epoch'] + 1
        print(f"  Checkpoint saved at end of epoch {state['epoch']}, resuming from epoch {resume_epoch}")
    else:
        # Fallback to JSON epoch count
        results_path = checkpoint_path.replace('.pth', '.json')
        if os.path.exists(results_path):
            with open(results_path) as f:
                raw = f.read()
            try:
                prev_results = _json.loads(raw)
            except _json.JSONDecodeError:
                import re
                print("  WARNING: results JSON corrupted, attempting auto-repair...")
                fixed = re.sub(r'\n\s*,\s*\n', '\n', raw)
                fixed = re.sub(r',,+', ',', fixed)
                fixed = re.sub(r'(\d+)\.,', r'\1.0,', fixed)
                fixed = re.sub(r',(\s*[}\]])', r'\1', fixed)
                try:
                    prev_results = _json.loads(fixed)
                    with open(results_path, 'w') as f:
                        _json.dump(prev_results, f, indent=2)
                    print("  Auto-repaired and saved results JSON.")
                except _json.JSONDecodeError as e2:
                    print(f"  Could not repair results JSON ({e2}), starting from epoch 0.")
                    prev_results = {}
            resume_epoch = len(prev_results.get('epochs', []))
            print(f"  Resume epoch from JSON: {resume_epoch}")

    # Load optimizer/scheduler states if available
    opt_state = state.get('optimizer_state_dict') if isinstance(state, dict) else None
    sched_state = state.get('scheduler_state_dict') if isinstance(state, dict) else None
    return resume_epoch, opt_state, sched_state


def _save_full_checkpoint(model, optimizer, scheduler, epoch, log_dir, exp_name):
    """Save full training state for crash recovery (model + optimizer + scheduler + epoch)."""
    from collections import OrderedDict
    sd = model.state_dict()
    # Strip DDP prefix for portable checkpoint
    if any(k.startswith('module.') for k in sd):
        sd = OrderedDict((k.removeprefix('module.'), v) for k, v in sd.items())
    ckpt = {
        'model_state_dict': sd,
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
        'epoch': epoch,
    }
    path = os.path.join(log_dir, f'{exp_name}_last.pth')
    # Atomic write: torch.save to a temp file then os.replace, so a SIGTERM/preempt
    # that kills the save mid-write can never corrupt the good _last.pth (job 129776
    # SIGTERM'd mid torch.save -> truncated, unreadable zip). os.replace is atomic
    # on the same filesystem.
    tmp = f'{path}.tmp.{os.getpid()}'
    torch.save(ckpt, tmp)
    os.replace(tmp, path)
    return path


def plot_triplet_samples(dataset, log_dir, num_samples=10, prefix='sample'):
    """Plot anchor / positive / negative triplets across all input channels.

    For the causal_v2 / causal_faithful pipeline the 4 channels are
    (std_norm flux, median_centered flux, ACF, FFT). Channel 0 is the
    reconstruction target — if it's flat / zero, recon MSE will be ~0
    regardless of decoder output, which collapses the loss.
    """
    import matplotlib.pyplot as plt

    channel_names = ['std_norm flux (recon target)',
                     'median_centered flux',
                     'ACF',
                     'FFT/LS']
    os.makedirs(log_dir, exist_ok=True)

    summary = []
    n = min(num_samples, len(dataset))
    for i in range(n):
        s = dataset[i]
        anchor = s['anchor']
        if torch.is_tensor(anchor):
            anchor = anchor.cpu().numpy()
        anchor = np.asarray(anchor)
        if anchor.ndim == 1:
            anchor = anchor[None, :]

        views = [(anchor, 'Anchor')]
        for key, label in (('positive', 'Positive (same star, diff sector)'),
                           ('negative', 'Negative (diff star, same sector)')):
            if key in s and s[key] is not None:
                v = s[key]
                if torch.is_tensor(v):
                    v = v.cpu().numpy()
                v = np.asarray(v)
                if v.ndim == 1:
                    v = v[None, :]
                views.append((v, label))

        n_channels = anchor.shape[0]
        n_rows = len(views)

        meta = s.get('anchor_meta', {}) or {}
        tic = meta.get('tic', s.get('star_id', '?'))
        sector = meta.get('sector', 'N/A')
        physics_param = s.get('physics_param')
        if torch.is_tensor(physics_param):
            physics_param = physics_param.tolist()

        # Per-channel stats — looking for zero/flat ch0 (would zero out recon).
        ch_stats = {}
        for j in range(n_channels):
            a = anchor[j]
            ch_stats[f'ch{j}_{channel_names[j].split()[0] if j < len(channel_names) else "?"}'] = {
                'mean':       float(np.nanmean(a)),
                'std':        float(np.nanstd(a)),
                'min':        float(np.nanmin(a)),
                'max':        float(np.nanmax(a)),
                'frac_zero':  float(np.mean(a == 0)),
                'frac_nan':   float(np.mean(np.isnan(a))),
                'frac_const': float(np.mean(a == a[0])) if a.size else 0.0,
            }
        summary.append({
            'sample_idx': i,
            'tic': str(tic),
            'sector': str(sector),
            'physics_param': physics_param,
            'instrument_label': int(s['anchor_instrument'])
                                 if 'anchor_instrument' in s else None,
            'anchor_shape': list(anchor.shape),
            'channels': ch_stats,
        })

        fig, axes = plt.subplots(n_rows, n_channels,
                                 figsize=(4.5 * n_channels, 2.6 * n_rows),
                                 squeeze=False)
        for r, (sig, title) in enumerate(views):
            for c in range(n_channels):
                ax = axes[r, c]
                ax.plot(sig[c], lw=0.6)
                ch_label = channel_names[c] if c < len(channel_names) else f'ch{c}'
                ax.set_title(f"{title} | {ch_label}" if c == 0 else ch_label,
                             fontsize=8)
                ax.tick_params(labelsize=7)
                ax.grid(alpha=0.25, lw=0.3)
                if c == 0:
                    ax.set_facecolor('#fff7e6')
        fig.suptitle(
            f"TIC {tic} | sector {sector} | physics_param={physics_param}",
            fontsize=10,
        )
        plt.tight_layout()
        out = os.path.join(log_dir, f'{prefix}_{i:02d}.png')
        plt.savefig(out, dpi=110)
        plt.close(fig)
        print(f"  [{i:02d}] TIC={tic} sec={sector} param={physics_param} "
              f"ch0(mean,std,frac0)=({ch_stats[next(iter(ch_stats))]['mean']:+.3f},"
              f"{ch_stats[next(iter(ch_stats))]['std']:+.3f},"
              f"{ch_stats[next(iter(ch_stats))]['frac_zero']:.3f})")

    summary_path = os.path.join(log_dir, f'{prefix}_stats.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"[plot_triplet_samples] wrote {n} plots + stats → {log_dir}")
    return summary


def _sample_semisup_df(full_df, sample_size, label_fraction, seed=42):
    """Port of causalFM/src/causal_tess_semisup.py:sample_semisup_df.
    Draws ``label_fraction * sample_size`` Prot-labeled stars +
    ``(1-label_fraction) * sample_size`` unlabeled stars and shuffles them.
    Fixed dataset size, controlled labeled ratio.

    ``sample_size=None`` means FULL data: use ALL labeled stars and add unlabeled
    stars to honor ``label_fraction`` (capped by availability). For
    ``label_fraction=1.0`` this is simply all labeled stars — the "Faithful" recipe.
    """
    rng = np.random.RandomState(seed)
    labeled = full_df[full_df['Prot'].notna()]
    unlabeled = full_df[full_df['Prot'].isna()]
    if sample_size is None:
        if label_fraction <= 0:
            n_labeled, n_unlabeled = 0, len(unlabeled)
        else:
            # anchor on ALL labeled stars; add unlabeled to keep the labeled
            # fraction at label_fraction (== all labeled, 0 unlabeled at lf=1.0)
            n_labeled = len(labeled)
            n_unlabeled = int(round(n_labeled * (1.0 - label_fraction) / label_fraction))
    else:
        n_labeled = int(sample_size * label_fraction)
        n_unlabeled = sample_size - n_labeled
    if n_labeled > len(labeled):
        print(f"[semisup] requested {n_labeled} labeled but only {len(labeled)} available — using all")
        n_labeled = len(labeled)
        n_unlabeled = sample_size - n_labeled
    if n_unlabeled > len(unlabeled):
        print(f"[semisup] requested {n_unlabeled} unlabeled but only {len(unlabeled)} available — using all")
        n_unlabeled = len(unlabeled)
    s_labeled = labeled.sample(n=n_labeled, random_state=rng)
    s_unlabeled = unlabeled.sample(n=n_unlabeled, random_state=rng) if n_unlabeled > 0 else unlabeled.iloc[0:0]
    combined = pd.concat([s_labeled, s_unlabeled])
    combined = combined.sample(frac=1.0, random_state=rng)
    print(f"[semisup] {n_labeled} labeled + {n_unlabeled} unlabeled = {len(combined)} total ({label_fraction:.0%} labeled)")
    return combined


def _mask_labels(df, mask_fraction, cols, seed=42):
    """Randomly NaN-out labels so that exactly ``mask_fraction`` of each column's
    available values survive. Applied to TRAIN only.

    This is deliberately NOT ``_sample_semisup_df``. That function RESAMPLES the star
    set (it partitions on ``Prot.notna()`` and redraws), so lowering its label_fraction
    silently swaps in a different stellar population — the labeled pool comes from
    rotation catalogues and is ~99.6% dwarfs, while the unlabeled pool is ~23% giants.
    Label count and population therefore move together and nothing is attributable.

    Masking holds the dataframe completely fixed — same stars, same dataset size, same
    SSL signal, same population — and varies ONLY how much supervised gradient exists.
    That makes label availability a clean single knob.

    Retained sets are NESTED across fractions (one fixed permutation per column, take the
    first k), so the 10% arm's labels are a strict subset of the 20% arm's, and are
    identical across models at the same seed. Positional indexing is used throughout
    because the TESS dataframes carry duplicate index values.
    """
    if mask_fraction is None or mask_fraction >= 1.0:
        return df
    if not 0.0 < mask_fraction < 1.0:
        raise ValueError(f"label_mask_fraction must be in (0,1]; got {mask_fraction}")
    rng = np.random.RandomState(seed)
    df = df.copy()
    for label in cols:
        # prediction_labels are aliases ('logg'), not df columns ('logg_gspphot').
        # Resolve through the dataset's own map so this cannot drift out of sync —
        # a silent miss here would leave the label fully supervised and quietly
        # invalidate the whole sweep, so an unresolvable label is a hard error.
        col = TessTripletDataset.COLUMN_MAP.get(label.lower(), label)
        if col not in df.columns:
            raise KeyError(
                f"label_mask_fraction: prediction_label '{label}' resolved to column "
                f"'{col}', which is not in train_df. Available: "
                f"{[c for c in df.columns if label.lower() in c.lower()]}")
        pos = np.flatnonzero(df[col].notna().to_numpy())
        if len(pos) == 0:
            print(f"[label-mask] '{label}' -> '{col}' has no labels — skipped")
            continue
        n_keep = int(round(len(pos) * mask_fraction))
        drop = pos[rng.permutation(len(pos))[n_keep:]]
        vals = df[col].to_numpy(dtype=float, copy=True)
        vals[drop] = np.nan
        df[col] = vals
        print(f"[label-mask] {label} -> {col}: {len(pos)} -> {n_keep} labels retained "
              f"({mask_fraction:.0%}, seed={seed})")
    return df


def _build_dataset_for_plotting(cfg):
    """Construct a TessTripletDataset with the same transforms used at training,
    without going through DDP setup. Used by the --plot-samples CLI mode."""
    data_args = Container(**cfg['Data'])

    _TESS_ROOT = os.environ.get('TESS_DATA_ROOT', '/home/ilay.kamai/work')
    _DEFAULT_ROOT = '/home/ilay.kamai/work'
    def _remap_root(p):
        return _TESS_ROOT + p[len(_DEFAULT_ROOT):] if isinstance(p, str) and p.startswith(_DEFAULT_ROOT) else p
    data_args.log_dir = _remap_root(data_args.log_dir)

    split_seed = int(getattr(data_args, 'split_seed', 1234))
    train_df, val_df, test_df, _ = get_dfs(filter_df=False, split_seed=split_seed)

    if getattr(data_args, 'prot_only', False):
        train_df = train_df[train_df['Prot'].notna()].copy()
    tmag_filter = getattr(data_args, 'tmag_filter', None)
    if tmag_filter is not None:
        train_df = filter_tmag(train_df, tmag_filter)

    seq_len = int(data_args.seq_len)
    tess_transforms = Compose([
        ACF(max_lag_day=None, max_len=seq_len, normalize=False),
        FFT(seq_len=seq_len, normalize=False),
        Normalize(['std', 'median_centered']),
        ToTensor(),
    ])
    ds = TessTripletDataset(
        train_df, seed=42,
        transforms=tess_transforms,
        seq_len=seq_len,
        sample_size=getattr(data_args, 'sample_size', None),
        prediction_labels=data_args.prediction_labels,
        mode=getattr(data_args, 'mode', 'triplet'),
        resample_cadence=getattr(data_args, 'resample_cadence', None),
    )
    return ds, data_args


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str,
                        default=os.path.join(ROOT_DIR, 'configs', 'tess_causal.yaml'))
    parser.add_argument('--plot-samples', action='store_true',
                        help='Plot triplet samples and exit (skips DDP setup).')
    parser.add_argument('--plot-samples-num', type=int, default=10)
    parser.add_argument('--plot-samples-out', type=str, default=None,
                        help='Output dir for sample plots (default: <log_dir>/dataset_samples).')
    parser.add_argument('--validate-only', action='store_true',
                        help='Load checkpoint, run ONE validation pass, print metrics, exit. '
                             'No training, writes nothing — for resume / cache safety checks.')
    parser.add_argument('--checkpoint-path', type=str, default=None,
                        help='Override Data.checkpoint_path (also forces load_checkpoint=True).')
    parser.add_argument('--precomputed-cache', type=str, default=None,
                        help='Override Data.precomputed_cache. Pass "none" to force on-the-fly.')
    parser.add_argument('--eval-split', choices=['val', 'test'], default='val',
                        help='Which half of the deterministic 50/50 val split to use as the '
                             'eval loader (sector mode). Training/early-stopping always uses the '
                             'val half; the test half is held out. Pass "test" with --validate-only '
                             'to score the held-out test half with the identical pipeline.')
    parser.add_argument('--eval-population', choices=['config', 'labeled', 'all'],
                        default='config',
                        help='Which stars the val/test sets are drawn from, independent of how the '
                             'model was trained. "config" (default) = whatever Data.label_fraction '
                             'implies, i.e. byte-identical to previous behavior. "labeled" = restrict '
                             'val/test to Prot-labeled stars (dwarf-pure, narrow logg spread). "all" = '
                             'keep the full population (giant-inclusive, ~10x the logg variance). '
                             'Needed to compare arms whose configs differ in label_fraction — R2 is '
                             'variance-normalized, so the two populations are NOT comparable.')
    parser.add_argument('--val-max-batches', type=int, default=0,
                        help='Cap validation batches (0 = full val set). Smoke-test knob.')
    parser.add_argument('--val-precision', choices=['bf16', 'fp32'], default='bf16',
                        help='Validation autocast precision. Run 5304 validated in fp32.')
    parser.add_argument('--num-workers', type=int, default=None,
                        help='Override Data.num_workers (e.g. for single-GPU validate-only).')
    parser.add_argument('--sigma-lower', type=float, default=None,
                        help='Override Data.sigma_lower (run 5304 used 3).')
    parser.add_argument('--sigma-upper', type=float, default=None,
                        help='Override Data.sigma_upper (run 5304 used 3).')
    parser.add_argument('--sigma-max-iters', type=int, default=None,
                        help='Override Data.sigma_max_iters (run 5304 used 5).')
    cli_args, _ = parser.parse_known_args()

    if cli_args.plot_samples:
        cfg = yaml.safe_load(open(cli_args.config, 'r'))
        ds, data_args = _build_dataset_for_plotting(cfg)
        out_dir = cli_args.plot_samples_out or os.path.join(
            data_args.log_dir, 'dataset_samples',
        )
        plot_triplet_samples(ds, out_dir, num_samples=cli_args.plot_samples_num)
        sys.exit(0)

    local_rank, world_size, gpus_per_node = setup()
    set_seed(42)

    # B200 throughput: set_seed() forces cudnn.deterministic=True / benchmark=False
    # (the worst-case path — see ~/gpu_utilization.md §2,§13). Override here:
    # statistically-reproducible (seeded) training does not need bit-exactness.
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision('high')

    args_dir = cli_args.config
    cfg = yaml.safe_load(open(args_dir, 'r'))
    data_args = Container(**cfg['Data'])
    opt_args = Container(**cfg['Optimization'])

    # CLI overrides (used by --validate-only resume/cache checks so the base
    # config stays pristine). checkpoint-path also forces load_checkpoint on.
    if cli_args.checkpoint_path:
        data_args.checkpoint_path = cli_args.checkpoint_path
        data_args.load_checkpoint = True
    if cli_args.precomputed_cache is not None:
        data_args.precomputed_cache = (
            None if cli_args.precomputed_cache.lower() == 'none'
            else cli_args.precomputed_cache)
    if cli_args.num_workers is not None:
        data_args.num_workers = cli_args.num_workers
    if cli_args.sigma_lower is not None:
        data_args.sigma_lower = cli_args.sigma_lower
    if cli_args.sigma_upper is not None:
        data_args.sigma_upper = cli_args.sigma_upper
    if cli_args.sigma_max_iters is not None:
        data_args.sigma_max_iters = cli_args.sigma_max_iters

    # Select model config section based on approach
    approach = getattr(data_args, 'approach', 'simCLR')
    if approach in ('causal_v2', 'causal_faithful', 'single_backbone', 'single_dualformer', 'single_dualformer_faithful', 'noise_jepa', 'trait_jepa', 'latent_causal_v2', 'latent_causal_v2_heavy', 'latent_causal_noattn'):
        model_args = None  # these take the full config dict
    elif approach == 'dual_former' and 'CausalDualFormer' in cfg:
        model_args = Container(**cfg['CausalDualFormer'])
    else:
        model_args = Container(**cfg['ContrastiveAutoEncoder'])

    prediction_labels = data_args.prediction_labels
    num_quantiles = data_args.num_quantiles if approach in ('causal_v2', 'causal_faithful', 'single_backbone', 'single_dualformer', 'single_dualformer_faithful', 'noise_jepa', 'trait_jepa', 'latent_causal_v2', 'latent_causal_v2_heavy', 'latent_causal_noattn') else model_args.num_quantiles

    # Apply TESS_DATA_ROOT remap to log_dir / checkpoint_path so configs that
    # hardcode the original cluster prefix (/home/ilay.kamai/work) get rewritten
    # to the actual mount point. Default = new cluster path; override with env var.
    _TESS_ROOT = os.environ.get('TESS_DATA_ROOT', '/home/ilay.kamai/work')
    _DEFAULT_ROOT = '/home/ilay.kamai/work'
    def _remap_root(p):
        return _TESS_ROOT + p[len(_DEFAULT_ROOT):] if isinstance(p, str) and p.startswith(_DEFAULT_ROOT) else p
    data_args.log_dir = _remap_root(data_args.log_dir)
    if getattr(data_args, 'checkpoint_path', ''):
        data_args.checkpoint_path = _remap_root(data_args.checkpoint_path)

    # Log directory — reuse checkpoint dir on resume, else create new
    if data_args.load_checkpoint and getattr(data_args, 'checkpoint_path', ''):
        data_args.log_dir = os.path.dirname(data_args.checkpoint_path)
    else:
        ts = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M")
        data_args.log_dir = os.path.join(data_args.log_dir, ts)
        os.makedirs(data_args.log_dir, exist_ok=True)

    # Auto crash-recovery: if _last.pth exists in log_dir, resume from it
    auto_ckpt = os.path.join(data_args.log_dir, f'{data_args.exp_name}_last.pth')
    if not data_args.load_checkpoint and os.path.exists(auto_ckpt):
        print(f"[auto-resume] Found crash-recovery checkpoint: {auto_ckpt}")
        data_args.load_checkpoint = True
        data_args.checkpoint_path = auto_ckpt

    # ── Data ──
    split_seed = int(getattr(data_args, 'split_seed', 1234))
    # TESS<->Kepler paired mode (telescope-as-instrument). When Data.pair_dataset
    # is set, load the prebuilt pairs parquet and skip the TESS-only df pipeline.
    # Unset (every existing config) -> None -> byte-identical original behavior.
    pair_dataset_path = getattr(data_args, 'pair_dataset', None)
    # Kepler quarter-as-instrument mode (analog of pair mode; instrument = Kepler
    # quarter chunk). When Data.quarter_dataset is set, load the prebuilt pkl and
    # skip the TESS-only df pipeline. Unset -> None -> original behavior.
    quarter_dataset_path = getattr(data_args, 'quarter_dataset', None)
    # TESS multi-sector STITCHED-baseline mode (the Tier-2 observing-window fix; instrument
    # = cadence era). Split-by-column pkl, same loader as quarter mode.
    stitch_dataset_path = getattr(data_args, 'stitch_dataset', None)
    # TESS REVISIT mode: same stitched anchor, but the contrastive POSITIVE is a SECOND,
    # DISJOINT observing run of the same star (~2 yr later, 91.6% in a different cadence
    # era) instead of an augmentation of the anchor. Same split-by-column loader.
    revisit_dataset_path = getattr(data_args, 'revisit_dataset', None)
    if pair_dataset_path:
        train_df, val_df, test_df, cls_dict = _load_pair_dfs(pair_dataset_path)
    elif quarter_dataset_path:
        train_df, val_df, test_df, cls_dict = _load_quarter_dfs(quarter_dataset_path)
    elif stitch_dataset_path:
        train_df, val_df, test_df, cls_dict = _load_quarter_dfs(stitch_dataset_path)
    elif revisit_dataset_path:
        train_df, val_df, test_df, cls_dict = _load_quarter_dfs(revisit_dataset_path)
    else:
        train_df, val_df, test_df, cls_dict = get_dfs(filter_df=False, split_seed=split_seed)

    # Which stars val/test are drawn from — see the --eval-population help text.
    _eval_population = getattr(cli_args, 'eval_population', 'config') or 'config'

    # Filter to Prot-only stars if requested (like CausalFM)
    prot_only = getattr(data_args, 'prot_only', False)
    if prot_only:
        before = (len(train_df), len(val_df), len(test_df))
        train_df = train_df[train_df['Prot'].notna()].copy()
        val_df = val_df[val_df['Prot'].notna()].copy()
        test_df = test_df[test_df['Prot'].notna()].copy()
        print(f"\nProt-only filter: train {before[0]} -> {len(train_df)}, "
              f"val {before[1]} -> {len(val_df)}, test {before[2]} -> {len(test_df)}")

    # Semi-supervised mode (port of causalFM/src/causal_tess_semisup.py).
    # Only fires when Data.label_fraction is explicitly set in the config AND
    # prot_only is False. Configs without label_fraction (everything pre-2026-05-17)
    # take the None default and skip this branch entirely → byte-identical behavior.
    label_fraction = getattr(data_args, 'label_fraction', None)
    if (label_fraction is not None and not prot_only and not pair_dataset_path
            and not quarter_dataset_path and not stitch_dataset_path
            and not revisit_dataset_path):
        # sample_size=None => FULL data (all labeled stars + unlabeled to honor the
        # ratio). Handled inside _sample_semisup_df; no longer an error.
        sample_size = getattr(data_args, 'sample_size', None)
        before = (len(train_df), len(val_df), len(test_df))
        train_df = _sample_semisup_df(train_df, sample_size, label_fraction, seed=42)
        # Val/test remain on labeled stars only so reported R² is meaningful
        # regardless of train-time label_fraction.
        if _eval_population != 'all':
            val_df = val_df[val_df['Prot'].notna()].copy()
            test_df = test_df[test_df['Prot'].notna()].copy()
        ss_str = "FULL" if sample_size is None else str(sample_size)
        print(f"\nSemi-sup mode (label_fraction={label_fraction:.0%}, sample_size={ss_str}): "
              f"train {before[0]} -> {len(train_df)}, "
              f"val {before[1]} -> {len(val_df)}, test {before[2]} -> {len(test_df)}")

    # --eval-population: decouple WHICH STARS are scored from how the model was trained.
    # R² is variance-normalized, so an arm whose config carries label_fraction (val/test
    # restricted to Prot-labeled stars: dwarf-pure, logg std ~0.22 dex) and an arm whose
    # config does not (full population: giant-inclusive, logg std ~0.71 dex) are scored
    # against denominators that differ ~10x on logg. Comparing their R² across configs is
    # invalid. This flag forces a common population. 'config' (default) = no-op.
    if _eval_population == 'labeled' and label_fraction is None and not prot_only:
        before = (len(val_df), len(test_df))
        val_df = val_df[val_df['Prot'].notna()].copy()
        test_df = test_df[test_df['Prot'].notna()].copy()
        print(f"\n[eval-population=labeled] val {before[0]} -> {len(val_df)}, "
              f"test {before[1]} -> {len(test_df)} (Prot-labeled stars only)")
    elif _eval_population == 'all':
        print(f"\n[eval-population=all] val {len(val_df)}, test {len(test_df)} "
              f"(full population, Prot filter NOT applied)")

    # Label-availability sweep: randomly mask a fraction of the TRAIN labels while the
    # star set stays fixed (see _mask_labels for why this is not label_fraction).
    # Absent from a config -> None -> no-op, so every pre-existing config is unchanged.
    # Val/test are deliberately NOT masked: reported R² must stay comparable across arms.
    label_mask_fraction = getattr(data_args, 'label_mask_fraction', None)
    if label_mask_fraction is not None:
        mask_cols = list(getattr(data_args, 'prediction_labels', None) or [])
        if not mask_cols:
            raise ValueError("label_mask_fraction set but Data.prediction_labels is empty")
        train_df = _mask_labels(train_df, label_mask_fraction, mask_cols,
                                seed=int(getattr(data_args, 'label_mask_seed', 42)))
        print(f"[label-mask] train masked to {label_mask_fraction:.0%} of labels "
              f"on {mask_cols}; val/test untouched")

    tmag_filter = getattr(data_args, 'tmag_filter', None)
    if tmag_filter is not None:
        print(f"\nApplying Tmag < {tmag_filter} filter...")
        train_df = filter_tmag(train_df, tmag_filter)
        val_df = filter_tmag(val_df, tmag_filter)
        test_df = filter_tmag(test_df, tmag_filter)

    # ── Held-out TEST split (sector mode) ──────────────────────────────────────
    # Carve the finalized val set 50/50 into a val-half (early stopping / model
    # selection) and a test-half that is NEVER seen during training. The split is
    # deterministic on the reproducible filtered val_df (fixed seed), so an eval
    # run re-derives the identical test set via `--validate-only --eval-split test`.
    # Guarded to sector mode (pair/tk datasets keep their own val untouched).
    # MERGE-DECISION: AIRCC 6272367 split is UNCONDITIONAL in sector mode; Athena never
    # had it, so Athena sector runs now validate/early-stop on HALF the old val set.
    # Kept as AIRCC (test half held out); alternative = gate behind a Data/CLI knob.
    _VAL_TEST_SPLIT_SEED = 1234
    _eval_split = getattr(cli_args, 'eval_split', 'val')
    if (not pair_dataset_path and not quarter_dataset_path and not stitch_dataset_path
            and not revisit_dataset_path and len(val_df) > 1):
        # Position-based split (iloc) — immune to duplicate DataFrame indices, and
        # deterministic given the reproducible row order of the filtered val_df.
        _perm = np.random.RandomState(_VAL_TEST_SPLIT_SEED).permutation(len(val_df))
        _n_test = len(val_df) // 2
        _test_pos = np.sort(_perm[:_n_test])
        _val_pos = np.sort(_perm[_n_test:])
        _test_half = val_df.iloc[_test_pos]
        _val_half = val_df.iloc[_val_pos]
        if _eval_split == 'test':
            val_df = _test_half.copy()
            print(f"[val/test split] eval-split=TEST -> eval on HELD-OUT test half "
                  f"({len(val_df)} stars; val half {len(_val_half)} withheld, seed {_VAL_TEST_SPLIT_SEED})")
        else:
            val_df = _val_half.copy()
            print(f"[val/test split] train/val on val half ({len(val_df)} stars); "
                  f"test half HELD OUT ({len(_test_half)} stars, seed {_VAL_TEST_SPLIT_SEED})")

    print("\n=== Dataset statistics ===")
    print_dataset_stats(train_df, prediction_labels, "train")
    print_dataset_stats(val_df, prediction_labels, "val")
    print_dataset_stats(test_df, prediction_labels, "test")
    print(f"Combined total: {len(train_df) + len(val_df) + len(test_df)}\n")

    max_std = getattr(data_args, 'max_std', None)
    if (max_std is None and not pair_dataset_path and not quarter_dataset_path
            and not stitch_dataset_path and not revisit_dataset_path):
        max_std = compute_dataset_maxstd(
            train_df, getattr(data_args, 'npy_path', None),
            sample_limit=getattr(data_args, 'maxstd_sample_limit', 200000),
        )
        data_args.max_std = max_std
    elif max_std is None:
        # pair mode: per-sample Normalize handles scaling; max_std unused.
        data_args.max_std = 1.0

    seq_len = int(data_args.seq_len)
    tess_transforms = Compose([
        ACF(max_lag_day=None, max_len=seq_len, normalize=False),
        FFT(seq_len=seq_len, normalize=False),
        Normalize(['std', 'median_centered']),
        ToTensor(),
    ])

    ds_kwargs = dict(
        transforms=tess_transforms,
        seq_len=seq_len,
        sample_size=getattr(data_args, 'sample_size', None),
        prediction_labels=prediction_labels,
        mode=getattr(data_args, 'mode', 'triplet'),
        resample_cadence=getattr(data_args, 'resample_cadence', None),
        # Optional memmap of precomputed per-entry transforms (built by
        # scripts/precompute_tess_transforms.py) — turns __getitem__ from a
        # h5-read + ACF/FFT recompute into a memmap read. None = on-the-fly.
        precomputed_cache=getattr(data_args, 'precomputed_cache', None),
        # Sigma-clip params (flux preprocessing -> reconstruction target).
        # Defaults match causalFM (wide dimming side). Run 5304 trained with
        # (3, 3, 5); resuming it requires matching the config to that.
        sigma_upper=float(getattr(data_args, 'sigma_upper', 3.0)),
        sigma_lower=float(getattr(data_args, 'sigma_lower', 10.0)),
        sigma_max_iters=int(getattr(data_args, 'sigma_max_iters', 3)),
        # NoiseJEPA nuisance pairs (train AND val — an input pairing, not an aug)
        noise_pairs=bool(getattr(data_args, 'noise_pairs', False)),
    )

    # ── Witness-template feed for the instrument branch (train AND val: it is
    # an input, not an augmentation). The dataset ctor validates coverage and
    # raises on a mostly-zeros feed; the model asserts nostem compatibility.
    w_cfg = (cfg.get('Witness') or {})
    if w_cfg.get('enabled', False):
        w_store = w_cfg.get('templates')
        if not w_store:
            raise KeyError('Witness.enabled but Witness.templates is not set')
        if (pair_dataset_path or quarter_dataset_path or stitch_dataset_path
                or revisit_dataset_path):
            raise ValueError('Witness feed is TESS-sector triplet only — '
                             'not wired for the pair/quarter/stitch/revisit datasets')
        ds_kwargs['witness_templates'] = w_store
        print(f'[witness] instrument-branch witness feed ENABLED: {w_store}',
              flush=True)

    # ── Weak manifold regularization: the FIXED reference space of the graph ──
    # Fitted on TRAIN (the FINAL train population, post semisup-sampling + Tmag
    # filter) and reused for val, so the two splits land on one metric.
    # Sector mode only (TessTripletDataset); the pair/quarter/stitch/revisit
    # datasets do not carry the coordinates and would silently drop the kwarg.
    smooth_cfg = (cfg.get('Smooth') or {})
    smooth_ref_spec = None
    if smooth_cfg.get('enabled', False):
        if (pair_dataset_path or quarter_dataset_path or stitch_dataset_path
                or revisit_dataset_path):
            raise ValueError("Smooth.enabled is only wired for the TESS-sector "
                             "dataset (TessTripletDataset)")
        print(f"\n[smooth] weak manifold regularization ON: "
              f"lambda={smooth_cfg.get('lambda_smooth', 1.0)} "
              f"alpha={smooth_cfg.get('alpha', 1.0)} k={smooth_cfg.get('k', 8)} "
              f"normalize={smooth_cfg.get('normalize', 'batchstd')}", flush=True)
        smooth_ref_spec = _build_smooth_ref_spec(train_df, smooth_cfg)
        ds_kwargs['smooth_ref_spec'] = smooth_ref_spec
    if pair_dataset_path:
        # Cross-telescope pairs. ds_kwargs carries transforms/seq_len/
        # prediction_labels/resample_cadence/precomputed_cache/sigma_*; the pair
        # dataset ignores sample_size/mode via **_ignore and adds kepler_chunk_days.
        pair_kwargs = dict(ds_kwargs)
        pair_kwargs['kepler_chunk_days'] = float(getattr(data_args, 'kepler_chunk_days', 27.4))
        train_dataset = TessKeplerPairDataset(train_df, seed=42, **pair_kwargs)
        val_dataset = TessKeplerPairDataset(val_df, seed=43, **pair_kwargs)
    elif quarter_dataset_path:
        # Kepler quarter chunks. ds_kwargs carries transforms/seq_len/
        # prediction_labels/resample_cadence/precomputed_cache/sigma_*; the quarter
        # dataset adds the fixed chunk size + Kepler cadence and slices raw_npy.
        q_kwargs = dict(ds_kwargs)
        q_kwargs['quarter_pts'] = int(getattr(data_args, 'quarter_pts', 4409))
        q_kwargs['kepler_cadence_min'] = float(getattr(data_args, 'kepler_cadence_min', 29.4244))
        train_dataset = KeplerQuarterDataset(train_df, seed=42, **q_kwargs)
        val_dataset = KeplerQuarterDataset(val_df, seed=43, **q_kwargs)
    elif stitch_dataset_path:
        # TESS stitched baselines. ds_kwargs carries transforms/seq_len/
        # prediction_labels/resample_cadence/precomputed_cache/sigma_*; the stitch
        # dataset stitches each star's consecutive run and adds view augmentation.
        s_kwargs = dict(ds_kwargs)
        s_kwargs['aug_noise'] = float(getattr(data_args, 'aug_noise', 0.1))
        s_kwargs['aug_mask_frac'] = float(getattr(data_args, 'aug_mask_frac', 0.12))
        train_dataset = TessStitchDataset(train_df, seed=42, **s_kwargs)
        val_dataset = TessStitchDataset(val_df, seed=43, **s_kwargs)
    elif revisit_dataset_path:
        # TESS revisit: anchor = longest consecutive run, positive = a DIFFERENT disjoint
        # run of the same star. aug_* only apply to the has_pos=False fallback rows.
        r_kwargs = dict(ds_kwargs)
        r_kwargs['aug_noise'] = float(getattr(data_args, 'aug_noise', 0.1))
        r_kwargs['aug_mask_frac'] = float(getattr(data_args, 'aug_mask_frac', 0.12))
        train_dataset = TessRevisitDataset(train_df, seed=42, **r_kwargs)
        val_dataset = TessRevisitDataset(val_df, seed=43, **r_kwargs)
    else:
        # ── Task 2: brightness-degradation augmentation (TRAIN ONLY) ──
        # Validation stays clean so val loss remains comparable to the
        # baselines; the constraint is imposed, not evaluated, here.
        t_kwargs = dict(ds_kwargs)
        na_cfg = (cfg.get('NoiseAug') or {})
        if na_cfg.get('enabled', False):
            from analysis.noise_floor_model import NoiseFloor
            from transforms.noise_aug import BrightnessDegradation
            floor = NoiseFloor(cell=na_cfg.get('floor_cell', 'sector'))
            t_kwargs['noise_aug'] = BrightnessDegradation(
                floor, dmax=float(na_cfg.get('dmax', 2.0)),
                cadence_min=float(na_cfg.get('cadence_min', 30.0)))
            t_kwargs['aug_variant'] = na_cfg.get('variant', 'v1')
            mag_col = na_cfg.get('mag_col', 'Tmag')
            t_kwargs['mag_col'] = mag_col
            # A missing / all-NaN magnitude column would make the augmentation a
            # SILENT no-op: training would look normal and the constraint would
            # never be imposed. Fail loudly instead.
            if mag_col not in train_df.columns:
                raise KeyError(
                    f"NoiseAug enabled but '{mag_col}' is not a column of the "
                    f"training df (have: {list(train_df.columns)[:20]}...)")
            frac = float(np.isfinite(
                pd.to_numeric(train_df[mag_col], errors='coerce')).mean())
            if frac < 0.5:
                raise ValueError(
                    f"NoiseAug enabled but only {100 * frac:.1f} % of "
                    f"'{mag_col}' is finite - the augmentation would silently "
                    'skip most stars')
            print(f'[noise-aug] {mag_col} finite for {100 * frac:.1f} % of '
                  f'{len(train_df)} training stars', flush=True)
            print(f"[noise-aug] variant={t_kwargs['aug_variant']} "
                  f"dmax={na_cfg.get('dmax', 2.0)} "
                  f"scope={na_cfg.get('scope', 'contrastive_only')} "
                  f"floor={floor.survey} ({floor.mag_min:.1f}-{floor.mag_max:.1f} mag)",
                  flush=True)
        # ── Contaminant injection (TRAIN ONLY; val stays clean) ──
        ca_cfg = (cfg.get('ContaminantAug') or {})
        if ca_cfg.get('enabled', False):
            from transforms.contaminant_aug import ContaminantInjection
            t_kwargs['contaminant_aug'] = ContaminantInjection(
                p_inject=float(ca_cfg.get('p_inject', 0.5)),
                logD_mean=float(ca_cfg.get('logD_mean', -0.85)),
                logD_std=float(ca_cfg.get('logD_std', 1.0)),
                D_max=float(ca_cfg.get('D_max', 10.0)),
                cadence_min=float(ca_cfg.get('cadence_min', 30.0)))
            print(f"[contaminant-aug] {t_kwargs['contaminant_aug']}", flush=True)
        train_dataset = TessTripletDataset(train_df, seed=42, **t_kwargs)
        val_dataset = TessTripletDataset(val_df, seed=43, **ds_kwargs)

    for i in range(3):
        s = train_dataset[i]
        print(f"  sample {i}: anchor={s['anchor'].shape}, physics={s['physics_param']}")

    # ── Sector-homogeneous batches (dataset/sector_block_sampler.py) ──
    # SectorBatch.enabled: every training batch is drawn from ONE sector, so the
    # instrument NT-Xent in-batch negatives are same-sector stars and sector
    # identity carries no contrastive signal. Replaces DistributedSampler (also
    # used at world_size == 1). The sampler yields (star_idx, sector) tuples
    # which TessTripletDataset.__getitem__ understands.
    sb_cfg = (cfg.get('SectorBatch') or {})
    if sb_cfg.get('enabled', False):
        from dataset.sector_block_sampler import SectorBlockSampler
        assert hasattr(train_dataset, 'stars'), 'SectorBatch needs TessTripletDataset'
        train_sampler = SectorBlockSampler(
            train_dataset,
            block_size=int(sb_cfg.get('block_size', data_args.batch_size)),
            num_replicas=world_size,
            rank=(torch.distributed.get_rank() if torch.distributed.is_initialized() else 0),
            seed=42)
        assert data_args.batch_size % train_sampler.block_size == 0, \
            'SectorBatch.block_size must divide Data.batch_size'
        print(f'[sector-batch] {train_sampler}; {len(train_sampler)} anchors/rank/epoch',
              flush=True)
    else:
        train_sampler = (
            torch.utils.data.distributed.DistributedSampler(train_dataset)
            if world_size > 1 else None
        )
    val_sampler = (
        torch.utils.data.distributed.DistributedSampler(val_dataset, shuffle=False)
        if world_size > 1 else None
    )
    # __getitem__ does sigma-clip + resample + ACF + FFT on 3 LCs/item — heavy,
    # so keep workers fed: persistent_workers (no per-epoch respawn) +
    # prefetch_factor=4 (see ~/gpu_utilization.md §3). num_workers from config.
    _nw = getattr(data_args, 'num_workers', 8)
    _dl_kw = dict(
        num_workers=_nw, collate_fn=triplet_collate_fn, pin_memory=True,
        persistent_workers=_nw > 0,
        prefetch_factor=4 if _nw > 0 else None,
    )
    train_loader = DataLoader(
        train_dataset, batch_size=data_args.batch_size,
        sampler=train_sampler, shuffle=(train_sampler is None),
        drop_last=True, **_dl_kw,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=data_args.batch_size,
        sampler=val_sampler, shuffle=False, **_dl_kw,
    )

    # ── Model ──
    if approach == 'causal_v2':
        model = CausalDualFormerV2(cfg).to(local_rank)
    elif approach == 'latent_causal_v2':
        model = LatentCausalV2(cfg).to(local_rank)
    elif approach == 'latent_causal_v2_heavy':
        model = LatentCausalV2Heavy(cfg).to(local_rank)
    elif approach == 'latent_causal_noattn':
        model = LatentCausalV2HeavyNoAttn(cfg).to(local_rank)
    elif approach == 'single_backbone':
        model = SingleBackboneModel(cfg).to(local_rank)
    elif approach == 'noise_jepa':
        model = NoiseJepaModel(cfg).to(local_rank)
    elif approach == 'trait_jepa':
        model = TraitJepaModel(cfg).to(local_rank)
    elif approach == 'single_dualformer':
        model = SingleBranchDualFormer(cfg).to(local_rank)
    elif approach == 'single_dualformer_faithful':
        model = SingleBranchDualFormerFaithful(cfg).to(local_rank)
    elif approach == 'causal_faithful':
        model = CausalDualFormerFaithful(cfg).to(local_rank)
    elif approach == 'dual_former':
        model = CausalDualFormer(model_args).to(local_rank)
    else:
        model = CausalAutoencoderContrastive(model_args).to(local_rank)

    resume_epoch = 0
    opt_state, sched_state = None, None
    if data_args.load_checkpoint and data_args.checkpoint_path:
        resume_epoch, opt_state, sched_state = _load_checkpoint(
            model, data_args.checkpoint_path, f'cuda:{local_rank}')

    # Freeze parameters the Faithful forward never touches — the Astroconformer
    # time_embedding MLP and CNNDecoder.initial_expand are built by their
    # submodules but sit off the forward path (confirmed: DDP's "did not receive
    # grad" report named exactly these 10 tensors). Freezing drops them from
    # DDP's reducer so find_unused_parameters=False runs clean (~10-30%/step,
    # gpu_utilization.md §5). They do nothing in forward, so this changes no math.
    #
    # Disable via Data.freeze_dead_params: False — needed to resume run 5304,
    # whose optimizer_state_dict has ALL params (the freeze postdates that run);
    # keeping the freeze would shrink the optimizer group and break the load.
    if approach == 'causal_faithful' and getattr(data_args, 'freeze_dead_params', True):
        _dead = ('.time_embedding.', 'decoder.initial_expand.')
        _frozen = [n for n, p in model.named_parameters()
                   if any(d in n for d in _dead)]
        for n, p in model.named_parameters():
            if n in _frozen:
                p.requires_grad_(False)
        if local_rank == 0:
            print(f"[freeze] {len(_frozen)} off-forward-path params frozen: {_frozen}")

    if world_size > 1:
        # gradient_as_bucket_view skips a grad buffer copy (~free).
        # find_unused_parameters is config-driven: True is the safe default, but
        # it costs 10-30%/step (gpu_utilization.md §5). Set
        # Optimization.ddp_find_unused_parameters: false to test — if the model
        # has no genuinely-unused params, DDP runs clean and you keep the speedup;
        # if it does, DDP raises a "did not receive grad" error naming them.
        find_unused = bool(getattr(opt_args, 'ddp_find_unused_parameters', True))
        model = DDP(model, device_ids=[local_rank],
                    find_unused_parameters=find_unused,
                    gradient_as_bucket_view=True)

    # ── Optimizer & Scheduler ──
    # Scheduler is opt-in via Optimization.scheduler: 'onecycle' | 'none' (default).
    # causalFM/causal_tess.py uses constant LR (no scheduler), so the default
    # here matches that to keep the v2 pipeline aligned for the comparison run.
    # A COMPLETED run must not be "resumed". The sbatch resume is unconditional (any
    # `_last.pth` wins), which is what makes a wall-clock timeout recoverable — but it
    # also means a finished run that gets resubmitted, or preempted just after its last
    # epoch, comes back here with resume_epoch >= num_epochs. `max(1, ...)` would then
    # build a 1-epoch schedule while OneCycleLR.load_state_dict restores a scheduler
    # already at its final step, and the first step raises
    #   ValueError: Tried to step 42 times. The specified number of total steps is 41
    # Exit cleanly instead, so a resubmit of a finished arm is a no-op, not a failure.
    if resume_epoch >= int(data_args.num_epochs):
        if local_rank == 0:
            print(f"[resume] checkpoint is at epoch {resume_epoch} of "
                  f"{data_args.num_epochs} -> training already COMPLETE; nothing to do.",
                  flush=True)
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
            torch.distributed.destroy_process_group()
        sys.exit(0)

    remaining_epochs = max(1, data_args.num_epochs - resume_epoch)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=float(opt_args.max_lr),
        weight_decay=float(opt_args.weight_decay),
    )
    sched_kind = str(getattr(opt_args, 'scheduler', 'none')).lower()
    if sched_kind == 'onecycle':
        scheduler = OneCycleLR(
            optimizer, max_lr=float(opt_args.max_lr),
            steps_per_epoch=len(train_loader),
            epochs=remaining_epochs,
            pct_start=getattr(opt_args, 'warmup_pct', 0.1),
        )
    else:
        scheduler = None

    # BYOL/JEPA momentum cosine ramp horizon = total optimizer steps over the FULL
    # run, NOT `remaining_epochs`. `_jepa_ema_step` is a checkpointed buffer holding
    # the steps already taken, so the ramp position is step/horizon; sizing the
    # horizon to the remaining epochs on a resume would fast-forward the ramp.
    # (OneCycleLR above is different — it restores its own total_steps from the
    # checkpointed scheduler state.) No-op for every other model; the ramp itself
    # stays off unless the config gives jepa_ema_momentum_final != jepa_ema_momentum
    # (subject to the model's own default for jepa_ema_momentum_final).
    # MERGE-DECISION: horizon = len(train_loader) * num_epochs (AIRCC c26e9b4);
    # Athena 9a7f9d2 used len(train_loader) * remaining_epochs (identical on a
    # fresh start, fast-forwards the ramp after a requeue). Attribute names differ
    # per side's nn/causal_models.py (m_base/m_final vs jepa_ema_momentum_base/
    # jepa_ema_momentum_final), so both are read here.
    _core = getattr(model, 'module', model)
    if hasattr(_core, 'set_ema_total_steps'):
        _ema_steps = len(train_loader) * int(data_args.num_epochs)
        _core.set_ema_total_steps(_ema_steps)
        _m_base = getattr(_core, 'm_base',
                          getattr(_core, 'jepa_ema_momentum_base', None))
        _m_final = getattr(_core, 'm_final',
                           getattr(_core, 'jepa_ema_momentum_final', None))
        # _is_byol is set by _BYOLMixin users: SingleBackboneModel (baseline_mode
        # jepa|jepa_hybrid) AND LatentCausalV2HeavyNoAttn (objective: byol). Guarding
        # on _is_jepa alone would silently skip the causal arm's ramp line.
        if local_rank == 0 and _m_base is not None and (
                getattr(_core, '_is_byol', False)
                or hasattr(_core, 'jepa_ema_momentum_final')):
            print(f"  [jepa] EMA momentum ramp {_m_base} -> {_m_final} "
                  f"over {_ema_steps:,} steps "
                  f"({'ACTIVE' if _m_final != _m_base else 'OFF (final==base)'})")
            if sched_kind != 'onecycle':
                print("  [jepa] WARNING: scheduler is 'none'. BYOL/JEPA diverges under a "
                      "flat LR (reference vanilla-JEPA at flat 1e-4 scored Prot R2 0.444). "
                      "Set Optimization.scheduler: onecycle.")

    # Restore optimizer/scheduler on resume
    if opt_state is not None:
        try:
            optimizer.load_state_dict(opt_state)
            print("  Restored optimizer state")
        except Exception as e:
            print(f"  Warning: could not restore optimizer state: {e}")
    if sched_state is not None and scheduler is not None:
        try:
            scheduler.load_state_dict(sched_state)
            print("  Restored scheduler state")
        except Exception as e:
            print(f"  Warning: could not restore scheduler state: {e}")

    # ── Autocast precision ──
    # Optimization.autocast: 'bf16' (default, B200 throughput) | 'fp32'. Run 5304
    # trained in fp32 and this model is bf16-fragile (multiplicative decoder +
    # sector head) — a faithful resume needs 'fp32'. CLI --val-precision still
    # overrides the validation dtype for validate-only diagnostics.
    _autocast = str(getattr(opt_args, 'autocast', 'bf16')).lower()
    _train_dtype = torch.bfloat16 if _autocast == 'bf16' else None
    _val_dtype = (torch.bfloat16 if cli_args.val_precision == 'bf16' else None)
    if '--val-precision' not in sys.argv:        # no explicit CLI override
        _val_dtype = _train_dtype
    if local_rank == 0:
        print(f"  Autocast: train={'bf16' if _train_dtype else 'fp32'}, "
              f"val={'bf16' if _val_dtype else 'fp32'}")

    # ── Trainer ──
    # Supervised-regression loss weight: tunable via Loss.lambda_reg alongside
    # the model's SSL lambda_* knobs. Default 1.0 = original unweighted behavior.
    loss_cfg = cfg.get('Loss', {}) or {}
    lambda_reg = float(loss_cfg.get('lambda_reg', 1.0))
    # Label-targeted CLUB factorization knobs (default lambda_mi=0.0 = OFF).
    lambda_mi = float(loss_cfg.get('lambda_mi', 0.0))
    lambda_llh = float(loss_cfg.get('lambda_llh', 1.0))
    mi_hidden = int(loss_cfg.get('mi_hidden', 256))
    mi_lr = float(loss_cfg.get('mi_lr', 1e-3))
    num_sectors = int(getattr(data_args, 'num_cls', 100))
    output_dim = data_args.output_dim if approach in ('causal_v2', 'causal_faithful', 'single_backbone', 'single_dualformer', 'single_dualformer_faithful', 'noise_jepa', 'trait_jepa', 'latent_causal_v2', 'latent_causal_v2_heavy', 'latent_causal_noattn') else model_args.output_dim
    trainer = TessCausalTrainer(
        model=model,
        optimizer=optimizer,
        criterion=None,
        train_dataloader=train_loader,
        device=local_rank,
        output_dim=output_dim,
        scheduler=scheduler,
        val_dataloader=val_loader,
        num_quantiles=num_quantiles,
        output_dim_physics=output_dim,
        lambda_reg=lambda_reg,
        lambda_mi=lambda_mi,
        lambda_llh=lambda_llh,
        mi_hidden=mi_hidden,
        mi_lr=mi_lr,
        num_sectors=num_sectors,
        use_physics_supervised=getattr(data_args, 'use_physics_supervised', True),
        use_instrument_supervised=getattr(data_args, 'use_instrument_supervised', True),
        log_path=data_args.log_dir,
        exp_name=data_args.exp_name,
        max_iter=int(os.environ.get('MAX_ITER', 0)) or np.inf,
        val_max_iter=int(os.environ.get('VAL_MAX_ITER', 0)) or np.inf,
        train_autocast_dtype=_train_dtype,
        val_autocast_dtype=_val_dtype,
        ckpt_interval_seconds=float(getattr(opt_args, 'ckpt_interval_seconds',
                                            getattr(data_args, 'ckpt_interval_seconds', 1800))),
    )

    # ── Validate-only: one val pass, print metrics, exit (no training/writes) ──
    if cli_args.validate_only:
        print(f"\n=== VALIDATE-ONLY ===")
        print(f"  checkpoint        : {data_args.checkpoint_path or '(none)'}")
        print(f"  checkpoint epoch  : {resume_epoch - 1}  (resume_epoch={resume_epoch})")
        print(f"  precomputed_cache : {getattr(data_args, 'precomputed_cache', None)}")
        print(f"  val samples       : {len(val_dataset)}  batches: {len(val_loader)}")
        _vmax = cli_args.val_max_batches or None
        _t0 = time.time()
        trainer._reset_metric_buffers()
        trainer.eval_epoch(local_rank, epoch=resume_epoch, max_iterations=_vmax)
        buf = trainer._metric_buf['val']
        def _m(k):
            v = buf[k]
            return float(np.mean(v)) if v else float('nan')
        r2_entries = buf['r2']
        if r2_entries:
            arr = np.array([v for v, _ in r2_entries], dtype=np.float64)
            w = np.array([n for _, n in r2_entries], dtype=np.float64)
            r2 = ((arr * w[:, None]).sum(0) / max(w.sum(), 1.0)).tolist()
        else:
            r2 = []
        print(f"\n=== validate-only result ===")
        print(f"  val_loss            = {_m('loss'):.6f}")
        print(f"  val_reg_loss        = {_m('reg_loss'):.6f}")
        print(f"  val_reconstruction  = {_m('reconstruction_loss'):.6f}")
        print(f"  val_physics_loss    = {_m('physics_loss'):.6f}")
        print(f"  val_instrument_loss = {_m('instrument_loss'):.6f}")
        print(f"  val_cls_loss        = {_m('cls_loss'):.6f}")
        print(f"  val_r2              = {[round(x, 4) for x in r2]}   (per-batch, batch-size dependent)")
        _gr2, _gn = trainer.global_r2()
        if _gr2 is not None:
            print(f"  val_r2_GLOBAL       = {[None if x is None else round(x, 4) for x in _gr2]}   <-- quote this one")
            print(f"  n_per_label         = {_gn}")
        print(f"  n_val_batches       = {len(buf['loss'])}")
        print(f"  elapsed             = {time.time() - _t0:.1f}s")
        # Persist the eval result (test-set R² when --eval-split test) next to the
        # checkpoint so the eval sbatch produces a durable record, not just a print.
        if local_rank == 0 or not torch.distributed.is_initialized():
            import json as _json
            _tag = getattr(cli_args, 'eval_split', 'val')
            _pop = getattr(cli_args, 'eval_population', 'config') or 'config'
            # Keep the default filename untouched; only a non-default population
            # gets its own file, so the two scorings cannot overwrite each other.
            _suffix = _tag if _pop == 'config' else f"{_tag}_pop{_pop}"
            _out = os.path.join(data_args.log_dir, f"{data_args.exp_name}_{_suffix}_metrics.json")
            try:
                with open(_out, 'w') as _f:
                    _json.dump({
                        'split': _tag,
                        'eval_population': _pop,
                        'checkpoint': data_args.checkpoint_path,
                        'n_samples': len(val_dataset),
                        'n_batches': len(buf['loss']),
                        'prediction_labels': list(prediction_labels),
                        'r2': r2,
                        'r2_global': _gr2,
                        'n_per_label': _gn,
                        'batch_size': int(getattr(data_args, 'batch_size', 0)),
                        'loss': _m('loss'),
                        'reg_loss': _m('reg_loss'),
                        'reconstruction_loss': _m('reconstruction_loss'),
                        'physics_loss': _m('physics_loss'),
                        'instrument_loss': _m('instrument_loss'),
                        'cls_loss': _m('cls_loss'),
                    }, _f, indent=2)
                print(f"  wrote {_out}")
            except Exception as _e:
                print(f"  [warn] failed to write eval metrics json: {_e}")
        sys.exit(0)

    # ── Load previous results for resume continuity ──
    if resume_epoch > 0:
        import json as _json
        results_json = os.path.join(data_args.log_dir, f'{data_args.exp_name}.json')
        # Skip empty/corrupt files — SIGKILL during torch.save can truncate
        # neighbouring writes, leaving 0-byte JSON that crashes _json.load.
        if os.path.exists(results_json) and os.path.getsize(results_json) > 0:
            try:
                with open(results_json) as f:
                    trainer._prev_results = _json.load(f)
                print(f"[resume] Loaded previous results from {results_json}")
            except _json.JSONDecodeError as e:
                print(f"[resume] Warning: {results_json} is corrupt ({e}); skipping prev_results")
        trainer.load_metrics_history()

    # ── SIGTERM handler: dump full ckpt before slurm SIGKILL hits ──
    # owner_90 jobs are not preempted by other users, but the cluster may
    # still send SIGTERM near wall time or during maintenance — handle it.
    def _on_sigterm(signum, frame):
        is_main = (torch.distributed.is_initialized() and torch.distributed.get_rank() == 0) \
                  or not torch.distributed.is_initialized()
        if is_main:
            ep = getattr(trainer, 'epoch', resume_epoch)
            print(f"[SIGTERM] saving checkpoint at epoch {ep} ...", flush=True)
            try:
                p = _save_full_checkpoint(model, optimizer, scheduler, ep,
                                          data_args.log_dir, data_args.exp_name)
                print(f"[SIGTERM] checkpoint saved -> {p}", flush=True)
            except Exception as e:
                print(f"[SIGTERM] checkpoint save failed: {e}", flush=True)
            try:
                trainer._write_metrics_json()
            except Exception:
                pass
        # Re-raise default handler so the process exits and slurm requeues.
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGTERM)

    signal.signal(signal.SIGTERM, _on_sigterm)

    # ── Train ──
    print(f"\n=== Starting training: {remaining_epochs} epochs (resume_epoch={resume_epoch}) ===")
    print(f"  Approach: {approach}")
    _np_all = sum(p.numel() for p in model.parameters())
    _np_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # Param matching must compare TRAINABLE params: a BYOL/JEPA arm carries a
    # frozen EMA copy of the backbone that doubles the raw count and does not
    # exist at inference (the probe reads the online net).
    print(f"  Model params: {_np_all:,}"
          + (f" (trainable {_np_tr:,}; {_np_all - _np_tr:,} frozen EMA target)"
             if _np_tr != _np_all else ""))
    print(f"  Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    print(f"  Batch size: {data_args.batch_size}, Seq len: {seq_len}")
    print(f"  Prediction labels: {prediction_labels}, Quantiles: {num_quantiles}")
    print(f"  Regression loss weight (Loss.lambda_reg): {lambda_reg}")
    print(f"  Log dir: {data_args.log_dir}\n")

    # Checkpoint vs early-stopping criteria are decoupled and config-driven:
    #   <exp>.pth                  — best by total val loss (tracks encoder /
    #                                embedding quality; the embedding is what
    #                                downstream linear probes use).
    #   <exp>_<metric>_best.pth    — best by Optimization.early_stopping_metric
    #                                (e.g. 'reg_loss'), and that same metric
    #                                drives early stopping.
    # early_stopping_metric: 'loss' (default — fully coupled, original behavior)
    # or 'reg_loss' (supervised regression loss — for label-focused runs).
    es_metric = getattr(opt_args, 'early_stopping_metric', 'loss')
    es_patience = int(getattr(opt_args, 'early_stopping_patience', 40))
    # Optional extra checkpoint kept on its own metric minimum, independent of
    # early stopping (e.g. secondary_checkpoint_metric: reg_loss while early
    # stopping on total loss → <exp>_reg_loss_best.pth AND <exp>.pth both kept).
    extra_metric = getattr(opt_args, 'secondary_checkpoint_metric', None)
    print(f"  Best checkpoint: total val loss | early stopping: metric={es_metric}, "
          f"patience={es_patience}"
          + (f" | extra checkpoint: {extra_metric}_best" if extra_metric else ""))

    results = trainer.fit(
        num_epochs=remaining_epochs,
        device=local_rank,
        early_stopping=es_patience,
        best='loss',
        early_stop_metric=es_metric,
        extra_save_metric=extra_metric,
        start_epoch=resume_epoch,
    )

    # Save final full checkpoint for potential future resume
    if local_rank == 0 or not torch.distributed.is_initialized():
        _save_full_checkpoint(model, optimizer, scheduler,
                              resume_epoch + remaining_epochs,
                              data_args.log_dir, data_args.exp_name)

    print("Training complete.")
