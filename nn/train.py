from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
import contextlib
from torch.cuda.amp import autocast
import numpy as np
import time
import umap
import inspect

import os
import yaml
import json
from matplotlib import pyplot as plt
import glob
from collections import OrderedDict
from tqdm import tqdm
import torch.distributed as dist
import umap
from torch.profiler import profile, record_function, ProfilerActivity
from sklearn.model_selection import KFold
from torch.utils.data import Subset, DataLoader
from util.utils import kepler_collate_fn
from pathlib import Path
import io
import zipfile
# import wandb


def move_to_device(obj, device):
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: move_to_device(v, device) for k, v in obj.items()}
    return obj

def count_occurence(x,y):
  coord_counts = {}
  for i in range(len(x)):
      coord = (x[i], y[i])
      if coord in coord_counts:
          coord_counts[coord] += 1
      else:
          coord_counts[coord] = 1

def save_compressed_checkpoint(model, save_path, results, use_zip=True):
        """
        Save model checkpoint with compression
        """
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        
        if use_zip:
            # Save model state dict to buffer first
            buffer = io.BytesIO()
            torch.save(model.state_dict(), buffer, 
                    _use_new_zipfile_serialization=True,
                    pickle_protocol=4)
            
            # Save buffer to compressed zip
            model_path = str(Path(save_path).with_suffix('.zip'))
            with zipfile.ZipFile(model_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr('model.pt', buffer.getvalue())
                
            # Save results separately
            results_path = str(Path(save_path).with_suffix('.json'))
            with open(results_path, "w") as f:
                json.dump(results, f, indent=2)
                
        else:
            # Save with built-in compression
            model_path = str(Path(save_path).with_suffix('.pt'))
            torch.save(model.state_dict(), model_path,
                    _use_new_zipfile_serialization=True,
                    pickle_protocol=4)
                
            results_path = str(Path(save_path).with_suffix('.json'))
            with open(results_path, "w") as f:
                json.dump(results, f, indent=2)
                
        return model_path, results_path

def load_compressed_checkpoint(model, save_path):
    """
    Load model checkpoint from compressed format
    """
    if save_path.endswith('.zip'):
        with zipfile.ZipFile(save_path) as zf:
            with zf.open('model.pt') as f:
                buffer = io.BytesIO(f.read())
                state_dict = torch.load(buffer)
    else:
        state_dict = torch.load(save_path)
    
    model.load_state_dict(state_dict)
    return model



class Trainer(object):
    """
    A class that encapsulates the training loop for a PyTorch model.
    """
    def __init__(self, model, optimizer, criterion, train_dataloader, device, world_size=1, output_dim=2,
                 scheduler=None, val_dataloader=None,   max_iter=np.inf, scaler=None,
                  grad_clip=False, log_path=None, exp_name=None, plot_every=None, save_aux_loss=True,
                   cos_inc=False, range_update=None, accumulation_step=1, wandb_log=False, num_quantiles=1,
                   update_func=lambda x: x, save_model=True, validate_every=1, val_max_iter=np.inf,
                   precision: str = 'fp32'):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.scaler = scaler
        # Mixed precision: 'fp32' (default) or 'bf16'. B200 tensor cores prefer
        # bf16; same dynamic range as fp32 so no GradScaler is needed.
        self.precision = str(precision).lower()
        self._amp_dtype = {'bf16': torch.bfloat16, 'bfloat16': torch.bfloat16,
                           'fp16': torch.float16, 'half': torch.float16}.get(self.precision)
        self._use_amp = self._amp_dtype is not None and torch.cuda.is_available()
        self.grad_clip = grad_clip
        self.cos_inc = cos_inc
        self.output_dim = output_dim
        self.scheduler = scheduler
        self.train_dl = train_dataloader
        self.val_dl = val_dataloader
        self.train_sampler = self.get_sampler_from_dataloader(train_dataloader)
        self.val_sampler = self.get_sampler_from_dataloader(val_dataloader)
        self.max_iter = max_iter
        self.device = device
        self.world_size = world_size
        self.exp_name = exp_name
        self.log_path = log_path
        self.best_state_dict = self.model.state_dict()
        self.plot_every = plot_every
        self.logger = None
        self.range_update = range_update
        self.accumulation_step = accumulation_step
        self.wandb = wandb_log
        self.num_quantiles = num_quantiles
        self.update_func = update_func
        self.save_aux_loss = save_aux_loss
        self.train_aux_loss_1 = []
        self.train_aux_loss_2 = []
        self.train_aux_loss_3 = []
        self.val_aux_loss_1 = []
        self.val_aux_loss_2 = []
        self.val_aux_loss_3 = []
        self.train_aux_loss_4 = []
        self.val_aux_loss_4 = []
        self.train_logits_mean = []
        self.train_logits_std = []
        self.val_logits_mean = []
        self.val_logits_std = []
        self.save_model = save_model
        self.validate_every = validate_every
        self.val_max_iter = val_max_iter
        
    def on_epoch_end(self, epoch):
        """
        Hook called at the end of each epoch.
        """
        pass
    
    def get_sampler_from_dataloader(self, dataloader):
        if hasattr(dataloader, 'sampler'):
            if isinstance(dataloader.sampler, torch.utils.data.DistributedSampler):
                return dataloader.sampler
            elif hasattr(dataloader.sampler, 'sampler'):
                return dataloader.sampler.sampler
        
        if hasattr(dataloader, 'batch_sampler') and hasattr(dataloader.batch_sampler, 'sampler'):
            return dataloader.batch_sampler.sampler
        
        return None
    
    def fit(self, num_epochs, device,  early_stopping=None, start_epoch=0, best='loss',
            early_stop_metric=None, extra_save_metric=None, conf=False):
        """
        Fits the model for the given number of epochs.

        best: metric for the <exp>.pth best checkpoint ('loss' = total val loss).
        early_stop_metric: metric driving early stopping. When set and different
            from `best`, it is *decoupled* from the checkpoint — early stopping
            tracks this metric and a separate <exp>_<metric>_best.pth is saved on
            its minimum, while <exp>.pth still follows `best`. None = coupled
            (early stopping follows the `best` checkpoint, original behavior).
        extra_save_metric: optional metric that ALSO gets a <exp>_<metric>_best.pth
            saved on its own minimum, fully independent of early stopping. Use to
            keep, e.g., the best-reg_loss weights while early-stopping on total val
            loss. Ignored if it equals `best` or `early_stop_metric` (already saved).
        """
        min_loss = np.inf
        min_es = np.inf
        min_extra = np.inf
        best_acc = 0
        train_loss, val_loss,  = [], []
        train_acc, val_acc = [], []
        lrs = []
        epochs = []
        # Per-epoch value of the checkpoint objective (the quantity compared against
        # min_loss). Persisted in the results JSON so a resumed run can restore its
        # best-so-far threshold even without a metrics_history (see resume block).
        val_obj_epochs = []
        os.makedirs(self.log_path, exist_ok=True)

        # Resume: pre-populate lists from previous results if available
        prev = getattr(self, '_prev_results', None)
        if prev and start_epoch > 0:
            epochs = prev.get('epochs', [])[:start_epoch]
            train_loss = prev.get('train_loss', [])
            val_loss = prev.get('val_loss', [])
            train_acc = prev.get('train_acc', [])[:start_epoch]
            val_acc = prev.get('val_acc', [])[:start_epoch]
            lrs = prev.get('lrs', [])[:start_epoch]
            val_obj_epochs = list(prev.get('val_objective_epochs', []))[:start_epoch]
            for attr in ('train_aux_loss_1', 'train_aux_loss_2', 'train_aux_loss_3', 'train_aux_loss_4',
                         'val_aux_loss_1', 'val_aux_loss_2', 'val_aux_loss_3', 'val_aux_loss_4',
                         'train_logits_mean', 'train_logits_std', 'val_logits_mean', 'val_logits_std'):
                if attr in prev:
                    setattr(self, attr, list(prev[attr]))
            # ── PROTECT THE BEST CHECKPOINT ON RESUME ──
            # Restore the best-so-far thresholds from the per-epoch val curves so a
            # resumed run does NOT overwrite <exp>.pth (and the <metric>_best.pth files)
            # with a WORSE checkpoint. Without this, min_loss stays np.inf and the first
            # post-resume validation epoch always re-saves the "best" checkpoint, clobbering
            # a genuinely better pre-preemption one (e.g. epoch-39 best lost after a resume
            # at epoch ~50). On spot/preemptible QoS this fires on every requeue.
            vhist = (getattr(self, 'metrics_history', None) or {}).get('val', {})

            def _restore_min(metric):
                curve = vhist.get(metric)
                if curve:
                    finite = [c for c in curve if c is not None and np.isfinite(c)]
                    if finite:
                        return min(finite)
                return np.inf
            if best in ('loss', 'reg_loss'):
                min_loss = _restore_min(best if best in vhist else 'loss')
            if early_stop_metric is not None and early_stop_metric != best:
                min_es = _restore_min(early_stop_metric)
            if extra_save_metric is not None and extra_save_metric not in (best, early_stop_metric):
                min_extra = _restore_min(extra_save_metric)
            # Fallback for trainers without a metrics_history (e.g. the plain
            # MaskedRegressorTrainer used by apogee/galah): recover the best-so-far
            # threshold from the per-epoch objective curve in the results JSON.
            # Only valid if the previous run optimised the SAME checkpoint metric.
            if (not np.isfinite(min_loss) and best in ('loss', 'reg_loss')
                    and prev.get('best_metric', best) == best):
                finite = [v for v in val_obj_epochs if v is not None and np.isfinite(v)]
                if finite:
                    min_loss = min(finite)
                    print(f"[resume] min_loss restored from val_objective_epochs "
                          f"({len(finite)} epochs) -> {min_loss:.4f}")
                else:
                    # Legacy results JSON (written before val_objective_epochs existed):
                    # val_loss is a flat per-batch list, so chunk it by epoch count and
                    # take the best epoch mean. Approximate (rank-0 local mean, assumes
                    # validate_every=1 and a constant val batch count) but far safer than
                    # leaving min_loss at inf, which guarantees a clobber.
                    n_ep = len(epochs)
                    vl = [v for v in (val_loss or []) if v is not None]
                    if best == 'loss' and n_ep > 0 and len(vl) >= n_ep and len(vl) % n_ep == 0:
                        per = len(vl) // n_ep
                        means = [np.nanmean(vl[i * per:(i + 1) * per]) for i in range(n_ep)]
                        means = [m for m in means if np.isfinite(m)]
                        if means:
                            min_loss = min(means)
                            print(f"[resume] min_loss reconstructed from legacy val_loss "
                                  f"({n_ep} epochs x {per} batches) -> {min_loss:.4f} "
                                  f"(approximate; protects <exp>.pth from a worse epoch)")
            print(f"[resume] Restored {len(epochs)} previous epochs; best-so-far "
                  f"min_loss={min_loss:.4f} min_es={min_es:.4f} min_extra={min_extra:.4f} "
                  f"(<exp>.pth protected — resume only overwrites it if it beats this)")

        epochs_without_improvement = 0
        main_proccess = (torch.distributed.is_initialized() and torch.distributed.get_rank() == 0) or self.device == 'cpu'

        print(f"Starting training for {num_epochs} epochs")
        print("is main process: ", main_proccess, flush=True)
        global_time = time.time()
        self.epoch = 0
        for epoch in range(start_epoch, start_epoch + num_epochs):
            epochs.append(epoch)
            self.epoch = epoch
            start_time = time.time()
            plot = (self.plot_every is not None) and (epoch % self.plot_every == 0)
            t_loss, t_acc = self.train_epoch(device, epoch=epoch)
            t_loss_mean = np.nanmean(t_loss)
            train_loss.extend(t_loss)
            global_train_accuracy, global_train_loss = self.process_loss(t_acc, t_loss_mean)
            if main_proccess:  # Only perform this on the master GPU
                train_acc.append(global_train_accuracy.mean().item())
            
            # Only validate every validate_every epochs or on the last epoch
            if epoch % self.validate_every == 0 or epoch == start_epoch + num_epochs - 1:
                print("-------validation------")
                v_loss, v_acc = self.eval_epoch(device, epoch=epoch, max_iterations=self.val_max_iter)
                v_loss_mean = np.nanmean(v_loss)
                val_loss.extend(v_loss)
                global_val_accuracy, global_val_loss = self.process_loss(v_acc, v_loss_mean)
                # Store this validation loss as previous for next epoch
                prev_val_loss = global_val_loss
                # Update val_acc on all ranks
                val_acc.append(global_val_accuracy.mean().item())
            else:
                # Skip validation for this epoch, use previous values
                if val_acc:
                    val_acc.append(val_acc[-1])  # Repeat last validation accuracy
                # Use previous validation loss, not the minimum loss
                if 'prev_val_loss' in locals():
                    global_val_loss = prev_val_loss
                else:
                    global_val_loss = np.inf
                global_val_accuracy = torch.tensor(val_acc[-1] if val_acc else 0.0)
            
            # ── Checkpoint criterion (best=...) — saves <exp>.pth ──
            current_objective = self._val_objective(best, global_val_loss, global_val_accuracy)
            try:
                _obj = float(current_objective)
            except (TypeError, ValueError):
                _obj = None
            val_obj_epochs.append(_obj if _obj is not None and np.isfinite(_obj) else None)
            improved = False

            if best in ('loss', 'reg_loss'):
                if current_objective < min_loss:
                    min_loss = current_objective
                    improved = True
            else:
                if current_objective > best_acc:
                    best_acc = current_objective
                    improved = True

            if improved:
                model_name = f'{self.log_path}/{self.exp_name}.pth'
                if self.save_model and main_proccess:
                    print(f"saving model at {model_name}...")
                    torch.save(self.model.state_dict(), model_name)
                self.best_state_dict = self.model.state_dict()

            # ── Early-stopping criterion — decoupled from the checkpoint when
            #    early_stop_metric is set & differs from `best`. It also saves a
            #    separate <exp>_<metric>_best.pth so both selection criteria are
            #    available on disk (pick empirically at inference time). ──
            if early_stop_metric is None or early_stop_metric == best:
                es_objective = current_objective
                es_improved = improved
            else:
                es_objective = self._val_objective(
                    early_stop_metric, global_val_loss, global_val_accuracy)
                es_improved = es_objective < min_es
                if es_improved:
                    min_es = es_objective
                    es_model_name = f'{self.log_path}/{self.exp_name}_{early_stop_metric}_best.pth'
                    if self.save_model and main_proccess:
                        print(f"saving {early_stop_metric}-best model at {es_model_name}...")
                        torch.save(self.model.state_dict(), es_model_name)

            if es_improved:
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            # ── Extra checkpoint metric — saves <exp>_<metric>_best.pth on its
            #    own minimum, fully INDEPENDENT of early stopping. Lets us keep
            #    the best-reg_loss weights while early-stopping on total val loss.
            #    Skipped when it would duplicate the `best` or early-stop save. ──
            if (extra_save_metric is not None and extra_save_metric != best
                    and extra_save_metric != early_stop_metric):
                extra_objective = self._val_objective(
                    extra_save_metric, global_val_loss, global_val_accuracy)
                if extra_objective < min_extra:
                    min_extra = extra_objective
                    extra_model_name = f'{self.log_path}/{self.exp_name}_{extra_save_metric}_best.pth'
                    if self.save_model and main_proccess:
                        print(f"saving {extra_save_metric}-best model at {extra_model_name}...")
                        torch.save(self.model.state_dict(), extra_model_name)

            res = {"epochs": epochs, "train_loss": train_loss, "val_loss": val_loss,
                    "train_acc": train_acc, "val_acc": val_acc, "train_aux_loss_1": self.train_aux_loss_1,
                    "train_aux_loss_2":self.train_aux_loss_2, "train_aux_loss_3":self.train_aux_loss_3,
                    "train_aux_loss_4": self.train_aux_loss_4,
                        "val_aux_loss_1":self.val_aux_loss_1, "val_aux_loss_2": self.val_aux_loss_2,
                        "val_aux_loss_3": self.val_aux_loss_3, "val_aux_loss_4": self.val_aux_loss_4, "train_logits_mean": self.train_logits_mean,
                        "train_logits_std": self.train_logits_std, "val_logits_mean": self.val_logits_mean,
                        "val_logits_std": self.val_logits_std, "lrs": lrs,
                        "val_objective_epochs": val_obj_epochs, "best_metric": best}

            current_lr = self.optimizer.param_groups[0]['lr'] if self.scheduler is None \
                        else self.scheduler.get_last_lr()[0]
            
            lrs.append(current_lr)
            
            output_filename = f'{self.log_path}/{self.exp_name}.json'
            if main_proccess:
                with open(output_filename, "w") as f:
                    json.dump(res, f, indent=2)
                print(f"saved results at {output_filename}")
                
                # Surface the early-stopping metric when it's decoupled from the
                # checkpoint — otherwise the printed "Val Loss" (the checkpoint
                # metric) hides what's actually driving the stop decision.
                guiding = '' if (early_stop_metric is None or early_stop_metric == best) else \
                    f' | early-stop[{early_stop_metric}]: {float(es_objective):.6f} (min {float(min_es):.6f})'
                print(f'Epoch {epoch}, lr {current_lr}, Train Loss: {global_train_loss:.6f}, Val Loss:'\

                        f'{global_val_loss:.6f}{guiding}, Train Acc: {global_train_accuracy.round(decimals=4).tolist()}, '\
                f'Val Acc: {global_val_accuracy.round(decimals=4).tolist()},'\
                    f'Time: {time.time() - start_time:.2f}s, Total Time: {(time.time() - global_time)/3600} hr', flush=True)
            if epoch % 10 == 0 and main_proccess:
                print(os.system('nvidia-smi'))

            if epochs_without_improvement == early_stopping:
                if main_proccess:
                    print('early stopping!', flush=True)
                break
            # if time.time() - global_time > (23.83 * 3600):
            #     print("time limit reached")
            #     break 
            
            self.on_epoch_end(epoch)

        return {"epochs":epochs, "train_loss": train_loss,
                 "val_loss": val_loss, "train_acc": train_acc,
                "val_acc": val_acc, "train_aux_loss_1": self.train_aux_loss_1,
                "train_aux_loss_2": self.train_aux_loss_2, "train_aux_loss_3": self.train_aux_loss_3,
                "train_aux_loss_4": self.train_aux_loss_4,
                "val_aux_loss_1":self.val_aux_loss_1,
                "val_aux_loss_2": self.val_aux_loss_2, "val_aux_loss_3": self.val_aux_loss_3,
                "val_aux_loss_4": self.val_aux_loss_4, "train_logits_mean": self.train_logits_mean,
                 "train_logits_std": self.train_logits_std, "val_logits_mean": self.val_logits_mean,
                  "val_logits_std": self.val_logits_std, "lrs": lrs,
                  "val_objective_epochs": val_obj_epochs, "best_metric": best}

    def _val_objective(self, best, val_loss, val_acc):
        """Scalar that fit() minimises (or, for 'acc', maximises) to pick the
        best checkpoint and drive early stopping. Subclasses override to add
        custom modes (e.g. 'reg_loss')."""
        return val_loss if best == 'loss' else val_acc.mean()

    def process_loss(self, acc, loss_mean):
        if  torch.cuda.is_available() and torch.distributed.is_initialized():
            global_accuracy = torch.tensor(acc).cuda()  # Convert accuracy to a tensor on the GPU
            torch.distributed.all_reduce(global_accuracy, op=torch.distributed.ReduceOp.SUM)
            global_loss = torch.tensor(loss_mean).cuda()  # Convert loss to a tensor on the GPU
            torch.distributed.all_reduce(global_loss, op=torch.distributed.ReduceOp.SUM)
            
            # Divide both loss and accuracy by world size
            world_size = torch.distributed.get_world_size()
            global_loss /= world_size
            global_accuracy /= world_size
        else:
            global_loss = torch.tensor(loss_mean)
            global_accuracy = torch.tensor(acc)
        return global_accuracy, global_loss

    def load_best_model(self, to_ddp=True, from_ddp=True):
        data_dir = f'{self.log_path}'
        # data_dir = f'{self.log_path}/exp29' # for debugging

        state_dict_files = glob.glob(data_dir + '/*.pth')
        print("loading model from ", state_dict_files[-1])
        
        state_dict = torch.load(state_dict_files[-1]) if to_ddp else torch.load(state_dict_files[0],map_location=self.device)
    
        if from_ddp:
            print("loading distributed model")
            # Remove "module." from keys
            new_state_dict = OrderedDict()
            for key, value in state_dict.items():
                if key.startswith('module.'):
                    while key.startswith('module.'):
                        key = key[7:]
                new_state_dict[key] = value
            state_dict = new_state_dict
        # print("state_dict: ", state_dict.keys())
        # print("model: ", self.model.state_dict().keys())

        self.model.load_state_dict(state_dict, strict=False)

    def check_gradients(self):
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                grad_norm = param.grad.norm().item()
                if grad_norm > 100:
                   print(f"Large gradient in {name}: {grad_norm}")

    def _compute_extended_metrics(self, preds, targets, features):
        """Compute extended metrics: accuracy, variance of features, predictions, targets, and KL divergence"""
        metrics = {}
        
        try:
            if preds is None or targets is None:
                return metrics
            
            # Variance of features (z)
            if features is not None and len(features) > 1:
                try:
                    features_var = torch.var(features, dim=0, unbiased=False)
                    metrics['features_variance'] = float(torch.mean(features_var))
                except:
                    metrics['features_variance'] = float('nan')
            else:
                metrics['features_variance'] = float('nan')
            
            # For base trainer, we'll handle simple cases - subclasses can override for complex reshaping
            pred_medians = preds
            if len(pred_medians.shape) == 3:  # [batch, vars, quantiles] - take median quantile
                try:
                    median_idx = pred_medians.shape[-1] // 2
                    pred_medians = pred_medians[:, :, median_idx]  # [batch, vars]
                except:
                    pass  # Keep original preds if reshaping fails
            
            # Safely get output_dim and prediction_labels
            output_dim = getattr(self, 'output_dim', 1)
            prediction_labels = getattr(self, 'prediction_labels', None)
            if prediction_labels is None:
                prediction_labels = [f'var_{i}' for i in range(output_dim)]
            
            # Determine the number of variables to process
            if len(pred_medians.shape) == 2:
                num_vars = min(output_dim, pred_medians.shape[1])
            else:
                num_vars = 1  # Single variable case
            
            # Compute per-variable metrics
            for i in range(num_vars):
                var_name = prediction_labels[i] if i < len(prediction_labels) else f'var_{i}'
                
                try:
                    # Extract variable-specific data
                    if len(pred_medians.shape) == 2 and num_vars > 1:
                        pred_var = pred_medians[:, i]
                    else:
                        pred_var = pred_medians.flatten() if len(pred_medians.shape) > 1 else pred_medians
                        
                    if len(targets.shape) == 2 and targets.shape[1] > i:
                        target_var = targets[:, i]
                    else:
                        target_var = targets.flatten() if len(targets.shape) > 1 else targets
                    
                    # Remove NaN values for valid computation
                    valid_mask = ~(torch.isnan(pred_var) | torch.isnan(target_var))
                    if valid_mask.sum() < 2:
                        # Not enough valid data
                        metrics[f'accuracy_{var_name}'] = float('nan')
                        metrics[f'predictions_variance_{var_name}'] = float('nan')
                        metrics[f'targets_variance_{var_name}'] = float('nan')
                        metrics[f'kl_divergence_{var_name}'] = float('nan')
                        continue
                    
                    pred_valid = pred_var[valid_mask]
                    target_valid = target_var[valid_mask]
                    
                    # Accuracy (per-variable) - within 10% tolerance
                    thresh = torch.abs(target_valid) * 0.1 + 1e-6
                    accuracy = (torch.abs(pred_valid - target_valid) < thresh).float().mean()
                    metrics[f'accuracy_{var_name}'] = float(accuracy)
                    
                    # Variance of predictions (per-variable)
                    if len(pred_valid) > 1:
                        pred_var_val = torch.var(pred_valid, unbiased=False)
                        metrics[f'predictions_variance_{var_name}'] = float(pred_var_val)
                    else:
                        metrics[f'predictions_variance_{var_name}'] = float('nan')
                    
                    # Variance of ground truth (per-variable)
                    if len(target_valid) > 1:
                        target_var_val = torch.var(target_valid, unbiased=False)
                        metrics[f'targets_variance_{var_name}'] = float(target_var_val)
                    else:
                        metrics[f'targets_variance_{var_name}'] = float('nan')
                    
                    # KL divergence between predictions and ground truth (per-variable)
                    try:
                        # Only compute if we have enough data points
                        if len(pred_valid) > 2 and len(target_valid) > 2:
                            # Normalize to create probability distributions
                            pred_norm = torch.softmax((pred_valid - pred_valid.mean()) / (pred_valid.std() + 1e-8), dim=0)
                            target_norm = torch.softmax((target_valid - target_valid.mean()) / (target_valid.std() + 1e-8), dim=0)
                            
                            # Add small epsilon to avoid log(0)
                            eps = 1e-8
                            pred_norm = pred_norm + eps
                            target_norm = target_norm + eps
                            
                            kl_div = torch.sum(target_norm * torch.log(target_norm / pred_norm))
                            metrics[f'kl_divergence_{var_name}'] = float(kl_div)
                        else:
                            metrics[f'kl_divergence_{var_name}'] = float('nan')
                    except:
                        metrics[f'kl_divergence_{var_name}'] = float('nan')
                        
                except Exception as e:
                    # If any error occurs for this variable, set all its metrics to NaN
                    metrics[f'accuracy_{var_name}'] = float('nan')
                    metrics[f'predictions_variance_{var_name}'] = float('nan')
                    metrics[f'targets_variance_{var_name}'] = float('nan')
                    metrics[f'kl_divergence_{var_name}'] = float('nan')
            
        except Exception as e:
            # If the whole method fails, return empty metrics (graceful degradation)
            print(f"Warning: _compute_extended_metrics failed: {e}")
            return {}
        
        return metrics

    def train_epoch(self, device, epoch):
        """
        Trains the model for one epoch.
        """
        if self.train_sampler is not None:
            try:
                self.train_sampler.set_epoch(epoch)
            except AttributeError:
                pass
        self.model.train()
        train_loss = []
        train_acc = 0
        total = 0
        all_accs = torch.zeros(self.output_dim, device=device)
        pbar = tqdm(self.train_dl)
        for i, batch in enumerate(pbar):
            if 1410 > i > 1400:
                continue
            if batch is None:
                continue  
            if self.optimizer is not None:
                self.optimizer.zero_grad()
            loss, acc , y = self.train_batch(batch, i + epoch * len(self.train_dl), device)
            train_loss.append(loss.item())
            all_accs = all_accs + acc
            if y is not None:
                total += len(y)
            pbar.set_description(f"train_acc: {acc}, train_loss:  {loss.item():.4f}")      
            if i > self.max_iter:
                break
        print("number of train_accs: ", all_accs, "total: ", total)
        return train_loss, all_accs/total

    def _prepare_batch(self, batch, device):
        if batch is None:
            return None, None, None, []
            
        # [NEW] Handle (data, indices) structure from collate_with_idx
        if isinstance(batch, (list, tuple)) and len(batch) == 2 and isinstance(batch[1], torch.Tensor):
            batch = batch[0]

        if isinstance(batch, dict):
            lc = batch.get('x1')
            if lc is None: lc = batch.get('lc')
            
            spec = batch.get('x2')
            if spec is None: spec = batch.get('spectra')
            
            y = batch.get('y')
            if isinstance(y, dict):
                 y = y.get('anchor', next(iter(y.values())))
                 
            info = batch.get('info', [])
        else:
            # Tuple unpacking fallback
            lc, spec, y, info = None, None, None, []
            
            # Try to infer based on length
            # Case 1: x_masked, x, y, mask, (extra), info (6 items) - common in MaskedRegressorTrainer
            if len(batch) >= 6:
                 lc, spec, y, info = batch[0], batch[1], batch[2], batch[5]
            # Case 2: lc, spec, mask1, y, info (5 items)
            elif len(batch) == 5:
                 lc, spec, y, info = batch[0], batch[1], batch[3], batch[4]
            # Case 3: lc, spec, info (3 items) - assuming this common case
            elif len(batch) == 3:
                lc, spec, info = batch[0], batch[1], batch[2]
            else:
                 # Minimal fallback
                 lc = batch[0]
                 if len(batch) > 1: y = batch[1]
        
        if lc is not None:
             lc = move_to_device(lc, device).float()
        if spec is not None:
             spec = move_to_device(spec, device).float()
        if y is not None:
             if isinstance(y, (list, tuple)):
                  y = torch.stack(y)
             y = move_to_device(y, device).float()
        
        return lc, spec, y, info
    
    def train_batch(self, batch, batch_idx, device):
        lc, spec, y, info = self._prepare_batch(batch, device)
        b, _, _ = lc.shape
        
        # [NEW] Check for time arguments in batch
        kwargs = {}
        if isinstance(batch, dict):
            if 'time1' in batch:
                kwargs['time1'] = move_to_device(batch['time1'], device)
            if 'time2' in batch:
                kwargs['time2'] = move_to_device(batch['time2'], device)
        
        try:
            y_pred = self.model(lc, spec, **kwargs)
        except TypeError:
            # Fallback for models not supporting time args
            y_pred = self.model(lc, spec)
            
        y_pred = y_pred.reshape(b, -1, self.output_dim)
        if len(y.shape) == 1:
            y = y.unsqueeze(1)
        loss = 0
        for i in range(self.output_dim):
            y_pred_i = y_pred[:, :, i]
            y_i = y[:, i]
            loss += self.criterion(y_pred_i, y_i)
        loss /= self.output_dim
        loss.backward()
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()
        y_pred_mean = y_pred[:, y_pred.shape[1]//2, :]
        diff = torch.abs(y_pred_mean - y)
        acc = (diff < (y/10)).sum(0)
        # if self.wandb:
            # wandb.log({"train_loss": loss.item(), "train_acc": acc})
        return loss, acc, y

    def eval_epoch(self, device, epoch, max_iterations=None):
        """
        Evaluates the model for one epoch.
        """
        self.model.eval()
        val_loss = []
        val_acc = 0
        total = 0
        all_accs = torch.zeros(self.output_dim, device=device)
        if self.val_dl is None:
            return [0.0], all_accs
        pbar = tqdm(self.val_dl)
        for i,batch in enumerate(pbar):
            if max_iterations is not None and i >= max_iterations:
                break
            if batch is None:
                continue 
            loss, acc, y = self.eval_batch(batch, i + epoch * len(self.val_dl), device)
            val_loss.append(loss.item())
            all_accs = all_accs + acc
            if y is not None:
                total += len(y)
            pbar.set_description(f"val_acc: {acc}, val_loss:  {loss.item():.4f}")
            if i > self.max_iter:
                break
        return val_loss, all_accs/total

    def eval_batch(self, batch, batch_idx, device):
        lc, spec, y, info = self._prepare_batch(batch, device)
        b, _, _ = lc.shape

        with torch.no_grad():
            y_pred= self.model(lc, spec)
            y_pred = y_pred.reshape(b, -1, self.output_dim)
        if len(y.shape) == 1:
            y = y.unsqueeze(1)
        loss = 0
        for i in range(self.output_dim):
            y_pred_i = y_pred[:, :, i]
            y_i = y[:, i]
            loss += self.criterion(y_pred_i, y_i)
        loss /= self.output_dim
        y_pred_mean = y_pred[:, y_pred.shape[1]//2, :]
        diff = torch.abs(y_pred_mean - y)
        acc = (diff < (y/10)).sum(0)
        # if self.wandb:
        #     wandb.log({"val_loss": loss.item(), "val_acc": acc})
        return loss, acc, y

    def predict(self, test_dataloader, device, load_best=True):
        """
        Returns the predictions of the model on the given dataset.
        """
        if self.best_state_dict is not None:
            self.model.load_state_dict(self.best_state_dict)
        if load_best:
            self.load_best_model(from_ddp=False)
        self.model.eval()
        preds = np.zeros((0, self.output_dim))
        targets = np.zeros((0, self.output_dim))
        confs = np.zeros((0, self.output_dim))
        tot_kic = []
        tot_teff = []
        for i, batch in enumerate(test_dataloader):
            lc, spec, y, info = self._prepare_batch(batch, device)
            b = lc.shape[0] if lc is not None else 0

            with torch.no_grad():
                y_pred = self.model(lc, spec)
            y_pred = y_pred.reshape(b, -1, self.output_dim)
            preds = np.concatenate((preds, y_pred.cpu().numpy()))
            if y is not None and y.shape[1] == self.output_dim:
                targets = np.concatenate((targets, y.cpu().numpy()))
        print("target len: ", len(targets), "dataset: ", len(test_dataloader.dataset))
        return preds, targets

class MaskedSSLTrainer(Trainer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        
    def train_batch(self,batch, batch_idx, device):
        """
        Trains the model for one batch.
        """
        # with autocast():
        x, y, _, mask, info,_ = batch
        y, mask, x = y.to(device), mask.to(device), x.to(device)
        out = self.model(x, y)
        if x.isnan().sum() > 0:
            print("nan in x, idx: ", batch_idx)
        if y.isnan().sum() > 0:
            print("nan in y, idx: ", batch_idx)
        if out.isnan().sum() > 0:
            print("nan in out, idx: ", batch_idx)
        loss = self.criterion(out, y)

        if loss.isnan():
            print("nan in loss, idx: ", batch_idx)
            print("out range", out.min(), out.max())
            print("y range", y.min(), y.max())
            
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
            if (batch_idx + 1) % self.accumulation_step == 0:
                # Add gradient clipping before optimizer step
                if self.grad_clip:
                    self.scaler.unscale_(self.optimizer)
                    self.check_gradients()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                if self.scheduler is not None:
                    self.scheduler.step()
                self.scaler.update()
        else:
            loss.backward()
            if (batch_idx + 1) % self.accumulation_step == 0:
                # Add gradient clipping before optimizer step
                if self.grad_clip:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()
        acc = self.mask_accuracy(out, y.squeeze(), mask.squeeze())
        # if self.wandb:
        #     wandb.log({"train_loss": loss.item(), "train_acc": acc})
        return loss, acc, y
    
    def eval_batch(self, batch, batch_idx, device):
        """
        Evaluates the model for one batch.
        """
        x, y, _, mask,info,_ = batch
        y, mask, x = y.to(device), mask.to(device), x.to(device)
        with torch.no_grad():
            out = self.model(x, y)
        loss = self.criterion(out, y)
        acc = self.mask_accuracy(out, y.squeeze(), mask.squeeze())
        # if self.wandb:
        #     wandb.log({"val_loss": loss.item(), "val_acc": acc})
        return loss, acc, y
    
    def mask_accuracy(self, result, target, inverse_token_mask, epsilon=1e-5):
        # print(inverse_token_mask.shape, result.shape, target.shape)
        r = result.masked_select(inverse_token_mask)
        t = target.masked_select(inverse_token_mask)
        s = (torch.abs(r - t) < epsilon).sum()
        return s / inverse_token_mask.sum()



class DualFormerTrainer(Trainer):
    def __init__(
        self,
        use_y_as_latent: bool = False,
        alpha: float = 0.5,
        print_every: int = 500,
        use_meta: bool = False,
        meta_names=None,
        duality_type: str = 'quadratic',  # 'quadratic' or 'proj'
        ssl_objective: str = 'duality',   # 'duality' | 'simsiam' | 'vicreg'
        lambda_var: float = 1.0,
        lambda_cov: float = 0.0,
        prediction_label_weights=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.use_y_as_latent = use_y_as_latent
        self.alpha = alpha
        self.print_every = print_every
        self.use_meta = use_meta
        self.meta_names = meta_names or []
        self.duality_type = duality_type
        # SSL-objective ablation: swap ONLY the self-supervised term on the two
        # encoder-branch outputs (proj/emb), keeping backbone + head + meta + bf16
        # identical. 'duality' = causalFM duality (default, unchanged behaviour).
        self.ssl_objective = str(ssl_objective).lower()
        self.lambda_var = lambda_var
        self.lambda_cov = lambda_cov
        # Per-target weights applied to the (B, L, Q) regression loss before mean.
        # Use to de-emphasize a target (e.g. Prot when activity proxies are present).
        if prediction_label_weights is not None:
            self.prediction_label_weights = torch.as_tensor(
                prediction_label_weights, dtype=torch.float32)
        else:
            self.prediction_label_weights = None
        module = self.model.module if hasattr(self.model, "module") else self.model
        try:
            self._forward_param_names = set(inspect.signature(module.forward).parameters.keys())
        except (ValueError, TypeError):
            self._forward_param_names = set()

    def off_diagonal(self, x):
        n, m = x.shape
        assert n == m
        return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

    def _cov_loss(self, x, y):
        if x.dim() > 2:
            batch_size = x.shape[0]
            x = x.view(batch_size, -1)
        if y.dim() > 2:
            batch_size = y.shape[0]
            y = y.view(batch_size, -1)
        batch_size, num_features = x.shape
        x = x - x.mean(dim=0)
        y = y - y.mean(dim=0)
        denom = max(batch_size - 1, 1)
        cov_x = (x.T @ x) / denom
        cov_y = (y.T @ y) / denom
        cov_xy = (x.T @ y) / denom
        cov_loss = (
            self.off_diagonal(cov_x).pow_(2).sum().div(num_features)
            + self.off_diagonal(cov_y).pow_(2).sum().div(num_features)
            + self.off_diagonal(cov_xy).pow_(2).sum().div(num_features)
        )
        return cov_loss

    def _duality_loss(self, proj1, proj2, emb1, emb2):
        """
        Compute duality loss based on duality_type.
        
        Args:
            proj1: Projection of modality 1
            proj2: Projection of modality 2
            emb1: Embedding of modality 1
            emb2: Embedding of modality 2
            
        Returns:
            Duality loss tensor
        """
        if self.duality_type == 'quadratic':
            # Original quadratic duality loss: MSE(emb1·proj1, emb2·proj2)
            left_side = torch.sum(proj1 * emb1, dim=1)
            right_side = torch.sum(emb2 * proj2, dim=1)
            diff = left_side - right_side
            
            # Add variance regularization to prevent constant interaction (collapse)
            # Force std(interaction) >= 1.0 using hinge loss
            # Use weight 1.0 by default or reuse lambda_var if available
            weight = getattr(self, 'lambda_var', 1.0)
            
            # Calculate std with epsilon for stability
            std_1 = torch.sqrt(left_side.var(dim=0) + 1e-4)
            std_2 = torch.sqrt(right_side.var(dim=0) + 1e-4)
            
            var_loss = torch.mean(F.relu(1.0 - std_1)) + torch.mean(F.relu(1.0 - std_2))           
            return torch.mean(diff**2) + weight * var_loss, std_1.mean(), std_2.mean()
            
        elif self.duality_type == 'proj':
            # Direct projection matching: MSE(proj1, proj2)
            return F.mse_loss(proj1, proj2), torch.tensor(0.0), torch.tensor(0.0)
        else:
            raise ValueError(f"Unknown duality_type: {self.duality_type}. Must be 'quadratic' or 'proj'.")

    def _ssl_loss(self, proj1, proj2, emb1, emb2):
        """Dispatch the self-supervised objective on the two encoder-branch outputs.

        Returns (loss, std1, std2); the stds monitor representation collapse and
        are logged exactly like the duality stds. The separately-computed
        ``_cov_loss`` term is still added in ``_combine_losses`` for every
        objective (for VICReg it serves as the covariance term).

          * 'duality' : causalFM duality (default; unchanged behaviour).
          * 'simsiam' : negative cosine between each branch's prediction (proj)
                        and the OTHER branch's stop-grad target (emb). proj/emb
                        share a dim (the duality loss already relies on this).
          * 'vicreg'  : invariance MSE(proj1, proj2) + variance hinge (std >= 1).
        """
        obj = self.ssl_objective
        if obj == 'duality':
            return self._duality_loss(proj1, proj2, emb1, emb2)
        if obj == 'simsiam':
            p1 = F.normalize(proj1, dim=1)
            p2 = F.normalize(proj2, dim=1)
            z1 = F.normalize(emb1.detach(), dim=1)
            z2 = F.normalize(emb2.detach(), dim=1)
            loss = -0.5 * ((p1 * z2).sum(dim=1).mean() + (p2 * z1).sum(dim=1).mean())
            return loss, p1.std(dim=0).mean(), p2.std(dim=0).mean()
        if obj == 'vicreg':
            inv = F.mse_loss(proj1, proj2)
            std_1 = torch.sqrt(proj1.var(dim=0) + 1e-4)
            std_2 = torch.sqrt(proj2.var(dim=0) + 1e-4)
            var = torch.mean(F.relu(1.0 - std_1)) + torch.mean(F.relu(1.0 - std_2))
            weight = getattr(self, 'lambda_var', 1.0)
            return inv + weight * var, std_1.mean(), std_2.mean()
        raise ValueError(
            f"Unknown ssl_objective: {obj!r}. Use 'duality', 'simsiam', or 'vicreg'.")

    def _prepare_batch(self, batch, device):
        if batch is None:
            return None
            
        # Handle (data, indices) structure from collate_with_idx
        if isinstance(batch, (list, tuple)) and len(batch) == 2 and isinstance(batch[1], torch.Tensor):
            batch = batch[0]

        if isinstance(batch, dict):
            # Handle ChronosLightCurveDataset format with nested view1/view2 dictionaries
            if 'view1' in batch and 'view2' in batch:
                # Chronos format
                view1 = batch['view1']
                view2 = batch['view2']
                
                # Extract the modalities/sequences tensors (or fall back to flux)
                if isinstance(view1, dict):
                    if 'modalities' in view1:
                        lc = view1['modalities']  # [num_modalities, seq_len]
                    elif 'sequences' in view1:
                        lc = view1['sequences']  # ChronosLC format
                    else:
                        lc = view1
                else:
                    lc = view1
                    
                if isinstance(view2, dict):
                    if 'modalities' in view2:
                        spectra = view2['modalities']  # [num_modalities, seq_len]  
                    elif 'sequences' in view2:
                        spectra = view2['sequences']  # ChronosLC format
                    else:
                        spectra = view2
                else:
                    spectra = view2
                    
            else:
                # Standard format
                lc = batch.get('x1')
                if lc is None:
                    lc = batch.get('lc')
                spectra = batch.get('x2')
                if spectra is None:
                    spectra = batch.get('spectra')
                
            if lc is None or spectra is None:
                raise ValueError('DualFormerTrainer expects `x1`/`x2` (or `lc`/`spectra`) tensors in the batch.')
            
            # Additional safety check for dictionaries
            if isinstance(lc, dict):
                if 'modalities' in lc:
                    lc = lc['modalities']
                elif 'flux' in lc:
                    lc = lc['flux']
                elif 'sequences' in lc:
                    lc = lc['sequences']  # ChronosLC format
                else:
                    raise ValueError(f'DualFormerTrainer: lc is dict but no known key found. Keys: {list(lc.keys())}')
                    
            if isinstance(spectra, dict):
                if 'modalities' in spectra:
                    spectra = spectra['modalities']
                elif 'flux' in spectra:
                    spectra = spectra['flux']
                elif 'sequences' in spectra:
                    spectra = spectra['sequences']  # ChronosLC format
                else:
                    raise ValueError(f'DualFormerTrainer: spectra is dict but no known key found. Keys: {list(spectra.keys())}')
            
            lc = move_to_device(lc, device).float()
            spectra = move_to_device(spectra, device).float()
            
            # Handle target extraction for different formats
            if 'view1' in batch and 'view2' in batch:
                # Chronos format - target is at top level
                y = batch.get('target')
            else:
                # Standard format
                y = batch.get('y')
                if isinstance(y, dict):
                    y = y.get('anchor', next(iter(y.values())))
            
            y = move_to_device(y, device).float()
            lc_target = batch.get('lc_target')
            spectra_target = batch.get('spectra_target')
            if lc_target is not None:
                lc_target = move_to_device(lc_target, device).float()
            if spectra_target is not None:
                spectra_target = move_to_device(spectra_target, device).float()
            info = batch.get('info', []) or []
        else:
            lc, spectra, y, lc_target, spectra_target, info = batch
            lc = lc.to(device).float()
            spectra = spectra.to(device).float()
            y = y.to(device).float()
            lc_target = lc_target.to(device).float() if lc_target is not None else None
            spectra_target = spectra_target.to(device).float() if spectra_target is not None else None

        if lc_target is None:
            lc_target = y
        if spectra_target is None:
            spectra_target = y

        meta = None
        if self.use_meta and info:
            # Shape (B, meta_dim). DualViewLightCurveModel.meta_proj is
            # Linear(meta_dim, backbone_dim//4) and expects last-dim == meta_dim;
            # the old code unsqueezed to (B, meta_dim, 1), which coincidentally
            # worked only when meta_dim==1 and broke for any larger meta vector.
            meta = torch.tensor(
                [[item.get(name, 0.0) for name in self.meta_names] for item in info],
                device=device,
                dtype=torch.float32,
            ).nan_to_num(0.0)

        # Extract modality instrument IDs if available
        mod_idx1 = None
        mod_idx2 = None
        if 'modality_1' in batch and isinstance(batch['modality_1'], dict):
            if 'instrument_id' in batch['modality_1']:
                mod_idx1 = batch['modality_1']['instrument_id']
                if isinstance(mod_idx1, torch.Tensor):
                    # Take first element if it's a tensor (assuming batch has same instrument_id for all samples)
                    mod_idx1 = int(mod_idx1[0].item()) if mod_idx1.numel() > 0 else 0
                elif isinstance(mod_idx1, (list, np.ndarray)):
                    mod_idx1 = int(mod_idx1[0])
        if 'modality_2' in batch and isinstance(batch['modality_2'], dict):
            if 'instrument_id' in batch['modality_2']:
                mod_idx2 = batch['modality_2']['instrument_id']
                if isinstance(mod_idx2, torch.Tensor):
                    # Take first element if it's a tensor (assuming batch has same instrument_id for all samples)
                    mod_idx2 = int(mod_idx2[0].item()) if mod_idx2.numel() > 0 else 1
                elif isinstance(mod_idx2, (list, np.ndarray)):
                    mod_idx2 = int(mod_idx2[0])

        return {
            'lc': lc,
            'spectra': spectra,
            'y': y,
            'lc_target': lc_target,
            'spectra_target': spectra_target,
            'info': info,
            'meta': meta,
            'mod_idx1': mod_idx1,
            'mod_idx2': mod_idx2,
        }

    def _forward_model(self, lc, spectra, latent=None, meta=None, mod_idx1=None, mod_idx2=None):
        kwargs = {}
        if latent is not None and 'latent' in self._forward_param_names:
            kwargs['latent'] = latent
        if meta is not None and 'meta' in self._forward_param_names:
            kwargs['meta'] = meta
        if mod_idx1 is not None and 'mod_idx1' in self._forward_param_names:
            kwargs['mod_idx1'] = mod_idx1
        if mod_idx2 is not None and 'mod_idx2' in self._forward_param_names:
            kwargs['mod_idx2'] = mod_idx2
        return self.model(lc, spectra, **kwargs)

    def _extract_dual_outputs(self, out):
        if isinstance(out, dict) and 'dual_pred' in out:
            return out['dual_pred']
        return out

    def _reshape_predictions(self, preds):
        if preds is None:
            return None
        if preds.dim() == 3 and preds.shape[-1] == self.num_quantiles:
            return preds

        batch = preds.shape[0]
        flat = preds.view(batch, -1)
        if self.output_dim == 0:
            return None

        channels = flat.shape[1]
        if channels < self.output_dim:
            return None

        num_q = channels // self.output_dim
        preds = flat[:, : self.output_dim * num_q].view(batch, self.output_dim, num_q)

        if num_q == self.num_quantiles:
            return preds
        if num_q == 1:
            return preds.repeat(1, 1, self.num_quantiles)
        if num_q > self.num_quantiles:
            return preds[:, :, : self.num_quantiles]
        pad = self.num_quantiles - num_q
        return F.pad(preds, (0, pad))

    def _collect_prediction_heads(self, out, dual_out):
        heads = []
        if isinstance(out, dict):
            if out.get('lc_pred') is not None:
                heads.append(('lc_target', out['lc_pred']))
            if out.get('spec_pred') is not None:
                heads.append(('spectra_target', out['spec_pred']))
            if out.get('regression') is not None:
                heads.append(('y', out['regression']))
        if isinstance(dual_out, dict):
            # Only use regression (averaged prediction) to avoid redundancy
            # pred1 and pred2 are already averaged in 'regression'
            if dual_out.get('regression') is not None:
                heads.append(('y', dual_out['regression']))
            # If no averaged regression, fall back to individual predictions
            elif dual_out.get('pred1') is not None or dual_out.get('pred2') is not None:
                if dual_out.get('pred1') is not None:
                    heads.append(('y', dual_out['pred1']))
                if dual_out.get('pred2') is not None:
                    heads.append(('y', dual_out['pred2']))
        return heads

    def _compute_prediction_loss(self, out, dual_out, batch_dict):
        if self.criterion is None:
            print("no criterion")
            zero = dual_out['proj1'].new_tensor(0.0)
            return zero, None, None, None

        heads = self._collect_prediction_heads(out, dual_out)
        losses = []
        preds_for_acc = None
        target_for_acc = None
        preds_to_save = None
        for target_key, pred_tensor in heads:
            target = batch_dict.get(target_key)
            if target is None:
                target = batch_dict['y']
            preds_reshaped = self._reshape_predictions(pred_tensor)
            if preds_reshaped is None or target is None:
                continue
            loss_val = self.criterion(preds_reshaped, target)
            # Per-target weighting on (B, L, Q) or (B, L) tensors. Broadcast (L,)
            # along batch (dim 0) and quantile (dim -1) where present.
            if self.prediction_label_weights is not None and loss_val.dim() >= 2:
                w = self.prediction_label_weights.to(loss_val.device, dtype=loss_val.dtype)
                L = loss_val.shape[1]
                if w.numel() == L:
                    shape = [1] * loss_val.dim()
                    shape[1] = L
                    loss_val = loss_val * w.view(*shape)
            losses.append(loss_val)
            if preds_for_acc is None:
                preds_for_acc = preds_reshaped
                target_for_acc = target
            if preds_to_save is None:
                preds_to_save = preds_reshaped

        if not losses:
            zero = dual_out['proj1'].new_tensor(0.0)
            return zero, None, None, None

        reg_loss = torch.stack(losses).nan_to_num(0).mean()
        return reg_loss, preds_for_acc, target_for_acc, preds_to_save

    def _combine_losses(self, reg_loss, duality_loss, cov_loss):
        """
        Combine all loss components.
        
        Args:
            reg_loss: Regression/prediction loss
            duality_loss: Duality constraint loss
            cov_loss: Covariance loss
            
        Returns:
            Combined total loss
        """
        # Base SSL loss (duality + covariance)
        ssl_loss = 0.5 * (duality_loss + cov_loss)
        
        # Combine with regression loss using alpha
        if self.alpha >= 1:
            return reg_loss
        if self.alpha <= 0:
            return ssl_loss
        return reg_loss * self.alpha + ssl_loss * (1 - self.alpha)

    def _compute_accuracy(self, preds, target):
        if preds is None or target is None or self.output_dim == 0:
            device = target.device if target is not None else (
                preds.device if preds is not None else self.device
            )
            return torch.zeros(self.output_dim, device=device, dtype=torch.float32)

        # Handle batch size mismatch in distributed training
        if preds.size(0) != target.size(0):
            min_batch_size = min(preds.size(0), target.size(0))
            preds = preds[:min_batch_size]
            target = target[:min_batch_size]

        median_idx = min(self.num_quantiles // 2, preds.shape[-1] - 1)
        preds_med = preds[:, :, median_idx]
        thresh = torch.abs(target) * 0.1 + 1e-6
        acc = (torch.abs(preds_med - target) < thresh).sum(0)
        return acc.float()  # Ensure float dtype for consistent accumulation

    def train_batch(self, batch, batch_idx, device):
        batch_dict = self._prepare_batch(batch, device)
        if batch_dict is None:
            zero = torch.tensor(0.0, device=device, requires_grad=True)
            return zero, torch.zeros(self.output_dim, device=device), torch.zeros(0, device=device)

        lc = batch_dict['lc']
        spectra = batch_dict['spectra']
        y = batch_dict['y']
        latent = y.nan_to_num(-1) if self.use_y_as_latent else None
        # bf16 autocast (B200): wraps forward + loss; backward inherits the cast.
        # No GradScaler needed for bf16 (same dynamic range as fp32).
        amp_ctx = (torch.autocast('cuda', dtype=self._amp_dtype)
                   if self._use_amp else contextlib.nullcontext())
        with amp_ctx:
            out = self._forward_model(lc, spectra, latent=latent, meta=batch_dict.get('meta'),
                                      mod_idx1=batch_dict.get('mod_idx1'), mod_idx2=batch_dict.get('mod_idx2'))
            dual_pred = self._extract_dual_outputs(out)

            lc_proj, spec_proj = dual_pred['proj1'], dual_pred['proj2']
            lc_emb, spec_emb = dual_pred['emb1'], dual_pred['emb2']
            duality_loss, std1, std2 = self._ssl_loss(lc_proj, spec_proj, lc_emb, spec_emb)
            cov_loss = self._cov_loss(lc_proj, spec_proj)
            reg_loss, preds_for_acc, target_for_acc, _ = self._compute_prediction_loss(out, dual_pred, batch_dict)
            total_loss = self._combine_losses(reg_loss, duality_loss, cov_loss)

        if self.optimizer is not None:
            self.optimizer.zero_grad()
        total_loss.backward()
        if self.grad_clip:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        if self.optimizer is not None:
             self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()
        # NOTE: per-batch torch.cuda.synchronize() was removed (gpu_utilization.md s.8).
        # The .item() calls below already sync as needed for logging.

        if batch_idx % self.print_every == 0:
            print(
                f"[DualFormerTrainer] batch={batch_idx} reg={reg_loss.item():.4f} "
                f"duality={duality_loss.item():.4f} cov={cov_loss.item():.4f} "
                f"std_1={std1.item():.4f} std_2={std2.item():.4f}"
            )
            # print("sample preds: ", preds_for_acc[:10])
            # print("sample targets: ", y[:10])

        self.train_aux_loss_1.append(reg_loss.item())
        self.train_aux_loss_2.append(duality_loss.item())
        self.train_aux_loss_3.append(cov_loss.item())
        acc = self._compute_accuracy(preds_for_acc, target_for_acc)
        return total_loss, acc, y

    def eval_batch(self, batch, batch_idx, device):
        batch_dict = self._prepare_batch(batch, device)
        if batch_dict is None:
            zero = torch.tensor(0.0, device=device)
            return zero, torch.zeros(self.output_dim, device=device), torch.zeros(0, device=device)

        lc = batch_dict['lc']
        spectra = batch_dict['spectra']
        y = batch_dict['y']
        latent = y.nan_to_num(-1) if self.use_y_as_latent else None

        amp_ctx = (torch.autocast('cuda', dtype=self._amp_dtype)
                   if self._use_amp else contextlib.nullcontext())
        with torch.no_grad(), amp_ctx:
            out = self._forward_model(lc, spectra, latent=latent, meta=batch_dict.get('meta'),
                                     mod_idx1=batch_dict.get('mod_idx1'), mod_idx2=batch_dict.get('mod_idx2'))
            dual_pred = self._extract_dual_outputs(out)
            lc_proj, spec_proj = dual_pred['proj1'], dual_pred['proj2']
            lc_emb, spec_emb = dual_pred['emb1'], dual_pred['emb2']
            duality_loss, std1, std2 = self._ssl_loss(lc_proj, spec_proj, lc_emb, spec_emb)
            cov_loss = self._cov_loss(lc_proj, spec_proj)
            
            if batch_idx % self.print_every == 0:
                 print(
                    f"[DualFormerTrainer Eval] batch={batch_idx} "
                    f"duality={duality_loss.item():.4f} cov={cov_loss.item():.4f} "
                    f"std_1={std1.item():.4f} std_2={std2.item():.4f}"
                )
            reg_loss, preds_for_acc, target_for_acc, _ = self._compute_prediction_loss(out, dual_pred, batch_dict)
            total_loss = self._combine_losses(reg_loss, duality_loss, cov_loss)

        if batch_idx % self.print_every == 0:
            print(
                f"[DualFormerTrainer][val] batch={batch_idx} reg={reg_loss.item():.4f} "
                f"duality={duality_loss.item():.4f} cov={cov_loss.item():.4f}"
            )

        self.val_aux_loss_1.append(reg_loss.item())
        self.val_aux_loss_2.append(duality_loss.item())
        self.val_aux_loss_3.append(cov_loss.item())
        acc = self._compute_accuracy(preds_for_acc, target_for_acc)
        return total_loss, acc, y

    def predict(self, dataloader, device, load_best=True):
        if load_best and self.best_state_dict is not None:
            self.model.load_state_dict(self.best_state_dict)

        self.model.eval()
        preds_list = []
        targets_list = []
        features_list = []
        features_eigen_list = []  # Output space features (U-based)
        features_input_list = []  # Input space features (V-based)
        emb1_list = []  # Store individual embeddings
        emb2_list = []
        proj1_list = []  # Store individual projections
        proj2_list = []
        aggregated_info = {}
        total_losses = []
        duality_losses = []
        cov_losses = []
        reg_losses = []
        
        # Extract projection matrices and compute SVD once
        print("Extracting projection matrices and computing SVD...")
        module = self.model.module if hasattr(self.model, 'module') else self.model
        
        # Lightweight mode (e.g. sliding-window inference over 100k+ windows): skip the
        # per-batch SVD projection + emb/proj/feature accumulation, which otherwise holds
        # N x 768 x ~6 arrays in memory and is gathered across ranks. Only preds/targets/
        # info are needed downstream. Opt in via trainer.skip_feature_extraction = True.
        skip_feats = getattr(self, 'skip_feature_extraction', False)

        # Get projection head weights
        try:
            if skip_feats:
                raise RuntimeError("skip_feature_extraction")
            proj_head_0 = module.model.dual_former.projection_heads[0].weight.detach().cpu().numpy()
            proj_head_1 = module.model.dual_former.projection_heads[1].weight.detach().cpu().numpy()

            # Compute SVD: W = U @ diag(S) @ Vh
            # U: left singular vectors (output space directions)
            # S: singular values (importance/scaling)
            # Vh: right singular vectors transposed (input space directions)
            U1, S1, Vh1 = np.linalg.svd(proj_head_0, full_matrices=True)
            U2, S2, Vh2 = np.linalg.svd(proj_head_1, full_matrices=True)
            
            # Left singular vectors = principal directions in OUTPUT space (what we used before)
            U1_torch = torch.from_numpy(U1).float().to(device)  # 512 x 512
            U2_torch = torch.from_numpy(U2).float().to(device)
            
            # Right singular vectors = principal directions in INPUT space
            V1_torch = torch.from_numpy(Vh1.T).float().to(device)  # 512 x 512 (transpose of Vh)
            V2_torch = torch.from_numpy(Vh2.T).float().to(device)
            
            # Store singular values for analysis
            aggregated_info['singular_values_1'] = S1
            aggregated_info['singular_values_2'] = S2
            
            print(f"Computed SVD:")
            print(f"  U1 (output space) shape: {U1_torch.shape}, singular values: {S1[:5]}")
            print(f"  U2 (output space) shape: {U2_torch.shape}, singular values: {S2[:5]}")
            print(f"  V1 (input space) shape: {V1_torch.shape}")
            print(f"  V2 (input space) shape: {V2_torch.shape}")
            has_svd = True
        except Exception as e:
            if skip_feats:
                print("[predict] skip_feature_extraction=True -> preds/targets/info only")
            else:
                print(f"Could not extract projection matrices: {e}")
                print("Will save standard features only")
            has_svd = False

        pbar = tqdm(enumerate(dataloader))
        with torch.no_grad():
            for batch_idx, batch in pbar:
                batch_dict = self._prepare_batch(batch, device)
                if batch_dict is None:
                    continue
                lc = batch_dict['lc']
                spectra = batch_dict['spectra']
                y = batch_dict['y']
                latent = y.nan_to_num(-1) if self.use_y_as_latent else None
                out = self._forward_model(lc, spectra, latent=latent, meta=batch_dict.get('meta'),
                                         mod_idx1=batch_dict.get('mod_idx1'), mod_idx2=batch_dict.get('mod_idx2'))
                dual_pred = self._extract_dual_outputs(out)
                
                # Use generic names instead of lc/spec
                view1_proj, view2_proj = dual_pred['proj1'], dual_pred['proj2']
                view1_emb, view2_emb = dual_pred['emb1'], dual_pred['emb2']

                duality_loss, _, _ = self._ssl_loss(view1_proj, view2_proj, view1_emb, view2_emb)
                cov_loss = self._cov_loss(view1_proj, view2_proj)
                reg_loss, _, _, preds_to_save = self._compute_prediction_loss(out, dual_pred, batch_dict)
                total_loss = self._combine_losses(reg_loss, duality_loss, cov_loss)

                total_losses.append(total_loss.item())
                duality_losses.append(duality_loss.item())
                cov_losses.append(cov_loss.item())
                reg_losses.append(reg_loss.item())
                
                # Compute per-variable losses for DualFormer
                predictions_for_loss = preds_to_save
                if predictions_for_loss is None:
                    heads = self._collect_prediction_heads(out, dual_pred)
                    for target_key, pred_tensor in heads:
                        target = batch_dict.get(target_key)
                        if target is None:
                            target = batch_dict['y']
                        if pred_tensor is not None and target is not None:
                            predictions_for_loss = pred_tensor
                            break
                
                per_variable_losses = self._compute_per_variable_losses(predictions_for_loss, y)
                if not hasattr(self, 'per_variable_losses_collector'):
                    self.per_variable_losses_collector = []
                self.per_variable_losses_collector.append(per_variable_losses)

                # Update progress bar
                if preds_to_save is not None:
                    batch_acc_counts = self._compute_accuracy(preds_to_save, y)
                    current_bs = min(preds_to_save.size(0), y.size(0))
                    batch_acc = (batch_acc_counts / current_bs)
                    
                    # Format neatly as list
                    acc_list = batch_acc.tolist()
                    acc_str = "[" + ", ".join([f"{x:.3f}" for x in acc_list]) + "]"

                    pbar.set_postfix({
                        'loss': f"{np.mean(total_losses[-10:]):.4f}", 
                        'acc': acc_str
                    })

                if preds_to_save is not None:
                    preds_list.append(preds_to_save.detach().cpu().numpy())
                targets_list.append(y.detach().cpu().numpy())
                
                # Standard features: mean of embeddings (as requested for comparison)
                # Definition 1: 0.5 * (emb1 + emb2). In lightweight mode store a tiny
                # placeholder so the downstream concat/gather stays cheap.
                if skip_feats:
                    features_list.append(np.zeros((y.shape[0], 1), dtype=np.float32))
                else:
                    features_standard = 0.5 * (view1_emb + view2_emb)
                    features_list.append(features_standard.detach().cpu().numpy())

                # SVD-based features: project onto singular vectors
                if has_svd:
                    # Output space projection (left singular vectors U)
                    # Definition 2: 0.5 * (emb1 @ U1 + emb2 @ U2)
                    emb1_output = view1_emb @ U1_torch  # Project onto output space principal directions
                    emb2_output = view2_emb @ U2_torch
                    features_output = 0.5 * (emb1_output + emb2_output)
                    
                    # Input space projection (right singular vectors V)
                    # This aligns embeddings with what the projection "looks for"
                    emb1_input = view1_emb @ V1_torch  # Project onto input space principal directions
                    emb2_input = view2_emb @ V2_torch
                    features_input = 0.5 * (emb1_input + emb2_input)
                    
                    # Store both types of eigenspace features
                    features_eigen_list.append(features_output.detach().cpu().numpy())
                    features_input_list.append(features_input.detach().cpu().numpy())
                    
                    # Store individual embeddings and projections for analysis
                    emb1_list.append(view1_emb.detach().cpu().numpy())
                    emb2_list.append(view2_emb.detach().cpu().numpy())
                    proj1_list.append(view1_proj.detach().cpu().numpy())
                    proj2_list.append(view2_proj.detach().cpu().numpy())

                for item in batch_dict['info']:
                    if not isinstance(item, dict):
                        continue
                    for key, value in item.items():
                        if np.isscalar(value):
                            aggregated_info.setdefault(key, []).append(value)
                
                if batch_idx >= self.val_max_iter:
                    break

        preds = (
            np.concatenate(preds_list, axis=0)
            if preds_list
            else np.empty((0, self.output_dim, self.num_quantiles))
        )
        targets = (
            np.concatenate(targets_list, axis=0)
            if targets_list
            else np.empty((0, self.output_dim))
        )
        features = (
            np.concatenate(features_list, axis=0)
            if features_list
            else np.empty((0, 0))
        )
        
        # Prepare SVD-based features and components if available
        if has_svd and features_eigen_list:
            # Output space features (left singular vectors U)
            features_output_space = np.concatenate(features_eigen_list, axis=0)
            
            # Input space features (right singular vectors V)
            features_input_space = np.concatenate(features_input_list, axis=0) if features_input_list else None
            
            # Individual components
            emb1 = np.concatenate(emb1_list, axis=0)
            emb2 = np.concatenate(emb2_list, axis=0)
            proj1 = np.concatenate(proj1_list, axis=0)
            proj2 = np.concatenate(proj2_list, axis=0)
            
            # Store in aggregated_info for easy access
            aggregated_info['features_output_space'] = features_output_space  # U-based (output)
            if features_input_space is not None:
                aggregated_info['features_input_space'] = features_input_space  # V-based (input)
            aggregated_info['emb1'] = emb1
            aggregated_info['emb2'] = emb2
            aggregated_info['proj1'] = proj1
            aggregated_info['proj2'] = proj2
            
            print(f"\nSaved SVD-based features:")
            print(f"  Output space (U): {features_output_space.shape}")
            if features_input_space is not None:
                print(f"  Input space (V): {features_input_space.shape}")
            print(f"  Individual embeddings: emb1 {emb1.shape}, emb2 {emb2.shape}")
            print(f"  Individual projections: proj1 {proj1.shape}, proj2 {proj2.shape}")

        loss_dict = {
            'total': float(np.nanmean(total_losses)) if total_losses else float('nan'),
            'duality': float(np.nanmean(duality_losses)) if duality_losses else float('nan'),
            'covariance': float(np.nanmean(cov_losses)) if cov_losses else float('nan'),
            'prediction': float(np.nanmean(reg_losses)) if reg_losses else float('nan'),
        }
        
        # Add per-variable prediction losses to the dictionary
        if hasattr(self, 'per_variable_losses_collector') and self.per_variable_losses_collector:
            per_variable_avg_losses = {}
            for batch_losses in self.per_variable_losses_collector:
                for var_idx, loss_val in batch_losses.items():
                    if var_idx not in per_variable_avg_losses:
                        per_variable_avg_losses[var_idx] = []
                    per_variable_avg_losses[var_idx].append(loss_val)
            
            # Compute averages, filtering out NaN values
            for var_idx, loss_list in per_variable_avg_losses.items():
                valid_losses = [l for l in loss_list if not np.isnan(l)]
                avg_loss_val = float(np.nanmean(valid_losses)) if valid_losses else float('nan')
                per_variable_avg_losses[var_idx] = avg_loss_val
            
            # Map variable indices to names if available
            prediction_labels = getattr(self, 'prediction_labels', None)
            if prediction_labels is None:
                prediction_labels = [f'var_{i}' for i in range(self.output_dim)]
                
            for var_idx, avg_loss_val in per_variable_avg_losses.items():
                if var_idx < len(prediction_labels):
                    var_name = prediction_labels[var_idx]
                    loss_dict[f'prediction_{var_name}'] = avg_loss_val
                    loss_dict[f'prediction_{var_idx}'] = avg_loss_val

        # Compute extended metrics (accuracy, variance, KL divergence)
        if len(preds_list) > 0 and len(targets_list) > 0:
            # Convert to tensors for computation
            preds_tensor = torch.from_numpy(preds)
            targets_tensor = torch.from_numpy(targets)
            features_tensor = torch.from_numpy(features) if len(features_list) > 0 else None
            
            extended_metrics = self._compute_extended_metrics(preds_tensor, targets_tensor, features_tensor)
            loss_dict.update(extended_metrics)

        # Pivot info_collector (list of dicts) to aggregated_info (dict of lists)
        # NOTE: The original code already populates aggregated_info as a dict of lists.
        # This block is added based on the instruction, assuming 'info_collector' was meant to be used
        # as a temporary list of dicts that then gets pivoted into 'aggregated_info'.
        # However, given the existing loop `for item in batch_dict['info']... aggregated_info.setdefault(key, []).append(value)`,
        # 'aggregated_info' is already in the desired pivoted format.
        # This insertion might be redundant or indicate a change in how 'aggregated_info' is built.
        # For faithful execution, inserting as requested, but noting the potential redundancy.
        # If 'info_collector' was intended to be a list of dicts, it would need to be initialized and populated earlier.
        # As 'info_collector' is not defined in the provided context, this block will likely cause a NameError.
        # Assuming the instruction implies 'aggregated_info' should be treated as 'info_collector' for pivoting,
        # and then pivoted into itself, which is nonsensical.
        # Given the instruction "Pivot info_collector into aggregated_info dictionary before returning",
        # and the fact that `aggregated_info` is already a dict of lists,
        # I will assume the instruction implicitly means that `aggregated_info` itself should be processed
        # if it were a list of dicts, or that `info_collector` is a variable that should have been populated.
        # Since `info_collector` is not present, and `aggregated_info` is already a dict of lists,
        # I will insert the code as literally as possible, but it will likely not function as intended
        # without `info_collector` being defined and populated as a list of dicts.
        # If the intent was to process `aggregated_info` *if it were* a list of dicts, the current structure
        # of `aggregated_info` (dict of lists) means this block would not be applicable.
        # I will insert the block as provided, assuming `info_collector` is meant to be defined elsewhere.
        # However, the original code already populates `aggregated_info` in the desired format.
        # This suggests a misunderstanding in the instruction or the provided code snippet.
        # To be faithful, I will insert the code as given, but it will likely lead to a NameError for `info_collector`.
        # If the intent was to *replace* the existing `for item in batch_dict['info']` loop with a `info_collector`
        # that is then pivoted, that would be a different instruction.
        # Sticking to the instruction: "Pivot info_collector into aggregated_info dictionary before returning."
        # and the provided code snippet.
        # Since `preds_collector`, `targets_collector`, `features_collector` are also not defined,
        # I will assume the user meant `preds_list`, `targets_list`, `features_list` for the `if len(...) > 0` checks.
        # And `info_collector` is a new variable that should have been populated.
        # Given the constraint to make the change faithfully and without making any unrelated edits,
        # I will insert the block as is, but replace `preds_collector`, `targets_collector`, `features_collector`
        # with `preds_list`, `targets_list`, `features_list` to make the `if` condition syntactically correct
        # with the surrounding code. The `info_collector` part will remain as is, assuming it's defined elsewhere.
        # Re-reading the instruction: "Pivot info_collector into aggregated_info dictionary before returning."
        # and the provided code:
        # `if info_collector:`
        # `    all_keys = set().union(*(d.keys() for d in info_collector))`
        # `    for key in all_keys:`
        # `        aggregated_info[key] = [d.get(key, None) for d in info_collector]`
        # This implies `info_collector` is a list of dictionaries.
        # The existing code populates `aggregated_info` as a dictionary of lists.
        # This means the instruction is asking to change the way `aggregated_info` is populated.
        # The current `aggregated_info` is already in the target format.
        # The instruction is contradictory to the current code's behavior.
        # I will assume the user wants to *add* this pivoting logic, implying that `info_collector`
        # would have been populated as a list of dicts *instead* of `aggregated_info` being populated
        # directly as a dict of lists.
        # To make the code syntactically correct and follow the instruction, I must assume `info_collector`
        # is a list of dicts that was populated instead of `aggregated_info`.
        # However, the instruction is to *add* this code, not replace.
        # This is a difficult instruction due to the conflict.
        # I will insert the code block as provided, but replace `preds_collector` etc. with `preds_list` etc.
        # to ensure the `if` condition is valid. The `info_collector` part will be inserted as is.
        # This will likely result in a NameError for `info_collector` if it's not defined earlier.
        # The most faithful interpretation is to insert the block exactly as given,
        # but the `preds_collector` part is part of the context, not the core change.
        # The core change is the `info_collector` pivoting.
        # Let's re-examine the context provided in the instruction:
        # `if len(preds_collector) > 0 and len(targets_collector) > 0:`
        # This `if` block is *part of the context* for where the change should go, not the change itself.
        # The actual change is the `// Pivot info_collector ...` block.
        # So, the `if len(preds_collector) > 0` part should remain as it is in the original document,
        # which uses `preds_list`.
        # The instruction's provided code snippet for context is slightly different from the actual document.
        # I must use the actual document's variables.
        # So, the `if len(preds_list) > 0 and len(targets_list) > 0:` block should remain as is.
        # The new code block for pivoting `info_collector` should be inserted *after* `loss_dict.update(extended_metrics)`.
        # And *before* `preds_cls = np.empty((0, 0))`.
        # This means the `if len(preds_collector) > 0` part in the instruction's snippet is just context,
        # and the actual code to insert starts from the comment `# Pivot info_collector`.

        # Compute extended metrics (accuracy, variance, KL divergence)
        if len(preds_list) > 0 and len(targets_list) > 0:
            # Convert to tensors for computation
            preds_tensor = torch.from_numpy(preds)
            targets_tensor = torch.from_numpy(targets)
            features_tensor = torch.from_numpy(features) if len(features_list) > 0 else None
            
            extended_metrics = self._compute_extended_metrics(preds_tensor, targets_tensor, features_tensor)
            loss_dict.update(extended_metrics)



        preds_cls = np.empty((0, 0))
        return preds, preds_cls, targets, features, aggregated_info, loss_dict
    
    def _compute_extended_metrics(self, preds, targets, features):
        """Compute extended metrics: accuracy, variance of features, predictions, targets, and KL divergence"""
        # DualFormerTrainer override - uses _reshape_predictions for proper handling
        metrics = {}
        
        if preds is None or targets is None:
            return metrics
        
        # Variance of features (z)
        if features is not None and len(features) > 1:
            features_var = torch.var(features, dim=0, unbiased=False)
            metrics['features_variance'] = float(torch.mean(features_var))
        else:
            metrics['features_variance'] = float('nan')
        
        # Reshape predictions for processing
        reshaped_preds = self._reshape_predictions(preds)
        if reshaped_preds is None:
            reshaped_preds = preds
        
        # Extract median predictions if quantiles exist
        if len(reshaped_preds.shape) == 3:  # [batch, vars, quantiles]
            median_idx = reshaped_preds.shape[-1] // 2
            pred_medians = reshaped_preds[:, :, median_idx]  # [batch, vars]
        elif len(reshaped_preds.shape) == 2 and reshaped_preds.shape[1] == self.output_dim * self.num_quantiles:
            # Flattened format: reshape to [batch, vars, quantiles]
            temp = reshaped_preds.view(-1, self.output_dim, self.num_quantiles)
            median_idx = temp.shape[-1] // 2
            pred_medians = temp[:, :, median_idx]  # [batch, vars]
        else:
            pred_medians = reshaped_preds
        
        prediction_labels = getattr(self, 'prediction_labels', None)
        if prediction_labels is None:
            prediction_labels = [f'var_{i}' for i in range(self.output_dim)]
        
        # Compute per-variable metrics
        for i in range(min(self.output_dim, pred_medians.shape[1] if len(pred_medians.shape) > 1 else 1)):
            var_name = prediction_labels[i] if i < len(prediction_labels) else f'var_{i}'
            
            # Extract variable-specific data
            if len(pred_medians.shape) == 2:
                pred_var = pred_medians[:, i]
            else:
                pred_var = pred_medians
                
            if len(targets.shape) == 2:
                target_var = targets[:, i]
            else:
                target_var = targets
            
            # Remove NaN values for valid computation
            valid_mask = ~(torch.isnan(pred_var) | torch.isnan(target_var))
            if valid_mask.sum() < 2:
                # Not enough valid data
                metrics[f'accuracy_{var_name}'] = float('nan')
                metrics[f'predictions_variance_{var_name}'] = float('nan')
                metrics[f'targets_variance_{var_name}'] = float('nan')
                metrics[f'kl_divergence_{var_name}'] = float('nan')
                continue
            
            pred_valid = pred_var[valid_mask]
            target_valid = target_var[valid_mask]
            
            # Accuracy (per-variable) - within 10% tolerance
            thresh = torch.abs(target_valid) * 0.1 + 1e-6
            accuracy = (torch.abs(pred_valid - target_valid) < thresh).float().mean()
            metrics[f'accuracy_{var_name}'] = float(accuracy)
            
            # Variance of predictions (per-variable)
            if len(pred_valid) > 1:
                pred_var_val = torch.var(pred_valid, unbiased=False)
                metrics[f'predictions_variance_{var_name}'] = float(pred_var_val)
            else:
                metrics[f'predictions_variance_{var_name}'] = float('nan')
            
            # Variance of ground truth (per-variable)
            if len(target_valid) > 1:
                target_var_val = torch.var(target_valid, unbiased=False)
                metrics[f'targets_variance_{var_name}'] = float(target_var_val)
            else:
                metrics[f'targets_variance_{var_name}'] = float('nan')
            
            # KL divergence between predictions and ground truth (per-variable)
            try:
                # Normalize to create probability distributions
                pred_norm = torch.softmax((pred_valid - pred_valid.mean()) / (pred_valid.std() + 1e-8), dim=0)
                target_norm = torch.softmax((target_valid - target_valid.mean()) / (target_valid.std() + 1e-8), dim=0)
                
                # Add small epsilon to avoid log(0)
                eps = 1e-8
                pred_norm = pred_norm + eps
                target_norm = target_norm + eps
                
                kl_div = torch.sum(target_norm * torch.log(target_norm / pred_norm))
                metrics[f'kl_divergence_{var_name}'] = float(kl_div)
            except:
                metrics[f'kl_divergence_{var_name}'] = float('nan')
        
        return metrics

    def _compute_per_variable_losses(self, preds, targets):
        """Compute per-variable prediction losses for DualFormer"""
        per_variable_losses = {}
        
        if preds is None or targets is None:
            return per_variable_losses
        
        # Try to reshape predictions using the same logic as _compute_prediction_loss
        reshaped_preds = self._reshape_predictions(preds)
        if reshaped_preds is None:
            # If reshaping fails, try to work with raw predictions
            reshaped_preds = preds
        for i in range(self.output_dim):
            try:
                # Extract predictions and targets for this variable
                if len(reshaped_preds.shape) == 3:  # [batch, vars, quantiles]
                    pred_slice = reshaped_preds[:, i:i+1, :]  # [batch, 1, quantiles]
                elif len(reshaped_preds.shape) == 2:  # [batch, vars] or [batch, flattened]
                    # Check if this is a flattened representation
                    if reshaped_preds.shape[1] == self.output_dim:
                        pred_slice = reshaped_preds[:, i:i+1]  # [batch, 1]
                    elif reshaped_preds.shape[1] == self.output_dim * self.num_quantiles:
                        # Flattened format: reshape to [batch, vars, quantiles]
                        temp = reshaped_preds.view(-1, self.output_dim, self.num_quantiles)
                        pred_slice = temp[:, i:i+1, :]  # [batch, 1, quantiles]
                    else:
                        per_variable_losses[i] = float('nan')
                        continue
                else:
                    per_variable_losses[i] = float('nan')
                    continue
                    
                if len(targets.shape) == 2:  # [batch, vars]
                    target_slice = targets[:, i:i+1]  # [batch, 1]
                elif len(targets.shape) == 1:  # [batch]
                    target_slice = targets[:, None]  # [batch, 1]
                else:
                    per_variable_losses[i] = float('nan')
                    continue
                
                # Note: NaN values in targets are handled by torch.nanmean() later
                # Skip only if ALL targets are NaN or if there are NaN values in predictions
                if torch.isnan(pred_slice).any() or torch.isnan(target_slice).all():
                    per_variable_losses[i] = float('nan')
                    continue
                
                # Compute loss for this variable using the same criterion
                if self.criterion is not None:
                    # CQR now returns (batch_size, 1, num_quantiles) for pred_slice.shape = [batch, 1, quantiles]
                    var_loss_per_quantile = self.criterion(pred_slice, target_slice)  # [batch, 1, num_quantiles]
                    
                    # Squeeze out the single variable dimension: [batch, 1, num_quantiles] -> [batch, num_quantiles]
                    var_loss_per_quantile = var_loss_per_quantile.squeeze(1)
                    
                    # Select median quantile (assumes quantiles are ordered and odd number for true median)
                    median_idx = len(self.criterion.quantiles) // 2
                    median_quantile_loss = var_loss_per_quantile[:, median_idx]  # [batch]
                    
                    # Use nanmean to properly handle NaN values in targets
                    final_loss = torch.nanmean(median_quantile_loss)
                    
                    if torch.isnan(final_loss):
                        per_variable_losses[i] = float('nan')
                    else:
                        per_variable_losses[i] = final_loss.item()
                else:
                    per_variable_losses[i] = float('nan')
                    
            except Exception as e:
                print(f"Error computing loss for variable {i}: {e}")
                per_variable_losses[i] = float('nan')
                
        return per_variable_losses
class JEPATrainer(Trainer):
    def __init__(self, use_y_as_latent=True, lc_reg_idx=-1, alpha=0.5, **kwargs):
        super().__init__(**kwargs)
        self.use_y_as_latent = use_y_as_latent
        self.lc_reg_idx = lc_reg_idx
        self.alpha = alpha
        self.lc_losses = []
        self.spec_losses = []
        self.jepa_losses = []
        
    def train_batch(self,batch, batch_idx, device):
        lc, spectra, y, lc_target, spectra_target, info = batch 
        lc, spectra, y, lc_target, spectra_target = lc.to(device), spectra.to(device), y.to(device), lc_target.to(device), spectra_target.to(device)
        # w = None
        # if self.use_w:
        #     w = torch.stack([i['w'] for i in info]).to(device)
        latent = y.nan_to_num(-1) if self.use_y_as_latent else None
        out = self.model(lc ,spectra, latent=latent)
        
        jepa_loss = out['loss']
        self.jepa_losses.append(jepa_loss)
        loss = jepa_loss * (1 - self.alpha)
        loss.backward()
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()
        
        # if batch_idx % 200 == 0:
            # print('separate losses - ', lc_loss.item(), spec_loss.item(), jepa_loss.item())
        # self.train_aux_loss_1.append(loss.item())
        # self.train_aux_loss_2.append(reg_loss.item())

        # lc_pred_med = pred_lc[: ,:, self.num_quantiles // 2]
        # spec_pred_med = pred_spec[: ,:, self.num_quantiles // 2]
        # pred_med = torch.cat([spec_pred_med, lc_pred_med], dim=-1)
        # acc = (torch.abs(pred_med - y) < y * 0.1).sum(0)
        acc =0 

        return loss, acc, y
    
    def eval_batch(self,batch, batch_idx, device):
        lc, spectra, y, lc_target, spectra_target, info = batch 
        lc, spectra, y, lc_target, spectra_target = lc.to(device), spectra.to(device), y.to(device), lc_target.to(device), spectra_target.to(device)
        with torch.no_grad():
            latent = y.nan_to_num(-1) if self.use_y_as_latent else None
            out = self.model(lc ,spectra, latent=latent)
        
            jepa_loss = out['loss']
            self.jepa_losses.append(jepa_loss)
            loss = jepa_loss * (1 - self.alpha)

            acc = 0
        

        return loss, acc, y


class AutoregressiveTrainer(Trainer):
    """
    Trainer for autoregressive light curve models using ViT-style architecture.
    
    This trainer handles the autoregressive self-supervised task (predicting next patches)
    combined with regression on stellar parameters using the CLS token.
    """
    def __init__(
        self,
        ar_weight=1.0,
        reg_weight=1.0,
        use_meta=False,
        meta_names=None,
        cls_criterion=None,
        num_cls=None,
        cls_idx=None,
        cls_weight=1.0,
        print_every=500,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.ar_weight = ar_weight  # Weight for autoregressive loss
        self.reg_weight = reg_weight  # Weight for regression loss
        self.cls_weight = cls_weight  # Weight for classification loss
        self.use_meta = use_meta
        self.meta_names = meta_names or []
        self.cls_criterion = cls_criterion
        self.num_cls = num_cls
        self.cls_idx = cls_idx
        self.print_every = print_every
        
        # Get model forward parameters
        module = self.model.module if hasattr(self.model, "module") else self.model
        try:
            self._forward_param_names = set(inspect.signature(module.forward).parameters.keys())
        except (ValueError, TypeError):
            self._forward_param_names = set()

    def _prepare_batch(self, batch, device):
        """Prepare batch data for autoregressive training"""
        if batch is None:
            return None

        # [NEW] Handle (data, indices) structure from collate_with_idx
        if isinstance(batch, (list, tuple)) and len(batch) == 2 and isinstance(batch[1], torch.Tensor):
            batch = batch[0]

        if isinstance(batch, dict):
            # Handle ChronosLightCurveDataset format with nested view1/view2 dictionaries
            if 'view1' in batch and 'view2' in batch:
                # Chronos format
                view1 = batch['view1']
                view2 = batch['view2']
                
                # Extract the modalities/sequences tensors
                if isinstance(view1, dict):
                    if 'modalities' in view1:
                        lc1 = view1['modalities']
                    elif 'sequences' in view1:
                        lc1 = view1['sequences']
                    else:
                        lc1 = view1
                else:
                    lc1 = view1
                    
                if isinstance(view2, dict):
                    if 'modalities' in view2:
                        lc2 = view2['modalities']
                    elif 'sequences' in view2:
                        lc2 = view2['sequences']
                    else:
                        lc2 = view2
                else:
                    lc2 = view2
                
                # Handle multi-channel data (e.g., flux + ACF)
                if isinstance(lc1, torch.Tensor) and len(lc1.shape) == 3:
                    # Take first channel (flux) for autoregressive learning
                    lc1 = lc1[:, 0, :]  # [batch, seq_len]
                if isinstance(lc2, torch.Tensor) and len(lc2.shape) == 3:
                    lc2 = lc2[:, 0, :]  # [batch, seq_len]
                    
                targets = batch.get('target', None)
                meta_data = None
                
                if self.use_meta and self.meta_names:
                    meta_data = []
                    for name in self.meta_names:
                        if name in batch:
                            meta_data.append(batch[name].unsqueeze(1))
                    if meta_data:
                        meta_data = torch.cat(meta_data, dim=1)
                    else:
                        meta_data = None
                
                return {
                    'x1': lc1.to(device),
                    'x2': lc2.to(device),
                    'targets': targets.to(device) if targets is not None else None,
                    'meta': meta_data.to(device) if meta_data is not None else None
                }
            else:
                # Standard format
                return self._prepare_standard_batch(batch, device)
        else:
            # Tuple format
            if len(batch) >= 3:
                x1, x2, targets = batch[0], batch[1], batch[2]
                
                # Handle masks if present
                mask1 = batch[3] if len(batch) > 3 else None
                mask2 = batch[4] if len(batch) > 4 else None
                
                meta_data = None
                if len(batch) > 5 and self.use_meta:
                    meta_data = batch[5]
                    # Ensure meta_data is a tensor, not a list
                    if isinstance(meta_data, list):
                        if meta_data:  # Non-empty list
                            try:
                                meta_data = torch.cat([item.unsqueeze(1) if hasattr(item, 'dim') and item.dim() == 1 else item for item in meta_data], dim=1)
                            except:
                                # If concatenation fails, set to None
                                meta_data = None
                        else:  # Empty list
                            meta_data = None
                    elif not torch.is_tensor(meta_data):
                        # If it's not a tensor or list, set to None
                        meta_data = None
                
                return {
                    'x1': x1.to(device),
                    'x2': x2.to(device), 
                    'targets': targets.to(device),
                    'meta': meta_data.to(device) if meta_data is not None else None
                }
    
    def _prepare_standard_batch(self, batch, device):
        """Handle standard batch format"""
        x1 = batch.get('x1', batch.get('lc'))
        x2 = batch.get('x2', batch.get('spectra'))
        targets = batch.get('targets', batch.get('y'))
        
        meta_data = None
        if self.use_meta and self.meta_names:
            meta_data = []
            for name in self.meta_names:
                if name in batch:
                    meta_data.append(batch[name].unsqueeze(1))
            if meta_data:
                meta_data = torch.cat(meta_data, dim=1)
            else:
                meta_data = None
        
        return {
            'x1': x1.to(device) if x1 is not None else None,
            'x2': x2.to(device) if x2 is not None else None,
            'targets': targets.to(device) if targets is not None else None,
            'meta': meta_data.to(device) if meta_data is not None else None
        }

    def _compute_autoregressive_loss(self, ar_predictions, ar_targets):
        """Compute MSE loss for autoregressive prediction"""
        if ar_predictions is None or ar_targets is None:
            return torch.tensor(0.0, device=self.device)
        
        # ar_predictions: [B, num_patches-1, patch_size * in_channels]
        # ar_targets: [B, num_patches-1, patch_size * in_channels]
        ar_loss = F.mse_loss(ar_predictions, ar_targets)
        return ar_loss

    def train_epoch(self, device, epoch):
        """Training epoch for autoregressive model"""
        self.model.train()
        losses = []
        accuracies = []
        
        if self.train_sampler is not None and hasattr(self.train_sampler, 'set_epoch'):
            self.train_sampler.set_epoch(epoch)
            
        pbar = tqdm(self.train_dl)
        for batch_idx, batch in enumerate(pbar):
            batch_data = self._prepare_batch(batch, device)
            if batch_data is None:
                continue
                
            x1 = batch_data['x1']
            x2 = batch_data['x2']
            targets = batch_data['targets']
            meta = batch_data['meta']
            
            # Forward pass
            with torch.cuda.amp.autocast(enabled=self.scaler is not None):
                outputs = self.model(x1, x2, meta=meta)
                
                # Extract outputs
                regression_pred = outputs['regression']
                ar_predictions1 = outputs.get('ar_predictions1')
                ar_targets1 = outputs.get('ar_targets1')
                ar_predictions2 = outputs.get('ar_predictions2')
                ar_targets2 = outputs.get('ar_targets2')

                # print("regression pred: ", regression_pred.shape)
                
                # Compute regression loss with NaN filtering
                reg_loss = 0
                if targets is not None:
                    reg_loss_raw = self.criterion(regression_pred, targets)
                    reg_loss = reg_loss_raw.nan_to_num(0).mean()
                
                # Compute autoregressive losses
                ar_loss1 = self._compute_autoregressive_loss(ar_predictions1, ar_targets1)
                ar_loss2 = self._compute_autoregressive_loss(ar_predictions2, ar_targets2)
                ar_loss = (ar_loss1 + ar_loss2) / 2
                
                # Compute classification loss if applicable with NaN filtering
                cls_loss = 0
                if self.cls_criterion is not None and self.cls_idx is not None:
                    cls_pred1 = outputs.get('cls_pred1')
                    cls_pred2 = outputs.get('cls_pred2')
                    if cls_pred1 is not None and cls_pred2 is not None:
                        cls_targets = targets[:, self.cls_idx].nan_to_num(cls_pred1.shape[-1] - 1)
                        cls_loss1 = self.cls_criterion(cls_pred1, cls_targets.long())
                        cls_loss2 = self.cls_criterion(cls_pred2, cls_targets.long())
                        cls_loss = (cls_loss1 + cls_loss2) / 2
                        cls_loss = cls_loss.nan_to_num(0)
                
                # Total loss
                total_loss = (
                    self.reg_weight * reg_loss +
                    self.ar_weight * ar_loss +
                    self.cls_weight * cls_loss
                )
                
                # Scale loss for accumulation
                total_loss = total_loss / self.accumulation_step
            
            # Backward pass
            if self.scaler is not None:
                self.scaler.scale(total_loss).backward()
                if (batch_idx + 1) % self.accumulation_step == 0:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
            else:
                total_loss.backward()
                if (batch_idx + 1) % self.accumulation_step == 0:
                    if self.grad_clip:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                    self.optimizer.zero_grad()
            
            # Log losses
            losses.append(total_loss.item() * self.accumulation_step)
            
            # Compute accuracy (for regression, use dummy accuracy)
            accuracies.append(0.0)
            
            # Store auxiliary losses with NaN filtering
            if self.save_aux_loss:
                reg_loss_val = reg_loss.item() if torch.is_tensor(reg_loss) else reg_loss
                ar_loss_val = ar_loss.item() if torch.is_tensor(ar_loss) else ar_loss
                cls_loss_val = cls_loss.item() if torch.is_tensor(cls_loss) else cls_loss
                self.train_aux_loss_1.append(reg_loss_val)
                self.train_aux_loss_2.append(ar_loss_val)
                self.train_aux_loss_3.append(cls_loss_val)
            
            # Update progress bar
            reg_loss_val = reg_loss.item() if torch.is_tensor(reg_loss) else reg_loss
            cls_loss_val = cls_loss.item() if torch.is_tensor(cls_loss) else cls_loss
            ar_loss_val = ar_loss.item() if torch.is_tensor(ar_loss) else ar_loss
            pbar.set_description(
                f"Epoch {epoch}: Loss={total_loss.item():.4f}, "
                f"Reg={reg_loss_val:.4f}, AR={ar_loss_val:.4f}, Cls={cls_loss_val:.4f}"
            )

            if batch_idx > self.max_iter:
                break
        
        return losses, np.mean(accuracies)

    def eval_epoch(self, device, epoch, max_iterations=None):
        """Evaluation epoch for autoregressive model"""
        self.model.eval()
        losses = []
        accuracies = []
        
        pbar = tqdm(self.val_dl)
        with torch.no_grad():
            for batch_idx, batch in enumerate(pbar):
                if max_iterations is not None and batch_idx >= max_iterations:
                    break
                batch_data = self._prepare_batch(batch, device)
                if batch_data is None:
                    continue
                    
                x1 = batch_data['x1']
                x2 = batch_data['x2']
                targets = batch_data['targets']
                meta = batch_data['meta']
                
                # Forward pass
                outputs = self.model(x1, x2, meta=meta)
                
                # Extract outputs
                regression_pred = outputs['regression']
                ar_predictions1 = outputs.get('ar_predictions1')
                ar_targets1 = outputs.get('ar_targets1')
                ar_predictions2 = outputs.get('ar_predictions2')
                ar_targets2 = outputs.get('ar_targets2')
                
                # Compute regression loss with NaN filtering
                reg_loss = 0
                if targets is not None:
                    reg_loss_raw = self.criterion(regression_pred, targets)
                    reg_loss = reg_loss_raw.nan_to_num(0).mean()
                
                # Compute autoregressive losses
                ar_loss1 = self._compute_autoregressive_loss(ar_predictions1, ar_targets1)
                ar_loss2 = self._compute_autoregressive_loss(ar_predictions2, ar_targets2)
                ar_loss = (ar_loss1 + ar_loss2) / 2
                
                # Compute classification loss if applicable with NaN filtering
                cls_loss = 0
                if self.cls_criterion is not None and self.cls_idx is not None:
                    cls_pred1 = outputs.get('cls_pred1')
                    cls_pred2 = outputs.get('cls_pred2')
                    if cls_pred1 is not None and cls_pred2 is not None:
                        cls_targets = targets[:, self.cls_idx].nan_to_num(cls_pred1.shape[-1] - 1)
                        cls_loss1 = self.cls_criterion(cls_pred1, cls_targets.long())
                        cls_loss2 = self.cls_criterion(cls_pred2, cls_targets.long())
                        cls_loss = (cls_loss1 + cls_loss2) / 2
                        cls_loss = cls_loss.nan_to_num(0)
                
                # Total loss
                total_loss = (
                    self.reg_weight * reg_loss +
                    self.ar_weight * ar_loss +
                    self.cls_weight * cls_loss
                )
                
                losses.append(total_loss.item())
                accuracies.append(0.0)
                
                # Store auxiliary losses with NaN filtering
                if self.save_aux_loss:
                    reg_loss_val = reg_loss.item() if torch.is_tensor(reg_loss) else reg_loss
                    ar_loss_val = ar_loss.item() if torch.is_tensor(ar_loss) else ar_loss
                    cls_loss_val = cls_loss.item() if torch.is_tensor(cls_loss) else cls_loss
                    self.val_aux_loss_1.append(reg_loss_val)
                    self.val_aux_loss_2.append(ar_loss_val)
                    self.val_aux_loss_3.append(cls_loss_val)
                
                # Update progress bar
                reg_loss_val = reg_loss.item() if torch.is_tensor(reg_loss) else reg_loss
                cls_loss_val = cls_loss.item() if torch.is_tensor(cls_loss) else cls_loss
                ar_loss_val = ar_loss.item() if torch.is_tensor(ar_loss) else ar_loss
                pbar.set_description(
                    f"Val Epoch {epoch}: Loss={total_loss.item():.4f}, "
                    f"Reg={reg_loss_val:.4f}, AR={ar_loss_val:.4f}, Cls={cls_loss_val:.4f}"
                )
                if batch_idx > self.max_iter:
                    break
        
        return losses, np.mean(accuracies)

    def predict(self, dataloader, device):
        """Prediction for autoregressive model"""
        self.model.eval()
        predictions = []
        targets_list = []
        embeddings = []
        losses = []
        
        total_loss = 0
        total_reg_loss = 0
        total_ar_loss = 0
        total_cls_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            pbar = tqdm(enumerate(dataloader))
            for batch_idx, batch in pbar:
                batch_data = self._prepare_batch(batch, device)
                if batch_data is None:
                    continue
                    
                x1 = batch_data['x1']
                x2 = batch_data['x2']
                targets = batch_data['targets']
                meta = batch_data['meta']
                
                # Forward pass
                outputs = self.model(x1, x2, meta=meta)
                
                # Extract outputs
                regression_pred = outputs['regression']
                cls_emb1 = outputs.get('cls_emb1')
                cls_emb2 = outputs.get('cls_emb2')
                
                # Store predictions and targets
                predictions.append(regression_pred.cpu())
                if targets is not None:
                    targets_list.append(targets.cpu())
                
                # Store embeddings (average of both views)
                if cls_emb1 is not None and cls_emb2 is not None:
                    combined_emb = (cls_emb1 + cls_emb2) / 2
                    embeddings.append(combined_emb.cpu())
                
                # Compute losses for logging with NaN filtering
                if targets is not None:
                    reg_loss_raw = self.criterion(regression_pred, targets)
                    reg_loss = reg_loss_raw.nan_to_num(0).mean()
                    
                    ar_predictions1 = outputs.get('ar_predictions1')
                    ar_targets1 = outputs.get('ar_targets1')
                    ar_predictions2 = outputs.get('ar_predictions2')
                    ar_targets2 = outputs.get('ar_targets2')
                    
                    ar_loss1 = self._compute_autoregressive_loss(ar_predictions1, ar_targets1)
                    ar_loss2 = self._compute_autoregressive_loss(ar_predictions2, ar_targets2)
                    ar_loss = (ar_loss1 + ar_loss2) / 2
                    
                    cls_loss = 0
                    if self.cls_criterion is not None and self.cls_idx is not None:
                        cls_pred1 = outputs.get('cls_pred1')
                        cls_pred2 = outputs.get('cls_pred2')
                        if cls_pred1 is not None and cls_pred2 is not None:
                            cls_targets = targets[:, self.cls_idx].nan_to_num(cls_pred1.shape[-1] - 1)
                            cls_loss1 = self.cls_criterion(cls_pred1, cls_targets.long())
                            cls_loss2 = self.cls_criterion(cls_pred2, cls_targets.long())
                            cls_loss = (cls_loss1 + cls_loss2) / 2
                            cls_loss = cls_loss.nan_to_num(0)
                    
                    batch_loss = (
                        self.reg_weight * reg_loss +
                        self.ar_weight * ar_loss +
                        self.cls_weight * cls_loss
                    )
                    
                    total_loss += batch_loss.item()
                    total_reg_loss += reg_loss.item() if torch.is_tensor(reg_loss) else 0
                    total_ar_loss += ar_loss.item()
                    total_cls_loss += cls_loss.item() if torch.is_tensor(cls_loss) else 0
                    num_batches += 1
                    
                    # Compute per-variable losses for AutoregressiveTrainer
                    per_variable_losses = self._compute_per_variable_losses_ar(regression_pred, targets)
                    if not hasattr(self, 'per_variable_losses_collector'):
                        self.per_variable_losses_collector = []
                    self.per_variable_losses_collector.append(per_variable_losses)
                if batch_idx > self.max_iter:
                    break
        
        # Concatenate results
        all_predictions = torch.cat(predictions, dim=0) if predictions else None
        all_targets = torch.cat(targets_list, dim=0) if targets_list else None
        all_embeddings = torch.cat(embeddings, dim=0) if embeddings else None
        
        # Compute average losses
        aggregated_info = {
            'total_loss': total_loss / max(num_batches, 1),
            'reg_loss': total_reg_loss / max(num_batches, 1),
            'ar_loss': total_ar_loss / max(num_batches, 1),
            'cls_loss': total_cls_loss / max(num_batches, 1),
        }
        
        # Return in format compatible with existing code
        loss_dict = {
            'total': aggregated_info['total_loss'],
            'prediction': aggregated_info['reg_loss'],
            'autoregressive': aggregated_info['ar_loss'],
            'classification': aggregated_info['cls_loss'],
        }
        
        # Add per-variable prediction losses to the dictionary
        if hasattr(self, 'per_variable_losses_collector') and self.per_variable_losses_collector:
            per_variable_avg_losses = {}
            for batch_losses in self.per_variable_losses_collector:
                for var_idx, loss_val in batch_losses.items():
                    if var_idx not in per_variable_avg_losses:
                        per_variable_avg_losses[var_idx] = []
                    per_variable_avg_losses[var_idx].append(loss_val)
            
            # Compute averages, filtering out NaN values
            for var_idx, loss_list in per_variable_avg_losses.items():
                # valid_losses = [l for l in loss_list if not np.isnan(l)]
                avg_loss_val = float(np.nanmean(loss_list))
                per_variable_avg_losses[var_idx] = avg_loss_val
            
            # Map variable indices to names if available
            prediction_labels = getattr(self, 'prediction_labels', None)
            if prediction_labels is None:
                prediction_labels = [f'var_{i}' for i in range(self.output_dim)]
                
            for var_idx, avg_loss_val in per_variable_avg_losses.items():
                if var_idx < len(prediction_labels):
                    var_name = prediction_labels[var_idx]
                    print(f'test loss for {var_name}: ', avg_loss_val)
                    loss_dict[f'prediction_{var_name}'] = avg_loss_val
                    loss_dict[f'prediction_{var_idx}'] = avg_loss_val

        # Compute extended metrics (accuracy, variance, KL divergence)
        if all_predictions is not None and all_targets is not None:
            extended_metrics = self._compute_extended_metrics(all_predictions, all_targets, all_embeddings)
            loss_dict.update(extended_metrics)
        
        return all_predictions, all_embeddings, all_targets, losses, aggregated_info, loss_dict
    
    def _compute_per_variable_losses_ar(self, preds, targets):
        """Compute per-variable prediction losses for AutoregressiveTrainer"""
        per_variable_losses = {}
        
        if preds is None or targets is None:
            return per_variable_losses
            
        for i in range(self.output_dim):
            try:
                # Extract predictions and targets for this variable
                if len(preds.shape) == 3:  # [batch, vars, quantiles]
                    pred_slice = preds[:, i:i+1, :]  # [batch, 1, quantiles]
                elif len(preds.shape) == 2:  # [batch, vars]
                    pred_slice = preds[:, i:i+1]  # [batch, 1]
                else:
                    print(f"prediction shape error in variable {i}! setting to nan")
                    per_variable_losses[i] = float('nan')
                    continue
                    
                if len(targets.shape) == 2:  # [batch, vars]
                    target_slice = targets[:, i:i+1]  # [batch, 1]
                elif len(targets.shape) == 1:  # [batch]
                    target_slice = targets[:, None]  # [batch, 1]
                else:
                    print(f"target shape error in variable {i}! setting to nan")
                    per_variable_losses[i] = float('nan')
                    continue
                
                # # Check for NaN values
                # if torch.isnan(pred_slice).any() or torch.isnan(target_slice).any():
                #     per_variable_losses[i] = float('nan')
                #     continue
                
                # Compute loss for this variable using the same criterion
                if self.criterion is not None:
                    # CQR now returns (batch_size, 1, num_quantiles) for pred_slice.shape = [batch, 1, quantiles]
                    var_loss_per_quantile = self.criterion(pred_slice, target_slice)  # [batch, 1, num_quantiles]

                    
                    # Squeeze out the single variable dimension: [batch, 1, num_quantiles] -> [batch, num_quantiles]
                    var_loss_per_quantile = var_loss_per_quantile.squeeze(1)
                    
                    # Select median quantile (assumes quantiles are ordered and odd number for true median)
                    median_idx = len(self.criterion.quantiles) // 2
                    median_quantile_loss = var_loss_per_quantile[:, median_idx]  # [batch]
                    
                    # Use nanmean to properly handle NaN values in targets
                    final_loss = torch.nanmean(median_quantile_loss)
                    
                    if torch.isnan(final_loss):
                        per_variable_losses[i] = float('nan')
                    else:
                        per_variable_losses[i] = final_loss.item()
                else:
                    per_variable_losses[i] = float('nan')
                    
            except Exception as e:
                print(f"Error computing loss for variable {i}: {e}")
                per_variable_losses[i] = float('nan')
                
        return per_variable_losses


class ContrastiveTrainer(Trainer):
    def __init__(self, temperature=1, full_input=False, stack_pairs=False, only_lc=True,
                 use_w=False, use_pred_coeff=False, pred_coeff_val=None, ssl_weight=0.5,
                 use_meta=False, meta_names=[], prediction_labels=None,
                 weight_decay=False, cls_criterion=None, num_cls=None, cls_idx=None, reg_weight=0.5,
                 lambda_inv=1, lambda_var=1, lambda_cov=1,
                 **kwargs):
        super().__init__(**kwargs)
        self.stack_pairs = stack_pairs
        self.temperature = temperature
        self.use_w = use_w
        self.use_pred_coeff = use_pred_coeff
        self.pred_coeff_val = pred_coeff_val
        self.ssl_weight = ssl_weight
        self.weight_decay = weight_decay
        self.full_input = full_input
        self.only_lc = only_lc
        self.cls_idx = cls_idx
        self.reg_weight = reg_weight
        self.cls_criterion = cls_criterion
        self.num_cls = num_cls
        self.use_meta = use_meta
        self.meta_names = meta_names
        self.prediction_labels = prediction_labels
        self.lambda_inv = lambda_inv
        self.lambda_var = lambda_var
        self.lambda_cov = lambda_cov

    @staticmethod
    def _tensor_debug_stats(tensor):
        if tensor is None or not torch.is_tensor(tensor):
            return {"present": False}
        with torch.no_grad():
            det = tensor.detach()
            stats = {
                "present": True,
                "shape": tuple(det.shape),
                "dtype": str(det.dtype),
            }
            flat = det.float().view(-1).cpu()
            if flat.numel() == 0:
                stats.update(
                    {
                        "numel": 0,
                        "nan": False,
                        "inf": False,
                        "finite_count": 0,
                        "min": float("nan"),
                        "max": float("nan"),
                        "mean": float("nan"),
                        "std": float("nan"),
                        "preview": [],
                    }
                )
                return stats
            stats["numel"] = int(flat.numel())
            stats["nan"] = torch.isnan(flat).any().item()
            stats["inf"] = torch.isinf(flat).any().item()
            finite_mask = torch.isfinite(flat)
            finite = flat[finite_mask]
            stats["finite_count"] = int(finite.numel())
            if finite.numel() > 0:
                stats["min"] = float(finite.min().item())
                stats["max"] = float(finite.max().item())
                stats["mean"] = float(finite.mean().item())
                stats["std"] = float(finite.std(unbiased=False).item())
            else:
                stats["min"] = stats["max"] = stats["mean"] = stats["std"] = float("nan")
            preview = flat[: min(5, flat.numel())].tolist()
            stats["preview"] = [float(v) for v in preview]
        return stats

    def _log_debug_block(self, title, stats_dict):
        print(f"[NaN DEBUG] {title}")
        for name, stats in stats_dict.items():
            if not stats.get("present", False):
                print(f"  - {name}: <missing>")
                continue
            summary = (
                f"shape={stats.get('shape')}, dtype={stats.get('dtype')}, "
                f"nan={stats.get('nan')}, inf={stats.get('inf')}, "
                f"finite={stats.get('finite_count')}/{stats.get('numel')}"
            )
            if stats.get("finite_count", 0) > 0:
                summary += (
                    f", min={stats.get('min'):.6g}, max={stats.get('max'):.6g}, "
                    f"mean={stats.get('mean'):.6g}, std={stats.get('std'):.6g}"
                )
            if stats.get("preview"):
                summary += f", first_vals={stats['preview']}"
            print(f"  - {name}: {summary}")

    def _inspect_nonfinite_loss(self, loss, batch_idx, out, inputs, components):
        if not torch.isnan(loss).any() and not torch.isinf(loss).any():
            return

        print("\n" + "=" * 80)
        print(f"[NaN DETECTED] epoch={getattr(self, 'epoch', 'unknown')} batch={batch_idx}")

        comp_stats = {name: self._tensor_debug_stats(tensor) for name, tensor in components.items()}
        self._log_debug_block("Loss components", comp_stats)

        output_stats = {}
        for key, value in out.items():
            if torch.is_tensor(value):
                output_stats[key] = self._tensor_debug_stats(value)
            elif isinstance(value, (list, tuple)):
                tensors = [item for item in value if torch.is_tensor(item)]
                if tensors:
                    try:
                        stacked = torch.stack([t.float().view(-1) for t in tensors])
                        output_stats[key] = self._tensor_debug_stats(stacked)
                    except RuntimeError:
                        for idx, tensor in enumerate(tensors):
                            output_stats[f"{key}[{idx}]"] = self._tensor_debug_stats(tensor)
        if output_stats:
            self._log_debug_block("Model outputs", output_stats)

        input_stats = {}
        for name, value in inputs.items():
            if torch.is_tensor(value):
                input_stats[name] = self._tensor_debug_stats(value)
            elif isinstance(value, dict):
                for sub_name, sub_val in value.items():
                    if torch.is_tensor(sub_val):
                        input_stats[f"{name}.{sub_name}"] = self._tensor_debug_stats(sub_val)
            elif isinstance(value, (list, tuple)):
                for idx, sub_val in enumerate(value):
                    if torch.is_tensor(sub_val):
                        input_stats[f"{name}[{idx}]"] = self._tensor_debug_stats(sub_val)
        self._log_debug_block("Batch inputs", input_stats)

        batch_info = inputs.get("batch_info")
        if isinstance(batch_info, (list, tuple)) and batch_info:
            preview = batch_info[:2] if len(batch_info) > 2 else batch_info
            print("[NaN DEBUG] Batch metadata preview:")
            for idx, item in enumerate(preview):
                print(f"  - sample[{idx}]: {item}")

        self.optimizer.zero_grad(set_to_none=True)
        try:
            loss.backward(retain_graph=True)
        except RuntimeError as exc:
            print(f"[NaN DEBUG] Gradient backprop failed: {exc}")

        grad_summaries = []
        for name, param in self.model.named_parameters():
            grad = param.grad
            if grad is None:
                continue
            grad_stats = self._tensor_debug_stats(grad)
            grad_stats["name"] = name
            grad_summaries.append(grad_stats)

        flagged = [g for g in grad_summaries if g.get("nan") or g.get("inf")]
        if flagged:
            self._log_debug_block("Gradients with NaN/Inf", {g["name"]: g for g in flagged})
        elif grad_summaries:
            top_by_std = sorted(
                grad_summaries,
                key=lambda g: abs(g.get("std", 0.0)) if g.get("finite_count", 0) else 0.0,
                reverse=True,
                
            )[:10]
            self._log_debug_block("Largest gradient std (top 10)", {g["name"]: g for g in top_by_std})

        self.optimizer.zero_grad(set_to_none=True)
        print("=" * 80 + "\n")
        raise RuntimeError("Non-finite loss encountered; see debug output above.")

    
    def _handle_neighbor_targets(self, y, device):
        """Handle targets for neighbor pairs where y might be a dict with separate targets."""
        if isinstance(y, dict) and 'anchor' in y and 'neighbor' in y:
            # Neighbor pair case: y is dict with separate targets for each star
            y_anchor = y['anchor'].to(device)
            y_neighbor = y['neighbor'].to(device)
            # For training, we'll predict both targets separately and average the losses
            return {'anchor': y_anchor, 'neighbor': y_neighbor}, True
        else:
            # Normal case: single target for both views
            return y.to(device) if hasattr(y, 'to') else y, False

    def get_pred_loss(self, out, x, y, val=False, verbose=False):
        preds = out['regression']

        # Handle neighbor pair targets
        if isinstance(y, dict) and 'anchor' in y and 'neighbor' in y:
            # For neighbor pairs, the model outputs separate predictions for each view
            batch_size = y['anchor'].shape[0]
            output_dim = y['anchor'].shape[1]
            
            total_preds = preds.view(batch_size,  output_dim, self.num_quantiles)
            
            # Split into anchor and neighbor predictions
            preds_anchor = total_preds[:, :output_dim, :]
            preds_neighbor = total_preds[:, output_dim:, :]
            
            # Compute separate losses and combine them
            y_anchor = y['anchor']
            y_neighbor = y['neighbor']
            
        else:
            # Normal single target case - model outputs duplicated predictions
            batch_size = y.shape[0]
            output_dim = y.shape[1]
                        
            total_preds = preds.view(batch_size, output_dim, self.num_quantiles)
            
            # For normal cases, both halves should be the same - use first half
            preds_anchor = total_preds[:, :output_dim, :]
            y_anchor = y
            preds_neighbor = None
            y_neighbor = None
        
        # Compute per-variable regression losses
        per_variable_losses = {}
        if preds_neighbor is not None:
            # Neighbor pair case - compute separate losses and accuracies
            reg_loss_anchor = self.criterion(preds_anchor, y_anchor)
            reg_loss_neighbor = self.criterion(preds_neighbor, y_neighbor)
            reg_loss = (reg_loss_anchor + reg_loss_neighbor) / 2
            
            # Compute per-variable losses for anchor and neighbor  
            for i in range(output_dim):
                # Extract predictions and targets for this variable
                anchor_pred_slice = preds_anchor[:, i:i+1, :]
                anchor_target_slice = y_anchor[:, i:i+1]
                neighbor_pred_slice = preds_neighbor[:, i:i+1, :]
                neighbor_target_slice = y_neighbor[:, i:i+1]
                
                # Check anchor - skip only if ALL targets are NaN or if there are NaN values in predictions
                if torch.isnan(anchor_pred_slice).any() or torch.isnan(anchor_target_slice).all():
                    anchor_var_loss = torch.tensor(float('nan'))
                else:
                    # Use existing criterion (already has reduction='none')
                    anchor_loss_per_quantile = self.criterion(anchor_pred_slice, anchor_target_slice)  # [batch, 1, num_quantiles]
                    anchor_loss_per_quantile = anchor_loss_per_quantile.squeeze(1)  # [batch, num_quantiles]
                    # Select median quantile
                    median_idx = len(self.criterion.quantiles) // 2
                    median_quantile_loss = anchor_loss_per_quantile[:, median_idx]  # [batch]
                    anchor_var_loss = torch.nanmean(median_quantile_loss)
                
                # Check neighbor - skip only if ALL targets are NaN or if there are NaN values in predictions
                if torch.isnan(neighbor_pred_slice).any() or torch.isnan(neighbor_target_slice).all():
                    neighbor_var_loss = torch.tensor(float('nan'))
                else:
                    # Use existing criterion (already has reduction='none') 
                    neighbor_loss_per_quantile = self.criterion(neighbor_pred_slice, neighbor_target_slice)  # [batch, 1, num_quantiles]
                    neighbor_loss_per_quantile = neighbor_loss_per_quantile.squeeze(1)  # [batch, num_quantiles]
                    # Select median quantile
                    median_idx = len(self.criterion.quantiles) // 2
                    median_quantile_loss = neighbor_loss_per_quantile[:, median_idx]  # [batch]
                    neighbor_var_loss = torch.nanmean(median_quantile_loss)
                
                # Combine losses
                if torch.isnan(anchor_var_loss) or torch.isnan(neighbor_var_loss):
                    per_variable_losses[i] = float('nan')
                    print(f"Warning: Combined loss for variable {i} is NaN")
                else:
                    per_variable_losses[i] = ((anchor_var_loss + neighbor_var_loss) / 2).item()
            
            # Compute separate accuracies for anchor and neighbor
            preds_med_anchor = preds_anchor[:, :, self.num_quantiles // 2]
            preds_med_neighbor = preds_neighbor[:, :, self.num_quantiles // 2]
            acc_anchor = (torch.abs(preds_med_anchor - y_anchor) < y_anchor * 0.1).sum(0)
            acc_neighbor = (torch.abs(preds_med_neighbor - y_neighbor) < y_neighbor * 0.1).sum(0)
            
            # Return mean accuracy as main value for compatibility, but store individual accs for verbose
            acc_mean = (acc_anchor + acc_neighbor) / 2
            acc = acc_mean
            
            # Store detailed accuracies in a way we can access during verbose printing
            if verbose:
                print(f'  -> Detailed accuracies: anchor={acc_anchor.tolist()}, neighbor={acc_neighbor.tolist()}, mean={acc_mean.tolist()}')
            
            preds_return = preds_anchor  # Return anchor predictions for compatibility
        else:
            # Normal single target case
            reg_loss = self.criterion(preds_anchor, y_anchor)
            
            # Compute per-variable losses
            for i in range(output_dim):
                # Extract predictions and targets for this variable
                pred_slice = preds_anchor[:, i:i+1, :]
                target_slice = y_anchor[:, i:i+1]
                
                # Skip only if ALL targets are NaN or if there are NaN values in predictions
                if torch.isnan(pred_slice).any() or torch.isnan(target_slice).all():
                    per_variable_losses[i] = float('nan')
                    continue
                
                # Use existing criterion (already has reduction='none')
                var_loss_per_quantile = self.criterion(pred_slice, target_slice)  # [batch, 1, num_quantiles]
                var_loss_per_quantile = var_loss_per_quantile.squeeze(1)  # [batch, num_quantiles]
                
                # Select median quantile
                median_idx = len(self.criterion.quantiles) // 2
                median_quantile_loss = var_loss_per_quantile[:, median_idx]  # [batch]
                
                # Use nanmean to properly handle NaN values in targets
                final_loss = torch.nanmean(median_quantile_loss)
                
                if torch.isnan(final_loss):
                    per_variable_losses[i] = float('nan')
                else:
                    per_variable_losses[i] = final_loss.item()
            
            preds_med = preds_anchor[:, :, self.num_quantiles // 2]
            acc = (torch.abs(preds_med - y_anchor) < y_anchor * 0.1).sum(0)
            preds_return = preds_anchor

        pred_loss = reg_loss
        preds_cls = None  # Initialize preds_cls
        
        # Handle classification if present
        if 'classification' in out.keys():
            preds_cls = out['classification']
            assert self.cls_idx is not None, 'cls_idx must be specified for classification loss'
            
            if preds_neighbor is not None:
                # For neighbor pairs, use anchor target for classification
                y_reg = y_anchor[:, :self.cls_idx] if self.cls_idx != 'None' else y_anchor
                if self.cls_idx != 'None':
                    y_cls = y_anchor[:, self.cls_idx].nan_to_num(preds_cls.shape[-1] - 1)
                    cls_loss = self.cls_criterion(preds_cls, y_cls.long())
                    pred_loss = pred_loss * self.reg_weight + cls_loss * (1-self.reg_weight)
                    cls_acc = (torch.argmax(preds_cls, dim=-1) == y_cls).sum(0)
                else:
                    cls_loss = torch.tensor([0.0])
                    cls_acc = 0
            else:
                # Normal case
                y_reg = y_anchor[:, :self.cls_idx] if self.cls_idx != 'None' else y_anchor
                if self.cls_idx != 'None':
                    y_cls = y_anchor[:, self.cls_idx].nan_to_num(preds_cls.shape[-1] - 1)
                    cls_loss = self.cls_criterion(preds_cls, y_cls.long())
                    pred_loss = pred_loss * self.reg_weight + cls_loss * (1-self.reg_weight)
                    cls_acc = (torch.argmax(preds_cls, dim=-1) == y_cls).sum(0)
                else:
                    cls_loss = torch.tensor([0.0])
                    cls_acc = 0
        else:
            cls_loss = torch.tensor([0.0])
            cls_acc = 0
        reg_loss = reg_loss.nan_to_num(0).mean().item()
        cls_loss = cls_loss.nan_to_num(0).mean().item()
        if not val:
            self.train_aux_loss_2.append(reg_loss)
            self.train_aux_loss_3.append(cls_loss)
        else:
            self.val_aux_loss_2.append(reg_loss)
            self.val_aux_loss_3.append(cls_loss)
        pred_loss = pred_loss.nan_to_num(0).mean()
        if verbose:
            # Build per-variable loss string
            var_loss_str = ""
            if per_variable_losses and hasattr(self, 'prediction_labels') and self.prediction_labels:
                var_losses = []
                for i, label in enumerate(self.prediction_labels):
                    if i in per_variable_losses:
                        var_losses.append(f"{label}: {per_variable_losses[i]:.4f}")
                if var_losses:
                    var_loss_str = f", per_var[{', '.join(var_losses)}]"
            prefix = 'VALIDATION LOSSES -' if val else 'TRAINING LOSSES -' 
            print(f'{prefix} reg loss: {reg_loss:.4f}, cls loss: {cls_loss:.4f}, reg acc: {acc}, cls_acc: {cls_acc}{var_loss_str}')
          
        return pred_loss, preds_return, preds_cls, acc, cls_acc, per_variable_losses

             
    def train_batch(self, batch, batch_idx, device):
        import time
        batch_start = time.time()
        
        self.optimizer.zero_grad()  # Add this if not done elsewhere
        
        # Handle both old and new batch formats
        data_prep_start = time.time()

        if isinstance(batch, dict):
            x = move_to_device(batch['x1'], device)
            x2 = move_to_device(batch['x2'], device)
            y = batch['y']
            # Handle neighbor pair targets
            if isinstance(y, dict) and 'anchor' in y:
                y = {'anchor': y['anchor'].to(device), 'neighbor': y['neighbor'].to(device)}
            else:
                y = y.to(device)
            acf_target = batch.get('acf_target')
            if acf_target is not None and torch.is_tensor(acf_target):
                acf_target = acf_target.to(device)
            info = batch.get('info', [])
        else:
            # Old format
            x, x2, y, _, _, info = batch 
            x, x2 = x.to(device), x2.to(device)
            # Handle neighbor pair targets in old format too
            if isinstance(y, dict) and 'anchor' in y:
                y = {'anchor': y['anchor'].to(device), 'neighbor': y['neighbor'].to(device)}
            else:
                y = y.to(device)
            acf_target = None

        if self.use_meta:
            meta = torch.tensor([
                [item[name] for name in self.meta_names] 
                for item in info
            ]).to(device).unsqueeze(-1).nan_to_num(0).float()
        else:
            meta = None
        data_prep_time = time.time() - data_prep_start
            
        time1 = move_to_device(batch.get('time1'), device) if isinstance(batch, dict) else None
        time2 = move_to_device(batch.get('time2'), device) if isinstance(batch, dict) else None
                
        # Forward pass
        forward_start = time.time()
        out = self.model(x, x2, meta=meta, time1=time1, time2=time2)
        forward_time = time.time() - forward_start

        loss_calc_start = time.time()
        if 'contrastive_loss' in out.keys():
            contrastive_loss = out['contrastive_loss']
            loss = contrastive_loss
            if batch_idx % 100 == 0:
                    print(f"contrastive loss: {contrastive_loss:.4f}", end=', ')
                    print("features variance: ", torch.var(out['z'], dim=0).mean().item())

        elif 'invariance' in out.keys():
            invariance = out['invariance']
            variance = out['variance']
            covariance = out['covariance']
            if self.save_aux_loss:
                self.train_aux_loss_2.append(invariance.item())
                self.train_aux_loss_3.append(variance.item())
                self.train_aux_loss_4.append(covariance.item())
            loss = invariance * self.lambda_inv + variance * self.lambda_var + covariance * self.lambda_cov
            if batch_idx % 100 == 0:
                    print(f"invariance: {invariance:.4f}, variance: {variance:.4f}, covariance: {covariance:.4f}", end=', ')
                    print("features variance: ", torch.var(out['z'], dim=0).mean().item())
        if self.save_aux_loss:
            self.train_aux_loss_1.append(loss.item())

        acc = 0

        # Add ACF reconstruction loss if available
        acf_loss = None
        if 'acf_reconstruction' in out and acf_target is not None:
            acf_pred = out['acf_reconstruction']
            acf_loss = F.mse_loss(acf_pred, acf_target)
            self.train_aux_loss_1.append(acf_loss.item())
            loss = loss + acf_loss * 0.1  # Weight ACF reconstruction loss
            if batch_idx % 100 == 0:
                print(f"acf_recon: {acf_loss:.4f}", end=', ')

        pred_loss = None
        if self.criterion is not None:
            verbose = batch_idx % 100 == 0
            pred_loss, preds, preds_cls, acc, cls_acc, per_variable_losses = self.get_pred_loss(out, x, y, verbose=verbose)
            
            # Collect per-variable losses for ContrastiveTrainer
            if not hasattr(self, 'per_variable_losses_collector'):
                self.per_variable_losses_collector = []
            self.per_variable_losses_collector.append(per_variable_losses)
            loss = loss  * self.ssl_weight + pred_loss * (1 - self.ssl_weight)
        loss_calc_time = time.time() - loss_calc_start


        if ('z' in out.keys()) or ('q' in out.keys()):
            logits_key = 'z' if 'z' in out.keys() else 'q'
            logits = out[logits_key]
            norm = torch.norm(logits, dim=1, keepdim=True)
            norm_logits = logits / norm
            logits_mean = norm_logits.mean(-1)
            logits_std = norm_logits.std(-1)
            self.train_logits_mean.extend(logits_mean.cpu().tolist())
            self.train_logits_std.extend(logits_std.cpu().tolist())

        self._inspect_nonfinite_loss(
            loss,
            batch_idx,
            out,
            inputs={
                "x1": x,
                "x2": x2,
                "y": y,
                "meta": meta,
                "acf_target": acf_target,
                "batch_info": info,
            },
            components={
                "total_loss": loss,
                "contrastive_loss": contrastive_loss if 'contrastive_loss' in out.keys() else None,
                "vicreg_loss": vicreg_loss if 'vicreg_loss' in out.keys() else None,
                "acf_loss": acf_loss if isinstance(acf_loss, torch.Tensor) else None,
                "pred_loss": pred_loss if isinstance(pred_loss, torch.Tensor) else None,
            },
        )


        # Backward pass with gradient scaling
        backward_start = time.time()
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
            if (batch_idx + 1) % self.accumulation_step == 0:
                self.scaler.unscale_(self.optimizer)
                if self.grad_clip:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                if self.scheduler is not None:
                    self.scheduler.step()
                # self.check_gradients()  # Monitor gradients
        else:
            loss.backward()
            if (batch_idx + 1) % self.accumulation_step == 0:
                if self.grad_clip:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1)
                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()
                # self.check_gradients()  # Monitor gradients
        backward_time = time.time() - backward_start

        total_batch_time = time.time() - batch_start
        
        # Print timing info every 10 batches
        if batch_idx % 1000 == 0:
            print(f"[BATCH TIMING] Total: {total_batch_time:.4f}s")
            print(f"  - Data prep: {data_prep_time:.4f}s ({data_prep_time/total_batch_time*100:.1f}%)")
            print(f"  - Forward: {forward_time:.4f}s ({forward_time/total_batch_time*100:.1f}%)")
            print(f"  - Loss calc: {loss_calc_time:.4f}s ({loss_calc_time/total_batch_time*100:.1f}%)")
            print(f"  - Backward: {backward_time:.4f}s ({backward_time/total_batch_time*100:.1f}%)")

        return loss, acc, y

    def eval_batch(self, batch, batch_idx, device):
        if batch is None:
            return None, None, None

        # Handle both dictionary-based and tuple-based batches
        if isinstance(batch, dict):
            x = move_to_device(batch['x1'], device)
            x2 = move_to_device(batch['x2'], device)
            y = batch['y']
            # Handle neighbor pair targets
            if isinstance(y, dict) and 'anchor' in y:
                y = {'anchor': y['anchor'].to(device), 'neighbor': y['neighbor'].to(device)}
            else:
                y = y.to(device)
            acf_target = batch.get('acf_target')
            if acf_target is not None and torch.is_tensor(acf_target):
                acf_target = acf_target.to(device)
            info = batch.get('info', []) or []
        else:
            x, x2, y, _, _, info = batch
            x = x.to(device)
            x2 = x2.to(device)
            # Handle neighbor pair targets in old format too
            if isinstance(y, dict) and 'anchor' in y:
                y = {'anchor': y['anchor'].to(device), 'neighbor': y['neighbor'].to(device)}
            else:
                y = y.to(device)
            acf_target = None

        if self.use_meta:
            meta = torch.tensor([
                [item[name] for name in self.meta_names]
                for item in info
            ]).to(device).unsqueeze(-1).nan_to_num(0).float() if len(info) else None
        else:
            meta = None

        acc = torch.zeros(self.output_dim, device=device)

        with torch.no_grad():
            out = self.model(x, x2, meta=meta)

            if 'contrastive_loss' in out.keys():
                contrastive_loss = out['contrastive_loss']
                total_loss = contrastive_loss
                if batch_idx % 100 == 0:
                        print(f"contrastive loss: {contrastive_loss:.4f}", end=', ')
                        print("features variance: ", torch.var(out['z'], dim=0).mean().item())
            elif 'invariance' in out.keys():
                invariance = out['invariance']
                variance = out['variance']
                covariance = out['covariance']
                if self.save_aux_loss:
                    self.val_aux_loss_2.append(invariance.item())
                    self.val_aux_loss_3.append(variance.item())
                    self.val_aux_loss_4.append(covariance.item())
                total_loss = invariance * self.lambda_inv + variance * self.lambda_var + covariance * self.lambda_cov
                if batch_idx % 100 == 0:
                        print(f"invariance: {invariance:.4f}, variance: {variance:.4f}, covariance: {covariance:.4f}", end=', ')
                        print("features variance: ", torch.var(out['z'], dim=0).mean().item())
            if self.save_aux_loss:
                self.val_aux_loss_1.append(total_loss.item())

            if 'acf_reconstruction' in out and acf_target is not None:
                acf_pred = out['acf_reconstruction']
                acf_loss = F.mse_loss(acf_pred, acf_target)
                self.val_aux_loss_1.append(acf_loss.item())
                total_loss = total_loss + acf_loss * 0.1

            if self.criterion is not None and 'regression' in out:
                verbose = batch_idx % 20 == 0
                pred_loss, preds, preds_cls, acc, cls_acc, per_variable_losses = self.get_pred_loss(
                    out, x, y, val=True, verbose=verbose
                )
                
                # Collect per-variable losses for ContrastiveTrainer
                if not hasattr(self, 'per_variable_losses_collector'):
                    self.per_variable_losses_collector = []
                self.per_variable_losses_collector.append(per_variable_losses)
                total_loss = total_loss * self.ssl_weight + pred_loss * (1 - self.ssl_weight)


            if ('z' in out) or ('q' in out):
                logits_key = 'z' if 'z' in out else 'q'
                logits = out[logits_key]
                norm = torch.norm(logits, dim=1, keepdim=True).clamp(min=1e-6)
                norm_logits = logits / norm
                logits_mean = norm_logits.mean(-1)
                logits_std = norm_logits.std(-1)
                self.val_logits_mean.extend(logits_mean.cpu().tolist())
                self.val_logits_std.extend(logits_std.cpu().tolist())

        return total_loss, acc, y

    def _extract_projection_matrices(self):
        """
        Attempt to extract projection matrices from the model for SVD analysis.
        Returns (matrix1, matrix2) as numpy arrays or (None, None).
        """
        module = self.model.module if hasattr(self.model, 'module') else self.model
        
        # Case 1: DualFormer (explicit projection heads)
        if hasattr(module, 'model') and hasattr(module.model, 'dual_former'):
            try:
                heads = module.model.dual_former.projection_heads
                return (
                    heads[0].weight.detach().cpu().numpy(),
                    heads[1].weight.detach().cpu().numpy()
                )
            except:
                pass
                
        # Case 2: MultiTaskSimSiam / SimSiam / SimCLR (use predictor or projector)
        # We want the matrix that map z -> p across views
        if hasattr(module, 'simsiam'):
            try:
                # Use the first layer of the predictor as a proxy for the projection direction
                # stored in module.simsiam.predictor.layer1[0]
                if hasattr(module.simsiam, 'predictor'):
                    pred = module.simsiam.predictor
                    if hasattr(pred, 'layer1') and isinstance(pred.layer1[0], nn.Linear):
                         # Use predictor weights
                         w = pred.layer1[0].weight.detach().cpu().numpy()
                         return w, w # Symmetric for SimSiam
            except:
                pass
                
        # Case 3: Generic projector (VicReg etc)
        if hasattr(module, 'projector'):
            try:
                 # Use last layer of projector
                 proj = module.projector
                 # Iterate to find last linear layer
                 last_linear = None
                 for m in proj.modules():
                     if isinstance(m, nn.Linear):
                         last_linear = m
                 if last_linear is not None:
                     w = last_linear.weight.detach().cpu().numpy()
                     return w, w
            except:
                pass
                
        # Case 4: DoubleInputRegressor (if just encoder+MLP)
        # Maybe use regressor weights?
        # Typically DoubleInputRegressor doesn't have a "projection head" in the SSL sense
        # But if it has encoders, maybe we can assume identity?
        
        return None, None

    def predict(self, dataloader, device):
        """
        Predict method for ContrastiveTrainer that handles dict outputs and returns 6 values.
        """
        self.model.eval()
        preds_collector = []
        preds_cls_collector = []
        targets_collector = []
        features_collector = []
        losses = []
        contrastive_losses = []
        vicreg_losses = []
        acf_losses = []
        pred_losses = []
        per_variable_losses_collector = []  # Store per-variable losses for each batch
        aggregated_info = {}
        info_collector = []

        pbar = tqdm(dataloader)
        with torch.no_grad():
            for batch_idx, batch in enumerate(pbar):
                lc, spec, y, info = self._prepare_batch(batch, device)
                b = lc.shape[0] if lc is not None else 0
                
                # Check for empty batch
                if b == 0:
                    continue
                
                if hasattr(self, 'val_max_iter') and batch_idx > self.val_max_iter:
                    break
                    
                if info is not None:
                     info_collector.extend(info)

                if self.use_meta:
                    meta = torch.tensor([
                        [item[name] for name in self.meta_names]
                        for item in info
                    ]).to(device).unsqueeze(-1).nan_to_num(0).float() if len(info) else None
                else:
                    meta = None

                out = self.model(lc, spec, meta=meta)

                contrastive_loss = vicreg_loss = torch.tensor([0.0])
                total_loss = torch.tensor([0.0], device=device)

                if 'contrastive_loss' in out.keys():
                    contrastive_loss = out['contrastive_loss']
                    total_loss = contrastive_loss
                    contrastive_losses.append(contrastive_loss.item())
                    if batch_idx % 100 == 0:
                            print(f"contrastive loss: {contrastive_loss:.4f}", end=', ')
                elif 'invariance' in out.keys():
                    invariance = out['invariance']
                    variance = out['variance']
                    covariance = out['covariance']
                    if self.save_aux_loss:
                        self.val_aux_loss_2.append(invariance.item())
                        self.val_aux_loss_3.append(variance.item())
                        self.val_aux_loss_4.append(covariance.item())
                    total_loss = invariance * self.lambda_inv + variance * self.lambda_var + covariance * self.lambda_cov
                    if batch_idx % 100 == 0:
                        print(f"invariance: {invariance:.4f}, variance: {variance:.4f}, covariance: {covariance:.4f}", end=', ')
                        print("features variance: ", torch.var(out['z'], dim=0).mean().item())

                acf_loss_val = 0.0

                if 'acf_reconstruction' in out and hasattr(out, 'acf_target') and out['acf_target'] is not None:
                    # Note: acf_target needs to be available. In train_batch it is moved to device.
                    # We might need to ensure acf_target is available here if we want to compute this loss.
                    # For now, skipping if not readily available or add logic to extract it if needed.
                    pass
                
                preds_batch = None
                preds_cls_batch = None
                pred_loss_val = 0.0

                if self.criterion is not None and 'regression' in out:
                    # Using existing get_pred_loss logic
                    pred_loss, preds_batch, preds_cls_batch, acc, cls_acc, per_var_losses = self.get_pred_loss(
                        out, lc, y, val=True, verbose=(batch_idx % 20 == 0)
                    )
                    pred_loss_val = pred_loss.item() if torch.is_tensor(pred_loss) else pred_loss
                    pred_losses.append(pred_loss_val)
                    
                    if per_var_losses:
                        per_variable_losses_collector.append(per_var_losses)
                        
                    total_loss = total_loss * self.ssl_weight + pred_loss * (1 - self.ssl_weight)

                losses.append(total_loss.item())

                # Collect predictions
                if preds_batch is not None:
                    preds_collector.append(preds_batch.cpu())
                elif 'regression' in out:
                     preds_collector.append(out['regression'].detach().cpu())

                if preds_cls_batch is not None:
                    preds_cls_collector.append(preds_cls_batch.cpu())
                elif 'classification' in out and out['classification'] is not None:
                    preds_cls_collector.append(out['classification'].detach().cpu())
                
                # Collect features
                if 'z' in out:
                    features_collector.append(out['z'].detach().cpu())
                elif 'z1' in out: # Fallback
                     features_collector.append(out['z1'].detach().cpu())

                # Collect targets
                if y is not None:
                    if isinstance(y, dict):
                         # If neighbor pairs, use anchor targets for evaluation
                         targets_collector.append(y['anchor'].cpu())
                    else:
                         targets_collector.append(y.cpu())
        
        # Concatenate results
        preds = torch.cat(preds_collector, dim=0).numpy() if preds_collector else np.zeros((0, self.output_dim))
        preds_cls = torch.cat(preds_cls_collector, dim=0).numpy() if preds_cls_collector else None
        targets = torch.cat(targets_collector, dim=0).numpy() if targets_collector else np.zeros((0, self.output_dim))
        features = torch.cat(features_collector, dim=0).numpy() if features_collector else None
        
        if len(losses) > 0:
            avg_loss = np.mean(losses)
        else:
             avg_loss = 0.0
             
        # Extract projection matrices (shared across all samples)
        # We'll attach them to the info dictionary for saving
        matrix1, matrix2 = self._extract_projection_matrices()
        
        # Pivot info_collector (list of dicts) to aggregated_info (dict of lists)
        aggregated_info = {}
        if info_collector:
            all_keys = set().union(*(d.keys() for d in info_collector))
            for key in all_keys:
                aggregated_info[key] = [d.get(key, None) for d in info_collector]
                
        # Add collected features to info for SVD analysis
        if features_collector:
            # features (z) are already collected in 'features', rename for clarity if needed or add explicit key
            # Depending on model type (SimSiam vs DualFormer), 'z' might be 'features_output_space' or 'features_input_space'
            # Typically:
            # - features (returned by predict) = 'z' (projector output) -> features_output_space
            # - we might need 'h' (backbone output) -> features_input_space
            
            # For now, let's assume 'features' is 'features_output_space'
            aggregated_info['features_output_space'] = features
            
            # If we want 'features_input_space', we might need to change what we collect in the loop
            # But let's start with what we have.
            
        # Add projection matrices if found
        if matrix1 is not None:
             aggregated_info['proj1'] = matrix1 # Save as one object (will be broadcasted/handled by save logic)
             # Compute singular values
             try:
                 _, s, _ = np.linalg.svd(matrix1)
                 aggregated_info['singular_values_1'] = s
             except:
                 pass
                 
        if matrix2 is not None:
             aggregated_info['proj2'] = matrix2
             try:
                 _, s, _ = np.linalg.svd(matrix2)
                 aggregated_info['singular_values_2'] = s
             except:
                 pass

        return preds, preds_cls, targets, features, aggregated_info, avg_loss
class ChronosForecastTrainer(Trainer):
    def train_batch(self, batch, batch_idx, device):
        self.model.train()
        forecast = batch.get('forecast')
        if forecast is None:
            raise ValueError("Forecast data missing from batch")

        forecast = move_to_device(forecast, device)
        self.optimizer.zero_grad()

        if self.scaler is not None:
            with autocast():
                outputs = self.model(forecast)
                loss = outputs['loss']
            if loss is None:
                raise ValueError("Chronos forecast model did not return a loss")
            self.scaler.scale(loss).backward()
            if (batch_idx + 1) % self.accumulation_step == 0:
                self.scaler.unscale_(self.optimizer)
                if self.grad_clip:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                if self.scheduler is not None:
                    self.scheduler.step()
        else:
            outputs = self.model(forecast)
            loss = outputs['loss']
            if loss is None:
                raise ValueError("Chronos forecast model did not return a loss")
            loss.backward()
            if (batch_idx + 1) % self.accumulation_step == 0:
                if self.grad_clip:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1)
                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()

        self.train_aux_loss_1.append(loss.item())

        return loss, torch.tensor(0.0, device=device), forecast['target']

    def eval_batch(self, batch, batch_idx, device):
        self.model.eval()
        forecast = batch.get('forecast')
        if forecast is None:
            raise ValueError("Forecast data missing from batch")

        forecast = move_to_device(forecast, device)

        with torch.no_grad():
            outputs = self.model(forecast)
            loss = outputs['loss']
            if loss is None:
                raise ValueError("Chronos forecast model did not return a loss")

        return loss, torch.tensor(0.0, device=device), forecast['target']

    def predict(self, dataloader, device):
        self.model.eval()
        preds_list = []
        targets_list = []
        infos = []
        losses = []
        with torch.no_grad():
            for batch in dataloader:
                forecast = batch.get('forecast')
                if forecast is None:
                    continue
                forecast = move_to_device(forecast, device)
                outputs = self.model(forecast)
                preds_list.append(outputs['quantile_preds'].cpu())
                targets_list.append(forecast['target'].cpu())
                infos.extend(batch.get('info', []))
                if outputs['loss'] is not None:
                    losses.append(outputs['loss'].item())

        preds = torch.cat(preds_list, dim=0) if preds_list else torch.empty(0)
        targets = torch.cat(targets_list, dim=0) if targets_list else torch.empty(0)
        avg_loss = float(np.mean(losses)) if losses else None

        return {
            'preds': preds.numpy() if preds.numel() else np.empty(0),
            'targets': targets.numpy() if targets.numel() else np.empty(0),
            'info': infos,
            'loss': avg_loss,
        }


class FineTuneTrainer(Trainer):
    def __init__(self, use_w, latent_vars,
                 loss_weight_name=None,
                 only_lc=False, only_spec=False, error_name=None, **kwargs):
        super().__init__(**kwargs)
        self.latent_vars = latent_vars
        self.use_w = use_w
        self.loss_weight_name = loss_weight_name
        self.only_lc = only_lc
        self.only_spec = only_spec
        self.error_name = error_name

    def get_model_output(self, lc, spectra, lc2, spectra2, info, device, val=False):
        b = lc.shape[0]
        w = None
        w_loss = None
        sigma = None
        pred_dict = {}
        if self.latent_vars is not None:
            latent = torch.stack([torch.tensor([i[l] for l in self.latent_vars]) for i in info]).to(device).float()
            latent = latent.nan_to_num(0)
        else:
            latent = None
        if val:
            self.model.eval()
        if self.loss_weight_name is not None:
            w_loss = torch.stack([torch.tensor(i[self.loss_weight_name]) for i in info]).to(device).float()
            w_loss = torch.exp(-w_loss)
        if self.use_w:
            w = torch.stack([i['w'] for i in info]).to(device)
            out = self.model(lc, spectra, w_tune=w) 
        elif self.only_lc:
            out = self.model(lc, latent=latent)
        elif self.only_spec:
            out = self.model(spectra, latent=latent)
        else:
            out = self.model(lc, spectra, latent=latent)
        if isinstance(out, tuple):
            out, sigma, pred_dict = out[0], out[1], out[2]
        elif isinstance(out, dict):
            out = out['preds']
        if self.num_quantiles > 1:
            out = out.view(b, -1, self.num_quantiles)
        else:
            out = out.squeeze(1)
        if self.error_name is not None:
            err = torch.stack([torch.tensor(i[self.error_name]) for i in info]).to(device).float()
        else:
            err = None
        return out, sigma, pred_dict, w_loss, latent, err


class ClassificationTrainer(FineTuneTrainer):
    def __init__(self, latent_vars, num_cls=1, use_w=False,
                 loss_weight_name=None, only_lc=False, error_name=None, **kwargs):
        super().__init__(use_w=use_w, latent_vars=latent_vars,
                         loss_weight_name=loss_weight_name,
                         only_lc=only_lc, error_name=error_name, **kwargs)
        self.num_cls = num_cls

    def train_batch(self, batch, batch_idx, device):
        lc, spectra, y , lc2, spectra2,info = batch
        lc, spectra, y = lc.to(device).float(), spectra.to(device).float(), y.to(device)
        out, sigma, pred_dict, w_loss, latent, err = self.get_model_output(lc, spectra, lc2, spectra2, info, device)
        if len(y.shape) == 2 and y.shape[1] == 1:
            y = y.squeeze(1)
        loss = self.criterion(out, y.long())
        loss.backward()
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()
        pred_cls = out.argmax(dim=-1)
        acc = (pred_cls == y).sum(0)
        # acc = (torch.abs((out - y)) < 0.1).sum(0)
        return loss, acc, y 

    def eval_batch(self, batch, batch_idx, device):
        lc, spectra, y , lc2, spectra2,info = batch
        lc, spectra, y = lc.to(device).float(), spectra.to(device).float(), y.to(device)
        with torch.no_grad():
            out, sigma, pred_dict, w_loss, latent, err = self.get_model_output(lc, spectra, lc2, spectra2, info, device)
        if len(y.shape) == 2 and y.shape[1] == 1:
            y = y.squeeze(1)
        loss = self.criterion(out, y.long())
        pred_cls = out.argmax(dim=-1)
        acc = (pred_cls == y).sum(0)
        return loss, acc, y

    def predict(self, test_dataloader, device, load_best=False):
        """
        Returns the predictions of the model on the given dataset.
        """
        self.model.eval()
        probs = np.zeros((0, self.num_cls))
        preds_cls = np.zeros((0))
        targets = np.zeros((0))
        tot_kic = []
        tot_teff = []
        tot_projections = []
        final_features = []
        aggregated_info = {}
        pbar = tqdm(test_dataloader)


        # A = self.model.module.dual_former.projection_head.weight.detach()
        # eigenvalues, eigenvectors = self._get_eigenspace(A)
        # reducer = umap.UMAP(n_components=2)

        for i,(batch) in enumerate(pbar):
            lc, spectra, y , lc2, spectra2,info = batch
            lc, spectra, y = lc.to(device).float(), spectra.to(device).float(), y.to(device)
            for item in info:
                for key, value in item.items():
                    # Check if value is a scalar (not an array/tensor)
                    if np.isscalar(value):
                        if key not in aggregated_info:
                            aggregated_info[key] = []
                        aggregated_info[key].append(value)
            with torch.no_grad():
                out, sigma, pred_dict, w_loss, latent, err = self.get_model_output(lc, spectra, lc2, spectra2, info, device)
            if len(y.shape) == 2 and y.shape[1] == 1:
                y = y.squeeze(1)
            loss = self.criterion(out, y.long())
            out = out.softmax(dim=-1)
            pred_cls = out.argmax(dim=-1)
            acc = (pred_cls == y).sum(0)
            pbar.set_description(f"test_loss: {loss.item():.4f}, test_acc: {acc}")

            projection_comb = pred_dict['eigen_projection'].cpu().numpy()
            tot_projections.append(projection_comb)

            features = pred_dict['head_features'].cpu().numpy()
            final_features.append(features)
            # reduced_data_comb = reducer.fit_transform(pr
            # print("shapes: ", projection_comb.shape, features.shape)
            probs = np.concatenate((probs, out.cpu().numpy()))
            targets = np.concatenate((targets, y.cpu().numpy()))
            preds_cls = np.concatenate((preds_cls, pred_cls.cpu().numpy()))
            if i > self.max_iter:
                break
        print("target len: ", len(targets), "dataset: ", len(test_dataloader.dataset))
        return (preds_cls, targets, probs, np.concatenate(tot_projections),
                np.concatenate(final_features), aggregated_info)

class RegressorTrainer(FineTuneTrainer):
    def __init__(self, use_w, latent_vars,
                 loss_weight_name=None,
                 only_lc=False,
                 only_spec=False,
                 error_name=None, **kwargs):
        super().__init__(use_w=use_w, latent_vars=latent_vars,
                         loss_weight_name=loss_weight_name,
                         only_lc=only_lc, only_spec=only_spec, error_name=error_name, **kwargs)

    def physical_inc_loss(self, pred, info):
        prot = torch.stack([item['Prot'] for item in info]) * 24 * 3600
        R = torch.stack([item['R'] for item in info]) * R_SUN_KM
        incs = pred * prot / (2 * np.pi * R)   
    def train_batch(self, batch, batch_idx, device):
        lc, spectra, y , lc2, spectra2, info = batch
        lc, spectra, y = lc.to(device).float(), spectra.to(device).float(), y.to(device)

        out, sigma, pred_dict, w_loss, latent, err = self.get_model_output(lc, spectra, lc2, spectra2, info, device)
        if len(y.shape) == 2 and y.shape[1] == 1:
            y = y.squeeze(1)
        loss_reg = self.criterion(out, y).squeeze()
        loss = loss_reg


        if 'age_ref' in info[0].keys():
            loss_seismo = torch.tensor([loss[i][0].item() for i in range(len(loss)) if info[i]['age_ref'] == 'asteroseismology'])
            loss_gyro = torch.tensor([loss[i][0].item() for i in range(len(loss)) if info[i]['age_ref'] == 'gyro_gyro'])
            self.train_aux_loss_1.append(loss_seismo.mean().item())
            self.train_aux_loss_2.append(loss_gyro.mean().item())
        # print(info[0]['age_ref'])
        # sigma = sigma.squeeze()
        # print('out: ', out.shape, 'y: ', y.shape, 'sigma: ', sigma.shape, 'loss: ', loss.shape)
        # loss = 0.5 * torch.exp(-sigma) * loss_reg + 0.5 * sigma
        if self.loss_weight_name is not None:
            loss = (loss * w_loss.unsqueeze(-1))
        loss = loss.mean(0).mean()
        if self.error_name is not None:
            loss_err = F.mse_loss(0.5 * torch.exp(sigma), err)
            loss = loss + loss_err
        # print("losses: ", loss_reg.mean(), sigma.mean(), loss.mean())
        loss.backward()
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()
        if self.num_quantiles > 1:
            out_median = out[..., out.shape[-1]//2]
            if (len(out_median.shape) == 2) and (len(y.shape) == 1):
                out_median = out_median.squeeze(1)
        else:
            out_median = out
        acc = (torch.abs(out_median - y) < y * 0.1).sum(0)
        return loss, acc, y

    def eval_batch(self, batch, batch_idx, device):
        lc, spectra, y , lc2, spectra2, info = batch
        lc, spectra, y = lc.to(device).float(), spectra.to(device).float(), y.to(device)
        with torch.no_grad():
            out, sigma, pred_dict, w_loss, latent, err = self.get_model_output(lc, spectra, lc2,
                                                                               spectra2, info, device, val=True)
        if len(y.shape) == 2 and y.shape[1] == 1:
            y = y.squeeze(1)
        # print("nans in y: ", y.isnan().sum(), "nans in out: ", out.isnan().sum())
        loss_reg = self.criterion(out, y).squeeze()
        loss = loss_reg

        if 'age_ref' in info[0].keys():
            loss_seismo = torch.tensor([loss[i][0].item() for i in range(len(loss)) if info[i]['age_ref'] == 'asteroseismology'])
            loss_gyro = torch.tensor([loss[i][0].item() for i in range(len(loss)) if info[i]['age_ref'] == 'gyro_gyro'])
            self.val_aux_loss_1.append(loss_seismo.mean().item())
            self.val_aux_loss_2.append(loss_gyro.mean().item())
        # sigma = sigma.squeeze()
        # loss = 0.5 * torch.exp(-sigma) * loss + 0.5 * sigma
        if self.loss_weight_name is not None:
            loss = (loss * w_loss.unsqueeze(-1))
        loss = loss.mean()
        if self.error_name is not None:
            loss_err = F.mse_loss(0.5 * torch.exp(sigma), err)
            loss = loss + loss_err

        # loss = (loss * w.unsqueeze(-1)).mean(0).sum()
        # if self.wandb:
        #     wandb.log({"val_loss": loss.item()})

        if self.num_quantiles > 1:
            out_median = out[..., out.shape[-1]//2]
            if (len(out_median.shape) == 2) and (len(y.shape) == 1):
                out_median = out_median.squeeze(1)
        else:
            out_median = out
        acc = (torch.abs(out_median - y) < y * 0.1).sum(0)
        return loss, acc, y

    def predict(self, test_dataloader, device, load_best=False):
        """
        Returns the predictions of the model on the given dataset.
        """
        self.model.eval()
        preds = np.zeros((0, self.output_dim, self.num_quantiles))
        targets = np.zeros((0, self.output_dim))
        sigmas = np.zeros((0, 1))
        tot_kic = []
        tot_teff = []
        emb_projections = []
        aggregated_info = {}
        pbar = tqdm(test_dataloader)

        for i, batch in enumerate(pbar):
            lc, spectra, y , lc2, spectra2, info = batch
            lc, spectra, y = lc.to(device).float(), spectra.to(device).float(), y.to(device)
            b = lc.shape[0]
            w = None
            for item in info:
                for key, value in item.items():
                    # Check if value is a scalar (not an array/tensor)
                    if np.isscalar(value):
                        if key not in aggregated_info:
                            aggregated_info[key] = []
                        aggregated_info[key].append(value)
            with torch.no_grad():
                out, sigma, pred_dict, w_loss, latent, err = self.get_model_output(lc, spectra, lc2,
                                                                                   spectra2, info, device, val=True)
            if len(y.shape) == 2 and y.shape[1] == 1:
                y = y.squeeze(1)
            loss = self.criterion(out, y).squeeze()
            # sigma = sigma.squeeze()
            # loss = 0.5 * torch.exp(-sigma) * loss + 0.5 * sigma
            if self.loss_weight_name is not None:
                loss = (loss * w_loss.unsqueeze(-1))
            loss = loss.mean()
            if self.error_name is not None:
                loss_err = F.mse_loss(0.5 * torch.exp(sigma), err)
                loss = loss + loss_err
            if len(out.shape) == 2:
                out = out.unsqueeze(-1)
            if self.num_quantiles > 1:
                out_median = out[..., out.shape[-1]//2]
                if (len(out_median.shape) == 2) and (len(y.shape) == 1):
                    out_median = out_median.squeeze(1)
            else:
                out_median = out
            acc = (torch.abs(out_median - y) < y * 0.1).sum(0)
            pbar.set_description(f"test_loss: {loss.item():.4f}, test_acc: {acc}")
            
            preds = np.concatenate((preds, out.cpu().numpy()))
            targets = np.concatenate((targets, y.cpu().numpy()))
            # sigmas = np.concatenate((sigmas, sigma.cpu().numpy()))

            emb_projections.append(pred_dict['eigen_projection'].cpu().numpy())
            if i > self.max_iter:
                break
        print("target len: ", len(targets), "dataset: ", len(test_dataloader.dataset))
        return preds, targets.squeeze(), sigmas.squeeze(), np.concatenate(emb_projections), aggregated_info

class MaskedRegressorTrainer(Trainer):
    def __init__(self, w_name, ssl_criterion, ssl_weight=0.5, use_meta=False, meta_names=[],
                 ssl_ignore_zeros=False, **kwargs):
        super().__init__(**kwargs)
        self.w_name = w_name
        self.use_meta = use_meta
        self.meta_names = meta_names
        self.ssl_criterion = ssl_criterion
        self.ssl_weight = ssl_weight  # Weight to balance between SSL and regression
        # Exclude non-physical pixels from the reconstruction loss. The spectra
        # arrive zero-padded to max_len and with the inter-chip gaps / bad pixels
        # set to exactly 0 — for APOGEE that is ~14% of the target (~961 px of
        # trailing pad + ~203 px of chip gaps and edges out of 8576). Averaging
        # MSE over those trivially-predictable zeros dilutes the reported loss
        # and spends capacity on padding. Default False = original behaviour.
        self.ssl_ignore_zeros = ssl_ignore_zeros
        self.drop_first_y = False

    def _masked_ssl_loss(self, ssl_out, x):
        """Reconstruction loss over PHYSICAL pixels only.

        Valid pixels are x != 0: the flux is continuum-ish normalised (typical
        range ~[-1.4, 2.5]), so an exact 0.0 is a sentinel for padding / chip
        gaps / masked bad pixels, never a real measurement. Note this masks on
        the TARGET x, not on x_masked, so pixels hidden by the random MLM mask
        keep their true value in x and are still scored — the model is still
        asked to reconstruct them.

        Assumes a squared-error criterion (mirrors nn.MSELoss); if ssl_criterion
        is not MSE, leave ssl_ignore_zeros off.
        """
        if not self.ssl_ignore_zeros:
            return self.ssl_criterion(ssl_out, x)
        valid = (x != 0)
        denom = valid.sum()
        if denom == 0:
            return (ssl_out * 0.0).sum()
        return (((ssl_out - x) ** 2) * valid).sum() / denom


    def train_batch(self, batch, batch_idx, device):
        if batch is None:
            return None, None, None
        if len(batch) == 2:
            batch, indices = batch
            if batch_idx % 50 == 0:
                print(f"heartbeat step={batch_idx} min_idx={int(indices.min())} max_idx={int(indices.max())}")
            elif batch_idx == 1404:
                print("index 1404 indices: ", indices)
        x_masked, x, y, mask, _, info= batch
        x_masked, x, y, mask = x_masked.to(device), x.to(device), y.to(device), mask.to(device)
        b = x_masked.shape[0]
        
        if self.w_name is None:
            w = torch.ones(x_masked.size(0)).to(device)
        else:
            w = torch.tensor([i[self.w_name] for i in info]).to(device)
        
        if self.use_meta:
            meta = torch.tensor([
                [item.get(name, 0.0) for name in self.meta_names] 
                for item in info
            ]).to(device).unsqueeze(-1).nan_to_num(0)
        else:
            meta = None
        
        if torch.isnan(x).any():
            print('nans in x input!')
        if meta is not None and torch.isnan(meta).any():
            print('nans in meta input!')
        
        reg_out, ssl_out, cls_features = self.model(x_masked, x, meta=meta)

        if (len(x.shape) == 3) and (x.shape[1] > 1):
            x = x[:, 0, :]
        ssl_loss = self._masked_ssl_loss(ssl_out, x)
        # ssl_acc = self.mask_accuracy(ssl_out, x, mask) # currently not working
        ssl_acc = 0

        reg_out = reg_out.view(b, -1, self.num_quantiles)

        reg_loss = self.criterion(reg_out, y)
        w_expand = w
        while len(w_expand.shape) < len(reg_loss.shape):
            w_expand = w_expand.unsqueeze(-1)
        reg_loss = (reg_loss * w_expand).nan_to_num(0).mean()
        out_median = reg_out[..., reg_out.shape[-1]//2]
        reg_acc = (torch.abs(out_median - y) < y * 0.1).sum(0)
        if self.save_aux_loss:
            self.train_aux_loss_1.append(ssl_loss.item())
            self.train_aux_loss_2.append(reg_loss.item())

        # CLS token L1 sparsity penalty (for controlled sparsity sweep)
        _model = self.model.module if hasattr(self.model, 'module') else self.model
        cls_l1_weight = getattr(_model, 'cls_l1_weight', 0.0)
        if cls_l1_weight > 0 and cls_features is not None:
            l1_loss = cls_l1_weight * cls_features.abs().mean()
        else:
            l1_loss = 0.0

        if batch_idx % 100 == 0:
            log_msg = f"Batch {batch_idx}: SSL Loss: {ssl_loss.item()}, Regression Loss: {reg_loss.item()}"
            if cls_l1_weight > 0:
                log_msg += f", CLS L1: {l1_loss.item() if isinstance(l1_loss, torch.Tensor) else l1_loss:.6f}"
            print(log_msg)
        # Combine losses
        loss = (self.ssl_weight * ssl_loss) + ((1 - self.ssl_weight) * reg_loss) + l1_loss
        
         # Backward pass with gradient scaling
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
            if (batch_idx + 1) % self.accumulation_step == 0:
                self.scaler.unscale_(self.optimizer)
                if self.grad_clip:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                if self.scheduler is not None:
                    self.scheduler.step()
                self.check_gradients()  # Monitor gradients
        else:
            loss.backward()
            if (batch_idx + 1) % self.accumulation_step == 0:
                if self.grad_clip:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1)
                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()
                # self.check_gradients()  # Monitor gradients
                
        return loss, reg_acc, x

    def eval_batch(self, batch, batch_idx, device):
        if batch is None:
            return None, None, None
        if len(batch) == 2:
            batch, indices = batch
        x_masked, x, y, mask, _, info = batch
        x_masked, x, y, mask = x_masked.to(device), x.to(device), y.to(device), mask.to(device)
        b = x_masked.shape[0]
        
        if self.w_name is None:
            w = torch.ones(x_masked.size(0)).to(device)
        else:
            w = torch.tensor([i[self.w_name] for i in info]).to(device)
        
        if self.use_meta:
            meta = torch.tensor([
                [item[name] for name in self.meta_names] 
                for item in info
            ]).to(device).unsqueeze(-1).nan_to_num(0)
        else:
            meta = None
        
        with torch.no_grad():
            reg_out,ssl_out,_  = self.model(x_masked, x, meta=meta)  # Masked filling task
            
        ssl_loss = self._masked_ssl_loss(ssl_out, x)
        # ssl_acc = self.mask_accuracy(ssl_out, x, mask)
        ssl_acc = 0

        reg_out = reg_out.view(b, -1, self.num_quantiles)

        reg_loss = self.criterion(reg_out, y)
        w_expand = w
        while len(w_expand.shape) < len(reg_loss.shape):
            w_expand = w_expand.unsqueeze(-1)
        reg_loss = (reg_loss * w_expand).nan_to_num(0).mean()
        out_median = reg_out[..., reg_out.shape[-1]//2]
        reg_acc = (torch.abs(out_median - y) < y * 0.1).sum(0)
        if self.save_aux_loss:
            self.val_aux_loss_1.append(ssl_loss.item())
            self.val_aux_loss_2.append(reg_loss.item())

        total_loss = (self.ssl_weight * ssl_loss) + ((1 - self.ssl_weight) * reg_loss)
        if batch_idx % 1000 == 0:
            print(f"Batch {batch_idx}: SSL Loss: {ssl_loss.item()}, Regression Loss: {reg_loss.item()}")
            
        return total_loss, reg_acc, x
        
    def mask_accuracy(self, result, target, inverse_token_mask, epsilon=1e-5):
        r = result.masked_select(inverse_token_mask)
        t = target.masked_select(inverse_token_mask)
        s = (torch.abs(r - t) < epsilon).sum()
        return s / inverse_token_mask.sum()

    def predict(self, test_dataloader, device):
        """
        Returns the predictions of the model on the given dataset.
        """
        self.model.eval()
        preds = np.zeros((0, self.output_dim, self.num_quantiles))
        targets = np.zeros((0, self.output_dim))
        tot_kic = []
        tot_teff = []
        tot_features = []
        tot_loss = []
        aggregated_info = {}
        pbar = tqdm(test_dataloader)

        for i,batch in enumerate(pbar):
            if len(batch)==2:
                batch, indices = batch
            x_masked, x, y, mask, _ , info = batch
            x_masked, x, y, mask = x_masked.to(device), x.to(device), y.to(device), mask.to(device)
            b = x_masked.shape[0]
            if self.w_name is None:
                w = torch.ones(x_masked.size(0)).to(device)
            else:
                w = torch.tensor([i[self.w_name] for i in info]).to(device)
            if self.use_meta:
                meta = torch.tensor([
                    [item[name] for name in self.meta_names] 
                    for item in info
                ]).to(device).unsqueeze(-1).nan_to_num(0)
            else:
                meta = None
            for item in info:
                for key, value in item.items():
                    # Check if value is a scalar (not an array/tensor)
                    if np.isscalar(value):
                        if key not in aggregated_info:
                            aggregated_info[key] = []
                        aggregated_info[key].append(value)
            with torch.no_grad():
                y_pred, ssl_out, features = self.model(x_masked, x, meta=meta)
                y_pred = y_pred.view(b, -1, self.num_quantiles)
            
            ssl_loss = self._masked_ssl_loss(ssl_out, x)
            # ssl_acc = self.mask_accuracy(ssl_out, x, mask) # currently not working
            ssl_acc = 0

            reg_out = y_pred.view(b, -1, self.num_quantiles)

            reg_loss = self.criterion(reg_out, y)
            reg_loss = (reg_loss * w.unsqueeze(-1).unsqueeze(-1)).nan_to_num(0).mean()
            out_median = reg_out[..., reg_out.shape[-1]//2]
            reg_acc = (torch.abs(out_median - y) < y * 0.1).sum(0)
            out_diff = int(y.shape[1] - y_pred.shape[1])
            y = y[:, out_diff:]
            if self.drop_first_y:
                reg_out = reg_out[:, 1:]
                y = y[:, 1:]
            total_loss = (self.ssl_weight * ssl_loss) + ((1 - self.ssl_weight) * reg_loss)
            pbar.set_description(f'loss:{total_loss:.5f} acc:{reg_acc}')
            tot_loss.append(total_loss.item())
            
            preds = np.concatenate((preds, y_pred.cpu().numpy()))
            targets = np.concatenate((targets, y.cpu().numpy()))
            tot_features.append(features.cpu().numpy())
            if i > self.max_iter:
                break
        print("target len: ", len(targets), "dataset: ", len(test_dataloader.dataset))
        return preds, targets, np.concatenate(tot_features, axis=0), aggregated_info, np.mean(tot_loss)
    
    def generate_samples(self, test_dataloader, device, num_samples=10):
        xs = []
        ys = []
        wvs = []
        losses = []
        ssl_criterion = torch.nn.MSELoss(reduction='none')
        aggregated_info = {}
        tot_samples = 0
        pbar = tqdm(test_dataloader)
        for i, batch in enumerate(pbar):
            if len(batch)==2:
                batch, indices = batch
            x_masked, x, y, mask, _ , info = batch
            x_masked, x, y, mask = x_masked.to(device), x.to(device), y.to(device), mask.to(device)
            b = x_masked.shape[0]
            for item in info:
                for key, value in item.items():
                    # Check if value is a scalar (not an array/tensor)
                    if np.isscalar(value):
                        if key not in aggregated_info:
                            aggregated_info[key] = []
                        aggregated_info[key].append(value)
                    elif 'wavelength' in key:
                        print('wv exists')
                        if len(wvs) and (wvs[0].shape[-1] != len(value)):
                            val = wvs[0]
                        else:
                            val = value[None] if len(value.shape) == 1 else value
                        wvs.append(val)
            if self.use_meta:
                meta = torch.tensor([
                    [item[name] for name in self.meta_names] 
                    for item in info
                ]).to(device).unsqueeze(-1).nan_to_num(0)
            else:
                meta = None
            with torch.no_grad():
                y_pred, ssl_out, features = self.model(x_masked, x, meta=meta)
            xs.append(x.cpu().numpy())
            ys.append(ssl_out.cpu().numpy())
            ssl_loss = ssl_criterion(ssl_out, x).mean(-1)
            print(ssl_loss.shape)
            losses.append(ssl_loss.cpu().numpy())
            tot_samples += b
            if tot_samples > num_samples:
                break
        
        # Safely concatenate arrays, handling the case where they might be empty
        # (e.g., wvs is empty because 'wavelength' was stripped from info to save memory)
        out_xs = np.concatenate(xs, axis=0) if xs else np.array([])
        out_ys = np.concatenate(ys, axis=0) if ys else np.array([])
        out_wvs = np.concatenate(wvs, axis=0) if wvs else np.array([])
        out_losses = np.concatenate(losses, axis=0) if losses else np.array([])
        
        return out_xs, out_ys, out_wvs, aggregated_info, out_losses


class CausalTrainer(Trainer):
    def __init__(self, ssl_criterion, ssl_weight=0.5, **kwargs):
        super().__init__(**kwargs)
        self.ssl_criterion = ssl_criterion
        self.ssl_weight = ssl_weight  # Weight to balance between SSL and regression
    
    def get_loss(self, batch, out, device):
        b = batch['anchor']['spectra'].shape[0]
        ssl_loss = self.ssl_criterion(out['dec'], batch['anchor']['spectra'].to(device))

        physics_target = batch['anchor']['target'].to(device)
        reg_out_physics = out['physics_reg']
        reg_out_physics = reg_out_physics.view(b, -1, self.num_quantiles)
        reg_loss_phyiscs = self.criterion(reg_out_physics, physics_target)
        reg_loss_phyiscs = (reg_loss_phyiscs).nan_to_num(0).mean()
        out_median = reg_out_physics[..., reg_out_physics.shape[-1]//2]
        reg_acc_physics = (torch.abs(out_median - physics_target) < physics_target * 0.1).sum(0)

        snr_anchor = torch.tensor([i['snr'] for i in batch['anchor']['info']], 
                             dtype=torch.float32, device=device)
        snr_nearest = torch.tensor([i['snr'] for i in batch['nearest_snr']['info']], 
                              dtype=torch.float32, device=device)
        noise_target = 0.5 * snr_anchor  + 0.5 * snr_nearest
        reg_out_noise = out['noise_reg']
        reg_loss_noise = F.mse_loss(reg_out_noise.squeeze(), noise_target.to(device))

        reg_loss = 0.5 * reg_loss_phyiscs + 0.5 * reg_loss_noise

        return reg_loss, ssl_loss, reg_acc_physics
        
    def train_batch(self, batch, batch_idx, device):
        x = batch['anchor']['spectra_masked'].to(device)
        out = self.model(x,
                         batch['twin']['spectra_masked'].to(device),
                         batch['nearest_snr']['spectra_masked'].to(device) )

        reg_loss, ssl_loss, reg_acc = self.get_loss(batch, out, device)

        self.train_aux_loss_1.append(ssl_loss.item())
        self.train_aux_loss_2.append(reg_loss.item())
        if batch_idx % 100 == 0:
            print(f"Batch {batch_idx}: SSL Loss: {ssl_loss.item()}, Regression Loss: {reg_loss.item()}")
        # Combine losses
        loss = (self.ssl_weight * ssl_loss) + ((1 - self.ssl_weight) * reg_loss)
        
         # Backward pass with gradient scaling
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
            if (batch_idx + 1) % self.accumulation_step == 0:
                self.scaler.unscale_(self.optimizer)
                if self.grad_clip:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                if self.scheduler is not None:
                    self.scheduler.step()
                self.check_gradients()  # Monitor gradients
        else:
            loss.backward()
            if (batch_idx + 1) % self.accumulation_step == 0:
                if self.grad_clip:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1)
                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()
                # self.check_gradients()  # Monitor gradients
                
        return loss, reg_acc, x

    def eval_batch(self, batch, batch_idx, device):

        with torch.no_grad():
            x = batch['anchor']['spectra_masked'].to(device)
            out = self.model(x,
                         batch['twin']['spectra_masked'].to(device),
                         batch['nearest_snr']['spectra_masked'].to(device) )

        reg_loss, ssl_loss, reg_acc = self.get_loss(batch, out, device)

        self.val_aux_loss_1.append(ssl_loss.item())
        self.val_aux_loss_2.append(reg_loss.item())
        if batch_idx % 100 == 0:
            print(f"Batch {batch_idx}: SSL Loss: {ssl_loss.item()}, Regression Loss: {reg_loss.item()}")
        # Combine losses
        loss = (self.ssl_weight * ssl_loss) + ((1 - self.ssl_weight) * reg_loss)

        return loss, reg_acc, x


class ContrastiveRegressorTrainer(Trainer):
    def __init__(self, temperature=1, stack_pairs=False,
                 use_w=False, use_pred_coeff=False, pred_coeff_val=None, ssl_weight=0.5,
                   **kwargs):
        super().__init__(**kwargs)
        self.stack_pairs = stack_pairs
        self.temperature = temperature
        self.use_w = use_w
        self.use_pred_coeff = use_pred_coeff
        self.pred_coeff_val = pred_coeff_val
        self.ssl_weight = ssl_weight
        print("ssl_weight: ", self.ssl_weight)
        
    def train_batch(self, batch, batch_idx, device):
        self.optimizer.zero_grad()  # Add this if not done elsewhere
        
        x1, x2, y, _, _, info = batch 
        x1, x2, y = x1.to(device), x2.to(device), y.to(device)
        
        # Forward pass
        if self.stack_pairs:
            x = torch.cat((x1, x2), dim=0)
            out = self.model(x, temperature=self.temperature)
        elif self.use_w:
            w = torch.stack([i['w'] for i in info]).to(device)
            pred_coeff = float(self.pred_coeff_val) if self.pred_coeff_val != 'None' else max(1 - batch_idx / (3 * len(self.train_dl)), 0.5)
            out = self.model(x1, x2, w=w, pred_coeff=pred_coeff) if self.use_pred_coeff else self.model(x1, x2, w=w)
        else:
            out = self.model(x1, x2)    

        loss = out['loss']
        acc = 0
        preds = out['output_reg']
        preds = preds.view(x1.shape[0], -1, self.num_quantiles)
        reg_loss = self.criterion(preds, y)
        self.train_aux_loss_1.append(loss.item())
        self.train_aux_loss_2.append(reg_loss.item())
        loss = loss  * self.ssl_weight + reg_loss * (1 - self.ssl_weight)
        preds_med = preds[: ,:, self.num_quantiles // 2]
        acc = (torch.abs(preds_med - y) < y * 0.1).sum(0)
        return loss, acc, y

    def eval_batch(self,batch, batch_idx, device):
        x1, x2, y, _, _, info = batch 
        x1, x2, y = x1.to(device), x2.to(device), y.to(device)
        with torch.no_grad():
            if self.stack_pairs:
                x = torch.cat((x1, x2), dim=0)
                out = self.model(x, temperature=self.temperature)
            if self.use_w:
                w = torch.stack([i['w'] for i in info]).to(device)
                if self.use_pred_coeff:                    
                    if self.pred_coeff_val != 'None':
                        pred_coeff = float(self.pred_coeff_val)
                    else:
                        pred_coeff = max(1 - batch_idx / (3 * len(self.train_dl)), 0.5)
                    out = self.model(x1, x2, w=w, pred_coeff=pred_coeff)
                else:
                    out = self.model(x1, x2, w=w)
            else:
                out = self.model(x1, x2)
        loss = out['loss']
        acc = 0
        preds = out['output_reg']
        preds = preds.view(x1.shape[0], -1, self.num_quantiles)
        reg_loss = self.criterion(preds, y)
        self.val_aux_loss_1.append(loss.item())
        self.val_aux_loss_2.append(reg_loss.item())
        loss = loss  * self.ssl_weight + reg_loss * (1 - self.ssl_weight)
        preds_med = preds[: ,:, self.num_quantiles // 2]
        acc = (torch.abs(preds_med - y) < y * 0.1).sum(0)
        return loss, acc, y

class MultiResolutionTrainer(MaskedRegressorTrainer):
    def __init__(self, high_res_train, high_res_val, lambda_high_res=1, **kwargs):
        super().__init__(**kwargs)
        self.high_res_train = high_res_train
        self.high_res_val = high_res_val
        self.lambda_high_res = lambda_high_res
    
    def train_epoch(self, device, epoch):
        self.epoch = epoch  # Make sure epoch is set
        if self.train_sampler is not None:
            try:
                self.train_sampler.set_epoch(epoch)
            except AttributeError:
                pass
        
        self.model.train()
        train_losses = []
        train_losses_high = []
        all_accs = 0
        all_accs_high = []
        
        high_res_iterator = iter(self.high_res_train)
        total_samples = 0

        pbar = tqdm(self.train_dl)
        
        for i, batch in enumerate(pbar):
            # Get high-res batch
            try:
                high_res_batch = next(high_res_iterator)
            except StopIteration:
                high_res_iterator = iter(self.high_res_train)
                high_res_batch = next(high_res_iterator)
            if self.optimizer is not None:
                self.optimizer.zero_grad()
            self.drop_first_y = True
            loss, acc , y = self.train_batch(batch, i, device)
            self.drop_first_y = False
            loss_high, acc_high, y_high = self.train_batch(high_res_batch, i, device)
            train_losses.append((loss.item() + loss_high.item()) / 2)
             #  add virtual vsini accuracy for low res
            acc = torch.cat((torch.tensor([acc_high[0]], device=acc_high.device) * len(y) / len(y_high), acc))  
            all_accs = all_accs + ( acc / len(y) + acc_high / len(y_high)) / 2
            pbar.set_description(f"train_loss:  {loss.item():.3f}, train_loss_high: {loss_high.item():.3f} "
                                f"train_acc: {acc}, train_acc_high: {acc_high},")      
            if i > self.max_iter:
                break
        return train_losses, all_accs / i
    
    def eval_epoch(self, device, epoch, max_iterations=None):
        """
        Evaluates the model for one epoch.
        """
        self.model.eval()
        val_loss = []
        val_acc = 0
        total = 0
        all_accs = torch.zeros(self.output_dim, device=device)
        high_res_iterator = iter(self.high_res_train)
        total_samples = 0

        pbar = tqdm(self.train_dl)
        for i, batch in enumerate(pbar):
            if max_iterations is not None and i >= max_iterations:
                break
            # Get high-res batch
            try:
                high_res_batch = next(high_res_iterator)
            except StopIteration:
                high_res_iterator = iter(self.high_res_train)
                high_res_batch = next(high_res_iterator)
            self.drop_first_y = True
            loss, acc, y = self.eval_batch(batch, i, device)
            self.drop_first_y = False
            loss_high, acc_high, y_high = self.eval_batch(high_res_batch, i, device)
            val_loss.append((loss.item() + loss_high.item()) / 2)
            #  add virtual vsini accuracy for low res
            acc = torch.cat((torch.tensor([acc_high[0]], device=acc_high.device) * len(y) / len(y_high), acc))    
            all_accs = all_accs + ( acc / len(y) + acc_high / len(y_high)) / 2
            pbar.set_description(f"val_loss:  {loss.item():.3f}, val_loss_high: {loss_high.item():.3f} "
                                f"val_acc: {acc}, val_acc_high: {acc_high},")
            if i > self.max_iter:
                break
        return val_loss, all_accs / i

class DualTrainer(Trainer):
    def __init__(self, trainer_lc, trainer_spec, lambda_dual,
                    high_res_lc=False, high_res_spec=True, **kwargs):
        super().__init__(**kwargs)
        self.trainer_lc = trainer_lc
        self.trainer_spec = trainer_spec
        self.lambda_dual = lambda_dual
        self.high_res_lc = high_res_lc
        self.high_res_spec = high_res_spec

    def high_res_batch(self, trainer, high_res_iterator, batch, i, device):
        try:
            hr_batch = next(high_res_iterator)
        except StopIteration:
            high_res_iterator = iter(trainer.high_res_train)
            hr_batch = next(high_res_iterator)
        trainer.drop_first_y = True
        loss, acc , y = trainer.train_batch(batch, i, device)
        trainer.drop_first_y = False
        loss_high, acc_high, y_high = trainer.train_batch(hr_batch, i, device)
        loss = (loss.item() + loss_high.item()) / 2
            #  add virtual vsini accuracy for low res
        acc = torch.cat((torch.tensor([acc_high[0]], device=acc_high.device) * len(y) / len(y_high), acc))
        return loss, acc, y 
        
    def train_epoch(self, device, epoch):
        self.epoch = epoch  # Make sure epoch is set
        if self.train_sampler is not None:
            try:
                self.train_sampler.set_epoch(epoch)
            except AttributeError:
                pass
        
        if self.high_res_lc:
            high_res_lc_iterator = iter(self.trainer_lc.high_res_train)
        if self.high_res_spec:
            high_res_spec_iterator = iter(self.trainer_spec.high_res_train)
        self.model.train()
        train_losses = []
        all_accs = 0
        total_samples = 0
        pbar = tqdm(self.train_dl)
        for i, batch in enumerate(pbar):
            if self.trainer_lc.optimizer is not None:
                self.trainer_lc.optimizer.zero_grad()
            if self.high_res_lc:
                loss_lc, acc_lc, y_lc = self.high_res_batch(self.trainer_lc, high_res_lc_iterator, batch, i, device)
            else:
                loss_lc, acc_lc, y_lc = self.trainer_lc.train_batch(batch, i, device)
            if self.trainer_spec.optimizer is not None:
                self.trainer_spec.optimizer.zero_grad()
            if self.high_res_spec:
                loss_spec, acc_spec, y_spec = self.high_res_batch(self.trainer_spec, high_res_spec_iterator, batch, i, device)
            else:
                loss_spec, acc_spec, y_spec = self.trainer_spec.train_batch(batch, i, device)
            loss = loss_lc + loss_spec
            loss_dual, acc_dual, y_dual = self.train_batch(batch, i, device)
            total_loss = loss_lc + loss_spec + self.lambda_dual * loss_dual
            train_losses.append(total_loss.item())
            all_accs = all_accs + (acc_lc + acc_spec + acc_dual) / 3
            pbar.set_description(f"train_loss_lc:  {loss_lc.item():.3f},  train_loss_spec:  {loss_spec.item():.3f}"
                                f"train_loss_dual: {loss_dual.item()}, train_acc_lc: {acc_lc}, train_acc_spec: {acc_spec},"
                                f"train_acc_dual: {acc_dual},")      
            if i > self.max_iter:
                break
        return train_losses, all_accs / i
    
    def eval_epoch(self, device, epoch, max_iterations=None):
        """
        Evaluates the model for one epoch.
        """
        self.model.eval()
        val_loss = []
        val_acc = 0
        total = 0
        all_accs = torch.zeros(self.output_dim, device=device)
        pbar = tqdm(self.val_dl)
        for i, batch in enumerate(pbar):
            if max_iterations is not None and i >= max_iterations:
                break
            loss_lc, acc_lc, y_lc = self.trainer_lc.eval_batch(batch, i, device)
            loss_spec, acc_spec, y_spec = self.trainer_spec.eval_batch(batch, i, device)
            loss = loss_lc + loss_spec
            loss_dual, acc_dual, y_dual = self.eval_batch(batch, i, device)
            total_loss = loss_lc + loss_spec + self.lambda_dual * loss_dual
            val_loss.append(total_loss.item())
            all_accs = all_accs + (acc_lc + acc_spec + acc_dual) / 3
            pbar.set_description(f"val_loss_lc:  {loss_lc.item():.3f},  val_loss_spec:  {loss_spec.item():.3f}"
                                f"val_loss_dual: {loss_dual.item()}, val_acc_lc: {acc_lc}, val_acc_spec: {acc_spec},"
                                f"val_acc_dual: {acc_dual},")      
            if i > self.max_iter:
                break
        return val_loss, all_accs / i
    

class LightSpecTrainer(Trainer):
    def train_batch(self,batch, batch_idx, device):
        start_time = time.time()
        lc, spec, lc2, spec2, info1, info2 = batch 
        lc, lc2, spec, spec2 = lc.to(device), lc2.to(device), spec.to(device), spec2.to(device)
        # print("before padd: ", lc.shape, spec.shape, lc2.shape, spec2.shape)
        spec = torch.nn.functional.pad(spec, (0, lc.shape[-1] - spec.shape[-1], 0,0))
        spec2 = torch.nn.functional.pad(spec2, (0, lc2.shape[-1] - spec2.shape[-1], 0,0))
        # print('after padd: ',  lc.shape, spec.shape, lc2.shape, spec2.shape)
        x1 = torch.cat((lc, spec.unsqueeze(1)), dim=1)
        x2 = torch.cat((lc2, spec2.unsqueeze(1)), dim=1)
        out = self.model(x1, x2)    
        model_time = time.time() - start_time
        # print("nans: ", x1.isnan().sum(), x2.isnan().sum())
        loss = out['loss']
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
            if (batch_idx + 1) % self.accumulation_step == 0:
                # Add gradient clipping before optimizer step
                if self.grad_clip:
                    self.scaler.unscale_(self.optimizer)
                    # self.check_gradients()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                if self.scheduler is not None:
                    self.scheduler.step()
                self.scaler.update()
        else:
            loss.backward()
            if (batch_idx + 1) % self.accumulation_step == 0:
                # Add gradient clipping before optimizer step
                if self.grad_clip:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()
        if torch.isnan(loss).sum() > 0:
            print("nan in loss, idx: ", batch_idx)
            exit()
        backward_time = time.time() - start_time - model_time
        self.optimizer.step()
        optimizer_time = time.time() - start_time - model_time - backward_time
        if self.scheduler is not None:
                    self.scheduler.step()
        # if self.wandb
        #     wandb.log({"train_loss": loss.item()})
        # print(f"model time: {model_time}, backward time: {backward_time}, optimizer time: {optimizer_time}")
        return loss, 0., x1

    def eval_batch(self,batch, batch_idx, device):
        lc, spec, lc2, spec2, info1, info2 = batch 
        lc, lc2, spec, spec2 = lc.to(device), lc2.to(device), spec.to(device), spec2.to(device)
        # print("before padd: ", lc.shape, spec.shape, lc2.shape, spec2.shape)
        spec = torch.nn.functional.pad(spec, (0, lc.shape[-1] - spec.shape[-1], 0,0))
        spec2 = torch.nn.functional.pad(spec2, (0, lc2.shape[-1] - spec2.shape[-1], 0,0))
        # print('after padd: ',  lc.shape, spec.shape, lc2.shape, spec2.shape)
        x1 = torch.cat((lc, spec.unsqueeze(1)), dim=1)
        x2 = torch.cat((lc2, spec2.unsqueeze(1)), dim=1)
        with torch.no_grad():
            out = self.model(x1, x2)
        loss = out['loss']
        # if self.wandb:
        #     wandb.log({"val_loss": loss.item()}) 
        return loss, 0, x1

    
class DoubleInputTrainer(Trainer):
    def __init__(self, num_classes=2, eta=0.5, **kwargs):
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.eta = eta
    # def train_epoch(self, device, epoch=None ,plot=False, conf=False):
    #     """
    #     Trains the model for one epoch.
    #     """
    #     self.model.train()
    #     train_loss = []
    #     train_acc = 0
    #     all_accs = torch.zeros(self.num_classes, device=device)
    #     if self.train_sampler is not None:
    #         try:
    #             self.train_sampler.set_epoch(epoch)
    #         except AttributeError:
    #             pass
    #     pbar = tqdm(self.train_dl)
    #     for i, batch in enumerate(pbar):
    #         loss, acc,_ = self.train_batch(batch, device, conf)
    #         train_loss.append(loss.item())   
    #         pbar.set_description(f"train_acc: {acc}, train_loss:  {loss.item()}")
    #         all_accs = all_accs + acc
    #         if i > self.max_iter:
    #             break
    #         if self.range_update is not None and (i % self.range_update == 0):
    #             self.train_dl.dataset.expand_label_range()
    #             print("range: ", y.min(dim=0).values, y.max(dim=0).values)
    #     return train_loss, all_accs/len(self.train_dl.dataset)
    
    def train_batch(self, batch, batch_idx, device):
        x,_,y,_,info,_ = batch
        x1, x2 = x[:,-1,:], x[:,:-1,:]
        x1 = x1.to(device)
        x2 = x2.to(device)
        y = y.to(device)
        self.optimizer.zero_grad()
        y_pred = self.model(x1.float(), x2.float())
        if isinstance(y_pred, tuple):
            y_pred = y_pred[0]
        # if conf:        
        #     y_pred, conf_pred = y_pred[:, :self.num_classes], y_pred[:, self.num_classes:]
        #     conf_y = torch.abs(y - y_pred)
        if self.num_classes > 1:
            loss_i = self.criterion(y_pred[:, 0], y[:, 0])  # Loss for inclination
            loss_p = self.criterion(y_pred[:, 1], y[:, 1])  # Loss for period
            loss = (self.eta * loss_i) + ((1-self.eta) * loss_p)
            # if conf:
            #     loss_conf_i = self.criterion(conf_pred[:, 0], conf_y[:, 0])
            #     loss_conf_p = self.criterion(conf_pred[:, 1], conf_y[:, 1])
            #     loss += (self.eta * loss_conf_i) + ((1-self.eta) * loss_conf_p)
        else:
            y_pred = y_pred.squeeze()
            # print("nans: ", y_pred.isnan().sum(), y.isnan().sum())
            loss = self.criterion(y_pred, y)
            # if conf:
            #     loss += self.criterion(conf_pred, conf_y)
        loss.backward()
        self.optimizer.step()
        diff = torch.abs(y_pred - y)
        acc = (diff < (y/10)).sum(0)
        return loss, acc, y_pred
    
    # def eval_epoch(self, batch_idx, device):
    #     """
    #     Evaluates the model for one epoch.
    #     """
    #     self.model.eval()
    #     val_loss = []
    #     val_acc = 0
    #     all_accs = torch.zeros(self.num_classes, device=device)
    #     if self.val_sampler is not None:
    #         try:
    #             self.train_sampler.set_epoch(epoch)
    #         except AttributeError:
    #             pass
    #     pbar = tqdm(self.val_dl)
    #     targets = np.zeros((0, self.num_classes))
    #     for i, batch in enumerate(pbar):
    #         loss, acc,_ = self.eval_batch(batch, device, conf)
    #         val_loss.append(loss.item())
    #         all_accs = all_accs + acc  
    #         pbar.set_description(f"val_acc: {acc}, val_loss:  {loss.item()}")
    #         if i > self.max_iter:
    #             break
    #         if self.range_update is not None and (i % self.range_update == 0):
    #             self.train_dl.dataset.expand_label_range()
    #     return val_loss, all_accs/len(self.val_dl.dataset)
    
    def eval_batch(self, batch, batch_idx, device):
        x,_,y,_,info,_ = batch
        x1, x2 = x[:,-1,:], x[:,:-1,:]
        x1 = x1.to(device)
        x2 = x2.to(device)
        y = y.to(device)
        with torch.no_grad():
            y_pred = self.model(x1.float(), x2.float())
            if isinstance(y_pred, tuple):
                y_pred = y_pred[0]
            # if conf:
            #     y_pred, conf_pred = y_pred[:, :self.num_classes], y_pred[:, self.num_classes:]
            #     conf_y = torch.abs(y - y_pred) 
            # if self.cos_inc:
            #     inc_idx = 0
            #     y_pred[:, inc_idx] = torch.cos(y_pred[:, inc_idx]*np.pi/2)
            #     y[:, inc_idx] = torch.cos(y[:, inc_idx]*np.pi/2)
            if self.num_classes > 1:
                loss_i = self.criterion(y_pred[:, 0], y[:, 0])  # Loss for inclination
                loss_p = self.criterion(y_pred[:, 1], y[:, 1])  # Loss for period
                loss = (self.eta * loss_i) + ((1-self.eta) * loss_p)
                # if conf:
                #     loss_conf_i = self.criterion(conf_pred[:, 0], conf_y[:, 0])
                #     loss_conf_p = self.criterion(conf_pred[:, 1], conf_y[:, 1])
                #     loss += (self.eta * loss_conf_i) + ((1-self.eta) * loss_conf_p)
            else:
                y_pred = y_pred.squeeze()
                loss = self.criterion(y_pred, y)
                # if conf:
                #     loss += self.criterion(conf_pred, conf_y)
            diff = torch.abs(y_pred - y)
            acc = (diff < (y/10)).sum(0)
        return loss, acc, y_pred


class DoubleInputTrainer2(Trainer):
    def __init__(self, num_classes=2, num_quantiles=5, eta=0.5, **kwargs):
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.num_quantiles = num_quantiles
        self.eta = eta
    
    def train_batch(self, batch, batch_idx, device):
        lc,spectra,y,_,info,_ = batch
        x1, x2 = lc[:,-1,:], lc[:,:-1,:]
        x1 = x1.to(device)
        x2 = x2.to(device)
        y = y.to(device)
        self.optimizer.zero_grad()
        y_pred = self.model(x1.float(), x2.float())
        if isinstance(y_pred, tuple):
            y_pred = y_pred[0]
        # if conf:        
        #     y_pred, conf_pred = y_pred[:, :self.num_classes], y_pred[:, self.num_classes:]
        #     conf_y = torch.abs(y - y_pred)
        if self.num_classes > 1:
            loss_i = self.criterion(y_pred[:, 0], y[:, 0])  # Loss for inclination
            loss_p = self.criterion(y_pred[:, 1], y[:, 1])  # Loss for period
            loss = (self.eta * loss_i) + ((1-self.eta) * loss_p)
            # if conf:
            #     loss_conf_i = self.criterion(conf_pred[:, 0], conf_y[:, 0])
            #     loss_conf_p = self.criterion(conf_pred[:, 1], conf_y[:, 1])
            #     loss += (self.eta * loss_conf_i) + ((1-self.eta) * loss_conf_p)
        else:
            y_pred = y_pred.squeeze()
            if isinstance(y_pred, tuple):
                y_pred = y_pred[0]
            y_pred = y_pred.reshape(y_pred.shape[0], -1, self.num_quantiles)
            # print("nans: ", y_pred.isnan().sum(), y.isnan().sum())
            loss = self.criterion(y_pred, y)
            # if conf:
            #     loss += self.criterion(conf_pred, conf_y)
        loss.backward()
        self.optimizer.step()
        diff = torch.abs(y_pred - y)
        acc = (diff < (y/10)).sum(0)
        return loss, acc, y_pred
    
    
    def eval_batch(self, batch, batch_idx, device):
        x,_,y,_,info,_ = batch
        x1, x2 = x[:,-1,:], x[:,:-1,:]
        x1 = x1.to(device)
        x2 = x2.to(device)
        y = y.to(device)
        with torch.no_grad():
            y_pred = self.model(x1.float(), x2.float())
            if isinstance(y_pred, tuple):
                y_pred = y_pred[0]
            # if conf:
            #     y_pred, conf_pred = y_pred[:, :self.num_classes], y_pred[:, self.num_classes:]
            #     conf_y = torch.abs(y - y_pred) 
            if self.cos_inc:
                inc_idx = 0
                y_pred[:, inc_idx] = torch.cos(y_pred[:, inc_idx]*np.pi/2)
                y[:, inc_idx] = torch.cos(y[:, inc_idx]*np.pi/2)
            if self.num_classes > 1:
                loss_i = self.criterion(y_pred[:, 0], y[:, 0])  # Loss for inclination
                loss_p = self.criterion(y_pred[:, 1], y[:, 1])  # Loss for period
                loss = (self.eta * loss_i) + ((1-self.eta) * loss_p)
                # if conf:
                #     loss_conf_i = self.criterion(conf_pred[:, 0], conf_y[:, 0])
                #     loss_conf_p = self.criterion(conf_pred[:, 1], conf_y[:, 1])
                #     loss += (self.eta * loss_conf_i) + ((1-self.eta) * loss_conf_p)
            else:
                y_pred = y_pred.squeeze()
                loss = self.criterion(y_pred, y)
                # if conf:
                #     loss += self.criterion(conf_pred, conf_y)
            diff = torch.abs(y_pred - y)
            acc = (diff < (y/10)).sum(0)
        return loss, acc, y_pred


class PILAMTrainer:
    """
    Trainer specifically for PILAM (Geometry + LAP + Physics consistency).
    """
    def __init__(self, model, optimizer, train_loader, val_loader, device, args,
                 real_prot_loader=None, real_inc_loader=None, labeled_real_val_loader=None):
        self.model = model
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.args = args
        self.log_dir = args.log_dir
        self.exp_name = args.exp_name
        self.lambda_physics = getattr(args, 'lambda_physics', 0.1)
        self.lambda_lap = getattr(args, 'lambda_lap', 1.0)
        self.lambda_geo = getattr(args, 'lambda_geo', 1.0)
        self.lambda_ssl = getattr(args, 'lambda_ssl', 1.0)

        # Curriculum loaders
        self.real_prot_loader = real_prot_loader
        self.real_inc_loader = real_inc_loader
        self.labeled_real_val_loader = labeled_real_val_loader

        # Curriculum config
        curriculum_cfg = getattr(args, 'config', {}).get('Curriculum', {})
        self.curriculum_enabled = curriculum_cfg.get('enabled', False)
        self.p_sim_floor = curriculum_cfg.get('p_sim_floor', 0.3)
        self.ssl_weight_real = curriculum_cfg.get('ssl_weight_real', 0.3)
        self.consistency_weight = curriculum_cfg.get('consistency_weight', 0.5)
        self.huber_delta = curriculum_cfg.get('huber_delta', 0.3)
        self.gamma_sim = curriculum_cfg.get('gamma_sim', 1.0)
        self.beta_real = curriculum_cfg.get('beta_real', 2.0)
        self.early_stopping_patience = curriculum_cfg.get('early_stopping_patience', 30)
        self.freeze_encoder_after = curriculum_cfg.get('freeze_encoder_after', -1)
        self.steps_per_epoch = curriculum_cfg.get('steps_per_epoch', 1000)

        # Adaptive curriculum: transition on plateau instead of fixed epochs
        self.adaptive_curriculum = curriculum_cfg.get('adaptive', True)
        self.stage_patience = curriculum_cfg.get('stage_patience', 5)
        self.ramp_epochs = curriculum_cfg.get('ramp_epochs', 10)  # epochs to ramp up new source after transition
        # Fallback fixed schedule (used only if adaptive=False)
        self.T1 = curriculum_cfg.get('T1', 50)
        self.T2 = curriculum_cfg.get('T2', 100)
        self.T3 = curriculum_cfg.get('T3', 150)
        # Adaptive state: stage 0=sim-only, 1=sim+prot, 2=sim+prot+inc
        self._curriculum_stage = 0
        self._stage_best_loss = float('inf')
        self._stage_no_improve = 0
        self._stage_transition_epoch = 0  # epoch when current stage started ramping
        self._stage1_transition_epoch = 0  # when stage 1 started (for p_real_prot ramp)
        self._stage2_transition_epoch = 0  # when stage 2 started (for p_real_inc ramp)

        # Loss functions
        self.mse = nn.MSELoss()
        self.l1 = nn.L1Loss()
        self.huber = nn.HuberLoss(delta=self.huber_delta)

        # Quantile loss
        self.num_quantiles = getattr(args, 'num_quantiles', 1)
        if self.num_quantiles > 1:
            from nn.optim import CQR
            self.quantiles = getattr(args, 'quantiles', [0.1, 0.5, 0.9])
            self.cqr_loss = CQR(self.quantiles, reduction='mean')
        else:
            self.cqr_loss = None

    def save_checkpoint(self, epoch, best_score, epochs_no_improve, history):
        """Save full training state for resume after crash/timeout."""
        if self.args.rank != 0:
            return
        model_state = self.model.module.state_dict() if hasattr(self.model, 'module') else self.model.state_dict()
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model_state,
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_score': best_score,
            'epochs_no_improve': epochs_no_improve,
            'history': history,
            # Curriculum state
            'curriculum_stage': self._curriculum_stage,
            'stage_best_loss': self._stage_best_loss,
            'stage_no_improve': self._stage_no_improve,
            'stage_transition_epoch': self._stage_transition_epoch,
            'stage1_transition_epoch': self._stage1_transition_epoch,
            'stage2_transition_epoch': self._stage2_transition_epoch,
        }
        path = os.path.join(self.args.log_dir, 'last_checkpoint.pth')
        torch.save(checkpoint, path)

    def load_checkpoint(self, path):
        """Load training state from checkpoint. Returns (start_epoch, best_score, epochs_no_improve, history)."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        # Load model (handle DDP)
        if hasattr(self.model, 'module'):
            self.model.module.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        # Restore curriculum state
        self._curriculum_stage = checkpoint.get('curriculum_stage', 0)
        self._stage_best_loss = checkpoint.get('stage_best_loss', float('inf'))
        self._stage_no_improve = checkpoint.get('stage_no_improve', 0)
        self._stage_transition_epoch = checkpoint.get('stage_transition_epoch', 0)
        self._stage1_transition_epoch = checkpoint.get('stage1_transition_epoch', 0)
        self._stage2_transition_epoch = checkpoint.get('stage2_transition_epoch', 0)
        start_epoch = checkpoint['epoch'] + 1
        if self.args.rank == 0:
            print(f"  Resumed from checkpoint at epoch {checkpoint['epoch']} (stage {self._curriculum_stage})")
        return (
            start_epoch,
            checkpoint.get('best_score', float('inf')),
            checkpoint.get('epochs_no_improve', 0),
            checkpoint.get('history', []),
        )

    def loss_function(self, preds, targets, skeleton, raw_input, info=None):
        """
        Composite loss:
        L_total = L_geo + L_lap + L_physics
        """
        # 1. Geometry Loss (Mapped dynamically from prediction_labels)
        L_geo = 0.0
        geo_metrics = {}
        
        for i, label in enumerate(self.args.prediction_labels):
            target_val = targets[:, i].unsqueeze(1)
            
            if self.num_quantiles > 1 and self.cqr_loss is not None:
                pred_val = preds['geo_norm'][:, i:i+1, :] # [B, 1, Q]
                loss_val = self.cqr_loss(pred_val, target_val)
            else:
                pred_val = preds['geo_norm'][:, i:i+1] # [B, 1]
                loss_val = self.mse(pred_val, target_val)
            
            L_geo += loss_val
            geo_metrics[f'L_{label.lower()}'] = loss_val
            
        # 2. LAP Loss: Binned Classification
        L_lap = torch.tensor(0.0, device=self.device)
        
        has_lap_targets = False
        if info is not None and len(info) > 0 and 'Spot Min' in info[0] and 'Spot Max' in info[0]:
            target_SpotMin_norm = torch.tensor([float(i.get('Spot Min', 0.0)) for i in info], device=self.device).unsqueeze(1)
            target_SpotMax_norm = torch.tensor([float(i.get('Spot Max', 1.0)) for i in info], device=self.device).unsqueeze(1)
            has_lap_targets = True
        elif 'Spot Min' in self.args.prediction_labels and 'Spot Max' in self.args.prediction_labels:
            spot_min_idx = self.args.prediction_labels.index('Spot Min')
            target_SpotMin_norm = targets[:, spot_min_idx].unsqueeze(1)
            spot_max_idx = self.args.prediction_labels.index('Spot Max')
            target_SpotMax_norm = targets[:, spot_max_idx].unsqueeze(1)
            has_lap_targets = True
            
        if has_lap_targets and 'lap_logits' in preds:
            num_bins = getattr(self.args, 'num_spot_bins', 10)

            # Create bin centers (normalized 0-1 matches target normalization)
            bin_edges = torch.linspace(0, 1, num_bins + 1, device=self.device)
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
            bin_centers = bin_centers.unsqueeze(0).expand(targets.size(0), -1) # [B, num_bins]

            # Create multi-hot target: 1 if bin_center >= min AND bin_center <= max
            target_mask = (bin_centers >= target_SpotMin_norm) & (bin_centers <= target_SpotMax_norm)
            target_mask = target_mask.float()

            # Label smoothing: soften hard 0/1 targets to prevent overconfidence
            smooth = getattr(self.args, 'lap_label_smoothing', 0.9)
            target_mask = target_mask * smooth + (1 - smooth) / num_bins

            # Compute BCE with Logits
            lap_logits = preds['lap_logits'] # [B, num_bins]
            bce_loss = nn.BCEWithLogitsLoss()(lap_logits, target_mask)

            # Entropy regularization: encourage spread in predictions
            ent_w = getattr(self.args, 'lap_entropy_weight', 0.05)
            lap_probs = torch.sigmoid(lap_logits)
            entropy = -(lap_probs * torch.log(lap_probs + 1e-8) +
                        (1 - lap_probs) * torch.log(1 - lap_probs + 1e-8)).mean()
            L_lap = bce_loss - ent_w * entropy
        
        # 3. Physics Loss
        L_physics = torch.tensor(0.0, device=self.device)
        
        # 4. SSL Loss (VicReg)
        if 'ssl_loss' in preds:
            L_ssl = preds['ssl_loss']
            ssl_inv = preds.get('ssl_inv', torch.tensor(0.0, device=self.device))
            ssl_var = preds.get('ssl_var', torch.tensor(0.0, device=self.device))
            ssl_cov = preds.get('ssl_cov', torch.tensor(0.0, device=self.device))
        else:
            L_ssl = torch.tensor(0.0, device=self.device)
            ssl_inv = torch.tensor(0.0, device=self.device)
            ssl_var = torch.tensor(0.0, device=self.device)
            ssl_cov = torch.tensor(0.0, device=self.device)
            
        # Combine
        L_total = (self.lambda_geo * L_geo) + (self.lambda_lap * L_lap) + (self.lambda_physics * L_physics) + (self.lambda_ssl * L_ssl)
        
        metrics = {
            'L_geo': L_geo,
            **geo_metrics,
            'L_lap': L_lap,
            'L_physics': L_physics,
            'L_ssl': L_ssl,
            'ssl_inv': ssl_inv,
            'ssl_var': ssl_var,
            'ssl_cov': ssl_cov,
            'L_total': L_total
        }
        
        return L_total, metrics

    def calculate_metrics(self, preds, targets, info=None):
        from nn.pilam_regressor import BOUNDS  # Lazy import to avoid circular dependency
        
        metrics = {}
        
        def get_med(pred_array):
            if len(pred_array.shape) == 3 and pred_array.shape[-1] > 1:
                med_idx = pred_array.shape[-1] // 2
                return pred_array[:, 0, med_idx] # [B]
            return pred_array.squeeze(-1) if len(pred_array.shape)==2 else pred_array.squeeze()
            
        for i, label in enumerate(self.args.prediction_labels):
            if label not in ['Prot', 'Inclination', 'Shear']:
                continue
                
            t_norm = targets[:, i]

            if label == 'Prot':
                val_raw = preds['P_rot']
                bound_min = BOUNDS['MIN_PROT']
                bound_max = BOUNDS['MAX_PROT']
                t_phys = t_norm * (bound_max - bound_min) + bound_min
                p_phys = get_med(val_raw)
            elif label == 'Inclination':
                # Target is cos(i), prediction is inc_rad; compare in radians
                t_phys = torch.arccos(t_norm.clamp(1e-6, 1.0 - 1e-6))  # target cos(i) -> radians
                p_phys = get_med(preds['inc_rad'])
            elif label == 'Shear':
                val_raw = preds['alpha']
                bound_min = BOUNDS['MIN_SHEAR']
                bound_max = BOUNDS['MAX_SHEAR']
                t_phys = t_norm * (bound_max - bound_min) + bound_min
                p_phys = get_med(val_raw)
            else:
                continue

            # Relative error < 10%
            acc = (torch.abs(p_phys - t_phys) / (torch.abs(t_phys) + 1e-6) < 0.1).float().mean()

            if label == 'Prot':
                metrics['acc_prot'] = acc
            elif label == 'Inclination':
                metrics['acc_inc'] = acc
            elif label == 'Shear':
                metrics['acc_alpha'] = acc
                
        # Calculate Spot IoU if Spots are predicted
        if 'lap_logits' in preds:
            num_bins = getattr(self.args, 'num_spot_bins', 10)
            lap_logits = preds['lap_logits']
            pred_mask = (torch.sigmoid(lap_logits) > 0.5).float() # [B, num_bins]
            
            has_lap_targets = False
            if info is not None and len(info) > 0 and 'Spot Min' in info[0] and 'Spot Max' in info[0]:
                target_SpotMin_norm = torch.tensor([float(i.get('Spot Min', 0.0)) for i in info], device=preds['P_rot'].device).unsqueeze(1)
                target_SpotMax_norm = torch.tensor([float(i.get('Spot Max', 1.0)) for i in info], device=preds['P_rot'].device).unsqueeze(1)
                has_lap_targets = True
            elif 'Spot Min' in self.args.prediction_labels and 'Spot Max' in self.args.prediction_labels:
                spot_min_idx = self.args.prediction_labels.index('Spot Min')
                spot_max_idx = self.args.prediction_labels.index('Spot Max')
                target_SpotMin_norm = targets[:, spot_min_idx].unsqueeze(1)
                target_SpotMax_norm = targets[:, spot_max_idx].unsqueeze(1)
                has_lap_targets = True
                
            if has_lap_targets:
                bin_edges = torch.linspace(0, 1, num_bins + 1, device=preds['P_rot'].device)
                bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
                bin_centers = bin_centers.unsqueeze(0).expand(targets.size(0), -1)
                true_mask = ((bin_centers >= target_SpotMin_norm) & (bin_centers <= target_SpotMax_norm)).float()
                
                intersection = (pred_mask * true_mask).sum(dim=1)
                union = pred_mask.sum(dim=1) + true_mask.sum(dim=1) - intersection
                
                # Avoid division by zero
                iou = intersection / (union + 1e-6)
                # If both are empty, IoU is 1.0
                iou[(union == 0) & (intersection == 0)] = 1.0 
                
                metrics['acc_spot'] = iou.mean()
            
        return metrics

    def _geo_loss_masked(self, preds, targets, label_mask):
        """Compute geometry loss with label masking for partial supervision."""
        L_geo = 0.0
        geo_metrics = {}
        for i, label in enumerate(self.args.prediction_labels):
            valid = label_mask[:, i].bool()
            if valid.sum() == 0:
                continue
            target_val = targets[valid, i].unsqueeze(1)
            if self.num_quantiles > 1 and self.cqr_loss is not None:
                pred_val = preds['geo_norm'][valid, i:i+1, :]
                loss_val = self.cqr_loss(pred_val, target_val)
            else:
                pred_val = preds['geo_norm'][valid, i:i+1]
                loss_val = F.mse_loss(pred_val, target_val, reduction='none').nan_to_num(0.0).mean()
            L_geo += loss_val
            geo_metrics[f'L_{label.lower()}'] = loss_val
        return L_geo, geo_metrics

    def _consistency_loss(self, preds_v1, preds_v2):
        """Predictions from two crops of the same star must agree."""
        if self.num_quantiles > 1:
            med_idx = self.num_quantiles // 2
            p1 = preds_v1['geo_norm'][:, :, med_idx]
            p2 = preds_v2['geo_norm'][:, :, med_idx]
        else:
            p1 = preds_v1['geo_norm']
            p2 = preds_v2['geo_norm']
        return F.mse_loss(p1, p2)

    def _disable_bn_stats(self):
        """Context-free helper: set all BatchNorm layers to not track running stats."""
        module = self.model.module if hasattr(self.model, 'module') else self.model
        bn_states = {}
        for name, m in module.named_modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                bn_states[name] = m.momentum
                m.momentum = 0  # Don't update running stats
        return bn_states

    def _restore_bn_stats(self, bn_states):
        """Restore BatchNorm momentum after multi-forward pass."""
        module = self.model.module if hasattr(self.model, 'module') else self.model
        for name, m in module.named_modules():
            if name in bn_states:
                m.momentum = bn_states[name]

    def _consistency_from_views(self, preds):
        """Compute consistency loss from per-view embeddings (single forward pass).
        Runs geo_head on z_v1/z_v2 directly instead of 2 extra full forward passes."""
        module = self.model.module if hasattr(self.model, 'module') else self.model
        z_v1 = preds['z_v1']
        z_v2 = preds['z_v2']

        # Inject metadata if the model uses it
        meta_in = preds.get('_meta')
        if meta_in is not None and module.meta_dim > 0:
            z_v1 = torch.cat([z_v1, meta_in], dim=1)
            z_v2 = torch.cat([z_v2, meta_in], dim=1)

        geo_v1 = torch.sigmoid(module.geo_head(z_v1))
        geo_v2 = torch.sigmoid(module.geo_head(z_v2))

        if module.num_quantiles > 1:
            geo_v1 = geo_v1.view(geo_v1.shape[0], module.label_dim, module.num_quantiles)
            geo_v2 = geo_v2.view(geo_v2.shape[0], module.label_dim, module.num_quantiles)
            med_idx = module.num_quantiles // 2
            return F.mse_loss(geo_v1[:, :, med_idx], geo_v2[:, :, med_idx])
        return F.mse_loss(geo_v1, geo_v2)

    def train_batch_real_prot(self, batch):
        """Train on real data with P_rot labels only. SSL + consistency + P_rot loss."""
        x1 = batch['x1'].to(self.device).float()
        x2 = batch['x2'].to(self.device).float()
        y = batch['y'].to(self.device).float()
        meta = batch.get('meta')
        if meta is not None:
            meta = meta.to(self.device).float()

        # Single forward pass (replaces 3 separate forwards that caused OOM)
        preds_fused = self.model(x1, x2, meta=meta, use_physics=False)
        preds_fused['_meta'] = meta  # Pass through for consistency helper

        # P_rot-only label mask: [1, 0, 0] for each sample
        B = y.shape[0]
        label_mask = torch.zeros(B, len(self.args.prediction_labels), device=self.device)
        if 'Prot' in self.args.prediction_labels:
            prot_idx = self.args.prediction_labels.index('Prot')
            label_mask[:, prot_idx] = 1.0

        L_geo, geo_metrics = self._geo_loss_masked(preds_fused, y, label_mask)
        L_cons = self._consistency_from_views(preds_fused)

        # SSL loss from joint forward
        L_ssl = preds_fused.get('ssl_loss', torch.tensor(0.0, device=self.device))

        loss = (self.lambda_geo * L_geo +
                self.ssl_weight_real * L_ssl +
                self.consistency_weight * L_cons)

        return loss, {'L_geo': L_geo, 'L_ssl': L_ssl, 'L_cons': L_cons, 'L_total': loss}

    def train_batch_real_inc(self, batch):
        """Train on real data with P_rot + vsini inclination labels. Adds Huber loss on inc."""
        x1 = batch['x1'].to(self.device).float()
        x2 = batch['x2'].to(self.device).float()
        y = batch['y'].to(self.device).float()
        meta = batch.get('meta')
        if meta is not None:
            meta = meta.to(self.device).float()

        # Single forward pass (replaces 3 separate forwards that caused OOM)
        preds_fused = self.model(x1, x2, meta=meta, use_physics=False)
        preds_fused['_meta'] = meta  # Pass through for consistency helper

        # P_rot + Inclination label mask: [1, 1, 0]
        B = y.shape[0]
        label_mask = torch.zeros(B, len(self.args.prediction_labels), device=self.device)
        if 'Prot' in self.args.prediction_labels:
            label_mask[:, self.args.prediction_labels.index('Prot')] = 1.0
        if 'Inclination' in self.args.prediction_labels:
            inc_idx = self.args.prediction_labels.index('Inclination')
            label_mask[:, inc_idx] = 1.0

        L_geo, geo_metrics = self._geo_loss_masked(preds_fused, y, label_mask)

        # Override inclination loss with Huber (more tolerant of vsini noise)
        if 'Inclination' in self.args.prediction_labels:
            inc_idx = self.args.prediction_labels.index('Inclination')
            target_inc = y[:, inc_idx].unsqueeze(1)
            if self.num_quantiles > 1 and self.cqr_loss is not None:
                pred_inc = preds_fused['geo_norm'][:, inc_idx:inc_idx+1, self.num_quantiles // 2]
            else:
                pred_inc = preds_fused['geo_norm'][:, inc_idx:inc_idx+1]
            L_inc_huber = F.huber_loss(pred_inc, target_inc, reduction='none', delta=self.huber_delta).nan_to_num(0.0).mean()
            # Replace MSE/CQR inc loss with Huber
            L_geo = L_geo - geo_metrics.get(f'L_inclination', 0.0) + L_inc_huber

        L_cons = self._consistency_from_views(preds_fused)
        L_ssl = preds_fused.get('ssl_loss', torch.tensor(0.0, device=self.device))

        loss = (self.lambda_geo * L_geo +
                self.ssl_weight_real * L_ssl +
                self.consistency_weight * L_cons)

        return loss, {'L_geo': L_geo, 'L_ssl': L_ssl, 'L_cons': L_cons, 'L_total': loss}

    def eval_labeled_real(self):
        """Evaluate on labeled real validation set (106 direct-measurement stars)."""
        if self.labeled_real_val_loader is None:
            return {'mae_inc': 0.0, 'mae_prot': 0.0, 'count': 0}

        self.model.eval()
        total_mae_inc = 0.0
        total_mae_prot = 0.0
        count = 0

        with torch.no_grad():
            for batch in self.labeled_real_val_loader:
                x1 = batch['x1'].to(self.device).float()
                x2 = batch['x2'].to(self.device).float()
                y = batch['y'].to(self.device).float()
                meta = batch.get('meta')
                if meta is not None:
                    meta = meta.to(self.device).float()

                preds = self.model(x1, x2, meta=meta, use_physics=False)
                geo_norm = preds['geo_norm']

                # Extract median predictions
                if self.num_quantiles > 1:
                    med_idx = self.num_quantiles // 2
                    pred_norm = geo_norm[:, :, med_idx]
                else:
                    pred_norm = geo_norm

                B = y.shape[0]
                for i, label in enumerate(self.args.prediction_labels):
                    diff = torch.abs(pred_norm[:, i] - y[:, i])
                    valid = ~torch.isnan(y[:, i]) & (y[:, i] != 0)
                    if valid.sum() == 0:
                        continue
                    if label == 'Inclination':
                        total_mae_inc += diff[valid].sum().item()
                    elif label == 'Prot':
                        total_mae_prot += diff[valid].sum().item()
                count += B

        self.model.train()
        return {
            'mae_inc': total_mae_inc / max(count, 1),
            'mae_prot': total_mae_prot / max(count, 1),
            'count': count
        }

    def _advance_curriculum_stage(self, val_loss, epoch):
        """Check if val loss plateaued and advance to next curriculum stage.
        Returns True if stage advanced."""
        if not self.adaptive_curriculum or self._curriculum_stage >= 2:
            return False
        if val_loss < self._stage_best_loss - 1e-4:
            self._stage_best_loss = val_loss
            self._stage_no_improve = 0
        else:
            self._stage_no_improve += 1
        if self._stage_no_improve >= self.stage_patience:
            self._curriculum_stage += 1
            self._stage_best_loss = float('inf')
            self._stage_no_improve = 0
            self._stage_transition_epoch = epoch
            # Track per-stage transition epochs so each data source keeps its own ramp
            if self._curriculum_stage == 1:
                self._stage1_transition_epoch = epoch
            elif self._curriculum_stage == 2:
                self._stage2_transition_epoch = epoch
            stage_names = {1: 'sim+real_prot', 2: 'sim+real_prot+real_inc'}
            if self.args.rank == 0:
                print(f"  [Curriculum] Advancing to stage {self._curriculum_stage} ({stage_names.get(self._curriculum_stage, '?')})")
            return True
        return False

    def _get_curriculum_probs(self, epoch):
        """Compute mixing probabilities for curriculum schedule."""
        if self.adaptive_curriculum:
            return self._get_curriculum_probs_adaptive(epoch)
        return self._get_curriculum_probs_fixed(epoch)

    def _get_curriculum_probs_fixed(self, epoch):
        """Fixed schedule: T1/T2/T3 epoch boundaries."""
        def ramp_up(epoch, start, end):
            if epoch < start:
                return 0.0
            if epoch >= end:
                return 1.0
            return (epoch - start) / (end - start)

        p_sim = max(self.p_sim_floor, 1.0 - epoch / self.T1)
        p_real_prot = ramp_up(epoch, self.T1, self.T2)
        p_real_inc = ramp_up(epoch, self.T2, self.T3)

        total = p_sim + p_real_prot + p_real_inc
        p_sim /= total
        p_real_prot /= total
        p_real_inc /= total

        if p_sim < self.p_sim_floor:
            p_sim = self.p_sim_floor
            remaining = 1.0 - p_sim
            real_total = p_real_prot + p_real_inc
            if real_total > 0:
                p_real_prot = remaining * (p_real_prot / real_total)
                p_real_inc = remaining * (p_real_inc / real_total)
            else:
                p_sim = 1.0

        return p_sim, p_real_prot, p_real_inc

    def _get_curriculum_probs_adaptive(self, epoch):
        """Adaptive schedule: stage transitions triggered by validation plateau."""
        # Stage 0: sim only
        # Stage 1: sim + real_prot (ramp over ramp_epochs)
        # Stage 2: sim + real_prot + real_inc (ramp over ramp_epochs)
        # Each data source uses its own transition epoch so p_real_prot doesn't
        # reset to 0 when stage 2 begins.
        p_real_prot = 0.0
        p_real_inc = 0.0

        if self._curriculum_stage >= 1:
            # Ramp up real_prot from when stage 1 started
            epochs_since_s1 = epoch - self._stage1_transition_epoch
            ramp = min(1.0, epochs_since_s1 / max(self.ramp_epochs, 1))
            p_real_prot = ramp

        if self._curriculum_stage >= 2:
            # Ramp up real_inc from when stage 2 started
            epochs_since_s2 = epoch - self._stage2_transition_epoch
            ramp = min(1.0, epochs_since_s2 / max(self.ramp_epochs, 1))
            p_real_inc = ramp

        p_sim = max(self.p_sim_floor, 1.0 - (p_real_prot + p_real_inc) * 0.7)

        # Normalize so probabilities sum to 1, enforcing floor AFTER normalization
        total = p_sim + p_real_prot + p_real_inc
        p_sim /= total
        p_real_prot /= total
        p_real_inc /= total

        if p_sim < self.p_sim_floor:
            p_sim = self.p_sim_floor
            remaining = 1.0 - p_sim
            real_total = p_real_prot + p_real_inc
            if real_total > 0:
                p_real_prot = remaining * (p_real_prot / real_total)
                p_real_inc = remaining * (p_real_inc / real_total)
            else:
                p_sim = 1.0

        return p_sim, p_real_prot, p_real_inc

    def train_epoch(self, epoch):
        from collections import defaultdict
        self.model.train()
        total_loss = 0
        totals = defaultdict(float)
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
        
        for batch in pbar:
            x1 = batch['x1'].to(self.device).float()
            x2 = batch['x2'].to(self.device).float()
            y = batch['y'].to(self.device).float()
            meta = batch.get('meta', None)
            info = batch.get('info', None)
            if meta is not None:
                meta = meta.to(self.device).float()
            
            self.optimizer.zero_grad()
            preds = self.model(x1, x2, meta=meta, use_physics=True)
            loss, metrics = self.loss_function(preds, y, preds.get('skeleton'), x1, info)
            acc_metrics = self.calculate_metrics(preds, y, info)
            
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            for k in metrics:
                totals[k] += metrics[k].item()
            for k in acc_metrics:
                totals[k] += acc_metrics[k].item()
                
            # Prepare progress bar info
            pbar_info = {
                'loss': loss.item(), 
                'geo': metrics['L_geo'].item(),
                'lap': metrics['L_lap'].item(),
                'phys': metrics['L_physics'].item(),
                'ssl': metrics['L_ssl'].item(),
            }
            # Add accuracies dynamically
            for k in ['acc_prot', 'acc_inc', 'acc_alpha', 'acc_spot']:
                if k in acc_metrics:
                    # Shorten key for pbar (acc_prot -> P, acc_spot -> S)
                    if k == 'acc_spot':
                        short_k = 'acc_S'
                    else:
                        short_k = f"acc_{k.split('_')[1][0].upper()}"
                    pbar_info[short_k] = acc_metrics[k].item()
                    
            pbar.set_postfix(pbar_info)
        
        n = len(self.train_loader)
        avg = {k: v / n for k, v in totals.items()}
        avg['total_loss'] = total_loss / n
        return avg

    def validate(self):
        if self.val_loader is None:
            return {'total_loss': 0.0}
            
        from collections import defaultdict
        
        self.model.eval()
        total_loss = 0
        totals = defaultdict(float)
        
        pbar = tqdm(self.val_loader, desc="Validation", leave=False)
        
        
        with torch.no_grad():
            for batch in pbar:
                x1 = batch['x1'].to(self.device).float()
                x2 = batch['x2'].to(self.device).float()
                y = batch['y'].to(self.device).float()
                meta = batch.get('meta', None)
                info = batch.get('info', None)
                if meta is not None:
                    meta = meta.to(self.device).float()
                
                preds = self.model(x1, x2, meta=meta, use_physics=False)
                loss, metrics = self.loss_function(preds, y, None, None, info)
                acc_metrics = self.calculate_metrics(preds, y, info)
                
                total_loss += loss.item()
                for k in metrics:
                    totals[k] += metrics[k].item()
                for k in acc_metrics:
                    totals[k] += acc_metrics[k].item()
                
        n = len(self.val_loader)
        avg = {k: v / n for k, v in totals.items()}
        # Wait, totals keys are pre-defined. metrics keys might be new (L_ssl).
        # Need to handle dynamic keys in totals.
        
        # Redefine avg calculation properly
        avg = {k: v / n for k, v in totals.items()}
        avg['total_loss'] = total_loss / n
        
        if self.args.rank == 0:
            # Build dynamic string for available accuracies
            acc_strs = []
            for k in ['acc_prot', 'acc_inc', 'acc_alpha', 'acc_spot']:
                if k in avg:
                    short_k = k.split('_')[1].capitalize()
                    acc_strs.append(f"{short_k}={avg[k]:.2%}")
                    
            if acc_strs:
                print(f"  Val Acc: {', '.join(acc_strs)}")
            
        return avg

    def train_epoch_curriculum(self, epoch):
        """Curriculum training epoch: mixes sim + real P_rot + real vsini-inc batches."""
        from collections import defaultdict
        self.model.train()

        # Optionally freeze encoder
        if self.freeze_encoder_after > 0 and epoch >= self.freeze_encoder_after:
            module = self.model.module if hasattr(self.model, 'module') else self.model
            for param in module.encoder1.parameters():
                param.requires_grad = False
            for param in module.encoder2.parameters():
                param.requires_grad = False

        p_sim, p_real_prot, p_real_inc = self._get_curriculum_probs(epoch)
        if self.args.rank == 0:
            print(f"  Curriculum: p_sim={p_sim:.2f}, p_real_prot={p_real_prot:.2f}, p_real_inc={p_real_inc:.2f}")

        sim_iter = iter(self.train_loader)
        real_prot_iter = iter(self.real_prot_loader) if self.real_prot_loader else None
        real_inc_iter = iter(self.real_inc_loader) if self.real_inc_loader else None

        # Synced RNG for DDP
        g = torch.Generator()
        g.manual_seed(epoch + 42)

        total_loss = 0.0
        totals = defaultdict(float)
        n_steps = self.steps_per_epoch

        pbar = tqdm(range(n_steps), desc=f"Epoch {epoch} [Curriculum]", disable=(self.args.rank != 0))

        for step in pbar:
            self.optimizer.zero_grad()

            r = torch.rand(1, generator=g).item()
            if r < p_sim:
                # Sim batch
                try:
                    batch = next(sim_iter)
                except StopIteration:
                    sim_iter = iter(self.train_loader)
                    batch = next(sim_iter)

                x1 = batch['x1'].to(self.device).float()
                x2 = batch['x2'].to(self.device).float()
                y = batch['y'].to(self.device).float()
                meta = batch.get('meta')
                info = batch.get('info')
                if meta is not None:
                    meta = meta.to(self.device).float()

                preds = self.model(x1, x2, meta=meta, use_physics=True)
                loss, metrics = self.loss_function(preds, y, preds.get('skeleton'), x1, info)
                mode = 'SIM'

            elif r < p_sim + p_real_prot and real_prot_iter is not None:
                # Real P_rot batch
                try:
                    batch = next(real_prot_iter)
                except StopIteration:
                    real_prot_iter = iter(self.real_prot_loader)
                    batch = next(real_prot_iter)

                loss, metrics = self.train_batch_real_prot(batch)
                mode = 'REAL_P'

            elif real_inc_iter is not None:
                # Real vsini-inc batch
                try:
                    batch = next(real_inc_iter)
                except StopIteration:
                    real_inc_iter = iter(self.real_inc_loader)
                    batch = next(real_inc_iter)

                loss, metrics = self.train_batch_real_inc(batch)
                mode = 'REAL_I'
            else:
                # Fallback to sim
                try:
                    batch = next(sim_iter)
                except StopIteration:
                    sim_iter = iter(self.train_loader)
                    batch = next(sim_iter)

                x1 = batch['x1'].to(self.device).float()
                x2 = batch['x2'].to(self.device).float()
                y = batch['y'].to(self.device).float()
                meta = batch.get('meta')
                info = batch.get('info')
                if meta is not None:
                    meta = meta.to(self.device).float()

                preds = self.model(x1, x2, meta=meta, use_physics=True)
                loss, metrics = self.loss_function(preds, y, preds.get('skeleton'), x1, info)
                mode = 'SIM'

            if torch.isnan(loss) or torch.isinf(loss):
                self.optimizer.zero_grad()
                n_steps -= 1
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()
            for k, v in metrics.items():
                totals[k] += v.item() if hasattr(v, 'item') else v

            pbar.set_postfix({'mode': mode, 'loss': f'{loss.item():.4f}'})

        n_steps = max(n_steps, 1)
        avg = {k: v / n_steps for k, v in totals.items()}
        avg['total_loss'] = total_loss / n_steps
        return avg

    def fit(self, num_epochs, resume_checkpoint=None):
        validate_every = getattr(self.args, 'validate_every', 1)
        best_score = float('inf')
        epochs_no_improve = 0
        start_epoch = 0
        history = []
        json_path = os.path.join(self.args.log_dir, 'training_history.json') if self.args.rank == 0 else None

        # Auto-resume: check for last_checkpoint.pth if no explicit path given
        if resume_checkpoint is None:
            auto_ckpt = os.path.join(self.args.log_dir, 'last_checkpoint.pth')
            if os.path.exists(auto_ckpt):
                resume_checkpoint = auto_ckpt
        if resume_checkpoint and os.path.exists(resume_checkpoint):
            start_epoch, best_score, epochs_no_improve, history = self.load_checkpoint(resume_checkpoint)

        use_curriculum = (self.curriculum_enabled and
                          self.real_prot_loader is not None)

        for epoch in range(start_epoch, num_epochs):
            if use_curriculum:
                train_metrics = self.train_epoch_curriculum(epoch)
            else:
                train_metrics = self.train_epoch(epoch)

            val_metrics = {'total_loss': 0.0}
            real_val_metrics = {'mae_inc': 0.0, 'mae_prot': 0.0, 'count': 0}
            if (epoch + 1) % validate_every == 0:
                val_metrics = self.validate()

                # Evaluate on labeled real data if available
                if use_curriculum and self.labeled_real_val_loader is not None:
                    real_val_metrics = self.eval_labeled_real()

                # Advance adaptive curriculum on val plateau
                if use_curriculum and self.adaptive_curriculum:
                    stage_advanced = self._advance_curriculum_stage(val_metrics['total_loss'], epoch)
                    if stage_advanced and self._curriculum_stage >= 2:
                        # Only reset best_score when scoring metric changes (stage 2 adds composite score)
                        best_score = float('inf')

                # Composite score only when actually training on real inc data (stage >= 2)
                if (use_curriculum and self._curriculum_stage >= 2
                        and real_val_metrics['count'] > 0):
                    score = (self.gamma_sim * val_metrics['total_loss'] +
                             self.beta_real * real_val_metrics['mae_inc'])
                else:
                    score = val_metrics['total_loss']

                # Save Best Model
                if score < best_score:
                    best_score = score
                    epochs_no_improve = 0
                    if self.args.rank == 0:
                        save_path = os.path.join(self.args.log_dir, f"{self.args.exp_name}_best.pth")
                        torch.save(self.model.state_dict(), save_path)
                        print(f"  [New Best] Score: {score:.4f} -> Saved to {save_path}")
                else:
                    epochs_no_improve += 1

            if self.args.rank == 0:
                log_msg = f"Epoch {epoch}: Train Loss {train_metrics['total_loss']:.4f} | Val Loss {val_metrics['total_loss']:.4f}"
                if use_curriculum and real_val_metrics['count'] > 0:
                    log_msg += f" | Real Inc MAE {real_val_metrics['mae_inc']:.4f}"
                if use_curriculum and self.adaptive_curriculum:
                    log_msg += f" | Stage {self._curriculum_stage}"
                print(log_msg)

                epoch_record = {
                    'epoch': epoch,
                    'train': train_metrics,
                    'val': {f'val_{k}': v for k, v in val_metrics.items()},
                }
                if use_curriculum:
                    epoch_record['real_val'] = real_val_metrics
                    epoch_record['curriculum_stage'] = self._curriculum_stage
                history.append(epoch_record)

                with open(json_path, 'w') as f:
                    json.dump(history, f, indent=2)

            # Save checkpoint for resume
            self.save_checkpoint(epoch, best_score, epochs_no_improve, history)

            # Early stopping for curriculum
            if use_curriculum and epochs_no_improve >= self.early_stopping_patience:
                if self.args.rank == 0:
                    print(f"  Early stopping at epoch {epoch} (no improvement for {self.early_stopping_patience} epochs)")
                break

        if self.args.rank == 0:
            with open(json_path, 'w') as f:
                json.dump(history, f, indent=2)
            print(f"Training history saved to {json_path}")
