"""
v12 learned-truth: alignment-stage semi-supervised residual supervision.

See ``memory/project_v12_learned_truth.md`` for the design + decision log.

Public surface:
  LearnedTruthState       — per-(mod, target) frozen pseudo-label store
  TeacherSnapshot         — frozen deep-copy of (encoder + residual probes)
  conformal_adjust        — split-CQR width adjustment from a cal slice
  gate_and_admit          — CQR-width gate + CQR-width-derived sample weights
  compute_audit_r2        — R² of teacher median predictions vs audit GT
  make_v12_splits         — deterministic carve of cal / audit / unlabeled
                            slices per (mod, target) from a dataset
  refresh_learned_truth   — full refresh orchestrator (one pass over loader)
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from multimodal_alignment.alignment.module import (
    AlignmentModule, V12Config)
from multimodal_alignment.dataset import MODALITY_NAMES


# ===========================================================================
# Frozen pseudo-label store
# ===========================================================================

class LearnedTruthState:
    """Per-(modality, target) frozen pseudo-label pool with on-disk persistence.

    Admissions are **monotonic**: once a star is admitted at refresh K, its
    frozen teacher prediction is used as its pseudo-label forever, regardless
    of what later refreshes predict for it. The gate at refresh K+1 only
    considers stars not yet admitted.
    """

    def __init__(self, state_path: Optional[Path],
                 targets: list[tuple[str, str]]):
        # targets = [(mod_name, target_name), ...]
        self.state_path: Optional[Path] = Path(state_path) if state_path else None
        self.targets: list[tuple[str, str]] = list(targets)
        # admissions[(mod, target)] = {star_id (int): (label, weight, refresh_idx)}
        self.admissions: dict[tuple[str, str], dict[int, tuple[float, float, int]]] = {
            mt: {} for mt in self.targets
        }
        if self.state_path is not None and self.state_path.exists():
            self._load()

    def _load(self) -> None:
        data = torch.load(self.state_path, map_location="cpu", weights_only=False)
        loaded = data.get("admissions", {})
        for mt in self.targets:
            if mt in loaded:
                self.admissions[mt] = {
                    int(k): tuple(v) for k, v in loaded[mt].items()
                }

    def save(self) -> None:
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        torch.save(
            {"admissions": self.admissions, "targets": self.targets},
            tmp,
        )
        tmp.replace(self.state_path)

    def admit(
        self, mod: str, target: str,
        new_ids: Iterable[int], new_labels: Iterable[float],
        new_weights: Iterable[float], refresh_idx: int,
    ) -> int:
        d = self.admissions.setdefault((mod, target), {})
        n_added = 0
        for sid, lbl, w in zip(new_ids, new_labels, new_weights):
            sid = int(sid)
            if sid in d:                       # monotonic — never overwrite
                continue
            d[sid] = (float(lbl), float(w), int(refresh_idx))
            n_added += 1
        return n_added

    def admitted_ids(self, mod: str, target: str) -> set[int]:
        return set(self.admissions.get((mod, target), {}).keys())

    def n_admitted(self, mod: str, target: str) -> int:
        return len(self.admissions.get((mod, target), {}))

    def get_batch_tensors(
        self, mod: str, target: str, star_ids, device: torch.device,
    ) -> Optional[dict[str, Tensor]]:
        """Return per-batch ``{label, mask, weight}`` tensors aligned to
        ``star_ids`` ([B] long, tensor or python list). ``mask=True`` for
        admitted stars. Returns ``None`` if no admissions exist (caller
        can skip the loss term)."""
        d = self.admissions.get((mod, target))
        if not d:
            return None
        if isinstance(star_ids, torch.Tensor):
            sids = star_ids.cpu().tolist()
        else:
            sids = list(star_ids)
        labels = torch.zeros(len(sids), device=device)
        weights = torch.zeros(len(sids), device=device)
        mask = torch.zeros(len(sids), device=device, dtype=torch.bool)
        for i, sid in enumerate(sids):
            entry = d.get(int(sid))
            if entry is not None:
                lbl, w, _ = entry
                labels[i] = lbl
                weights[i] = w
                mask[i] = True
        return {"label": labels, "mask": mask, "weight": weights}

    def summary(self) -> dict[str, int]:
        return {f"{m}__{t}": len(self.admissions.get((m, t), {}))
                for (m, t) in self.targets}


# ===========================================================================
# Teacher snapshot
# ===========================================================================

class TeacherSnapshot(nn.Module):
    """Frozen deep-copy of ``(alignment_module, residual_probes)`` for use as
    a pseudo-label generator. Detaches all params, sets eval mode."""

    def __init__(
        self, alignment_module: AlignmentModule,
        residual_probes: nn.ModuleDict, n_quantiles: int,
    ):
        super().__init__()
        self.module = copy.deepcopy(alignment_module).eval()
        self.probes = copy.deepcopy(residual_probes).eval()
        self.n_quantiles = int(n_quantiles)
        for p in self.module.parameters():
            p.requires_grad_(False)
        for p in self.probes.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def predict_quantiles(
        self, latents: dict[str, Tensor], mask: dict[str, Tensor],
        aux: Optional[Tensor] = None,
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        """Returns ``(predictions, present_mask)``:
            predictions[mod_name]: [B, n_targets, n_quantiles]
            present_mask[mod_name]: [B] bool
        """
        out = self.module(latents, mask, aux=aux)
        preds: dict[str, Tensor] = {}
        present: dict[str, Tensor] = {}
        for mod_name, r in out.residual_tokens.items():
            key = mod_name.replace(".", "_")
            if key not in self.probes:
                continue
            pred_flat = self.probes[key](r)            # [B, n_t * n_q]
            n_t = pred_flat.shape[1] // self.n_quantiles
            preds[mod_name] = pred_flat.view(-1, n_t, self.n_quantiles)
            present[mod_name] = out.modality_mask[mod_name]
        return preds, present


# ===========================================================================
# Conformal + gate + audit primitives
# ===========================================================================

def conformal_adjust(
    q_lo: Tensor, q_hi: Tensor, y: Tensor, alpha: float = 0.10,
) -> float:
    """Split-CQR width adjustment.

    Returns ``q_hat`` such that ``(q_lo - q_hat, q_hi + q_hat)`` achieves
    marginal coverage ``1 - alpha`` on exchangeable test data, given
    quantile predictions + true labels on the calibration set.
    """
    n = y.shape[0]
    if n == 0:
        return 0.0
    s = torch.maximum(q_lo - y, y - q_hi)              # [N]
    rank = int(np.ceil((n + 1) * (1.0 - alpha))) - 1
    rank = max(0, min(rank, n - 1))
    s_sorted, _ = torch.sort(s)
    return float(s_sorted[rank].item())


def gate_and_admit(
    teacher_q_lo: Tensor, teacher_q_med: Tensor, teacher_q_hi: Tensor,
    star_ids: Tensor, q_hat: float, cal_widths: Tensor,
    already_admitted: set[int], top_k_pct: float = 0.05,
    admit_limit: int | None = None,
) -> tuple[list[int], list[float], list[float]]:
    """Gate unlabeled stars by top-K% adjusted CQR width, capped at
    ``admit_limit``. Frozen pseudo-labels are weighted by width rank.

    The two layers (top-K% ranking + absolute admit_limit) implement the
    overwhelm-protection design: even if top-K% would admit a large absolute
    count (huge unlabeled pool), the caller-supplied admit_limit (typically
    `min(per_refresh_cap, room_until_cumulative_cap)`) bounds how much new
    pseudo-label mass enters the residual loss this refresh. See
    memory/project_v12_learned_truth.md for the design log.

    Returns ``(admitted_star_ids, frozen_labels, sample_weights)``.

    - admitted_star_ids: the sharpest min(top_k_pct × remaining, admit_limit)
      stars from the not-yet-admitted pool, ranked by adjusted CQR width.
    - frozen_labels: teacher's median quantile prediction at admission time
      (the value stored as the pseudo-label in LearnedTruthState).
    - sample_weights: ``1 - percentile_rank(width, cal_widths)`` in [0, 1].
      Sharpest admitted star → weight ~1; closest to the cap boundary →
      smaller weight (still > 0 since we took the top-K%).
    """
    widths_adj = (teacher_q_hi - teacher_q_lo) + 2.0 * q_hat  # [N]
    sids = star_ids.cpu().tolist()
    keep = [i for i, sid in enumerate(sids) if int(sid) not in already_admitted]
    if not keep or cal_widths.numel() == 0:
        return [], [], []
    keep_t = torch.tensor(keep, dtype=torch.long, device=widths_adj.device)
    widths_keep = widths_adj[keep_t]                               # [N_keep]

    # Layer 1: top-K% of remaining by ascending width (sharpest first).
    n_remaining = int(widths_keep.numel())
    n_top_k = max(1, int(n_remaining * float(top_k_pct)))
    # Layer 2: caller's absolute cap (per-refresh ∩ cumulative-ceiling).
    if admit_limit is None:
        n_admit = n_top_k
    else:
        n_admit = min(n_top_k, max(0, int(admit_limit)))
    if n_admit == 0:
        return [], [], []

    # Pick the n_admit sharpest. `topk(largest=False)` returns ascending
    # widths so the first index is the sharpest admitted star.
    top_widths, top_local_idx = torch.topk(widths_keep, k=n_admit, largest=False)
    admitted_sids = [sids[keep[int(i)]] for i in top_local_idx.cpu().tolist()]
    admitted_labels = teacher_q_med[keep_t[top_local_idx]].cpu().tolist()
    admitted_widths = top_widths

    # Weight: 1 - percentile_rank vs cal widths. Stays > 0 (sharpest in
    # the top-K% should beat most cal widths) for typical configs.
    cal_sorted, _ = torch.sort(cal_widths.to(admitted_widths.dtype))
    ranks = torch.searchsorted(cal_sorted, admitted_widths)
    pct = ranks.float() / max(int(cal_sorted.numel()), 1)
    weights = (1.0 - pct).clamp(0.0, 1.0).cpu().tolist()
    return admitted_sids, admitted_labels, weights


def compute_audit_r2(pred_med: Tensor, y_true: Tensor) -> float:
    """R² between teacher median predictions and true labels on audit slice."""
    if pred_med.numel() < 2:
        return float("nan")
    y_mean = y_true.mean()
    ss_res = ((pred_med - y_true) ** 2).sum()
    ss_tot = ((y_true - y_mean) ** 2).sum().clamp_min(1e-12)
    return float((1.0 - ss_res / ss_tot).item())


# ===========================================================================
# Split carving
# ===========================================================================

@dataclass
class V12SplitsSpec:
    """Frozen per-(mod, target) star-id sets for v12 train/cal/audit/unlabeled.

    Carved once at train start, persisted to ``log_dir/v12_splits.json`` so
    resumes use the identical assignment. Indices are gaia_source_id ints.
    """
    cal_ids: dict[tuple[str, str], set[int]]
    audit_ids: dict[tuple[str, str], set[int]]
    # gt_ids (the residual loss GT pool) is derived = (all_with_label \ cal \ audit)
    # and is recomputed at use time from the catalog mask; not persisted.

    def to_json_dict(self) -> dict:
        return {
            f"{m}__{t}__cal": sorted(self.cal_ids.get((m, t), set()))
            for (m, t) in self.cal_ids
        } | {
            f"{m}__{t}__audit": sorted(self.audit_ids.get((m, t), set()))
            for (m, t) in self.audit_ids
        }

    @classmethod
    def from_json_dict(
        cls, data: dict, targets: list[tuple[str, str]],
    ) -> "V12SplitsSpec":
        cal: dict = {mt: set() for mt in targets}
        audit: dict = {mt: set() for mt in targets}
        for k, v in data.items():
            if k.endswith("__cal"):
                key = k[:-5]
            elif k.endswith("__audit"):
                key = k[:-7]
            else:
                continue
            for mt in targets:
                if f"{mt[0]}__{mt[1]}" == key:
                    target_dict = cal if k.endswith("__cal") else audit
                    target_dict[mt] = set(int(x) for x in v)
                    break
        return cls(cal_ids=cal, audit_ids=audit)


def make_v12_splits(
    label_ids_per_target: dict[tuple[str, str], np.ndarray],
    cal_frac: float, audit_frac: float, seed: int,
) -> V12SplitsSpec:
    """Deterministically carve cal + audit slices from the GT-labeled star
    pool, per (mod, target). Remaining = the GT pool used in the residual
    loss (computed at use time, not stored).

    Parameters
    ----------
    label_ids_per_target : {(mod, target): np.ndarray[int64]}
        star_ids of stars that (a) have the modality present in the
        encoder cache AND (b) have a non-NaN catalog value for the target.
    """
    rng = np.random.default_rng(seed)
    cal: dict = {}
    audit: dict = {}
    for mt, ids in label_ids_per_target.items():
        ids_shuf = ids.copy()
        rng.shuffle(ids_shuf)
        n = len(ids_shuf)
        n_cal = int(n * cal_frac)
        n_audit = int(n * audit_frac)
        cal[mt] = set(int(x) for x in ids_shuf[:n_cal])
        audit[mt] = set(int(x) for x in ids_shuf[n_cal:n_cal + n_audit])
    return V12SplitsSpec(cal_ids=cal, audit_ids=audit)


def save_splits(splits: V12SplitsSpec, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(splits.to_json_dict(), f)


def load_splits(
    path: Path, targets: list[tuple[str, str]],
) -> V12SplitsSpec:
    with open(path) as f:
        data = json.load(f)
    return V12SplitsSpec.from_json_dict(data, targets)


# ===========================================================================
# Refresh orchestrator
# ===========================================================================

def refresh_learned_truth(
    alignment_module: AlignmentModule,
    loss_module,                                        # OptionCLoss instance
    refresh_loader,                                     # iterable of batches
    splits: V12SplitsSpec,
    v12_config: V12Config,
    modality_specific_targets: dict[str, list[str]],
    catalog_labels: list[str],
    state: LearnedTruthState,
    refresh_idx: int,
    device: torch.device,
) -> dict[str, float]:
    """Run one v12 refresh: snapshot teacher, conformal cal, audit, gate+admit.

    Returns a flat metrics dict suitable for one row of ``v12_audit.csv``.
    Side effect: state is mutated (new admissions) and persisted via
    ``state.save()``.
    """
    teacher = TeacherSnapshot(
        alignment_module=alignment_module,
        residual_probes=loss_module.residual_probes,
        n_quantiles=loss_module.n_quantiles,
    ).to(device)

    # Map v12-eligible (mod, target) → its column index within the modality's
    # targets list. Only (mod, target) pairs where target ∈ v12_config.targets
    # AND target ∈ modality_specific_targets[mod] are eligible.
    v12_target_set = set(v12_config.targets)
    eligible: dict[tuple[str, str], int] = {}
    for mod, tlist in modality_specific_targets.items():
        for k, tname in enumerate(tlist):
            if tname in v12_target_set:
                eligible[(mod, tname)] = k

    n_q = int(loss_module.n_quantiles)
    q_lo_idx = 0
    q_med_idx = n_q // 2
    q_hi_idx = n_q - 1
    label_idx = {name: i for i, name in enumerate(catalog_labels)}

    # Buffer per (mod, target): all tensors on CPU.
    buf: dict[tuple[str, str], dict[str, list[Tensor]]] = {
        mt: {"q_lo": [], "q_med": [], "q_hi": [],
             "y": [], "ids": [], "present": []}
        for mt in eligible
    }

    for batch in refresh_loader:
        # Reshape the dataset's batch dict into (latents, mask) for the model.
        latents = {}
        mask = {}
        for i, mod_name in enumerate(MODALITY_NAMES):
            t = batch["modalities"].get(mod_name)
            if t is not None:
                latents[mod_name] = t.to(device)
            mask[mod_name] = batch["modality_mask"][:, i].to(device)
        aux = batch.get("aux")
        if aux is not None:
            aux = aux.to(device)
        catalog = batch["catalog"].to(device)            # [B, n_labels]
        # batch["star_ids"] is a python list[int] from collate_records;
        # normalize to a CPU long tensor for downstream masking ops.
        star_ids_raw = batch["star_ids"]
        if isinstance(star_ids_raw, torch.Tensor):
            star_ids = star_ids_raw.detach().to(torch.int64).cpu()
        else:
            star_ids = torch.as_tensor(star_ids_raw, dtype=torch.int64)

        preds, present = teacher.predict_quantiles(latents, mask, aux=aux)

        for (mod, tname), k in eligible.items():
            if mod not in preds:
                continue
            p = preds[mod]                                # [B, n_t, n_q]
            buf[(mod, tname)]["q_lo"].append(p[:, k, q_lo_idx].cpu())
            buf[(mod, tname)]["q_med"].append(p[:, k, q_med_idx].cpu())
            buf[(mod, tname)]["q_hi"].append(p[:, k, q_hi_idx].cpu())
            y_col = (catalog[:, label_idx[tname]].cpu()
                     if tname in label_idx
                     else torch.full((p.shape[0],), float("nan")))
            buf[(mod, tname)]["y"].append(y_col)
            buf[(mod, tname)]["ids"].append(star_ids.clone())
            buf[(mod, tname)]["present"].append(present[mod].cpu())

    metrics: dict[str, float] = {"refresh_idx": float(refresh_idx)}

    for (mod, tname), k in eligible.items():
        b = buf[(mod, tname)]
        if not b["q_lo"]:
            continue
        q_lo = torch.cat(b["q_lo"])
        q_med = torch.cat(b["q_med"])
        q_hi = torch.cat(b["q_hi"])
        y = torch.cat(b["y"])
        ids = torch.cat(b["ids"]).long()
        present = torch.cat(b["present"]).bool()

        cal_set = splits.cal_ids.get((mod, tname), set())
        audit_set = splits.audit_ids.get((mod, tname), set())

        # Per-row membership in cal / audit / labeled / unlabeled.
        # In-set test against python sets via numpy vectorization on the host.
        ids_np = ids.numpy()
        in_cal = np.fromiter((int(s) in cal_set for s in ids_np),
                             dtype=bool, count=len(ids_np))
        in_audit = np.fromiter((int(s) in audit_set for s in ids_np),
                               dtype=bool, count=len(ids_np))
        in_cal_t = torch.from_numpy(in_cal)
        in_audit_t = torch.from_numpy(in_audit)
        has_label = ~torch.isnan(y) & present

        cal_mask = in_cal_t & has_label
        audit_mask = in_audit_t & has_label
        unlabeled_mask = present & ~has_label & ~in_cal_t & ~in_audit_t

        # Conformal calibration on the cal slice.
        if int(cal_mask.sum()) >= 10:
            q_hat = conformal_adjust(
                q_lo[cal_mask], q_hi[cal_mask], y[cal_mask],
                alpha=v12_config.conformal_alpha,
            )
            cal_widths = (q_hi[cal_mask] - q_lo[cal_mask]) + 2.0 * q_hat
        else:
            q_hat = 0.0
            cal_widths = torch.empty(0)

        # Audit eval — teacher median vs GT on a never-pseudo-labeled slice.
        if int(audit_mask.sum()) >= 5:
            audit_r2 = compute_audit_r2(q_med[audit_mask], y[audit_mask])
        else:
            audit_r2 = float("nan")

        # Layered admission cap (see V12Config docstring). n_gt is the
        # actual GT training pool used in residual loss = labeled stars
        # NOT in cal AND NOT in audit. The per-refresh and cumulative
        # caps are both expressed as fractions of n_gt.
        n_gt = int(((has_label & ~in_cal_t & ~in_audit_t).sum()).item())
        per_refresh_cap = int(
            float(v12_config.max_new_admissions_per_refresh) * n_gt)
        cumulative_cap = int(
            float(v12_config.max_cumulative_admissions) * n_gt)
        room = max(0, cumulative_cap - state.n_admitted(mod, tname))
        admit_limit = max(0, min(per_refresh_cap, room))

        # Gate + admit on the unlabeled pool.
        n_added = 0
        if (int(unlabeled_mask.sum()) > 0 and cal_widths.numel() >= 10
                and admit_limit > 0):
            already = state.admitted_ids(mod, tname)
            new_ids, new_labels, new_weights = gate_and_admit(
                q_lo[unlabeled_mask], q_med[unlabeled_mask],
                q_hi[unlabeled_mask], ids[unlabeled_mask],
                q_hat=q_hat, cal_widths=cal_widths,
                already_admitted=already,
                top_k_pct=float(v12_config.gate_top_k_pct),
                admit_limit=admit_limit,
            )
            n_added = state.admit(
                mod, tname, new_ids, new_labels, new_weights, refresh_idx)

        tag = f"{mod}__{tname}"
        metrics[f"audit_r2__{tag}"] = float(audit_r2)
        metrics[f"q_hat__{tag}"] = float(q_hat)
        metrics[f"n_cal__{tag}"] = float(int(cal_mask.sum()))
        metrics[f"n_audit__{tag}"] = float(int(audit_mask.sum()))
        metrics[f"n_unlabeled__{tag}"] = float(int(unlabeled_mask.sum()))
        metrics[f"n_gt_train__{tag}"] = float(n_gt)
        metrics[f"per_refresh_cap__{tag}"] = float(per_refresh_cap)
        metrics[f"cumulative_cap__{tag}"] = float(cumulative_cap)
        metrics[f"admit_limit__{tag}"] = float(admit_limit)
        metrics[f"n_admitted_new__{tag}"] = float(n_added)
        metrics[f"n_admitted_total__{tag}"] = float(state.n_admitted(mod, tname))

    state.save()
    return metrics
