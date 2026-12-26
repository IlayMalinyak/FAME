"""Train the vanilla-supervised baseline end to end on the activity label.

The control arm: raw data -> label, no pretraining, no alignment. Everything
that could bias the comparison is inherited from the pipeline rather than
re-invented:

  * folds      -- the FROZEN split (``freeze_activity_split.py``), verified
                  star-for-star against the recorded arm predictions.
  * quantiles  -- ``age_regime_split.QUANTILES`` (0.025, 0.16, 0.5, 0.84, 0.975).
  * loss       -- ``nn.optim.CQR`` pinball. NOT ``nn.optim.QuantileLoss``, whose
                  broadcasting is broken.
  * conformal  -- ``age_regime_split.cqr_adjust`` on the SAME cal fold.
  * metric     -- ``activity_xgb.score_activity``, so rows drop straight into the
                  existing comparison table.

``--label-fraction`` subsamples the TRAIN fold only; cal and test are untouched,
so the label-efficiency curve varies label count and nothing else.

    python -m multimodal_alignment.baselines.train_supervised \
        --master <run>/activity_supervised_master.parquet \
        --out-dir <run>/supervised_activity --label-fraction 1.0
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader

from multimodal_alignment.baselines.model import (DEFAULT_SHAPES,
                                                  SupervisedMultimodalModel)
from multimodal_alignment.baselines.raw_multimodal_dataset import (
    MultimodalSupervisedDataset, collate_supervised)
from multimodal_alignment.evaluation.fine_tune.activity_xgb import score_activity
from multimodal_alignment.evaluation.fine_tune.age_regime_split import (
    QUANTILES, cqr_adjust)
from nn.optim import CQR


class _Truncated(torch.utils.data.Dataset):
    """First-n view that preserves the `_y` attribute the trainer reads."""

    def __init__(self, ds, n):
        self.ds, self.n = ds, n
        self._y = ds._y[:n]

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return self.ds[i]


def _loader(master, fold, args, *, shuffle, label_fraction=1.0,
            drop_modalities=(), exclude_star_ids=None):
    ds = MultimodalSupervisedDataset(
        master, label_col=args.label_col, fold_col=args.fold_col,
        folds=(fold,), label_fraction=label_fraction,
        label_fraction_seed=args.seed, drop_modalities=drop_modalities,
        exclude_star_ids=exclude_star_ids)
    if args.limit:
        # Debug/smoke only. Applied to EVERY fold including test, so any run
        # with --limit set is not a comparable result; the tag records it.
        ds = _Truncated(ds, min(args.limit, len(ds)))
    return ds, DataLoader(
        ds, batch_size=args.batch_size, shuffle=shuffle,
        num_workers=args.num_workers, collate_fn=collate_supervised,
        pin_memory=True, persistent_workers=args.num_workers > 0,
        prefetch_factor=4 if args.num_workers > 0 else None)


def _ablate(batch: dict, mods) -> dict:
    """A view of ``batch`` with ``mods`` made ABSENT — mask False, tensor None.

    This is the faithful "modality missing" operation for this model, not a
    feature-zero: ``SupervisedMultimodalModel.embed`` zeroes the embedding of a
    masked row AND drops its presence bit, so the head sees exactly what it sees
    for a star the survey never observed. (Contrast the alignment probe's
    `mean_full` drop, which zeroes only the residual block and leaks the
    modality through `shared_mean` — see memory/shared_mean_drop_leak.md.)

    Returns a shallow copy; the caller's batch is untouched.
    """
    if not mods:
        return batch
    mask = dict(batch["mask"])
    mods_t = dict(batch["modalities"])
    for m in mods:
        if m in mask:
            mask[m] = torch.zeros_like(mask[m])
            mods_t[m] = None
    return {**batch, "mask": mask, "modalities": mods_t}


@torch.no_grad()
def _predict(model, loader, device, y_mean, y_std, ablate=()):
    """Raw quantile predictions + targets + star ids + has-any-input, in loader
    order.

    ``ablate`` removes those modalities from every row (the R2_drop pass).
    The 4th return is the post-ablation "this star still has at least one
    modality" flag: dropping a near-universal modality can leave stars with NO
    input at all, and those rows measure coverage, not cross-modal recovery.
    """
    model.eval()
    qs, ys, ids, anys = [], [], [], []
    for batch in loader:
        if batch is None:
            continue
        batch = _ablate(batch, ablate)
        with torch.autocast("cuda", dtype=torch.bfloat16,
                            enabled=device.type == "cuda"):
            out = model(batch["modalities"], batch["mask"])
        qs.append(out.float().cpu().numpy() * y_std + y_mean)
        ys.append(batch["y"].numpy())
        ids.append(batch["star_ids"].numpy())
        anys.append(torch.stack(list(batch["mask"].values()), dim=1)
                    .any(dim=1).numpy())
    return (np.concatenate(qs), np.concatenate(ys), np.concatenate(ids),
            np.concatenate(anys))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--label-col", default="logRpHKcl")
    ap.add_argument("--fold-col", default="fold_full")
    ap.add_argument("--label-fraction", type=float, default=1.0)
    ap.add_argument("--drop-modalities", default="",
                    help="comma list, e.g. 'lamost' for the no-LAMOST protocol. "
                         "PERMANENT: the modality leaves the model entirely, in "
                         "train AND test — a different, retrained model. For "
                         "the same-model-two-regimes protocol use "
                         "--modality-dropout-p / --test-drop-modalities.")
    # ---- protocol C: train with joint modality dropout, score with and without
    # WHY. The FAME comparison arms (activity_xgb.py / vsini_xgb.py, the
    # `frozen_tx` / `unfrozen_tx` rows) train ONE head with per-sample joint
    # dropout at p=0.5 over the label's native modalities, then score those same
    # weights twice: full input -> R2, native modalities removed -> R2_drop.
    # Without these flags the supervised baseline can only answer a different
    # question (--drop-modalities = retrain without it), so a supervised R2_drop
    # was not comparable to FAME's. Semantics are copied from
    # activity_xgb.py::run_loss: ONE Bernoulli draw per STAR, shared across the
    # named modalities, so the model actually trains the all-of-them-absent
    # condition the eval measures.
    ap.add_argument("--modality-dropout-p", type=float, default=0.0,
                    help="train-time JOINT dropout probability over "
                         "--dropout-modalities (0 = off; 0.5 matches the FAME "
                         "tx arms). Applied per star, never to val/cal/test.")
    ap.add_argument("--dropout-modalities", default="",
                    help="comma list dropped JOINTLY at train time (one draw "
                         "loses all of them). activity -> lamost; "
                         "vsini -> apogee,galah.")
    ap.add_argument("--test-drop-modalities", default="",
                    help="comma list removed from EVERY test row for the second "
                         "scoring pass -> r2_drop. Defaults to "
                         "--dropout-modalities. Train/eval mismatch here is a "
                         "silent way to make recovery look impossible.")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--max-epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=8)
    # ---- step-denominated stopping (all three default to the epoch behaviour)
    # WHY. Patience counted in EPOCHS is not a uniform rule across a
    # label-efficiency sweep -- it is a step budget that scales with n. Measured
    # on an activity sweep (batch 64): patience 8 was 16 optimizer
    # steps of tolerance at n=100 and 1,920 at n=20,000, a 120x spread, which
    # starves exactly the small-n points a label-efficiency claim rests on.
    # Setting --eval-every-steps makes the tolerance, the evaluation cadence AND
    # the training budget identical at every n, so the only thing that varies
    # with n is how many times the model sees each star -- which is the point.
    # ⚠️ It does NOT fix small n. The val fold is carved from inside n, so it is
    # 17 stars at n=100 and 34 at n=200; selecting the min val over many
    # evaluations on a fold that size is selection on NOISE, and more tolerance
    # makes that worse, not better. Below n~500 the honest options are a fixed
    # budget with no early stopping, or not claiming that point.
    ap.add_argument("--eval-every-steps", type=int, default=0,
                    help="evaluate + checkpoint every N optimizer steps instead "
                         "of once per epoch. 0 = once per epoch (default, "
                         "bit-identical to the pre-2026-08-07 behaviour).")
    ap.add_argument("--patience-evals", type=int, default=0,
                    help="stop after N evaluations with no improvement. "
                         "0 = use --patience. With --eval-every-steps this is a "
                         "step-denominated tolerance: N * eval_every steps at "
                         "EVERY n.")
    ap.add_argument("--max-steps", type=int, default=0,
                    help="hard cap on optimizer steps. 0 = max_epochs * "
                         "steps_per_epoch, i.e. the epoch cap.")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exclude-star-ids", default="",
                    help="JSON {target: [gaia_source_id]} (or a bare list) whose "
                         "stars are dropped from TRAIN and CAL. Use the probe's "
                         "--dump-test-ids output so a model that will later be "
                         "frozen and probed cannot train on its own test fold.")
    ap.add_argument("--exclude-key", default="",
                    help="which key of the --exclude-star-ids JSON to use "
                         "(default: union of every key)")
    ap.add_argument("--resume", action="store_true",
                    help="continue from last_<tag>.pt if present (spot requeue)")
    ap.add_argument("--limit", type=int, default=0,
                    help="cap every fold at N stars (smoke tests only; "
                         "results are NOT comparable)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    drop = tuple(m for m in args.drop_modalities.split(",") if m)
    _csv = lambda s: tuple(m.strip() for m in s.split(",") if m.strip())
    # A modality already removed by --drop-modalities cannot also be dropped out
    # of it; silently intersecting would train a p>0 arm that drops nothing.
    mdrop = tuple(m for m in _csv(args.dropout_modalities) if m not in drop)
    tdrop = tuple(m for m in (_csv(args.test_drop_modalities) or mdrop)
                  if m not in drop)
    if args.modality_dropout_p > 0 and not mdrop:
        raise ValueError("--modality-dropout-p > 0 needs --dropout-modalities "
                         "naming at least one modality not already in "
                         "--drop-modalities")
    if tdrop and set(tdrop) != set(mdrop):
        print(f"[drop] ⚠️  train/eval MISMATCH: trained dropout on "
              f"{sorted(mdrop) or '-'} but scoring the drop on {sorted(tdrop)}")
    mdrop_pct = int(round(args.modality_dropout_p * 100))
    tag = (f"lf{int(round(args.label_fraction * 100)):03d}"
           + ("_no" + "".join(drop) if drop else "")
           + (f"_mdrop{mdrop_pct:02d}" if mdrop else "")
           + (f"_LIMIT{args.limit}" if args.limit else ""))

    # ---- data -------------------------------------------------------------
    # Excluded stars are removed from TRAIN and CAL but NOT from TEST: this
    # model's own reported metrics stay on its full frozen test fold, while the
    # stars the downstream probe will score on are guaranteed unseen.
    excl = None
    if args.exclude_star_ids:
        with open(args.exclude_star_ids) as f:
            blob = json.load(f)
        if isinstance(blob, dict):
            keys = [args.exclude_key] if args.exclude_key else list(blob)
            excl = sorted({int(s) for k in keys for s in blob[k]})
        else:
            excl = sorted({int(s) for s in blob})
        print(f"[exclude] {len(excl):,} star ids from {args.exclude_star_ids}"
              f" (keys={args.exclude_key or 'ALL'})")

    train_ds, train_ld = _loader(args.master, "train", args, shuffle=True,
                                 label_fraction=args.label_fraction,
                                 drop_modalities=drop, exclude_star_ids=excl)
    cal_ds, cal_ld = _loader(args.master, "cal", args, shuffle=False,
                             drop_modalities=drop, exclude_star_ids=excl)
    te_ds, te_ld = _loader(args.master, "test", args, shuffle=False,
                           drop_modalities=drop)
    print(f"[data] train {len(train_ds):,} (label_fraction={args.label_fraction}) "
          f"| cal {len(cal_ds):,} | test {len(te_ds):,} | drop={drop or '-'}")

    # Carve a val fold out of TRAIN for early stopping. Never touch cal/test:
    # cal must stay unseen for the CQR coverage guarantee, test for the metric.
    # The 256 floor keeps early stopping meaningful at full scale, but must not
    # exceed the fold itself (it would leave zero training rows under --limit).
    n_val = min(max(256, int(len(train_ds) * args.val_frac)),
                max(1, len(train_ds) // 5))
    perm = np.random.RandomState(args.seed).permutation(len(train_ds))
    val_idx, fit_idx = perm[:n_val], perm[n_val:]
    if len(fit_idx) == 0:
        raise ValueError(f"no training rows left after carving {n_val} val from "
                         f"{len(train_ds)}")

    y_all = train_ds._y[fit_idx].astype(np.float64)
    y_mean, y_std = float(y_all.mean()), float(y_all.std() + 1e-6)
    print(f"[data] train-space y: mean={y_mean:.4f} std={y_std:.4f}")

    fit_ld = DataLoader(
        torch.utils.data.Subset(train_ds, fit_idx.tolist()),
        batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        collate_fn=collate_supervised, pin_memory=True,
        persistent_workers=args.num_workers > 0)
    val_ld = DataLoader(
        torch.utils.data.Subset(train_ds, val_idx.tolist()),
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        collate_fn=collate_supervised, pin_memory=True,
        persistent_workers=args.num_workers > 0)

    # ---- model ------------------------------------------------------------
    shapes = {m: s for m, s in DEFAULT_SHAPES.items() if m not in drop}
    model = SupervisedMultimodalModel(
        shapes, d_model=args.d_model, n_layers=args.n_layers,
        n_heads=args.n_heads, n_quantiles=len(QUANTILES)).to(device)
    print("[model]\n" + model.describe())

    loss_fn = CQR(list(QUANTILES), reduction="mean")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)

    # ---- stopping schedule, in optimizer steps -----------------------------
    # One "eval unit" = `eval_every` steps. At the defaults that is exactly one
    # epoch, so every quantity below reduces to the original epoch loop. With --eval-every-steps the
    # tolerance, the cadence and the budget stop scaling with n.
    steps_per_epoch = max(1, -(-len(fit_idx) // args.batch_size))
    eval_every = args.eval_every_steps or steps_per_epoch
    max_steps = args.max_steps or args.max_epochs * steps_per_epoch
    max_evals = max(1, -(-max_steps // eval_every))
    patience_evals = args.patience_evals or args.patience
    step_mode = bool(args.eval_every_steps or args.max_steps
                     or args.patience_evals)
    print(f"[sched] {steps_per_epoch} steps/epoch | eval every {eval_every} "
          f"steps | max {max_steps} steps ({max_evals} evals) | patience "
          f"{patience_evals} evals = {patience_evals * eval_every} steps"
          + ("  [STEP MODE]" if step_mode else "  [epoch mode]"))
    if step_mode and len(val_idx) < 100:
        print(f"[sched] ⚠️  val fold is only {len(val_idx)} stars. Selecting the "
              f"min over {max_evals} evaluations on a fold this small is "
              f"selection on NOISE, and step-denominated patience makes that "
              f"worse, not better. Treat this point as unvalidated.")

    # T_max in eval units, so the cosine shape is identical at every n (and
    # identical to the old per-epoch schedule when eval_every == steps_per_epoch).
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_evals)

    # Preemption contract (spot QoS): dump every eval, resume from the dump.
    # Without this a requeue silently restarts from zero -- the failure mode
    # that made a previous Kepler sweep's newest checkpoint its WORST one.
    ckpt_path = out_dir / f"last_{tag}.pt"
    best, best_state, stall, start_step = float("inf"), None, 0, 0
    hist = []
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        best, stall = ck["best"], ck["stall"]
        # Older checkpoints only carry "epoch"; map it back onto steps.
        start_step = ck.get("step", (ck["epoch"] + 1) * steps_per_epoch)
        best_state, hist = ck["best_state"], ck["hist"]
        print(f"[resume] from {ckpt_path} at step {start_step} (best={best:.5f})")

    @torch.no_grad()
    def _validate():
        model.eval()
        vtot, vn = 0.0, 0
        for batch in val_ld:
            if batch is None:
                continue
            y = ((batch["y"].to(device) - y_mean) / y_std).unsqueeze(1)
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                vloss = loss_fn(model(batch["modalities"],
                                      batch["mask"]).unsqueeze(1), y)
            vtot += float(vloss) * len(y)
            vn += len(y)
        model.train()
        return vtot / max(vn, 1)

    def _batches():
        """Endless stream of training batches; reshuffles on every pass."""
        while True:
            for b in fit_ld:
                yield b

    # The stream is endless, so an empty loader would spin forever instead of
    # falling out of an epoch loop. Refuse rather than hang.
    if len(fit_ld) == 0:
        raise ValueError(f"fit loader is empty ({len(fit_idx)} fit rows, "
                         f"batch_size={args.batch_size}) -- nothing to train on")

    # Train-time JOINT modality dropout (protocol C). ONE Bernoulli draw per
    # STAR, shared across every modality in `mdrop` — copied from
    # activity_xgb.py::run_loss. Independent per-modality draws would remove
    # all of them together only p^k of the time, so with vsini's two spectra the
    # model would almost never train the both-absent condition that r2_drop
    # measures. Never applied to val/cal/test: early stopping and the headline
    # metric stay on the full input, exactly as in the FAME tx arms.
    drop_gen = torch.Generator().manual_seed(args.seed + 12345)
    n_dropped_rows = 0

    def _train_dropout(batch):
        nonlocal n_dropped_rows
        if not mdrop or args.modality_dropout_p <= 0:
            return batch
        B = next(iter(batch["mask"].values())).shape[0]
        sel = torch.rand(B, generator=drop_gen) < args.modality_dropout_p
        n_dropped_rows += int(sel.sum())
        mask, mods_t = dict(batch["mask"]), dict(batch["modalities"])
        for m in mdrop:
            if m not in mask:
                continue
            mask[m] = mask[m] & ~sel
            if not bool(mask[m].any()):
                mods_t[m] = None      # matches collate's all-absent convention
        return {**batch, "mask": mask, "modalities": mods_t}

    if mdrop:
        print(f"[drop] train dropout p={args.modality_dropout_p} JOINT over "
              f"{sorted(mdrop)} | r2_drop eval removes {sorted(tdrop) or '-'}")

    step, stop = start_step, False
    t0, tot, n, n_empty_rows = time.time(), 0.0, 0, 0
    model.train()
    for batch in _batches():
        if stop or step >= max_steps:
            break
        if batch is None:
            continue
        # Count stars with NO present modality. The model tolerates them
        # (model.embed takes B from the mask), but they carry no signal, and a
        # rising count is the signature of a data-path regression rather than
        # of a hard task -- exactly the silent all-zero failure mode that has
        # bitten this pipeline before. Reported every eval; never silent.
        present_any = torch.stack(list(batch["mask"].values()), dim=1).any(dim=1)
        n_empty_rows += int((~present_any).sum())
        # AFTER the counter: rows the protocol deliberately empties are not a
        # data-path regression, and counting them would make the warning fire on
        # every mdrop run.
        batch = _train_dropout(batch)
        y = ((batch["y"].to(device) - y_mean) / y_std).unsqueeze(1)
        with torch.autocast("cuda", dtype=torch.bfloat16,
                            enabled=device.type == "cuda"):
            pred = model(batch["modalities"], batch["mask"])
            # CQR expects [N, n_labels, n_q]; one label here.
            loss = loss_fn(pred.unsqueeze(1), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tot += float(loss.detach()) * len(y)
        n += len(y)
        step += 1

        if step % eval_every:
            continue

        sched.step()
        if n_empty_rows:
            print(f"  [warn] {n_empty_rows:,}/{n:,} training stars had ZERO "
                  f"loadable modalities since the last eval "
                  f"({100.0 * n_empty_rows / max(n, 1):.2f}%)")
        va_l = _validate()
        tr_l = tot / max(n, 1)
        ev = step // eval_every
        # `epoch` is kept for existing history readers, and means COMPLETED
        # EPOCHS (1-based), so at the defaults hist[-1]["epoch"] == len(hist)
        # exactly as the old loop's epoch count did. Do not add 1 to it.
        hist.append({"epoch": step // steps_per_epoch, "eval": ev, "step": step,
                     "train": tr_l, "val": va_l, "secs": time.time() - t0})
        print(f"  ev{ev:04d} step{step:07d} ep{step // steps_per_epoch:04d} "
              f"train {tr_l:.5f} val {va_l:.5f} ({time.time() - t0:.0f}s)")
        if va_l < best - 1e-5:
            best, stall = va_l, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            stall += 1
        # Atomic-ish dump so a preemption resumes instead of restarting.
        tmp = ckpt_path.with_suffix(".tmp")
        try:  # shared filesystems can throw transient "no space" errors: keep the last good checkpoint and train on
            torch.save({"state_dict": model.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "best": best, "stall": stall,
                        "step": step, "epoch": step // steps_per_epoch,
                        "best_state": best_state, "hist": hist,
                        "y_mean": y_mean, "y_std": y_std}, tmp)
            tmp.replace(ckpt_path)
        except (RuntimeError, OSError) as e:
            print(f"  [warn] checkpoint not written at step {step}: {e}", flush=True)
        t0, tot, n, n_empty_rows = time.time(), 0.0, 0, 0
        if stall >= patience_evals:
            print(f"  early stop at step {step} (eval {ev}, "
                  f"patience={patience_evals} evals = "
                  f"{patience_evals * eval_every} steps)")
            stop = True

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save({"state_dict": model.state_dict(), "y_mean": y_mean,
                "y_std": y_std, "args": vars(args), "shapes": shapes},
               out_dir / f"model_{tag}.pt")

    # ---- conformalize on cal, score on test -------------------------------
    q_cal, y_cal, _, _ = _predict(model, cal_ld, device, y_mean, y_std)
    q_te, y_te, id_te, _ = _predict(model, te_ld, device, y_mean, y_std)
    q_cqr = cqr_adjust(q_cal, y_cal, q_te)
    yp = q_te[:, 2]                                   # median quantile

    # This block must stay label-conditional: unconditionally it fails
    # AFTER a full training run: `teff_class` / `e_logRpHKcl`
    # come from the ACTIVITY loader, never from the raw multimodal master that
    # build_training_master.py joins against, so `pd.read_parquet(columns=...)`
    # raised ArrowInvalid for all three labels. The checkpoint is written above
    # (model_{tag}.pt) so nothing was lost, but the summary/predictions CSVs were.
    # The metrics are now label-agnostic and the activity buckets are a bonus
    # taken only when the master actually carries the columns.
    ss_res = float(np.sum((y_te - yp) ** 2))
    ss_tot = float(np.sum((y_te - np.mean(y_te)) ** 2))
    res = {"arm": f"supervised_{tag}", "label_col": args.label_col,
           "n_test": int(len(y_te)),
           "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
           "rmse": float(np.sqrt(np.mean((y_te - yp) ** 2))),
           "mae": float(np.mean(np.abs(y_te - yp))),
           "coverage_95": float(np.mean((y_te >= q_cqr[:, 0])
                                        & (y_te <= q_cqr[:, -1])))}

    # ---- r2_drop: the SAME weights, scored with `tdrop` absent -------------
    # Same stars, same order, same conformal correction fitted on the full-input
    # cal fold — so r2 - r2_drop is attributable to the missing modality and
    # nothing else. ss_tot is the full-input one on purpose: R2 must be measured
    # against the same variance, or the two numbers are on different scales.
    if tdrop:
        q_dr, y_dr, id_dr, any_dr = _predict(model, te_ld, device, y_mean,
                                             y_std, ablate=tdrop)
        if not np.array_equal(id_dr, id_te):
            raise RuntimeError("drop-eval returned a different star order; "
                               "r2_drop would not be paired with r2")
        yp_dr = cqr_adjust(q_cal, y_cal, q_dr)[:, 2]
        res.update({
            "r2_drop": (1.0 - float(np.sum((y_te - yp_dr) ** 2)) / ss_tot
                        if ss_tot > 0 else float("nan")),
            "rmse_drop": float(np.sqrt(np.mean((y_te - yp_dr) ** 2))),
            "mae_drop": float(np.mean(np.abs(y_te - yp_dr))),
            "test_dropped": ",".join(tdrop),
            "train_dropout_p": float(args.modality_dropout_p),
            "train_dropout_modalities": ",".join(mdrop),
            "drop_eval_mode": "ablate"})
        res["r2_retained"] = (res["r2_drop"] / res["r2"]
                              if res["r2"] > 0 else float("nan"))
        # Stars with NOTHING left after the drop are a COVERAGE fact about the
        # survey overlap, not a statement about cross-modal recovery — the model
        # can only emit its prior for them. Measured on this master: 0.1% for
        # activity/lamost but 6.4% for vsini/apogee+galah, so the split matters.
        # `_nonempty` is the cross-modal number; `r2_drop` stays the headline so
        # it is comparable to the FAME tx arms, which do not make this cut.
        k = any_dr.astype(bool)
        res["n_test_drop_empty"] = int((~k).sum())
        if k.any() and (~k).any():
            ss_tot_k = float(np.sum((y_te[k] - np.mean(y_te[k])) ** 2))
            res["r2_drop_nonempty"] = (
                1.0 - float(np.sum((y_te[k] - yp_dr[k]) ** 2)) / ss_tot_k
                if ss_tot_k > 0 else float("nan"))
        print(f"[drop] r2 {res['r2']:.4f} -> r2_drop {res['r2_drop']:.4f} "
              f"(retained {res['r2_retained']:.3f}) with {sorted(tdrop)} absent"
              f" | {res['n_test_drop_empty']:,}/{len(y_te):,} test stars left "
              f"with NO modality")
    buckets = None
    have = set(pq.ParquetFile(args.master).schema.names)
    if {"teff_class", "e_logRpHKcl"} <= have:
        meta = pd.read_parquet(
            args.master, columns=["gaia_source_id", "teff_class", "e_logRpHKcl"]
        ).set_index("gaia_source_id").reindex(id_te)
        act_res, buckets = score_activity(
            f"supervised_{tag}", y_te, yp, q_cqr,
            meta["teff_class"].to_numpy(dtype=object),
            meta["e_logRpHKcl"].to_numpy(dtype=float), error_weight=False)
        res.update(act_res)
    else:
        print("[score] master carries no teff_class/e_logRpHKcl -- reporting "
              "generic regression metrics only (activity buckets skipped)")
    # `evals_run` and `steps_run` are the real budget in step mode; `epochs_run`
    # is kept and still means epochs (= evals only when eval_every is one
    # epoch). `best_step` vs `steps_run` is the truncation test: if the gap
    # equals patience*eval_every the run stopped the moment it was allowed to,
    # which is what a step-starved small-n point looks like.
    _best_i = int(min(range(len(hist)), key=lambda i: hist[i]["val"])) if hist else -1
    res.update({"label_fraction": args.label_fraction,
                "n_train": int(len(fit_idx)), "dropped": ",".join(drop),
                "params": model.num_parameters(), "best_val": best,
                "epochs_run": hist[-1]["epoch"] if hist else 0,
                "evals_run": len(hist), "steps_run": hist[-1]["step"] if hist else 0,
                "steps_per_epoch": steps_per_epoch, "eval_every": eval_every,
                "patience_evals": patience_evals, "step_mode": step_mode,
                "n_val": int(len(val_idx)), "n_cal": int(len(cal_ds)),
                "best_step": hist[_best_i]["step"] if hist else 0,
                "val_gain_pct": (100.0 * (hist[0]["val"] - best) / hist[0]["val"]
                                 if hist and hist[0]["val"] else float("nan"))})
    print("\n" + json.dumps({k: v for k, v in res.items()
                             if not isinstance(v, (list, dict))}, indent=1))

    pd.DataFrame([res]).to_csv(out_dir / f"summary_{tag}.csv", index=False)
    pd.DataFrame(hist).to_csv(out_dir / f"history_{tag}.csv", index=False)
    preds = {"gaia_source_id": id_te, "y_true": y_te, "y_pred": yp,
             "residual": yp - y_te,
             **{f"q{i}": q_cqr[:, i] for i in range(q_cqr.shape[1])}}
    if tdrop:
        # Paired per-star, so the drop can be stratified after the fact (by
        # which OTHER modalities the star still has, by evol class, ...).
        preds["y_pred_drop"] = yp_dr
        preds["residual_drop"] = yp_dr - y_te
    if args.label_col == "logRpHKcl":
        # keep the legacy names the activity analyses read (activity_xgb.py,
        # anomaly_overactive.py, validate_catalog_min2.py)
        preds["logRpHK_true"], preds["logRpHK_pred"] = y_te, yp
    pd.DataFrame(preds).to_csv(out_dir / f"predictions_{tag}.csv", index=False)
    if buckets is not None:
        pd.DataFrame(buckets).to_csv(out_dir / f"bias_buckets_{tag}.csv",
                                     index=False)
    print(f"\nwrote {out_dir}/*_{tag}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
