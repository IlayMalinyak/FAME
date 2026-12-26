"""Kepler flow + CausalFM on the full-length set: search.py --data real --gen flow --enc causalfm
--zgrad, but on data_real_full/ (cluster/causal_inputs_full.py) with per-star length. search.py is
not changed and its runs stay reproducible; the model classes, the flow loss and the quick eval are imported from it.

Stars (train side of the sky split; the test side is never read):
  full   >= 2 CausalFM windows (8818 cadences, 184 d): generator sample (context 16-128 d, one length per batch, + 64 d
         forecast) + CausalFM triplet. A star enters a batch only if the batch's context fits next to one 90-d window
         (n >= context + forecast + 4409), so short stars are drawn at short contexts only. Anchor = a window that does
         not overlap the generator's span, positive = another window of the star, negative = another training star's
         window with the anchor's index (as search.py; here among the stars that have that window).
  short  80 d <= n < 184 d: generator-only samples conditioned on the learned "no z" vector (as --single in
         search_tess.py); --short of them are added per step (default: batch x their share of the training stars).
Labels (--cfm sup): CausalFM's targets (log Prot, logg, kmag_abs), standardized on the training stars (search.py used
them as the dataset returns them). Width: --cfm_w sets every CausalFM width (as search_tess.build_causalfm; 0 = the
config's 304). Early stopping (--patience): the full training loss on every val-side full star, 300 fixed-seed
batches, 2000 warm-up steps then a constant learning rate; one scheduler only.

Scores, validation side only, every --eval_every steps:
  <name>          search.py's eval set and protocol unchanged (8000 val-side stars with 1000 d, read from data_real/, 7
                  windows of 128 d, first 10 CausalFM windows, CCA fitted on train-side stars) -> results/search_real.csv,
                  comparable with the earlier runs
  <name>@allval   every val-side star with at least one whole 90-d window, at its own length: up to 7 windows of 128 d
                  from the start (one shorter context below 128 d), z averaged over its first <= 10 CausalFM windows;
                  the generator reads z from a non-overlapping window, or the "no z" vector when there is none; CCA
                  fitted on the same train-side stars as above -> results/search_real_full.csv

python search_kfull.py --name kfull_fl_cfm192_sup --cfm sup --cfm_w 192 --steps 400000 --eval_every 20000 --patience 2
"""
import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import probe
import search
from data import DT, HORIZON, MAX_CTX
from search import CW, HERE, P, Model, gen_loss, quick_eval

OUT = f"{HERE}/data_real_full"
NW_MAX, NW_EVAL = 14, search.NCW
MIN_N = 80 * 48


def build_causalfm(a):
    """LatentCausalV2HeavyNoAttn of the leak-free Kepler config with every width (CNN, AstroConformer, Conformer mixer,
    regressor) set to --cfm_w instead of 304; depths, heads, losses and loss weights unchanged."""
    import yaml
    from nn.causal_models import LatentCausalV2HeavyNoAttn
    cfg = yaml.safe_load(os.path.expandvars(open(search.CFM_CFG).read()))
    assert cfg["Data"]["model_name"] == "LatentCausalV2HeavyNoAttn" and int(cfg["Data"]["seq_len"]) == CW and cfg["Loss"]["objective"] == "simclr"
    assert cfg["Data"]["prediction_labels"] == ["Prot", "logg", "kmag_abs"] and int(cfg["Data"]["num_cls"]) == NW_MAX
    w = a.cfm_w
    if w:
        cfg["CNNEncoder"]["encoder_dims"], cfg["CNNEncoder"]["output_dim"] = [max(8, w // 8), w // 4, w // 2, w], w
        cfg["AstroConformer"]["encoder_dim"] = cfg["AstroConformer"]["output_dim"] = cfg["Conformer"]["encoder_dim"] = w
        cfg["DoubleInputRegressor"]["projector_dim"] = cfg["DoubleInputRegressor"]["feature_dim"] = w
    return LatentCausalV2HeavyNoAttn(cfg), float(cfg["Loss"].get("lambda_reg", 1.0))


def cfm_z(model, x4):
    from nn.causal_models import LatentCausalV2Heavy
    return LatentCausalV2Heavy._pool(model.cfm.physics_encoder(model.cfm.stem(x4))).float()


class KModel(Model):
    def __init__(self, a):
        search.build_causalfm = build_causalfm  # Model's --enc causalfm then builds the width-scaled Kepler model
        super().__init__(a)
        self.znull = nn.Parameter(torch.zeros(self.cfm.output_dim))

    def loss(self, ctx, y, w, cf, drop, short=None):
        xa, xp, xn, kwin, ylab = cf
        parts = {}
        out = self.cfm(xa, xp, xn)  # CausalFM's own training loss + window head (+ label regression), as search.py
        total = out["loss"] + F.cross_entropy(out["pred_instrument"].float(), kwin)
        parts["cfm_ssl"], parts["cfm_rec"] = (out["physics_loss"] + out["instrument_loss"]).item(), out["reconstruction_loss"].item()
        if ylab is not None:
            ok = torch.isfinite(ylab)
            reg = ((out["pred_physics"].float() - torch.where(ok, ylab, torch.zeros_like(ylab))) ** 2 * ok).sum() / ok.sum().clamp(min=1)
            total, parts["reg"] = total + self.lam_reg * reg, reg.item()
        zc = out["z1"].float()
        zc = torch.where(drop[:, None], self.znull.to(zc.dtype)[None].expand_as(zc), zc)
        if short is not None:  # short stars: generator only, always the "no z" vector
            ctx, y, w = torch.cat([ctx, short[0]]), torch.cat([y, short[1]]), torch.cat([w, short[2]])
            zc = torch.cat([zc, self.znull.to(zc.dtype)[None].expand(len(short[0]), -1)])
        xc = ctx.view(len(ctx), -1, P)
        m = xc.mean((1, 2), keepdim=True)
        s = xc.std((1, 2), unbiased=False, keepdim=True).clamp_min(1e-4)
        x1 = (y.view(len(y), -1, P) - m) / s
        x0, tau = torch.randn_like(x1), torch.rand(len(x1), device=x1.device)
        xt = (1 - tau[:, None, None]) * x0 + tau[:, None, None] * x1
        o, norm, _ = self.gen(xc, zc, xt, tau)
        g = gen_loss(self.gen, o, y, w, norm, "flow", x0)
        parts["gen"], total = g.item(), total + g
        return total, parts


class Pool:
    """A set of stars (compact rows) sorted by length, and by window count for the negatives."""

    def __init__(self, rows, nlen, nwin):
        rows = torch.as_tensor(rows)
        o = torch.argsort(nlen[rows], stable=True)
        self.rows, self.n = rows[o], nlen[rows][o].contiguous()
        self.byw = rows[torch.argsort(nwin[rows], descending=True, stable=True)]
        self.cnt = torch.stack([(nwin[rows] > k).sum() for k in range(NW_MAX)])  # stars that have window k

    def draw(self, need, B, gen):
        """B stars with at least `need` cadences (None when there is none)."""
        e0 = int(torch.searchsorted(self.n, need))
        if e0 >= len(self.rows):
            return None
        return self.rows[e0 + torch.randint(0, len(self.rows) - e0, (B,), generator=gen)]


def draw_nc(gen):
    lo, hi = math.log(16 / DT / P), math.log(MAX_CTX / P)
    return int(torch.exp(torch.rand((), generator=gen) * (hi - lo) + lo).round()) * P  # one context length per batch, 16-128 d


def sample_full(flux, weight, nlen, nwin, pool, B, nc, gen):
    """Generator span [origin - nc, origin + HORIZON) and a CausalFM anchor window that does not overlap it, on stars
    with n >= nc + HORIZON + CW. Returns ctx [B, nc], y [B, HORIZON], w, star, anchor window, positive window, negative star."""
    S = nc + HORIZON
    star = pool.draw(S + CW, B, gen)
    n, nw = nlen[star], nwin[star]
    k = torch.arange(NW_MAX)
    L1 = (k * CW - S + 1).clamp_min(0)[None].expand(B, -1)               # spans that end before window k starts
    L2 = (n[:, None] - (k[None] + 1) * CW - S + 1).clamp_min(0)          # spans that start after window k ends
    feas = ((L1 + L2) > 0) & (k[None] < nw[:, None])
    ka = torch.multinomial(feas.float(), 1, generator=gen)[:, 0]         # window 0 is always feasible for these stars
    l1, l2 = L1.gather(1, ka[:, None])[:, 0], L2.gather(1, ka[:, None])[:, 0]
    u = (torch.rand(B, generator=gen) * (l1 + l2)).long().clamp(max=l1 + l2 - 1)
    origin = torch.where(u < l1, nc + u, (ka + 1) * CW + nc + (u - l1))
    kp = (ka + 1 + (torch.rand(B, generator=gen) * (nw - 1)).long().clamp(max=nw - 2)) % nw
    c = pool.cnt[ka]
    j = (torch.rand(B, generator=gen) * c).long().clamp(max=c - 1)
    neg = pool.byw[j]
    neg = torch.where(neg == star, pool.byw[(j + 1) % c], neg)
    ar = torch.arange(-nc, HORIZON)
    assert int((origin - nc).min()) >= 0 and bool((origin + HORIZON <= n).all())
    win = flux[star[:, None], origin[:, None] + ar]
    return win[:, :nc], win[:, nc:], weight[star[:, None], origin[:, None] + ar[nc:]], star, ka, kp, neg


def sample_short(flux, weight, nlen, pool, B, nc, gen):
    star = pool.draw(nc + HORIZON, B, gen)
    if star is None:  # no short star is long enough for this batch's context
        return None
    n = nlen[star]
    span = n - HORIZON - nc + 1
    origin = nc + (torch.rand(B, generator=gen) * span).long().clamp(max=span - 1)
    ar = torch.arange(-nc, HORIZON)
    win = flux[star[:, None], origin[:, None] + ar]
    return win[:, :nc], win[:, nc:], weight[star[:, None], origin[:, None] + ar[nc:]]


def eval_windows(m, k):
    """For each of a star's m eval windows of 128 d: the CausalFM window (of its first k) that does not overlap it and is
    nearest to the eval window 3 steps away, or -1 when every window overlaps (search.causal_eval_windows for m 7, k 10)."""
    c = (np.arange(k) + 0.5) * CW
    out = []
    for j in range(m):
        free = (np.arange(k) * CW + CW <= j * MAX_CTX) | (np.arange(k) * CW >= (j + 1) * MAX_CTX)
        out.append(int(np.flatnonzero(free)[np.abs(c[free] - ((j + 3) % m + 0.5) * MAX_CTX).argmin()]) if free.any() else -1)
    return out


@torch.no_grad()
def feats_all(model, flux, X, wfirst, nlen, nwin, rows, dev="cuda", bs=32):
    """Readouts gen, z, gen+z (+ the context mean / log std, as probe.amp) of stars at their own length; rows are compact."""
    model.eval()
    rows = np.asarray(rows)
    n_all, nw_all = nlen.numpy()[rows], nwin.numpy()[rows]
    assert nw_all.min() >= 1
    m_of, k_of = np.minimum(probe.N_WIN, n_all // MAX_CTX), np.minimum(nw_all, NW_EVAL)
    G = np.zeros((len(rows), model.gen.val.out_features)); Z = np.zeros((len(rows), model.cfm.output_dim)); A = np.zeros((len(rows), 2))
    groups = [(m, k, np.flatnonzero((m_of == m) & (k_of == k))) for m in range(1, probe.N_WIN + 1) for k in range(1, NW_EVAL + 1)]
    groups += [(0, 1, np.array([i])) for i in np.flatnonzero(m_of == 0)]  # shorter than 128 d: one context of whole patches
    for m, k, sel in groups:
        if not len(sel):
            continue
        kj = eval_windows(m, k) if m else [-1]
        for i in range(0, len(sel), bs):
            s = sel[i:i + bs]
            r = torch.as_tensor(rows[s])
            lc = m * MAX_CTX if m else int(n_all[s[0]]) // P * P
            x = flux[r, :lc]
            xv = x.double().numpy().reshape(len(s), max(m, 1), -1)
            A[s] = np.stack([xv.mean(-1).mean(1), np.log(np.maximum(xv.std(-1), 1e-4)).mean(1)], 1)
            x = x.to(dev).view(len(s) * max(m, 1), -1)
            xb = X[(wfirst[r][:, None] + torch.arange(k)).reshape(-1)].to(dev).float()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                zf = cfm_z(model, xb).view(len(s), k, -1)
                zc = torch.stack([zf[:, q] if q >= 0 else model.znull.float()[None].expand(len(s), -1) for q in kj], 1).reshape(len(x), -1)
                g = model.gen(x.view(len(x), -1, P), zc, torch.zeros(len(x), 1, P, device=dev), torch.zeros(len(x), device=dev))[2].float()
            G[s], Z[s] = g.view(len(s), max(m, 1), -1).mean(1).cpu().numpy(), zf.mean(1).cpu().numpy()
    model.train()
    return {"gen": np.hstack([G, A]), "z": np.hstack([Z, A]), "gen+z": np.hstack([G, Z, A])}


def take(path, rows):
    """Rows of a .npy file in host RAM: the whole file in one pass when most of it is wanted, else the rows by memmap."""
    a = np.load(path, mmap_mode="r")
    if len(rows) > 0.5 * len(a):
        a = np.load(path)
        return a if len(rows) == len(a) else np.ascontiguousarray(a[rows])
    return np.ascontiguousarray(a[rows])


def train(a):
    dev = "cuda"
    torch.manual_seed(a.seed)
    run = f"{HERE}/runs/search_kfull/{a.name}"
    os.makedirs(run, exist_ok=True)
    t0 = time.time()
    meta = pd.read_csv(f"{OUT}/meta.csv")
    assert set(meta.side) == {"train", "val"}, "data_real_full holds train- and val-side stars only"
    ci = np.load(f"{OUT}/causal_index.npy")
    n_np, nw_np = meta.n.to_numpy(), ci[:, 1]
    assert (nw_np == n_np // CW).all() and n_np.min() >= MIN_N and nw_np.max() <= NW_MAX
    side = meta.side.to_numpy()
    tr = np.flatnonzero((side == "train") & (nw_np >= 2))
    sh = np.flatnonzero((side == "train") & (nw_np < 2))
    va = np.flatnonzero((side == "val") & (nw_np >= 2))       # validation loss
    vb = np.flatnonzero((side == "val") & (nw_np >= 1))       # @allval scores
    print(f"[stars] train: full {len(tr)}, generator-only {len(sh)}; val: full {len(va)}, with >= 1 window {len(vb)}, "
          f"without a whole 90-d window (not scored) {int(((side == 'val') & (nw_np < 1)).sum())}", flush=True)
    share = len(sh) / max(len(tr), 1)
    if a.n_train:  # nested fixed subsets of the train side, as search.py --n_train; the short stars keep their share
        assert a.n_train <= len(tr), (a.n_train, len(tr))
        tr = np.sort(tr[np.random.default_rng(12345).permutation(len(tr))[:a.n_train]])
        sh = np.sort(sh[np.random.default_rng(12345).permutation(len(sh))[:max(1, round(share * a.n_train))]])
    n_short = (max(1, round(a.batch * share)) if len(sh) else 0) if a.short < 0 else a.short
    keep = np.unique(np.concatenate([tr, sh, va, vb])) if a.n_train else np.arange(len(meta))  # all stars: the files are read whole, no second copy
    pos = np.full(len(meta), -1, np.int64)
    pos[keep] = np.arange(len(keep))
    flux = torch.from_numpy(take(f"{OUT}/flux.npy", keep))
    weight = torch.from_numpy(~take(f"{OUT}/gaps.npy", keep))
    wrow = np.concatenate([np.arange(ci[k, 0], ci[k, 0] + ci[k, 1]) for k in keep])
    X = torch.from_numpy(take(f"{OUT}/causal_inputs.npy", wrow))
    nlen, nwin = torch.as_tensor(n_np[keep]), torch.as_tensor(nw_np[keep])
    wfirst = torch.as_tensor(np.concatenate([[0], np.cumsum(nw_np[keep])[:-1]]))
    assert len(X) == int(nwin.sum()) and tuple(X.shape[1:]) == (4, CW)
    assert bool((X[wfirst[torch.as_tensor(pos[tr[:2000]])], 0].abs().sum(-1) > 0).float().mean() > 0.99), "causal_inputs_full.py has not covered the training stars"
    ptr, pva = Pool(pos[tr], nlen, nwin), Pool(pos[va], nlen, nwin)
    psh = Pool(pos[sh], nlen, nwin) if n_short else None
    print(f"training stars: {len(tr)} full + {len(sh)} generator-only ({n_short} generator-only samples per step of {a.batch}); "
          f"90-d windows of the full training stars {int(nw_np[tr].sum())}; flux {tuple(flux.shape)}, CausalFM inputs {tuple(X.shape)} in host RAM ({time.time() - t0:.0f}s)", flush=True)
    Ylab = None
    if a.cfm == "sup":  # the label-free runs never read the labels
        lab = np.load(f"{OUT}/causal_labels.npy")
        mu, sd = np.nanmean(lab[tr], 0), np.nanstd(lab[tr], 0)
        Ylab = torch.full((len(keep), 3), torch.nan)
        Ylab[pos[tr]] = torch.tensor((lab[tr] - mu) / sd)
        Ylab[pos[va]] = torch.tensor((lab[va] - mu) / sd)  # val-side labels, on the training stars' scale: only inside the validation loss
        print(f"CausalFM sup labels (log Prot, logg, kmag_abs; standardized on the training stars): finite per label "
              f"{torch.isfinite(Ylab[pos[tr]]).sum(0).tolist()} of {len(tr)}; val {torch.isfinite(Ylab[pos[va]]).sum(0).tolist()} of {len(va)}", flush=True)

    # search.py's eval set, read from data_real/ so that its scores are computed exactly as for the earlier runs
    import realdata
    es = search.eval_set("real")
    old = pd.read_csv(f"{realdata.OUT}/meta.csv")
    assert (old.side.to_numpy()[es["rows"]] == "val").all() and (old.side.to_numpy()[es["fit_rows"]] == "train").all()
    assert not np.isin(es["ids"], meta.KID.to_numpy()[tr]).any() and not np.isin(es["ids"], meta.KID.to_numpy()[sh]).any()
    t1 = time.time()
    Eflux, Efit = take(f"{realdata.OUT}/flux.npy", es["rows"]), take(f"{realdata.OUT}/flux.npy", es["fit_rows"])
    Ex, Exfit = take(f"{realdata.OUT}/causal_inputs.npy", es["rows"]), take(f"{realdata.OUT}/causal_inputs.npy", es["fit_rows"])
    # @allval: every val-side star with a whole 90-d window
    ids = meta.KID.to_numpy()[vb]
    full = pd.read_parquet(f"{realdata.OUT}/labels.parquet").drop_duplicates("KID").set_index("KID").reindex(ids).reset_index(drop=True)
    spec = {k: np.load(f"{realdata.OUT}/spec_{k}.npz") for k in realdata.SPEC}

    def spec_of(k):
        p = pd.Series(np.arange(len(spec[k]["KID"])), index=spec[k]["KID"]).reindex(ids)
        S = np.full((len(ids), spec[k]["feats"].shape[1]), np.nan)
        S[p.notna().to_numpy()] = spec[k]["feats"][p.dropna().astype(int).to_numpy()]
        return S
    esb = dict(es, ids=ids, labels=full[realdata.LABELS], attr=full[realdata.LABELS + ["kepmag"]], specs={k: spec_of(k) for k in realdata.SPEC},
               out=f"{HERE}/results/search_real_full.csv")
    print(f"eval: search.py's set {len(es['ids'])} val-side stars (1000 d), CCA-fit {len(es['fit_rows'])} train-side stars; @allval {len(ids)} val-side stars, "
          f"with spectrum {({k: int(np.isfinite(v).all(1).sum()) for k, v in esb['specs'].items()})} ({time.time() - t1:.0f}s)", flush=True)

    model = KModel(a).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    if not a.eval_only: json.dump({**vars(a), "n_params": n_par, "n_short": n_short}, open(f"{run}/config.json", "w"), indent=1)
    print(f"{a.name}: {n_par / 1e6:.2f} M params ({sum(p.numel() for p in model.cfm.parameters()) / 1e6:.2f} M CausalFM, of which "
          f"{sum(p.numel() for p in model.cfm.physics_encoder.parameters()) / 1e6:.2f} M physics branch; z dim {model.cfm.output_dim})", flush=True)
    own = [p for n_, p in model.named_parameters() if n_.startswith("cfm.")]
    rest = [p for n_, p in model.named_parameters() if not n_.startswith("cfm.")]
    opt = torch.optim.AdamW([{"params": rest}, {"params": own, "lr": a.cfm_lr}], lr=a.lr, weight_decay=0.01)
    # ONE scheduler only (a LambdaLR built after a OneCycleLR runs at 1 / 25 of the intended rate)
    if a.patience:
        # --cos_from C (fixed budget): warm-up, constant up to step C, then a cosine decay to zero at --steps; no early stop
        cos = lambda k: 0.5 * (1 + math.cos(math.pi * min(1.0, max(0.0, (k - a.cos_from) / max(1, a.steps - a.cos_from))))) if a.cos_from else 1.0
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, (k + 1) / 2000) * cos(k))
    else:
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, [a.lr, a.cfm_lr], total_steps=a.steps, pct_start=0.05)
    print("learning rates after warm-up: " + ", ".join(f"{b:.1e}" for b in (sched.base_lrs if a.patience else [a.lr, a.cfm_lr])), flush=True)
    gen = torch.Generator().manual_seed(a.seed)
    start, best, bad = 1, math.inf, 0
    if os.path.exists(f"{run}/ckpt.pt"):  # a preempted / requeued job continues from its last eval
        ck = torch.load(f"{run}/ckpt.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        gen.set_state(ck["gen"].cpu())
        start, (best, bad) = ck["step"] + 1, ck["es"]
        print(f"resumed from step {ck['step']}", flush=True)

    def batch_loss(pool, g, with_short):
        nc = draw_nc(g)
        ctx, y, w, star, ka, kp, neg = sample_full(flux, weight, nlen, nwin, pool, a.batch, nc, g)
        short = sample_short(flux, weight, nlen, psh, n_short, nc, g) if with_short and psh is not None else None
        drop = torch.rand(a.batch, generator=g) < a.zdrop
        cf = (X[wfirst[star] + ka].to(dev).float(), X[wfirst[star] + kp].to(dev).float(), X[wfirst[neg] + ka].to(dev).float(), ka.to(dev),
              Ylab[star].to(dev) if Ylab is not None else None)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model.loss(ctx.to(dev), y.to(dev), w.to(dev), cf, drop.to(dev), [t.to(dev) for t in short] if short is not None else None)

    @torch.no_grad()
    def val_loss(nb=300):
        """The full training loss (every term, same weights) on the val-side full stars: nb batches with a fixed seed, so
        every evaluation of every run at one batch size sees the same stars, windows and flow noise."""
        model.eval()
        cs, gs = torch.get_rng_state(), torch.cuda.get_rng_state_all()
        torch.manual_seed(4321)
        g = torch.Generator().manual_seed(4321)
        tot, pt = 0.0, {}
        for _ in range(nb):
            l, parts = batch_loss(pva, g, False)
            tot += l.item() / nb
            for k, v in parts.items():
                pt[k] = pt.get(k, 0) + v / nb
        torch.set_rng_state(cs); torch.cuda.set_rng_state_all(gs)
        model.train()
        return tot, pt

    ar_e, ar_f = np.arange(len(es["rows"])), np.arange(len(es["fit_rows"]))
    if a.eval_only:  # score the best-validation-loss checkpoint once (with NP_DUMP_PRED: dump the probe's predictions)
        model.load_state_dict(torch.load(f"{run}/model_best.pt", map_location=dev)); model.eval()
        print(f"[eval_only] {run}/model_best.pt", flush=True)
        fit = search.model_feats(model, Efit, ar_f, X=Exfit)
        quick_eval(search.model_feats(model, Eflux, ar_e, X=Ex), es, a.name, 0, fit=fit)
        quick_eval(feats_all(model, flux, X, wfirst, nlen, nwin, pos[vb]), esb, a.name + "@allval", 0, fit=fit)
        return
    t0, acc = time.time(), {}
    for step in range(start, a.steps + 1):
        loss, parts = batch_loss(ptr, gen, True)
        assert torch.isfinite(loss), f"loss {loss.item()} at step {step}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        for k, v in parts.items():
            acc[k] = acc.get(k, 0) + v / 500
        if step % 500 == 0:
            print(f"step {step} " + " ".join(f"{k} {v:.4f}" for k, v in acc.items()) + f" {time.time() - t0:.0f}s" + (f" mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G" if step == 500 else ""), flush=True)
            acc = {}
        if step % a.eval_every == 0 or step == a.steps:
            fit = search.model_feats(model, Efit, ar_f, X=Exfit)
            quick_eval(search.model_feats(model, Eflux, ar_e, X=Ex), es, a.name, step, fit=fit)
            quick_eval(feats_all(model, flux, X, wfirst, nlen, nwin, pos[vb]), esb, a.name + "@allval", step, fit=fit)
            torch.save(model.state_dict(), f"{run}/model.pt")
            if a.patience:  # early stopping on the full validation loss
                vl, vp = val_loss()
                if vl < best * (1 - a.min_delta):
                    best, bad = vl, 0
                    torch.save(model.state_dict(), f"{run}/model_best.pt")
                else:
                    bad += 1
                print(f"[lr] step {step}: " + ", ".join(f"{x:.3e}" for x in sched.get_last_lr()), flush=True)
                print(f"[val] step {step}: loss {vl:.4f} (" + " ".join(f"{k} {v:.4f}" for k, v in vp.items()) + f"), best {best:.4f}, evals without a relative gain of {a.min_delta}: {bad} / {a.patience}", flush=True)
                with open(f"{HERE}/results/search_kfull_val.csv", "a") as fh:
                    fh.write(f"{a.name},{step},{vl:.6f}," + ",".join(f"{k}={v:.6f}" for k, v in vp.items()) + "\n")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "gen": gen.get_state(), "step": step, "es": (best, bad)}, f"{run}/ckpt.tmp")
            os.replace(f"{run}/ckpt.tmp", f"{run}/ckpt.pt")
            if a.patience and bad >= a.patience and not a.cos_from:
                print(f"[early stop] stopped at step {step}", flush=True)
                break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--cfm", choices=["sup", "nolabel"], required=True, help="with or without CausalFM's label regression (log Prot, logg, kmag_abs)")
    ap.add_argument("--cfm_w", type=int, default=192, help="every CausalFM width (a multiple of 16; 0 = the config's 304)")
    ap.add_argument("--cfm_lr", type=float, default=1e-4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gd", type=int, default=256)
    ap.add_argument("--gl", type=int, default=6)
    ap.add_argument("--gh", type=int, default=8)
    ap.add_argument("--short", type=int, default=-1, help="generator-only samples from short stars (80-184 d) added per step; -1 = batch x their share of the training stars")
    ap.add_argument("--zdrop", type=float, default=0.0, help="fraction of full-star samples whose z is replaced by the 'no z' vector")
    ap.add_argument("--n_train", type=int, default=0, help="train on a fixed subset of this many full train-side stars (nested; 0 = all)")
    ap.add_argument("--steps", type=int, default=400000)
    ap.add_argument("--eval_every", type=int, default=20000)
    ap.add_argument("--patience", type=int, default=0, help="early stopping: stop after this many evals in a row without a relative drop of --min_delta in the full validation loss (0 = off: one-cycle schedule over --steps)")
    ap.add_argument("--min_delta", type=float, default=0.001)
    ap.add_argument("--cos_from", type=int, default=0, help="with --patience: fixed budget instead of early stopping; constant learning rate up to this step, then cosine decay to zero at --steps (the best-validation-loss checkpoint is still kept)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_only", action="store_true", help="load runs/.../model_best.pt, score it once and exit (no training, no checkpoint written)")
    a = ap.parse_args()
    assert a.cfm_w % 16 == 0
    # the fixed part of search.Model's configuration: flow generator + jointly trained CausalFM, from scratch
    a.gen, a.enc, a.disc, a.zgrad, a.noctx, a.dz, a.cfm_init, a.enc_sup, a.data = "flow", "causalfm", "none", True, False, 128, "none", False, "real_full"
    train(a)


if __name__ == "__main__":
    main()
