"""Patched Transformer Neural Process (TNP-D style) forecaster for dense light curves.

Tokens: context patches (PATCH cadences each, values + time) and target patches (learned query + time). All tokens
attend only to valid context tokens, so each target is predicted from the context alone. Output: Gaussian mean and
std per target cadence. Each sample is normalized by its context mean and std.

Train + predict:  python npf.py --name base [--steps 30000 ...]
"""
import argparse
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from data import CTX_DAYS, DT, HORIZON, MAX_CTX, N_T, load, load_series
from evaluate import save_preds

HERE = os.path.dirname(os.path.abspath(__file__))


class TimeEmbed(nn.Module):
    def __init__(self, d, n_freq=48, p_min=0.05, p_max=1024.0):
        super().__init__()
        self.register_buffer("w", 2 * math.pi / torch.logspace(math.log10(p_min), math.log10(p_max), n_freq))
        self.lin = nn.Linear(2 * n_freq, d)

    def forward(self, t):  # t [..., n] in days
        a = t[..., None] * self.w
        return self.lin(torch.cat([a.sin(), a.cos()], -1))


def rope_angles(t, dim, p_min=0.05, p_max=1024.0):
    """Rotary angles for continuous times t [n] (days), periods log-spaced from p_min to p_max."""
    w = 2 * math.pi / torch.logspace(math.log10(p_min), math.log10(p_max), dim // 2, device=t.device)
    return t[:, None] * w


def rotate(x, ang):  # x [B, H, n, hd], ang [n, hd/2]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)


class Block(nn.Module):
    """Pre-norm transformer block; attention scores depend on time differences through continuous-time RoPE."""
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, ang, key_valid):
        B, N, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, N, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(rotate(q, ang), rotate(k, ang), v, attn_mask=key_valid[:, None, None])
        x = x + self.out(a.transpose(1, 2).reshape(B, N, d))
        return x + self.mlp(self.n2(x))


class TNP(nn.Module):
    def __init__(self, patch=16, d=256, layers=6, heads=8, sigma_floor=1e-3, pos="add", scale_floor=1e-4):
        super().__init__()
        self.patch, self.sigma_floor, self.pos, self.scale_floor = patch, sigma_floor, pos, scale_floor
        self.val = nn.Linear(patch, d)
        self.query = nn.Parameter(torch.randn(d) * 0.02)
        self.time = TimeEmbed(d)
        self.kind = nn.Embedding(2, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False) if pos == "add" else None
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)]) if pos == "rope" else None
        self.hd = d // heads
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 2 * patch)

    def forward(self, ctx, n_valid, horizon=HORIZON):
        """ctx [B, MAX_CTX] relative flux (left-padded), n_valid [B] valid context cadences -> mu, sigma [B, horizon]."""
        B, L = ctx.shape
        p = self.patch
        valid = torch.arange(L, device=ctx.device)[None] >= (L - n_valid)[:, None]
        tc = (torch.arange(L // p, device=ctx.device) - L // p + 0.5) * p * DT
        tt = (torch.arange(horizon // p, device=ctx.device) + 0.5) * p * DT
        return self.core(ctx.view(B, L // p, p), valid.view(B, L // p, p), tc, tt)

    def core(self, xc, vc, tc, tt):
        """xc, vc [B, n_ctx, patch] context flux and cadence validity; tc [n_ctx], tt [n_tgt] patch-centre times (days) -> mu, sigma [B, n_tgt * patch]."""
        B, nc, p = xc.shape
        n = vc.sum((1, 2), keepdim=True)
        m = (xc * vc).sum((1, 2), keepdim=True) / n
        s = (((xc - m) * vc) ** 2).sum((1, 2), keepdim=True).div(n).sqrt().clamp_min(self.scale_floor)  # spotless contexts are exactly flat
        x = (xc - m) / s * vc
        key_valid = torch.cat([vc.all(-1), torch.zeros(B, len(tt), dtype=torch.bool, device=xc.device)], 1)
        if self.pos == "add":
            hc = self.val(x) + self.time(tc) + self.kind.weight[0]
            ht = (self.query + self.time(tt) + self.kind.weight[1]).expand(B, -1, -1)
            h = self.enc(torch.cat([hc, ht], 1), src_key_padding_mask=~key_valid)
        else:
            h = torch.cat([self.val(x) + self.kind.weight[0], (self.query + self.kind.weight[1]).expand(B, len(tt), -1)], 1)
            ang = rope_angles(torch.cat([tc, tt]), self.hd)
            for blk in self.blocks:
                h = blk(h, ang, key_valid)
        out = self.head(self.norm(h[:, nc:])).view(B, -1, 2, p)
        mu = out[:, :, 0].reshape(B, -1)
        sd = F.softplus(out[:, :, 1].reshape(B, -1)) + self.sigma_floor
        m, s = m.view(B, 1), s.view(B, 1)
        return mu * s + m, sd * s, (m, s)


def nll_loss(y, mu, sd, norm, w):
    m, s = norm  # loss in context-normalized units so every star weighs the same
    z = (y - mu) / sd
    return (((0.5 * z ** 2 + torch.log(sd / s)) * w).sum()) / w.sum()


def sample_batch(flux, weight, B, min_ctx_days, gen):
    """Random star, origin and context length (log-uniform in whole patches, between min_ctx_days and 128 d). weight [star, time] zeroes filled target cadences."""
    n = flux.shape[0]
    star = torch.randint(0, n, (B,), device=flux.device, generator=gen)
    origin = torch.randint(MAX_CTX, N_T - HORIZON + 1, (B,), device=flux.device, generator=gen)
    idx = origin[:, None] + torch.arange(-MAX_CTX, HORIZON, device=flux.device)
    win = flux[star[:, None], idx]
    lo, hi = math.log(min_ctx_days / DT / 16), math.log(MAX_CTX / 16)
    n_valid = (torch.exp(torch.rand(B, device=flux.device, generator=gen) * (hi - lo) + lo).round() * 16).long()
    return win[:, :MAX_CTX], win[:, MAX_CTX:], n_valid, weight[star[:, None], idx[:, MAX_CTX:]]


@torch.no_grad()
def predict(model, flux, tasks, dev, bs=128):
    model.eval()
    mus, sds = [], []
    torch.cuda.synchronize()
    t0 = time.time()
    for c, cd in enumerate(CTX_DAYS):
        nv = int(cd / DT)
        mu_c, sd_c = [], []
        for i in range(0, len(tasks), bs):
            tk = tasks.iloc[i:i + bs]
            ctx = torch.tensor(np.stack([flux[r, o - MAX_CTX:o] for r, o in zip(tk.row, tk.origin)]), device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                mu, sd, _ = model(ctx, torch.full((len(tk),), nv, device=dev))
            mu_c.append(mu.float().cpu().numpy()); sd_c.append(sd.float().cpu().numpy())
        mus.append(np.concatenate(mu_c)); sds.append(np.concatenate(sd_c))
    torch.cuda.synchronize()
    sec = (time.time() - t0) / len(tasks)
    model.train()
    return np.stack(mus, 1), np.stack(sds, 1), sec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--patch", type=int, default=16)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--pos", choices=["add", "rope"], default="add")
    ap.add_argument("--sigma_floor", type=float, default=1e-3)
    ap.add_argument("--scale_floor", type=float, default=1e-4, help="min context std (relative flux) for normalization")
    ap.add_argument("--min_ctx_days", type=float, default=16)
    ap.add_argument("--n_train", type=int, default=0, help="limit training stars (0 = all)")
    ap.add_argument("--splits", default="val")
    ap.add_argument("--series", choices=["clean", "sys", "noise", "mimic"], default="clean", help="flux for context and target")
    ap.add_argument("--mimic_stars", action="store_true", help="train on the stars with a mimic even on the clean series")
    ap.add_argument("--from_run", help="skip training and predict with this run's weights")
    ap.add_argument("--ckpt_every", type=int, default=10000, help="save a resumable checkpoint every this many steps")
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(0)
    flux, meta, tasks = load()
    tr = np.flatnonzero(meta.split == "train")
    if a.n_train:
        tr = tr[:a.n_train]
    series, gaps = load_series(a.series)
    if a.series != "clean" or a.mimic_stars:
        tr = tr[meta.has_mimic.to_numpy()[tr]]
    tr = np.sort(tr)
    if not a.from_run:
        flux_tr = torch.tensor(np.asarray(series[tr]), device=dev)
        weight = torch.ones_like(flux_tr, dtype=torch.bool) if gaps is None else torch.tensor(~np.asarray(gaps[tr]), device=dev)
    model = TNP(a.patch, a.d, a.layers, a.heads, a.sigma_floor, a.pos, a.scale_floor).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    gen = torch.Generator(device=dev).manual_seed(0)
    run = f"{HERE}/runs/{a.name}"
    os.makedirs(run, exist_ok=True)
    json.dump({**vars(a), "n_params": n_par, "n_train_stars": len(tr)}, open(f"{run}/config.json", "w"), indent=1)
    log = open(f"{run}/train.log", "a")
    t0, run_loss = time.time(), 0.0
    if a.from_run:
        model.load_state_dict(torch.load(f"{HERE}/runs/{a.from_run}/model.pt", map_location=dev))
    first = 1
    if os.path.exists(f"{run}/ckpt.pt") and not a.from_run:  # a rerun after an interruption continues from the last checkpoint
        ck = torch.load(f"{run}/ckpt.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        gen.set_state(ck["gen"].cpu())
        first = ck["step"] + 1
        print(f"resumed from step {ck['step']}", flush=True)
    for step in range(first, 0 if a.from_run else a.steps + 1):
        ctx, y, nv, w = sample_batch(flux_tr, weight, a.batch, a.min_ctx_days, gen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mu, sd, norm = model(ctx, nv)
        loss = nll_loss(y, mu.float(), sd.float(), norm, w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        run_loss += loss.item() if step % 50 == 0 else 0
        if step % 1000 == 0:
            msg = f"step {step} loss {run_loss / 20:.4f} {time.time() - t0:.0f}s"
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
            run_loss = 0.0
        if step % a.ckpt_every == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "gen": gen.get_state(), "step": step}, f"{run}/ckpt.tmp")
            os.replace(f"{run}/ckpt.tmp", f"{run}/ckpt.pt")
    if not a.from_run:
        torch.save(model.state_dict(), f"{run}/model.pt")
    for split in a.splits.split(","):
        tk = tasks[tasks.split == split].reset_index(drop=True)
        mu, sd, sec = predict(model, series, tk, dev)
        save_preds(f"np_{a.name}", split, mu, sd, sec)
        print(f"{split}: {len(tk)} tasks, {sec:.3g} gpu-s/task", flush=True)


if __name__ == "__main__":
    main()
