"""search.py's flow + encoder model on TESS. Data: data_tess/ (cluster/tess_build.py): stars
with >= 2 sectors, one sector = 1000 cadences at 30 min (20.8 d). The model sees relative flux (flux / median - 1, as on
Kepler): data_tess/flux.npy is the unit-std curve and data_tess/rel_stats.npy holds each
sector's mean and std of the cache's flux / median - 1 channel, so relative flux = flux * std + mean.

One sample = one train-side star and three of its sectors:
  G   the generator's sector: context (2-12 d, log-uniform, whole 8-h patches) + the next 7 d, origin anywhere in the
      sector (so the forecast may cross the orbit gap);
  A1  a DIFFERENT sector; the encoder maps it to z, the generator is conditioned on z(A1). z can only help with what
      persists from one sector to another, which is the star and not the sector's systematics;
  A2  a sector different from A1 (it may be G); NT-Xent between z(A1) and z(A2).
--zdrop: for that fraction of the samples the generator gets a learned "no z" vector instead of z(A1).
--single N: N extra generator samples per step from single-sector stars (they have no A1: always the "no z" vector,
and they are in neither the contrastive nor the label loss).
The model classes are search.py's, unchanged (Gen, the FAME-style encoder, the NT-Xent projector, --enc_sup's head).

Every --eval_every steps: up to 8000 fixed stars of the val half (never the other half, never test), per star up to 4
sectors; readouts z (encoder, mean over the sectors), gen (generator context state, mean over two 12-d contexts per
sector, conditioned on z of the star's next sector), gen+z; 5-fold ridge R2 inside these stars for log P, Teff, logg,
[M/H], absolute Tmag -> results/search_tess.csv. Each readout also carries the star's mean relative flux and mean log
std over its sectors (as search.py's +amp). Spectra as on Kepler: CCA vs the LAMOST / APOGEE SpectralViT embeddings of
the TESS stars, fitted on 10,000 train-side stars per spectrograph and scored on the eval stars.

python search_tess.py --name t100k_fl_z --n_train 100000 --steps 100000 --eval_every 20000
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

import search
from util.paths import FAME_DATA
from search import P, Model, encode, gen_loss, nt_xent, quick_eval

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{HERE}/data_tess"
L = 1000                      # cadences per sector
HOR = 21 * P                  # 7 d forecast
C_MIN, C_MAX = 6, 36          # context patches: 2 d - 12 d
EVAL_SEC = 4
MAX_STD, MAX_MEAN = 1.0, 0.5  # limits on a sector's std and |mean| of flux / median - 1 (see ok_multi)
SINGLE_EVAL = 20000           # single-sector val stars scored (more than the 8000 multi-sector ones: fewer have an APOGEE spectrum)
CTX_STD = 0.3                 # minimum context std, in units of the sector's std, for a sample to count in the forecast loss
LABELS = ["logP", "Teff", "logg", "FeH", "Tmag_abs"]
SUP = ["logP", "logg", "Tmag_abs"]  # TESS CausalFM's targets
SPEC_DIR = f"{OUT}/spectra_hf/neural_processes/data_real/tess"  # spectra embeddings and single-sector extras of the TESS stars
SPEC = {"lamost_vit": "spec_lamost_vit_tess.npz", "apogee_vit": "spec_apogee_vit_tess.npz"}


# --enc causalfm: the TESS CausalFM model (leak-free config, same classes) at reduced width as the encoder, trained from
# scratch jointly with the generator on its own triplet objective, as search.py's --enc causalfm on Kepler
CFM_CFG = f"{os.path.dirname(HERE)}/configs/encoders/tess_leakfree_data_sup.yaml"
CACHE = os.environ.get("TESS_TRANSFORM_CACHE", f"{FAME_DATA}/tess_transform_cache")
SINGLE_SRC = f"{SPEC_DIR}/cache_extras/single"


def build_causalfm(a):
    """LatentCausalV2HeavyNoAttn of the leak-free TESS config with every width (CNN, AstroConformer, Conformer mixer,
    regressor) set to --cfm_w instead of 512; depths, heads, losses and loss weights unchanged."""
    import yaml
    from nn.causal_models import LatentCausalV2HeavyNoAttn
    cfg = yaml.safe_load(os.path.expandvars(open(CFM_CFG).read()))
    assert cfg["Data"]["model_name"] == "LatentCausalV2HeavyNoAttn" and int(cfg["Data"]["seq_len"]) == L and cfg["Loss"]["objective"] == "simclr"
    assert cfg["Data"]["prediction_labels"] == ["Prot", "logg", "Tmag_abs"] and int(cfg["Data"]["num_cls"]) == 100
    w = a.cfm_w
    cfg["CNNEncoder"]["encoder_dims"], cfg["CNNEncoder"]["output_dim"] = [max(8, w // 8), w // 4, w // 2, w], w
    cfg["AstroConformer"]["encoder_dim"] = cfg["AstroConformer"]["output_dim"] = cfg["Conformer"]["encoder_dim"] = w
    cfg["DoubleInputRegressor"]["projector_dim"] = cfg["DoubleInputRegressor"]["feature_dim"] = w
    return LatentCausalV2HeavyNoAttn(cfg), float(cfg["Loss"].get("lambda_reg", 1.0))


def cfm_z(model, x4):
    from nn.causal_models import LatentCausalV2Heavy
    return LatentCausalV2Heavy._pool(model.cfm.physics_encoder(model.cfm.stem(x4))).float()


def four_channels(x):
    """Raw-scale flux [L] -> CausalFM's 4 channels [4, L] (as in the TESS transform cache)."""
    from transforms.transforms import ACF, FFT, Compose, Normalize
    tf = Compose([ACF(max_lag_day=None, max_len=L, normalize=False), FFT(seq_len=L, normalize=False), Normalize(["std", "median_centered"])])
    y, _, info = tf(x.astype(np.float32), mask=None, info={"time": np.arange(L) / 48})
    y = np.asarray(y, np.float32)
    ch = [y if y.ndim == 2 else y[None]] + [np.nan_to_num(np.asarray(info[k], np.float32)).reshape(1, -1) for k in ("acf", "fft") if k in info]
    return np.concatenate([np.pad(c, ((0, 0), (0, max(0, L - c.shape[1]))))[:, :L] for c in ch], 0)


def read_cache_rows(crow, blk=4096):
    """Rows of the cache's data.npy as float16 [n, 4, L]: one sequential pass in 64 MB blocks, skipping blocks without a
    wanted row (scattered-row reads, memmap or pread, are far slower than sequential block reads)."""
    D = np.load(f"{CACHE}/data.npy", mmap_mode="r")
    assert D.dtype == np.float32 and D.shape[1:] == (4, L)
    off, nb = D.offset, 4 * L * 4
    X = np.empty((len(crow), 4, L), np.float16)
    fd = os.open(f"{CACHE}/data.npy", os.O_RDONLY)
    o = np.argsort(crow)
    b = crow[o] // blk
    cut = np.flatnonzero(np.diff(b)) + 1
    t0 = time.time()
    for n, ix in enumerate(np.split(o, cut)):
        b0 = int(crow[ix[0]]) // blk
        buf = np.frombuffer(os.pread(fd, nb * blk, off + b0 * blk * nb), np.float32).reshape(-1, 4, L)
        X[ix] = buf[crow[ix] - b0 * blk]
        if n % 200 == 0:
            print(f"[cfm4] block {n} / {len(cut) + 1} ({time.time() - t0:.0f}s)", flush=True)
    os.close(fd)
    print(f"[cfm4] {len(crow)} cache rows read ({time.time() - t0:.0f}s)", flush=True)
    return X


def cache4(crow, tag):
    """The transform cache's 4 channels of the given cache rows, float16 [n, 4, L] in the given order; kept in
    data_tess/cfm4_<tag>.npy (with the cache rows, checked on reuse)."""
    f = f"{OUT}/cfm4_{tag}"
    if os.path.exists(f + ".npy") and np.array_equal(np.load(f + "_rows.npy"), crow):
        return np.load(f + ".npy")
    X = read_cache_rows(crow)
    assert np.isfinite(X).all()
    tmp = f"{f}.{os.getpid()}.tmp.npy"
    np.save(f + "_rows.npy", crow); np.save(tmp, X); os.replace(tmp, f + ".npy")
    return X


def single_eval4(es):
    """4 channels of the single-sector eval stars, rebuilt from channel 0 and the pre-normalization mean / std; kept in data_tess/cfm4_single_eval.npy."""
    f, ids = f"{OUT}/cfm4_single_eval", es["single"]["ids"]
    if os.path.exists(f + ".npy") and np.array_equal(np.load(f + "_tic.npy"), ids):
        return np.load(f + ".npy")
    ix = pd.read_parquet(f"{SINGLE_SRC}/index.parquet", columns=["row", "TIC"]).drop_duplicates("TIC").set_index("TIC").row
    stt = pd.read_parquet(f"{SINGLE_SRC}/stats.parquet").set_index("row")
    ch0 = np.load(f"{SINGLE_SRC}/data_ch0.npy", mmap_mode="r")
    ar = ix.loc[ids].to_numpy()
    mean, std = stt["mean"].loc[ar].to_numpy(np.float64), stt["std"].loc[ar].to_numpy(np.float64)
    t0 = time.time()
    X = np.stack([four_channels(np.asarray(ch0[r], np.float64) * sd + mu) for r, mu, sd in zip(ar, mean, std)])  # float32: a few stars exceed float16 in the ACF / FFT channels
    assert np.isfinite(X).all()
    print("[cfm4] single-sector eval set, largest |value| per channel: " + str(np.abs(X).max((0, 2)).round(1).tolist()) + f"; stars above 1e3: {int((np.abs(X).max((1, 2)) > 1e3).sum())}", flush=True)
    print(f"[cfm4] 4 channels rebuilt for {len(X)} single-sector eval stars ({time.time() - t0:.0f}s)", flush=True)
    tmp = f"{f}.{os.getpid()}.tmp.npy"
    np.save(f + "_tic.npy", ids); np.save(tmp, X); os.replace(tmp, f + ".npy")
    return X


def ok_multi(meta):
    """Stars whose sectors all have a sane relative flux. A sector with std > MAX_STD or |mean| > MAX_MEAN of flux / median - 1
    has a median near zero (0.05 % of sectors; std up to 2e3, mean down to -1, where flux / median is 0 / 0 for the
    encoder, which gives NaN)."""
    S = np.load(f"{OUT}/rel_stats.npy")
    bad = (S[:, 1] > MAX_STD) | (np.abs(S[:, 0]) > MAX_MEAN)
    return np.bincount(np.repeat(np.arange(len(meta)), meta.n_sec.to_numpy())[bad], minlength=len(meta)) == 0


def ok_single():
    S = np.load(f"{OUT}/single_stats.npy")
    return (S[:, 1] <= MAX_STD) & (np.abs(S[:, 0]) <= MAX_MEAN)


class TessModel(Model):
    def __init__(self, a):
        search.build_causalfm = build_causalfm  # Model's --enc causalfm then builds the TESS model
        super().__init__(a)
        self.znull = nn.Parameter(torch.zeros(self.cfm.output_dim if self.cfm is not None else a.dz))

    def loss(self, ctx, y, w, a1, a2, drop, ylab=None, single=None, cf=None):
        a, parts, total = self.a, {}, 0.0
        if cf is not None:  # CausalFM's own training loss, as in CausalFM training: model loss + sector head (+ label regression)
            xa, xp, xn, sec = cf
            out = self.cfm(xa, xp, xn)
            c = out["loss"] + F.cross_entropy(out["pred_instrument"].float(), sec)
            parts["cfm_ssl"], parts["cfm_rec"] = (out["physics_loss"] + out["instrument_loss"]).item(), out["reconstruction_loss"].item()
            if ylab is not None:
                ok = torch.isfinite(ylab)
                reg = ((out["pred_physics"].float() - torch.where(ok, ylab, torch.zeros_like(ylab))) ** 2 * ok).sum() / ok.sum().clamp(min=1)
                c, parts["reg"] = c + self.lam_reg * reg, reg.item()
            total, z1 = total + c, out["z1"].float()
        else:  # --enc_in cache4: a1, a2 are already the cache's 4 channels (CausalFM's inputs) instead of relative flux
            enc = (lambda x: self.enc(x)[0]) if a.enc_in == "cache4" else (lambda x: encode(self.enc, x))
            z1 = enc(a1)
        if ylab is not None and cf is None:
            ok = torch.isfinite(ylab)
            reg = ((self.reg_head(z1).float() - torch.where(ok, ylab, torch.zeros_like(ylab))) ** 2 * ok).sum() / ok.sum().clamp(min=1)
            parts["reg"], total = reg.item(), total + reg
        if a.disc == "ntxent":
            d = nt_xent(self.dproj(z1), self.dproj(enc(a2)))
            parts["disc"], total = d.item(), total + a.lam_disc * d
        zc = z1 if a.zgrad else z1.detach()
        zc = torch.where(drop[:, None], self.znull.to(zc.dtype)[None].expand_as(zc), zc)
        if single is not None:  # single-sector stars: generator only, always the "no z" vector
            ctx, y, w = torch.cat([ctx, single[0]]), torch.cat([y, single[1]]), torch.cat([w, single[2]])
            zc = torch.cat([zc, self.znull.to(zc.dtype)[None].expand(len(single[0]), -1)])
        xc = ctx.view(len(ctx), -1, P)
        m = xc.mean((1, 2), keepdim=True)
        s = xc.std((1, 2), unbiased=False, keepdim=True).clamp_min(1e-4)
        x1 = (y.view(len(y), -1, P) - m) / s
        x0, tau = torch.randn_like(x1), torch.rand(len(x1), device=x1.device)
        xt = (1 - tau[:, None, None]) * x0 + tau[:, None, None] * x1
        out, norm, _ = self.gen(xc, zc, xt, tau)
        g = gen_loss(self.gen, out, y, w, norm, "flow", x0)
        parts["gen"], total = g.item(), total + g
        return total, parts


def rel(flux, stats, rows):
    """Relative flux of sector rows [...]: unit-std curve * std + mean."""
    return flux[rows].float() * stats[rows, 1, None] + stats[rows, 0, None]


def sample(flux, stats, first, nsec, stars, B, gen):
    """stars: train-side star indices (on flux's device). Returns ctx [B, nc], y [B, HOR], w [B, HOR], A1, A2 [B, L], star."""
    dev = flux.device
    st = stars[torch.randint(0, len(stars), (B,), device=dev, generator=gen)]
    ns = nsec[st]
    r = lambda: torch.rand(B, device=dev, generator=gen)
    g = (r() * ns).long().clamp(max=ns - 1)
    s1 = (g + 1 + (r() * (ns - 1)).long().clamp(max=ns - 2)) % ns
    s2 = (s1 + 1 + (r() * (ns - 1)).long().clamp(max=ns - 2)) % ns
    lo, hi = math.log(C_MIN), math.log(C_MAX)
    nc = int(torch.exp(torch.rand((), device=dev, generator=gen) * (hi - lo) + lo).round()) * P  # one length per batch
    origin = nc + (r() * (L - HOR - nc + 1)).long().clamp(max=L - HOR - nc)
    rg = first[st] + g
    win = flux[rg[:, None], origin[:, None] + torch.arange(-nc, HOR, device=dev)].float()
    # cadences the cache padded or replaced are runs of one repeated value: no weight in the loss
    yy = win[:, nc - 1:]
    same = yy[:, 1:] == yy[:, :-1]
    w = ~(same | torch.cat([same[:, 1:], same[:, -1:]], 1))
    # a context that is mostly filled-in cadences or nearly flat (std < CTX_STD of the sector's) makes the context-normalized
    # target enormous (measured on 20,000 sectors: mean square 7.7e5 at 2-d contexts, 2.9 after this cut, which keeps 94-99.7 %)
    c = win[:, :nc]
    cs = c[:, 1:] == c[:, :-1]
    w = w & ((cs.float().mean(1) < 0.5) & (c.std(1) >= CTX_STD))[:, None]
    win = win * stats[rg, 1, None] + stats[rg, 0, None]
    return win[:, :nc], win[:, nc:], w, rel(flux, stats, first[st] + s1), rel(flux, stats, first[st] + s2), st, nc, first[st] + s1, first[st] + s2


def sample_single(flux, stats, mask, B, nc, gen):
    """B generator samples (context nc, as the batch's) from single-sector train stars; mask True = not a measured cadence."""
    dev = flux.device
    rg = torch.randint(0, len(flux), (B,), device=dev, generator=gen)
    origin = nc + (torch.rand(B, device=dev, generator=gen) * (L - HOR - nc + 1)).long().clamp(max=L - HOR - nc)
    idx = origin[:, None] + torch.arange(-nc, HOR, device=dev)
    win, bad = flux[rg[:, None], idx].float(), mask[rg[:, None], idx]
    w = ~bad[:, nc:] & ((bad[:, :nc].float().mean(1) < 0.5) & (win[:, :nc].std(1) >= CTX_STD))[:, None]
    win = win * stats[rg, 1, None] + stats[rg, 0, None]
    return win[:, :nc], win[:, nc:], w


def eval_set():
    meta = pd.read_csv(f"{OUT}/meta.csv")
    okm = ok_multi(meta)
    pool = np.flatnonzero((meta.side == "val").to_numpy() & okm)
    rows = np.sort(np.random.default_rng(0).choice(pool, min(8000, len(pool)), replace=False))
    lab = pd.read_parquet(f"{OUT}/labels.parquet")
    assert (lab.TIC.to_numpy() == meta.TIC.to_numpy()).all()
    assert set(meta.side.to_numpy()[rows]) == {"val"}
    full = lab.iloc[rows].reset_index(drop=True)
    attr = full[LABELS].assign(Tmag=meta.Tmag.to_numpy()[rows])
    # as search.py: the CCA is fitted on train-side stars (a fixed sample per spectrograph) and scored
    # on every eval star with the spectrum; no eval star enters the fit
    tic, tr = meta.TIC.to_numpy(), np.flatnonzero((meta.side == "train").to_numpy() & okm)
    pick, raw = [], {}
    for k, f in SPEC.items():
        d = np.load(f"{SPEC_DIR}/{f}")
        raw[k] = (pd.Series(np.arange(len(d["TIC"])), index=d["TIC"]), d["feats"])
        has = tr[np.isin(tic[tr], d["TIC"])]
        pick.append(np.random.default_rng(2).choice(has, min(search.CCA_FIT, len(has)), replace=False))
    frows = np.unique(np.concatenate(pick))

    def spec_of(k, of):
        pos = raw[k][0].reindex(of)
        S = np.full((len(of), raw[k][1].shape[1]), np.nan)
        S[pos.notna().to_numpy()] = raw[k][1][pos.dropna().astype(int).to_numpy()]
        return S
    specs = {k: spec_of(k, tic[rows]) for k in SPEC}
    fit_specs = {k: spec_of(k, tic[frows]) for k in SPEC}
    print("spectra: eval stars " + ", ".join(f"{k} {int(np.isfinite(v).all(1).sum())}" for k, v in specs.items())
          + "; CCA-fit train stars " + ", ".join(f"{k} {int(np.isfinite(v).all(1).sum())}" for k, v in fit_specs.items()), flush=True)
    es = {"rows": rows, "ids": tic[rows], "labels": full[LABELS], "attr": attr, "bright": "Tmag", "specs": specs,
          "fit_rows": frows, "fit_ids": tic[frows], "fit_specs": fit_specs, "out": f"{HERE}/results/search_tess.csv"}
    # second scoring set (rows tagged <run>@single): single-sector stars of the val half, one sector each and no z for
    # the generator; the CCA is fitted on the same train-side stars, embedded the same way (their first sector, no z)
    sm = pd.read_csv(f"{OUT}/single_meta.csv")
    sl = pd.read_parquet(f"{OUT}/single_val_labels.parquet").set_index("TIC")
    pool = np.flatnonzero((sm.side == "val").to_numpy() & ok_single())
    srows = np.sort(np.random.default_rng(0).choice(pool, min(SINGLE_EVAL, len(pool)), replace=False))
    stic = sm.TIC.to_numpy()[srows]
    assert not np.isin(stic, tic).any()
    sfull = sl.reindex(stic).reset_index(drop=True)
    es["single"] = dict(es, rows=srows, ids=stic, labels=sfull[LABELS], attr=sfull[LABELS].assign(Tmag=sm.Tmag.to_numpy()[srows]),
                        specs={k: spec_of(k, stic) for k in SPEC})
    print("single-sector eval stars: " + str(len(srows)) + "; with spectrum " + ", ".join(f"{k} {int(np.isfinite(v).all(1).sum())}" for k, v in es["single"]["specs"].items()), flush=True)
    return es


@torch.no_grad()
def model_feats(model, flux, stats, first, nsec, rows, bs=128, dev="cuda", X4=None):
    model.eval()
    gs, zs, amp = [], [], []
    ar = torch.arange(EVAL_SEC, device=flux.device)
    cs = [0, L - C_MAX * P]  # two 12-d contexts per sector
    for i in range(0, len(rows), bs):
        st = torch.as_tensor(rows[i:i + bs], device=flux.device)
        ns = nsec[st].clamp(max=EVAL_SEC)
        ok = (ar[None] < ns[:, None]).to(dev)  # [n, EVAL_SEC]
        sr = first[st][:, None] + torch.minimum(ar[None], ns[:, None] - 1)
        x = rel(flux, stats, sr).to(dev)  # [n, EVAL_SEC, L]
        n = len(x)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if model.cfm is not None:  # physics-branch embedding of each sector's 4 cache channels
                z = cfm_z(model, X4[sr.reshape(-1)].to(dev).float()).view(n, EVAL_SEC, -1)
            elif X4 is not None:
                z = model.enc(X4[sr.reshape(-1)].to(dev).float())[0].float().view(n, EVAL_SEC, -1)
            else:
                z = encode(model.enc, x.view(-1, L)).float().view(n, EVAL_SEC, -1)
            nxt = ((ar[None] + 1) % ns[:, None]).to(dev)  # the star's next sector (never the same one: every star has >= 2)
            zc = torch.gather(z, 1, nxt[:, :, None].expand_as(z)).reshape(n * EVAL_SEC, -1)
            g = 0
            for c in cs:
                xc = x[:, :, c:c + C_MAX * P].reshape(n * EVAL_SEC, C_MAX, P)
                g = g + model.gen(xc, zc, torch.zeros(len(xc), 1, P, device=dev), torch.zeros(len(xc), device=dev))[2].float() / len(cs)
        wgt = (ok / ok.sum(1, keepdim=True))[:, :, None]
        zs.append((z * wgt).sum(1).cpu().numpy())
        amp.append((torch.stack([stats[sr, 0], stats[sr, 1].clamp_min(1e-6).log()], 2).to(dev) * wgt).sum(1).cpu().numpy())
        gs.append((g.view(n, EVAL_SEC, -1) * wgt).sum(1).cpu().numpy())
    model.train()
    G, Z, A = np.concatenate(gs), np.concatenate(zs), np.concatenate(amp)
    return {"gen": np.hstack([G, A]), "z": np.hstack([Z, A]), "gen+z": np.hstack([G, Z, A])}


@torch.no_grad()
def feats_one(model, x, amp, bs=512, dev="cuda", x4=None):
    """Readouts from ONE sector per star and no z: x [n, L] relative flux (cpu), amp [n, 2]. z = encoder of the sector;
    gen = generator context state over the two 12-d contexts, conditioned on the learned "no z" vector."""
    model.eval()
    gs, zs = [], []
    for i in range(0, len(x), bs):
        xb = x[i:i + bs].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            zs.append((cfm_z(model, x4[i:i + bs].to(dev).float()) if model.cfm is not None else model.enc(x4[i:i + bs].to(dev).float())[0].float() if x4 is not None else encode(model.enc, xb).float()).cpu().numpy())
            zc = model.znull[None].expand(len(xb), -1)
            g = 0
            for c in (0, L - C_MAX * P):
                xc = xb[:, c:c + C_MAX * P].reshape(len(xb), C_MAX, P)
                g = g + model.gen(xc, zc, torch.zeros(len(xb), 1, P, device=dev), torch.zeros(len(xb), device=dev))[2].float() / 2
        gs.append(g.cpu().numpy())
    model.train()
    G, Z = np.concatenate(gs), np.concatenate(zs)
    return {"gen": np.hstack([G, amp]), "z": np.hstack([Z, amp]), "gen+z": np.hstack([G, Z, amp])}


def single_inputs(es, F, S, first_np):
    """(x, amp) of the single-sector eval stars and of the CCA-fit stars' first sector. F, S, first_np: the multi-sector
    flux, stats and first-row arrays before any subsetting."""
    r = es["single"]["rows"]
    sx = np.load(f"{OUT}/single_flux.npy", mmap_mode="r")
    ss = np.load(f"{OUT}/single_stats.npy")[r]
    fr = first_np[es["fit_rows"]]
    fs = S[fr]
    mk = lambda x, st: (torch.from_numpy(np.asarray(x, np.float32) * st[:, 1:2] + st[:, 0:1]), np.stack([st[:, 0], np.log(np.maximum(st[:, 1], 1e-6))], 1))
    return mk(sx[r], ss), mk(F[fr], fs)


def train(a):
    dev = "cuda"
    torch.manual_seed(a.seed)
    run = f"{HERE}/runs/search_tess/{a.name}"
    os.makedirs(run, exist_ok=True)
    meta = pd.read_csv(f"{OUT}/meta.csv")
    okm = ok_multi(meta)
    tr = np.flatnonzero((meta.side == "train").to_numpy() & okm)
    print(f"stars with a sector outside the relative-flux limits (dropped): train {int(((meta.side == 'train') & ~okm).sum())}, val {int(((meta.side == 'val') & ~okm).sum())}", flush=True)
    if a.n_train:  # nested fixed subsets of the train side, as search.py --n_train
        assert a.n_train <= len(tr), (a.n_train, len(tr))
        tr = np.sort(tr[np.random.default_rng(12345).permutation(len(tr))[:a.n_train]])
    es = eval_set()
    assert not np.isin(es["rows"], tr).any()
    va = np.flatnonzero((meta.side == "val").to_numpy() & okm)  # --patience: the validation loss is taken over every multi-sector star of the val half
    ddev = "cpu" if a.cpu_data else dev
    t0 = time.time()
    F = np.load(f"{OUT}/flux.npy")  # 7.9 GB read in one sequential pass (gathering a subset's rows from the memmap took 20 min for 2000 stars)
    S = np.load(f"{OUT}/rel_stats.npy")
    assert len(S) == len(F)
    first_np, nsec_np = meta["first"].to_numpy(), meta.n_sec.to_numpy()
    (sev_x, sev_amp), (sfit_x, sfit_amp) = single_inputs(es, F, S, first_np)
    if a.n_train:  # keep only the sectors of the training subset, the eval stars and the CCA-fit stars
        keep = np.unique(np.concatenate([tr, es["rows"], es["fit_rows"]] + ([va] if a.patience else [])))
        rows = np.concatenate([np.arange(first_np[k], first_np[k] + nsec_np[k]) for k in keep])
        new_first = np.zeros(len(meta), np.int64)
        new_first[keep] = np.concatenate([[0], np.cumsum(nsec_np[keep])[:-1]])
        flux, first_np, S = torch.from_numpy(np.ascontiguousarray(F[rows])).to(ddev), new_first, S[rows]
    else:
        flux = torch.from_numpy(np.ascontiguousarray(F)).to(ddev)
    stats = torch.from_numpy(S).to(ddev)
    first, nsec = torch.as_tensor(first_np, device=ddev), torch.as_tensor(nsec_np, device=ddev)
    stars = torch.as_tensor(tr, device=ddev)
    print(f"training stars: {len(tr)} (tess), sectors {int(nsec_np[tr].sum())}; eval stars {len(es['rows'])} (val half); "
          f"flux {tuple(flux.shape)} on {ddev} ({time.time() - t0:.0f}s)", flush=True)
    assert int(nsec_np[tr].min()) >= 2
    sflux = None
    if a.single:  # train-side single-sector stars (cluster/tess_build_single.py): extra generator-only samples
        sm = pd.read_csv(f"{OUT}/single_meta.csv")
        k = np.flatnonzero((sm.side == "train").to_numpy() & ok_single())
        assert not np.isin(sm.TIC.to_numpy()[k], meta.TIC.to_numpy()).any()
        sflux = torch.from_numpy(np.load(f"{OUT}/single_flux.npy")[k]).to(ddev)
        sstats = torch.from_numpy(np.load(f"{OUT}/single_stats.npy")[k]).to(ddev)
        smask = torch.from_numpy(np.unpackbits(np.load(f"{OUT}/single_mask.npy")[k], axis=1).astype(bool)).to(ddev)
        print(f"single-sector training stars: {len(k)}; {a.single} extra generator samples per step", flush=True)
    X4 = sev4 = sfit4 = look = vlook = None
    if a.enc == "causalfm" or a.enc_in == "cache4":
        assert a.enc == "fame" or (a.disc == "none" and not a.enc_sup and a.enc_in == "fame")
        crow = pd.read_parquet(f"{OUT}/sectors.parquet", columns=["cache_row", "sector"])
        sel = rows if a.n_train else np.arange(len(crow))
        X4n = cache4(crow.cache_row.to_numpy()[sel], f"n{a.n_train}" + ("v" if a.patience and a.n_train else ""))
        k = np.random.default_rng(0).choice(len(sel), 2000, replace=False)
        assert np.abs(X4n[k, 0].astype(np.float32) - flux[torch.as_tensor(k)].float().cpu().numpy()).max() < 1e-2, "cache channel 0 is not flux.npy"
        X4 = torch.from_numpy(X4n).to(ddev)
        sector = torch.as_tensor(crow.sector.to_numpy()[sel], device=ddev)
        assert 0 <= int(sector.min()) and int(sector.max()) < 100
        # negatives as dataset/tess_triplet.py: another training star's sector row with the anchor's sector number
        def lookup(of):  # sector rows of the given stars ordered by sector number, count and first position per sector
            q = torch.cat([torch.arange(first_np[s], first_np[s] + nsec_np[s]) for s in of]).to(ddev)
            q = q[torch.argsort(sector[q], stable=True)]
            c = torch.bincount(sector[q], minlength=100)
            return q, c, torch.cumsum(c, 0) - c
        look, vlook = lookup(tr), (lookup(va) if a.patience else None)
        cnt = look[1]
        sev4, sfit4 = torch.from_numpy(single_eval4(es)), X4[torch.as_tensor(first_np[es["fit_rows"]], device=ddev)].cpu()
        print(f"CausalFM inputs: {tuple(X4.shape)} on {ddev}; sectors with one training star only: {int((cnt == 1).sum())}", flush=True)
    Ylab = None
    if a.enc_sup or (a.enc == "causalfm" and a.cfm == "sup"):  # the label-free runs never read the training labels
        lab = pd.read_parquet(f"{OUT}/labels.parquet", columns=SUP).to_numpy(np.float32)
        mu, sd = np.nanmean(lab[tr], 0), np.nanstd(lab[tr], 0)
        Ylab = torch.full((len(meta), len(SUP)), torch.nan)
        Ylab[tr] = torch.tensor((lab[tr] - mu) / sd)
        if a.patience:  # validation-side labels, on the training stars' scale: only inside the validation loss
            Ylab[va] = torch.tensor((lab[va] - mu) / sd)
        print(f"encoder sup labels {SUP} (standardized on the training stars): finite per label {torch.isfinite(Ylab[tr]).sum(0).tolist()} of {len(tr)}", flush=True)
    model = TessModel(a).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    if not a.eval_only: json.dump({**vars(a), "n_params": n_par}, open(f"{run}/config.json", "w"), indent=1)
    if model.cfm is not None:  # CausalFM keeps its own learning rate (its config's max_lr is 1e-4), as search.py
        print(f"{a.name}: {n_par / 1e6:.2f} M params ({sum(p.numel() for p in model.cfm.parameters()) / 1e6:.2f} M CausalFM, of which "
              f"{sum(p.numel() for p in model.cfm.physics_encoder.parameters()) / 1e6:.2f} M physics branch; z dim {model.cfm.output_dim})", flush=True)
        own = [p for n_, p in model.named_parameters() if n_.startswith("cfm.")]
        rest = [p for n_, p in model.named_parameters() if not n_.startswith("cfm.")]
        opt = torch.optim.AdamW([{"params": rest}, {"params": own, "lr": a.cfm_lr}], lr=a.lr, weight_decay=0.01)
        mx = [a.lr, a.cfm_lr]
    else:
        print(f"{a.name}: {n_par / 1e6:.2f} M params ({sum(p.numel() for p in model.enc.parameters()) / 1e6:.2f} M encoder)", flush=True)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
        mx = a.lr
    # early stopping: 2000 warm-up steps, then a constant learning rate (a one-cycle decay would end the run by itself); --steps is the cap.
    # Only ONE scheduler is ever built on the optimizer: OneCycleLR leaves initial_lr = max / 25 in the groups, and a LambdaLR
    # built after it runs at 1 / 25 of the intended rate
    if a.patience:
        # --cos_from C (fixed budget): warm-up, constant up to step C, then a cosine decay to zero at --steps; no early stop
        cos = lambda k: 0.5 * (1 + math.cos(math.pi * min(1.0, max(0.0, (k - a.cos_from) / max(1, a.steps - a.cos_from))))) if a.cos_from else 1.0
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, (k + 1) / 2000) * cos(k))
    else:
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, mx, total_steps=a.steps, pct_start=0.05)
    print("learning rates after warm-up: " + ", ".join(f"{b:.1e}" for b in (sched.base_lrs if a.patience else ([mx] if isinstance(mx, float) else mx))), flush=True)
    gen = torch.Generator(device=ddev).manual_seed(a.seed)
    start, best, bad = 1, math.inf, 0
    if os.path.exists(f"{run}/ckpt.pt"):  # a preempted / requeued job continues from its last eval
        ck = torch.load(f"{run}/ckpt.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        gen.set_state(ck["gen"].cpu())
        start, (best, bad) = ck["step"] + 1, ck.get("es", (best, bad))
        print(f"resumed from step {ck['step']}", flush=True)
    def batch_loss(of, lk, g, with_single):
        *batch, st, nc, r1, r2 = sample(flux, stats, first, nsec, of, a.batch, g)
        ctx, y, w, a1, a2 = (t.to(dev, non_blocking=True) for t in batch)
        single = [t.to(dev, non_blocking=True) for t in sample_single(sflux, sstats, smask, a.single, nc, g)] if with_single and sflux is not None else None
        drop = torch.rand(a.batch, device=ddev, generator=g).to(dev) < a.zdrop
        cf = None
        if X4 is not None and model.cfm is None:
            a1, a2 = X4[r1].to(dev).float(), X4[r2].to(dev).float()
        if model.cfm is not None:  # anchor = the encoder's sector, positive = another sector of the star, negative = another star in the anchor's sector
            q, c, b = lk
            sc = sector[r1]
            j = (torch.rand(a.batch, device=ddev, generator=g) * c[sc]).long().clamp(max=c[sc] - 1)
            rn = q[b[sc] + j]
            rn = torch.where(rn == r1, q[b[sc] + (j + 1) % c[sc]], rn)
            cf = (X4[r1].to(dev).float(), X4[r2].to(dev).float(), X4[rn].to(dev).float(), sc.to(dev))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model.loss(ctx, y, w, a1, a2, drop, Ylab[st.cpu()].to(dev) if Ylab is not None else None, single, cf)

    @torch.no_grad()
    def val_loss(nb=300):
        """The full training loss (every term, same weights) on the val half's multi-sector stars: nb batches with a fixed
        seed, so every evaluation of every run at one batch size sees the same stars, sectors, windows and flow noise."""
        model.eval()
        cs, gs = torch.get_rng_state(), torch.cuda.get_rng_state_all()
        torch.manual_seed(4321)
        g = torch.Generator(device=ddev).manual_seed(4321)
        vstars, tot, pt = torch.as_tensor(va, device=ddev), 0.0, {}
        for _ in range(nb):
            l, parts = batch_loss(vstars, vlook, g, False)
            tot += l.item() / nb
            for k, v in parts.items():
                pt[k] = pt.get(k, 0) + v / nb
        torch.set_rng_state(cs); torch.cuda.set_rng_state_all(gs)
        model.train()
        return tot, pt

    if a.eval_only:  # score the best-validation-loss checkpoint once (with NP_DUMP_PRED: dump the probe's predictions)
        model.load_state_dict(torch.load(f"{run}/model_best.pt", map_location=dev)); model.eval()
        print(f"[eval_only] {run}/model_best.pt", flush=True)
        quick_eval(model_feats(model, flux, stats, first, nsec, es["rows"], X4=X4), es, a.name, 0,
                   fit=model_feats(model, flux, stats, first, nsec, es["fit_rows"], X4=X4))
        quick_eval(feats_one(model, sev_x, sev_amp, x4=sev4), es["single"], a.name + "@single", 0, fit=feats_one(model, sfit_x, sfit_amp, x4=sfit4))
        return
    t0, acc = time.time(), {}
    for step in range(start, a.steps + 1):
        loss, parts = batch_loss(stars, look if X4 is not None else None, gen, True)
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
            quick_eval(model_feats(model, flux, stats, first, nsec, es["rows"], X4=X4), es, a.name, step,
                       fit=model_feats(model, flux, stats, first, nsec, es["fit_rows"], X4=X4))
            quick_eval(feats_one(model, sev_x, sev_amp, x4=sev4), es["single"], a.name + "@single", step, fit=feats_one(model, sfit_x, sfit_amp, x4=sfit4))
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
                with open(f"{HERE}/results/search_tess_val.csv", "a") as fh:
                    fh.write(f"{a.name},{step},{vl:.6f}," + ",".join(f"{k}={v:.6f}" for k, v in vp.items()) + "\n")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "gen": gen.get_state(), "step": step, "es": (best, bad)}, f"{run}/ckpt.tmp")
            os.replace(f"{run}/ckpt.tmp", f"{run}/ckpt.pt")
            if a.patience and bad >= a.patience and not a.cos_from:
                print(f"[early stop] stopped at step {step}", flush=True)
                break


@torch.no_grad()
def score_causal(tag, cfg_path, ckpt, dev="cuda"):
    """The leak-free TESS CausalFM checkpoint on the same eval stars, sectors (up to EVAL_SEC per star, embeddings
    averaged), probes and spectra CCA as the flow + encoder runs: readouts z_phys, z_inst, z_both (+ the same amplitude
    features). Its inputs are the transform cache's 4 channels, as in its training."""
    import yaml
    from nn.causal_models import LatentCausalV2Heavy, LatentCausalV2HeavyNoAttn
    cache = os.environ.get("TESS_TRANSFORM_CACHE", f"{FAME_DATA}/tess_transform_cache")
    cfg = yaml.safe_load(open(cfg_path))
    assert cfg["Data"]["model_name"] == "LatentCausalV2HeavyNoAttn" and int(cfg["Data"]["seq_len"]) == L
    model = LatentCausalV2HeavyNoAttn(cfg).to(dev).eval()
    st = torch.load(ckpt, map_location="cpu", weights_only=False)
    if isinstance(st, dict):
        print(f"[ckpt] {ckpt}: " + ", ".join(f"{k}={st[k]}" for k in ("epoch", "best_loss", "best_val_loss", "val_loss") if k in st), flush=True)
    st = st["model_state_dict"] if isinstance(st, dict) and "model_state_dict" in st else st
    missing, unexpected = model.load_state_dict({k.removeprefix("module."): v for k, v in st.items()}, strict=False)
    assert not missing, missing[:5]
    meta = pd.read_csv(f"{OUT}/meta.csv")
    first, nsec = meta["first"].to_numpy(), meta.n_sec.to_numpy()
    crow = pd.read_parquet(f"{OUT}/sectors.parquet", columns=["cache_row"]).cache_row.to_numpy()
    S = np.load(f"{OUT}/rel_stats.npy")
    D = np.load(f"{cache}/data.npy", mmap_mode="r")
    es = eval_set()

    def feats(rows):
        ns = np.minimum(nsec[rows], EVAL_SEC)
        sr = np.concatenate([first[r] + np.arange(n) for r, n in zip(rows, ns)])  # rows of flux.npy / rel_stats.npy
        own = np.repeat(np.arange(len(rows)), ns)
        o = np.argsort(crow[sr])
        zp, zi = np.empty((len(sr), model.output_dim), np.float32), np.empty((len(sr), model.output_dim), np.float32)
        for i in range(0, len(o), 256):
            k = o[i:i + 256]
            h = model.stem(torch.from_numpy(np.ascontiguousarray(D[crow[sr[k]]])).to(dev).float())
            zp[k] = LatentCausalV2Heavy._pool(model.physics_encoder(h)).float().cpu().numpy()
            zi[k] = LatentCausalV2Heavy._pool(model.instrument_encoder(h)).float().cpu().numpy()
        avg = lambda z: np.stack([np.bincount(own, z[:, j], len(rows)) for j in range(z.shape[1])], 1) / ns[:, None]
        amp = avg(np.stack([S[sr, 0], np.log(np.maximum(S[sr, 1], 1e-6))], 1))
        P_, I_ = avg(zp), avg(zi)
        return {"z_phys": np.hstack([P_, amp]), "z_inst": np.hstack([I_, amp]), "z_both": np.hstack([P_, I_, amp])}
    t0 = time.time()
    f_eval = feats(es["rows"])
    print(f"{tag}: {len(es['rows'])} eval stars embedded ({time.time() - t0:.0f}s)", flush=True)
    quick_eval(f_eval, es, tag, 0, fit=feats(es["fit_rows"]))

    # the single-sector scoring set: only channel 0 is stored for these stars; the 4 channels are rebuilt from it and the
    # pre-normalization mean / std (the Compose of scripts/precompute_tess_transforms.py)
    from transforms.transforms import ACF, FFT, Compose, Normalize
    tf = Compose([ACF(max_lag_day=None, max_len=L, normalize=False), FFT(seq_len=L, normalize=False), Normalize(["std", "median_centered"])])

    def four(x):  # raw-scale flux [L] -> [4, L], as TessTripletDataset._concat_channels
        y, _, info = tf(x.astype(np.float32), mask=None, info={"time": np.arange(L) / 48})
        y = np.asarray(y, np.float32)
        ch = [y if y.ndim == 2 else y[None]] + [np.nan_to_num(np.asarray(info[k], np.float32)).reshape(1, -1) for k in ("acf", "fft") if k in info]
        ch = [np.pad(c, ((0, 0), (0, max(0, L - c.shape[1]))))[:, :L] for c in ch]
        return np.concatenate(ch, 0)
    # check of the rebuild: 50 multi-sector cache rows from flux / median = 1 + relative flux (the true scale of
    # these rows is not stored; channels 0 and 1 do not depend on it)
    F = np.load(f"{OUT}/flux.npy", mmap_mode="r")
    k = np.sort(first[es["rows"][:50]])
    reb = np.stack([four(1 + np.asarray(F[r], np.float64) * S[r, 1] + S[r, 0]) for r in k])
    ref = np.asarray(D[crow[k]], np.float32)
    err = np.abs(reb - ref).reshape(50, 4, -1).max(2).max(0) / np.maximum(1, np.abs(ref).reshape(50, 4, -1).max(2).max(0))  # relative to the channel's largest value (flux.npy is float16)
    print(f"[rebuild check] 50 cache rows, max error per channel, relative to its largest value (flux, flux/median-1, ACF, FFT): {np.round(err, 4).tolist()}", flush=True)
    if not (reb.shape == ref.shape and (err < 0.02).all()):
        return print("[rebuild check] FAILED: the single-sector set is not scored for CausalFM", flush=True)
    src = f"{OUT}/spectra_hf/neural_processes/data_real/tess/cache_extras/single"
    ix = pd.read_parquet(f"{src}/index.parquet", columns=["row", "TIC"]).drop_duplicates("TIC").set_index("TIC").row
    stt = pd.read_parquet(f"{src}/stats.parquet").set_index("row")
    ch0 = np.load(f"{src}/data_ch0.npy", mmap_mode="r")
    sr = es["single"]["rows"]
    ar = ix.loc[es["single"]["ids"]].to_numpy()
    mean, std = stt["mean"].loc[ar].to_numpy(np.float64), stt["std"].loc[ar].to_numpy(np.float64)
    t0 = time.time()
    X = np.stack([four(np.asarray(ch0[r], np.float64) * sd + mu) for r, mu, sd in zip(ar, mean, std)])
    print(f"{tag}@single: 4 channels rebuilt for {len(X)} single-sector eval stars ({time.time() - t0:.0f}s)", flush=True)

    def enc4(x):
        zp, zi = [], []
        for i in range(0, len(x), 256):
            h = model.stem(torch.from_numpy(np.ascontiguousarray(x[i:i + 256])).to(dev).float())
            zp.append(LatentCausalV2Heavy._pool(model.physics_encoder(h)).float().cpu().numpy())
            zi.append(LatentCausalV2Heavy._pool(model.instrument_encoder(h)).float().cpu().numpy())
        return np.concatenate(zp), np.concatenate(zi)
    pack = lambda zp, zi, amp: {"z_phys": np.hstack([zp, amp]), "z_inst": np.hstack([zi, amp]), "z_both": np.hstack([zp, zi, amp])}
    ss = np.load(f"{OUT}/single_stats.npy")[sr]
    fr = first[es["fit_rows"]]  # the CCA-fit stars' first sector, from the cache
    o = np.argsort(crow[fr])
    Xf = np.empty((len(fr), 4, L), np.float32)
    Xf[o] = D[crow[fr[o]]]
    amp_of = lambda st: np.stack([st[:, 0], np.log(np.maximum(st[:, 1], 1e-6))], 1)
    quick_eval(pack(*enc4(X), amp_of(ss)), es["single"], tag + "@single", 0, fit=pack(*enc4(Xf), amp_of(S[fr])))


def main():
    import sys
    if sys.argv[1:2] == ["causal"]:  # python search_tess.py causal <tag> <config.yaml> <checkpoint.pth>
        return score_causal(*sys.argv[2:5])
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--disc", choices=["none", "ntxent"], default="ntxent")
    ap.add_argument("--enc", choices=["fame", "causalfm"], default="fame", help="causalfm: the TESS CausalFM model at width --cfm_w is the encoder (z = its physics branch), trained jointly on its own objective; use --disc none")
    ap.add_argument("--enc_in", choices=["fame", "cache4"], default="fame", help="--enc fame: its inputs are FAME's channels computed from relative flux, or the transform cache's 4 channels exactly as CausalFM reads them")
    ap.add_argument("--cfm", choices=["sup", "nolabel"], default="nolabel", help="--enc causalfm: with or without its label regression (log Prot, logg, Tmag_abs)")
    ap.add_argument("--cfm_w", type=int, default=48, help="--enc causalfm: width of every CausalFM block (512 in the leak-free model)")
    ap.add_argument("--cfm_lr", type=float, default=1e-4)
    ap.add_argument("--no_zgrad", dest="zgrad", action="store_false", help="the generative loss does not train the encoder")
    ap.add_argument("--zdrop", type=float, default=0.15, help="fraction of samples whose generator gets the learned 'no z' vector")
    ap.add_argument("--single", type=int, default=0, help="extra generator-only samples per step from single-sector train stars (no z)")
    ap.add_argument("--enc_sup", action="store_true", help="label regression on z (log Prot, logg, Tmag_abs; train-side labels, weight 1)")
    ap.add_argument("--cpu_data", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_only", action="store_true", help="load runs/.../model_best.pt, score it once and exit (no training, no checkpoint written)")
    ap.add_argument("--dz", type=int, default=128)
    ap.add_argument("--enc_layers", type=int, default=3)
    ap.add_argument("--gd", type=int, default=256)
    ap.add_argument("--gl", type=int, default=6)
    ap.add_argument("--gh", type=int, default=8)
    ap.add_argument("--lam_disc", type=float, default=1.0)
    ap.add_argument("--n_train", type=int, default=0, help="train on a fixed subset of this many train-side stars (nested across sizes; 0 = all)")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--eval_every", type=int, default=5000)
    ap.add_argument("--patience", type=int, default=0, help="early stopping: stop after this many evals in a row without a relative drop of --min_delta in the full validation loss (0 = off: one-cycle schedule over --steps)")
    ap.add_argument("--min_delta", type=float, default=0.001)
    ap.add_argument("--cos_from", type=int, default=0, help="with --patience: fixed budget instead of early stopping; constant learning rate up to this step, then cosine decay to zero at --steps (the best-validation-loss checkpoint is still kept)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    a = ap.parse_args()
    a.gen, a.noctx, a.cfm_init = "flow", False, "none"
    train(a)


if __name__ == "__main__":
    main()
