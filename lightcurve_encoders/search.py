"""Fast architecture search: generative (NP, flow matching) x discriminative (FAME-style encoder) light-curve models.

One sample = one mimic training star and two kinds of window that never overlap in time:
  B   context (16-128 d, log-uniform) + the next 64 d; the generator forecasts B's future.
  A1, A2  128-d windows elsewhere on the star; the encoder maps each to a star latent z. The generator is conditioned on
      z(A1) (one extra attention key, no time), so z can only help with what persists across the star's life.
Axes (flags): --gen np|flow|none, --enc none|fame, --disc none|duality|ntxent (between z(A1) and z(A2)), --zgrad (let the
generative loss train the encoder; off = encoder trained by --disc only, generator reads a stop-grad z).

Every --eval_every steps the quick eval runs and a resumable checkpoint is saved (a rerun with the same --name continues;
rows of a step evaluated twice are both kept, readers take the last). Then the quick eval runs on 4000 fixed train+val stars (never test) and appends to results/search.csv:
  readouts  gen (generator context tokens, last block, pooled over 7 x 128 d), z (encoder, mean over the 7 windows),
            gen+z; each with the context mean / log std the input normalization removes (as probe.py's +amp);
  probes    ridge R2 (5-fold) for log P, log tau, inclination, Teff, logg, Kp;
  shared    held-out CCA vs LAMOST SpectralViT and APOGEE PCA spectra (fit on 2000 stars, scored on 2000): canonical
            correlations above 0.5 that carry physics (a non-brightness label explains >= 10 %) or brightness (Kp wins).

python search.py --name np_a --gen np                          # A: the NP
python search.py --name fl_b --gen flow                        # B: flow matching
python search.py --name np_z --gen np --enc fame --zgrad       # C: NP + z, encoder trained by the forecast
python search.py --name np_zc --gen np --enc fame --zgrad --disc ntxent --zctx   # encoder view 1 = generator context
python search.py --name dis --gen none --enc fame --disc duality   # F: discriminative only
python search.py ref                                           # quick eval of mm300k (full NP) and hand features
"""
import argparse
import json
import math
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from data import DT, HORIZON, MAX_CTX, N_T, ROOT, load, load_series
from npf import Block, TimeEmbed, rope_angles
import lcenc
import probe
import shared
from nn.astroconf import Astroconformer  # noqa: E402  (repo root on sys.path via lcenc)
from nn.models import CNNEncoder, DoubleInputRegressor  # noqa: E402
from nn.Modules.conformer import ConformerEncoder  # noqa: E402
from nn.Modules.mhsa_pro import RotaryEmbedding  # noqa: E402
from nn.utils import init_model  # noqa: E402
from util.utils import Container  # noqa: E402
from nn.causal_models import LatentCausalV2Heavy, LatentCausalV2HeavyNoAttn  # noqa: E402  (--enc causalfm)

HERE = os.path.dirname(os.path.abspath(__file__))
P = 16  # cadences per patch (8 h)
NT = HORIZON // P  # 192 target patches
EVAL_STARS = 4000
CCA_FIT = 10000  # real data: train-side stars per spectrograph on which the CCA is fitted
QLAB = ["logP", "logtau", "Inclination", "Teff", "logg", "Kp"]
# --enc causal: z is a frozen CausalFM embedding of one 90-d window, not a trained encoder
CW, NCW = 4409, 10  # cadences per CausalFM window, windows per star inside the first N_T cadences
CZ = {"phys": slice(0, 304), "inst": slice(304, 608), "both": slice(0, 608)}


# --enc causalfm: the CausalFM model itself is the encoder, trained jointly with the generator on its own
# triplet objective (cluster/causal_inputs_full.py prepares its inputs); z = its physics-branch embedding of one window
CFM_DIR = os.environ.get("FAME_OUT", os.path.dirname(HERE))
CFM_CFG = f"{os.path.dirname(HERE)}/configs/encoders/kepler_leakfree_data_sup.yaml"  # the nolabel config differs only in use_physics_supervised
CFM_CKPT = {"sup": f"{CFM_DIR}/logs/kepler_leakfree_data_sup_e200/from_ep99/kepler_leakfree_data_sup_e200.pth",          # epoch 105
            "nolabel": f"{CFM_DIR}/logs/kepler_leakfree_data_nolabel/2026-11-20-09-43/kepler_leakfree_data_nolabel.pth"}  # epoch 85


def build_causalfm(a):
    import yaml
    cfg = yaml.safe_load(os.path.expandvars(open(CFM_CFG).read()))
    assert cfg["Data"]["model_name"] == "LatentCausalV2HeavyNoAttn" and int(cfg["Data"]["seq_len"]) == CW and cfg["Loss"]["objective"] == "simclr"
    m = LatentCausalV2HeavyNoAttn(cfg)
    if a.cfm_init == "ckpt":
        st = torch.load(CFM_CKPT[a.cfm], map_location="cpu", weights_only=False)
        st = st["model_state_dict"] if isinstance(st, dict) and "model_state_dict" in st else st
        missing, unexpected = m.load_state_dict({k.removeprefix("module."): v for k, v in st.items()}, strict=False)
        assert not missing, missing[:5]
        print(f"CausalFM initialized from {CFM_CKPT[a.cfm]} (unexpected keys {len(unexpected)})", flush=True)
    return m, float(cfg["Loss"].get("lambda_reg", 1.0))


def causal_pick(origin, nc, gen):
    """One CausalFM window per sample that does not overlap B's span [origin - nc, origin + HORIZON) (as A1 in sample)."""
    lo = torch.arange(NCW, device=origin.device) * CW
    free = (lo[None] + CW <= (origin - nc)[:, None]) | (lo[None] >= (origin + HORIZON)[:, None])
    return torch.multinomial(free.float(), 1, generator=gen)[:, 0]


def causal_eval_windows():
    """For each of the 7 eval windows of 128 d: the CausalFM window that does not overlap it and is nearest to the
    eval window 3 steps away (the rule model_feats uses for the trained encoder)."""
    c = (np.arange(NCW) + 0.5) * CW
    out = []
    for j in range(probe.N_WIN):
        free = (np.arange(NCW) * CW + CW <= j * MAX_CTX) | (np.arange(NCW) * CW >= (j + 1) * MAX_CTX)
        want = ((j + 3) % probe.N_WIN + 0.5) * MAX_CTX
        out.append(int(np.flatnonzero(free)[np.abs(c[free] - want).argmin()]))
    return out


# ---- generator: the NP transformer, optionally with a z key and a flow-matching head ----

class Gen(nn.Module):
    def __init__(self, kind, d=256, layers=6, heads=8, dz=0):
        super().__init__()
        self.kind_, self.hd = kind, d // heads
        self.val = nn.Linear(P, d)
        self.kind = nn.Embedding(3, d)  # context, target, z
        self.query = nn.Parameter(torch.randn(d) * 0.02)
        self.zin = nn.Linear(dz, d) if dz else None
        if kind == "flow":
            self.noisy, self.tau = nn.Linear(P, d), TimeEmbed(d, 16, 0.05, 4.0)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, (2 if kind == "np" else 1) * P)

    def forward(self, xc, z=None, xt=None, tau=None, noctx=False):
        """xc [B, nc, P] context patches, fully valid and ending at the origin; z [B, dz]; flow: xt [B, nt, P] noisy
        target patches in context-normalized units, tau [B]. Returns head output on targets [B, nt, P or 2P],
        normalization (m, s) and the pooled last-block context state [B, d]."""
        B, nc, _ = xc.shape
        nt = NT if xt is None else xt.shape[1]
        m = xc.mean((1, 2), keepdim=True)
        s = xc.std((1, 2), unbiased=False, keepdim=True).clamp_min(1e-4)
        h = [self.val((xc - m) / s) + self.kind.weight[0]]
        t = [(torch.arange(nc, device=xc.device) - nc + 0.5) * P * DT]
        if self.zin is not None:
            h.append(self.zin(z)[:, None] + self.kind.weight[2])
            t.append(torch.full((1,), math.nan, device=xc.device))
        tgt = self.query.expand(B, nt, -1) if self.kind_ == "np" else self.noisy(xt) + self.tau(tau)[:, None]
        h.append(tgt + self.kind.weight[1])
        t.append((torch.arange(nt, device=xc.device) + 0.5) * P * DT)
        h, t = torch.cat(h, 1), torch.cat(t)
        ang = rope_angles(t.nan_to_num(0), self.hd) * t.isfinite()[:, None]  # the z key has no time: zero rotation
        n_key = h.shape[1] - nt
        valid = (torch.arange(h.shape[1], device=xc.device) < n_key).expand(B, -1)
        if noctx:  # targets see only z; the context still sets the normalization (m, s) and its own tokens
            valid = valid & (torch.arange(h.shape[1], device=xc.device) >= nc)
        for blk in self.blocks:
            h = blk(h, ang, valid)
        return self.head(self.norm(h[:, n_key:])), (m, s), h[:, :nc].mean(1)


def gen_loss(gen, out, y, w, norm, gen_kind, flow_noise=None):
    m, s = norm
    yn = ((y.view(y.shape[0], -1, P) - m) / s)
    w = w.view_as(yn).float()
    if gen_kind == "np":
        mu, sd = out[..., :P], F.softplus(out[..., P:]) + 1e-3
        return ((0.5 * ((yn - mu) / sd) ** 2 + sd.log()) * w).sum() / w.sum()
    return (((out - (yn - flow_noise)) ** 2) * w).sum() / w.sum()  # velocity target x1 - x0


# ---- discriminative encoder: FAME's two branches + Conformer mixer, shrunk to NP scale ----

def build_encoder(dz=128, layers=3):
    c = {k: dict(v) for k, v in lcenc.FAME.items()}
    c["CNNEncoder"].update(encoder_dims=[16, 32, 64, 128, dz] if dz <= 128 else [32, 64, 128, 256, dz], num_layers=5)
    c["AstroConformer"].update(encoder_dim=dz, num_heads=4, num_layers=layers)
    c["Conformer"].update(encoder_dim=dz, num_heads=4)
    c = {k: Container(**v) for k, v in c.items()}
    astro = init_model(Astroconformer(c["AstroConformer"]), c["AstroConformer"])
    rope = RotaryEmbedding(int(dz // c["Conformer"].num_heads * 0.5))
    return DoubleInputRegressor(CNNEncoder(c["CNNEncoder"]), astro, c["DoubleInputRegressor"], mixer=ConformerEncoder(c["Conformer"]), rope=rope)


def encode(enc, rel):
    """rel [B, 6144] relative flux -> z [B, dz] (FAME channels; the encoder's pooled mixer tokens)."""
    return enc(lcenc.fame_channels(rel))[0]


def nt_xent(a, b, temp=0.5):
    z = F.normalize(torch.cat([a, b]), dim=1)
    sim = (z @ z.T / temp).float().fill_diagonal_(-torch.inf)
    n = len(a)
    return F.cross_entropy(sim, torch.cat([torch.arange(n, 2 * n), torch.arange(n)]).to(a.device))


def duality(p1, p2, e1, e2):
    """FAME's quadratic duality + variance hinge (lambda_var 1) + covariance, on the two windows' latents."""
    l, r = (p1 * e1).sum(1), (p2 * e2).sum(1)
    hinge = F.relu(1 - (l.var(0) + 1e-4).sqrt()) + F.relu(1 - (r.var(0) + 1e-4).sqrt())
    a, b = p1 - p1.mean(0), p2 - p2.mean(0)
    D, n = a.shape[1], len(a) - 1
    cov = sum(lcenc.off_diagonal(x.T @ y / n).pow(2).sum() / D for x, y in ((a, a), (b, b), (a, b)))
    return 0.5 * (((l - r) ** 2).mean() + hinge + cov)


class Model(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.a = a
        dz = a.dz
        self.enc = build_encoder(dz, getattr(a, "enc_layers", 3)) if a.enc == "fame" else None
        self.cz = CZ[getattr(a, "cz", "phys")] if a.enc == "causal" else None
        dzg = dz if self.enc is not None else (self.cz.stop - self.cz.start if self.cz is not None else 0)
        self.cfm = None
        if a.enc == "causalfm":
            self.cfm, self.lam_reg = build_causalfm(a)
            dzg = self.cfm.output_dim
        if self.cz is not None:  # standardization of the frozen z, set from the training stars
            self.register_buffer("z_mu", torch.zeros(dzg)); self.register_buffer("z_sd", torch.ones(dzg))
        self.gen = Gen(a.gen, d=getattr(a, "gd", 256), layers=getattr(a, "gl", 6), heads=getattr(a, "gh", 8), dz=dzg) if a.gen != "none" else None
        if a.disc == "duality":
            self.dproj = nn.ModuleList([nn.Linear(dz, dz, bias=False) for _ in range(2)])
        elif a.disc == "ntxent":
            self.dproj = nn.Sequential(nn.Linear(dz, dz), nn.GELU(), nn.Linear(dz, 64))
        if getattr(a, "enc_sup", False):  # label regression on the small encoder's z, CausalFM sup's targets and weight
            assert self.enc is not None
            self.reg_head = nn.Sequential(nn.Linear(dz, dz), nn.GELU(), nn.Linear(dz, 3))

    def loss(self, ctx, y, w, a1, a2, zext=None, cf=None, ylab=None):
        a, parts, total = self.a, {}, 0.0
        z1 = encode(self.enc, a1) if self.enc is not None else None
        if ylab is not None:  # masked MSE on the train-side labels, as CausalFM sup's regression (lambda_reg 1)
            ok = torch.isfinite(ylab)
            reg = ((self.reg_head(z1).float() - torch.where(ok, ylab, torch.zeros_like(ylab))) ** 2 * ok).sum() / ok.sum().clamp(min=1)
            parts["reg"], total = reg.item(), total + reg
        if cf is not None:  # CausalFM's own training loss (its model loss + window head, + label regression if sup), as in CausalFM training
            xa, xp, xn, kwin, ylab = cf
            out = self.cfm(xa, xp, xn)
            c = out["loss"] + F.cross_entropy(out["pred_instrument"].float(), kwin)
            parts["cfm_ssl"], parts["cfm_rec"] = (out["physics_loss"] + out["instrument_loss"]).item(), out["reconstruction_loss"].item()
            if ylab is not None:
                ok = torch.isfinite(ylab)
                reg = ((out["pred_physics"].float() - torch.where(ok, ylab, torch.zeros_like(ylab))) ** 2 * ok).sum() / ok.sum().clamp(min=1)
                c, parts["cfm_reg"] = c + self.lam_reg * reg, reg.item()
            total, z1 = total + c, out["z1"].float()
        if zext is not None:
            z1 = (zext - self.z_mu) / self.z_sd
        if a.disc != "none":
            z2 = encode(self.enc, a2)
            d = duality(self.dproj[0](z1), self.dproj[1](z2), z1, z2) if a.disc == "duality" else nt_xent(self.dproj(z1), self.dproj(z2))
            parts["disc"], total = d.item(), total + a.lam_disc * d
        if self.gen is not None:
            zc = None if z1 is None else (z1 if a.zgrad else z1.detach())
            xc = ctx.view(len(ctx), -1, P)
            if a.gen == "np":
                out, norm, _ = self.gen(xc, zc, noctx=a.noctx)
                g = gen_loss(self.gen, out, y, w, norm, "np")
            else:
                m = xc.mean((1, 2), keepdim=True)
                s = xc.std((1, 2), unbiased=False, keepdim=True).clamp_min(1e-4)
                x1 = (y.view(len(y), -1, P) - m) / s
                x0, tau = torch.randn_like(x1), torch.rand(len(x1), device=x1.device)
                xt = (1 - tau[:, None, None]) * x0 + tau[:, None, None] * x1
                out, norm, _ = self.gen(xc, zc, xt, tau, noctx=a.noctx)
                g = gen_loss(self.gen, out, y, w, norm, "flow", x0)
            parts["gen"], total = g.item(), total + g
        return total, parts


# ---- data ----

def sample(flux, weight, B, gen):
    """B context (16-128 d, as npf.sample_batch, but cropped to whole patches with no padding) + target, and two
    128-d encoder windows outside B's span."""
    dev = flux.device
    star = torch.randint(0, flux.shape[0], (B,), device=dev, generator=gen)
    origin = torch.randint(MAX_CTX, N_T - HORIZON + 1, (B,), device=dev, generator=gen)
    lo, hi = math.log(16 / DT / P), math.log(MAX_CTX / P)
    nc = int(torch.exp(torch.rand((), device=dev, generator=gen) * (hi - lo) + lo).round()) * P  # one length per batch
    ar = torch.arange(-nc, HORIZON, device=dev)
    win = flux[star[:, None], origin[:, None] + ar]
    w = weight[star[:, None], origin[:, None] + ar[nc:]]
    L1 = (origin - MAX_CTX - MAX_CTX + 1).clamp_min(0)  # starts before B's span
    L2 = (N_T - MAX_CTX - (origin + HORIZON) + 1).clamp_min(0)

    def window():
        u = (torch.rand(B, device=dev, generator=gen) * (L1 + L2)).long()
        st = torch.where(u < L1, u, origin + HORIZON + (u - L1))
        return flux[star[:, None], st[:, None] + torch.arange(MAX_CTX, device=dev)]
    pre = flux[star[:, None], origin[:, None] + torch.arange(-MAX_CTX, 0, device=dev)]  # the 128 d ending at the origin
    return win[:, :nc], win[:, nc:], w, window(), window(), pre, (star, origin, nc)


# ---- quick eval ----

def eval_stars(meta):
    pool = np.flatnonzero(meta.has_mimic.to_numpy() & (meta.split != "test").to_numpy())
    return np.sort(np.random.default_rng(0).choice(pool, EVAL_STARS, replace=False))


def quick_labels(ids):
    p = pd.read_csv(f"{ROOT}/simulation_properties.csv", usecols=["Teff", "logg", "Period", "Kp", "Decay Time", "Inclination"]).loc[ids]
    return pd.DataFrame({"logP": np.log10(p.Period).to_numpy(), "logtau": np.log10(p["Decay Time"]).to_numpy(), "Inclination": p.Inclination.to_numpy(),
                         "Teff": p.Teff.to_numpy(), "logg": p.logg.to_numpy(), "Kp": p.Kp.to_numpy()})


def eval_set(data, split="val"):
    """The stars, labels and spectra of the quick eval.
    sim:  4000 fixed train+val mimic stars; probe labels QLAB; spectra LAMOST ViT and APOGEE PCA of the same simulated
          stars; shared directions attributed to the true simulation labels (shared.PHYS, brightness Kp).
    real: up to 8000 stars of one side of the sky split (val for tuning, test for reporting); catalogue labels
          (missing ones skipped per label); the real LAMOST / APOGEE SpectralViT embeddings of the stars that have them;
          shared directions attributed to the catalogue labels (brightness = kmag_abs)."""
    if data == "sim":
        meta = load()[1]
        rows = eval_stars(meta)
        ids = meta.sim_id.to_numpy()[rows]
        specs = {}
        for k, f in {"lamost_vit": "spec_lamostvit_clean", "apogee_pca": "spec_apogeepca_clean"}.items():
            d = np.load(f"{shared.OUT}/{f}.npz")
            specs[k] = d["feats"][pd.Series(np.arange(len(d["sim_id"])), index=d["sim_id"]).loc[ids].to_numpy()].astype(np.float64)
        return {"rows": rows, "ids": ids, "labels": quick_labels(ids), "attr": shared.labels(ids), "bright": "Kp",
                "specs": specs, "out": f"{HERE}/results/search.csv"}
    import realdata
    meta = pd.read_csv(f"{realdata.OUT}/meta.csv")
    pool = np.flatnonzero((meta.side == split).to_numpy())
    rows = np.sort(np.random.default_rng(0).choice(pool, min(8000, len(pool)), replace=False))
    ids = meta.KID.to_numpy()[rows]
    full = pd.read_parquet(f"{realdata.OUT}/labels.parquet").drop_duplicates("KID").set_index("KID").reindex(ids).reset_index(drop=True)
    lab = full[realdata.LABELS]  # probed labels: unchanged
    attr = full[realdata.LABELS + ["kepmag"]]  # shared directions are also attributed to the apparent magnitude, which is the brightness check (kmag_abs, a luminosity, counts as physics)
    # the CCA is fitted on TRAIN-side stars (a fixed sample of CCA_FIT per spectrograph)
    # and scored on every eval star of `split` that has the spectrum; no eval star enters the fit.
    tr = np.flatnonzero((meta.side == "train").to_numpy())
    kid = meta.KID.to_numpy()
    spec = {k: np.load(f"{realdata.OUT}/spec_{k}.npz") for k in realdata.SPEC}
    pick = []
    for k in realdata.SPEC:
        has = tr[np.isin(kid[tr], spec[k]["KID"])]
        pick.append(np.random.default_rng(2).choice(has, min(CCA_FIT, len(has)), replace=False))
    frows = np.unique(np.concatenate(pick))

    def spec_of(k, of):
        pos = pd.Series(np.arange(len(spec[k]["KID"])), index=spec[k]["KID"]).reindex(of)
        S = np.full((len(of), spec[k]["feats"].shape[1]), np.nan)
        S[pos.notna().to_numpy()] = spec[k]["feats"][pos.dropna().astype(int).to_numpy()]
        return S
    specs = {k: spec_of(k, ids) for k in realdata.SPEC}
    return {"rows": rows, "ids": ids, "labels": lab, "attr": attr, "bright": "kepmag", "specs": specs,
            "fit_rows": frows, "fit_ids": kid[frows], "fit_specs": {k: spec_of(k, kid[frows]) for k in realdata.SPEC},
            "out": f"{HERE}/results/search_real{'' if split == 'val' else '_' + split}.csv"}


def quick_eval(feats, es, tag, step, fit=None):
    """feats {readout: [n, d]} on the stars of eval_set es -> rows appended to es['out']. Labels or spectra missing for
    a star drop it from that probe / that CCA only. fit {readout: [n_fit, d]} on es['fit_rows'] (real data): the CCA
    is fitted on those train-side stars and scored on all eval stars with the spectrum; without it (simulations), it
    is fitted on half of the eval stars and scored on the other half."""
    lab, attr = es["labels"], es["attr"]
    n = len(es["ids"])
    folds = np.random.default_rng(0).permutation(n) % 5
    half = np.random.default_rng(1).permutation(n) % 2
    phys = [c for c in attr.columns if c != es["bright"]]
    rows = []
    for key, X in feats.items():
        X = X.astype(np.float64)
        row = {"run": tag, "step": step, "readout": key, "dim": X.shape[1]}
        dump = {"ids": np.asarray(es["ids"])}
        for c in lab.columns:
            y = lab[c].to_numpy(np.float64)
            ok = np.isfinite(y)
            p = np.full(n, np.nan)
            for k in range(5):
                tr, te = ok & (folds != k), ok & (folds == k)
                p[te] = probe.ridge_fit(X[tr], y[tr])(X[te])
            row[f"r2_{c}"] = probe.r2(y[ok], p[ok])
            dump[f"y_{c}"], dump[f"p_{c}"] = y, p
        row["r2_mean"] = np.mean([row[f"r2_{c}"] for c in lab.columns])
        if os.environ.get("NP_DUMP_PRED"):  # the probe's out-of-fold predictions per star, for scatter plots
            os.makedirs(os.environ["NP_DUMP_PRED"], exist_ok=True)
            np.savez(f"{os.environ['NP_DUMP_PRED']}/{tag}__{key.replace('+', '_')}.npz", **dump)
        for sk, S in es["specs"].items():
            m = np.isfinite(S).all(1)
            if fit is not None:
                Xa, Sa = fit[key].astype(np.float64), es["fit_specs"][sk]
                fm = np.isfinite(Sa).all(1) & np.isfinite(Xa).all(1)
                ev, nf = np.flatnonzero(m), int(fm.sum())
                Xf, Xe = shared.pca_split(np.vstack([Xa[fm], X[ev]]), np.arange(nf), nf + np.arange(len(ev)))
                Sf, Se = shared.pca_split(np.vstack([Sa[fm], S[ev]]), np.arange(nf), nf + np.arange(len(ev)))
                row[f"nfit_{sk}"] = nf
            else:
                fi, ev = np.flatnonzero(m & (half == 0)), np.flatnonzero(m & (half == 1))
                Xf, Xe = shared.pca_split(X, fi, ev)
                Sf, Se = shared.pca_split(S, fi, ev)
            u, v, rho = shared.cca(Xf, Sf, Xe, Se)
            r2 = np.zeros((len(rho), len(attr.columns)))
            for j, c in enumerate(attr.columns):
                y = attr[c].to_numpy(np.float64)[ev]
                ok = np.isfinite(y)
                if ok.sum() > 50:
                    r2[:, j] = shared.r2_cols(u[torch.as_tensor(ok, device=u.device)], shared.t64(y[ok][:, None])).cpu().numpy()[:, 0]
            strong = rho > 0.5
            ph = r2[:, [attr.columns.get_loc(c) for c in phys]].max(1)
            br = r2[:, attr.columns.get_loc(es["bright"])]
            row[f"phys_{sk}"] = int((strong & (ph >= 0.1)).sum())
            row[f"bright_{sk}"] = int((strong & (br >= 0.1) & (br > ph)).sum())
            row[f"rank_{sk}"] = shared.median_rank(u, v)
            row[f"n_{sk}"] = len(ev)
        rows.append(row)
    df = pd.DataFrame(rows)
    out = es["out"]
    if os.environ.get("NP_DUMP_PRED"):  # a re-score for the dump does not add rows to the results file
        pass
    elif os.path.exists(out):  # keep the file's column order; columns it lacks are dropped from the file row (printed below)
        df.reindex(columns=pd.read_csv(out, nrows=0).columns).to_csv(out, mode="a", header=False, index=False)
    else:
        df.to_csv(out, index=False)
    cols = ["readout", "r2_mean"] + [f"r2_{c}" for c in lab.columns] + [f"{p}_{k}" for k in es["specs"] for p in ("phys", "rank")]
    print(f"[{tag} step {step}]\n" + df[cols].round(3).to_string(index=False), flush=True)


@torch.no_grad()
def model_feats(model, flux, rows, dev="cuda", bs=32, Z=None, X=None):
    """Per star: generator context state (last block, pooled) and z, averaged over the 7 disjoint 128-d windows; z for
    the generator comes from the window 3 steps away (never the same one)."""
    model.eval()
    gs, zs = [], []
    kj = causal_eval_windows() if model.cz is not None or model.cfm is not None else None
    for i in range(0, len(rows), bs):
        x = torch.tensor(np.asarray(flux[rows[i:i + bs], :probe.N_WIN * MAX_CTX]), device=dev).view(-1, MAX_CTX)
        n = len(x) // probe.N_WIN
        zb = torch.tensor(np.asarray(Z[rows[i:i + bs]])[:, :, model.cz], device=dev) if model.cz is not None else None  # [n, NCW, dz], frozen
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = encode(model.enc, x).float() if model.enc is not None else None
            zf = None
            if model.cfm is not None:  # physics-branch embedding of each of the star's NCW CausalFM windows
                xb = torch.tensor(np.asarray(X[rows[i:i + bs]]), device=dev).float().view(-1, 4, CW)
                zf = LatentCausalV2Heavy._pool(model.cfm.physics_encoder(model.cfm.stem(xb))).float().view(n, NCW, -1)
            if model.gen is not None:
                zc = None if z is None else z.view(n, probe.N_WIN, -1).roll(3, 1).reshape(len(x), -1)
                if zb is not None:
                    zc = ((zb[:, kj] - model.z_mu) / model.z_sd).reshape(len(x), -1)
                if zf is not None:
                    zc = zf[:, kj].reshape(len(x), -1)
                xt = torch.zeros(len(x), 1, P, device=dev) if model.a.gen == "flow" else None
                tau = torch.zeros(len(x), device=dev) if model.a.gen == "flow" else None
                g = model.gen(x.view(len(x), -1, P), zc, xt, tau)[2].float()
                gs.append(g.view(n, probe.N_WIN, -1).mean(1).cpu().numpy())
        if z is not None:
            zs.append(z.view(n, probe.N_WIN, -1).mean(1).cpu().numpy())
        if zb is not None:
            zs.append(zb.mean(1).cpu().numpy())
        if model.cfm is not None:
            zs.append(zf.mean(1).cpu().numpy())
    model.train()
    amp = probe.amp(flux, rows)
    out = {}
    if gs:
        out["gen"] = np.hstack([np.concatenate(gs), amp])
    if zs:
        out["z"] = np.hstack([np.concatenate(zs), amp])
    if gs and zs:
        out["gen+z"] = np.hstack([np.concatenate(gs), np.concatenate(zs), amp])
    return out


def train(a):
    dev = "cuda"
    torch.manual_seed(a.seed)
    run = f"{HERE}/runs/search/{a.name}"
    os.makedirs(run, exist_ok=True)
    series, gaps, tr = training_data(a.data)
    if a.n_train:  # nested fixed subsets of the train side (the first n of one seeded permutation), for quick runs and data scaling
        assert a.n_train <= len(tr), (a.n_train, len(tr))
        tr = np.sort(tr[np.random.default_rng(12345).permutation(len(tr))[:a.n_train]])
    ddev = "cpu" if a.cpu_data else dev  # real Kepler train side is ~19 GB: keep it in host RAM and move each batch
    flux = torch.tensor(np.asarray(series[tr]), device=ddev)
    weight = torch.tensor(~np.asarray(gaps[tr]), device=ddev)
    print(f"training stars: {len(tr)} ({a.data})", flush=True)
    es = eval_set(a.data)
    model = Model(a).to(dev)
    Z = Ztr = None
    if a.enc == "causal":
        import realdata
        Z = np.load(f"{realdata.OUT}/{a.cz_file}.npy", mmap_mode="r")
        Ztr = torch.tensor(np.asarray(Z[tr])[:, :, model.cz], device=ddev)
        assert torch.isfinite(Ztr).all() and np.isfinite(np.asarray(Z[es["rows"]])).all() and np.isfinite(np.asarray(Z[es["fit_rows"]])).all(), "causal_z.py has not covered these stars"
        model.z_mu.copy_(Ztr.mean((0, 1))); model.z_sd.copy_(Ztr.std((0, 1)).clamp_min(1e-6))
        print(f"frozen z: {a.cz_file} [{a.cz}], dim {Ztr.shape[-1]}, eval windows {causal_eval_windows()}", flush=True)
    Xin = Xtr = Ylab = None
    if a.enc == "causalfm":
        import realdata
        Xin = np.load(f"{realdata.OUT}/causal_inputs.npy", mmap_mode="r")  # float16 [n_meta, NCW, 4, CW]
        assert Xin.shape[1:] == (NCW, 4, CW), Xin.shape
        t1 = time.time()
        Xtr = torch.from_numpy(np.ascontiguousarray(Xin[tr]))  # host RAM
        assert bool((Xtr[:, :, 0].abs().sum(-1) > 0).float().mean() > 0.99), "causal_inputs.py has not covered the training stars"
        if a.cfm == "sup":  # CausalFM's supervised targets, train-side stars only; the nolabel arm never opens the file
            Ylab = torch.tensor(np.load(f"{realdata.OUT}/causal_labels.npy")[tr])
            print(f"CausalFM sup labels: finite per label {torch.isfinite(Ylab).sum(0).tolist()} of {len(tr)}", flush=True)
        print(f"CausalFM inputs: {tuple(Xtr.shape)} in host RAM ({time.time() - t1:.0f}s); mode {a.cfm}, init {a.cfm_init}", flush=True)
    if a.enc_sup:  # the label-free runs never open the file
        import realdata
        Ylab = torch.tensor(np.load(f"{realdata.OUT}/causal_labels.npy")[tr])
        print(f"encoder sup labels (log10 Prot, logg, kmag_abs): finite per label {torch.isfinite(Ylab).sum(0).tolist()} of {len(tr)}", flush=True)
    n_par = sum(p.numel() for p in model.parameters())
    json.dump({**vars(a), "n_params": n_par}, open(f"{run}/config.json", "w"), indent=1)
    print(f"{a.name}: {n_par / 1e6:.2f} M params ({sum(p.numel() for p in (model.enc or model.cfm).parameters()) / 1e6 if (model.enc or model.cfm) else 0:.2f} M encoder)", flush=True)
    if model.cfm is not None:  # CausalFM keeps its own learning rate (its config's max_lr is 1e-4)
        own = [p for n_, p in model.named_parameters() if n_.startswith("cfm.")]
        rest = [p for n_, p in model.named_parameters() if not n_.startswith("cfm.")]
        groups, lrs = ([{"params": rest}] if rest else []) + [{"params": own}], ([a.lr] if rest else []) + [a.cfm_lr]
        opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, lrs, total_steps=a.steps, pct_start=0.05)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    gen = torch.Generator(device=ddev).manual_seed(a.seed)
    first = 1
    if os.path.exists(f"{run}/ckpt.pt"):  # a preempted / requeued job continues from its last eval
        ck = torch.load(f"{run}/ckpt.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        gen.set_state(ck["gen"].cpu())
        first = ck["step"] + 1
        print(f"resumed from step {ck['step']}", flush=True)
    t0, acc = time.time(), {}
    for step in range(first, a.steps + 1):
        *batch, (star, origin, nc) = sample(flux, weight, a.batch, gen)
        ctx, y, w, a1, a2, pre = (t.to(dev, non_blocking=True) for t in batch)
        a1 = pre if a.zctx else a1
        zext = Ztr[star, causal_pick(origin, nc, gen)].to(dev) if Ztr is not None else None
        cf = None
        if Xtr is not None:  # CausalFM triplet: anchor = a window outside B's span, positive = another window of the star, negative = another star, same window
            ka = causal_pick(origin, nc, gen)
            kp = (ka + torch.randint(1, NCW, ka.shape, device=ka.device, generator=gen)) % NCW
            sc, ka_c, kp_c = star.cpu(), ka.cpu(), kp.cpu()
            cf = (Xtr[sc, ka_c].to(dev).float(), Xtr[sc, kp_c].to(dev).float(), Xtr[sc.roll(1), ka_c].to(dev).float(), ka.to(dev),
                  Ylab[sc].to(dev) if Ylab is not None else None)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, parts = model.loss(ctx, y, w, a1, a2, zext, cf, Ylab[star.cpu()].to(dev) if a.enc_sup else None)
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
            quick_eval(model_feats(model, series, es["rows"], Z=Z, X=Xin), es, a.name, step,
                       fit=model_feats(model, series, es["fit_rows"], Z=Z, X=Xin) if "fit_rows" in es else None)
            torch.save(model.state_dict(), f"{run}/model.pt")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "gen": gen.get_state(), "step": step}, f"{run}/ckpt.tmp")
            os.replace(f"{run}/ckpt.tmp", f"{run}/ckpt.pt")


def training_data(data):
    """(flux memmap [star, N_T], gaps memmap, training rows) for the simulated mimic stars or real Kepler (train side)."""
    if data == "sim":
        meta = load()[1]
        series, gaps = load_series("mimic")
        return series, gaps, np.sort(np.flatnonzero((meta.split == "train").to_numpy() & meta.has_mimic.to_numpy()))
    import realdata
    meta = pd.read_csv(f"{realdata.OUT}/meta.csv")
    return (np.load(f"{realdata.OUT}/flux.npy", mmap_mode="r"), np.load(f"{realdata.OUT}/gaps.npy", mmap_mode="r"),
            np.flatnonzero((meta.side == "train").to_numpy()))


def reference(data, split="val"):
    """Quick eval of the references on the same stars: sim, the full NP (mm300k) and hand features; real, hand features
    and the published FAME Kepler encoder (trained on a random split, so its training stars include these)."""
    series, gaps, _ = training_data(data)
    es = eval_set(data, split)
    rows = es["rows"]
    amp = probe.amp(series, rows)
    if data == "sim":
        np_f = probe.feats_np("mm300k", series, rows)
        quick_eval({"gen": np_f["L6+amp"], "best_layer": np_f["L4+amp"]}, es, "ref_mm300k", 300000)
    else:
        import realdata
        d = np.load(f"{realdata.OUT}/fame_kepler.npz")
        pos = pd.Series(np.arange(len(d["KID"])), index=d["KID"]).reindex(es["ids"])
        ok = pos.notna().to_numpy()
        F = np.zeros((len(rows), d["feats"].shape[1]))
        F[ok] = d["feats"][pos[ok].astype(int).to_numpy()]
        print(f"FAME Kepler embedding for {ok.sum()} of {len(rows)} eval stars (zeros elsewhere)", flush=True)
        fpos = pd.Series(np.arange(len(d["KID"])), index=d["KID"]).reindex(es["fit_ids"])
        fok = fpos.notna().to_numpy()
        Ff = np.full((len(fok), d["feats"].shape[1]), np.nan)  # CCA-fit stars without an embedding are left out of the fit
        Ff[fok] = d["feats"][fpos[fok].astype(int).to_numpy()]
        quick_eval({"fame_emb": np.hstack([F, amp])}, es, "ref_fame_published", 0, fit={"fame_emb": np.hstack([Ff, probe.amp(series, es["fit_rows"])])})
    quick_eval({"hand": probe.feats_hand(series, gaps, rows)["hand"]}, es, "ref_hand", 0,
               fit={"hand": probe.feats_hand(series, gaps, es["fit_rows"])["hand"]} if "fit_rows" in es else None)


def score_external(path, tag, split):
    """Quick eval of another encoder on real Kepler (e.g. the leak-free CausalFM): path is an npz with 'KID' [n] and one
    [n, d] array per readout (z_phys, z_inst, ...). Stars of the eval set without an embedding get zeros and are
    counted in the log; amplitude features are appended as for every other readout."""
    parts = [np.load(f) for f in path.split(",")]  # several files (eval-side and CCA-fit stars) are concatenated
    d = {k: np.concatenate([q[k] for q in parts]) for k in parts[0].files}
    es = eval_set("real", split)
    series = training_data("real")[0]
    index = pd.Series(np.arange(len(d["KID"])), index=d["KID"].astype(int))
    assert index.index.is_unique
    pos, fpos = index.reindex(es["ids"]), index.reindex(es["fit_ids"])
    ok, fok = pos.notna().to_numpy(), fpos.notna().to_numpy()
    amp, famp = probe.amp(series, es["rows"]), probe.amp(series, es["fit_rows"])
    print(f"{tag}: embeddings for {ok.sum()} of {len(ok)} {split} eval stars and {fok.sum()} of {len(fok)} CCA-fit (train-side) stars", flush=True)
    feats, fit = {}, {}
    for k in d:
        if k == "KID":
            continue
        F = np.zeros((len(ok), d[k].shape[1]))
        F[ok] = d[k][pos[ok].astype(int).to_numpy()]
        feats[k] = np.hstack([F, amp])
        Ff = np.full((len(fok), d[k].shape[1]), np.nan)  # left out of the CCA fit when missing
        Ff[fok] = d[k][fpos[fok].astype(int).to_numpy()]
        fit[k] = np.hstack([Ff, famp])
    quick_eval(feats, es, tag, 0, fit=fit)


def main():
    if sys.argv[1:2] == ["ref"]:  # python search.py ref [sim|real] [val|test]
        return reference(*(sys.argv[2:] or ["sim"]))
    if sys.argv[1:2] == ["fitkids"]:  # the train-side stars the CCA is fitted on, for external encoders
        es = eval_set("real", "val")
        pd.DataFrame({"KID": es["fit_ids"], "side": "train"}).to_csv(f"{HERE}/results/cca_fit_kids.csv", index=False)
        return print(f"{len(es['fit_ids'])} CCA-fit stars; with spectrum:", {k: int(np.isfinite(v).all(1).sum()) for k, v in es["fit_specs"].items()})
    if sys.argv[1:2] == ["score"]:  # python search.py score <file.npz> <tag> [val|test]: an external encoder's embeddings
        return score_external(sys.argv[2], sys.argv[3], (sys.argv[4:] or ["val"])[0])
    if sys.argv[1:2] == ["eval"]:  # python search.py eval <name> [val|test]: score a trained run once (test only for the final numbers)
        name, split = sys.argv[2], (sys.argv[3:] or ["val"])[0]
        a = argparse.Namespace(**json.load(open(f"{HERE}/runs/search/{name}/config.json")))
        model = Model(a).cuda()
        model.load_state_dict(torch.load(f"{HERE}/runs/search/{name}/model.pt", map_location="cuda"))
        es = eval_set(a.data, split)
        Z = None
        if a.enc == "causal":
            import realdata
            Z = np.load(f"{realdata.OUT}/{a.cz_file}.npy", mmap_mode="r")
        series = training_data(a.data)[0]
        return quick_eval(model_feats(model, series, es["rows"], Z=Z), es, f"{name}@{split}", a.steps,
                          fit=model_feats(model, series, es["fit_rows"], Z=Z) if "fit_rows" in es else None)
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--gen", choices=["np", "flow", "none"], default="np")
    ap.add_argument("--enc", choices=["none", "fame", "causal", "causalfm"], default="none", help="causal (ISTA): z = frozen CausalFM embedding of a 90-d window outside the forecast span; causalfm (ISTA): the CausalFM model, trained jointly on its own objective")
    ap.add_argument("--cfm", choices=["sup", "nolabel"], default="nolabel", help="--enc causalfm: with or without CausalFM's label regression (train-side labels; it acts on the encoder only)")
    ap.add_argument("--cfm_init", choices=["none", "ckpt"], default="none", help="--enc causalfm: from scratch, or from the leak-free checkpoint of the same mode")
    ap.add_argument("--cfm_lr", type=float, default=1e-4, help="--enc causalfm: CausalFM's learning rate (its config's max_lr)")
    ap.add_argument("--cz", choices=["phys", "inst", "both"], default="phys", help="--enc causal: which CausalFM branch is z")
    ap.add_argument("--cz_file", default="causal_sup_ep105_z", help="--enc causal: data_real/<name>.npy from cluster_ista/causal_z.py")
    ap.add_argument("--disc", choices=["none", "duality", "ntxent"], default="none")
    ap.add_argument("--zgrad", action="store_true", help="generative loss also trains the encoder through z")
    ap.add_argument("--zctx", action="store_true", help="the encoder's first view is the 128 d ending at the origin (covers the generator context) instead of a disjoint window")
    ap.add_argument("--data", choices=["sim", "real"], default="sim", help="simulated mimic stars, or real Kepler (realdata.py build first)")
    ap.add_argument("--cpu_data", action="store_true", help="keep the training light curves in host RAM (needed for the full real set on < 40 GB GPUs)")
    ap.add_argument("--seed", type=int, default=0, help="init and sampling seed (the eval stars stay fixed)")
    ap.add_argument("--enc_sup", action="store_true", help="ISTA: --enc fame with label regression on z (CausalFM sup's train-side targets, weight 1)")
    ap.add_argument("--dz", type=int, default=128, help="encoder width = z dimension")
    ap.add_argument("--enc_layers", type=int, default=3, help="ISTA (size sweep): AstroConformer layers of the encoder")
    ap.add_argument("--gd", type=int, default=256, help="ISTA (size sweep): generator width")
    ap.add_argument("--gl", type=int, default=6, help="ISTA (size sweep): generator layers")
    ap.add_argument("--gh", type=int, default=8, help="ISTA (size sweep): generator heads")
    ap.add_argument("--noctx", action="store_true", help="the generator forecasts from z alone (context only normalizes)")
    ap.add_argument("--lam_disc", type=float, default=1.0)
    ap.add_argument("--n_train", type=int, default=0, help="ISTA: train on a fixed subset of this many train-side stars (nested across sizes; 0 = all)")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--eval_every", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    a = ap.parse_args()
    assert a.gen != "none" or a.disc != "none" or a.enc == "causalfm", "nothing to train"
    assert a.enc == "fame" or a.disc == "none", "--disc needs --enc fame"
    assert a.enc != "none" or not a.noctx, "--noctx needs an encoder"
    assert a.enc != "causal" or (a.gen != "none" and not a.zctx), "--enc causal conditions a generator on a frozen z"
    train(a)


if __name__ == "__main__":
    main()
