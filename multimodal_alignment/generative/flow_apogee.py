"""Conditional flow matching: p(target spectrum | the other five modalities).

Targets: `--target apogee` (8575 px, H-band, R~22500) or `--target galah` (15000 px resampled,
optical, R~28000 -- the ONLY survey carrying the n-capture elements Y, Ba, Eu).

NOT an imputer. Generating a modality cannot add information -- by the data processing
inequality, a predictor fed the generated spectrum can never beat one fed the conditioning set
it was generated from. What a calibrated conditional MODEL buys is the thing a point-estimate
cannot give:

  * the MEAN of p(x|c) is what the other modalities determine about the spectrum;
  * the per-pixel SPREAD is what only APOGEE knows -- a direct, wavelength-resolved measurement
    of cross-modal conditional entropy. Compare against the observational floor: the
    irreducible information is sigma_model^2 - sigma_obs^2, NOT sigma_model.
  * the residual of a REAL spectrum against p(x|c) is a principled anomaly score (better founded
    than the atlas's ad-hoc cross_modal_mismatch distance).

Design constraints, each of which we would otherwise get wrong:
  * NO classifier-free guidance. CFG sharpens samples and provably distorts the conditional
    distribution (it samples ~ p(x|c)^w p(x)^(1-w)). Calibration IS the experiment, so the flow
    is sampled unguided. `--guidance` exists only to demonstrate the distortion.
  * Masked loss. 1,061 px are chip gaps in every star and ~7.5k more are star-dependent bad
    pixels; unmasked training teaches the model the instrument's bad-pixel patterns.
  * The model predicts the flux RESIDUAL about the continuum (x - 1), scaled, so t=0 noise and
    t=1 data live on comparable scales.

Baselines are trained/evaluated in the same script and on the same split, because a flow model
that cannot beat nearest-neighbour retrieval has bought nothing:
  * `retrieval` -- return the real spectrum of the nearest training star in c-space. Realistic
    by construction, with honest line depths. A strong baseline at 286k stars.
  * `condmean`  -- k-NN mean spectrum in c-space (the conditional mean, no generative model).

  python -m multimodal_alignment.generative.flow_apogee --epochs 60
  python -m multimodal_alignment.generative.flow_apogee --eval-only --ckpt <path> --n-samples 32
"""
from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# Encoder whose latents condition the flow. MUST honour FLOW_RUN_DIR, exactly like
# build_flow_data.py -- this was a hardcoded constant until 2026-07-23, so three
# separate sweeps (131721-4, 132478-87, 132492-501) READ the old encoder's cond data
# and OVERWROTE its checkpoints while their sbatch banner truthfully echoed the new
# run dir. The banner described the sbatch's intent; the python ignored it.
RUN = Path(os.environ.get(
    "FLOW_RUN_DIR",
    "/home/ilay.kamai/work/MultiDESA/multimodal_alignment/logs/"
    "align_astro_perceiver_total"))
# NPIX/PATCH are set from the data at runtime (apogee 8575 = 25*343, galah 15000 = 25*600).
PATCH = 25
# FLUX_SCALE is MEASURED from the train split, not hardcoded: apogee lines are shallower
# than galah's (1st pct 0.684 vs 0.574), so a shared constant would mis-scale one of them
# against the t=0 unit-Gaussian and skew the learned velocities.
SEED = 0


# ----------------------------------------------------------------------------- model
class TimeEmb(nn.Module):
    def __init__(self, d):
        super().__init__(); self.d = d
        self.mlp = nn.Sequential(nn.Linear(d, d * 4), nn.SiLU(), nn.Linear(d * 4, d))

    def forward(self, t):
        half = self.d // 2
        f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        e = torch.cat([torch.sin(t[:, None] * f), torch.cos(t[:, None] * f)], -1)
        return self.mlp(e)


class Block(nn.Module):
    """Pre-LN transformer block with AdaLN conditioning on (t, c)."""
    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d, elementwise_affine=False), nn.LayerNorm(d, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        nn.init.zeros_(self.ada[1].weight); nn.init.zeros_(self.ada[1].bias)

    def forward(self, x, cond):
        s1, b1, g1, s2, b2, g2 = self.ada(cond).chunk(6, -1)
        h = self.n1(x) * (1 + s1[:, None]) + b1[:, None]
        x = x + g1[:, None] * self.attn(h, h, h, need_weights=False)[0]
        h = self.n2(x) * (1 + s2[:, None]) + b2[:, None]
        return x + g2[:, None] * self.mlp(h)


class FlowDiT(nn.Module):
    def __init__(self, cond_dim, npix, d=384, depth=8, heads=None, patch=PATCH):
        super().__init__()
        if heads is None:                       # keep head_dim=64 (d=384->6 heads as before,
            heads = max(1, d // 64)             # d=512->8); avoids "d not divisible by heads"
        self.npix = npix
        self.patch = patch; self.npatch = npix // patch
        self.rem = npix - self.npatch * patch
        self.inp = nn.Linear(patch * 2, d)                 # flux patch + valid-mask patch
        self.pos = nn.Parameter(torch.zeros(1, self.npatch, d)); nn.init.normal_(self.pos, std=0.02)
        self.temb = TimeEmb(d)
        self.cemb = nn.Sequential(nn.Linear(cond_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(depth)])
        self.outn = nn.LayerNorm(d, elementwise_affine=False)
        self.out = nn.Linear(d, patch)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x, t, c, valid):
        B = x.shape[0]
        xp = x[:, : self.npatch * self.patch].view(B, self.npatch, self.patch)
        vp = valid[:, : self.npatch * self.patch].view(B, self.npatch, self.patch).float()
        h = self.inp(torch.cat([xp, vp], -1)) + self.pos
        cond = self.temb(t) + self.cemb(c)
        for b in self.blocks:
            h = b(h, cond)
        v = self.out(self.outn(h)).reshape(B, -1)
        if self.rem:
            v = F.pad(v, (0, self.rem))
        return v


# ----------------------------------------------------------------------------- data
class Spectra(torch.utils.data.Dataset):
    def __init__(self, idx, flux, valid, cond, scale, weights=None):
        self.idx, self.flux, self.valid, self.cond, self.scale = idx, flux, valid, cond, scale
        self.weights = weights            # per-global-index float array, or None (uniform)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        x = (self.flux[j].astype(np.float32) - 1.0) / self.scale
        v = self.valid[j]
        w = np.float32(1.0 if self.weights is None else self.weights[j])
        return (torch.from_numpy(np.ascontiguousarray(x * v)),
                torch.from_numpy(np.ascontiguousarray(v)),
                torch.from_numpy(np.ascontiguousarray(self.cond[j])),
                torch.tensor(w))


def structure_weights(flux, err, valid, idx, gamma):
    """Per-star training weight = (noise-corrected spectral variance)^gamma, so line-rich cool
    giants (high real structure) are upweighted vs the warm-dwarf majority that dominates the
    uniform loss. Noise-corrected: var(flux) - mean(err^2) removes the photon-noise contribution,
    so we upweight genuine line structure, not low-SNR noise. Returns a full-length array."""
    sv = np.empty(len(idx), np.float32)
    for k, j in enumerate(idx):
        v = valid[j]
        f = flux[j].astype(np.float32)[v]
        e = err[j].astype(np.float32)[v]
        sv[k] = max(1e-6, float(f.var() - (e ** 2).mean()))
    w = (sv / np.median(sv)) ** gamma
    w = np.clip(w, 0.25, 4.0)
    w /= w.mean()
    W = np.zeros(flux.shape[0], np.float32)
    W[idx] = w
    print(f"[weight] structure-weighted loss gamma={gamma}: w in [{w.min():.2f},{w.max():.2f}] "
          f"median sv={np.median(sv):.4f}")
    return W


def load_all(DATA, cond_file="cond.npy"):
    flux = np.load(DATA / "flux_keep.npy", mmap_mode="r")
    err = np.load(DATA / "err_keep.npy", mmap_mode="r")
    valid = np.load(DATA / "valid_keep.npy", mmap_mode="r")
    cond = np.load(DATA / cond_file)
    meta = pd.read_parquet(DATA / "meta.parquet")
    mu, sd = cond.mean(0, keepdims=True), cond.std(0, keepdims=True) + 1e-6
    return flux, err, valid, ((cond - mu) / sd).astype(np.float32), meta


# The conditioning always ends with the same 6 bookkeeping columns -- 5 presence bits and log10 SNR
# -- and everything before them is the cross-modal latent, so N_LATENT is derived, never hard-coded:
#   cond.npy         [ mean(shared 128) | mean(residual 128) |            presence(5) | logSNR ] 262
#   cond_concat.npy  [ mean(shared 128) | residual_m1..m5 (5x128) |       presence(5) | logSNR ] 774
# The second is the layout every probe/fine-tune in this repo uses (masked-mean the ALIGNED shared
# tokens, CONCAT the modality-SPECIFIC residuals); build_flow_data.py mean-pooled both, which smears
# the residuals together. See build_flow_cond.py.
N_TAIL = 6                                   # presence(5) + log10 SNR(1)


def n_latent(cond):
    return cond.shape[1] - N_TAIL


def load_params(target, gaia, cols):
    """Survey-NATIVE stellar parameters (ASPCAP for apogee, GALAH DR4 for galah) in the flow's star
    order. Deliberately the survey's OWN parameters -- ones derived FROM the target spectrum -- which
    makes the `params` arm as HARD a null as we can build, and makes it the exact set the line test
    projects out in partial-corr(EW, [X/Fe] | feh, alpha, teff, logg)."""
    from multimodal_alignment.analysis.flow_line_eval import load_labels
    lab = load_labels(target, gaia)
    return np.stack([lab[c] for c in cols], 1).astype(np.float32)


def apply_cond_mode(cond, mode, params=None):
    """Ablate the conditioning IN PLACE OF the information, not the capacity. Columns are zeroed
    after standardization, so cond_dim -- and therefore the parameter count -- is identical across
    arms and the comparison is not confounded by model size.

      full     the real experiment: 256-d cross-modal latent + presence + SNR
      params   ONLY the star's bulk stellar parameters (teff, logg, [Fe/H], ...), standardized, in
               place of the latent. THE decisive null: a stellar spectrum is largely DETERMINED by
               its atmosphere, so most of what ANY conditioning buys is really just teff/logg/feh.
               What the multimodal tokens add beyond bulk parameters is R2(full) - R2(params) -- and
               only that part could carry element-specific (n-capture) information. This is the
               direct test of the AGOP prediction that generated n-capture lines merely ride on
               feh/alpha.
      both     latent + presence + SNR + the parameter block, APPENDED (cond_dim +3). The NESTED
               test, and the only one that can answer "do the tokens add anything BEYOND bulk
               parameters": R2(both) - R2(params), and partial(both) - partial(params) on the
               lines. `full` vs `params` cannot answer it -- they are non-nested, so a tie means
               "the latent is a lossy estimator of teff/logg/feh", not "the latent has nothing
               else". Only `both` isolates the increment.
               NOTE the +3 columns make `both` carry 3*dim = 1,152 more parameters than the other
               arms (0.005% of 22.9M). Immaterial in either direction: a null cannot be explained
               by extra capacity, and nobody will attribute a real R2 gain to 1,152 weights.
      nolatent presence + SNR only. The honest reference for "what do the TOKENS buy": a model
               that knows which modalities the star has and how noisy the spectrum is, but nothing
               about THIS star.
      none     fully unconditional p(x). Should reproduce the global mean spectrum.
    """
    if mode == "both":
        if params is None:
            raise ValueError("cond-mode=both requires the parameter block")
        return np.concatenate([cond, params], 1).astype(np.float32)
    c = cond.copy()
    if mode == "nolatent":
        c[:, :n_latent(cond)] = 0.0          # zero the latent, keep presence + SNR
    elif mode == "none":
        c[:] = 0.0
    elif mode == "params":
        if params is None:
            raise ValueError("cond-mode=params requires the parameter block")
        c[:] = 0.0
        c[:, :params.shape[1]] = params          # cond_dim unchanged -> capacity unchanged
    return c


# ----------------------------------------------------------------------------- flow
def train(model, dl, dlv, dev, epochs, lr, out, scale, patience=8):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * max(len(dl), 1))
    best, bad = np.inf, 0
    for ep in range(epochs):
        model.train(); tot = n = 0; t0 = time.time()
        for x1, v, c, w in dl:
            x1, v, c, w = x1.to(dev), v.to(dev), c.to(dev), w.to(dev)
            x0 = torch.randn_like(x1)
            t = torch.rand(len(x1), device=dev)
            xt = (1 - t[:, None]) * x0 + t[:, None] * x1      # rectified flow path
            target = x1 - x0                                   # constant velocity
            with torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda"):
                pred = model(xt, t, c, v)
                # per-star masked MSE, then a per-star (structure) weighted mean. With uniform
                # w this is the mean of per-star MSE; the tail weight tilts it toward giants.
                per = (((pred - target) ** 2) * v).sum(1) / v.sum(1).clamp(min=1)
                loss = (w * per).sum() / w.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += float(loss) * len(x1); n += len(x1)
        model.eval(); vt = vn = 0
        with torch.no_grad():
            for x1, v, c, w in dlv:                             # val is always uniform-weighted
                x1, v, c = x1.to(dev), v.to(dev), c.to(dev)
                x0 = torch.randn_like(x1); t = torch.rand(len(x1), device=dev)
                xt = (1 - t[:, None]) * x0 + t[:, None] * x1
                with torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda"):
                    per = (((model(xt, t, c, v) - (x1 - x0)) ** 2) * v).sum(1) / v.sum(1).clamp(min=1)
                    l = per.mean()
                vt += float(l) * len(x1); vn += len(x1)
        vl = vt / max(vn, 1)
        print(f"  ep{ep:03d} train {tot/max(n,1):.4f}  val {vl:.4f}  ({time.time()-t0:.0f}s)", flush=True)
        if vl < best - 1e-4:
            best, bad = vl, 0
            torch.save(dict(model=model.state_dict(), val=vl, epoch=ep, scale=scale), out)
        else:
            bad += 1
            if bad >= patience:
                print(f"  early stop @ ep{ep}"); break
    return best


@torch.no_grad()
def sample(model, c, valid, dev, steps=50, guidance=0.0):
    """Euler integration of the rectified flow, t: 0 -> 1. Unguided by default (see module doc)."""
    x = torch.randn(len(c), model.npix, device=dev)
    for i in range(steps):
        t = torch.full((len(c),), i / steps, device=dev)
        v = model(x, t, c, valid)
        if guidance:                                    # distorts p(x|c); diagnostic only
            v = v + guidance * (v - model(x, t, torch.zeros_like(c), valid))
        x = x + v / steps
    return x


def flow_mean_std(model, cond_np, valid_np, dev, n_samples, steps, guidance, scale, B=32):
    """Per-pixel mean and sample-spread of n_samples flow draws, in FLUX units. Factored out so
    the test set and the calibration-val set are scored identically."""
    N = len(cond_np)
    mean = np.zeros_like(valid_np, np.float32); m2 = np.zeros_like(valid_np, np.float32)
    for s in range(0, N, B):
        c = torch.tensor(cond_np[s:s + B], device=dev)
        v = torch.tensor(valid_np[s:s + B], device=dev)
        acc = [(sample(model, c, v, dev, steps, guidance) * scale + 1.0).float().cpu().numpy()
               for _ in range(n_samples)]
        A = np.stack(acc)
        mean[s:s + B] = A.mean(0); m2[s:s + B] = A.std(0)
    return mean, m2


def apogee_presence(gaia_test):
    """(apogee_present, lamost_present) bool arrays for the test stars, from the raw-token masks
    keyed by gaia_source_id. Enables the per-conditioning-stratum eval. None if tokens absent."""
    rt = RUN / "abundance_raw_tokens.npz"
    if not rt.exists():
        return None
    r = np.load(rt, allow_pickle=True)
    sid = r["star_ids"].astype(np.int64)
    pos = pd.Series(np.arange(len(sid)), index=sid)
    pos = pos[~pos.index.duplicated(keep="first")].reindex(gaia_test).to_numpy()

    def present(m):
        mk = r[f"mask__{m}"]
        return np.array([bool(mk[int(p)]) if np.isfinite(p) else False for p in pos])
    return present("apogee"), present("lamost")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="apogee", choices=["apogee", "galah"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--n-samples", type=int, default=32)
    ap.add_argument("--n-test", type=int, default=1500)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=0.0)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--tag", default="", help="suffix for ckpt+eval files, e.g. _v2 (never "
                    "overwrites the baseline flow.pt / flow_eval.npz)")
    ap.add_argument("--patience", type=int, default=8, help="early-stop patience")
    ap.add_argument("--tail-weight", type=float, default=0.0,
                    help="gamma for structure-weighted training loss (0 = off = uniform, the "
                         "baseline). Weights each star by its noise-corrected spectral variance^"
                         "gamma, so line-rich cool giants (underfit at uniform weight) contribute "
                         "more. ~0.5 is a good start.")
    ap.add_argument("--cal-val", type=int, default=0,
                    help="if >0, fit a global calibration temperature tau on this many VAL stars "
                         "(honest: fit on val, apply to test) so tau*sigma has std(z)=1. Keeps "
                         "sigma = the 32-sample spread; tau is only a reported scale. NOTE tau is "
                         "a std over pixels and is outlier-dominated -- read the robust MAD scale.")
    ap.add_argument("--cond-mode", default="full",
                    choices=["full", "both", "params", "nolatent", "none"],
                    help="conditioning ablation at FIXED capacity (see apply_cond_mode). 'none' is "
                         "the unconditional flow; 'params' is the HARD null (bulk teff/logg/feh "
                         "only); 'both' = latent + params, the NESTED test -- R2(both) - R2(params) "
                         "is what the multimodal tokens add BEYOND stellar parameters.")
    ap.add_argument("--param-cols", default="teff,logg,feh",
                    help="stellar parameters for --cond-mode params (and for --require-params)")
    ap.add_argument("--require-params", action="store_true",
                    help="drop stars lacking any --param-cols. MUST be set for EVERY arm of a sweep "
                         "that includes `params`, or the arms are trained on different star sets and "
                         "the comparison is not apples-to-apples.")
    ap.add_argument("--min-medflux", type=float, default=0.0,
                    help="drop stars whose TRUE spectrum has median flux below this (0 = off). "
                         "GALAH ships ~1.3%% of stars with a failed continuum normalization (median "
                         "flux as low as 0.65 where it should be ~1). They are not hard stars, they "
                         "are broken ones: they dominate the pooled RMSE and std(z) (one star = 50%% "
                         "of sum z^2) and they are 12x enriched among APOGEE-present cool giants, "
                         "which is what faked the 'cool-giant underfit' that v2 chased. 0.90 gates "
                         "them from train, val AND test.")
    ap.add_argument("--train-frac", type=float, default=1.0,
                    help="LOW-DATA REGIME: keep this fraction of the TRAIN split (val and test "
                         "are NEVER touched, so every point of a size sweep is scored on the "
                         "identical stars). The subset is drawn with --train-seed, which is "
                         "INDEPENDENT of --cond-mode, so all arms at a given fraction see the "
                         "SAME stars -- that is what makes the arm gap attributable to "
                         "conditioning rather than to which stars each arm happened to get. "
                         "1.0 = off = bit-identical to before.")
    ap.add_argument("--train-seed", type=int, default=12345,
                    help="seed for the --train-frac subset. Keep it FIXED across arms; vary it "
                         "only to measure subset-draw noise at a given fraction.")
    ap.add_argument("--data-dir", type=Path, default=None, help="override the (x,c) dir (smoke tests)")
    ap.add_argument("--cond-file", default="cond.npy",
                    help="conditioning file in the data dir. 'cond.npy' is the legacy layout that "
                         "MEAN-POOLS the residual tokens across modalities; 'cond_concat.npy' "
                         "(build_flow_cond.py) concatenates them per modality, as every probe and "
                         "fine-tune in this repo does. Same stars, same order, same split.")
    a = ap.parse_args()
    DATA = a.data_dir or RUN / f"flow_{a.target}"
    a.ckpt = a.ckpt or DATA / f"flow{a.tag}.pt"
    a.eval_out = DATA / f"flow_eval{a.tag}.npz"
    # Echo what THIS process resolved, not what the caller intended. The two disagreed
    # silently for three sweeps.
    print(f"[flow] DATA = {DATA}", flush=True)
    print(f"[flow] ckpt = {a.ckpt}", flush=True)
    print(f"[flow] eval = {a.eval_out}", flush=True)
    # HARD GUARD. If the caller declared an encoder, every path this process touches
    # must live under it. A printed path that nobody checks is what let 132492-501
    # train the old encoder under the new encoder's banner.
    env_run = os.environ.get("FLOW_RUN_DIR")
    if env_run:
        env_run = Path(env_run).resolve()
        for name, p in (("DATA", DATA), ("ckpt", a.ckpt), ("eval_out", a.eval_out),
                        ("RUN", RUN)):
            if env_run not in Path(p).resolve().parents and Path(p).resolve() != env_run:
                raise SystemExit(
                    f"[flow] FATAL: FLOW_RUN_DIR={env_run} but {name} resolves to "
                    f"{Path(p).resolve()}.\n"
                    "  Refusing to read or write outside the declared encoder.")
        print(f"[flow] guard OK: every path is under {env_run}", flush=True)

    torch.manual_seed(SEED); np.random.seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    flux, err, valid, cond, meta = load_all(DATA, a.cond_file)
    NPIX = flux.shape[1]
    assert NPIX % PATCH == 0, f"npix {NPIX} not divisible by patch {PATCH}"
    sp = meta["split"].to_numpy()
    tr, va, te = (np.where(sp == s)[0] for s in ("train", "val", "test"))

    # --- data-quality gate (see --min-medflux). Applied to every split, so the gate can never
    # flatter the test set relative to what the model was trained on.
    if a.min_medflux > 0:
        med = np.array([np.median(flux[j].astype(np.float32)[valid[j]]) if valid[j].any() else 0.0
                        for j in range(flux.shape[0])], np.float32)
        ok = med >= a.min_medflux
        drop = {s: int((~ok[i]).sum()) for s, i in zip(("train", "val", "test"), (tr, va, te))}
        tr, va, te = (i[ok[i]] for i in (tr, va, te))
        print(f"[gate] median-flux >= {a.min_medflux}: dropped {drop} broken-continuum stars")

    # --- stellar parameters: needed as the conditioning for `params`, and as a GATE for every arm
    # of a sweep containing it (same star set in all arms or the R2 gap is not attributable).
    PAR = None
    pcols = [c.strip() for c in a.param_cols.split(",") if c.strip()]
    if a.cond_mode in ("params", "both") or a.require_params:
        P = load_params(a.target, meta["gaia_source_id"].to_numpy(), pcols)
        okp = np.isfinite(P).all(1)
        if a.require_params:
            drop = {s: int((~okp[i]).sum()) for s, i in zip(("train", "val", "test"), (tr, va, te))}
            tr, va, te = (i[okp[i]] for i in (tr, va, te))
            print(f"[gate] native {pcols} present: dropped {drop} stars")
        # Standardize on TRAIN only; a NaN that survived (no --require-params) then parks at the
        # mean. nanmean/nanstd, NOT mean/std: the missing rows are a ~0.2% minority, but a single
        # NaN makes the plain mean NaN, which makes (P-mu)/sd NaN for EVERY star, which nan_to_num
        # silently turns into an all-zero block -- i.e. the params arm trains as the unconditional
        # one and quietly reports a null. That is exactly what run 103722/103723 did.
        mu = np.nanmean(P[tr], 0, keepdims=True)
        sd = np.nanstd(P[tr], 0, keepdims=True) + 1e-6
        PAR = np.nan_to_num((P - mu) / sd, nan=0.0).astype(np.float32)
        print(f"[params] {pcols} standardized on train; block {PAR.shape}; "
              f"missing {int((~okp).sum())}/{len(okp)} imputed to the train mean; "
              f"train std {np.round(PAR[tr].std(0), 3)}")

    # --- LOW-DATA REGIME. Subsample the TRAIN split only, AFTER every gate, so the
    # star set being thinned is exactly the one all arms share. `tr_full` is kept
    # because two references MUST stay tied to the full split or a size sweep is
    # silently non-comparable across its own points:
    #   * FLUX_SCALE — the t=0/t=1 scaling. Re-measuring it per size would make each
    #     point train on a different target normalisation.
    #   * the global-mean spectrum — the ZERO-INFORMATION REFERENCE that every R2 in
    #     this script is computed against. It is estimated from 5,000 train stars, so
    #     at train_frac 0.02 (2.5k stars) the reference itself would move and R2 would
    #     no longer mean the same thing at different sizes. That is the whole metric.
    # Both are train-only information either way, so nothing leaks.
    tr_full = tr
    if a.train_frac < 1.0:
        n_keep = max(int(round(len(tr) * a.train_frac)), 2)
        tr = np.sort(np.random.default_rng(a.train_seed).choice(
            tr, n_keep, replace=False))
        print(f"[lowdata] train_frac={a.train_frac} seed={a.train_seed}: "
              f"{len(tr_full):,} -> {len(tr):,} train stars "
              f"(val {len(va):,} and test {len(te):,} UNCHANGED)")

    cond_full = cond                      # baselines always live in the REAL c-space
    cond = apply_cond_mode(cond, a.cond_mode, PAR)
    nzc = int((np.abs(cond[tr]).sum(0) > 0).sum())
    print(f"[data] {a.target}: train {len(tr):,}  val {len(va):,}  test {len(te):,}  "
          f"npix {NPIX}  cond {cond.shape[1]} (mode={a.cond_mode}, nonzero cols {nzc})")
    # An all-zero c is the RIGHT answer for `none` and a silent catastrophe for every other arm:
    # the run completes, the loss curve looks plausible, and it reports the unconditional null
    # under the wrong name. Refuse to burn a GPU on it.
    if a.cond_mode != "none" and nzc == 0:
        raise SystemExit(f"[fatal] cond-mode={a.cond_mode} produced an ALL-ZERO conditioning "
                         f"vector -- this arm would be identical to `none`. Check the params join.")

    # Measured on the FULL train split (tr_full), never the --train-frac subset — see
    # the low-data note above. Identical to the old behaviour when train_frac == 1.0.
    rs = np.random.default_rng(SEED).choice(tr_full, min(2000, len(tr_full)), replace=False)
    _s = np.concatenate([(flux[j].astype(np.float32) - 1.0)[valid[j]] for j in rs])
    FLUX_SCALE = float(_s.std())
    print(f"[data] measured FLUX_SCALE = {FLUX_SCALE:.4f} (std of flux-1 over valid px)")

    model = FlowDiT(cond.shape[1], NPIX, d=a.dim, depth=a.depth).to(dev)
    print(f"[model] {sum(p.numel() for p in model.parameters())/1e6:.1f}M params")

    if not a.eval_only:
        W = structure_weights(flux, err, valid, tr, a.tail_weight) if a.tail_weight > 0 else None
        mk = lambda i, sh, w: torch.utils.data.DataLoader(
            Spectra(i, flux, valid, cond, FLUX_SCALE, weights=w), batch_size=a.batch_size,
            shuffle=sh, num_workers=4, pin_memory=True, persistent_workers=True, drop_last=sh)
        best = train(model, mk(tr, True, W), mk(va, False, None), dev, a.epochs, a.lr, a.ckpt,
                     FLUX_SCALE, patience=a.patience)
        print(f"[train] best val {best:.4f} -> {a.ckpt}")

    _ck = torch.load(a.ckpt, map_location=dev)
    model.load_state_dict(_ck["model"]); model.eval()
    FLUX_SCALE = float(_ck.get("scale", FLUX_SCALE))   # eval-only must reuse the training scale

    # ------------------------------------------------------------------ evaluation
    rng = np.random.default_rng(SEED)
    te_s = te[rng.choice(len(te), min(a.n_test, len(te)), replace=False)]
    Xt = np.stack([flux[j].astype(np.float32) for j in te_s])
    Et = np.stack([err[j].astype(np.float32) for j in te_s])
    Vt = np.stack([valid[j] for j in te_s])

    # --- flow: S samples per star -> per-pixel mean and spread
    mean, m2 = flow_mean_std(model, cond[te_s], Vt, dev, a.n_samples, a.steps, a.guidance, FLUX_SCALE)

    # --- calibration temperature tau, fit on VAL (honest: never on test). tau*sigma has std(z)=1.
    tau = 1.0
    if a.cal_val > 0:
        va_s = va[rng.choice(len(va), min(a.cal_val, len(va)), replace=False)]
        Vv = np.stack([valid[j] for j in va_s]); Ev = np.stack([err[j].astype(np.float32) for j in va_s])
        Xv = np.stack([flux[j].astype(np.float32) for j in va_s])
        mv, m2v = flow_mean_std(model, cond[va_s], Vv, dev, a.n_samples, a.steps, a.guidance, FLUX_SCALE)
        zv = ((Xv - mv) / np.sqrt(m2v ** 2 + Ev ** 2 + 1e-12))[Vv]
        zv = zv[np.isfinite(zv)]
        tau = float(zv.std())
        print(f"[cal] tau (val std(z)) = {tau:.3f}; reporting test calibration with sigma*tau")

    np.savez_compressed(a.eval_out, gaia=meta["gaia_source_id"].to_numpy()[te_s],
                        true=Xt.astype(np.float16), mean=mean.astype(np.float16),
                        sigma=m2.astype(np.float16), err=Et.astype(np.float16), valid=Vt,
                        tau=np.float32(tau))

    # --- baselines. Always fit in the REAL c-space (cond_full), never the ablated one: they are a
    # fixed reference the flow arms are scored against, not competitors that get ablated too.
    from sklearn.neighbors import NearestNeighbors
    nn_ = NearestNeighbors(n_neighbors=16).fit(cond_full[tr])
    d, i = nn_.kneighbors(cond_full[te_s])
    retr = np.stack([flux[tr[i[k, 0]]].astype(np.float32) for k in range(len(te_s))])
    cmean = np.stack([np.mean([flux[tr[j]].astype(np.float32) for j in i[k]], 0)
                      for k in range(len(te_s))])

    # THE zero-information reference: the masked global mean spectrum of the train split. Every
    # arm is scored as variance explained about it, so "how much do the multimodal tokens buy"
    # reads straight off R2 -- and an unconditional flow, which can do no better than reproduce
    # this spectrum, should land at R2 ~ 0. Without it, a flow RMSE is a number with no scale.
    # tr_full, NOT tr: this is the fixed reference every R2 is measured against, so it
    # must not move with --train-frac (see the low-data note above).
    gm_i = np.random.default_rng(SEED).choice(tr_full, min(5000, len(tr_full)), replace=False)
    num = np.zeros(NPIX, np.float64); den = np.zeros(NPIX, np.float64)
    for j in gm_i:
        v = valid[j]
        num[v] += flux[j].astype(np.float32)[v]; den[v] += 1
    gmean = np.where(den > 0, num / np.maximum(den, 1), 1.0).astype(np.float32)
    gmean = np.broadcast_to(gmean, Xt.shape)

    # Boolean-index, never multiply: invalid pixels can hold inf and inf*0 = nan.
    def mse(p):
        return float((((p - Xt)[Vt]) ** 2).mean())
    med_err = float(np.sqrt((Et[Vt] ** 2).mean()))
    mse_gm = mse(gmean)
    print(f"\n[eval] masked RMSE against the true spectrum   (cond-mode = {a.cond_mode})")
    print(f"  {'model':28} {'RMSE':>8} {'/floor':>7} {'R2 vs global mean':>18}")
    print(f"  {'observational noise floor':28} {med_err:>8.5f} {1.0:>6.2f}x")
    for nm, p in [(f"flow (mean of {a.n_samples})", mean), ("global mean spectrum", gmean),
                  ("NN retrieval (k=1)", retr), ("conditional mean (k=16)", cmean)]:
        m = mse(p)
        print(f"  {nm:28} {m**0.5:>8.5f} {m**0.5/med_err:>6.2f}x {1 - m/mse_gm:>17.3f}")
    print("  NOTE: RMSE is NOT the metric that decides this. It structurally rewards a smoothed\n"
          "  conditional mean and penalizes any sample carrying honest noise, so `condmean` will\n"
          "  tend to 'win' and `retrieval` (a real spectrum, with real noise) to 'lose'. The\n"
          "  comparisons that matter are R2-vs-global-mean across cond-modes, the calibration\n"
          "  below, and the line-level test.")

    # --- robust view. The pooled RMSE above is a mean over ~10^7 pixels and is dominated by a
    # handful of pathological stars (on GALAH v2, ONE star carried 19% of the pooled squared error
    # and 50% of sum z^2). The per-star median is what "a typical star" actually gets.
    ps = np.array([float(np.sqrt((((mean[k] - Xt[k])[Vt[k]]) ** 2).mean()) /
                         max(np.sqrt((Et[k][Vt[k]] ** 2).mean()), 1e-8)) for k in range(len(te_s))])
    o = np.argsort(-np.array([float((((mean[k] - Xt[k])[Vt[k]]) ** 2).sum()) for k in range(len(te_s))]))
    keep = np.ones(len(te_s), bool); keep[o[: max(1, int(0.01 * len(te_s)))]] = False
    rt = float(np.sqrt((((mean[keep] - Xt[keep])[Vt[keep]]) ** 2).mean()))
    ft = float(np.sqrt((Et[keep][Vt[keep]] ** 2).mean()))
    print(f"\n[eval] robust: MEDIAN per-star RMSE/floor = {np.median(ps):.2f}x "
          f"(pooled {mse(mean)**0.5/med_err:.2f}x); per-star pctiles "
          f"{np.round(np.percentile(ps, [5, 25, 50, 75, 95]), 2)}")
    print(f"[eval] pooled with the worst 1% of stars trimmed: {rt/ft:.2f}x")

    # --- calibration: is the model's spread honest? z = (true - mean)/sqrt(sigma^2 + err^2)
    z = (Xt - mean) / np.sqrt(m2 ** 2 + Et ** 2 + 1e-12)
    zz = z[Vt]; zz = zz[np.isfinite(zz)]
    cov = float((np.abs(zz) < 1.96).mean())
    mad = float(1.4826 * np.median(np.abs(zz - np.median(zz))))
    print(f"\n[eval] calibration: std(z) = {zz.std():.3f} (want 1.0), "
          f"|z|<1.96 covers {cov:.3f} (want 0.95)")
    # std(z) is NOT robust: a single broken spectrum moves it by ~0.5. The MAD scale is the one to
    # believe, and the two disagreeing IS the diagnostic (it means outliers, not miscalibration).
    print(f"[eval] robust scale of z (1.4826*MAD) = {mad:.3f}  -- if this is << std(z), the "
          f"calibration number is being set by a few broken stars, not by the model")
    if a.cal_val > 0:
        zc = zz / tau
        print(f"[eval] recalibrated (sigma*tau, tau={tau:.3f}): std(z) = {zc.std():.3f}, "
              f"|z|<1.96 covers {float((np.abs(zc)<1.96).mean()):.3f}")
    print(f"[eval] median sigma_model {np.median(m2[Vt]):.5f} vs sigma_obs "
          f"{np.median(Et[Vt]):.5f}  -> irreducible frac "
          f"{np.median(np.clip(m2[Vt]**2 - Et[Vt]**2, 0, None))**0.5 / np.median(Et[Vt]):.2f}x noise")

    # --- per-conditioning-stratum eval: does the cool-giant (APOGEE-present) gap close? ---
    pres = apogee_presence(meta["gaia_source_id"].to_numpy()[te_s])
    if pres is not None:
        apo, lam = pres
        print("\n[eval] per stratum. Read the MEDIAN column, not the pooled one: the pooled ratio "
              "is what\n       faked the 'APOGEE-present cool giants are underfit' story (2.13x "
              "pooled, 1.11x median\n       -- 20 broken-continuum stars, 12x enriched in that "
              "stratum, were doing all the work).")
        print(f"  {'stratum':18} {'n':>5} {'RMSE':>8} {'floor':>8} {'pooled':>7} {'MEDIAN':>7} "
              f"{'std(z)':>7} {'MADz':>6}")
        for name, sub in [("ALL", np.ones(len(te_s), bool)), ("APOGEE present", apo),
                          ("APOGEE absent", ~apo), ("apo-abs +LAMOST", (~apo) & lam)]:
            if sub.sum() < 20:
                continue
            V = Vt[sub]
            rm = float(np.sqrt((((mean[sub] - Xt[sub])[V]) ** 2).mean()))
            fl = float(np.sqrt((Et[sub][V] ** 2).mean()))
            zs = ((Xt[sub] - mean[sub]) / np.sqrt(m2[sub] ** 2 + Et[sub] ** 2 + 1e-12))[V]
            zs = zs[np.isfinite(zs)]
            md = float(1.4826 * np.median(np.abs(zs - np.median(zs))))
            print(f"  {name:18} {int(sub.sum()):>5} {rm:>8.4f} {fl:>8.4f} "
                  f"{rm/fl:>6.2f}x {np.median(ps[sub]):>6.2f}x {zs.std():>7.2f} {md:>6.2f}")

    print(f"\nartifacts -> {a.eval_out}")


if __name__ == "__main__":
    main()
