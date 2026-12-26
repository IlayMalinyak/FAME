"""Train the FAME Kepler encoder and CausalFM on the NP's mimic training stars; extract frozen features for probe.py.

Model classes are imported unmodified from the repository root (nn/). Configs, losses, optimizers and input
channels follow the runs they come from; only the data source differs (the NP's GPU-resident mimic flux, random
windows sampled on the GPU) and the channels are computed in torch instead of numpy:

fame    configs/kepler_activity_v2_newprot.yaml (the FAME encoder): two random 450-d crops of a star, DualFormer duality
        + covariance (SSL), plus 0.5 quantile regression on Prot, logg, Kp when --sup. Dropped: the two activity-proxy
        channels (they need a per-star reference period, which here would be the true one) and the Prot_ci_width meta.
causal  configs/kepler_quarter_causalfm_ssl.yaml (CausalFM, latent_causal_noattn, no stem): fixed 90-d chunks of the
        same grid; anchor (star a, chunk i), positive (a, j != i), negative (b, i); NT-Xent per branch + reconstruction.

Relative flux is put on one constant level F0 (both pipelines saw PDCSAP e-/s; the level enters their FFT channel).

torchrun --nproc_per_node=N lcenc.py --kind fame --name fame_ssl --steps 150000
python lcenc.py --kind causal --name causal --steps 2000 --hours 0.2      # also a smoke test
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
import torch.distributed as dist
import torch.nn.functional as F
from data import N_T, ROOT, load, load_series

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from nn.astroconf import Astroconformer  # noqa: E402
from nn.causal_models import LatentCausalV2HeavyNoAttn  # noqa: E402
from nn.lc_models import DualFormerSimSiam  # noqa: E402
from nn.models import CNNEncoder, DoubleInputRegressor  # noqa: E402
from nn.Modules.conformer import ConformerEncoder  # noqa: E402
from nn.Modules.mhsa_pro import RotaryEmbedding  # noqa: E402
from nn.utils import init_model  # noqa: E402
from util.utils import Container  # noqa: E402

F0 = 3e4  # e-/s, a Kp ~ 14 star
FAME_LEN = 21600  # 450 d
Q_LEN, N_Q = 4320, 11  # 90-d chunks, same grid for every star
SUP = ["Period", "logg", "Kp"]
SUP_BOUNDS = [(0, 70), (0, 5), (9, 16)]  # FAME scales labels to [0, 1] by fixed bounds; Kp stands in for kmag_abs

FAME = {
    "DoubleInputRegressor": dict(encoder_only=True, stacked_input=True, in_channels=4, load_checkpoint=False, output_dim=3, num_quantiles=5,
                                 dropout_p=0.3, checkpoint_path="", num_cls=0, acf_length=0, projector_dim=1024, feature_dim=1024),
    "DualFormerLC": dict(embed_dim=512, num_layers=6, num_heads=8, ffn_dim=2048, dropout=0.1, attention_dropout=0.1, pooling="mean",
                         use_cls_token=False, activation="gelu", use_positional_encoding=True, attention_type="cross", output_dim=3,
                         num_quantiles=5, predict_both_views=True, backbone_dim=1024, use_meta=False, num_cls=0, load_checkpoint=False,
                         prediction_labels=SUP, meta_labels=[]),
    "CNNEncoder": dict(in_channels=2, num_layers=6, stride=1, encoder_dims=[32, 64, 128, 256, 512, 1024], kernel_size=3, dropout_p=0.3,
                       output_dim=2, beta=1, activation="silu", load_checkpoint=False, sine_w0=1.0, avg_output=False, use_skip_connection=False),
    "Conformer": dict(encoder=["mhsa_pro"], timeshift=False, num_layers=1, encoder_dim=1024, num_heads=8, kernel_size=3, dropout_p=0.2,
                      norm="postnorm", deepnorm=True),
    "AstroConformer": dict(in_channels=2, encoder=["mhsa_pro", "conv", "ffn"], timeshift=False, num_layers=5, num_decoder_layers=6, stride=49,
                           encoder_dim=1024, decoder_dim=128, num_heads=8, kernel_size=3, dropout_p=0.3, output_dim=2, encoder_only=True,
                           avg_output=False, norm="postnorm", deepnorm=True, beta=0.913, load_checkpoint=False, use_time_embedding=False,
                           use_continuous_rope=True, sequence_scale=1.0),
}
CAUSAL = {
    "Data": dict(output_dim=1, num_quantiles=1, num_cls=N_Q),
    "DoubleInputRegressor": dict(encoder_only=True, stacked_input=True, in_channels=4, output_dim=1, num_quantiles=1, acf_length=0,
                                 projector_dim=304, feature_dim=304, load_checkpoint=False, num_cls=0, dropout_p=0.2),
    "CNNEncoder": dict(activation="gelu", avg_output=False, backbone="cnn", dropout_p=0.1, encoder_dims=[38, 76, 152, 304], in_channels=2,
                       kernel_size=3, num_layers=4, output_dim=304, stride=1),
    "AstroConformer": dict(avg_output=False, beta=0.913, decoder_dim=128, deepnorm=True, dropout_p=0.2, encoder=["mhsa_pro", "conv", "ffn"],
                           encoder_dim=304, encoder_only=True, in_channels=2, kernel_size=3, load_checkpoint=False, norm="postnorm",
                           num_decoder_layers=6, num_heads=4, num_layers=5, output_dim=304, sequence_scale=1.0, stride=4, timeshift=False,
                           use_continuous_rope=True, use_time_embedding=True),
    "Conformer": dict(dropout_p=0.1, encoder=["mhsa_pro", "conv", "ffn"], encoder_dim=304, kernel_size=15, norm="postnorm", num_heads=4,
                      num_layers=4, timeshift=False),
    "LatentCausal": dict(use_stem=False, stem_channels=16, stem_hidden=32, latent_decoder_hidden=128),
    "Loss": dict(objective="simclr", lambda_reconstruction=1.0, lambda_simclr=1.0, simclr_temperature=0.5, simclr_proj_hidden=256,
                 simclr_proj_dim=128, lambda_duality=0.0, lambda_var=0.0, lambda_cov=0.0, lambda_reg=1.0),
}
OPT = {"fame": dict(cls=torch.optim.Adam, lr=4e-5, weight_decay=1e-6, clip=None, batch=64),
       "causal": dict(cls=torch.optim.AdamW, lr=1e-4, weight_decay=1e-4, clip=1.0, batch=16)}


# ---- input channels (torch versions of the MultiDESA numpy transforms) ----

def smooth(x, w):
    """scipy savgol_filter(x, w, 1, mode='mirror') along the last axis = a w-point moving average with mirrored edges."""
    return F.avg_pool1d(F.pad(x[:, None], (w // 2, w // 2), mode="reflect"), w, 1)[:, 0]


def median(x):
    """np.nanmedian: the mean of the two middle values for an even count (torch.median returns the lower one)."""
    return x.nanquantile(0.5, -1, keepdim=True)


def zscore(x):
    return (x - x.mean(-1, keepdim=True)) / x.std(-1, unbiased=False, keepdim=True).clamp_min(1e-8)


def acf(x):
    """statsmodels acf(x, nlags=len(x)) (unadjusted), then z-scored, as transforms.ACF."""
    L = x.shape[-1]
    d = x - x.mean(-1, keepdim=True)
    n = 1 << math.ceil(math.log2(2 * L))
    f = torch.fft.rfft(d, n)
    r = torch.fft.irfft(f.real ** 2 + f.imag ** 2, n)[:, :L]
    return zscore(r / r[:, :1].clamp_min(1e-30))


def spectrum(x, log):
    """|rFFT| (log1p if log), linearly interpolated to the input length (np.interp on a linspace grid)."""
    p = torch.fft.rfft(x).abs()
    p = p.log1p() if log else p
    return F.interpolate(p[:, None], size=x.shape[-1], mode="linear", align_corners=True)[:, 0]


def fame_channels(rel):
    """rel [B, 21600] -> [B, 4, 21600]: flux std-normalized, flux / median, ACF, Lomb-Scargle (MovingAvg(25) first).
    On a uniform grid LombScargle takes its 'fft_uniform' branch: |rFFT| of the 1-d-smoothed z-scored flux."""
    x = smooth(F0 * (1 + rel.double()), 25)  # float64 as numpy: the F0 level makes the FFT ill-conditioned in float32
    s = zscore(smooth(x, 49))
    return torch.stack([zscore(x), x / median(x), acf(s), spectrum(s, log=False)], 1).float()


def sigma_clip(x, upper=3.0, lower=10.0, iters=3):
    """transforms.SigmaClip with the CausalFM dataset defaults: MAD sigma, outliers replaced by the median of the rest."""
    keep = torch.ones_like(x, dtype=torch.bool)
    for _ in range(iters):
        v = torch.where(keep, x, torch.nan)
        med = median(v)
        sig = 1.4826 * median((v - med).abs())
        keep &= ~((x > med + upper * sig) | (x < med - lower * sig)) | (sig == 0)
    med = median(torch.where(keep, x, torch.nan))
    return torch.where(keep, x, med)


def causal_channels(rel):
    """rel [B, 4320] -> [B, 4, 4320]: flux std-normalized, flux / median - 1, ACF, log1p |FFT| (no smoothing)."""
    x = sigma_clip(F0 * (1 + rel.double()))
    return torch.stack([zscore(x), x / median(x) - 1, acf(x), spectrum(x, log=True)], 1).float()


# ---- models ----

def build(kind):
    if kind == "causal":
        return LatentCausalV2HeavyNoAttn(CAUSAL)
    c = {k: Container(**v) for k, v in FAME.items()}  # kepler.py get_model, ssl_method 'dualformer'
    astro = init_model(Astroconformer(c["AstroConformer"]), c["AstroConformer"])
    rope = RotaryEmbedding(int(c["Conformer"].encoder_dim // c["Conformer"].num_heads * 0.5))
    backbone = DoubleInputRegressor(CNNEncoder(c["CNNEncoder"]), astro, c["DoubleInputRegressor"], mixer=ConformerEncoder(c["Conformer"]), rope=rope)
    return init_model(DualFormerSimSiam(backbone, c["DualFormerLC"]), c["DoubleInputRegressor"])


def off_diagonal(m):
    n = m.shape[0]
    return m.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


def fame_loss(out, y, alpha):
    """DualFormerTrainer: 0.5 (duality + cov) SSL, alpha * CQR quantile loss (duality_type 'quadratic', lambda_var 1)."""
    l, r = (out["proj1"] * out["emb1"]).sum(1), (out["emb2"] * out["proj2"]).sum(1)
    s1, s2 = (l.var(0) + 1e-4).sqrt(), (r.var(0) + 1e-4).sqrt()
    duality = ((l - r) ** 2).mean() + F.relu(1 - s1).mean() + F.relu(1 - s2).mean()
    p1, p2 = out["proj1"] - out["proj1"].mean(0), out["proj2"] - out["proj2"].mean(0)
    D, denom = p1.shape[1], max(p1.shape[0] - 1, 1)
    cov = sum(off_diagonal(a.T @ b / denom).pow(2).sum() / D for a, b in ((p1, p1), (p2, p2), (p1, p2)))
    ssl = 0.5 * (duality + cov)
    if alpha == 0:
        return ssl, {"duality": duality.item(), "cov": cov.item()}
    q = torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9], device=y.device)
    e = y[..., None] - out["regression"].float()
    reg = torch.maximum((q - 1) * e, q * e).nan_to_num(0).mean()
    return alpha * reg + (1 - alpha) * ssl, {"duality": duality.item(), "cov": cov.item(), "reg": reg.item()}


# ---- training ----

def sample_fame(flux, y, B, gen):
    dev = flux.device
    star = torch.randint(0, flux.shape[0], (B,), device=dev, generator=gen)
    s = torch.randint(0, N_T - FAME_LEN + 1, (2, B), device=dev, generator=gen)
    ar = torch.arange(FAME_LEN, device=dev)
    return flux[star[:, None], s[0][:, None] + ar], flux[star[:, None], s[1][:, None] + ar], y[star]


def sample_causal(flux, B, gen):
    dev = flux.device
    n = flux.shape[0]
    a = torch.randint(0, n, (B,), device=dev, generator=gen)
    b = (a + torch.randint(1, n, (B,), device=dev, generator=gen)) % n
    qa = torch.randint(0, N_Q, (B,), device=dev, generator=gen)
    qp = (qa + torch.randint(1, N_Q, (B,), device=dev, generator=gen)) % N_Q
    ar = torch.arange(Q_LEN, device=dev)
    cut = lambda s, q: flux[s[:, None], q[:, None] * Q_LEN + ar]
    return cut(a, qa), cut(a, qp), cut(b, qa)


def sup_labels(meta, rows):
    props = pd.read_csv(f"{ROOT}/simulation_properties.csv", usecols=SUP).loc[meta.sim_id.to_numpy()[rows]]
    return np.stack([(props[c].to_numpy() - lo) / (hi - lo) for c, (lo, hi) in zip(SUP, SUP_BOUNDS)], 1).astype(np.float32)


def train(a):
    ddp = "LOCAL_RANK" in os.environ
    rank = int(os.environ.get("LOCAL_RANK", 0))
    if ddp:
        dist.init_process_group("nccl")
    dev = f"cuda:{rank}"
    torch.cuda.set_device(dev)
    torch.manual_seed(0)
    o = OPT[a.kind]
    B = a.batch or o["batch"]
    run = f"{HERE}/runs/{a.name}"
    os.makedirs(run, exist_ok=True)
    _, meta, _ = load()
    tr = np.sort(np.flatnonzero((meta.split == "train").to_numpy() & meta.has_mimic.to_numpy()))
    flux = torch.tensor(np.asarray(load_series("mimic")[0][tr]), device=dev)
    y = torch.tensor(sup_labels(meta, tr), device=dev)
    model = build(a.kind).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    opt = o["cls"](model.parameters(), lr=o["lr"], weight_decay=o["weight_decay"])
    gen = torch.Generator(device=dev).manual_seed(1000 + rank)
    first = 1
    if os.path.exists(f"{run}/ckpt.pt"):
        ck = torch.load(f"{run}/ckpt.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); gen.set_state(ck["gen"][rank].cpu())
        first = ck["step"] + 1
    net = torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank], find_unused_parameters=True) if ddp else model
    world = dist.get_world_size() if ddp else 1
    if rank == 0:
        json.dump({**vars(a), "n_params": n_par, "n_train_stars": len(tr), "batch_per_gpu": B, "world": world}, open(f"{run}/config.json", "w"), indent=1)
        log = open(f"{run}/train.log", "a")
        print(f"{a.kind}: {n_par / 1e6:.1f} M params, {len(tr)} stars, batch {B} x {world} GPUs, from step {first}", flush=True)
    t0, acc, n_acc, step = time.time(), {}, 0, first - 1

    def save(step):
        gens = [torch.empty_like(gen.get_state()) for _ in range(world)] if ddp else None
        if ddp:
            dist.all_gather(gens, gen.get_state().to(dev))
        if rank == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                        "gen": [g.cpu() for g in gens] if ddp else [gen.get_state()]}, f"{run}/ckpt.tmp")
            os.replace(f"{run}/ckpt.tmp", f"{run}/ckpt.pt")

    for step in range(first, a.steps + 1):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if a.kind == "fame":
                v1, v2, yb = sample_fame(flux, y, B, gen)
                loss, parts = fame_loss(net(fame_channels(v1), fame_channels(v2)), yb, 0.5 if a.sup else 0.0)
            else:
                an, po, ne = sample_causal(flux, B, gen)
                out = net(causal_channels(an), physical=causal_channels(po), instrumental=causal_channels(ne))
                loss, parts = out["loss"], {}
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if o["clip"]:
            torch.nn.utils.clip_grad_norm_(model.parameters(), o["clip"])
        opt.step()
        for k, v in {"loss": loss.item(), **parts}.items():
            acc[k] = acc.get(k, 0) + v
        n_acc += 1
        if step % 100 == 0 and rank == 0:
            msg = f"step {step} " + " ".join(f"{k} {v / n_acc:.4f}" for k, v in acc.items()) + f" {time.time() - t0:.0f}s {torch.cuda.max_memory_allocated() / 2**30:.1f}GB"
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
            acc, n_acc = {}, 0
        stop = torch.tensor(float(time.time() - t0 > a.hours * 3600), device=dev)
        if ddp:
            dist.all_reduce(stop)
        if step % a.ckpt_every == 0 or stop:
            save(step)
        if stop:
            break
    if step >= a.steps:
        save(step)
        if rank == 0:
            torch.save(model.state_dict(), f"{run}/model.pt")
    if ddp:
        dist.destroy_process_group()


# ---- frozen features ----

@torch.no_grad()
def features(kind, run, flux, rows, dev="cuda", bs=16):
    """FAME: per-star mean over two fixed crops (0 and the last 450 d) of the backbone's pooled mixer tokens [1024] and the
    DualFormer embedding 0.5 (emb1 + emb2) [512] (the FAME downstream feature). CausalFM: z_phys, z_inst [304 each],
    averaged over the 11 chunks."""
    model = build(kind).to(dev).eval()
    model.load_state_dict(torch.load(f"{HERE}/runs/{run}/model.pt", map_location=dev))
    out = {}
    for i in range(0, len(rows), bs):
        x = torch.tensor(np.asarray(flux[rows[i:i + bs]]), device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if kind == "fame":
                c1, c2 = fame_channels(x[:, :FAME_LEN]), fame_channels(x[:, -FAME_LEN:])
                o = model(c1, c2)
                r = {"backbone": 0.5 * (model.backbone(c1)[0] + model.backbone(c2)[0]), "emb": 0.5 * (o["emb1"] + o["emb2"])}
            else:
                c = causal_channels(x[:, :N_Q * Q_LEN].reshape(-1, Q_LEN))
                pool = lambda enc: enc(c)[0].view(len(x), N_Q, -1).mean(1)
                zp, zi = pool(model.physics_encoder), pool(model.instrument_encoder)
                r = {"z_phys": zp, "z_inst": zi, "z_both": torch.cat([zp, zi], 1)}
        for k, v in r.items():
            out.setdefault(k, []).append(v.float().cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["fame", "causal"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--sup", action="store_true", help="fame: add the 0.5 quantile regression on Prot, logg, Kp")
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--batch", type=int, default=0, help="per GPU; 0 = the paper's (fame 64, causal 16)")
    ap.add_argument("--hours", type=float, default=23.5, help="checkpoint and stop after this wall time (rerun to resume)")
    ap.add_argument("--ckpt_every", type=int, default=2000)
    train(ap.parse_args())


if __name__ == "__main__":
    main()
