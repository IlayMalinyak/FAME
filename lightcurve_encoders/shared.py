"""How much information light-curve embeddings share with simulated spectra (LAMOST, APOGEE), per encoder.

Spectra (python shared.py spec): one noiseless epoch per star in Dynamo/<SURVEY>/chunk_*.pqt. Two representations:
  pca  PCA-100 of log flux minus its mean (no encoder);
  vit  the CLS output of MultiDESA's trained SpectralViT (the checkpoints of the multimodal encoder caches), after
       blurring to the survey resolution, interpolating onto the real pixel grid, continuum-normalising APOGEE (real
       inputs are ASPCAP-normalised) and MultiDESA's GeneralSpectrumPreprocessor with the training arguments.
'noisy' adds Gaussian noise with S/N set by Kp, to recreate the real brightness confound (LC noise and spectral S/N
both follow magnitude).

Scores (python shared.py score), on the light-curve features probe.py wrote (results/probe/feats_*.npz), same stars:
  - held-out CCA (fit on half the stars, scored on the other half, both sides PCA-100 first; scorecard.py S2):
    canonical correlations, n above 0.5, retrieval median rank / N (0 = own spectrum first, 0.5 = chance);
  - Delta_CA per oracle, and 'phys' with all physical labels jointly (only Kp counts as nuisance), the one to rank on (MultiDESA phase_diagram.estimate_phase_direct, copied unmodified): weakest label-carrying
    canonical correlation / strongest non-label one; > 1 means no shared nuisance direction beats the physics ones;
  - what the 10 strongest held-out shared directions carry: R2 of each true label from the LC-side variate.
"""
import glob
import os
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import yaml
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
from sklearn.decomposition import PCA
from data import ROOT, load

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from multimodal_alignment.alignment.phase_diagram import estimate_phase_direct  # noqa: E402
from nn.spectra_models import SpectralViT  # noqa: E402
from transforms.transforms import GeneralSpectrumPreprocessor  # noqa: E402
from util.utils import Container  # noqa: E402

OUT = f"{HERE}/results/shared"
SURVEYS = {"LAMOST": (50.0, 14.0), "APOGEE": (100.0, 12.0)}  # (S/N per pixel, at Kp); shortcut: Kp stands in for G / H
MDESA = os.path.dirname(HERE)
VIT = {  # survey: (config, resolving power, real pixel grid, fine log step, preprocessor sections, continuum-normalise first)
    "APOGEE": ("apogee.yaml", 22500, 10 ** (4.179 + 6e-6 * np.arange(8575)), 2e-6, [(15140, 15800), (15850, 16410), (16470, 16960)], True),
    "LAMOST": ("lamost.yaml", 1800, 10 ** (np.log10(3699.9863) + 1e-4 * np.arange(3909)), 2e-5, [(3841, 5800), (5800, 8798)], False),
}
ORACLES = ["Teff", "logg", "FeH", "logP", "vsini", "Inclination", "spot", "logActivity", "Kp"]
PHYS = ORACLES[:-1]  # everything but brightness: Delta_CA 'phys' counts a direction as signal if it carries any of these
dev = "cuda" if torch.cuda.is_available() else "cpu"


def labels(ids):
    p = pd.read_csv(f"{ROOT}/simulation_properties.csv", usecols=["Teff", "logg", "FeH", "Period", "R", "Inclination", "Kp", "Spot Coverage pct", "Activity Rate"]).loc[ids]
    p["logP"] = np.log10(p.Period)
    p["spot"], p["logActivity"] = p["Spot Coverage pct"], np.log10(p["Activity Rate"])
    p["vsini"] = 2 * np.pi * p.R * 695700 * np.sin(p.Inclination) / (p.Period * 86400)  # km/s
    return p[ORACLES].reset_index(drop=True)


def air_to_vac(wv):
    """VALD3 / Piskunov air -> vacuum (Angstrom). Dynamo writes air wavelengths (spectra.py convert_to_air=True); survey
    pixels are in vacuum, ~4.4 A apart at 16000 A, i.e. ~20 APOGEE pixels."""
    s2 = (1e4 / wv) ** 2
    return wv * (1 + 8.336624212083e-5 + 2.408926869968e-2 / (130.1065924522 - s2) + 1.599740894897e-4 / (38.92568793293 - s2))


def observe(wv, F, survey, vac=True, blur=False):
    """Simulated flux [n, pix] -> flux on the survey's real pixel grid. Dynamo already applies the survey resolving power
    (star.conf spectra_resolutions, star.py:584); blur=True adds a Gaussian LSF at that R on top (only for checks)."""
    _, R, grid, step, _, _ = VIT[survey]
    wv = air_to_vac(wv) if vac else wv
    lo, hi = np.log10(max(wv[0], grid[0])), np.log10(min(wv[-1], grid[-1]))
    fine = np.arange(lo, hi, step)
    x = interp1d(np.log10(wv), F, axis=1, assume_sorted=True)(fine)
    if blur:
        x = gaussian_filter1d(x, 1 / (R * np.log(10)) / 2.355 / step, axis=1)
    g = grid[(grid >= 10 ** fine[0]) & (grid <= 10 ** fine[-1])]
    return g, interp1d(fine, x, axis=1, assume_sorted=True)(np.log10(g))


def continuum(wv, F, sections, deg=4, iters=5):
    """Divide each section by a polynomial fitted to its upper envelope (points below the fit are dropped each pass).
    shortcut: stands in for ASPCAP normalisation, which the APOGEE ViT saw; check its spectra look ASPCAP-like if results are odd."""
    out = F.copy()
    for a, b in sections:
        m = (wv >= a) & (wv <= b)
        t = (wv[m] - wv[m].mean()) / (np.ptp(wv[m]) / 2)
        for i in range(len(F)):
            y, keep = F[i, m], np.ones(m.sum(), bool)
            for _ in range(iters):
                c = np.polyval(np.polyfit(t[keep], y[keep], deg), t)
                keep = y >= c * 0.99
            out[i, m] = y / c
    return out


@torch.no_grad()
def vit_features(wv, F, survey, bs=64):
    cfg, _, _, _, sections, norm = VIT[survey]
    c = yaml.safe_load(os.path.expandvars(open(f"{MDESA}/configs/{cfg}").read()))
    margs = Container(**{**c["SpectralViT"], "load_checkpoint": False})
    model = SpectralViT(margs, transformer_args=Container(**c["Conformer"]))
    ckpt = os.path.expandvars(c["SpectralViT"]["checkpoint_path"])
    model.load_state_dict({k.replace("module.", ""): v for k, v in torch.load(ckpt, map_location="cpu").items()})
    model = model.to(dev).eval()
    if norm:
        F = continuum(wv, F, sections)
    pre = GeneralSpectrumPreprocessor(wavelength_sections=sections, rv_norm=False, plot_steps=False, resample=False, continuum_norm=not norm)
    L = margs.seq_len
    X = np.zeros((len(F), L), np.float32)
    for i, f in enumerate(F):
        x = np.nan_to_num(np.asarray(pre(f, info={"wavelength": wv})[0], np.float32).ravel())[:L]
        X[i, :len(x)] = x
    out = [model(torch.tensor(X[i:i + bs], device=dev))[2].float().cpu().numpy() for i in range(0, len(X), bs)]
    return np.concatenate(out)


def build_spectra():
    meta = load()[1]
    ids = np.sort(meta.sim_id[meta.has_mimic].to_numpy())
    kp = pd.read_csv(f"{ROOT}/simulation_properties.csv", usecols=["Kp"]).Kp.to_numpy()
    rng = np.random.default_rng(0)
    os.makedirs(OUT, exist_ok=True)
    for s, (snr0, kp0) in SURVEYS.items():
        rows = {}
        for f in sorted(glob.glob(f"{ROOT}/{s}/chunk_*.pqt")):
            if int(f.split("_")[-1][:-4]) > ids.max():
                continue
            t = pq.read_table(f, columns=["flux", "sim_id", "epoch"], filters=[("sim_id", "in", ids.tolist()), ("epoch", "=", 0)]).to_pandas()
            rows.update({k: g.flux.to_numpy() for k, g in t.groupby("sim_id")})
        have = np.array([i for i in ids if i in rows])
        F = np.stack([rows[i] for i in have])
        wv = pq.read_table(f"{ROOT}/{s}/chunk_0.pqt", columns=["wavelength", "sim_id"], filters=[("sim_id", "=", 0), ("epoch", "=", 0)]).column("wavelength").to_numpy()
        assert np.isfinite(F).all() and (F > 0).all(), f"{s}: non-positive or non-finite flux"
        snr = np.clip(snr0 * 10 ** (-0.2 * (kp[have] - kp0)), 5, 500)[:, None]
        for kind, X in (("clean", F), ("noisy", np.abs(F * (1 + rng.standard_normal(F.shape) / snr)))):
            L = np.log(X)
            L -= L.mean(1, keepdims=True)  # drops the absolute level (distance)
            Z = PCA(100, random_state=0).fit_transform(L).astype(np.float32)
            np.savez(f"{OUT}/spec_{s.lower()}pca_{kind}.npz", sim_id=have, feats=Z)
            print(f"{s} pca {kind}: {len(have)} stars, {F.shape[1]} pixels, median S/N {np.median(snr):.0f}", flush=True)
        if s != "LAMOST":  # the real-data APOGEE ViT does not read simulated H-band spectra (logg, FeH lost; Teff kept)
            continue
        g, O = observe(wv, F, s)
        for kind, X in (("clean", O), ("noisy", O * (1 + rng.standard_normal(O.shape) / snr))):
            np.savez(f"{OUT}/spec_{s.lower()}vit_{kind}.npz", sim_id=have, feats=vit_features(g, X, s))
            print(f"{s} vit {kind}: {len(g)} pixels on the real grid", flush=True)


def t64(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float64, device=dev)


def cca(xf, yf, xe, ye, k=64):
    """scorecard.py: regularised CCA fitted on (xf, yf); held-out variates of (xe, ye) scaled by the fitted
    correlation, and the held-out correlation of each of the first k pairs."""
    def whiten(z):
        mu = z.mean(0)
        c = (z - mu).T @ (z - mu) / len(z)
        c += 1e-3 * c.diagonal().mean() * torch.eye(len(c), device=dev, dtype=c.dtype)
        w, v = torch.linalg.eigh(c)
        return mu, v @ torch.diag(w.rsqrt()) @ v.T
    (mx, wx), (my, wy) = whiten(xf), whiten(yf)
    u, s, vt = torch.linalg.svd(wx @ ((xf - mx).T @ (yf - my) / len(xf)) @ wy)
    k = min(k, len(s))
    pu, pv = (xe - mx) @ wx @ u[:, :k], (ye - my) @ wy @ vt.T[:, :k]
    zu, zv = (pu - pu.mean(0)) / pu.std(0), (pv - pv.mean(0)) / pv.std(0)
    return pu * s[:k], pv * s[:k], (zu * zv).mean(0).cpu().numpy()


def median_rank(x, y):
    """scorecard.py retrieval: cosine rank of each star's own y among all y, as median rank / N."""
    x, y = (torch.nn.functional.normalize(v, dim=1) for v in (x, y))
    sim = x @ y.T
    r = 1 + (sim > sim.diagonal()[:, None]).sum(1)
    return float(r.double().median() / len(x))


def pca_split(x, fit, ev, n=100):
    p = PCA(min(n, x.shape[1], len(fit) - 1), random_state=0).fit(x[fit])
    return t64(p.transform(x[fit])), t64(p.transform(x[ev]))


def r2_cols(v, y):
    """R2 of each label from each variate (both held out): squared correlation, [n_var, n_label]."""
    v, y = (v - v.mean(0)) / v.std(0), (y - y.mean(0)) / y.std(0)
    return ((v.T @ y) / len(v)) ** 2


def score():
    specs = {os.path.basename(f)[5:-4]: np.load(f) for f in sorted(glob.glob(f"{OUT}/spec_*.npz"))}
    lcs = {os.path.basename(f)[6:-4]: np.load(f) for f in sorted(glob.glob(f"{HERE}/results/probe/feats_*.npz"))}
    ids = sorted(set.intersection(*(set(d["sim_id"].tolist()) for d in [*specs.values(), *lcs.values()])))
    lab = labels(ids)
    Y = lab.to_numpy()
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(ids))
    fit, ev = np.sort(perm[: len(ids) // 2]), np.sort(perm[len(ids) // 2:])
    at = lambda d: pd.Series(np.arange(len(d["sim_id"])), index=d["sim_id"]).loc[ids].to_numpy()
    rows, carry = [], []
    for sname, sd in specs.items():
        S = sd["feats"][at(sd)].astype(np.float64)
        Sf, Se = pca_split(S, fit, ev)
        for enc, fd in lcs.items():
            order = at(fd)
            for key in fd.files:
                if key == "sim_id":
                    continue
                X = fd[key][order].astype(np.float64)
                Xf, Xe = pca_split(X, fit, ev)
                u, v, rho = cca(Xf, Sf, Xe, Se)
                row = {"spec": sname, "enc": enc, "readout": key, "n": len(ids), "rho1": rho[0], "rho5": rho[4], "rho10": rho[9],
                       "n_above_0.5": int((rho > 0.5).sum()), "median_rank": median_rank(u, v)}
                for j, o in enumerate(ORACLES):
                    row[f"dca_{o}"] = estimate_phase_direct(X, S, Y[:, j], n_components=50, pca_prereduce=100, seed=0).delta_ca
                row["dca_phys"] = estimate_phase_direct(X, S, Y[:, :len(PHYS)], n_components=50, pca_prereduce=100, seed=0).delta_ca
                rows.append(row)
                r2 = r2_cols(u[:, :10], t64(Y[ev])).cpu().numpy()
                carry += [{"spec": sname, "enc": enc, "readout": key, "dir": d, "rho": rho[d], **dict(zip(ORACLES, r2[d]))} for d in range(10)]
            print(sname, enc, flush=True)
    os.makedirs(OUT, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/scores.csv", index=False)
    pd.DataFrame(carry).to_csv(f"{OUT}/directions.csv", index=False)
    # one readout per encoder: the one with most held-out shared directions above 0.5, ties by rho5
    best = df.sort_values(["n_above_0.5", "rho5"], ascending=False).groupby(["spec", "enc"]).head(1).sort_values(["spec", "enc"])
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(best.round(3).to_string(index=False))


if __name__ == "__main__":
    build_spectra() if sys.argv[1] == "spec" else score()
