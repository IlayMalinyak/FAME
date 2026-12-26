"""Linear probes of frozen light-curve encoders on stellar labels (mimic series, stars in meta, test held out).

Features per star are averaged over 7 disjoint 128-d windows. Probes: ridge with alpha by leave-one-out, scored
out-of-fold (5 folds by star) on train+val stars; `--split test` fits on train+val and scores test once.

python probe.py feats np mm300k     # pooled TNP token states per layer (GPU)
python probe.py feats np_rand       # same architecture, random weights (GPU)
python probe.py feats hand          # std, point-to-point noise, ACF on a log lag grid (CPU)
python probe.py score [--split test]
"""
import argparse
import glob
import os
import numpy as np
import pandas as pd
import torch
from data import DT, HORIZON, MAX_CTX, N_T, ROOT, load, load_series
from npf import TNP, rope_angles

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{HERE}/results/probe"
N_WIN = N_T // MAX_CTX  # 7
LABELS = ["Teff", "logg", "Period", "Kp", "Activity Rate", "Spot Coverage pct", "mass", "R", "age", "FeH", "Decay Time", "Inclination"]
LOG = {"Period", "Activity Rate", "age", "Decay Time"}


@torch.no_grad()
def np_states(model, xc):
    """xc [B, 384, 16] fully valid context -> pooled context states after the embedding and each block, plus the pooled
    final target state [B, layers + 2, d]; and the normalization (mean, log std) [B, 2]."""
    B, nc, p = xc.shape
    m = xc.mean((1, 2), keepdim=True)
    s = xc.std((1, 2), unbiased=False, keepdim=True).clamp_min(model.scale_floor)
    nt = HORIZON // p
    tc = (torch.arange(nc, device=xc.device) - nc + 0.5) * p * DT
    tt = (torch.arange(nt, device=xc.device) + 0.5) * p * DT
    key_valid = torch.cat([torch.ones(B, nc, dtype=torch.bool, device=xc.device), torch.zeros(B, nt, dtype=torch.bool, device=xc.device)], 1)
    h = torch.cat([model.val((xc - m) / s) + model.kind.weight[0], (model.query + model.kind.weight[1]).expand(B, nt, -1)], 1)
    ang = rope_angles(torch.cat([tc, tt]), model.hd)
    out = [h[:, :nc].mean(1)]
    for blk in model.blocks:
        h = blk(h, ang, key_valid)
        out.append(h[:, :nc].mean(1))
    out.append(model.norm(h[:, nc:]).mean(1))
    return torch.stack(out, 1), torch.cat([m.view(B, 1), s.log().view(B, 1)], 1)


def feats_np(run, flux, rows, dev="cuda", bs=16):
    torch.manual_seed(0)
    cfg = {"patch": 16, "d": 256, "layers": 6, "heads": 8, "sigma_floor": 1e-3, "pos": "rope", "scale_floor": 1e-4}
    model = TNP(**cfg).to(dev).eval()
    if run:
        model.load_state_dict(torch.load(f"{HERE}/runs/{run}/model.pt", map_location=dev))
    hs, ns = [], []
    for i in range(0, len(rows), bs):
        x = torch.tensor(np.asarray(flux[rows[i:i + bs], :N_WIN * MAX_CTX]), device=dev)
        x = x.view(-1, MAX_CTX // model.patch, model.patch)  # [stars * 7, 384, 16]
        h, nrm = np_states(model, x)
        hs.append(h.view(-1, N_WIN, *h.shape[1:]).mean(1).cpu().numpy())
        ns.append(nrm.view(-1, N_WIN, 2).mean(1).cpu().numpy())
    h, nrm = np.concatenate(hs), np.concatenate(ns)
    out = {f"L{k}": h[:, k] for k in range(h.shape[1] - 1)}
    out["tgt"] = h[:, -1]
    out.update({f"L{k}+amp": np.hstack([h[:, k], nrm]) for k in range(h.shape[1] - 1)})
    return out


def amp(flux, rows):
    """The normalization the NP removes, as in its +amp readouts: per-window mean and log std, averaged over the 7 windows."""
    x = np.stack([np.asarray(flux[r, :N_WIN * MAX_CTX], np.float64).reshape(N_WIN, MAX_CTX) for r in rows])
    return np.stack([x.mean(-1).mean(1), np.log(np.maximum(x.std(-1), 1e-4)).mean(1)], 1)


def feats_hand(flux, gaps, rows):
    """Generic physics features: log std, log robust point-to-point scatter, ACF at 40 log-spaced lags (1 h-200 d)."""
    lags = np.unique(np.geomspace(2, 200 / DT, 40).astype(int))
    out = []
    for r in rows:
        x = np.asarray(flux[r], np.float64)
        g = np.asarray(gaps[r])
        x = np.where(g, 0, x - x[~g].mean())
        w = (~g).astype(np.float64)
        n = 1 << int(np.ceil(np.log2(2 * len(x))))
        fx, fw = np.fft.rfft(x, n), np.fft.rfft(w, n)
        acf = np.fft.irfft(fx * fx.conj(), n)[lags] / np.maximum(np.fft.irfft(fw * fw.conj(), n)[lags], 1)
        d = np.diff(x)[(w[1:] * w[:-1]) > 0]
        var = (x ** 2).sum() / w.sum()
        out.append(np.r_[0.5 * np.log(var), np.log(1.48 * np.median(np.abs(d - np.median(d))) / np.sqrt(2) + 1e-12), acf / var])
    return {"hand": np.array(out)}


def ridge_fit(X, y, alphas=np.logspace(-3, 4, 15)):
    """Standardize, pick alpha by exact leave-one-out error, return a predictor."""
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Z = (X - mu) / sd
    ym = y.mean()
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    uy = U.T @ (y - ym)
    best = None
    for a in alphas:
        f = S ** 2 / (S ** 2 + a)
        resid = (y - ym) - U @ (f * uy)
        hat = (U ** 2) @ f + 1 / len(y)
        loo = np.mean((resid / (1 - hat)) ** 2)
        if best is None or loo < best[0]:
            best = (loo, Vt.T @ (uy * S / (S ** 2 + a)))
    w = best[1]
    return lambda Xn: ((Xn - mu) / sd) @ w + ym


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def score(split):
    files = sorted(glob.glob(f"{OUT}/feats_*.npz"))
    feats = {os.path.basename(f)[6:-4]: np.load(f) for f in files}
    ids = sorted(set.intersection(*(set(f["sim_id"].tolist()) for f in feats.values())))
    meta = load()[1].set_index("sim_id").loc[ids]
    props = pd.read_csv(f"{ROOT}/simulation_properties.csv").loc[ids]
    Y = pd.DataFrame({c: np.log10(props[c]) if c in LOG else props[c] for c in LABELS}, index=ids)
    test = (meta.split == "test").to_numpy()
    rng = np.random.default_rng(0)
    pool = np.flatnonzero(~test)
    folds = rng.permutation(len(pool)) % 5
    preds = {}
    for enc, f in feats.items():
        order = pd.Series(np.arange(len(f["sim_id"])), index=f["sim_id"]).loc[ids].to_numpy()
        for key in f.files:
            if key == "sim_id":
                continue
            X = f[key][order].astype(np.float64)
            for c in LABELS:
                y = Y[c].to_numpy()
                if split == "test":
                    p = ridge_fit(X[~test], y[~test])(X[test])
                else:
                    p = np.empty(len(pool))
                    for k in range(5):
                        tr, te = pool[folds != k], pool[folds == k]
                        p[folds == k] = ridge_fit(X[tr], y[tr])(X[te])
                preds[(enc, key, c)] = p
    y_eval = Y[test] if split == "test" else Y.iloc[pool]
    rows = [{"enc": e, "readout": k, "label": c, "r2": r2(y_eval[c].to_numpy(), p)} for (e, k, c), p in preds.items()]
    df = pd.DataFrame(rows)
    # each encoder's best readout per label, chosen on out-of-fold train+val scores
    pick = pd.read_csv(f"{OUT}/scores_val.csv") if split == "test" else df
    best = pick.loc[pick.groupby(["enc", "label"]).r2.idxmax(), ["enc", "label", "readout"]]
    # paired bootstrap of each encoder's best readout against np (stars resampled)
    B = rng.integers(0, len(y_eval), (1000, len(y_eval)))
    diffs = []
    for c in LABELS:
        y = y_eval[c].to_numpy()
        ref = best[(best.enc == "np") & (best.label == c)]
        if ref.empty:
            continue
        pr = preds[("np", ref.readout.iloc[0], c)]
        for _, b in best[(best.label == c) & (best.enc != "np")].iterrows():
            po = preds[(b.enc, b.readout, c)]
            d = [r2(y[i], pr[i]) - r2(y[i], po[i]) for i in B]
            diffs.append({"label": c, "vs": b.enc, "np_minus": r2(y, pr) - r2(y, po), "lo90": np.quantile(d, .05), "hi90": np.quantile(d, .95)})
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(f"{OUT}/scores_{split}.csv", index=False)
    pd.DataFrame(diffs).to_csv(f"{OUT}/diffs_{split}.csv", index=False)
    tab = df.merge(best, on=["enc", "label", "readout"]).pivot(index="label", columns="enc", values="r2").loc[LABELS]
    print(f"R2 ({'test' if split == 'test' else 'out-of-fold train+val'}, n={len(y_eval)}), best readout per encoder:")
    print(tab.round(3).to_string())
    print(best.pivot(index="label", columns="enc", values="readout").loc[LABELS].to_string())
    print(pd.DataFrame(diffs).round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["feats", "score"])
    ap.add_argument("enc", nargs="?", choices=["np", "np_rand", "hand", "fame", "causal"])
    ap.add_argument("run", nargs="?")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    a = ap.parse_args()
    if a.mode == "score":
        return score(a.split)
    _, meta, _ = load()
    rows = np.flatnonzero(meta.has_mimic.to_numpy())
    flux, gaps = load_series("mimic")
    if a.enc in ("fame", "causal"):
        import lcenc
        out = lcenc.features(a.enc, a.run, flux, rows)
        out.update({f"{k}+amp": np.hstack([v, amp(flux, rows)]) for k, v in list(out.items())})
    else:
        out = feats_hand(flux, gaps, rows) if a.enc == "hand" else feats_np(a.run if a.enc == "np" else None, flux, rows)
    os.makedirs(OUT, exist_ok=True)
    np.savez(f"{OUT}/feats_{a.run if a.enc in ('fame', 'causal') else a.enc}.npz", sim_id=meta.sim_id.to_numpy()[rows], **out)
    print(f"{a.enc}: {len(rows)} stars, readouts {list(out)}", flush=True)


if __name__ == "__main__":
    main()
