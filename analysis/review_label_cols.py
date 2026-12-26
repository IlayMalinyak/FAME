"""Probe an embedding together with the catalogue (Teff, log g, [Fe/H]).

Three variants per fit, all with the probe's own ridge:
  concat  embedding + 3 label columns + 3 presence flags, all standardised by the ridge (the action-item spec).
          The label columns share the ridge penalty with every embedding column.
  unpen   the label columns are NOT penalised: regress them out of y and of the embedding by least squares
          on the training stars (Frisch-Waugh), ridge the residuals, add the two parts. This is the variant
          most favourable to a baseline, because a large alpha cannot shrink the labels.
  labels  least squares on the label columns alone.
Missing label -> training mean, plus the presence flag.

Non-linear forms of the labels (age is a curved function of them):
  poly3   the same two variants with degree-3 polynomial terms of the labels (poly3()).
  mlpcol  one extra column = an MLP's prediction of the target from the labels alone (fitted on the training
          subsample; shortcut: in-sample on the training rows, fine for 3 inputs and >= 2000 stars, use
          out-of-fold predictions if this is ever run at small n).
  The MLP probe takes the label columns directly, next to the embedding.
"""
import numpy as np


def label_columns(cat, cat_names, tr, te):
    j = [list(cat_names).index(n) for n in ("teff", "logg", "feh")]
    Ltr, Lte = cat[np.ix_(tr, j)].astype(np.float64), cat[np.ix_(te, j)].astype(np.float64)
    ftr, fte = np.isfinite(Ltr), np.isfinite(Lte)
    mu = np.nanmean(Ltr, 0)
    sd = np.nanstd(Ltr, 0)
    sd[sd < 1e-8] = 1.0
    Ltr, Lte = np.where(ftr, (Ltr - mu) / sd, 0.0), np.where(fte, (Lte - mu) / sd, 0.0)
    keep = ~ftr.all(0)                                  # a flag column only where something is missing
    return np.hstack([Ltr, ftr[:, keep].astype(float)]), np.hstack([Lte, fte[:, keep].astype(float)])


def poly3(L):
    """Degree-3 polynomial terms of the 3 label columns (19 columns); presence flags are passed through."""
    from sklearn.preprocessing import PolynomialFeatures
    return np.hstack([PolynomialFeatures(3, include_bias=False).fit_transform(L[:, :3]), L[:, 3:]])


def _ols(Ltr, Ytr):
    A = np.hstack([Ltr, np.ones((len(Ltr), 1))])
    return np.linalg.lstsq(A, Ytr, rcond=None)[0]


def _apply(L, B):
    return np.hstack([L, np.ones((len(L), 1))]) @ B


def with_labels(ridge, Xtr, ytr, Xte, Ltr, Lte, alphas):
    """-> dict(concat=pred, unpen=pred)."""
    Xtr, Xte = np.asarray(Xtr, np.float64), np.asarray(Xte, np.float64)
    out = {"concat": ridge(np.hstack([Xtr, Ltr]), ytr, np.hstack([Xte, Lte]), alphas)}
    By, Bx = _ols(Ltr, ytr), _ols(Ltr, Xtr)
    out["unpen"] = _apply(Lte, By) + ridge(Xtr - _apply(Ltr, Bx), ytr - _apply(Ltr, By), Xte - _apply(Lte, Bx), alphas)
    return out


def labels_only(Ltr, ytr, Lte):
    return _apply(Lte, _ols(Ltr, ytr))


def mlp_probe(Xtr, ytr, Xte, seed, dev, hidden=256, lr=1e-3, wd=1e-2, return_val=False):
    """Non-linear probe: 2 hidden layers, GELU. Same settings for every view.
    Untuned defaults: AdamW lr 1e-3, wd 1e-2, batch 256, <= 200 epochs,
    patience 20 on a 15 % validation carve of the training subsample."""
    import torch
    torch.manual_seed(seed)
    X = torch.as_tensor(Xtr, dtype=torch.float32, device=dev)
    mu, sd = X.mean(0), X.std(0).clamp_min(1e-6)
    X = (X - mu) / sd
    Xt = (torch.as_tensor(Xte, dtype=torch.float32, device=dev) - mu) / sd
    ym, ys = float(ytr.mean()), float(ytr.std()) or 1.0
    y = torch.as_tensor((ytr - ym) / ys, dtype=torch.float32, device=dev)
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed)).to(dev)
    nv = max(20, int(0.15 * len(X)))
    va, tr = perm[:nv], perm[nv:]
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.GELU(),
                              torch.nn.Linear(hidden, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, 1)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    best, best_state, bad = float("inf"), None, 0
    for _ in range(200):
        net.train()
        o = tr[torch.randperm(len(tr), device=dev)]
        for b in range(0, len(o), 256):
            j = o[b:b + 256]
            opt.zero_grad()
            torch.nn.functional.mse_loss(net(X[j]).squeeze(-1), y[j]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(torch.nn.functional.mse_loss(net(X[va]).squeeze(-1), y[va]))
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 20:
                break
    net.load_state_dict(best_state)
    with torch.no_grad():
        pred = net(Xt).squeeze(-1).double().cpu().numpy() * ys + ym
    return (pred, best) if return_val else pred


if __name__ == "__main__":      # self-check: y is exactly linear in the labels -> every variant must recover it
    rng = np.random.RandomState(0)
    cat = rng.randn(600, 3); cat[::50, 2] = np.nan
    y = np.nan_to_num(cat) @ np.array([1.0, -2.0, 0.5])
    X = rng.randn(600, 40)
    tr, te = np.arange(400), np.arange(400, 600)
    Ltr, Lte = label_columns(cat, ["teff", "logg", "feh"], tr, te)
    ridge = lambda a, b, c, al: c @ np.linalg.lstsq(a, b, rcond=None)[0]   # noqa: E731
    r2 = lambda p: 1 - ((y[te] - p) ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum()   # noqa: E731
    w = with_labels(ridge, X[tr], y[tr], X[te], Ltr, Lte, None)
    assert r2(labels_only(Ltr, y[tr], Lte)) > 0.99 and r2(w["unpen"]) > 0.99 and r2(w["concat"]) > 0.95, (
        r2(labels_only(Ltr, y[tr], Lte)), r2(w["unpen"]), r2(w["concat"]))
    print("ok")
