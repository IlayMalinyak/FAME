#!/usr/bin/env python3
"""Alignment scorecard: one md per run from the token file of b_tokens.py. Writes $FAME_OUT/multimodal_alignment/logs/scorecards/scorecard_<name>.md.

S1 rank of the single-modality shared tokens (no astrometry).
S2 cross-modal agreement for every modality pair, next to a linear reference: CCA fitted on the frozen encoder
   features (raw_features.npz of b_tokens.py --raw-out). Both are scored on the same held-out half of the pair's stars.
S3 shared vs residual: label probes from each stream and how well each stream linearly predicts the other.

The CCA reference is linear and fitted on half of the unseen test stars, so it is a reference a
linear map reaches, not an upper bound.

Usage: python evaluation/scorecard.py --tokens <scorecards>/tokens_fame.npz --raw <scorecards>/raw_features_fame.npz --name fame [--no-probe]
"""
import argparse, sys
from pathlib import Path
import numpy as np, torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from util.paths import FAME_OUT  # noqa: E402
OUT = Path(FAME_OUT) / "multimodal_alignment" / "logs" / "scorecards"
from analysis.transitivity import common as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tokens", required=True)
ap.add_argument("--raw", default=str(OUT / "raw_features.npz"))
ap.add_argument("--name", required=True)
ap.add_argument("--no-probe", action="store_true")
ap.add_argument("--min-pair", type=int, default=1000)
ap.add_argument("--labels-from", default="", help="features_test.npz holding the labels of these stars; default: the adopted run (legacy test set)")
ap.add_argument("--predictors", default="", help="checkpoint of a pair_objective=jepa run: retrieval A->B uses predictor(A)")
a = ap.parse_args()
T, R = np.load(a.tokens), np.load(a.raw)
assert (T["star_ids"] == R["star_ids"]).all()
mods = list(T["modalities"])
M = {m: T[f"mask__{m}"].astype(bool) for m in mods}
SH = "only_noaux" if "only_noaux__gaia" in T.files else "only_zero"   # single modality, no astrometry
dev = "cuda"
PRED, PSTD = {}, False
if a.predictors:
    from multimodal_alignment.alignment.options.jepa import _build_predictor
    _ck = torch.load(a.predictors, map_location="cpu", weights_only=False)
    PSTD = bool((_ck["config"].get("alignment") or _ck["config"]).get("jepa_target_standardize", False))
    for _k in {k.split(".")[1] for k in _ck["loss_module_state_dict"] if k.startswith("predictors.")}:
        PRED[_k] = _build_predictor(64, hidden_mult=float((_ck["config"].get("alignment") or _ck["config"]).get("jepa_predictor_hidden_mult", 2.0)), norm="batchnorm")
        PRED[_k].load_state_dict({k.split(".", 2)[2]: v for k, v in _ck["loss_module_state_dict"].items() if k.startswith(f"predictors.{_k}.")})
        PRED[_k].eval().to(dev).double()


def through(x, A, B):  # predictor(A token) for a predictive arm, the token itself otherwise
    with torch.no_grad():
        return PRED[f"{A}_to_{B}".replace(".", "_")](x) if PRED else x


def tgt(y):  # the predictor's target: z-scored token if the run trained on standardized targets
    return (y - y.mean(0)) / (y.std(0) + 1e-4) if PSTD else y
t64 = lambda x: torch.as_tensor(np.asarray(x), device=dev, dtype=torch.float64)
L = [f"# Alignment scorecard, {a.name} ({len(T['star_ids']):,} unseen test stars)", "",
     f"Shared token = `{SH}__<m>` (one modality in, astrometry {'removed' if SH == 'only_noaux' else 'zeroed'}); residual = `res__<m>`.", ""]


def rank_stats(x):
    ev = np.linalg.eigvalsh(np.cov(x.T)).clip(0)[::-1]
    p = ev / ev.sum()
    return 1 / (p ** 2).sum(), int(np.searchsorted(np.cumsum(p), 0.95) + 1), float(np.median(x.std(0)))


def retrieval(x, y):
    """Cosine rank of the same star among all y. Returns top-1 rate and median rank."""
    x, y = (torch.nn.functional.normalize(v.float(), dim=1) for v in (x, y))
    ranks = []
    for s in range(0, len(x), 4096):
        sim = x[s:s + 4096] @ y.T
        d = sim[torch.arange(sim.shape[0]), torch.arange(s, s + sim.shape[0])]
        ranks.append(1 + (sim > d[:, None]).sum(1))
    r = torch.cat(ranks).float()
    return float((r <= 1).float().mean()), float(r.median())


def cca(xf, yf, xe, ye, k=64):
    """Regularised linear CCA fitted on (xf, yf). Returns the held-out canonical variates of (xe, ye), each
    scaled by its fitted correlation, and the held-out correlation of each of the first k pairs."""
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


def lin_r2(x, y, fit, ev):
    """Variance-weighted held-out R2 of a ridge map x -> y (all output dimensions at once)."""
    x, y = t64(x), t64(y)
    mx, sx, my = x[fit].mean(0), x[fit].std(0) + 1e-8, y[fit].mean(0)
    xf, xe = (x[fit] - mx) / sx, (x[ev] - mx) / sx
    g = xf.T @ xf / len(xf)
    w = torch.linalg.solve(g + 1e-3 * torch.eye(len(g), device=dev, dtype=g.dtype), xf.T @ (y[fit] - my) / len(xf))
    return float(1 - ((y[ev] - my - xe @ w) ** 2).sum() / ((y[ev] - y[ev].mean(0)) ** 2).sum())


# ---- S1
L += ["## S1. Rank of the single-modality shared token", "",
      "| modality | stars | d | participation ratio | dims for 95% variance | median per-dim std |", "|---|---|---|---|---|---|"]
for m in mods:
    x = T[f"{SH}__{m}"][M[m]]
    pr, d95, sd = rank_stats(x)
    L.append(f"| {m} | {len(x):,} | {x.shape[1]} | {pr:.1f} | {d95} | {sd:.3f} |")
L.append("")

# ---- S2
L += ["## S2. Cross-modal agreement against the linear reference", "",
      "Each pair's stars are split in half (seed 0). CCA is fitted on one half, everything is scored on the other half (N).",
      "Median rank is given as a fraction of N (chance 0.5); top-1 as a multiple of chance (1/N).",
      "Shared directions = held-out canonical correlations above 0.5 (above 0.9 in brackets), from CCA on the raw encoder",
      "features (reference) and from CCA on the two modalities' shared tokens (learned).", "",
      "| pair A, B | N | tokens A->B median rank / N | tokens B->A | tokens top-1 x chance | reference median rank / N | reference top-1 x chance | shared directions, reference | shared directions, learned |",
      "|---|---|---|---|---|---|---|---|---|"]
rng = np.random.RandomState(0)
for i, A in enumerate(mods):
    for B in mods[i + 1:]:
        k = np.flatnonzero(M[A] & M[B])
        if len(k) < a.min_pair:
            L.append(f"| {A}, {B} | {len(k) // 2:,} | too few stars | | | | | | |")
            continue
        k = rng.permutation(k)
        f, e = np.sort(k[:len(k) // 2]), np.sort(k[len(k) // 2:])
        ta, tb = t64(T[f"{SH}__{A}"][e]), t64(T[f"{SH}__{B}"][e])
        ab, ba = retrieval(through(ta, A, B), tgt(tb)), retrieval(through(tb, B, A), tgt(ta))
        ra, rb, rc = cca(t64(R[f"raw__{A}"][f]), t64(R[f"raw__{B}"][f]), t64(R[f"raw__{A}"][e]), t64(R[f"raw__{B}"][e]))
        rr = retrieval(ra, rb)
        tc = cca(t64(T[f"{SH}__{A}"][f]), t64(T[f"{SH}__{B}"][f]), ta, tb)[2]
        n = len(e)
        L.append(f"| {A}, {B} | {n:,} | {ab[1]/n:.4f} | {ba[1]/n:.4f} | {ab[0]*n:.0f} | {rr[1]/n:.4f} | {rr[0]*n:.0f} | "
                 f"{(rc > 0.5).sum()} ({(rc > 0.9).sum()}) | {(tc > 0.5).sum()} ({(tc > 0.9).sum()}) |")
        torch.cuda.empty_cache()
L.append("")

# ---- S3
L += ["## S3. Shared against residual", "",
      "Cross-prediction is a ridge map between the two streams of the same modality, variance-weighted R2 on a held-out",
      "quarter of the stars. Low in both directions means the streams hold different (linearly unrelated) content.", "",
      "| modality | stars | shared from residual | residual from shared |", "|---|---|---|---|"]
for m in mods:
    k = rng.permutation(np.flatnonzero(M[m]))
    ev, fit = k[:len(k) // 4], k[len(k) // 4:]
    s, r = T[f"{SH}__{m}"], T[f"res__{m}"]
    L.append(f"| {m} | {len(k):,} | {lin_r2(r, s, fit, ev):.3f} | {lin_r2(s, r, fit, ev):.3f} |")
L.append("")
if not a.no_probe:
    sys.path.insert(0, str(REPO / "analysis"))
    sys.path.insert(0, str(REPO / "multimodal_alignment" / "evaluation" / "fine_tune"))
    from probe_lsmooth_learning_curve import build_targets
    F = np.load(a.labels_from or C.LOGS / C.ADOPTED_RUN / "features_permod" / "features_test.npz", allow_pickle=True)
    pos = {int(s): i for i, s in enumerate(F["star_ids"])}
    r = np.array([pos[int(s)] for s in T["star_ids"]])
    tg = build_targets(dict(star_ids=F["star_ids"][r], catalog=F["catalog"][r], catalog_labels=F["catalog_labels"]),
                       ["age"], catalog=("teff", "feh"))
    L += ["Frozen ridge probe R2 (mean of 5 training subsamples of up to 20,000 stars, one fixed test fold per cell row).", "",
          "| modality | target | n_train | n_test | shared | residual | raw encoder features |", "|---|---|---|---|---|---|---|"]
    for m in mods:
        for t in ("teff", "feh", "age"):
            y = np.where(M[m], np.asarray(tg[t]["y"], float), np.nan)
            if np.isfinite(y).sum() < 2000:
                L.append(f"| {m} | {t} | too few labels | | | | |")
                continue
            fold = C.make_fold(np.isfinite(y), seed=0)
            res = [C.probe_repeats(X, y, n_train=20000, fold=fold, device=dev)
                   for X in (T[f"{SH}__{m}"], T[f"res__{m}"], R[f"raw__{m}"].astype(np.float32))]
            L.append(f"| {m} | {t} | {res[0]['n_train']:,} | {res[0]['n_test']:,} | " + " | ".join(f"{q['mean']:.3f}" for q in res) + " |")
    L.append("")
OUT.mkdir(parents=True, exist_ok=True)
OUT.joinpath(f"scorecard_{a.name}.md").write_text("\n".join(L))
print("\n".join(L))
