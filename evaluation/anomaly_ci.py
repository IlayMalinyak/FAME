#!/usr/bin/env python3
"""Rare populations on sky-test stars: bootstrap 95% intervals for the published probe.

Runs evaluation/run_anomaly.py unchanged (cond=full only) and records the
out-of-fold probabilities of the published probe (anomaly_close_loose_ends.score: PCA-64 + scaler on
all stars, class-balanced logistic regression, StratifiedKFold(5, shuffle, random_state=0)).
Intervals: 1,000-draw stratified bootstrap (targets and controls
resampled separately) of the AUC on the fixed probabilities; residual - shared is paired.
Usage: anomaly_ci.py <scratch_run_dir> <run name> <exclude.npy> <out.csv>"""
import os, runpy, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

M = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, M)
sys.path.insert(0, f"{M}/analysis")
from util.paths import FAME_OUT  # noqa: E402
scratch, run, excl, out_csv = sys.argv[1:5]
import anomaly_close_loose_ends as A  # noqa
import multimodal_alignment.evaluation.evaluate_alignment as EA  # noqa

REC, calls, _score, _ext = [], {"n": 0}, A.score, EA.extract_tokens


class StopAfterFull(Exception):
    pass


def extract_once(*a, **kw):
    calls["n"] += 1
    if calls["n"] > 1:
        raise StopAfterFull()
    return _ext(*a, **kw)


def score_rec(X, y, rng):
    o = _score(X, y, rng)
    # same transform and folds as A.score, repeated only to keep the per-star probabilities
    Xs = A.StandardScaler().fit_transform(
        A.PCA(n_components=int(min(64, X.shape[1], len(y) - 2)), random_state=A.SEED).fit_transform(X))
    pr = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=A.SEED).split(Xs, y):
        pr[te] = A.LogisticRegression(max_iter=1500, class_weight="balanced").fit(Xs[tr], y[tr]).predict_proba(Xs[te])[:, 1]
    assert abs(roc_auc_score(y, pr) - o[2]) < 1e-9, "published probe not reproduced"
    REC.append((X.shape[1], y.copy(), pr))
    return o


A.score, EA.extract_tokens = score_rec, extract_once
sys.argv = ["run_anomaly.py", scratch, run, "ci_unused.parquet", "--exclude", excl]
try:
    runpy.run_path(f"{M}/evaluation/run_anomaly.py", run_name="__main__")
except StopAfterFull:
    print(f"[ci] cond=full done, {len(REC)} score() calls", flush=True)

# score() is called per population in the order raw, shared, residual, sh+res (A.spaces); pooled dims identify them
NAME = {64: "shared", 192: "residual", 256: "sh+res"}
# population names recovered from (n_t, n_c) of the point-estimate table (cluster/anomaly.sbatch); the pairs are unique there
ref = pd.read_parquet(f"{FAME_OUT}/multimodal_alignment/logs/probe_leakfree/anomaly/fame/anomaly/loose_ends_skytest.parquet").query("cond == 'full'")
pop = {(int(r.n_t), int(r.n_c)): r["pop"] for _, r in ref.iterrows()}
assert len(pop) == len(ref)
by = {}
for d, y, pr in REC:
    by.setdefault(pop[(int(y.sum()), int((1 - y).sum()))], {})[NAME.get(d, "raw")] = (y, pr)

rng, rows = np.random.default_rng(0), []
for k, sp in by.items():
    y = sp["shared"][0]; t, c = np.where(y == 1)[0], np.where(y == 0)[0]
    draws = [np.r_[rng.choice(t, len(t)), rng.choice(c, len(c))] for _ in range(1000)]
    auc = {s: np.array([roc_auc_score(y[i], pr[i]) for i in draws]) for s, (_, pr) in sp.items()}
    auc["residual-shared"] = auc["residual"] - auc["shared"]
    auc["residual-raw"] = auc["residual"] - auc["raw"]
    r = {"run": run, "pop": k, "n_t": len(t), "n_c": len(c)}
    for s, b in auc.items():
        pt = (roc_auc_score(y, sp[s][1]) if s in sp else
              roc_auc_score(y, sp["residual"][1]) - roc_auc_score(y, sp[s.split("-")[1]][1]))
        r[s], r[s + "_lo"], r[s + "_hi"] = pt, *np.percentile(b, [2.5, 97.5])
    rows.append(r)
df = pd.DataFrame(rows); df.to_csv(out_csv, index=False)
pd.set_option("display.width", 250)
print(df.round(3).to_string(index=False))
