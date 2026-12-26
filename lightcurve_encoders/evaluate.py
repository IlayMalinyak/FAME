"""Score every method's forecasts on the fixed eval tasks.

A method writes results/preds/<method>_<split>.npz via save_preds: mu, sigma float32 [n_task, len(CTX_DAYS), HORIZON]
in relative flux. Skill = 1 - metric / metric(climatology) per task and horizon bin, then the median over tasks
(1 perfect, 0 no better than the context mean and std, < 0 worse).

Methods fed another series are prefixed (data.PREFIX: s_ sys, n_ noise, m_ mimic). --truth picks the series scored against,
at observed cadences only, and its climatology baseline; --inputs (default: the truth) picks the baseline when the method's
inputs differ from the truth. Scores go to results/scores_<split>[_<inputs>_on_<truth>].pqt.

Usage: python evaluate.py [split] [--truth clean|sys|noise|mimic] [--inputs ...] [method ...]
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import norm
from data import CTX_DAYS, DT, HORIZON, PREFIX, load, load_series

PRED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "preds")
HP_EDGES = np.array([0, 0.1, 0.25, 0.5, 1, 1.5, 2, 3, np.inf])
TAU_EDGES = [0, 1, 2, 4, np.inf]
SNR_EDGES = [0, 1, 3, 10, np.inf]


def save_preds(method, split, mu, sigma, sec_per_task):
    os.makedirs(PRED, exist_ok=True)
    np.savez(f"{PRED}/{method}_{split}.npz", mu=mu.astype(np.float32), sigma=sigma.astype(np.float32), sec_per_task=sec_per_task)


def truth(flux, tasks):
    return np.stack([flux[r, o:o + HORIZON] for r, o in zip(tasks.row, tasks.origin)])


def point_metrics(y, mu, sigma):
    """Per-point squared error, Gaussian CRPS, NLL and 95% interval hit."""
    z = (y - mu) / sigma
    crps = sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
    nll = 0.5 * z ** 2 + np.log(sigma) + 0.5 * np.log(2 * np.pi)
    return {"mse": (y - mu) ** 2, "crps": crps, "nll": nll, "cover95": (np.abs(z) < 1.959964).astype(float)}


def binned(tasks_meta, method, split, y, observed):
    """Long table: one row per (task, ctx, h/P bin) with bin-averaged metrics."""
    d = np.load(f"{PRED}/{method}_{split}.npz")
    hp = (np.arange(1, HORIZON + 1) * DT)[None] / tasks_meta.Period.to_numpy()[:, None]  # [task, H]
    b = np.digitize(hp, HP_EDGES) - 1
    b = np.where(observed, b, -1)
    rows = []
    for c, ctx in enumerate(CTX_DAYS):
        m = point_metrics(y, d["mu"][:, c].astype(np.float64), np.maximum(d["sigma"][:, c].astype(np.float64), 1e-9))
        for k in range(len(HP_EDGES) - 1):
            w = (b == k)
            n = w.sum(1)
            ok = n > 0
            row = {name: np.where(ok, (v * w).sum(1) / np.maximum(n, 1), np.nan) for name, v in m.items()}
            rows.append(pd.DataFrame({"task": np.arange(len(y)), "ctx": ctx, "hp_bin": k, **row})[ok])
    out = pd.concat(rows)
    out["method"] = method
    return out, float(d["sec_per_task"])


def report(split, methods, truth_name="clean", inputs=None):
    _, meta, tasks = load()
    inputs = inputs or truth_name
    base, gp = PREFIX[inputs] + "climatology", PREFIX[inputs] + "gp"
    tasks = tasks[tasks.split == split].reset_index(drop=True)
    tm = meta.loc[tasks.row].reset_index(drop=True)
    assert (tm.sim_id.to_numpy() == tasks.sim_id.to_numpy()).all(), "tasks.csv and meta.csv out of sync, rerun data.py"
    series, gaps = load_series(truth_name)
    y = truth(series, tasks).astype(np.float64)
    observed = np.ones_like(y, dtype=bool) if gaps is None else ~truth(gaps, tasks)
    tabs, speed = {}, {}
    for m in [base] + [m for m in methods if m != base]:
        tabs[m], speed[m] = binned(tm, m, split, y, observed)
    ref = tabs[base].set_index(["task", "ctx", "hp_bin"])
    df = []
    for m, t in tabs.items():
        t = t.set_index(["task", "ctx", "hp_bin"])
        t["mse_skill"] = 1 - t.mse / ref.mse
        t["crps_skill"] = 1 - t.crps / ref.crps
        df.append(t.reset_index())
    df = pd.concat(df)
    df["tau_bin"] = pd.cut(tm.tau_over_P.to_numpy()[df.task], TAU_EDGES).astype(str)
    if "snr" in tm:
        df["snr_bin"] = pd.cut(tm.snr.to_numpy()[df.task], SNR_EDGES).astype(str)
    hp_names = {k: f"{HP_EDGES[k]:g}-{HP_EDGES[k + 1]:g}" for k in range(len(HP_EDGES) - 1)}
    df["h/P"] = df.hp_bin.map(hp_names)
    order = list(tabs)
    pd.set_option("display.width", 200)
    full = df[df.ctx == max(CTX_DAYS)]
    for col, agg in [("crps_skill", "median"), ("mse_skill", "median"), ("cover95", "mean")]:
        print(f"\n== {col}, {agg} over tasks, context {max(CTX_DAYS)} d, by horizon h/P ==")
        print(full.pivot_table(index="method", columns="hp_bin", values=col, aggfunc=agg).rename(columns=hp_names).loc[order].round(3).to_string())
    print("\n== nll, median, context 128 d ==")
    print(full.pivot_table(index="method", columns="hp_bin", values="nll", aggfunc="median").rename(columns=hp_names).loc[order].round(2).to_string())
    for hb in (2, 4, 6):
        print(f"\n== crps_skill by spot lifetime tau/P, h/P {hp_names[hb]}, context 128 d ==")
        print(full[full.hp_bin == hb].pivot_table(index="method", columns="tau_bin", values="crps_skill", aggfunc="median").loc[order].round(3).to_string())
    print("\n== crps_skill by context length (days), h/P 0.25-1 ==")
    sub = df[df.hp_bin.isin([2, 3])]
    print(sub.pivot_table(index="method", columns="ctx", values="crps_skill", aggfunc="median").loc[order].round(3).to_string())
    if "snr" in tm and truth_name != "clean":
        for hb in (1, 2, 3, 4):
            print(f"\n== crps_skill by signal / noise rms, h/P {hp_names[hb]}, context 128 d ==")
            print(full[full.hp_bin == hb].pivot_table(index="method", columns="snr_bin", values="crps_skill", aggfunc="median").loc[order].round(3).to_string())
    if gp in tabs:
        print("\n== crps_skill minus gp: median over tasks [5%, 95%] from 1000 bootstraps resampling stars, context 128 d ==")
        star = tasks.sim_id.to_numpy()
        piv = full.pivot_table(index=["task", "hp_bin"], columns="method", values="crps_skill")
        stars = np.unique(star)
        boot = np.random.default_rng(0).choice(len(stars), (1000, len(stars)))
        rows = {}
        for m in [m for m in order if m not in (base, gp)]:
            diff = (piv[m] - piv[gp]).rename("d").reset_index()
            diff["star"] = np.searchsorted(stars, star[diff.task])
            cells = {}
            for hb, g in diff.groupby("hp_bin"):
                per = [g.d.to_numpy()[g.star.to_numpy() == k] for k in range(len(stars))]
                est = np.median(g.d)
                bs = [np.median(np.concatenate([per[k] for k in b])) for b in boot[:, :]]
                lo, hi = np.percentile(bs, [5, 95])
                cells[hp_names[hb]] = f"{est:+.3f} [{lo:+.3f},{hi:+.3f}]"
            rows[m] = cells
        print(pd.DataFrame(rows).T.to_string())
    print("\n== seconds per task (all context lengths) ==")
    print(pd.Series(speed).loc[order].map("{:.3g}".format).to_string())
    os.makedirs("results", exist_ok=True)
    df.to_parquet(f"results/scores_{split}{'' if truth_name == inputs == 'clean' else f'_{inputs}_on_{truth_name}'}.pqt")


if __name__ == "__main__":
    args, flags = [], {}
    it = iter(sys.argv[1:])
    for a in it:
        if a in ("--truth", "--inputs"):
            flags[a[2:]] = next(it)
        else:
            args.append(a)
    split = args[0] if args else "val"
    methods = args[1:] or sorted({f.rsplit("_", 1)[0] for f in os.listdir(PRED) if f.endswith(f"_{split}.npz")})
    report(split, methods, flags.get("truth", "clean"), flags.get("inputs"))
