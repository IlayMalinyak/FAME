#!/usr/bin/env python3
"""Collect the zi_tx ladder (P1) into one table per task.

The ladder asks a single question: does the ALIGNMENT carry representational
content, or was the published "frozen_tx (strong head, aligned) > zi_xgb (weak
head, raw z_i)" gap just the head? The published comparison changes the head AND
the input at once, so it cannot answer that. `zi_tx` holds the head fixed and
changes only the input; `zi_unfrozen_equiv` holds the trainable-parameter budget
fixed at unfrozen_tx's and spends it on depth/width instead of on the alignment
backbone.

Reference arms (zi_xgb / frozen_xgb / published frozen_tx / unfrozen_tx) are read
from the ORIGINAL run dirs at their published seed; the four transformer arms are
read from zi_tx_ladder/seed{42,0,1} and pooled as mean +/- half-range.

  python analysis/collect_zi_tx_ladder.py --run-dir <RUN_DIR>
"""
from __future__ import annotations

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

SEEDS = (42, 0, 1)

# Parameter counts are a first-class column here, not decoration: zi_tx is NOT
# parameter-matched to frozen_tx (see the module docstring of the sbatch), so any
# row that omits them invites exactly the confusion the arm was built to avoid.
PARAM_COLS = ["n_head_params", "n_trainable", "n_in_proj_params"]


def _spread(v: np.ndarray) -> float:
    """Half-range across seeds. With n=3 this is a bound on the seed jitter, not
    an SEM -- an SEM from 3 draws is noise pretending to be an error bar."""
    v = np.asarray(v, float)
    return float((v.max() - v.min()) / 2.0) if v.size > 1 else float("nan")


def _pool(df: pd.DataFrame, keys: list[str], metrics: list[str]) -> pd.DataFrame:
    out = []
    for k, g in df.groupby(keys, sort=False):
        row = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
        row["seeds"] = ",".join(str(s) for s in sorted(g["seed"].astype(int)))
        row["n_seeds"] = int(g.shape[0])
        row["n_test"] = int(g["n_test"].iloc[0])
        if g["n_test"].nunique() != 1:
            raise SystemExit(f"n_test differs across seeds for {row} -- "
                             f"the arms are not on the same test set")
        for m in metrics:
            if m not in g:
                continue
            row[m] = float(np.mean(g[m]))
            row[m + "_sd"] = _spread(g[m].values)
        for c in PARAM_COLS:
            if c in g:
                row[c] = int(g[c].iloc[0])
        for c in ("d_model", "n_layers", "ffn"):
            if c in g and pd.notna(g[c].iloc[0]):
                row[c] = int(g[c].iloc[0])
        out.append(row)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- age
def collect_age(run_dir: str, task_dir: str) -> pd.DataFrame:
    """One age task (TARS or gyro): 3-seed tx arms + published xgb references."""
    rows = []
    for s in SEEDS:
        f = os.path.join(run_dir, "zi_tx_ladder", f"seed{s}", task_dir,
                         "age_gyro_benchmark_summary.csv")
        if not os.path.exists(f):
            print(f"  [warn] MISSING {f} -- seed {s} dropped from the pool")
            continue
        d = pd.read_csv(f)
        d["seed"] = s
        rows.append(d)
    if not rows:
        raise SystemExit(f"no zi_tx_ladder results for {task_dir}")
    tx = pd.concat(rows, ignore_index=True)
    metrics = ["R2", "MAE_dex", "RMSE_dex", "bias_dex", "MAE_age_gyr",
               "acc_10pct", "spearman", "coverage95"]
    pooled = _pool(tx, ["arm"], metrics)

    # published weak-head references (single seed, deterministic)
    pub_f = os.path.join(run_dir, task_dir, "age_gyro_benchmark_summary.csv")
    pub = pd.read_csv(pub_f)
    ref = pub[pub["arm"].isin(["zi_xgb", "frozen_xgb"])].copy()
    ref["seeds"] = "42"
    ref["n_seeds"] = 1
    for m in metrics:
        if m in ref:
            ref[m + "_sd"] = np.nan
    for c in PARAM_COLS:
        ref[c] = 0

    # cross-check: the re-run seed-42 tx arms must reproduce the published ones,
    # else the code changes perturbed an arm they were not supposed to touch.
    for arm in ("frozen_tx", "unfrozen_tx"):
        p = pub.loc[pub["arm"] == arm, "R2"]
        n = tx.loc[(tx["arm"] == arm) & (tx["seed"] == 42), "R2"]
        if len(p) and len(n):
            d = abs(float(p.iloc[0]) - float(n.iloc[0]))
            tag = "OK" if d < 1e-9 else ("close" if d < 5e-3 else "MISMATCH")
            print(f"  [repro {task_dir}] {arm} seed42 published vs rerun: "
                  f"dR2={d:.2e} [{tag}]")

    order = ["zi_xgb", "zi_tx", "frozen_xgb", "frozen_tx",
             "zi_unfrozen_equiv", "unfrozen_tx"]
    out = pd.concat([ref, pooled], ignore_index=True)
    out["_o"] = out["arm"].map({a: i for i, a in enumerate(order)})
    return out.sort_values("_o").drop(columns=["_o", "_o"], errors="ignore")


# ---------------------------------------------------------------- activity
_ARM_RE = re.compile(r"summary__(?P<split>\w+?)__(?P<arm>.+)\.csv$")

# Activity summaries written before 2026-08-09 carry NO parameter columns (the
# counts were printed to stdout and dropped on the floor). Rather than leave the
# params column empty -- on a table whose whole point is that the arms are not
# parameter-matched -- backfill them from the cache dims + the run's arch. The
# per-layer cost below is the same expression age_transformer.zi_tx_n_params uses
# and is verified against the real modules there.
def _per_layer(d_model: int, ffn: int) -> int:
    return 4 * d_model ** 2 + 9 * d_model + 2 * d_model * ffn + ffn


def activity_param_backfill(run_dir: str, *, d_model=256, n_layers=4, ffn=1024,
                            module_trainable=2_724_026,
                            age_frozen_head_2L=1_650_693) -> dict:
    """{arm: (n_trainable, n_in_proj_params)} for the activity run.

    `age_frozen_head_2L` is the SAME head on the SAME module, read from the age
    summary, so the only thing rescaled here is the layer count (activity runs 4
    layers, age 2). Cross-checked against the job log, which printed
    unfrozen_tx = 5,954,239 and the zi input projections = 1,512,448.
    """
    from multimodal_alignment.evaluation.fine_tune.age_transformer import (
        zi_tx_n_params,
    )
    cache = os.path.join(run_dir, "activity_raw_tokens.npz")
    d = np.load(cache, allow_pickle=True)
    mods = [str(m) for m in d["mods"]]
    z_dims = {m: int(d[f"z__{m}"].shape[1]) for m in mods}
    aux_dim = int(d["aux"].shape[1])

    pl = _per_layer(d_model, ffn)
    frozen_head = age_frozen_head_2L + (n_layers - 2) * pl

    zi = zi_tx_n_params(z_dims, mods, aux_dim, d_model=d_model,
                        n_layers=n_layers, ffn=ffn)
    zi_base = zi_tx_n_params(z_dims, mods, aux_dim, d_model=d_model,
                             n_layers=0, ffn=ffn)
    in_proj = sum(z_dims[m] * d_model + d_model for m in mods) + \
        aux_dim * d_model + d_model

    # zi_unfrozen_equiv's (n_layers, ffn) is chosen at runtime; recover it from
    # the log line rather than re-deriving the search here.
    eq_n, eq_l, eq_f = _scrape_equiv_from_logs()
    return {
        "frozen_tx": (frozen_head, 0),
        "unfrozen_tx": (frozen_head + module_trainable, 0),
        "zi_tx": (zi, in_proj),
        "zi_unfrozen_equiv": (eq_n or 0, in_proj),
        "_zi_base": (zi_base, 0),
        "_equiv_arch": (eq_l, eq_f),
    }


def _scrape_equiv_from_logs(log_glob="/home/ilay.kamai/logs/zi_tx_ladder-*.out"):
    """(n_params, n_layers, ffn) of the activity zi_unfrozen_equiv, from stdout."""
    pat = re.compile(r"target [\d,]+ -> n_layers=(\d+) ffn=(\d+) = ([\d,]+)")
    best = (None, None, None)
    for f in sorted(glob.glob(log_glob)):
        try:
            txt = open(f, errors="replace").read()
        except OSError:
            continue
        act = txt.split("ACTIVITY -- full + clean")[-1]
        for m in pat.finditer(act):
            best = (int(m.group(3).replace(",", "")),
                    int(m.group(1)), int(m.group(2)))
    return best


def _base_arm(tag: str) -> str:
    """`zi_tx_noew_mdrop30` -> `zi_tx`; `xgb_noew` -> `frozen_xgb`."""
    t = re.sub(r"_noew.*$", "", tag)
    return "frozen_xgb" if t == "xgb" else t


def collect_activity(run_dir: str) -> pd.DataFrame:
    rows = []
    for s in SEEDS:
        for f in sorted(glob.glob(os.path.join(
                run_dir, "zi_tx_ladder", f"seed{s}", "activity_xgb_noew",
                "summary__*.csv"))):
            d = pd.read_csv(f)
            d["seed"] = s
            d["arm"] = d["arm"].map(_base_arm)
            rows.append(d)
    if not rows:
        raise SystemExit("no zi_tx_ladder activity results")
    tx = pd.concat(rows, ignore_index=True)
    metrics = ["R2", "MAE", "rmse", "bias", "spearman", "cov95"]
    pooled = _pool(tx, ["split", "arm"], metrics)

    ref_rows = []
    for f in sorted(glob.glob(os.path.join(run_dir, "activity_xgb_noew",
                                           "summary__*.csv"))):
        m = _ARM_RE.search(os.path.basename(f))
        if m is None or "flex" in m.group("arm"):
            continue                       # flex is a different dropout recipe
        base = _base_arm(m.group("arm"))
        if base not in ("zi_xgb", "frozen_xgb"):
            continue                       # tx refs come from the 3-seed pool
        d = pd.read_csv(f)
        d["arm"] = base
        d["split"] = m.group("split")
        d["seeds"] = "42"
        d["n_seeds"] = 1
        ref_rows.append(d)
    ref = pd.concat(ref_rows, ignore_index=True)
    for m in metrics:
        ref[m + "_sd"] = np.nan
    for c in PARAM_COLS:
        ref[c] = 0

    for split in ("full", "clean"):
        for arm in ("frozen_tx", "unfrozen_tx"):
            pf = os.path.join(run_dir, "activity_xgb_noew",
                              f"summary__{split}__{arm}_noew_mdrop30.csv")
            if not os.path.exists(pf):
                continue
            p = float(pd.read_csv(pf)["R2"].iloc[0])
            n = tx.loc[(tx["arm"] == arm) & (tx["split"] == split) &
                       (tx["seed"] == 42), "R2"]
            if len(n):
                d = abs(p - float(n.iloc[0]))
                tag = "OK" if d < 1e-9 else ("close" if d < 5e-3 else "MISMATCH")
                print(f"  [repro activity/{split}] {arm} seed42: "
                      f"dR2={d:.2e} [{tag}]")

    order = ["zi_xgb", "zi_tx", "frozen_xgb", "frozen_tx",
             "zi_unfrozen_equiv", "unfrozen_tx"]
    out = pd.concat([ref, pooled], ignore_index=True)

    need = ("n_trainable" not in out) or out["n_trainable"].isna().any() or \
           (out.loc[out["arm"].str.endswith("_tx") |
                    out["arm"].eq("zi_unfrozen_equiv"), "n_trainable"]
            .fillna(0).eq(0).any())
    if need:
        bf = activity_param_backfill(run_dir)
        print("  [params] activity summaries carry no param columns -- "
              "backfilled analytically (see activity_param_backfill)")
        for c in ("n_trainable", "n_in_proj_params"):
            if c not in out:
                out[c] = 0
        for arm, (npar, nip) in bf.items():
            if arm.startswith("_"):
                continue
            m = out["arm"] == arm
            out.loc[m, "n_trainable"] = npar
            out.loc[m, "n_in_proj_params"] = nip
        out[["n_trainable", "n_in_proj_params"]] = \
            out[["n_trainable", "n_in_proj_params"]].fillna(0)

    out["_o"] = out["arm"].map({a: i for i, a in enumerate(order)})
    return out.sort_values(["split", "_o"]).drop(columns=["_o"])


def _fmt(v, sd, nd=4):
    if pd.isna(v):
        return "--"
    return f"{v:.{nd}f}" if pd.isna(sd) else f"{v:.{nd}f} ± {sd:.4f}"


def to_markdown(df: pd.DataFrame, r2="R2", mae="MAE_dex") -> str:
    hdr = ("| arm | R² | MAE | n_test | trainable params | of which input proj | "
           "seeds |\n|---|---|---|---|---|---|---|\n")
    body = ""
    for _, r in df.iterrows():
        npar = int(r.get("n_trainable", 0) or 0)
        nip = int(r.get("n_in_proj_params", 0) or 0)
        body += (f"| `{r['arm']}` | {_fmt(r[r2], r.get(r2 + '_sd'))} "
                 f"| {_fmt(r[mae], r.get(mae + '_sd'))} | {int(r['n_test']):,} "
                 f"| {npar:,} | {nip:,} | {r['seeds']} |\n")
    return hdr + body


# Metrics where LOWER is better, so the verdict column can name a winner.
_LOWER_BETTER = {"MAE_dex", "MAE_age_gyr", "RMSE_dex", "MAE", "rmse"}


def verdict(df: pd.DataFrame, a: str, b: str, metrics: list[str]) -> str:
    """`a` vs `b` on EVERY metric, with the effect size in units of seed spread.

    R² alone understates this comparison -- it is bounded and squared-error, so
    on an already-high baseline it compresses the effect that MAE shows plainly
    (age TARS: +4.6% R² but -12.1% MAE). It can also disagree with MAE outright
    when one arm has a tighter core and the other better tails, which is exactly
    what the weak-head rung does on age TARS. Print all of them and let the
    disagreement be visible rather than picking one. [[pooled_metric_outliers]]
    """
    ra = df[df["arm"] == a]
    rb = df[df["arm"] == b]
    if ra.empty or rb.empty:
        return ""
    out = [f"  {a} vs {b}:"]
    for m in metrics:
        if m not in df or pd.isna(ra[m].iloc[0]) or pd.isna(rb[m].iloc[0]):
            continue
        va, vb = float(ra[m].iloc[0]), float(rb[m].iloc[0])
        sd = float(ra.get(m + "_sd", pd.Series([np.nan])).iloc[0] or 0) + \
            float(rb.get(m + "_sd", pd.Series([np.nan])).iloc[0] or 0)
        d = va - vb
        win = a if ((d < 0) == (m in _LOWER_BETTER)) else b
        rel = d / vb * 100 if vb else float("nan")
        ratio = abs(d) / sd if sd else float("nan")
        out.append(f"    {m:14s} {va:9.4f} vs {vb:9.4f}  {rel:+6.1f}%  "
                   f"{ratio:5.1f}x spread  -> {win}")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default=None, help="write the pooled CSV here")
    a = ap.parse_args()

    AGE_M = ["R2", "MAE_dex", "MAE_age_gyr", "RMSE_dex", "acc_10pct", "spearman"]
    ACT_M = ["R2", "MAE", "rmse", "spearman"]
    # Every contrast the ladder was built to make, on every metric.
    PAIRS = [("zi_tx", "frozen_tx"),            # head fixed, input changed
             ("zi_tx", "unfrozen_tx"),          # frozen raw-z_i vs adapted alignment
             ("zi_unfrozen_equiv", "unfrozen_tx"),   # matched param budget
             ("zi_unfrozen_equiv", "zi_tx"),    # capacity control within raw z_i
             ("unfrozen_tx", "frozen_tx")]      # the published unfreezing gain

    print("== age / full TARS benchmark ==")
    age_tars = collect_age(a.run_dir, "age_full_benchmark_tars")
    print(to_markdown(age_tars))
    for x, y in PAIRS:
        print(verdict(age_tars, x, y, AGE_M))

    print("== age / gyro benchmark ==")
    age_gyro = collect_age(a.run_dir, "age_gyro_benchmark")
    print(to_markdown(age_gyro))
    for x, y in PAIRS:
        print(verdict(age_gyro, x, y, AGE_M))

    print("== activity ==")
    act = collect_activity(a.run_dir)
    for split in ("full", "clean"):
        print(f"-- split={split} --")
        sub = act[act["split"] == split]
        print(to_markdown(sub, r2="R2", mae="MAE"))
        for x, y in PAIRS:
            print(verdict(sub, x, y, ACT_M))

    if a.out:
        age_tars.assign(task="age_tars").to_csv(a.out, index=False)
        for nm, d in (("age_gyro", age_gyro), ("activity", act)):
            d.assign(task=nm).to_csv(
                a.out.replace(".csv", f"__{nm}.csv"), index=False)
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
