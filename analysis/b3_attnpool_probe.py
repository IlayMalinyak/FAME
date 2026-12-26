#!/usr/bin/env python3
"""AION-1 vs FAME under a learned attention-pooling probe.

Mean-pooling AION's tokens may undersell it. This probe gives
AION-1 and FAME the SAME readout over their own tokens:

    a_i    = softmax_i( q . LN(t_i) / sqrt(D) )      over VALID tokens only
    pooled = sum_i a_i t_i                           (D-dim, no value projection)
    trained jointly with a linear head (MSE) on the n_train stars only;
    then q is frozen and the Table-1 readout is applied to `pooled`:
    exact-LOOCV ridge (probe_lsmooth_learning_curve.ridge_loocv, same ALPHAS).

Capacity matching: one learned query, no key/value projections, a
parameter-free LayerNorm on the keys, a linear head. Learned params = 2D+1 for
both models (D = 1024 for AION-L, 256 for a FAME modality token), the same
D-scaling a ridge on a D-dim vector already has. q starts at 0, i.e. at the
masked mean pool, so attention can only move away from mean pooling if the
training stars reward it.
Training: AdamW lr 3e-3, wd 1e-4, batch 256, <= 60 epochs,
early stop (patience 6) on a 10 % inner split of the n_train stars; the
ridge readout is then fitted on ALL n_train stars. No test star is touched.

Tokens:
  AION : `run_aion_embeddings.py --pool ragged` store (valid tokens, float16).
  FAME : the 6 per-modality tokens shared__m (64) + residual__m (192) from
         features_permod/features_test.npz, masked by mask__m.
Views scored on the SAME stars, folds and subsamples (paired):
  <aion>_attn, <aion>_blockmean (= Table 1 aion_*blk: mean within survey block,
  concatenated), <aion>_mean, fame_attn, fame_concat (= Table 1 fame_full,
  1536-d), fame_mean.

Folds/subsamples: exact replay of evaluation/aion_table1.py
(rng0 = RandomState(seed) shuffles each target in build_targets order;
n_te = max(200, round(0.25 n)); subsample = RandomState(seed*1000+rep)
.choice(pool, n_tr)). Intersection = has tokens in EVERY --aion store
& [~exclude] & finite label & finite FAME, AND-ed with `has_aion` of every
--has-aion-from npz (pass the six Table-1 *_blk_emb.npz for the exact Table-1
star set).
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

M = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (M, f"{M}/analysis", f"{M}/multimodal_alignment/evaluation/fine_tune"):
    sys.path.insert(0, p)
import review_label_cols as RL  # noqa: E402
from probe_lsmooth_learning_curve import ALPHAS, CATALOG_TARGETS, MODS, build_targets, ridge_loocv  # noqa: E402

N_GRID = [200, 500, 1000, 2000, 5000, 10000, 20000]
FAME = (f"{M}/multimodal_alignment/logs/align_perceiver_min1_recon1pass_cov1_galahabund_"
        "keplernewprot_pat60_s1_alpha1_eps_a1_uni_count10eps/features_permod/features_test.npz")


class Ragged:
    """Valid tokens of a subset of stars, concatenated: tok (T_total, D), off (n+1)."""

    def __init__(self, tok, off, block=None, n_blocks=0):
        self.tok, self.off, self.block, self.n_blocks = tok, off, block, n_blocks

    def batch(self, j, dev):
        """Padded (B, Lmax, D) float32 + mask for local rows j."""
        j = torch.as_tensor(j, device=self.off.device)
        lo, hi = self.off[j], self.off[j + 1]
        L = (hi - lo)
        Lm = int(L.max())
        pos = torch.arange(Lm, device=lo.device)
        mask = pos[None, :] < L[:, None]
        flat = torch.where(mask, lo[:, None] + pos[None, :], torch.zeros_like(lo)[:, None])
        x = self.tok[flat.reshape(-1)].reshape(len(j), Lm, -1).to(dev, torch.float32)
        return x, mask.to(dev)


def aion_store(path, rows, dev):
    """Load the valid tokens of `rows` (probe-row indices) from a ragged store."""
    z = np.load(path)
    D = int(z["dim"])
    mm = np.memmap(path + ".tokens.f16", dtype=np.float16, mode="r", shape=(int(z["n_total"]), D))
    st, ln = z["start"][rows], z["length"][rows]
    assert (ln > 0).all(), "a requested star has no AION tokens"
    off = np.concatenate([[0], np.cumsum(ln)])
    tok = np.empty((off[-1], D), np.float16)
    for k, (s, n) in enumerate(zip(st, ln)):
        tok[off[k]:off[k + 1]] = mm[s:s + n]
    block = z["block"]                                # npz re-reads on every access, and each slice would pin its copy
    blk = np.concatenate([block[s:s + n] for s, n in zip(st, ln)])
    t = torch.from_numpy(tok)
    if dev == "cuda" and t.numel() * 2 < 0.6 * torch.cuda.mem_get_info()[0]:
        t = t.to(dev)
    o = torch.from_numpy(off).to(t.device)
    return Ragged(t, o, torch.from_numpy(blk.astype(np.int64)).to(t.device), len(z["block_names"]))

FMODS = list(MODS)  # FAME tokens read by the probe; --fame-astrometry appends the 7th modality


def fame_store(F, rows, dev):
    tok = np.stack([np.concatenate([F[f"shared__{m}"][rows], F[f"residual__{m}"][rows]], 1) for m in FMODS], 1)
    msk = np.stack([F[f"mask__{m}"][rows] for m in FMODS], 1)
    ln = msk.sum(1)
    assert (ln > 0).all()
    flat = tok[msk]                                   # row-major: star k's valid modalities in MODS order
    off = np.concatenate([[0], np.cumsum(ln)])
    blk = np.nonzero(msk)[1]
    t = torch.from_numpy(flat.astype(np.float16)).to(dev)
    return Ragged(t, torch.from_numpy(off).to(dev), torch.from_numpy(blk).to(dev), len(FMODS))


class AttnPool(torch.nn.Module):
    def __init__(self, D):
        super().__init__()
        self.q = torch.nn.Parameter(torch.zeros(D))
        self.head = torch.nn.Linear(D, 1)

    def pool(self, x, mask):
        k = torch.nn.functional.layer_norm(x, x.shape[-1:])
        s = (k @ self.q) / x.shape[-1] ** 0.5
        a = torch.softmax(s.masked_fill(~mask, float("-inf")), dim=1)
        return (a.unsqueeze(-1) * x).sum(1)

    def forward(self, x, mask):
        return self.head(self.pool(x, mask)).squeeze(-1)


def pooled(store, j, dev, how, model=None, bs=512):
    out = []
    with torch.no_grad():
        for b in range(0, len(j), bs):
            jj = j[b:b + bs]
            x, mask = store.batch(jj, dev)
            if how == "attn":
                out.append(model.pool(x, mask))
            elif how == "mean":
                w = mask.unsqueeze(-1).float()
                out.append((x * w).sum(1) / w.sum(1))
            else:                                     # block: mean within block, concatenated
                lo = store.off[torch.as_tensor(jj, device=store.off.device)]
                pos = torch.arange(mask.shape[1], device=lo.device)
                bid = store.block[torch.where(mask.to(lo.device), lo[:, None] + pos[None, :], torch.zeros_like(lo)[:, None])].to(dev)
                parts = []
                for bi in range(store.n_blocks):
                    w = ((bid == bi) & mask).unsqueeze(-1).float()
                    parts.append((x * w).sum(1) / w.sum(1).clamp(min=1.0))
                out.append(torch.cat(parts, 1))
    return torch.cat(out).double().cpu().numpy()


def train_query(store, j, y, dev, seed, epochs=60, patience=6, bs=256):
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(j), generator=g).numpy()
    n_va = max(1, len(j) // 10)
    va, tr = perm[:n_va], perm[n_va:]
    mu, sd = y[tr].mean(), y[tr].std() + 1e-12   # standardised on the inner-train stars only
    yt = torch.as_tensor((y - mu) / sd, dtype=torch.float32, device=dev)
    model = AttnPool(store.tok.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    best, best_state, bad, ep = np.inf, None, 0, 0
    jt = torch.as_tensor(j, device=store.off.device)
    tr, va = torch.as_tensor(tr), torch.as_tensor(va)
    for ep in range(epochs):
        model.train()
        for b in torch.split(tr[torch.randperm(len(tr), generator=g)], bs):
            x, mask = store.batch(jt[b.to(jt.device)], dev)
            loss = torch.mean((model(x, mask) - yt[b.to(dev)]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():   # chunked: the whole split at once OOMs a 40 GB A100 on 20k-train targets
            v = 0.0
            for b in torch.split(va, bs):
                x, mask = store.batch(jt[b.to(jt.device)], dev)
                v += float(torch.sum((model(x, mask) - yt[b.to(dev)]) ** 2))
            v /= len(va)
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, ep + 1


def r2(yte, p):
    return 1.0 - float(((yte - p) ** 2).sum()) / float(((yte - yte.mean()) ** 2).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aion", nargs="+", required=True, help="name=path of ragged token index npz (e.g. aion_gaia_large=...)")
    ap.add_argument("--fame", default=FAME)
    ap.add_argument("--fame-astrometry", action="store_true", help="also read the astrometry token")
    ap.add_argument("--add-labels", action="store_true", help="also ridge the attention-pooled vector "
                    "with the catalogue (Teff, log g, [Fe/H]) columns (<view>_attn+lab) and with the label-only MLP column "
                    "(<view>_attn+mlpcol), as review_label_cols.py. The query is trained without the labels; "
                    "they enter only at the ridge readout")
    ap.add_argument("--has-aion-from", nargs="*", default=[], help="extra npz whose has_aion is AND-ed in (Table-1 star set)")
    ap.add_argument("--exclude", default="")
    ap.add_argument("--targets", default="activity,logprot,vsini,feh,age,teff,logg")
    ap.add_argument("--ntr", default="max", help="'max' or comma list of n_train")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-n", type=int, default=400, help="aion_table1.py skips targets below this")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.fame_astrometry:
        FMODS.append("astrometry")
    if a.device != "cpu":
        from ridge_gpu import ridge_loocv_torch
        ridge = lambda Xtr, ytr, Xte: ridge_loocv_torch(Xtr, ytr, Xte, ALPHAS, a.device)  # noqa: E731
    else:
        ridge = lambda Xtr, ytr, Xte: ridge_loocv(Xtr, ytr, Xte, ALPHAS)  # noqa: E731
    t0 = time.time()

    F = np.load(a.fame, allow_pickle=True)
    fids = F["star_ids"].astype(np.int64)
    ok = np.ones(len(fids), bool)
    for m in FMODS:
        ok &= np.isfinite(F[f"shared__{m}"]).all(1) & np.isfinite(F[f"residual__{m}"]).all(1)
    aion = dict(s.split("=", 1) for s in a.aion)
    for name, p in aion.items():
        z = np.load(p)
        assert np.array_equal(z["star_ids"].astype(np.int64), fids), f"{name}: star order differs from FAME"
        ok &= z["length"] > 0
    for p in a.has_aion_from:
        z = np.load(p)
        assert np.array_equal(z["star_ids"].astype(np.int64), fids), p
        ok &= z["has_aion"].astype(bool) & np.isfinite(z["aion_emb"]).all(1)
    if a.exclude:
        ok &= ~np.isin(fids, np.load(a.exclude).astype(np.int64))
    print(f"[load] intersection {ok.sum()} / {len(fids)}", flush=True)

    targets = build_targets(F, ["age", "activity", "vsini", "logprot"], catalog=CATALOG_TARGETS)
    want = a.targets.split(",")
    rng0 = np.random.RandomState(a.seed)
    rows = []
    for tname, tinfo in targets.items():
        y = np.asarray(tinfo["y"], float)
        idx = np.flatnonzero(ok & np.isfinite(y))
        if len(idx) < a.min_n:
            print(f"[skip] {tname}: {len(idx)}", flush=True)
            continue
        perm = idx.copy()
        rng0.shuffle(perm)
        n_te = max(200, int(round(0.25 * len(perm))))
        te, pool = perm[:n_te], perm[n_te:]
        if tname not in want:
            continue
        grid = [n for n in N_GRID if n <= len(pool)]
        if not grid:
            print(f"[skip] {tname}: pool {len(pool)} < {N_GRID[0]}", flush=True)
            continue
        ntrs = [max(grid)] if a.ntr == "max" else [int(x) for x in a.ntr.split(",") if int(x) <= len(pool)]
        subs = {(n, r): np.random.RandomState(a.seed * 1000 + r).choice(pool, size=n, replace=False)
                for n in ntrs for r in range(a.reps)}
        need = np.unique(np.concatenate([te, *subs.values()]))
        loc = {g: k for k, g in enumerate(need)}
        L = lambda g: np.array([loc[i] for i in g])  # noqa: E731
        stores = {name: aion_store(p, need, a.device) for name, p in aion.items()}
        stores["fame"] = fame_store(F, need, a.device)
        Xc = np.concatenate([F[f"{p}__{m}"][need] for m in FMODS for p in ("shared", "residual")], 1).astype(np.float64)
        print(f"### {tname} n={len(idx)} pool={len(pool)} test={len(te)} n_tr={ntrs} "
              f"[{time.time() - t0:.0f}s]", flush=True)
        yte, lte = y[te], L(te)
        for (n_tr, rep), sub in subs.items():
            ls, ys = L(sub), y[sub]
            res = dict(target=tname, n_train=n_tr, n_pool=len(pool), n_test=len(te), rep=rep)
            res["fame_concat"] = r2(yte, ridge(Xc[ls], ys, Xc[lte]))
            if a.add_labels:   # same label columns and label-only MLP column as aion_table1.py --add-labels
                Ltr, Lte = RL.label_columns(F["catalog"], F["catalog_labels"], sub, te)
                sd_ = a.seed * 1000 + rep
                mcol = (RL.mlp_probe(Ltr, ys, Ltr, sd_, a.device)[:, None], RL.mlp_probe(Ltr, ys, Lte, sd_, a.device)[:, None])
                res["labels_only"], res["labels_only_mlp"] = r2(yte, RL.labels_only(Ltr, ys, Lte)), r2(yte, mcol[1][:, 0])
            for name, st in stores.items():
                model, ep = train_query(st, ls, ys, a.device, seed=a.seed * 1000 + rep)
                Ptr, Pte = pooled(st, ls, a.device, "attn", model), pooled(st, lte, a.device, "attn", model)
                res[f"{name}_attn"] = r2(yte, ridge(Ptr, ys, Pte))
                if a.add_labels:
                    for tag, (ctr, cte) in (("lab", (Ltr, Lte)), ("mlpcol", mcol)):
                        w = RL.with_labels(lambda A, b, C, _: ridge(A, b, C), Ptr, ys, Pte, ctr, cte, None)
                        res[f"{name}_attn+{tag}"], res[f"{name}_attn+{tag}_unpen"] = r2(yte, w["concat"]), r2(yte, w["unpen"])
                res[f"{name}_attn_epochs"] = ep
                res[f"{name}_mean"] = r2(yte, ridge(pooled(st, ls, a.device, "mean"), ys, pooled(st, lte, a.device, "mean")))
                if name != "fame":
                    res[f"{name}_blockmean"] = r2(yte, ridge(pooled(st, ls, a.device, "block"), ys,
                                                             pooled(st, lte, a.device, "block")))
            rows.append(res)
            print("  " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in res.items()),
                  flush=True)
            pd.DataFrame(rows).to_csv(a.out, index=False)
        del stores
        torch.cuda.empty_cache() if a.device == "cuda" else None

    df = pd.DataFrame(rows)
    if len(df):
        cols = [c for c in df.columns if c not in ("target", "n_train", "n_pool", "n_test", "rep") and not c.endswith("_epochs")]
        med = df.groupby(["target", "n_train"])[cols].median()
        print("\n[median over reps]\n" + med.round(4).to_string())
        for name in aion:
            d = (df["fame_attn"] - df[f"{name}_attn"]).groupby(df["target"]).median()
            print(f"[decision] fame_attn - {name}_attn median per target: " + d.round(4).to_dict().__repr__())
    print(f"[done] {a.out} {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
