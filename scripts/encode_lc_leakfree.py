"""Encoder cache for the leak-free light-curve encoders trained by lightcurve_encoders/ (flow generator + CausalFM at width 192).

One 192-d vector per star = mean over windows of the pooled physics-branch output z (lightcurve_encoders/: search_kfull.cfm_z / feats_all,
search_tess.cfm_z / model_feats). Only the cfm.* weights of
model_best.pt are used. Every star of every side is encoded (training built inputs for train + val only).

  kepler: windows of 4409 cadences from cadence 0 of raw_npy/<KID>.npy, the first NCW = 10 (search.py); inputs by
          KeplerQuarterDataset as lightcurve_encoders/cluster_ista/causal_inputs_full.py, rounded to float16 as stored there.
          A star shorter than one window gets no row.
  tess:   one window per sector = the 4 channels of its transform-cache row read as float16 (as in training); the cache
          holds every sector of the three sky_v1 frames, single-sector stars included. Mean over ALL sectors of the star (the training-time evaluation used at most 4).
          A sector with std > 1.0 or |mean| > 0.5 of flux / median - 1 (channel 1) is left out of the mean,
          as training dropped such stars (search_tess.ok_multi: the median is near zero and z was NaN);
          a star with no usable sector gets no row. Tmag is not filtered (training used Tmag < 16); it is in ids.parquet.

Output: <cache-root>/<survey>_leakfree_cfm192_<sha256[:12] of model_best.pt>/{features.npy, ids.parquet, metadata.json}
(no targets.npy / predictions.npy).

    python scripts/encode_lc_leakfree.py kepler|tess [--max-stars N] [--check <fixture.npz>]
--check: npz with ids [n] and z [n, 192] from the training code; prints the largest difference to this script's vectors, writes nothing.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [R, R + "/src", R + "/scripts"]
from dataset.kepler_quarter import KeplerQuarterDataset  # noqa: E402
from nn.causal_models import LatentCausalV2Heavy, LatentCausalV2HeavyNoAttn  # noqa: E402
from transforms.transforms import ACF, FFT, Compose, Normalize, ToTensor  # noqa: E402
from util.paths import FAME_DATA, load_yaml

CK = f"{FAME_DATA}/leakfree_encoders/results/leakfree"
SKY = R + "/cache_splits/sky_v1"
W = 192
SURVEY = {
    "kepler": dict(ckpt=f"{CK}/kepler/kfull_fl_cfm192_sup_final/model_best.pt", cfg=R + "/configs/encoders/kepler_leakfree_data_sup.yaml",
                   L=4409, id="KID", labels=["Prot", "logg", "kmag_abs"], block=1),
    "tess": dict(ckpt=f"{CK}/tess/tall_fl_cfm192_sup_final/model_best.pt", cfg=R + "/configs/encoders/tess_leakfree_data_sup.yaml",
                 L=1000, id="TIC", labels=["Prot", "logg", "Tmag_abs"], block=1024),
}
NCW = 10  # lightcurve_encoders/search.py: CW, NCW = 4409, 10
MAX_STD, MAX_MEAN = 1.0, 0.5  # lightcurve_encoders/search_tess.py ok_multi


def build(s):
    """search.py build_causalfm: the leak-free config with every width set to 192; cfm.* weights loaded strictly."""
    cfg = load_yaml(s["cfg"])
    assert cfg["Data"]["model_name"] == "LatentCausalV2HeavyNoAttn" and int(cfg["Data"]["seq_len"]) == s["L"]
    assert cfg["Data"]["prediction_labels"] == s["labels"]
    cfg["CNNEncoder"]["encoder_dims"], cfg["CNNEncoder"]["output_dim"] = [max(8, W // 8), W // 4, W // 2, W], W
    cfg["AstroConformer"]["encoder_dim"] = cfg["AstroConformer"]["output_dim"] = cfg["Conformer"]["encoder_dim"] = W
    cfg["DoubleInputRegressor"]["projector_dim"] = cfg["DoubleInputRegressor"]["feature_dim"] = W
    m = LatentCausalV2HeavyNoAttn(cfg)
    sd = torch.load(s["ckpt"], map_location="cpu")
    m.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("cfm.")}, strict=True)
    return m.eval().cuda(), cfg["Data"]


class Kepler(Dataset):
    """One item per star: its first <= 10 whole windows [nw, 4, 4409]."""

    def __init__(self, d, max_stars):
        self.kid = np.sort(pd.read_parquet(f"{SKY}/kepler.parquet").id.to_numpy(np.int64))[:max_stars]
        self.dir = d["kepler_npy_dir"]
        tf = Compose([ACF(max_lag_day=None, max_len=4409, normalize=False), FFT(seq_len=4409, normalize=False),
                      Normalize(["std", "median_centered"]), ToTensor()])
        self.ds = KeplerQuarterDataset(pd.read_pickle(d["quarter_dataset"]).iloc[:64], seed=43, transforms=tf, seq_len=4409,
                                       prediction_labels=list(d["prediction_labels"]), mode="anchor",
                                       resample_cadence=d.get("resample_cadence"), precomputed_cache=None,
                                       sigma_upper=float(d.get("sigma_upper") or 3.0), sigma_lower=float(d.get("sigma_lower") or 10.0),
                                       sigma_max_iters=int(d.get("sigma_max_iters") or 3), quarter_pts=int(d.get("quarter_pts") or 4409),
                                       npy_dir=self.dir, kepler_cadence_min=float(d.get("kepler_cadence_min") or 29.4244))
        self.ids = pd.DataFrame({"KID": self.kid})

    def __len__(self):
        return len(self.kid)

    def __getitem__(self, i):
        k, p = int(self.kid[i]), f"{self.dir}/{int(self.kid[i])}.npy"
        nw = min(len(np.load(p, mmap_mode="r")) // 4409, NCW) if os.path.exists(p) else 0
        x = [self.ds._get_processed({"path": f"{k}.npy", "idx": j, "sector": j, "off": j * 4409}) for j in range(nw)]
        x = torch.stack(x).float() if nw else torch.zeros(0, 4, 4409)
        x[~torch.isfinite(x).all((1, 2))] = 0  # as stored in training: non-finite window -> zeros, float16 range, float16
        return x.clamp(-6e4, 6e4).half().float(), torch.full((nw,), i)


class Tess(Dataset):
    """One item per block of sectors [n, 4, 1000], in cache file order."""

    def __init__(self, d, max_stars):
        import tess_cache_extras as X   # CACHE and FRAMES paths only
        self.X = X
        fr = pd.concat([pd.read_parquet(X.FRAMES.format(s), columns=["TIC", "tess_paths", "Tmag"]).assign(side=s)
                        for s in ("train", "val", "test")], ignore_index=True).drop_duplicates("TIC").iloc[:max_stars]
        e = fr.tess_paths.map(json.loads)
        star = np.repeat(np.arange(len(fr)), e.map(len))
        e = pd.DataFrame([(z["path"], int(z.get("idx", 0)), z.get("sector")) for zs in e for z in zs], columns=["path", "idx", "sector"])
        e["star"] = star
        e = e.merge(pd.read_parquet(f"{X.CACHE}/index.parquet", columns=["path", "idx", "row"]), on=["path", "idx"], how="left")
        assert e.row.notna().all(), "sectors missing from the transform cache"   # all 6,523,419 sectors of the three frames are in it
        self.e = e.sort_values("row").reset_index(drop=True)
        self.ids = fr[["TIC", "side", "Tmag"]].reset_index(drop=True)
        self.D = None
        print(f"[tess] stars {len(fr):,}; sectors {len(e):,}, of which in the transform cache {int(e.row.notna().sum()):,}", flush=True)

    def __len__(self):
        return -(-len(self.e) // SURVEY["tess"]["block"])

    def __getitem__(self, b):
        if self.D is None:
            self.D = np.load(f"{self.X.CACHE}/data.npy", mmap_mode="r")
        e = self.e.iloc[b * 1024:(b + 1) * 1024]
        x = np.asarray(self.D[e.row.to_numpy(np.int64)])
        h = x.astype(np.float16).astype(np.float32)   # training reads float16
        x = np.where(np.isfinite(h), h, x)   # a few stars exceed float16 in the ACF / FFT channels (training kept those float32)
        return torch.from_numpy(x), torch.from_numpy(e.star.to_numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("survey", choices=list(SURVEY))
    ap.add_argument("--cache-root", default=f"{FAME_DATA}/MultiLLM/data/encoder_cache")
    ap.add_argument("--max-stars", type=int, default=None)
    ap.add_argument("--check", default=None)
    ap.add_argument("--workers", type=int, default=max(1, len(os.sched_getaffinity(0)) - 2))
    ap.add_argument("--variant", choices=["sup", "nolabel"], default="sup")  # nolabel = label-free twin (FAME-SSL)
    a = ap.parse_args()
    s = SURVEY[a.survey]
    if a.variant == "nolabel":  # same architecture and config (lightcurve_encoders/README.md), only the weights differ
        s["ckpt"] = s["ckpt"].replace("results/leakfree/", "results/leakfree_nolabel/").replace("_sup_final", "_nolabel_final")
    sha = hashlib.sha256(open(s["ckpt"], "rb").read()).hexdigest()[:12]
    out = f"{a.cache_root}/{a.survey}_leakfree_{'nolabel_' if a.variant == 'nolabel' else ''}cfm192_{sha}" + (f"_first{a.max_stars}" if a.max_stars else "")
    assert a.check or not os.path.exists(f"{out}/features.npy"), f"{out} exists; refusing to overwrite"
    model, d = build(s)
    ds = (Kepler if a.survey == "kepler" else Tess)(d, a.max_stars)
    n = len(ds.ids)
    acc, cnt, tot = torch.zeros(n, W, dtype=torch.float64), torch.zeros(n), torch.zeros(n)
    t0 = time.time()
    dl = DataLoader(ds, batch_size=None, shuffle=False, num_workers=a.workers)
    for b, (x, i) in enumerate(dl):
        tot.index_add_(0, i, torch.ones(len(i)))
        ok = x[:, 0].abs().sum(1) > 0
        if a.survey == "tess":
            ok &= (x[:, 1].std(1) <= MAX_STD) & (x[:, 1].mean(1).abs() <= MAX_MEAN)
        x, i = x[ok], i[ok]
        for j in range(0, len(x), 512):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                z = LatentCausalV2Heavy._pool(model.physics_encoder(model.stem(x[j:j + 512].cuda()))).float().cpu()
            f = torch.isfinite(z).all(1)
            acc.index_add_(0, i[j:j + 512][f], z[f].double())
            cnt.index_add_(0, i[j:j + 512][f], torch.ones(int(f.sum())))
        if b % 200 == 0:
            print(f"{b + 1} / {len(dl)} blocks, {int(tot.sum()):,} windows, {time.time() - t0:.0f}s", flush=True)
    k = (cnt > 0).numpy()
    feats = (acc[k] / cnt[k, None]).float().numpy()
    ids = ds.ids[k].assign(n_windows=cnt[k].numpy().astype(int), n_windows_dropped=(tot - cnt)[k].numpy().astype(int)).reset_index(drop=True)
    print(f"[{a.survey}] stars with a vector {len(ids):,} of {n:,}; windows used {int(cnt.sum()):,}, left out {int((tot - cnt).sum()):,}; "
          f"feature std over stars {feats.std(0).mean():.4f}", flush=True)
    assert np.isfinite(feats).all() and feats.std(0).mean() > 1e-3, "collapsed or non-finite features"
    if a.check:
        c = np.load(a.check)
        j = pd.Series(np.arange(len(ids)), index=ids[s["id"]].to_numpy()).reindex(c["ids"]).to_numpy()
        assert np.isfinite(j).all(), "fixture ids missing"
        dz = np.abs(feats[j.astype(int)] - c["z"])
        return print(f"[check] {len(j)} stars: max |dz| {dz.max():.3e}, median {np.median(dz):.3e}; z std {c['z'].std():.3f}")
    os.makedirs(out, exist_ok=True)
    np.save(f"{out}/features.npy", feats)
    ids.to_parquet(f"{out}/ids.parquet", index=False)
    json.dump({"modality": os.path.basename(out), "checkpoint_path": s["ckpt"], "checkpoint_hash": sha, "feature_shape": list(feats.shape),
               "n_samples": len(feats), "feature_dim": W, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
               "model_class": "LatentCausalV2HeavyNoAttn (cfm.* of the ISTA flow + CausalFM model), physics z, mean over windows",
               "config_path": s["cfg"], "labels": s["labels"], "job": os.environ.get("SLURM_JOB_ID")}, open(f"{out}/metadata.json", "w"), indent=2)
    print(f"[done] {out}  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
