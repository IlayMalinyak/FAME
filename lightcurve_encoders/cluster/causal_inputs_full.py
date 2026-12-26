"""CausalFM model inputs for the full-length Kepler set (data_real_full/).

Same reader, processing and transforms per 90-d window of raw_npy as the CausalFM Kepler runs, for EVERY whole
window of 4409 cadences of every train- and val-side star of data_real_full/meta.csv (1 to 14 windows per star, instead
of the first 10 of stars with 1000 d), stored ragged. Test-side stars are not in meta.csv and are never read.
    data_real_full/causal_inputs.npy  float16 [n_window, 4, 4409]  (std-normalized flux, median-centered flux, ACF, FFT)
    data_real_full/causal_index.npy   int64 [n_star, 2]   first window row and number of windows (n // 4409) per meta row
    data_real_full/causal_labels.npy  float32 [n_star, 3] CausalFM's supervised targets (log10 Prot, logg, kmag_abs, as
                                      its dataset returns them): train-side stars from its train table, val-side stars
                                      from its val table (used only inside the validation loss); NaN where absent

python cluster/causal_inputs_full.py <config.yaml>     (run from lightcurve_encoders/)
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

M = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [M, M + "/src"]
from dataset.kepler_quarter import KeplerQuarterDataset  # noqa: E402
from transforms.transforms import ACF, FFT, Compose, Normalize, ToTensor  # noqa: E402

CW, OUT = 4409, "data_real_full"
d = yaml.safe_load(os.path.expandvars(open(sys.argv[1]).read()))["Data"]
assert d["model_name"] == "LatentCausalV2HeavyNoAttn" and int(d["seq_len"]) == CW and list(d["prediction_labels"]) == ["Prot", "logg", "kmag_abs"]
assert not os.path.exists(f"{OUT}/causal_inputs.npy"), f"{OUT}/causal_inputs.npy exists"
meta = pd.read_csv(f"{OUT}/meta.csv")
assert set(meta.side) == {"train", "val"}
nw = (meta.n.to_numpy() // CW).astype(np.int64)
assert nw.max() <= 14
wfirst = np.concatenate([[0], np.cumsum(nw)[:-1]])
W = int(nw.sum())
star_of, k_of = np.repeat(np.arange(len(meta)), nw), np.concatenate([np.arange(k) for k in nw])
print(f"[rows] {len(meta)} stars ({meta.side.value_counts().to_dict()}); whole 90-d windows {W}; stars per window count "
      f"{pd.Series(nw).value_counts().sort_index().to_dict()}; file {W * 4 * CW * 2 / 2**30:.1f} GB", flush=True)
for s in ("train", "val"):
    m = (meta.side == s).to_numpy()
    print(f"[rows] {s}: >= 2 windows {int((m & (nw >= 2)).sum())}, generator-only (< 2 windows) {int((m & (nw < 2)).sum())}, windows {int(nw[m].sum())}", flush=True)

from src.tess import read_df_cache  # noqa: E402


def _load_quarter_dfs(path, sky_survey=None):
    """Load the Kepler-quarter dataset pkl (built by
    scripts/build_kepler_quarter_dataset.py) and split by its 'split' column.
    Instrument = Kepler quarter chunk; mirrors _load_pair_dfs. Returns
    (train_df, val_df, test_df, cls_dict) to mirror get_dfs()."""
    df = read_df_cache(path)
    parts = {s: df[df['split'] == s].reset_index(drop=True)
             for s in ('train', 'val', 'test')}
    if sky_survey:   # leak-free runs: the split comes from $FAME_SKY_SPLIT, not from the pkl
        from util.sky_split import sky_frames
        sky = sky_frames(df, sky_survey, 'KID')
        if sky is not None:
            parts = {s: f.reset_index(drop=True) for s, f in zip(('train', 'val', 'test'), sky)}
    print(f"[quarter] loaded {len(df)} stars from {path} -> "
          f"train {len(parts['train'])} / val {len(parts['val'])} / test {len(parts['test'])}")
    return parts['train'], parts['val'], parts['test'], {}


train_df, val_df, _, _ = _load_quarter_dfs(d["quarter_dataset"], sky_survey="kepler")
tf = Compose([ACF(max_lag_day=None, max_len=CW, normalize=False), FFT(seq_len=CW, normalize=False),
              Normalize(["std", "median_centered"]), ToTensor()])  # the CausalFM training transforms
ds = KeplerQuarterDataset(val_df.iloc[:64], seed=43, transforms=tf, seq_len=CW, prediction_labels=list(d["prediction_labels"]),
                          mode="anchor", resample_cadence=d.get("resample_cadence"), precomputed_cache=None,
                          sigma_upper=float(d.get("sigma_upper") or 3.0), sigma_lower=float(d.get("sigma_lower") or 10.0),
                          sigma_max_iters=int(d.get("sigma_max_iters") or 3), quarter_pts=int(d.get("quarter_pts") or CW),
                          npy_dir=os.environ["KEPLER_NPY_DIR"], kepler_cadence_min=float(d.get("kepler_cadence_min") or 29.4244))

lab = np.full((len(meta), 3), np.nan, np.float32)
kid = meta.KID.astype(np.int64)
for side, df in (("train", train_df), ("val", val_df)):
    t = df.drop_duplicates("KID")
    t = t.set_index(t.KID.astype(np.int64))
    r = np.flatnonzero((meta.side == side).to_numpy())
    hit = kid[r].isin(t.index).to_numpy()
    for j, lbl in enumerate(d["prediction_labels"]):
        v = t[ds.COLUMN_MAP.get(lbl.lower(), lbl)].reindex(kid[r[hit]]).to_numpy(np.float64)
        if lbl.lower() == "prot":
            v = np.where(np.isfinite(v) & (v > 0), np.log10(np.where(v > 0, v, 1.0)), np.nan)
        lab[r[hit], j] = v
    print(f"[labels] {side}-side stars {len(r)}, in CausalFM's {side} table {int(hit.sum())} (table has {len(t)} stars); finite per label "
          f"{np.isfinite(lab[r]).sum(0).tolist()}; mean {np.nanmean(lab[r], 0).round(3).tolist()} std {np.nanstd(lab[r], 0).round(3).tolist()}", flush=True)


class Windows(Dataset):
    def __len__(self):
        return W

    def __getitem__(self, i):
        k = int(k_of[i])
        return ds._get_processed({"path": f"{int(kid[star_of[i]])}.npy", "idx": k, "sector": k, "off": k * CW}), i


X = np.lib.format.open_memmap(f"{OUT}/causal_inputs.tmp.npy", "w+", np.float16, (W, 4, CW))
t0, zero, n, bad, big, mx = time.time(), 0, 0, 0, 0, np.zeros(4)
for x, i in DataLoader(Windows(), batch_size=512, shuffle=False, num_workers=max(1, len(os.sched_getaffinity(0)) - 2)):
    assert tuple(x.shape[1:]) == (4, CW), x.shape
    fin = torch.isfinite(x).all((1, 2))
    bad += int((~fin).sum())
    x[~fin] = 0  # a window with a non-finite value is stored as zeros and counted
    big += int((x.abs().amax((1, 2)) > 6e4).sum())
    x = x.clamp(-6e4, 6e4)  # float16 range; counted
    mx = np.maximum(mx, x.abs().amax((0, 2)).numpy())
    zero += int((x[:, 0].abs().sum(1) == 0).sum()); n += len(x)
    i = i.numpy()
    assert (np.diff(i) == 1).all()
    X[i[0]:i[-1] + 1] = x.numpy().astype(np.float16)
    if (n // 512) % 200 == 0:
        print(f"{n} / {W} windows ({time.time() - t0:.0f}s); per-channel max |x| {mx.round(2).tolist()}", flush=True)
X.flush()
del X
print(f"[built] {n} windows; non-finite (stored as zeros) {bad}; clipped to the float16 range {big}; all-zero channel 0 {zero} ({zero / n:.5f}); "
      f"per-channel max |x| {mx.round(2).tolist()}; {time.time() - t0:.0f}s", flush=True)
assert n == W and zero / n < 0.01, f"all-zero inputs {zero / n:.4f}"
np.save(f"{OUT}/causal_index.npy", np.stack([wfirst, nw], 1))
np.save(f"{OUT}/causal_labels.npy", lab)
os.replace(f"{OUT}/causal_inputs.tmp.npy", f"{OUT}/causal_inputs.npy")
print(f"[done] {OUT}/causal_inputs.npy, causal_index.npy, causal_labels.npy; {time.time() - t0:.0f}s", flush=True)
