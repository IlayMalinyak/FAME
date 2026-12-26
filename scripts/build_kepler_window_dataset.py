"""Build the leak-free Kepler 90-day-window dataset for the causal encoders (dataset/kepler_quarter.py).

Every raw_npy/<KID>.npy is ALL of the star's available quarters (Q3-Q16) glued in order, and each quarter has a fixed
number of points (QL below, sum 61726; checked here against every file length). So a point's calendar position is known
for every star, not only for the 91,919 full-grid ones. Window k = calendar points [k*4409, (k+1)*4409), the same slices
the causalFM quarter runs used; a star owns window k when it has every quarter that window touches. `off` is where the
window starts inside the star's own file. Stars need >= 2 windows (anchor + positive).

Labels and split come from src.kepler.get_dfs with the FAME config (adopted Prot with CI80_rel < 0.4, Berger logg,
kmag_abs; split from $FAME_SKY_SPLIT). Prot is stored in days (the triplet dataset takes log10), logg and kmag_abs stay
BOUNDS-normalised; logg goes in `logg_gspphot`, the column TessTripletDataset maps 'logg' to.

Run from the repo root:  FAME_SKY_SPLIT=$PWD/cache_splits/sky_v1 python scripts/build_kepler_window_dataset.py
Output: cache/kepler_window_df_sky_v1.pkl (KID, TIC, Prot, logg_gspphot, kmag_abs, tess_paths, split)
"""
import os, re, sys
import numpy as np, pandas as pd, yaml

M = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, M)
from util.paths import FAME_DATA, load_yaml  # noqa: E402
LP = f"{FAME_DATA}/lightPred"
PTS = 4409
QL = dict(zip(range(3, 17), [4370, 4370, 4634, 4398, 4375, 3279, 4768, 4573, 4754, 4044, 4421, 4757, 4780, 4203]))
EDGE = np.cumsum([0] + [QL[q] for q in range(3, 17)])          # calendar start of Q3..Q16, then the end
N_WIN = EDGE[-1] // PTS                                         # 14
TOUCH = [[q for i, q in enumerate(range(3, 17)) if EDGE[i] < (k + 1) * PTS and EDGE[i + 1] > k * PTS] for k in range(N_WIN)]


def windows(qs):
    """[(k, off)] for the calendar windows whose quarters are all in qs."""
    have = set(qs)
    return [(k, k * PTS - sum(QL[q] for i, q in enumerate(range(3, 17)) if q not in have and EDGE[i + 1] <= k * PTS))
            for k in range(N_WIN) if have.issuperset(TOUCH[k])]


def main():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.savefig = lambda *a, **k: None          # get_dfs writes label histograms into the repo
    from src.kepler import get_dfs
    from util.scalars import BOUNDS
    assert os.environ.get("FAME_SKY_SPLIT"), "set FAME_SKY_SPLIT: this table is for the leak-free runs"
    assert windows(range(3, 17)) == [(k, k * PTS) for k in range(N_WIN)]
    assert windows([3, 4, 6, 7]) == [(0, 0), (4, 4 * PTS - QL[5])] and windows([5, 6, 7])[0] == (2, 2 * PTS - 8740)   # Q5 missing; Q3+Q4 missing

    d = load_yaml(f"{M}/configs/encoders/kepler_leakfree.yaml")["Data"]
    fr = get_dfs(filter_df=False, prot_transform="bounds", activity_proxy_catalog_path=d["activity_proxy_catalog_path"],
                 prot_label_path=d["prot_label_path"], prot_label_col=d["prot_label_col"],
                 prot_label_ci_col=d["prot_label_ci_col"], prot_label_max_ci=d["prot_label_max_ci"])[:3]
    lab = pd.concat([f.assign(split=s) for f, s in zip(fr, ("train", "val", "test"))])
    lab = lab[["KID", "Prot", "logg", "kmag_abs", "split"]].drop_duplicates("KID")
    lab["Prot"] = lab["Prot"] * (BOUNDS["MAX_PROT"] - BOUNDS["MIN_PROT"]) + BOUNDS["MIN_PROT"]   # back to days

    q = pd.read_csv(f"{LP}/tables/all_kepler_samples.csv", usecols=["KID", "data_file_path"]).drop_duplicates("KID")
    q["qs"] = q.data_file_path.apply(lambda s: [int(x) for x in re.findall(r"/Q(\d+)/", s)])
    size = lambda k: (os.path.getsize(f"{LP}/data/raw_npy/{k}.npy") - 128) // 4 if os.path.exists(f"{LP}/data/raw_npy/{k}.npy") else -1
    q["n"] = q.KID.map(size)
    q = q[q.n > 0]
    bad = q[q.n != q.qs.apply(lambda s: sum(QL[x] for x in s))]
    assert len(bad) == 0, f"{len(bad)} files do not match their quarter list, e.g. KID {bad.KID.iloc[0]}"
    q["w"] = q.qs.apply(windows)
    assert all(o >= 0 and o + PTS <= n for w, n in zip(q.w, q.n) for _, o in w)
    q = q[q.w.apply(len) >= 2].merge(lab, on="KID")
    q["tess_paths"] = [[{"path": f"{k}.npy", "idx": i, "sector": i, "off": int(o)} for i, o in w] for k, w in zip(q.KID, q.w)]
    out = q.rename(columns={"logg": "logg_gspphot"}).assign(TIC=q.KID)[
        ["KID", "TIC", "Prot", "logg_gspphot", "kmag_abs", "tess_paths", "split"]].reset_index(drop=True)
    out.to_pickle(f"{M}/cache/kepler_window_df_sky_v1.pkl")
    print(f"[done] {len(out)} stars, {int(q.w.apply(len).sum())} windows")
    print(out.groupby("split").agg(stars=("KID", "size"), Prot=("Prot", "count"), logg=("logg_gspphot", "count"),
                                   kmag_abs=("kmag_abs", "count")).to_string())
    print("stars per window:", np.bincount([i for w in q.w for i, _ in w], minlength=N_WIN).tolist())


if __name__ == "__main__":
    main()
