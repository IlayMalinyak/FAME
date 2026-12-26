"""Clean Dynamo light curves as one float32 array, the star split, and the fixed forecasting eval tasks.

Flux is relative: flux / median - 1. Only non-host stars with P <= 50 d are used (hosts are kept for detection later).
Build once (idempotent, rebuild picks up new chunks):  python data.py
Kepler mimic stages for the same stars (rerun after any rebuild):  python data.py variants
"""
import os
import sys
import numpy as np
import pandas as pd
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from util.paths import FAME_DATA  # noqa: E402

DYNAMO = f"{FAME_DATA}/Dynamo"
PREFIX = {"clean": "", "sys": "s_", "noise": "n_", "mimic": "m_"}  # method-name prefix for each input series
ROOT = f"{DYNAMO}/dataset_v4_lifetime"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
N_T = 48000
DT = 1000 / N_T                 # days per cadence
CTX_DAYS = (16, 32, 64, 128)    # context lengths evaluated
MAX_CTX = int(128 / DT)         # 6144 cadences
HORIZON = int(64 / DT)          # 3072 cadences forecast
N_TEST, N_VAL, ORIGINS_PER_STAR = 300, 200, 3
P_MAX = 50.0


def build():
    props = pd.read_csv(f"{ROOT}/simulation_properties.csv",
                        usecols=["Simulation Number", "Period", "Decay Time", "Shear", "Spot Coverage pct", "Teff", "simulate_planet"])
    props = props.rename(columns={"Simulation Number": "sim_id", "Decay Time": "tau_over_P", "Spot Coverage pct": "spot_cov"})
    firsts = sorted(int(f[6:-4]) for f in os.listdir(f"{ROOT}/lc/Kepler") if f.startswith("chunk_") and f.endswith(".pqt"))
    keep = props[(props.simulate_planet == 0) & (props.Period <= P_MAX)].set_index("sim_id")
    flux, ids = [], []
    for first in firsts:
        try:
            lc = pd.read_parquet(f"{ROOT}/lc/Kepler/chunk_{first}.pqt", columns=["flux", "sim_id"])
        except Exception as e:  # chunk still being written by the generation chain
            print(f"skip chunk_{first}: {e}")
            continue
        for sid, g in lc.groupby("sim_id", sort=True):
            if sid in keep.index and len(g) == N_T:
                f = g.flux.to_numpy()
                flux.append((f / np.median(f) - 1).astype(np.float32))
                ids.append(sid)
    os.makedirs(OUT, exist_ok=True)
    np.save(f"{OUT}/flux.npy", np.stack(flux))
    meta = keep.loc[ids].reset_index()[["sim_id", "Period", "tau_over_P", "Shear", "spot_cov", "Teff"]]
    split = np.array(["train"] * len(meta), dtype=object)
    frozen = np.flatnonzero(meta.sim_id < 10000)  # ids < 10000 are complete, so test/val stay fixed across rebuilds
    perm = np.random.default_rng(0).permutation(frozen)
    split[perm[:N_TEST]], split[perm[N_TEST:N_TEST + N_VAL]] = "test", "val"
    meta["split"] = split
    meta.to_csv(f"{OUT}/meta.csv", index=False)
    tasks = []  # fixed origins: forecast starts at cadence `origin`, context is flux[origin - ctx : origin]
    for row in np.flatnonzero(split != "train"):
        for o in np.random.default_rng(int(meta.sim_id[row])).integers(MAX_CTX, N_T - HORIZON, ORIGINS_PER_STAR):
            tasks.append((row, int(meta.sim_id[row]), int(o), meta.split[row]))
    pd.DataFrame(tasks, columns=["row", "sim_id", "origin", "split"]).to_csv(f"{OUT}/tasks.csv", index=False)
    print(f"{len(meta)} stars ({(split == 'train').sum()} train), {len(tasks)} eval tasks -> {OUT}")


def _variants(a):
    """Rerun Dynamo's mimic for one star, keeping the stages: clean + background (noise), clean + CBV + gaps (sys), both (mimic)."""
    sid, row, clean = a
    from Dynamo.background import add_background
    from Dynamo.kepler_mimic import pdc_stitch, pick_gap_mask
    rng = np.random.default_rng([sid, 97])  # same draws, in the same order, as Dynamo.kepler_mimic.mimic_kepler
    noisy = add_background(np.arange(N_T) * DT, clean, row, instrument="Kepler", seed=sid, mag=float(row["Kp"]))[0]
    mask = pick_gap_mask(*_BANK, N_T, rng)
    channels = rng.integers(len(next(iter(_CBVS.values()))), size=4)
    rel = lambda x: (x / np.median(x) - 1).astype(np.float32)
    return rel(noisy), rel(pdc_stitch(clean, mask, cbvs=_CBVS, channels=channels)), rel(pdc_stitch(noisy, mask, cbvs=_CBVS, channels=channels)), mask


def build_variants(n_proc=8):
    """data/{noise,sys,mimic,gaps}.npy aligned with flux.npy, and meta has_mimic, noise, snr. Checks each mimic against Dynamo's stored file."""
    global _BANK, _CBVS
    sys.dont_write_bytecode = True  # nothing may be written into Dynamo/
    sys.path.insert(0, DYNAMO)
    from Dynamo.kepler_mimic import load_cbvs
    g = np.load(f"{DYNAMO}/data/kepler_gap_templates.npz")
    _BANK, _CBVS = (g["templates"], g["lengths"]), load_cbvs(f"{DYNAMO}/kepler_cbv")
    flux, meta, _ = load()
    props = pd.read_csv(f"{ROOT}/simulation_properties.csv")
    rows = [i for i, sid in enumerate(meta.sim_id) if os.path.exists(f"{ROOT}/kepler_npy_cbv/{sid}.npy")]
    mm = {k: np.lib.format.open_memmap(f"{OUT}/{k}.npy", mode="w+", dtype=bool if k == "gaps" else np.float32, shape=(len(meta), N_T)) for k in ("noise", "sys", "mimic", "gaps")}
    jobs = ((int(meta.sim_id[i]), props.iloc[int(meta.sim_id[i])], 1.0 + np.asarray(flux[i], np.float64)) for i in rows)
    ok, noise, snr, err = np.zeros(len(meta), bool), np.full(len(meta), np.nan), np.full(len(meta), np.nan), []
    with Pool(n_proc) as pool:
        for i, (n_, s_, m_, g_) in zip(rows, pool.imap(_variants, jobs, chunksize=8)):
            stored = np.load(f"{ROOT}/kepler_npy_cbv/{meta.sim_id[i]}.npy").astype(np.float64)
            stored = stored / np.median(stored) - 1
            err.append(np.abs(m_ - stored).max() / np.std(stored))
            mm["noise"][i], mm["sys"][i], mm["mimic"][i], mm["gaps"][i] = n_, s_, m_, g_
            ok[i], noise[i] = True, np.std((m_ - s_)[~g_])
            snr[i] = np.std(s_[~g_]) / noise[i]
    for v in mm.values():
        v.flush()
    meta["has_mimic"], meta["noise"], meta["snr"] = ok, noise, snr
    meta.to_csv(f"{OUT}/meta.csv", index=False)
    print(f"{ok.sum()} stars, {(ok & (meta.split == 'train')).sum()} train; mimic vs stored file, max error / star std: median {np.median(err):.2g}, worst {np.max(err):.2g}")


def load_series(name):
    """(flux [n_star, 48000] memmap, filled-gap mask or None) for clean, sys, noise or mimic."""
    if name == "clean":
        return load()[0], None
    return np.load(f"{OUT}/{name}.npy", mmap_mode="r"), np.load(f"{OUT}/gaps.npy", mmap_mode="r") if name in ("sys", "mimic") else None


def load():
    """(flux [n_star, 48000] float32 memmap, meta DataFrame, tasks DataFrame)."""
    return np.load(f"{OUT}/flux.npy", mmap_mode="r"), pd.read_csv(f"{OUT}/meta.csv"), pd.read_csv(f"{OUT}/tasks.csv")


if __name__ == "__main__":
    build_variants() if sys.argv[1:] == ["variants"] else build()
