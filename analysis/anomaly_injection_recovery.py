"""Calibrate the anomaly screen: how large must a peculiarity be to be found?

The six populations behind `tab:anomaly` give six anecdotes at six unknown
amplitudes, so the screen's null results ("consistent with 0.5") cannot be read
as a sensitivity statement -- we do not know whether the screen missed a large
anomaly or correctly reported a small one. This injects a peculiarity of KNOWN
amplitude into ONE modality of otherwise-normal stars and runs the identical
screen, giving a detection curve instead.

WHERE THE INJECTION HAPPENS. The dataset serves the FROZEN ENCODER OUTPUT z_i,
not raw spectra or light curves, so a perturbation of the observation itself
would require re-running the six unimodal encoders. The injection is therefore
in z_i space, which is exactly the input the alignment module sees, and is a
faithful "this star looks unusual to survey X" intervention on everything
downstream of the encoders.

AMPLITUDE UNITS. The displacement is `alpha` standard deviations of the control
population ALONG THE INJECTED DIRECTION. alpha=1 moves the injected group's mean
by one sigma of the natural star-to-star spread in that direction, which is
directly comparable to the `shift` column of the screen.

DIRECTION MATTERS, so it is a controlled variable:
  top           a random direction inside the top-`n_pc` PCA subspace of the
                control z_i, i.e. a direction the data actually populates;
  null          a random direction in the orthogonal complement -- a place real
                stars never vary -- scaled to the same number of sigma;
  null_matched  the same null direction scaled to the same ABSOLUTE norm as the
                `top` injection at that amplitude.
`null` and `null_matched` separate the two things that differ between a
populated and an unpopulated direction: one sigma in the null space is a far
smaller physical displacement (of order 100x on a spectral encoder), so `null`
alone cannot distinguish "the screen ignores unpopulated directions" from "the
injection was tiny". `null_matched` moves the star just as far and only changes
where it is moved to.
z_i for the spectral encoders is strongly anisotropic (a handful of directions
carry most of the variance), so the `null` arm asks whether the screen is blind
to displacements that are large in norm but occupy unpopulated directions. That
is a real failure mode for a distance-based detector and it is not measurable
from the six catalogue populations.

  python analysis/anomaly_injection_recovery.py --run-dir <RUN> --modality tess_lc
"""
from __future__ import annotations
import argparse, importlib.util, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, Subset

_spec = importlib.util.spec_from_file_location(
    "_acle", Path(__file__).with_name("anomaly_close_loose_ends.py"))
A = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(A)

HAS = {"tess_lc": "has_tess", "kepler_lc": "has_kepler", "lamost": "has_lamost",
       "apogee": "has_apogee", "galah": "has_galah"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--modality", default="tess_lc", choices=sorted(HAS))
    ap.add_argument("--n-host", type=int, default=400,
                    help="how many normal stars receive the injection")
    ap.add_argument("--amplitudes", default="0,0.25,0.5,1,2,4",
                    help="sigma along the injected direction; 0 is the null check")
    ap.add_argument("--subspaces", default="top,null,null_matched")
    ap.add_argument("--n-pc", type=int, default=16)
    ap.add_argument("--n-dirs", type=int, default=3,
                    help="independent random directions per subspace, to average "
                         "over the arbitrary choice of direction")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    RUN = Path(a.run_dir)
    OUT = RUN / "anomaly" / (a.out or f"injection_{a.modality}.parquet")
    if OUT.exists():
        sys.exit(f"[inject] FATAL: refusing to overwrite {OUT}")
    amps = [float(x) for x in a.amplitudes.split(",")]
    subs = [x.strip() for x in a.subspaces.split(",") if x.strip()]
    rng = np.random.default_rng(a.seed)

    from multimodal_alignment.dataset import MultimodalRecordDataset, collate_records
    from multimodal_alignment.evaluation.evaluate_alignment import (
        extract_tokens, _build_module_from_checkpoint)

    m = pd.read_parquet(A.MASTER, columns=["gaia_source_id"] + A.MATCH +
                        ["has_kepler", "has_tess", "has_lamost", "has_apogee", "has_galah"]
                        ).drop_duplicates("gaia_source_id")

    # Hosts: ordinary stars that HAVE the modality being perturbed. Nothing is
    # known to be peculiar about them -- that is the point.
    P = m[A.MATCH].to_numpy(float)
    elig = np.isfinite(P).all(1) & m[HAS[a.modality]].to_numpy().astype(bool)
    gid = m.gaia_source_id.to_numpy()
    hosts = set(rng.choice(gid[elig], size=min(a.n_host, int(elig.sum())),
                           replace=False).astype("int64"))
    ctrl = A.match(m, hosts, None)
    print(f"[inject] modality={a.modality}  hosts={len(hosts)}  controls={len(ctrl)}")
    if len(ctrl) < 50:
        sys.exit("[inject] FATAL: too few controls")
    need = hosts | ctrl

    cfg = json.load(open(RUN / "config.json"))
    ds = MultimodalRecordDataset(
        cache_root=cfg["cache_root"], master_path=cfg["master_path"],
        anchor="gaia_source_id", mode="aligned", modalities=cfg.get("modalities"),
        cache_dirs=cfg.get("cache_dirs"), aux_enabled=bool(cfg.get("aux_enabled", False)),
        aux_stats_path=cfg.get("aux_stats_path"))
    pos = {int(k): i for i, k in enumerate(np.asarray(ds.kids, dtype=np.int64))}
    loader = DataLoader(Subset(ds, sorted(pos[k] for k in need if k in pos)),
                        batch_size=256, shuffle=False, collate_fn=collate_records,
                        num_workers=6)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mod = _build_module_from_checkpoint(torch.load(str(RUN / "best_checkpoint.pt"),
        map_location="cpu", weights_only=False), ds.modality_dims, dev)
    MODS = list(mod.config.modality_dims)
    if a.modality not in MODS:
        sys.exit(f"[inject] FATAL: {a.modality} not in the module: {MODS}")

    def run(perturb):
        ex = extract_tokens(mod, loader, dev, include_raw=True, perturb=perturb)
        ids = np.asarray(ex["star_ids"], np.int64)
        return ex, ids, A.spaces(ex, MODS, len(ids))

    # Baseline pass, unperturbed: gives both the alpha=0 row and the z_i the
    # injection directions are built from.
    ex0, ids, SP0 = run(None)
    keep = np.isin(ids, list(need))
    y = np.isin(ids[keep], list(hosts)).astype(int)
    print(f"[inject] scored stars: n_t={y.sum()} n_c={(1-y).sum()}")

    Z = np.asarray(ex0["raw_features"][a.modality], np.float64)
    present = np.asarray(ex0["modality_mask"][a.modality], bool)
    # Basis from CONTROLS only, so the injected group never defines its own
    # direction; restricted to stars that actually have the modality.
    base = Z[keep][(y == 0) & present[keep]]
    mu = base.mean(0)
    U, S, Vt = np.linalg.svd(base - mu, full_matrices=False)
    print(f"[inject] z_i dim={Z.shape[1]}  controls for basis={len(base)}  "
          f"top-{a.n_pc} variance fraction={ (S[:a.n_pc]**2).sum()/(S**2).sum():.3f}")
    # Hosts were chosen on the master's has_<mod> flag; the encoded mask is the
    # authority. A host without the modality present receives the displacement
    # but the module ignores that slot, so it dilutes the injected fraction --
    # report it rather than let it quietly weaken every amplitude.
    host_present = float(present[keep][y == 1].mean())
    print(f"[inject] hosts with {a.modality} actually present: {host_present*100:.1f}%")
    if host_present < 0.99:
        print(f"[inject] *** {(1-host_present)*100:.1f}% of hosts are NOT perturbed in "
              f"effect; the detection curve is a LOWER bound ***")

    host_ids = np.array(sorted(hosts), dtype=np.int64)
    radius = float(np.median(np.linalg.norm(base - mu, axis=1)))
    print(f"[inject] median ||z_i - mu|| over controls = {radius:.4g}")

    # Precompute one direction per (subspace, dir index) so `null_matched` can
    # borrow the `top` sigma of the SAME index -- same displacement magnitude,
    # different destination.
    dirs = {}
    for di in range(a.n_dirs):
        drng = np.random.default_rng(a.seed * 1000 + di)
        c = drng.normal(size=a.n_pc); c /= np.linalg.norm(c)
        ut = Vt[:a.n_pc].T @ c; ut /= np.linalg.norm(ut)
        st = float(np.std((base - mu) @ ut))
        dirs[("top", di)] = (ut, st)
        cn = drng.normal(size=Vt.shape[0] - a.n_pc)
        if len(cn):
            cn /= np.linalg.norm(cn); un = Vt[a.n_pc:].T @ cn; un /= np.linalg.norm(un)
            sn = float(np.std((base - mu) @ un))
            dirs[("null", di)] = (un, sn)
            dirs[("null_matched", di)] = (un, st)

    rows = []
    for sub in subs:
        for di in range(a.n_dirs):
            if (sub, di) not in dirs:
                print(f"[inject] {sub} dir {di}: no null space available; skipping")
                continue
            u, sigma = dirs[(sub, di)]
            print(f"[inject] {sub} dir {di}: step per unit alpha = {sigma:.4g} "
                  f"({sigma/radius:.4g} of the median radius)")
            for amp in amps:
                if amp == 0 and (sub != subs[0] or di != 0):
                    continue                    # alpha=0 does not depend on u
                if amp == 0:
                    SP = SP0
                else:
                    delta = torch.tensor(u * amp * sigma, dtype=torch.float32, device=dev)
                    hs = set(host_ids.tolist())

                    def perturb(name, t, sids, _d=delta, _h=hs, _mod=a.modality):
                        if name != _mod:
                            return t
                        sel = torch.tensor([int(s) in _h for s in sids],
                                           dtype=torch.bool, device=t.device)
                        if not bool(sel.any()):
                            return t
                        out = t.clone(); out[sel] = out[sel] + _d.to(t.dtype)
                        return out

                    _, ids2, SP = run(perturb)
                    assert np.array_equal(ids2, ids), "star order moved between passes"
                r = {"modality": a.modality, "subspace": sub, "dir": di,
                     "amplitude": amp, "n_t": int(y.sum()), "n_c": int((1 - y).sum()),
                     "n_pc": a.n_pc, "sigma": sigma,
                     "delta_norm": amp * sigma, "radius": radius,
                     "delta_over_radius": amp * sigma / radius,
                     "host_present_frac": host_present}
                for nm, X in SP.items():
                    d_, de_, p_ = A.score(X[keep], y, np.random.default_rng(A.SEED))
                    cd_, sh_ = A.geom(X[keep], y)
                    r[f"dens_{nm}"], r[f"densemp_{nm}"], r[f"probe_{nm}"] = d_, de_, p_
                    r[f"cohen_d_{nm}"], r[f"shift_{nm}"] = cd_, sh_
                rows.append(r)
                print(f"[inject] {sub:4s} dir{di} alpha={amp:<5g} "
                      f"shift={r['shift_residual']:6.1f} dens={r['dens_residual']:.3f} "
                      f"probe={r['probe_residual']:.3f}")

    df = pd.DataFrame(rows)
    df.to_parquet(OUT, index=False)
    print(f"\n[inject] wrote {OUT}  ({len(df)} rows)")
    pd.set_option("display.width", 200)
    g = df.groupby(["subspace", "amplitude"]).agg(
        dnorm=("delta_over_radius", "mean"),
        shift=("shift_residual", "mean"), dens=("dens_residual", "mean"),
        probe=("probe_residual", "mean"), dens_sd=("dens_residual", "std"))
    print("\n=== detection curve, residual space (mean over directions) ===")
    print(g.round(3).to_string())


if __name__ == "__main__":
    main()
