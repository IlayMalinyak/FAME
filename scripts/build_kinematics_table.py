"""Compute Galactic kinematic features for every gaia star in the multimodal
master parquet.

Output: ``multimodal_alignment/labeled_datasets/kinematics_dataset.parquet``
with one row per unique ``gaia_source_id``:

    gaia_source_id           int64
    U, V, W                  km/s   (Solar-motion / LSR-corrected; Johnson &
                                     Soderblom 1987 convention via util/kinematics.py)
    e_U, e_V, e_W            km/s   (1σ — propagates RV + parallax error only;
                                     pmra/pmdec errors are NOT in the master
                                     parquet so set to 0 — these errors are
                                     therefore lower bounds)
    sigma                    km/s   sqrt((U² + V² + W²) / 3)
    v_tot                    km/s   sqrt(U² + V² + W²)
    R, THETA, Z              kpc, rad, kpc — galactocentric cylindrical
                                     coordinates from astropy.Galactocentric
                                     (galcen_distance=8.34 kpc, z_sun=27 pc)
    has_uvw                  bool   True iff U/V/W are finite

Designed to be a fine-tune aux signal: high σ tracks kinematically-old (thick
disk / halo) populations and is therefore an age proxy independent of any
gyrochronology / isochrone catalog.

Usage:
    python scripts/build_kinematics_table.py \
        --master $FAME_DATA/multimodal/multimodal_df_min2.parquet \
        --out multimodal_alignment/labeled_datasets/kinematics_dataset.parquet
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Make `util.kinematics` importable when run from repo root
REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from util.kinematics import get_T  # noqa: E402
from util.paths import FAME_DATA

# ---------------------------------------------------------------------------
# Vectorized galactic velocities — same formula as util.kinematics.
# get_galactic_velocities (Johnson & Soderblom 1987), but broadcast over N
# stars so we don't pay a Python-loop / DataFrame.apply tax on 1.3M rows.
# ---------------------------------------------------------------------------

_K = 4.74057  # km/s per (arcsec/yr × pc)
_LSR_DEFAULT = np.array([9.58, 10.52, 7.01])  # Coskunoglu+2011 LSR (km/s)


def galactic_velocities_vec(
    ra_deg: np.ndarray, dec_deg: np.ndarray,
    parallax_arcsec: np.ndarray, e_parallax_arcsec: np.ndarray,
    rv: np.ndarray, e_rv: np.ndarray,
    pm_ra_arcsec_yr: np.ndarray, e_pm_ra_arcsec_yr: np.ndarray,
    pm_dec_arcsec_yr: np.ndarray, e_pm_dec_arcsec_yr: np.ndarray,
    lsr: np.ndarray = _LSR_DEFAULT,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized port of ``util.kinematics.get_galactic_velocities``.

    Returns
    -------
    velocities : (N, 3) array of (U, V, W) in km/s, LSR-corrected.
    var_uvw    : (N, 3) array of σ² for (U, V, W), in (km/s)².
    """
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    N = ra.shape[0]

    cra, sra = np.cos(ra), np.sin(ra)
    cdec, sdec = np.cos(dec), np.sin(dec)

    A1 = np.zeros((N, 3, 3))
    A1[:, 0, 0] = cra;  A1[:, 0, 1] = sra
    A1[:, 1, 0] = sra;  A1[:, 1, 1] = -cra
    A1[:, 2, 2] = -1.0

    A2 = np.zeros((N, 3, 3))
    A2[:, 0, 0] = cdec; A2[:, 0, 2] = -sdec
    A2[:, 1, 1] = -1.0
    A2[:, 2, 0] = -sdec; A2[:, 2, 2] = -cdec

    T = get_T()                                            # (3, 3)
    # B = T @ A1 @ A2, shape (N, 3, 3)
    B = np.einsum("ij,Njk,Nkl->Nil", T, A1, A2)

    inv_par = 1.0 / parallax_arcsec
    inputs = np.stack(
        [rv, _K * pm_ra_arcsec_yr * inv_par, _K * pm_dec_arcsec_yr * inv_par],
        axis=-1,
    )  # (N, 3)

    # outputs = B @ inputs  → (N, 3)
    outputs = np.einsum("Nij,Nj->Ni", B, inputs) + lsr[None, :]

    # Error propagation (matches get_galactic_velocities — including the
    # quirky `e_pm_ra * 2` term in the original; preserving for parity).
    C = B ** 2  # (N, 3, 3)
    err_inputs = np.stack(
        [
            e_rv ** 2,
            (_K * inv_par) ** 2 * (e_pm_ra_arcsec_yr * 2
                + (pm_ra_arcsec_yr * e_parallax_arcsec * inv_par) ** 2),
            (_K * inv_par) ** 2 * (e_pm_dec_arcsec_yr * 2
                + (pm_dec_arcsec_yr * e_parallax_arcsec * inv_par) ** 2),
        ],
        axis=-1,
    )
    err_main = np.einsum("Nij,Nj->Ni", C, err_inputs)

    cross_scalar = (2.0 * pm_ra_arcsec_yr * pm_dec_arcsec_yr
                    * _K ** 2 * e_parallax_arcsec ** 2 * inv_par ** 4)  # (N,)
    cross_vec = np.stack(
        [B[:, 0, 1] * B[:, 0, 2],
         B[:, 1, 1] * B[:, 1, 2],
         B[:, 2, 1] * B[:, 2, 2]],
        axis=-1,
    )  # (N, 3)
    err_cross = cross_scalar[:, None] * cross_vec

    var_uvw = err_main + err_cross
    return outputs, var_uvw


def galactocentric_coords(
    ra_deg: np.ndarray, dec_deg: np.ndarray, parallax_mas: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized galactocentric cylindrical (R, θ, Z) via astropy.

    Uses Distance(parallax=...) which can produce negative distances when
    parallax is negative; we mask those out upstream.
    """
    from astropy import units as u
    from astropy.coordinates import SkyCoord, Distance, Galactocentric

    galcen = Galactocentric(galcen_distance=8.34 * u.kpc, z_sun=27 * u.pc)
    c = SkyCoord(
        ra=ra_deg * u.degree,
        dec=dec_deg * u.degree,
        distance=Distance(parallax=parallax_mas * u.mas, allow_negative=True),
        frame="icrs",
    ).transform_to(galcen)

    x = c.x.to(u.kpc).value
    y = c.y.to(u.kpc).value
    z = c.z.to(u.kpc).value
    R = np.sqrt(x ** 2 + y ** 2)
    theta = np.arctan2(y, x)
    return R, theta, z


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

_NEEDED = [
    "gaia_source_id", "ra", "dec",
    "parallax", "parallax_error",
    "pmra", "pmdec",
    "radial_velocity", "radial_velocity_error",
]


def build(master_path: Path, out_path: Path,
          galactocentric: bool = True) -> None:
    print(f"[kinematics] reading master: {master_path}")
    df = pd.read_parquet(master_path, columns=_NEEDED)
    print(f"  rows: {len(df):,}   unique gaia: {df['gaia_source_id'].nunique():,}")

    df = df.drop_duplicates("gaia_source_id", keep="first").reset_index(drop=True)
    print(f"  after de-dup on gaia_source_id: {len(df):,}")

    need = ["ra", "dec", "parallax", "pmra", "pmdec", "radial_velocity"]
    finite = df[need].notna().all(axis=1) & (df["parallax"] > 0)
    print(f"  with finite kinematics inputs (incl. parallax>0): "
          f"{int(finite.sum()):,} ({finite.mean():.1%})")

    sub = df[finite].copy()
    n = len(sub)

    # Master units are Gaia DR3 native:
    #   parallax, parallax_error: mas
    #   pmra, pmdec:              mas/yr
    #   ra, dec:                  deg
    #   radial_velocity:          km/s
    par   = (sub["parallax"].to_numpy(dtype=np.float64) / 1000.0)         # arcsec
    e_par = (sub["parallax_error"].to_numpy(dtype=np.float64) / 1000.0)   # arcsec
    pmra  = (sub["pmra"].to_numpy(dtype=np.float64) / 1000.0)             # arcsec/yr
    pmdec = (sub["pmdec"].to_numpy(dtype=np.float64) / 1000.0)            # arcsec/yr
    # master parquet has no pmra_error/pmdec_error → zero them (note in header).
    e_pmra  = np.zeros(n, dtype=np.float64)
    e_pmdec = np.zeros(n, dtype=np.float64)

    ra    = sub["ra"].to_numpy(dtype=np.float64)
    dec   = sub["dec"].to_numpy(dtype=np.float64)
    rv    = sub["radial_velocity"].to_numpy(dtype=np.float64)
    e_rv  = sub["radial_velocity_error"].to_numpy(dtype=np.float64)
    # if rv_err missing (rare) treat as 0
    e_rv  = np.where(np.isfinite(e_rv), e_rv, 0.0)

    print(f"[kinematics] computing U/V/W for {n:,} stars (vectorized)...")
    t0 = time.time()
    uvw, var_uvw = galactic_velocities_vec(
        ra, dec, par, e_par, rv, e_rv, pmra, e_pmra, pmdec, e_pmdec,
    )
    print(f"  done in {time.time() - t0:.1f}s")

    if galactocentric:
        print(f"[kinematics] computing galactocentric R,θ,Z via astropy...")
        t0 = time.time()
        R, theta, Z = galactocentric_coords(
            ra, dec, sub["parallax"].to_numpy(dtype=np.float64),
        )
        print(f"  done in {time.time() - t0:.1f}s")
    else:
        # R/THETA/Z are positional confounders excluded from the aux side-channel
        # (see project_kinematics_aux). Skip the heavy astropy transform on the
        # 8M min1 master — aux only consumes U/V/W/sigma + has_uvw.
        print("[kinematics] skipping galactocentric R,θ,Z (--no-galactocentric)")
        R = theta = Z = np.full(n, np.nan)

    U, V, W = uvw[:, 0], uvw[:, 1], uvw[:, 2]
    var_uvw = np.clip(var_uvw, 0.0, None)
    e_U = np.sqrt(var_uvw[:, 0])
    e_V = np.sqrt(var_uvw[:, 1])
    e_W = np.sqrt(var_uvw[:, 2])
    v_tot = np.sqrt(U ** 2 + V ** 2 + W ** 2)
    sigma = np.sqrt((U ** 2 + V ** 2 + W ** 2) / 3.0)
    has_uvw = np.isfinite(U) & np.isfinite(V) & np.isfinite(W)

    print(f"[kinematics] post-compute finite U/V/W: {int(has_uvw.sum()):,} / {n:,}")

    out = pd.DataFrame({
        "gaia_source_id": sub["gaia_source_id"].to_numpy(),
        "U": U, "V": V, "W": W,
        "e_U": e_U, "e_V": e_V, "e_W": e_W,
        "v_tot": v_tot,
        "sigma": sigma,
        "R": R, "THETA": theta, "Z": Z,
        "has_uvw": has_uvw,
    })

    # Summary stats
    print()
    print("[kinematics] summary (finite rows):")
    finite_out = out[out["has_uvw"]]
    for c in ("U", "V", "W", "sigma", "v_tot", "R", "Z"):
        s = finite_out[c]
        print(f"  {c:<6}  n={s.notna().sum():>10,}  "
              f"median={s.median():>8.2f}  "
              f"p5={s.quantile(0.05):>8.2f}  "
              f"p95={s.quantile(0.95):>8.2f}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    print(f"\n[kinematics] wrote {len(out):,} rows → {out_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--master", type=Path,
                   default=Path(f"{FAME_DATA}/multimodal/multimodal_df_min2.parquet"))
    p.add_argument("--out", type=Path,
                   default=REPO / "multimodal_alignment" / "labeled_datasets"
                                 / "kinematics_dataset.parquet")
    p.add_argument("--no-galactocentric", action="store_true",
                   help="skip the astropy R/THETA/Z transform (not used by the "
                        "aux side-channel; recommended for the 8M min1 master)")
    args = p.parse_args()
    build(args.master, args.out, galactocentric=not args.no_galactocentric)


if __name__ == "__main__":
    main()
