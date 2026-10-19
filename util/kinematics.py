import pandas as pd
import numpy as np
from astropy.coordinates import SkyCoord, Distance, Galactocentric
from astropy import units as u


def get_T():
    """
    T matrix from
    "Calculating Galactic Space Velocities and Their Uncertainties, with an Application to the Ursa Major Group"
    Johnson, Dean R. H. ; Soderblom, David R.
    :return: T matrix
    """
    return np.array([[-0.06699, -0.87276, -0.48354],
                     [0.49273, -0.45035, 0.74458],
                     [-0.86760, -0.18837, 0.46020]])

def get_galactic_coordinates(ra, dec, deg=True):
    """
    Calculate the Galactic Coordinates given the equatorial coordinates.
    from "Calculating Galactic Space Velocities and Their Uncertainties, with an Application to the Ursa Major Group"
    Johnson, Dean R. H. ; Soderblom, David R.
    :param ra: RA direction equatorial coordinate
    :param dec: DEC direction equatorial coordinate
    :param deg: True for degrees, False for radians
    :return: galactic coordinates
    """
    if deg:
        ra = np.deg2rad(ra)
        dec = np.deg2rad(dec)
    inputs = np.array([[np.cos(dec)*np.cos(ra)],
                       [np.cos(dec)*np.sin(ra)],
                       [np.sin(dec)]])
    T = get_T()
    outputs = T @ inputs
    outputs = outputs.squeeze()
    b = np.arcsin(outputs[-1])
    l = np.arccos(outputs[0] / np.cos(b))
    return l, b


def galactic_to_cylindrical(l, b, distance, deg=True):
    """
    Transform galactic coordinates (l, b, distance) to cylindrical galactic coordinates (R, θ, Z).

    Parameters:
    -----------
    l : float or array
        Galactic longitude (your 'a' parameter)
    b : float or array
        Galactic latitude (your 'b' parameter)
    distance : float or array
        Distance to the object (in same units as desired R, Z output)
    deg : bool
        True if l, b are in degrees, False if in radians

    Returns:
    --------
    R : float or array
        Cylindrical radius (distance from galactic center projected onto galactic plane)
    theta : float or array
        Azimuthal angle in galactic plane (measured from Sun-GC line)
    Z : float or array
        Height above/below galactic plane
    """
    if deg:
        l = np.deg2rad(l)
        b = np.deg2rad(b)

    # Convert to Cartesian galactic coordinates first
    x = distance * np.cos(b) * np.cos(l)
    y = distance * np.cos(b) * np.sin(l)
    z = distance * np.sin(b)

    # Apply galactocentric transformation
    # Assuming Sun is at (R_sun, 0, Z_sun) in galactic coordinates
    R_sun = 8.34  # kpc - distance from Sun to Galactic Center
    Z_sun = 0.027  # kpc - height of Sun above galactic plane

    # Transform to galactocentric coordinates
    x_gc = x - R_sun  # Shift origin to galactic center
    y_gc = y
    z_gc = z - Z_sun

    # Convert to cylindrical coordinates
    R = np.sqrt(x_gc ** 2 + y_gc ** 2)  # Cylindrical radius
    theta = np.arctan2(y_gc, x_gc)  # Azimuthal angle
    Z = z_gc  # Height above galactic plane

    return (R, theta, Z), (0,0,0)

def get_galactic_velocities(ra, dec, parallax, e_parallax,
                            rv, e_rv, pm_ra, e_pm_ra,
                            pm_dec, e_pm_dec,
                            deg=True,
                            lsr=np.array([9.58, 10.52, 7.01])):
    """
    Calculate the Galactic Velocity Velocity at the given coordinates.
    from "Calculating Galactic Space Velocities and Their Uncertainties, with an Application to the Ursa Major Group"
    Johnson, Dean R. H. ; Soderblom, David R.
    :param ra: RA direction equatorial coordinate
    :param dec: DEC direction equatorial coordinate
    :param parallax: parallax (arcsec)
    :param e_parallax: error parallax (arcsec)
    :param rv: radial velocity (km/s)
    :param e_rv: error radial velocity (km/s)
    :param pm_ra: proper motion in RA direction (arcsec/year)
    :param e_pm_ra: error proper motion in RA direction (arcsec/year)
    :param pm_dec: proper motion in DEC direction (arcsec/year)
    :param e_pm_dec: error proper motion in DEC direction (arcsec/year)
    :param deg: True if ra and dec are given in degrees, False otherwise
    :param lsr: local standard of rest velocities (km/s)
    :return: galactic velocities (km/s), galactic velocities errors (km/s)
    """
    if deg:
        ra, dec = np.deg2rad(ra), np.deg2rad(dec)
    T = get_T()
    A1 = np.array([[np.cos(ra), np.sin(ra), 0],
                   [np.sin(ra), -np.cos(ra), 0],
                   [0, 0, -1]])
    A2 = np.array([[np.cos(dec), 0, -np.sin(dec)],
                   [0, -1, 0],
                   [-np.sin(dec), 0, -np.cos(dec)]
                   ])
    A = A1 @ A2
    B = T @ A
    C = B ** 2
    K = 4.74057
    inputs = np.array([[rv],
                      [K * pm_ra / parallax],
                       [K * pm_dec / parallax]
                       ]
                      )
    outputs = B @ inputs
    err_inputs = np.array([[e_rv ** 2],
                           [(K / parallax) ** 2 * (e_pm_ra * 2 + (pm_ra * e_parallax / parallax) ** 2)],
                           [(K / parallax) ** 2 * (e_pm_dec * 2 + (pm_dec * e_parallax / parallax) ** 2)]])
    err_cross_term = (2 * pm_ra * pm_dec * K ** 2 * e_parallax ** 2 / (parallax ** 4)
                      * np.array([[B[0, 1] * B[0, 2]],
                                   [B[1,1] * B[1,2]],
                                  [B[2,1] * B[2,2]]
                                 ]))
    errors = C @ err_inputs + err_cross_term

    return outputs.squeeze() + lsr, errors.squeeze()


def astropy_velocities(ra, dec, parallax, e_parallax, rv, e_rv, pmra, e_pmra, pmdec, e_pmdec):
    """
    Vectorized version - processes arrays of coordinates at once.
    This is the fastest approach for multiple coordinates.
    """
    # Create the galactocentric frame once
    galcen_frame = Galactocentric(galcen_distance=8.34 * u.kpc, z_sun=27 * u.pc)

    # Create SkyCoord with arrays - this handles vectorization internally
    c = SkyCoord(
        ra=ra * u.degree,
        dec=dec * u.degree,
        distance=Distance(parallax=parallax * u.mas, allow_negative=True),
        pm_ra_cosdec=pmra * u.mas / u.yr,
        pm_dec=pmdec * u.mas / u.yr,
        radial_velocity=rv * u.km / u.s,
        frame='icrs'
    )

    # Transform all coordinates at once
    gc = c.transform_to(galcen_frame)

    # Return as arrays
    return [gc.v_x, gc.v_y, gc.v_z], [np.zeros_like(ra), np.zeros_like(ra), np.zeros_like(ra)]


def astropy_coordinates(ra, dec, parallax, e_parallax):
    """
    Vectorized version - processes arrays of coordinates at once.
    This is the fastest approach for multiple coordinates.
    """
    # Create the galactocentric frame once
    galcen_frame = Galactocentric(galcen_distance=8.34 * u.kpc, z_sun=27 * u.pc)

    # Create SkyCoord with arrays - this handles vectorization internally
    c = SkyCoord(
        ra=ra * u.degree,
        dec=dec * u.degree,
        distance=Distance(parallax=parallax * u.mas, allow_negative=True),
        frame='icrs'
    )

    # Transform all coordinates at once
    c_galcen = c.transform_to(galcen_frame)

    # Return as arrays
    return [c_galcen.x, c_galcen.y, c_galcen.z], [np.zeros_like(ra), np.zeros_like(ra), np.zeros_like(ra)]

def galactic_velocities_wrapper(row, method='manual'):
    """
    Wrapper function to apply get_galactic_velocities to a pandas row
    and return results as a named Series
    """
    if method == 'manual':
        velocities, errors = get_galactic_velocities(
            row['ra'], row['dec'],
            row['parallax'] / 1000, row['parallax_error'] / 1000,
            row['rv'], row['rv_err'],
            row['pmra'] / 1000, row['pmra_error'] / 1000,
            row['pmdec'] / 1000, row['pmdec_error'] / 1000
        )
    else:
        velocities, errors = astropy_velocities(
            row['ra'], row['dec'],
            row['parallax'] / 1000, row['parallax_error'] / 1000,
            row['rv'], row['rv_err'],
            row['pmra'] / 1000, row['pmra_error'] / 1000,
            row['pmdec'] / 1000,  row['pmdec_error'] / 1000

        )

    return pd.Series({
        'U': velocities[0],
        'V': velocities[1],
        'W': velocities[2],
        'e_U': np.sqrt(errors[0]),
        'e_V': np.sqrt(errors[1]),
        'e_W': np.sqrt(errors[2])
    })

def galactic_coordinates_wrapper(row, method='manual'):
    if method == 'astropy':
        coords, errors = astropy_coordinates(
            row['ra'], row['dec'],
            row['parallax'] / 1000, row['parallax_error'] / 1000,
             )

    elif method == 'manual':
        l,b = get_galactic_coordinates(row['ra'], row['dec'])
        coords, errors = galactic_to_cylindrical(l,b, row['parallax'] / 1000, row['parallax_error'] / 1000)

    else:
        raise NotImplementedError(method)

    return pd.Series({
        'R': coords[0],
        'THETA': coords[1],
        'Z': coords[2],
        'e_R': np.sqrt(errors[0]),
        'e_THETA': np.sqrt(errors[1]),
        'e_Z': np.sqrt(errors[2])
    })



def crossmatch_coordinates(df1, df2, ra1_col, dec1_col, ra2_col, dec2_col,
                           radius_arcsec=1.0, return_all_matches=False):
    """
    Cross-match two dataframes based on RA/Dec coordinates.

    Parameters:
    -----------
    df1, df2 : pandas.DataFrame
        Input dataframes to cross-match
    ra1_col, dec1_col : str
        Column names for RA/Dec in df1
    ra2_col, dec2_col : str
        Column names for RA/Dec in df2
    radius_arcsec : float
        Matching radius in arcseconds (default: 1.0)
    return_all_matches : bool
        If True, return all matches within radius. If False, return only closest match.

    Returns:
    --------
    pandas.DataFrame
        Merged dataframe with matches
    """

    # Create SkyCoord objects for both catalogs
    # Assuming coordinates are in degrees (most common for astronomical tables)
    coords1 = SkyCoord(ra=df1[ra1_col].values * u.degree,
                       dec=df1[dec1_col].values * u.degree)

    coords2 = SkyCoord(ra=df2[ra2_col].values * u.degree,
                       dec=df2[dec2_col].values * u.degree)

    # Perform the match
    if return_all_matches:
        # Get all matches within radius (can be multiple matches per source)
        idx2, idx1, d2d, d3d = coords2.search_around_sky(coords1, radius_arcsec * u.arcsec)

        # Create result dataframe
        result = pd.concat([
            df1.iloc[idx1].reset_index(drop=True),
            df2.iloc[idx2].reset_index(drop=True)
        ], axis=1)

        # Add separation column
        result['separation_arcsec'] = d2d.to(u.arcsec).value
        result['idx_df1'] = idx1
        result['idx_df2'] = idx2

    else:
        # Get only the closest match for each source in df1
        idx2, d2d, d3d = coords1.match_to_catalog_sky(coords2)

        # Only keep matches within the specified radius
        good_matches = d2d < radius_arcsec * u.arcsec

        # Create result dataframe
        df1_matched = df1[good_matches].copy().reset_index(drop=True)
        df2_matched = df2.iloc[idx2[good_matches]].copy().reset_index(drop=True)

        result = pd.concat([df1_matched, df2_matched], axis=1)
        result['separation_arcsec'] = d2d[good_matches].to(u.arcsec).value

    return result


def create_volume_limited_sample(df, max_distance_pc=100, min_gaia_g=None, max_gaia_g=20):
    """
    Create a volume-limited sample of binaries

    Parameters:
    -----------
    df : pandas.DataFrame
        Input binary catalog with Gaia data
    max_distance_pc : float
        Maximum distance for volume-limited sample (pc)
    min_gaia_g : float
        Minimum G magnitude (for completeness)
    max_gaia_g : float
        Maximum G magnitude (for detection)

    Returns:
    --------
    df_volume_limited : pandas.DataFrame
        Volume-limited subsample
    """

    # Calculate distances from parallax
    df = df.copy()

    # Remove sources with poor parallax measurements
    parallax_snr_cut = 10
    df = df[df['parallax'] / df['parallax_error'] > parallax_snr_cut]

    # Calculate distance
    df['distance_pc'] = 1000.0 / df['parallax']  # Convert mas to pc

    # Apply distance cut
    df_vol = df[df['distance_pc'] <= max_distance_pc]

    # Apply magnitude cuts for completeness
    if min_gaia_g is not None:
        df_vol = df_vol[df_vol['phot_g_mean_mag'] >= min_gaia_g]
    df_vol = df_vol[df_vol['phot_g_mean_mag'] <= max_gaia_g]

    # Additional quality cuts
    # Remove sources with poor astrometry
    # df_vol = df_vol[df_vol['astrometric_excess_noise'] < 1.0]  # mas
    # df_vol = df_vol[df_vol['ruwe'] < 1.4]  # Renormalized unit weight error

    print(f"Original sample size: {len(df)}")
    print(f"Volume-limited sample size: {len(df_vol)}")
    print(f"Distance range: {df_vol['distance_pc'].min():.1f} - {df_vol['distance_pc'].max():.1f} pc")

    return df_vol

if __name__ == "__main__":
    from astropy.io import ascii
    kinematic_table = ascii.read('../lightPred/tables/kinematic_v.txt').to_pandas()
    kinematic_table['sigma'] = np.sqrt(
        (kinematic_table['U'] ** 2 + kinematic_table['V'] ** 2 + kinematic_table['W'] ** 2) / 3)

    row = kinematic_table.iloc[0]
    velocities, errors = get_galactic_velocities(row['RAdeg'], row['DEdeg'],
                                                 row['Par'] / 1000, row['e_Par'] / 1000,
                                                 row['vr'], row['e_vr'],
                                                 row['pmRA'] / 1000, row['e_pmRA'] / 1000,
                                                 row['pmDE'] / 1000, row['e_pmDE'] / 1000, )
    print(velocities)
    ref_vel = np.array([row['U'], row['V'], row['W']])
    print(ref_vel - velocities)

