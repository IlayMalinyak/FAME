from __future__ import annotations
BOUNDS = {
    'MAX_TEFF': 7500, 'MIN_TEFF': 3000,
    'MAX_LOGG': 5.0, 'MIN_LOGG': 0,
    'MAX_FEH': 0.5, 'MIN_FEH': -3,
    'MAX_FE_H': 0.5, 'MIN_FE_H': -3,
    'MAX_PROT': 70, 'MIN_PROT': 0,
    'MAX_LOGRHKCL': 0.0, 'MIN_LOGRHKCL': -5.0,
    'MAX_RUWE': 10, 'MIN_RUWE': 0,
    "MAX_TMAG_ABS": 10, "MIN_TMAG_ABS": -7,
    "MAX_KMAG_ABS": 10, "MIN_KMAG_ABS": -7,
    # New fields derived from dataset stats
    'MAX_VSINI': 150.0, 'MIN_VSINI': 0.0,
    'MAX_VBROAD': 150.0, 'MIN_VBROAD': 0.0,
    'MAX_AG_GSPPHOT': 8.0, 'MIN_AG_GSPPHOT': 0.0,
    'MAX_MH_GSPPHOT': 0.5, 'MIN_MH_GSPPHOT': -3.0,
    'MAX_DISTANCE_GSPPHOT': 35000.0, 'MIN_DISTANCE_GSPPHOT': 0.0,
    'MAX_PARALLAX': 300.0, 'MIN_PARALLAX': -15.0,
    'MAX_PARALLAX_ERROR': 2.0, 'MIN_PARALLAX_ERROR': 0.0,
    'MAX_PMRA': 3000.0, 'MIN_PMRA': -2000.0,
    'MAX_PMDEC': 1000.0, 'MIN_PMDEC': -2000.0,
    'MAX_PHOT_G_MEAN_MAG': 22.0, 'MIN_PHOT_G_MEAN_MAG': 0.0,
    'MAX_PHOT_BP_MEAN_MAG': 25.0, 'MIN_PHOT_BP_MEAN_MAG': 0.0,
    'MAX_PHOT_RP_MEAN_MAG': 20.0, 'MIN_PHOT_RP_MEAN_MAG': 0.0,
    'MAX_RADIAL_VELOCITY': 600.0, 'MIN_RADIAL_VELOCITY': -600.0,
    'MAX_RADIAL_VELOCITY_ERROR': 100.0, 'MIN_RADIAL_VELOCITY_ERROR': 0.0,
    'MAX_NON_SINGLE_STAR': 10.0, 'MIN_NON_SINGLE_STAR': 0.0,
    'MAX_ASTROMETRIC_EXCESS_NOISE': 200.0, 'MIN_ASTROMETRIC_EXCESS_NOISE': 0.0,
    # [X/Fe] abundance ratios — shared keys for APOGEE (X_FE) and GALAH (x_fe,
    # upper-cased at lookup). Values are flag-gated + clipped to |X/Fe| < 2 at
    # dataset build time; +-1 bounds put typical disk-star values well inside [0,1].
    'MAX_C_FE': 1.0, 'MIN_C_FE': -1.0,
    'MAX_N_FE': 1.0, 'MIN_N_FE': -1.0,
    'MAX_O_FE': 1.0, 'MIN_O_FE': -1.0,
    'MAX_NA_FE': 1.0, 'MIN_NA_FE': -1.0,
    'MAX_MG_FE': 1.0, 'MIN_MG_FE': -1.0,
    'MAX_AL_FE': 1.0, 'MIN_AL_FE': -1.0,
    'MAX_SI_FE': 1.0, 'MIN_SI_FE': -1.0,
    'MAX_CA_FE': 1.0, 'MIN_CA_FE': -1.0,
    'MAX_TI_FE': 1.0, 'MIN_TI_FE': -1.0,
    'MAX_CR_FE': 1.0, 'MIN_CR_FE': -1.0,
    'MAX_MN_FE': 1.0, 'MIN_MN_FE': -1.0,
    'MAX_NI_FE': 1.0, 'MIN_NI_FE': -1.0,
    'MAX_Y_FE': 1.0, 'MIN_Y_FE': -1.0,
    'MAX_BA_FE': 1.5, 'MIN_BA_FE': -1.0,  # Ba stars reach [Ba/Fe] ~ +1.5
    'MAX_EU_FE': 1.0, 'MIN_EU_FE': -1.0,
    'MAX_CE_FE': 1.0, 'MIN_CE_FE': -1.0,
}

LOG_COLS = [
        'parallax', 'parallax_error', 'distance_gspphot', 
        'ruwe', 'astrometric_excess_noise'
    ]

CATEGORICAL_COLS = ['phot_variable_flag']

