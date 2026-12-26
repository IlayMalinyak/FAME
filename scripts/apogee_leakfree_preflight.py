"""Pre-flight for the leak-free APOGEE runs: split counts and spectrum coverage.

The dataset replaces a star whose spectrum is missing with a random star of the same split (SkipSample), so
missing spectra do not crash, they silently shrink the sample. This prints how many stars per split really
have a spectrum in the file the loader will open. Run from the code tree with FAME_SKY_SPLIT set.
"""
import os, sys, glob, h5py, numpy as np, astropy.units as u
from astropy.coordinates import SkyCoord
from dataset.dataset import HEALPix   # same import (and pip fallback) as the loader
sys.path.insert(0, os.getcwd())
import src.apogee as A

hdf5 = os.path.join(os.path.dirname(A.get_dfs.__code__.co_consts[1]), 'hdf5_data')   # folder next to the allStar csv
ids = {}
for f in glob.glob(hdf5 + '/healpix_*.h5'):
    with h5py.File(f, 'r') as h:
        d = [x.decode() if isinstance(x, bytes) else str(x) for x in h['designation'][:]]
    ids[int(os.path.basename(f)[8:-3])] = {x[16:-5] if x.startswith('aspcapStar-dr17-') else x for x in d}
print(f'{len(ids)} hdf5 files, {sum(map(len, ids.values()))} spectra in {hdf5}')
hp = HEALPix(nside=16, order='ring', frame='icrs')                                    # same call as the loader
for name, df in zip(('train', 'val', 'test'), A.get_dfs(filter_df=False, labels=['TEFF', 'LOGG', 'FE_H'])):
    pix = hp.skycoord_to_healpix(SkyCoord(ra=df['RA'].values * u.deg, dec=df['DEC'].values * u.deg))
    ok = np.array([str(i) in ids.get(int(p), ()) for i, p in zip(df['APOGEE_ID'], pix)])
    lab = df[['TEFF', 'LOGG', 'FE_H']].notna().sum().to_dict()
    print(f'[preflight] {name}: rows {len(df)}, stars {df["APOGEE_ID"].nunique()}, with spectrum {ok.sum()} ({100*ok.mean():.2f}%), missing {(~ok).sum()}, labels {lab}')
