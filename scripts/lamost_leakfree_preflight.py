"""Pre-flight for the leak-free LAMOST runs: split counts and spectrum coverage (same idea as apogee_leakfree_preflight.py).

A row whose spectrum is not in its hdf5 file is replaced at load time by a random row of the same split, so missing
spectra silently shrink the sample. Run from the code tree with FAME_SKY_SPLIT set.
"""
import os, sys, glob, h5py, numpy as np, astropy.units as u
from astropy.coordinates import SkyCoord
from dataset.dataset import HEALPix   # same import (and pip fallback) as the loader
sys.path.insert(0, os.getcwd())
import src.lamost as L

hdf5 = os.path.join(os.path.dirname(L.get_or_make_splits.__defaults__[0]), '..', 'lamost', 'hdf5_data')   # ~/work/lamost/hdf5_data
ids = {}
for f in glob.glob(hdf5 + '/healpix_*.h5'):
    with h5py.File(f, 'r') as h:
        ids[int(os.path.basename(f)[8:-3])] = {x.decode() if isinstance(x, bytes) else str(x) for x in h['designation'][:]}
print(f'{len(ids)} hdf5 files, {sum(map(len, ids.values()))} spectra in {hdf5}')
hp = HEALPix(nside=16, order='ring', frame='icrs')                                    # same call as the loader
for name, df in zip(('train', 'val', 'test'), L.get_dfs()):
    pix = hp.skycoord_to_healpix(SkyCoord(ra=df['ra'].values * u.deg, dec=df['dec'].values * u.deg))
    ok = np.array([str(i) in ids.get(int(p), ()) for i, p in zip(df['obsid'], pix)])
    lab = df[['teff', 'logg', 'feh']].notna().sum().to_dict()
    print(f'[preflight] {name}: rows {len(df)}, with spectrum {ok.sum()} ({100*ok.mean():.2f}%), missing {(~ok).sum()}, labels {lab}')
