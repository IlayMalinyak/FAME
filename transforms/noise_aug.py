"""
Step 1 of the noise-injection task: brightness-degradation augmentation.

For a star of magnitude m, draw dm ~ U(0, dmax) and add white Gaussian noise to
the MEDIAN-CENTRED flux with

    sigma_add^2 = max(0, sigma_floor(m + dm)^2 - sigma_floor(m)^2)

so the degraded copy has the photon-noise level of a star that is `dm`
magnitudes fainter. `sigma_floor` is the empirical envelope fitted in Step 0
(`analysis/noise_floor_model.py`).

CRITICAL: every derived channel is recomputed from the noised flux. Injecting
noise into the flux channel alone would leave the shortcut carrier intact in the
ACF and FFT channels - the single most likely implementation error, which
`tests/test_noise_aug.py` asserts against.

Channel layout (precompute cache, `scripts/precompute_tess_transforms.py`):
    Compose([ACF(max_lag_day=None, max_len=seq_len, normalize=False),
             FFT(seq_len=seq_len, normalize=False),
             Normalize(['std', 'median_centered'])])
    0 = Normalize('std')             (x - mean) / std
    1 = Normalize('median_centered') x / median - 1     <- the noise goes here
    2 = ACF   \_ computed BEFORE Normalize, i.e. on x/median = channel 1 + 1,
    3 = FFT   /  and with normalize=False (no savgol, no z-score).
Channel 1 is a sufficient statistic for all four: channel 0 is an affine
rescaling of it, and ACF is affine-invariant. |rfft| is NOT - see
`recompute_channels` for the +1 that the FFT channel requires.
"""
from __future__ import annotations

import numpy as np

from transforms.transforms import ACF, FFT, Normalize

CH_STD, CH_MC, CH_ACF, CH_FFT = 0, 1, 2, 3


def _fit(arr, n: int) -> np.ndarray:
    """nan_to_num + pad/truncate to n, exactly as _concat_channels does."""
    v = np.nan_to_num(np.asarray(arr, dtype=np.float32)).squeeze()
    return np.pad(v, (0, n - len(v))) if len(v) < n else v[:n]


def recompute_channels(flux_mc: np.ndarray, cadence_min: float = 30.0,
                       seq_len: int | None = None) -> np.ndarray:
    """All four channels from a median-centred flux series.

    Must reproduce the cached representation bit-for-bit when no noise has been
    added, or the contrastive term is asked to be invariant to a pipeline
    artefact rather than to brightness. Two details make that work, both learned
    the hard way (a Delta m = 0 recompute differed from the cache by 17-70 % in
    ACF and 134-507 % in FFT until they were fixed):

    1. `normalize=False`. The training Compose in
       scripts/precompute_tess_transforms.py passes it explicitly; the transform
       classes default to True, which savgol-smooths over a 1-day window and
       z-scores first. That both changes the channel AND filters out most of the
       white noise we inject - the augmentation would barely move the ACF.
    2. ACF/FFT run BEFORE Normalize in that Compose, i.e. on the median-
       NORMALISED flux x/median, which is one plus the median-centred channel.
       ACF is affine-invariant so the offset is moot there, but |rfft| is not:
       omitting the +1 corrupts the low-frequency bins (the DC bin is a constant
       log(seq_len) in the cache).

    Channels 0 and 1 need no offset: (x - mean) / std is affine-invariant, and
    the median-centred channel is the input itself.
    """
    x = np.asarray(flux_mc, dtype=np.float64).squeeze()
    n = len(x)
    lag = int(seq_len or n)
    # the series ACF/FFT saw in the training Compose, before Normalize
    raw = x + 1.0
    info = {'cadence_min': cadence_min}
    out = np.empty((4, n), dtype=np.float32)

    std = np.std(x)
    out[CH_STD] = (x - np.mean(x)) / (std if std > 0 else 1.0)
    out[CH_MC] = x

    info_acf = dict(info)
    ACF(max_lag_day=None, max_len=lag, normalize=False)(raw.copy(), None, info_acf)
    out[CH_ACF] = _fit(info_acf['acf'], n)

    info_fft = dict(info)
    FFT(seq_len=lag, normalize=False)(raw.copy(), None, info_fft)
    out[CH_FFT] = _fit(info_fft['fft'], n)
    return out


class BrightnessDegradation:
    """Draws dm and returns the degraded 4-channel view.

    Parameters
    ----------
    floor : analysis.noise_floor_model.NoiseFloor
    dmax : float
        Maximum degradation in magnitudes. The draw is additionally capped so
        that m + dm never leaves the magnitude range the floor was fitted on.
    """

    def __init__(self, floor, dmax=2.0, cadence_min=30.0):
        self.floor = floor
        self.dmax = float(dmax)
        self.cadence_min = float(cadence_min)
        self.n_draws = 0                      # instrumentation for the tests

    # ── the two halves, kept separate so tests can drive them independently ──
    def sample_dmag(self, mag, rng: np.random.Generator | np.random.RandomState):
        """dm ~ U(0, min(dmax, mag_max - m)), INDEPENDENTLY per call.

        One call = one view. Callers must never share a draw between the two
        members of a positive pair, or between anchors and negatives: that
        silently removes the level-invariance constraint (see the test suite).
        """
        m = np.asarray(mag, dtype=float)
        hi = np.clip(self.floor.mag_max - m, 0.0, self.dmax)
        u = rng.random(size=m.shape) if hasattr(rng, 'random') \
            else rng.random_sample(size=m.shape)
        self.n_draws += int(np.size(m))
        return u * hi

    def sigma_add(self, mag, dmag):
        return self.floor.sigma_add(mag, dmag)

    def __call__(self, flux_mc, mag, rng, dmag=None, return_meta=False):
        """Degrade one view. `flux_mc` is channel 1 (median-centred flux)."""
        if dmag is None:
            dmag = float(np.atleast_1d(self.sample_dmag(np.float64(mag), rng))[0])
        s = float(np.atleast_1d(self.sigma_add(np.float64(mag), dmag))[0])
        x = np.asarray(flux_mc, dtype=np.float64).squeeze()
        noise = (rng.normal(0.0, s, size=x.shape) if s > 0
                 else np.zeros_like(x))
        ch = recompute_channels(x + noise, self.cadence_min)
        if return_meta:
            return ch, dict(dmag=float(dmag), sigma_add=s,
                            sigma_before=float(self.floor(mag)),
                            sigma_after=float(self.floor(mag + dmag)))
        return ch
