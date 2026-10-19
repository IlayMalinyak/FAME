"""Per-modality preprocessing for the vanilla-supervised baseline.

A supervised baseline is only a fair control if it sees the SAME input
representation the frozen encoders were trained on -- otherwise "supervised from
scratch loses" could just mean "we fed it a different spectrum". Each pipeline
below is copied from the encoder's own training script, cited inline. Do not
tune these to help the baseline; that would break the comparison in the other
direction.

Sources:
  kepler : ``src/kepler.py:1193``      (preprocess_type='DESA')
  tess   : ``src/tess_causal.py:832``
  lamost : ``src/lamost.py:310``
  apogee : ``src/apogee.py:234``

Kepler and TESS differ in a way that is easy to miss and matters: Kepler's DESA
pipeline leads with ``MovingAvg(25)`` and normalizes ``['std','median']``, while
TESS normalizes ``['std','median_centered']`` and applies no moving average, with
ACF/FFT unnormalized. They are reproduced separately rather than shared.
"""
from __future__ import annotations

from transforms.transforms import (ACF, FFT, ActivityProxy, Compose,
                                   GeneralSpectrumPreprocessor, MovingAvg,
                                   Normalize, RobustScaler, ToTensor)

# Sequence lengths the raw multimodal dataset crops/pads to. The dataset pads
# every modality to max(seq_lens), so these set the pre-pad content length.
# Each modality keeps its ENCODER-NATIVE length, taken from that encoder's own
# config. They are deliberately unequal: every modality has its own encoder, so
# there is nothing to gain from a common length and something to lose -- padding
# all four to a shared maximum both dilutes LAMOST and TRUNCATES APOGEE's
# 8575-pixel spectrum.
#   kepler configs/kepler_activity_v2.yaml  seq_len 21600
#   tess   configs/tess_arch_faithful_loggprot.yaml seq_len 1000
#   lamost configs/lamost.yaml              seq_len 4096
#   apogee configs/apogee.yaml              seq_len 8576
DEFAULT_SEQ_LENS = {"kepler": 21600, "tess": 1000, "lamost": 4096,
                    "apogee": 8576, "galah": 14420, "gaia": 340}


def build_transforms(seq_lens: dict[str, int] | None = None) -> dict:
    """Return ``{modality: Compose}`` mirroring each encoder's own pipeline."""
    sl = dict(DEFAULT_SEQ_LENS)
    sl.update(seq_lens or {})

    return {
        # src/kepler.py:1193 -- DESA preprocess WITH the activity proxy. The
        # proxy contributes 2 of the encoder's 6 input channels (proxy_long,
        # proxy_mid); dropping it yields 4 channels and a shape mismatch against
        # the architecture being reproduced. It wants a per-star Prot under
        # `prot_key`, which the supervised master does not carry, so it falls
        # back to `default_prot_days` -- the same fallback the encoder uses for
        # a star with no rotation period.
        "kepler": Compose([
            MovingAvg(25),
            ActivityProxy(long_n_prot=6.0, long_stride_in_prot=1.0,
                          long_window_days=90.0, long_stride_days=9.0,
                          long_max_seq_fraction=0.5, mid_n_prot=1.0,
                          mid_stride_in_prot=1.0, mid_detrend_points=10,
                          default_prot_days=15.0, prot_key="Prot_window"),
            ACF(max_lag_day=None, max_len=int(sl["kepler"])),
            FFT(seq_len=int(sl["kepler"]), normalize=True),
            Normalize(["std", "median"]),
            ToTensor(),
        ]),
        # src/tess_causal.py:832
        "tess": Compose([
            ACF(max_lag_day=None, max_len=int(sl["tess"]), normalize=False),
            FFT(seq_len=int(sl["tess"]), normalize=False),
            Normalize(["std", "median_centered"]),
            ToTensor(),
        ]),
        # src/lamost.py:310
        "lamost": Compose([
            GeneralSpectrumPreprocessor(rv_norm=True, plot_steps=False,
                                        resample=False, continuum_norm=True),
            ToTensor(),
        ]),
        # src/apogee.py:234
        "apogee": Compose([
            GeneralSpectrumPreprocessor(
                wavelength_sections=[(15140, 15800), (15850, 16410),
                                     (16470, 16960)],
                rv_norm=False, plot_steps=False, resample=False,
                continuum_norm=False),
            ToTensor(),
        ]),
        # src/galah.py:277 -- four CCD bands, gaps padded to a common grid.
        "galah": Compose([
            GeneralSpectrumPreprocessor(
                wavelength_sections=[(4713.8, 4903.0), (5648.0, 5873.0),
                                     (6478.0, 6739.0), (7585.0, 7887.0)],
                resample_step=1.55e-5, median_filter_size=3, rv_norm=False,
                resample=False, continuum_norm=False, plot_steps=False,
                pad_gaps=True, full_wavelength_range=(4713.8, 7887.0),
                fill_value=0.0),
            ToTensor(),
        ]),
        # src/gaia.py:220 -- XP fluxes are tiny, so IQR-scale rather than
        # continuum-normalize; there is no continuum at this resolution.
        "gaia": Compose([RobustScaler(eps=1e-18), ToTensor()]),
    }
