"""Contaminant injection: blend another star's light curve into a view.

Motivation (docs/tess_crowding_pixel_scale.md, analysis/crowding_as_instrument.py):
neighbour light in the 21" TESS pixel is a STAR-BOUND nuisance — identical in
every sector of a star — so the sector pair design can neither vary it (physics
pair) nor share it across stars (instrument pair), and all three models degrade
identically with crowding. Injection makes it a pair-design nuisance:

  physics pair    same star, two sectors, each view blended with its OWN
                  contaminant (independent draws)  -> shared content = the star
  instrument pair different stars, same sector, SAME contaminant view at the
                  SAME D                            -> shared content = sector
                                                       systematics + contaminant

Blend, in median-normalised flux units (cache channel 1 is x/median - 1, so
flux = 1 + mc for both target and contaminant):

    flux_blend = (flux_t + D * flux_c) / (1 + D)
    mc_blend   = (mc_t + D * mc_c) / (1 + D)

D = neighbour / target flux ratio, drawn from a log-normal fitted to the Gaia
DR3 dilution of the 33.5k TESS-sector test stars at the 21" pixel
(log10 D: median -0.85, quartiles -1.62 / -0.20, p90 +0.34 -> sigma ~ 1.0),
clipped at D_max. A view is injected with probability p_inject; otherwise it is
returned unchanged (bit-for-bit: no recompute is run).

Assumption (mine, not from a paper): the contaminant is another cached view of
the SAME sector (same cadence/systematics epoch as a real neighbour would have)
but not time-aligned to the target's crop window; for a nuisance signal this is
immaterial. Padded regions of either view (mc = 0) blend linearly like data.
"""
from __future__ import annotations

import numpy as np
import torch

from transforms.noise_aug import CH_MC, recompute_channels


class ContaminantInjection:
    def __init__(self, p_inject: float = 0.5, logD_mean: float = -0.85,
                 logD_std: float = 1.0, D_max: float = 10.0,
                 cadence_min: float = 30.0):
        assert 0.0 <= p_inject <= 1.0
        self.p_inject = float(p_inject)
        self.logD_mean = float(logD_mean)
        self.logD_std = float(logD_std)
        self.D_max = float(D_max)
        self.cadence_min = float(cadence_min)

    def sample_D(self, rng: np.random.Generator) -> float:
        """0 with prob 1 - p_inject, else log-normal D clipped at D_max."""
        if rng.random() >= self.p_inject:
            return 0.0
        D = 10.0 ** rng.normal(self.logD_mean, self.logD_std)
        return float(min(D, self.D_max))

    @staticmethod
    def blend_mc(mc_t: np.ndarray, mc_c: np.ndarray, D: float) -> np.ndarray:
        return (np.asarray(mc_t, dtype=np.float64)
                + D * np.asarray(mc_c, dtype=np.float64)) / (1.0 + D)

    def __call__(self, view_t: torch.Tensor, view_c: torch.Tensor,
                 D: float) -> torch.Tensor:
        """view_t, view_c: cached [4, L] tensors. Returns the blended [4, L]
        view with all four channels recomputed; D == 0 returns view_t itself."""
        if D <= 0.0:
            return view_t
        mc = self.blend_mc(view_t[CH_MC].numpy(), view_c[CH_MC].numpy(), D)
        return torch.from_numpy(
            recompute_channels(mc, cadence_min=self.cadence_min)).float()

    def __repr__(self):
        return (f"ContaminantInjection(p_inject={self.p_inject}, "
                f"log10D~N({self.logD_mean},{self.logD_std}), "
                f"D_max={self.D_max})")
