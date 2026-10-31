"""Tracklet state for follow-up planning: where a moving target was, how it moves, how sure we are.

Assumption (stated, not measured): a straight-line extrapolation has a 1-sigma fractional rate error
of `MODEL_RATE_ERROR`; the position error at the last detection is `sigma_arcsec`. Both are inputs
to the planner and the only uncertainty model used in the simulated experiments.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from asteroid_tracker_agent.utils.geometry import offset_to_sky

MODEL_RATE_ERROR = 0.05
ARCSEC_S_PER_DEG_DAY = 3600.0 / 86400.0


@dataclass(frozen=True)
class TrackState:
    """Last known position of a tracklet (J2000 degrees at `jd`) and its sky motion in arcsec/s."""
    target_id: str
    ra_deg: float
    dec_deg: float
    jd: float
    ra_rate_arcsec_s: float          # eastward on-sky rate (already includes the cos(dec) factor)
    dec_rate_arcsec_s: float         # northward rate
    sigma_arcsec: float = 2.0        # position error at `jd`
    mag: float = 20.0

    @property
    def speed_arcsec_s(self) -> float:
        return math.hypot(self.ra_rate_arcsec_s, self.dec_rate_arcsec_s)

    @property
    def speed_deg_day(self) -> float:
        return self.speed_arcsec_s / ARCSEC_S_PER_DEG_DAY

    def predict(self, jd: float) -> tuple[float, float, float]:
        """(ra, dec, 1-sigma position error in arcsec) by straight-line extrapolation to `jd`."""
        dt = (jd - self.jd) * 86400.0
        ra, dec = offset_to_sky(self.ra_deg, self.dec_deg, self.ra_rate_arcsec_s * dt,
                                self.dec_rate_arcsec_s * dt)
        sigma = math.hypot(self.sigma_arcsec, MODEL_RATE_ERROR * self.speed_arcsec_s * abs(dt))
        return float(ra), float(dec), float(sigma)
