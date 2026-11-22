"""A telescope wrapper that plate-solves every picture its backend saves.

`ExposureResult.solved` then means what the safety layer assumes it means: the picture really was tied to the
sky against the reference catalogue (SafeTelescope stops a sequence after repeated unsolved pictures), and
`pointing_error_arcsec` is the measured offset between where the mount said it pointed and where the
picture really points, and `center_ra_deg/center_dec_deg` is where it really points (the safety layer checks
from successive pictures that the mount follows the commanded motion). Everything else is passed straight
through to the backend.
"""
from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from asteroid_tracker_agent.imaging.solver import solve_file
from asteroid_tracker_agent.interfaces.telescope import (
    CommandResult,
    ExposureResult,
    SafetyState,
    TelescopeInterface,
    TelescopeStatus,
)

CatalogFor = Callable[[float, float, float], pd.DataFrame]     # (ra_deg, dec_deg, jd) -> reference stars


class PlateSolvingTelescope(TelescopeInterface):
    def __init__(self, inner: TelescopeInterface, catalog_for: CatalogFor, fwhm_arcsec: float = 2.5,
                 write_wcs: bool = True, blind=None):
        """blind: when the picture does not solve from the mount's pointing (more than about 2 arcmin off), a
        blind solver called as blind(image_path, ra_hint, dec_hint) -> imaging.blind.BlindSolution, e.g.
        `lambda p, ra, dec: astap_solve(p, ra, dec, radius_deg=5, fov_deg=0.4)`; its answer is the new start."""
        self.inner, self.catalog_for, self.blind = inner, catalog_for, blind
        self.fwhm_arcsec, self.write_wcs = fwhm_arcsec, write_wcs
        self.solves: list = []                                   # one SolveReport per picture

    @property
    def capabilities(self):                                      # what the backend can do
        return self.inner.capabilities

    def _blind_then_fine(self, res: ExposureResult, first):
        """Find the pointing blind, then fit the picture against the catalogue around that pointing."""
        try:
            b = self.blind(res.image_path, res.ra_deg, res.dec_deg)
        except Exception as exc:
            first.message = f"{first.message}; blind solve error: {type(exc).__name__}: {exc}"
            return first
        if not b.solved:
            first.message = f"{first.message}; blind solve: {b.message}"
            return first
        try:
            catalog = self.catalog_for(b.ra_deg, b.dec_deg, res.jd_start)
            rep = solve_file(res.image_path, catalog, write_wcs=self.write_wcs, fwhm_arcsec=self.fwhm_arcsec, start=b)
        except Exception as exc:
            first.message = f"{first.message}; {b.message}, then plate solve error: {type(exc).__name__}: {exc}"
            return first
        rep.message = f"{b.message} (the mount's pointing was too far off for the first try); {rep.message}"
        return rep

    def now_jd(self) -> float:
        return self.inner.now_jd()

    def get_status(self) -> TelescopeStatus:
        return self.inner.get_status()

    def get_safety_state(self) -> SafetyState:
        return self.inner.get_safety_state()

    def unpark(self) -> CommandResult:
        return self.inner.unpark()

    def slew(self, ra_deg: float, dec_deg: float) -> CommandResult:
        return self.inner.slew(ra_deg, dec_deg)

    def set_tracking_rates(self, ra_rate_arcsec_s: float, dec_rate_arcsec_s: float) -> CommandResult:
        return self.inner.set_tracking_rates(ra_rate_arcsec_s, dec_rate_arcsec_s)

    def wait_until(self, jd: float) -> CommandResult:
        return self.inner.wait_until(jd)

    def abort(self) -> CommandResult:
        return self.inner.abort()

    def park(self) -> CommandResult:
        return self.inner.park()

    def expose(self, duration_s: float, filter_name: str = "r") -> ExposureResult:
        res = self.inner.expose(duration_s, filter_name)
        if not res.ok:
            return res
        if not res.image_path:
            res.solved, res.message = False, f"{res.message}; no picture saved, so nothing to plate-solve"
            return res
        try:
            catalog = self.catalog_for(res.ra_deg, res.dec_deg, res.jd_start)
            rep = solve_file(res.image_path, catalog, write_wcs=self.write_wcs, fwhm_arcsec=self.fwhm_arcsec)
        except Exception as exc:                                 # a solver problem is an unsolved picture, not a crash
            res.solved, res.pointing_error_arcsec = False, None
            res.message = f"{res.message}; plate solve error: {type(exc).__name__}: {exc}"
            return res
        if not rep.solved and self.blind is not None:
            rep = self._blind_then_fine(res, rep)
        self.solves.append(rep)
        res.solved, res.pointing_error_arcsec = rep.solved, rep.pointing_error_arcsec
        if rep.solved:                                           # where the picture really points
            res.center_ra_deg, res.center_dec_deg = rep.ra_deg, rep.dec_deg
        base = res.message.replace("; not plate-solved", "").replace(", plate solve FAILED", "")
        res.message = f"{base}; {rep.message}"
        return res
