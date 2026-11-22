"""Plate-solve one saved picture: is it usable, and where does it really point?

Uses the imaging chain's own detection and plate solution (`detect`, `astrometry.solve`) against a reference
catalogue, starting from the header's rough pointing (the mount's), which may be off by up to about 2 arcmin.
Further off, or without a header pointing, a blind solver finds the start first (`imaging/blind.py`, ASTAP;
`solve_file(start=...)`, `PlateSolvingTelescope(blind=...)`).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from asteroid_tracker_agent.imaging.astrometry import PlateSolution, SolveConfig, SolveError, solve
from asteroid_tracker_agent.imaging.detect import DetectConfig, detect
from asteroid_tracker_agent.imaging.frames import Frame, read_fits
from asteroid_tracker_agent.utils.geometry import angular_sep_arcsec


@dataclass
class SolveReport:
    solved: bool
    message: str
    ra_deg: float = float("nan")              # where the image centre really points (ICRS)
    dec_deg: float = float("nan")
    pointing_error_arcsec: float | None = None   # solved centre minus the header (mount) pointing
    n_stars: int = 0
    rms_arcsec: float = float("nan")
    solution: PlateSolution | None = None


def solve_frame(frame: Frame, catalog: pd.DataFrame, fwhm_arcsec: float = 2.5,
                detect_cfg: DetectConfig | None = None, solve_cfg: SolveConfig | None = None,
                max_rms_arcsec: float = 1.0, header: Frame | None = None) -> SolveReport:
    """Fit `frame` against the catalogue, starting from its guess. The pointing error is measured against
    `header` (default: the frame itself), e.g. the mount's pointing when a blind solve supplied the guess."""
    scale = float(np.sqrt(abs(np.linalg.det(frame.cd))))
    src = detect(frame.data, fwhm_arcsec / scale, detect_cfg)
    try:
        sol = solve(frame, src, catalog, solve_cfg)
    except SolveError as exc:
        return SolveReport(False, f"plate solve failed: {exc}")
    if sol.rms_arcsec > max_rms_arcsec:
        return SolveReport(False, f"plate solve rejected: residual {sol.rms_arcsec:.2f} arcsec", n_stars=sol.n_stars,
                           rms_arcsec=sol.rms_arcsec)
    ny, nx = frame.data.shape
    ra, dec = (float(v) for v in sol.pixel_to_radec((nx - 1) / 2.0, (ny - 1) / 2.0))
    head_ra, head_dec = (header or frame).guess_pixel_to_radec((nx - 1) / 2.0, (ny - 1) / 2.0)
    err = float(angular_sep_arcsec(ra, dec, float(head_ra), float(head_dec)))
    return SolveReport(True, f"plate solved: {sol.n_stars} stars, residual {sol.rms_arcsec:.2f} arcsec, "
                             f"mount pointing off by {err:.0f} arcsec", ra, dec, err, sol.n_stars, sol.rms_arcsec, sol)


def solve_file(path: str | Path, catalog: pd.DataFrame, write_wcs: bool = True, start=None, **kw) -> SolveReport:
    """Solve a FITS file; on success write the fitted linear WCS back into its header (PLTSOLVD = T).

    start: a `blind.BlindSolution` to start from instead of the header pointing (its centre and linear map);
    the pointing error is still measured against the header."""
    frame = read_fits(path)
    guess = frame
    if start is not None:
        ny, nx = frame.data.shape
        guess = replace(frame, ra0=float(start.ra_deg), dec0=float(start.dec_deg),
                        cd=frame.cd if start.cd is None else np.asarray(start.cd, float),
                        crpix=((nx - 1) / 2.0, (ny - 1) / 2.0))
    rep = solve_frame(guess, catalog, header=frame, **kw)
    if rep.solved and write_wcs:
        write_solution(path, rep.solution)
    return rep


def write_solution(path: str | Path, sol: PlateSolution) -> None:
    """Store a linear plate solution as a FITS TAN WCS: [xi, eta] = A @ [x, y] + b about (ra0, dec0)."""
    from astropy.io import fits

    a, b = sol.coeffs[:, :2], sol.coeffs[:, 2]
    x0, y0 = -np.linalg.solve(a, b)                      # the pixel at the tangent point
    with fits.open(path, mode="update") as hdul:
        h = hdul[0].header
        h["CRVAL1"], h["CRVAL2"] = sol.ra0, sol.dec0
        h["CRPIX1"], h["CRPIX2"] = float(x0) + 1.0, float(y0) + 1.0
        for i in range(2):
            for j in range(2):
                h[f"CD{i + 1}_{j + 1}"] = float(a[i, j]) / 3600.0
        h["PLTSOLVD"] = (True, f"linear fit, {sol.n_stars} stars, rms {sol.rms_arcsec:.2f} arcsec")  # fits 80 chars
