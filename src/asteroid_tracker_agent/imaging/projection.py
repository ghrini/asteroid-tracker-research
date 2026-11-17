"""Gnomonic (tangent-plane) projection, the standard projection of astrometry.

Standard coordinates (xi, eta) are in arcsec: xi toward east, eta toward north, measured on the plane
tangent to the sky at (ra0, dec0). A camera's pixel grid maps linearly onto this plane to high accuracy,
which is what makes a 6-parameter plate solution work.
"""
from __future__ import annotations

import numpy as np

RAD_TO_ARCSEC = 180.0 / np.pi * 3600.0


def radec_to_std(ra, dec, ra0: float, dec0: float):
    """(ra, dec) in degrees -> standard coordinates (xi, eta) in arcsec about (ra0, dec0)."""
    a, d = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float))
    a0, d0 = np.radians(ra0), np.radians(dec0)
    cos_c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    xi = np.cos(d) * np.sin(a - a0) / cos_c
    eta = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / cos_c
    return xi * RAD_TO_ARCSEC, eta * RAD_TO_ARCSEC


def std_to_radec(xi, eta, ra0: float, dec0: float):
    """Inverse of radec_to_std: standard coordinates in arcsec -> (ra, dec) in degrees."""
    x, y = np.asarray(xi, float) / RAD_TO_ARCSEC, np.asarray(eta, float) / RAD_TO_ARCSEC
    d0 = np.radians(dec0)
    rho = np.hypot(x, y)
    c = np.arctan(rho)
    with np.errstate(invalid="ignore", divide="ignore"):
        dec = np.arcsin(np.cos(c) * np.sin(d0) + np.where(rho > 0, y * np.sin(c) * np.cos(d0) / rho, 0.0))
        ra = np.radians(ra0) + np.arctan2(x * np.sin(c), rho * np.cos(d0) * np.cos(c) - y * np.sin(d0) * np.sin(c))
    ra = np.where(rho > 0, ra, np.radians(ra0))
    dec = np.where(rho > 0, dec, d0)
    return np.degrees(ra) % 360.0, np.degrees(dec)
