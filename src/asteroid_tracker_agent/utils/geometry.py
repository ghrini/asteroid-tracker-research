"""Sky geometry helpers shared by the data and pipeline layers."""
from __future__ import annotations

import numpy as np


def move_on_sphere(ra0, dec0, pa_deg, dist_deg):
    """Destination after moving `dist_deg` along position angle `pa_deg` (east of north)."""
    ra0, dec0, pa, d = map(np.radians, (np.asarray(ra0, float), np.asarray(dec0, float),
                                        np.asarray(pa_deg, float), np.asarray(dist_deg, float)))
    sin_dec = np.sin(dec0) * np.cos(d) + np.cos(dec0) * np.sin(d) * np.cos(pa)
    dec1 = np.arcsin(np.clip(sin_dec, -1, 1))
    ra1 = ra0 + np.arctan2(np.sin(pa) * np.sin(d) * np.cos(dec0),
                           np.cos(d) - np.sin(dec0) * sin_dec)
    return np.degrees(ra1) % 360.0, np.degrees(dec1)


def sky_offsets_arcsec(ra, dec, ra0, dec0):
    """Small-angle tangent-plane offsets (east, north) in arcsec of (ra, dec) from (ra0, dec0)."""
    dra = ((np.asarray(ra, float) - ra0 + 180.0) % 360.0) - 180.0
    return dra * np.cos(np.radians(dec0)) * 3600.0, (np.asarray(dec, float) - dec0) * 3600.0


def offset_to_sky(ra0, dec0, dx_arcsec, dy_arcsec):
    """Inverse of sky_offsets_arcsec using great-circle motion (accurate for multi-degree moves)."""
    dx, dy = np.asarray(dx_arcsec, float), np.asarray(dy_arcsec, float)
    dist = np.hypot(dx, dy) / 3600.0
    pa = np.degrees(np.arctan2(dx, dy))
    return move_on_sphere(ra0, dec0, pa, dist)


def angular_sep_arcsec(ra1, dec1, ra2, dec2):
    """Great-circle separation in arcsec (vectorised; degrees in)."""
    r1, d1, r2, d2 = map(np.radians, (np.asarray(ra1, float), np.asarray(dec1, float),
                                      np.asarray(ra2, float), np.asarray(dec2, float)))
    h = np.sin((d2 - d1) / 2) ** 2 + np.cos(d1) * np.cos(d2) * np.sin((r2 - r1) / 2) ** 2
    return np.degrees(2 * np.arcsin(np.minimum(1.0, np.sqrt(h)))) * 3600.0
