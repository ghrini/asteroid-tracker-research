"""Observing geometry for the safety checks: altitude, Sun altitude, Moon separation.

Deliberately self-contained and fast (no IERS download, no network): altitude uses the standard
sidereal-time formula with precession (error about an arcminute, far inside any safety margin); the Sun uses
a low-precision solar position (about 0.01 deg); the Moon uses astropy's built-in ephemeris
(`get_body`), cached per time because it is the slowest call.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class Site:
    """Observatory location (degrees east longitude, metres)."""
    name: str
    lat_deg: float
    lon_deg: float
    alt_m: float = 0.0


# ZTF / Palomar (MPC code I41): used as the default simulation site.
PALOMAR = Site("Palomar (I41)", 33.3564, -116.8650, 1712.0)


def gmst_deg(jd_ut1: float) -> float:
    """Greenwich mean sidereal time in degrees (UT1 ~ UTC)."""
    d = jd_ut1 - 2451545.0
    t = d / 36525.0
    gmst = (280.46061837 + 360.98564736629 * d + 0.000387933 * t ** 2 - t ** 3 / 38710000.0)
    return float(gmst % 360.0)


def precess_j2000_to_date(ra_deg: float, dec_deg: float, jd: float) -> tuple[float, float]:
    """Precess J2000 coordinates to the equinox of date (low-precision, about 1 arcsec over decades).

    Catalogue and alert coordinates are J2000; the sidereal-time formula needs coordinates of date.
    Skipping this costs up to ~0.3 deg of altitude in the 2020s.
    """
    years = (jd - 2451545.0) / 365.25
    m, n = 0.012812, 0.005567  # deg/year (general precession in RA and in Dec, IAU 1976)
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    d_ra = (m + n * np.sin(ra) * np.tan(dec)) * years
    d_dec = n * np.cos(ra) * years
    return float((ra_deg + d_ra) % 360.0), float(dec_deg + d_dec)


def altitude_deg(ra_deg: float, dec_deg: float, jd: float, site: Site = PALOMAR,
                 j2000: bool = True) -> float:
    """Geometric altitude of (ra, dec) at Julian date `jd` from `site`.

    `j2000=True` (default): inputs are J2000 (alerts, catalogues) and are precessed to date.
    Use `j2000=False` for coordinates already of date (the Sun's position below).
    """
    if j2000:
        ra_deg, dec_deg = precess_j2000_to_date(ra_deg, dec_deg, jd)
    lst = np.radians((gmst_deg(jd) + site.lon_deg) % 360.0)
    ha = lst - np.radians(ra_deg)
    lat, dec = np.radians(site.lat_deg), np.radians(dec_deg)
    sin_alt = np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(ha)
    return float(np.degrees(np.arcsin(np.clip(sin_alt, -1.0, 1.0))))


def hour_angle_deg(ra_deg: float, dec_deg: float, jd: float, site: Site = PALOMAR) -> float:
    """Hour angle in degrees, -180..180 (negative: east of the meridian, rising) of a J2000 position.
    Precessed to date first: in 2026 that moves RA by about 0.36 deg, i.e. the meridian by 1.4 minutes."""
    ra_date, _ = precess_j2000_to_date(ra_deg, dec_deg, jd)
    return float((gmst_deg(jd) + site.lon_deg - ra_date + 180.0) % 360.0 - 180.0)


def sun_radec_deg(jd: float) -> tuple[float, float]:
    """Low-precision apparent solar position (Astronomical Almanac, ~0.01 deg)."""
    n = jd - 2451545.0
    mean_lon = (280.460 + 0.9856474 * n) % 360.0
    g = np.radians((357.528 + 0.9856003 * n) % 360.0)
    lam = np.radians(mean_lon + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g))
    eps = np.radians(23.439 - 0.0000004 * n)
    ra = np.degrees(np.arctan2(np.cos(eps) * np.sin(lam), np.cos(lam))) % 360.0
    dec = np.degrees(np.arcsin(np.sin(eps) * np.sin(lam)))
    return float(ra), float(dec)


def sun_altitude_deg(jd: float, site: Site = PALOMAR) -> float:
    ra, dec = sun_radec_deg(jd)
    return altitude_deg(ra, dec, jd, site, j2000=False)  # the solar formula gives coordinates of date


@lru_cache(maxsize=4096)
def _moon_radec_cached(jd_rounded: float) -> tuple[float, float]:
    """Geocentric Moon (GCRS: J2000-aligned axes, seen from the Earth's centre; topocentric parallax of up to
    1 deg is ignored). Do NOT convert to ICRS: ICRS is centred on the solar system barycentre, and seen from
    there the Moon sits next to the Earth, i.e. opposite the Sun. That mistake was in this function until
    2026-11-21 and put every Moon check at the anti-solar point."""
    from astropy.coordinates import get_body, solar_system_ephemeris
    from astropy.time import Time

    with solar_system_ephemeris.set("builtin"):
        moon = get_body("moon", Time(jd_rounded, format="jd"))      # GCRS
    return float(moon.ra.deg), float(moon.dec.deg)


def moon_radec_deg(jd: float) -> tuple[float, float]:
    """Moon position (cached to a 2-minute grid; its sky motion is ~0.07 deg in that time)."""
    return _moon_radec_cached(round(jd * 720.0) / 720.0)


def separation_deg(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    r1, d1, r2, d2 = map(np.radians, (ra1, dec1, ra2, dec2))
    h = np.sin((d2 - d1) / 2) ** 2 + np.cos(d1) * np.cos(d2) * np.sin((r2 - r1) / 2) ** 2
    return float(np.degrees(2 * np.arcsin(min(1.0, float(np.sqrt(h))))))


def moon_separation_deg(ra_deg: float, dec_deg: float, jd: float) -> float:
    mra, mdec = moon_radec_deg(jd)
    return separation_deg(ra_deg, dec_deg, mra, mdec)
