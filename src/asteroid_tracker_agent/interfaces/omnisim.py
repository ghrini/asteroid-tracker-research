"""Helpers for driving the ASCOM Alpaca Simulators (OmniSim) in tests and demos. Not for real hardware.

The guardrails only allow observing in the dark, so tests and demos move the simulated mount to a site
where it is night right now and some high sky is far from the Moon, and put the original site back after.
"""
from __future__ import annotations

import time

import requests

from asteroid_tracker_agent.interfaces.alpaca_telescope import local_sidereal_time_deg
from asteroid_tracker_agent.utils import astro

DEFAULT_URL = "http://localhost:32323"


def _mount(url: str) -> str:
    return f"{url.rstrip('/')}/api/v1/telescope/0"


def _put(url: str, path: str, **fields) -> dict:
    return requests.put(f"{_mount(url)}/{path}", data={"ClientID": 7, "ClientTransactionID": 1, **fields},
                        timeout=10).json()


def _get(url: str, path: str):
    return requests.get(f"{_mount(url)}/{path}", params={"ClientID": 7, "ClientTransactionID": 1}, timeout=10).json()["Value"]


def is_running(url: str = DEFAULT_URL) -> bool:
    try:
        requests.get(f"{url.rstrip('/')}/management/apiversions", timeout=3)
        return True
    except requests.RequestException:
        return False


def mount_site(url: str = DEFAULT_URL) -> astro.Site:
    _put(url, "connected", Connected="true")
    return astro.Site("simulator", _get(url, "sitelatitude"), _get(url, "sitelongitude"), _get(url, "siteelevation"))


def set_mount_site(site: astro.Site, url: str = DEFAULT_URL, wait_s: float = 15.0) -> None:
    """Move the simulated mount, then wait until its sidereal time follows: OmniSim updates it about once a
    second and points with the old longitude until then."""
    _put(url, "connected", Connected="true")
    for key, value in (("SiteLatitude", site.lat_deg), ("SiteLongitude", site.lon_deg), ("SiteElevation", site.alt_m)):
        body = _put(url, key.lower(), **{key: str(value)})
        if body.get("ErrorNumber"):
            raise RuntimeError(f"the simulator refused {key}={value}: {body.get('ErrorMessage')}")
    deadline = time.time() + wait_s
    while time.time() < deadline:
        jd = 2440587.5 + time.time() / 86400.0
        off = (_get(url, "siderealtime") * 15.0 - local_sidereal_time_deg(jd, site.lon_deg) + 180.0) % 360.0 - 180.0
        if abs(off) * 240.0 < 5.0:
            return
        time.sleep(0.5)
    raise RuntimeError("the simulated mount's sidereal time did not follow the new longitude")


def find_target(site: astro.Site, jd: float, min_alt_deg: float = 45.0, min_moon_deg: float = 40.0):
    """The highest position on a coarse grid at least `min_alt_deg` up and `min_moon_deg` from the Moon."""
    lst = (astro.gmst_deg(jd) + site.lon_deg) % 360.0
    best = None
    for dra in (-40.0, -25.0, -10.0, 10.0, 25.0, 40.0):
        for ddec in (-30.0, -15.0, 0.0, 15.0, 30.0):
            ra, dec = (lst + dra) % 360.0, max(-85.0, min(85.0, site.lat_deg + ddec))
            alt = astro.altitude_deg(ra, dec, jd, site)
            if alt > min_alt_deg and astro.moon_separation_deg(ra, dec, jd) > min_moon_deg and \
                    (best is None or alt > best[0]):
                best = (alt, ra, dec)
    return None if best is None else (best[1], best[2])


def night_site(jd: float) -> astro.Site | None:
    """A site where it is dark at `jd` and some high sky is far from the Moon (None if none was found)."""
    sun_ra, _ = astro.sun_radec_deg(jd)
    midnight_lon = ((sun_ra + 180.0 - astro.gmst_deg(jd)) + 180.0) % 360.0 - 180.0
    for dlon in (0.0, 40.0, -40.0, 70.0, -70.0):
        for lat in (20.0, -30.0, 45.0, -45.0, 0.0):
            s = astro.Site("night test site", lat, round((midnight_lon + dlon + 180.0) % 360.0 - 180.0, 4), 1000.0)
            if astro.sun_altitude_deg(jd, s) < -20.0 and find_target(s, jd) is not None:
                return s
    return None
