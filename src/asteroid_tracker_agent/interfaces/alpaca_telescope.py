"""ASCOM Alpaca backend for `TelescopeInterface`.

*** NOT TESTED ON HARDWARE. *** Written from the ASCOM Alpaca REST conventions as understood
(PUT form fields, GET JSON with Value/ErrorNumber/ErrorMessage); unit-tested only against recorded
fake responses. Before any real use: verify every endpoint and unit against the target driver's
documentation, check the sign of the rate offsets on a bright object, and add an external plate
solver (Alpaca has none, so `expose` reports `solved=False` and the safety layer will abort a
sequence after two such frames until a solver is wired in).

Unit notes (to be verified against the driver):
- Right ascension is in hours, declination in degrees.
- ASCOM `RightAscensionRate` is an offset from sidereal tracking in RA-seconds per SIDEREAL second;
  `DeclinationRate` is arcsec per SI second. Our interface uses on-sky arcsec per SI second.
"""
from __future__ import annotations

import math
import time
from typing import ClassVar

import requests

from asteroid_tracker_agent.interfaces.telescope import (
    CommandResult,
    ExposureResult,
    SafetyState,
    TelescopeInterface,
    TelescopeStatus,
)
from asteroid_tracker_agent.utils import astro

SIDEREAL_RATIO = 1.00273790935  # sidereal seconds per SI second


def sky_rates_to_ascom(ra_rate_arcsec_s: float, dec_rate_arcsec_s: float, dec_deg: float) -> tuple[float, float]:
    """(east, north) on-sky arcsec/s -> (RightAscensionRate [RA s / sidereal s], DeclinationRate [arcsec/s])."""
    cosd = max(math.cos(math.radians(dec_deg)), 1e-6)
    ra_seconds_per_si_s = (ra_rate_arcsec_s / cosd) / 15.0
    return ra_seconds_per_si_s / SIDEREAL_RATIO, dec_rate_arcsec_s


def ascom_to_sky_rates(ra_rate: float, dec_rate: float, dec_deg: float) -> tuple[float, float]:
    cosd = math.cos(math.radians(dec_deg))
    return ra_rate * SIDEREAL_RATIO * 15.0 * cosd, dec_rate


class AlpacaTelescope(TelescopeInterface):
    capabilities: ClassVar[dict] = {"non_sidereal_rates": True, "filters": ("r",), "fov_deg": 1.0}

    def __init__(self, base_url: str = "http://localhost:11111", telescope_no: int = 0, camera_no: int = 0,
                 site: astro.Site = astro.PALOMAR, session: requests.Session | None = None,
                 timeout_s: float = 10.0, poll_s: float = 1.0, max_wait_s: float = 600.0):
        self.base = base_url.rstrip("/")
        self.t = f"{self.base}/api/v1/telescope/{telescope_no}"
        self.c = f"{self.base}/api/v1/camera/{camera_no}"
        self.site, self.http = site, session or requests.Session()
        self.timeout, self.poll_s, self.max_wait_s = timeout_s, poll_s, max_wait_s
        self._tid = 0

    # ------------------------------------------------------------------ low level
    def _call(self, method: str, url: str, **fields):
        self._tid += 1
        try:
            if method == "GET":
                resp = self.http.get(url, params={"ClientID": 1, "ClientTransactionID": self._tid},
                                     timeout=self.timeout)
            else:
                resp = self.http.put(url, data={"ClientID": 1, "ClientTransactionID": self._tid, **fields},
                                     timeout=self.timeout)
            resp.raise_for_status()
            body = resp.json()
        except (requests.RequestException, ValueError) as exc:
            return False, f"timeout: {type(exc).__name__}: {exc}", None
        if body.get("ErrorNumber", 0) != 0:
            return False, f"driver error {body.get('ErrorNumber')}: {body.get('ErrorMessage', '')}", None
        return True, "ok", body.get("Value")

    def _get(self, path: str, base: str | None = None):
        return self._call("GET", f"{base or self.t}/{path}")

    def _put(self, path: str, base: str | None = None, **fields):
        return self._call("PUT", f"{base or self.t}/{path}", **fields)

    # ------------------------------------------------------------------ interface
    def now_jd(self) -> float:
        return 2440587.5 + time.time() / 86400.0

    def get_status(self) -> TelescopeStatus:
        vals = {}
        for key in ("rightascension", "declination", "tracking", "atpark"):
            ok, _, v = self._get(key)
            if not ok:
                return TelescopeStatus(float("nan"), float("nan"), False, 0.0, 0.0, False, self.now_jd(),
                                       readable=False)
            vals[key] = v
        ok1, _, ra_rate = self._get("rightascensionrate")
        ok2, _, dec_rate = self._get("declinationrate")
        dec = float(vals["declination"])
        east, north = ascom_to_sky_rates(float(ra_rate or 0.0) if ok1 else 0.0,
                                         float(dec_rate or 0.0) if ok2 else 0.0, dec)
        return TelescopeStatus(float(vals["rightascension"]) * 15.0, dec, bool(vals["tracking"]), east, north,
                               bool(vals["atpark"]), self.now_jd())

    def get_safety_state(self) -> SafetyState:
        # Alpaca "SafetyMonitor" and "ObservingConditions" devices would feed weather/roof state.
        # Without one configured this reports unreadable, which the safety layer treats as unsafe.
        return SafetyState(False, False, False, astro.sun_altitude_deg(self.now_jd(), self.site),
                           self.now_jd(), readable=False)

    def unpark(self) -> CommandResult:
        ok, msg, _ = self._put("unpark")
        if ok:
            ok, msg, _ = self._put("tracking", Tracking="true")
        return CommandResult(ok, msg)

    def _wait_while(self, getter_path: str, base: str | None = None) -> tuple[bool, str]:
        deadline = time.time() + self.max_wait_s
        while time.time() < deadline:
            ok, msg, v = self._get(getter_path, base)
            if not ok:
                return False, msg
            if not v:
                return True, "done"
            time.sleep(self.poll_s)
        return False, "timeout: operation did not finish in time"

    def slew(self, ra_deg: float, dec_deg: float) -> CommandResult:
        ok, msg, _ = self._put("slewtocoordinatesasync", RightAscension=f"{ra_deg / 15.0:.8f}",
                               Declination=f"{dec_deg:.8f}")
        if not ok:
            return CommandResult(False, msg)
        ok, msg = self._wait_while("slewing")
        return CommandResult(ok, "slew complete" if ok else msg)

    def set_tracking_rates(self, ra_rate_arcsec_s: float, dec_rate_arcsec_s: float) -> CommandResult:
        ok, msg, dec = self._get("declination")
        if not ok:
            return CommandResult(False, msg)
        ra_r, dec_r = sky_rates_to_ascom(ra_rate_arcsec_s, dec_rate_arcsec_s, float(dec))
        for path, field_name, value in (("rightascensionrate", "RightAscensionRate", ra_r),
                                        ("declinationrate", "DeclinationRate", dec_r)):
            ok, msg, _ = self._put(path, **{field_name: f"{value:.10f}"})
            if not ok:
                return CommandResult(False, msg)
        return CommandResult(True, "tracking rates set")

    def expose(self, duration_s: float, filter_name: str = "r") -> ExposureResult:
        t0 = self.now_jd()
        ok, msg, _ = self._put("startexposure", base=self.c, Duration=f"{duration_s:.3f}", Light="true")
        if not ok:
            return ExposureResult(False, msg)
        ok, msg = self._wait_image_ready()
        if not ok:
            return ExposureResult(False, msg)
        st = self.get_status()
        return ExposureResult(True, "exposure complete; plate solving not implemented", t0, duration_s,
                              filter_name, st.ra_deg, st.dec_deg, solved=False)

    def _wait_image_ready(self) -> tuple[bool, str]:
        deadline = time.time() + self.max_wait_s
        while time.time() < deadline:
            ok, msg, v = self._get("imageready", self.c)
            if not ok:
                return False, msg
            if v:
                return True, "ready"
            time.sleep(self.poll_s)
        return False, "timeout: image was not ready in time"

    def abort(self) -> CommandResult:
        a, am, _ = self._put("abortslew")
        b, bm, _ = self._put("abortexposure", base=self.c)
        return CommandResult(a or b, f"abortslew: {am}; abortexposure: {bm}")

    def park(self) -> CommandResult:
        _, msg, _ = self._put("tracking", Tracking="false")
        ok2, msg2, _ = self._put("park")
        return CommandResult(ok2, f"tracking off: {msg}; park: {msg2}")
