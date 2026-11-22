"""ASCOM Alpaca backend for `TelescopeInterface`.

Tested against the ASCOM Alpaca Simulators (OmniSim v0.5.0: telescope interface 4, camera interface 3) and
against recorded fake responses. *** NOT TESTED ON REAL HARDWARE. ***

Before anything moves, `connect()` must succeed. It
- connects every configured device (mount, camera, and optionally filter wheel, safety monitor, dome) and
  checks that each one reports Connected;
- reads the mount's coordinate frame (EquatorialSystem). J2000 is used as it is; topocentric ("JNow",
  what most amateur mounts use) is converted both ways with ERFA (ICRS <-> apparent place of date). Any
  other frame is refused. Without this, every slew would miss by about 20 arcmin in the 2020s;
- compares the mount's own site with the configured observatory site (refused if they differ by more
  than `max_site_error_m` horizontally or `max_height_error_m` in height), because every altitude, Sun and
  Moon check depends on it, and compares the mount's clock with this computer's;
- checks the mount's own sidereal time against what its longitude and the clock imply. For about a second
  after its site was changed, the ASCOM simulator still used the old longitude while already reporting
  the new one, and pointed 96 deg away from where it was sent; a real mount whose hand controller has a
  wrong time zone or longitude does the same for good. This check catches both;
- reads what the mount can do (CanPark, CanSetRightAscensionRate, ...).
Until `connect()` succeeds, every motion command fails and the status reads as unreadable (fail closed).

Commands
- After every slew the mount's own Altitude/Azimuth are compared with the target's position computed here
  (independent of the mount's RA/Dec frame); more than `max_altaz_error_arcmin` apart fails the slew.
- Park and abort count as done only when the devices confirm it: AtPark is polled until true (Park is
  asynchronous in ITelescopeV4) and the park command is retried; Slewing is polled until false after
  AbortSlew. AbortSlew is skipped when the mount is already parked (ASCOM forbids it there), and a camera
  that is not exposing needs no abort.
- Rate offsets need CanSetRightAscensionRate / CanSetDeclinationRate, tracking on, and the sidereal tracking
  rate (ASCOM applies offsets only to it); the sidereal rate is selected when needed.
- Exposures: the filter is really selected on the filter wheel (or refused when there is no wheel and a
  different filter is asked for); the start time and length come from the camera (LastExposureStartTime,
  LastExposureDuration), not from this computer's clock; the picture is downloaded (ImageBytes, with JSON as
  fallback) and saved as FITS with the time, filter, site and mount pointing. Pictures are not plate-solved
  here, so `solved=False` (the safety layer stops a sequence after repeated unsolved frames).
- Errors: network timeouts and refused connections are reported as "timeout: ..." (the safety layer may
  retry those); HTTP errors, malformed answers and driver errors are reported as such and never retried.

Units: RA in hours, Dec in degrees. ASCOM RightAscensionRate is an offset from sidereal in RA seconds per
sidereal second; DeclinationRate is arcsec per SI second. Our interface uses on-sky arcsec per SI second.
Mount limits and the watchdog live in the safety layer (`guardrails/`). Still open before real hardware
(docs/TELESCOPE_CONNECTION.md): the real mount's RA-rate sign (the safety layer checks it from the plate-solved
pictures; `ra_rate_sign` sets it), and a blind plate solver.
"""
from __future__ import annotations

import math
import time
import warnings
from pathlib import Path

import numpy as np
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
FRAME_NAMES = {0: "other", 1: "topocentric (JNow)", 2: "J2000", 3: "J2050", 4: "B1950"}
SUPPORTED_FRAMES = (1, 2)
MOUNT_TYPES = {0: "altaz", 1: "fork", 2: "german"}      # ASCOM AlignmentMode
PIER_EAST, PIER_WEST = 0, 1                              # ASCOM SideOfPier (pointing state)
ASCOM_ERRORS = {1024: "not implemented", 1025: "invalid value", 1026: "value not set", 1031: "not connected",
                1032: "parked", 1033: "slaved", 1035: "invalid operation", 1036: "action not implemented"}
CAMERA_STATES = {0: "idle", 1: "waiting", 2: "exposing", 3: "reading", 4: "downloading", 5: "error"}
SHUTTER_OPEN = 0
IMAGE_DTYPES = {1: "<i2", 2: "<i4", 3: "<f8", 4: "<f4", 5: "<u8", 6: "u1", 7: "<i8", 8: "<u2", 9: "<u4"}


# ------------------------------------------------------------------ units and frames
def sky_rates_to_ascom(ra_rate_arcsec_s: float, dec_rate_arcsec_s: float, dec_deg: float) -> tuple[float, float]:
    """(east, north) on-sky arcsec/s -> (RightAscensionRate [RA s / sidereal s], DeclinationRate [arcsec/s])."""
    cosd = max(math.cos(math.radians(dec_deg)), 1e-6)
    ra_seconds_per_si_s = (ra_rate_arcsec_s / cosd) / 15.0
    return ra_seconds_per_si_s / SIDEREAL_RATIO, dec_rate_arcsec_s


def ascom_to_sky_rates(ra_rate: float, dec_rate: float, dec_deg: float) -> tuple[float, float]:
    cosd = math.cos(math.radians(dec_deg))
    return ra_rate * SIDEREAL_RATIO * 15.0 * cosd, dec_rate


def _tt(jd_utc: float) -> tuple[float, float]:
    import erfa

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", erfa.ErfaWarning)      # "dubious year": leap-second table horizon
        tai1, tai2 = erfa.utctai(float(jd_utc), 0.0)
        return erfa.taitt(tai1, tai2)


def icrs_to_mount(ra_deg: float, dec_deg: float, jd_utc: float, system: int) -> tuple[float, float]:
    """Catalogue (ICRS/J2000) coordinates -> the mount's frame. Topocentric = apparent place of date
    (equinox based, precession-nutation, aberration, light deflection; geocentric, so diurnal aberration
    of at most 0.3 arcsec is left out)."""
    if system == 2:
        return float(ra_deg) % 360.0, float(dec_deg)
    if system != 1:
        raise ValueError(f"unsupported mount frame {system} ({FRAME_NAMES.get(system, '?')})")
    import erfa

    t1, t2 = _tt(jd_utc)
    ri, di, eo = erfa.atci13(math.radians(ra_deg), math.radians(dec_deg), 0.0, 0.0, 0.0, 0.0, t1, t2)
    return math.degrees(erfa.anp(ri - eo)), math.degrees(di)


def mount_to_icrs(ra_deg: float, dec_deg: float, jd_utc: float, system: int) -> tuple[float, float]:
    """Inverse of `icrs_to_mount`."""
    if system == 2:
        return float(ra_deg) % 360.0, float(dec_deg)
    if system != 1:
        raise ValueError(f"unsupported mount frame {system} ({FRAME_NAMES.get(system, '?')})")
    import erfa

    t1, t2 = _tt(jd_utc)
    eo = erfa.eo06a(t1, t2)
    rc, dc, _ = erfa.atic13(erfa.anp(math.radians(ra_deg) + eo), math.radians(dec_deg), t1, t2)
    return math.degrees(erfa.anp(rc)), math.degrees(dc)


def local_sidereal_time_deg(jd_utc: float, lon_deg: float) -> float:
    """Local apparent sidereal time (UT1 taken as UTC: at most 0.9 s of time off)."""
    import erfa

    t1, t2 = _tt(jd_utc)
    return (math.degrees(erfa.gst06a(float(jd_utc), 0.0, t1, t2)) + lon_deg) % 360.0


def geometric_altaz(ra_deg: float, dec_deg: float, jd_utc: float, site: astro.Site) -> tuple[float, float]:
    """(altitude, azimuth) in degrees of an ICRS position, without refraction. Independent of the mount's
    frame, so it checks the mount's own Altitude/Azimuth after a slew."""
    import erfa

    ra_app, dec_app = icrs_to_mount(ra_deg, dec_deg, jd_utc, 1)
    ha = math.radians(local_sidereal_time_deg(jd_utc, site.lon_deg) - ra_app)
    az, alt = erfa.hd2ae(ha, math.radians(dec_app), math.radians(site.lat_deg))
    return math.degrees(alt), math.degrees(az) % 360.0


def _sep_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    r1, d1, r2, d2 = (math.radians(v) for v in (ra1, dec1, ra2, dec2))
    c = math.sin(d1) * math.sin(d2) + math.cos(d1) * math.cos(d2) * math.cos(r1 - r2)
    return math.degrees(math.acos(max(-1.0, min(1.0, c)))) * 3600.0


def site_distance_m(a: astro.Site, b: astro.Site) -> float:
    """Horizontal distance between two sites (equirectangular; fine for checking a few km)."""
    dlat = math.radians(a.lat_deg - b.lat_deg)
    dlon = math.radians(((a.lon_deg - b.lon_deg + 180.0) % 360.0) - 180.0) * math.cos(math.radians(a.lat_deg))
    return 6371000.0 * math.hypot(dlat, dlon)


def _interpolated_pointing(before, after, jd_start: float, exptime_s: float):
    """pointing_at(jd) from the mount's status before and after an exposure (linear in between)."""
    a = before if before is not None and before.readable else after
    b = after if after.readable else a
    t0, t1 = jd_start, jd_start + exptime_s / 86400.0

    def pointing_at(jd: float) -> tuple[float, float]:
        if not (a.readable and b.readable):
            return float("nan"), float("nan")
        f = min(max((jd - t0) / (t1 - t0), 0.0), 1.0) if t1 > t0 else 0.0
        dra = ((b.ra_deg - a.ra_deg + 180.0) % 360.0) - 180.0
        return (a.ra_deg + f * dra) % 360.0, a.dec_deg + f * (b.dec_deg - a.dec_deg)

    return pointing_at


def parse_imagebytes(content: bytes) -> np.ndarray:
    """Alpaca ImageBytes -> image array indexed [y, x] (Alpaca sends [x][y], x varying slowest)."""
    if len(content) < 44:
        raise ValueError("ImageBytes answer shorter than its header")
    (_, err, _, _, start, _, tx_type, rank, d1, d2, d3) = (int(v) for v in np.frombuffer(content[:44], "<i4"))
    if err:
        raise ValueError(f"driver error {err}: {content[start:].decode('utf-8', errors='replace')}")
    if tx_type not in IMAGE_DTYPES or rank not in (2, 3):
        raise ValueError(f"unsupported ImageBytes element type {tx_type} or rank {rank}")
    shape = (d1, d2) if rank == 2 else (d1, d2, d3)
    arr = np.frombuffer(content[start:], dtype=IMAGE_DTYPES[tx_type], count=int(np.prod(shape))).reshape(shape)
    return arr.T if rank == 2 else arr.transpose(1, 0, 2)


class AlpacaTelescope(TelescopeInterface):
    def __init__(self, base_url: str = "http://localhost:11111", telescope_no: int = 0, camera_no: int = 0,
                 site: astro.Site | None = None, use_mount_site: bool = False,
                 filterwheel_no: int | None = None, filter_map: dict[str, str] | None = None,
                 fixed_filter: str = "clear", safetymonitor_no: int | None = None, dome_no: int | None = None,
                 image_dir: str | Path | None = None, pixel_scale_arcsec: float | None = None,
                 camera_rotation_deg: float = 0.0, image_source=None, session: requests.Session | None = None,
                 timeout_s: float = 10.0, poll_s: float = 1.0, max_wait_s: float = 600.0,
                 park_retries: int = 1, max_site_error_m: float = 2000.0, max_height_error_m: float = 300.0,
                 max_clock_error_s: float = 5.0, max_sidereal_error_s: float = 30.0,
                 max_altaz_error_arcmin: float = 10.0, reslew_arcsec: float = 10.0, max_reslews: int = 1,
                 pier_west_looks_east: bool = True, ra_rate_sign: int = 1):
        """
        site: the observatory site the safety checks use. Required, unless `use_mount_site=True` (then the
            mount's own site is adopted at connect, which trusts the mount's configuration).
        filterwheel_no / filter_map: our filter name -> the wheel's filter name (e.g. {"r": "Red"});
            without a map, names must match the wheel's (ignoring case). Without a wheel, only
            `fixed_filter` can be used.
        safetymonitor_no: an Alpaca SafetyMonitor that says whether it is safe to observe. Without one the
            safety state is unreadable, which the safety layer treats as unsafe.
        dome_no: an Alpaca Dome whose shutter must be open. None means there is no roof or dome.
        image_dir: where pictures are saved (no download when None).
        pixel_scale_arcsec / camera_rotation_deg: when given, saved pictures carry a rough WCS from the mount
            pointing, as the starting guess for the plate solution.
        image_source: SIMULATION ONLY. A callable (jd_start, exptime_s, pointing_at) -> image that replaces the
            camera's picture (the exposure itself still runs and gives the timing); `pointing_at(jd)` is the
            mount's pointing (ICRS), interpolated between before and after the exposure. Used on the ASCOM
            simulators, whose camera returns a fixed test pattern; such pictures are labelled SIMSKY.
        pier_west_looks_east: how the mount's SideOfPier maps to the way a German mount looks. ASCOM defines
            pierWest as "through the pole, looking east" (northern hemisphere); check it on the first daylight
            test (covers on) by slewing to targets east and west of the meridian and reading the status.
        ra_rate_sign: +1 follows the ASCOM definition of RightAscensionRate; -1 for a mount or driver that uses
            the opposite sign. The safety layer sees a wrong sign in the plate-solved pictures (the sequence is
            stopped with a message saying so); the readback cannot show it, since a mount echoes what it was given.
        """
        if ra_rate_sign not in (1, -1):
            raise ValueError("ra_rate_sign must be +1 or -1")
        self.base = base_url.rstrip("/")
        self.t = f"{self.base}/api/v1/telescope/{telescope_no}"
        self.c = f"{self.base}/api/v1/camera/{camera_no}"
        self.fw = None if filterwheel_no is None else f"{self.base}/api/v1/filterwheel/{filterwheel_no}"
        self.sm = None if safetymonitor_no is None else f"{self.base}/api/v1/safetymonitor/{safetymonitor_no}"
        self.dome = None if dome_no is None else f"{self.base}/api/v1/dome/{dome_no}"
        self.site, self.use_mount_site = site, use_mount_site
        self.filter_map, self.fixed_filter = dict(filter_map or {}), fixed_filter
        self.image_dir = Path(image_dir) if image_dir else None
        self.pixel_scale_arcsec, self.camera_rotation_deg = pixel_scale_arcsec, camera_rotation_deg
        self.image_source = image_source
        self.http = session or requests.Session()
        self.timeout, self.poll_s, self.max_wait_s = timeout_s, poll_s, max_wait_s
        self.park_retries = park_retries
        self.max_site_error_m, self.max_height_error_m = max_site_error_m, max_height_error_m
        self.max_clock_error_s = max_clock_error_s
        self.max_sidereal_error_s, self.max_altaz_error_arcmin = max_sidereal_error_s, max_altaz_error_arcmin
        self.reslew_arcsec, self.max_reslews = reslew_arcsec, max_reslews
        self.pier_west_looks_east = pier_west_looks_east
        self.ra_rate_sign = ra_rate_sign
        self.mount_type: str | None = None  # from AlignmentMode at connect
        self._tid = 0
        self.ready = False                  # True only after a successful connect()
        self.frame: int | None = None       # mount EquatorialSystem
        self.mount_site: astro.Site | None = None
        self.can: dict[str, bool] = {}
        self.wheel_names: list[str] = []
        self.capabilities = {"non_sidereal_rates": False, "filters": (fixed_filter,), "fov_deg": 1.0}

    # ------------------------------------------------------------------ low level
    def _call(self, method: str, url: str, timeout: float | None = None, **fields):
        """(ok, message, value). Only network trouble is labelled 'timeout' (retryable)."""
        self._tid += 1
        ids = {"ClientID": 1, "ClientTransactionID": self._tid}
        try:
            if method == "GET":
                resp = self.http.get(url, params=ids, timeout=timeout or self.timeout)
            else:
                resp = self.http.put(url, data={**ids, **fields}, timeout=timeout or self.timeout)
            resp.raise_for_status()
            body = resp.json()
        except (requests.Timeout, requests.ConnectionError) as exc:
            return False, f"timeout: {type(exc).__name__}: {exc}", None
        except requests.HTTPError as exc:
            return False, f"http error: {exc}", None
        except ValueError as exc:
            return False, f"bad response: not JSON ({exc})", None
        if not isinstance(body, dict):
            return False, "bad response: not a JSON object", None
        err = body.get("ErrorNumber", 0)
        if err:
            name = ASCOM_ERRORS.get(int(err), "driver-specific")
            return False, f"driver error {err} ({name}): {body.get('ErrorMessage', '')}", None
        return True, "ok", body.get("Value")

    def _get(self, path: str, base: str | None = None):
        return self._call("GET", f"{base or self.t}/{path}")

    def _put(self, path: str, base: str | None = None, timeout: float | None = None, **fields):
        return self._call("PUT", f"{base or self.t}/{path}", timeout=timeout, **fields)

    def _value(self, path: str, base: str | None = None, kind=None):
        """A property value, or None if it cannot be read or has the wrong type."""
        ok, _, v = self._get(path, base)
        if not ok or v is None:
            return None
        if kind is bool:
            return v if isinstance(v, bool) else None
        if kind is float:
            try:
                f = float(v)
            except (TypeError, ValueError):
                return None
            return f if math.isfinite(f) else None
        return v

    def _poll(self, path: str, done, base: str | None = None, max_s: float | None = None) -> tuple[bool, str]:
        """Poll a property until `done(value)`; an unreadable value fails at once."""
        deadline = time.monotonic() + (self.max_wait_s if max_s is None else max_s)
        while True:
            ok, msg, v = self._get(path, base)
            if not ok:
                return False, msg
            if done(v):
                return True, "done"
            if time.monotonic() >= deadline:
                return False, f"timeout: {path} did not change in time (last value {v!r})"
            time.sleep(self.poll_s)

    def _devices(self) -> list[tuple[str, str]]:
        devs = [("mount", self.t), ("camera", self.c)]
        devs += [(n, u) for n, u in (("filter wheel", self.fw), ("safety monitor", self.sm), ("dome", self.dome)) if u]
        return devs

    # ------------------------------------------------------------------ connection and checks
    def connect(self) -> CommandResult:
        """Connect every device and check frame, site, clock and capabilities. Nothing moves before this."""
        self.ready = False
        for name, url in self._devices():
            ok, msg, _ = self._put("connected", url, Connected="true")
            if not ok:
                return CommandResult(False, f"{name}: could not connect: {msg}")
            if self._value("connected", url, bool) is not True:
                return CommandResult(False, f"{name}: does not report Connected after connecting")
        problems: list[str] = []
        self.frame = self._value("equatorialsystem")
        if self.frame not in SUPPORTED_FRAMES:
            problems.append(f"mount coordinate frame {self.frame} ({FRAME_NAMES.get(self.frame, 'unreadable')}) "
                            "is not supported (J2000 or topocentric only)")
        lat, lon, elev = (self._value(p, kind=float) for p in ("sitelatitude", "sitelongitude", "siteelevation"))
        if lat is None or lon is None:
            problems.append("the mount's site cannot be read")
        else:
            self.mount_site = astro.Site("mount", lat, lon, elev or 0.0)
            if self.site is None and self.use_mount_site:
                self.site = self.mount_site
            elif self.site is None:
                problems.append("no observatory site configured (give site=..., or use_mount_site=True to trust "
                                "the mount's)")
            else:
                dist = site_distance_m(self.site, self.mount_site)
                if dist > self.max_site_error_m:
                    problems.append(f"the mount's site ({lat:.4f}, {lon:.4f}) is {dist / 1000:.1f} km from the "
                                    f"configured site {self.site.name} ({self.site.lat_deg:.4f}, {self.site.lon_deg:.4f})")
                if elev is not None and abs(elev - self.site.alt_m) > self.max_height_error_m:
                    problems.append(f"the mount's height {elev:.0f} m differs from the configured "
                                    f"{self.site.alt_m:.0f} m")
        utc = self._value("utcdate")
        if utc is not None:
            try:
                from astropy.time import Time

                skew = (Time(str(utc).rstrip("Z"), scale="utc").jd - self.now_jd()) * 86400.0
                if abs(skew) > self.max_clock_error_s:
                    problems.append(f"the mount's clock is {skew:+.1f} s off this computer's")
            except ValueError:
                problems.append(f"the mount's UTCDate {utc!r} cannot be parsed")
        lst_h = self._value("siderealtime", kind=float)
        if lst_h is not None and self.mount_site is not None:
            # the mount's own sidereal time must match what its site longitude and our clock imply; a mount
            # running with a stale or wrong longitude or clock points somewhere else entirely
            ours = local_sidereal_time_deg(self.now_jd(), self.mount_site.lon_deg)
            off_s = ((lst_h * 15.0 - ours + 180.0) % 360.0 - 180.0) * 240.0
            if abs(off_s) > self.max_sidereal_error_s:
                problems.append(f"the mount's sidereal time is {off_s:+.0f} s off what its longitude and the clock "
                                "imply (stale or wrong site or clock in the mount: reconnect or restart its driver)")
        for key in ("canpark", "canunpark", "cansettracking", "canslewasync", "cansetrightascensionrate",
                    "cansetdeclinationrate"):
            self.can[key] = self._value(key, kind=bool) is True
        self.can["canabortexposure"] = self._value("canabortexposure", self.c, bool) is True
        self.can["canstopexposure"] = self._value("canstopexposure", self.c, bool) is True
        if not self.can["canpark"]:
            problems.append("the mount cannot park (CanPark is false): the safety path needs it")
        if self.fw:
            names = self._value("names", self.fw)
            self.wheel_names = [str(n) for n in names] if isinstance(names, list) else []
            if not self.wheel_names:
                problems.append("the filter wheel's filter names cannot be read")
            missing = [f"{k}->{v}" for k, v in self.filter_map.items() if self._wheel_slot(k) is None]
            if self.wheel_names and missing:
                problems.append(f"filter_map names not in the wheel ({', '.join(self.wheel_names)}): {', '.join(missing)}")
        filters = tuple(k for k in self.filter_map if self._wheel_slot(k) is not None) if self.filter_map else \
            tuple(n.lower() for n in self.wheel_names) if self.fw else (self.fixed_filter,)
        self.mount_type = MOUNT_TYPES.get(self._value("alignmentmode"))
        self.capabilities = {"non_sidereal_rates": self.can["cansetrightascensionrate"] and self.can["cansetdeclinationrate"],
                             "filters": filters, "fov_deg": self.capabilities["fov_deg"]}
        if self.mount_type:                  # the safety layer refuses limits set for another mount type
            self.capabilities["mount_type"] = self.mount_type
        facts = {"frame": FRAME_NAMES.get(self.frame, self.frame), "mount_site": self.mount_site,
                 "site": self.site, "can": dict(self.can), "filters": filters, "problems": problems}
        if problems:
            return CommandResult(False, "; ".join(problems), facts)
        self.ready = True
        return CommandResult(True, f"connected: frame {FRAME_NAMES[self.frame]}, site {self.site.name}, "
                                   f"filters {', '.join(filters)}", facts)

    def disconnect(self) -> CommandResult:
        self.ready = False
        msgs = [f"{name}: {self._put('connected', url, Connected='false')[1]}" for name, url in self._devices()]
        return CommandResult(True, "; ".join(msgs))

    def _not_ready(self) -> CommandResult:
        return CommandResult(False, "not connected: call connect() first (it checks frame, site and capabilities)")

    # ------------------------------------------------------------------ interface
    def now_jd(self) -> float:
        return 2440587.5 + time.time() / 86400.0

    def _unreadable_status(self) -> TelescopeStatus:
        return TelescopeStatus(float("nan"), float("nan"), False, 0.0, 0.0, False, self.now_jd(), readable=False)

    def get_status(self) -> TelescopeStatus:
        """Pointing in ICRS (converted from the mount's frame). Unreadable unless connected and every value reads."""
        if not self.ready:
            return self._unreadable_status()
        ra_h, dec = self._value("rightascension", kind=float), self._value("declination", kind=float)
        tracking, parked = self._value("tracking", kind=bool), self._value("atpark", kind=bool)
        ra_rate, dec_rate = self._value("rightascensionrate", kind=float), self._value("declinationrate", kind=float)
        if None in (ra_h, dec, tracking, parked, ra_rate, dec_rate):
            return self._unreadable_status()
        jd = self.now_jd()
        ra, dec_icrs = mount_to_icrs(ra_h * 15.0, dec, jd, self.frame)
        east, north = ascom_to_sky_rates(ra_rate * self.ra_rate_sign, dec_rate, dec)
        return TelescopeStatus(ra, dec_icrs, tracking, east, north, parked, jd,
                               pointing_state=None if parked else self._pointing_state())

    def _pointing_state(self) -> str | None:
        """German mounts: "east" or "west", the way the telescope looks, from SideOfPier (optional property)."""
        if self.mount_type != "german":
            return None
        side = self._value("sideofpier")
        if side not in (PIER_EAST, PIER_WEST):
            return None
        looks_east = (side == PIER_WEST) == self.pier_west_looks_east
        return "east" if looks_east else "west"

    def get_safety_state(self) -> SafetyState:
        """Weather from the SafetyMonitor, roof from the Dome shutter (no dome = no roof), parked from the mount."""
        jd = self.now_jd()
        sun = astro.sun_altitude_deg(jd, self.site) if self.site else float("nan")
        unreadable = SafetyState(False, False, False, sun, jd, readable=False)
        if not self.ready or self.sm is None:
            return unreadable
        is_safe = self._value("issafe", self.sm, bool)
        parked = self._value("atpark", kind=bool)
        shutter = self._value("shutterstatus", self.dome) if self.dome else SHUTTER_OPEN
        if is_safe is None or parked is None or shutter is None:
            return unreadable
        return SafetyState(is_safe, shutter == SHUTTER_OPEN, parked, sun, jd)

    def unpark(self) -> CommandResult:
        if not self.ready:
            return self._not_ready()
        if self._value("atpark", kind=bool) is True:
            if not self.can.get("canunpark"):
                return CommandResult(False, "the mount is parked and cannot unpark (CanUnpark is false)")
            ok, msg, _ = self._put("unpark")
            if not ok:
                return CommandResult(False, f"unpark: {msg}")
            ok, msg = self._poll("atpark", lambda v: v is False)
            if not ok:
                return CommandResult(False, f"unpark not confirmed: {msg}")
        return self._ensure_sidereal_tracking()

    def _ensure_sidereal_tracking(self) -> CommandResult:
        if self._value("tracking", kind=bool) is not True:
            if not self.can.get("cansettracking"):
                return CommandResult(False, "tracking is off and the mount cannot switch it on")
            ok, msg, _ = self._put("tracking", Tracking="true")
            if not ok or self._value("tracking", kind=bool) is not True:
                return CommandResult(False, f"tracking could not be switched on ({msg})")
        rate = self._value("trackingrate")
        if rate != 0:                                   # 0 = driveSidereal; rate offsets apply only to it
            ok, msg, _ = self._put("trackingrate", TrackingRate="0")
            if not ok or self._value("trackingrate") != 0:
                return CommandResult(False, f"the sidereal tracking rate could not be selected (rate {rate}; {msg})")
        return CommandResult(True, "unparked, tracking at the sidereal rate")

    def slew(self, ra_deg: float, dec_deg: float) -> CommandResult:
        """Slew to ICRS (ra, dec), converted to the mount's frame at the current time."""
        if not self.ready:
            return self._not_ready()
        if self._value("atpark", kind=bool) is not False:
            return CommandResult(False, "the mount is parked (or its state cannot be read): not slewing")
        res = self._ensure_sidereal_tracking()          # ASCOM: slewing needs tracking on
        if not res.ok:
            return res
        data: dict = {"reslews": 0}
        for attempt in range(1 + self.max_reslews):
            mra, mdec = icrs_to_mount(ra_deg, dec_deg, self.now_jd(), self.frame)
            fields = {"RightAscension": f"{mra / 15.0:.8f}", "Declination": f"{mdec:.8f}"}
            if self.can.get("canslewasync"):
                ok, msg, _ = self._put("slewtocoordinatesasync", **fields)
            else:                                        # synchronous slew: the call itself lasts the slew
                ok, msg, _ = self._put("slewtocoordinates", timeout=self.max_wait_s, **fields)
            if not ok:
                return CommandResult(False, msg, data)
            ok, msg = self._poll("slewing", lambda v: v is False)
            data.update(mount_ra_deg=mra, mount_dec_deg=mdec)
            if not ok:
                return CommandResult(False, f"slew not confirmed finished: {msg}", data)
            # where the mount says it ended up, in its own frame; settle with one more slew if it is off
            # (seen on the ASCOM simulator: some slews ended up to a minute of arc behind in RA)
            rra, rdec = self._value("rightascension", kind=float), self._value("declination", kind=float)
            if rra is None or rdec is None:
                break
            off = _sep_arcsec(rra * 15.0, rdec, mra, mdec)
            data["readback_error_arcsec"] = off
            if off <= self.reslew_arcsec or attempt == self.max_reslews:
                break
            data["reslews"] += 1
        # independent check: where the mount says it points (altitude/azimuth) against where the target is
        alt_m, az_m = self._value("altitude", kind=float), self._value("azimuth", kind=float)
        if alt_m is not None and az_m is not None:
            alt, az = geometric_altaz(ra_deg, dec_deg, self.now_jd(), self.site)
            err = math.degrees(math.acos(min(1.0, math.sin(math.radians(alt)) * math.sin(math.radians(alt_m))
                                             + math.cos(math.radians(alt)) * math.cos(math.radians(alt_m))
                                             * math.cos(math.radians(az - az_m))))) * 60.0
            data.update(mount_alt_deg=alt_m, mount_az_deg=az_m, expected_alt_deg=alt, expected_az_deg=az,
                        altaz_error_arcmin=err)
            if err > self.max_altaz_error_arcmin:
                return CommandResult(False, f"after the slew the mount reports altitude {alt_m:.2f}, azimuth {az_m:.2f}, "
                                            f"but the target is at {alt:.2f}, {az:.2f} ({err:.0f} arcmin apart): "
                                            "wrong site, clock or coordinate frame in the mount", data)
        return CommandResult(True, "slew complete", data)

    def set_tracking_rates(self, ra_rate_arcsec_s: float, dec_rate_arcsec_s: float) -> CommandResult:
        if not self.ready:
            return self._not_ready()
        moving = bool(ra_rate_arcsec_s or dec_rate_arcsec_s)
        if not (self.can.get("cansetrightascensionrate") and self.can.get("cansetdeclinationrate")):
            if moving:
                return CommandResult(False, "the mount cannot set rate offsets (CanSetRightAscensionRate / "
                                            "CanSetDeclinationRate false)")
            return CommandResult(True, "sidereal tracking (the mount has no rate offsets)")
        if moving:
            res = self._ensure_sidereal_tracking()
            if not res.ok:
                return res
        dec = self._value("declination", kind=float)
        if dec is None:
            return CommandResult(False, "declination cannot be read")
        ra_r, dec_r = sky_rates_to_ascom(ra_rate_arcsec_s, dec_rate_arcsec_s, dec)
        ra_r *= self.ra_rate_sign
        for path, field_name, value in (("rightascensionrate", "RightAscensionRate", ra_r),
                                        ("declinationrate", "DeclinationRate", dec_r)):
            ok, msg, _ = self._put(path, **{field_name: f"{value:.10f}"})
            if not ok:
                return CommandResult(False, f"{path}: {msg}")
        return CommandResult(True, "tracking rates set")

    # ------------------------------------------------------------------ camera
    def _wheel_slot(self, filter_name: str) -> int | None:
        want = self.filter_map.get(filter_name, filter_name).lower()
        names = [n.lower() for n in self.wheel_names]
        return names.index(want) if want in names else None

    def _select_filter(self, filter_name: str) -> CommandResult:
        if not self.fw:
            if filter_name.lower() == self.fixed_filter.lower():
                return CommandResult(True, f"fixed filter {self.fixed_filter}")
            return CommandResult(False, f"no filter wheel: only the fixed filter '{self.fixed_filter}' is available, "
                                        f"not '{filter_name}'")
        slot = self._wheel_slot(filter_name)
        if slot is None:
            return CommandResult(False, f"filter '{filter_name}' is not in the wheel ({', '.join(self.wheel_names)})")
        if self._value("position", self.fw) == slot:
            return CommandResult(True, f"filter {self.wheel_names[slot]} already in place")
        ok, msg, _ = self._put("position", self.fw, Position=str(slot))
        if not ok:
            return CommandResult(False, f"filter wheel: {msg}")
        ok, msg = self._poll("position", lambda v: v == slot, self.fw, max_s=120.0)
        return CommandResult(ok, f"filter {self.wheel_names[slot]} selected" if ok else f"filter wheel: {msg}")

    def expose(self, duration_s: float, filter_name: str = "r") -> ExposureResult:
        if not self.ready:
            return ExposureResult(False, self._not_ready().message)
        f = self._select_filter(filter_name)
        if not f.ok:
            return ExposureResult(False, f.message)
        state = self._value("camerastate", self.c)
        if state != 0:
            return ExposureResult(False, f"camera not idle (state {CAMERA_STATES.get(state, state)})")
        before = self.get_status() if self.image_source else None
        pc_start = self.now_jd()
        ok, msg, _ = self._put("startexposure", self.c, Duration=f"{duration_s:.3f}", Light="true")
        if not ok:
            return ExposureResult(False, msg)
        ok, msg = self._poll("imageready", lambda v: v is True, self.c, max_s=duration_s + self.max_wait_s)
        if not ok:
            return ExposureResult(False, f"image not ready: {msg}")
        jd_start, length, timing = pc_start, duration_s, "computer clock at the request (the camera gave no start time)"
        started = self._value("lastexposurestarttime", self.c)
        if started:
            try:
                from astropy.time import Time

                text = str(started).rstrip("Z")
                jd_start = Time(text, scale="utc").jd
                timing = "camera" if "." in text else "camera, whole seconds only: start uncertain by up to 1 s"
                length = self._value("lastexposureduration", self.c, float) or duration_s
            except ValueError:
                pass
        st = self.get_status()
        res = ExposureResult(True, f"exposure complete (timing: {timing}); not plate-solved", jd_start, length,
                             filter_name, st.ra_deg, st.dec_deg, solved=False)
        if self.image_dir is not None:
            try:
                data = None
                if self.image_source is not None:      # simulation: draw the sky where the mount pointed
                    data = self.image_source(pc_start, length, _interpolated_pointing(before, st, pc_start, length))
                res.image_path = str(self._save_image(res, timing, data))
            except (ValueError, OSError) as exc:
                return ExposureResult(False, f"exposure taken but the picture could not be saved: {exc}",
                                      jd_start, length, filter_name, st.ra_deg, st.dec_deg)
        return res

    def download_image(self) -> np.ndarray:
        """The last picture, indexed [y, x]. ImageBytes first (compact), JSON as fallback."""
        self._tid += 1
        params = {"ClientID": 1, "ClientTransactionID": self._tid}
        try:
            resp = self.http.get(f"{self.c}/imagearray", params=params, timeout=max(self.timeout, 60.0),
                                 headers={"Accept": "application/imagebytes"})
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise ValueError(f"image download failed: {exc}") from exc
        if "imagebytes" in str(resp.headers.get("Content-Type", "")):
            return parse_imagebytes(resp.content)
        body = resp.json()
        if body.get("ErrorNumber", 0):
            raise ValueError(f"driver error {body['ErrorNumber']}: {body.get('ErrorMessage', '')}")
        arr = np.asarray(body.get("Value"))
        if arr.ndim not in (2, 3):
            raise ValueError("image array has an unexpected shape")
        return arr.T if arr.ndim == 2 else arr.transpose(1, 0, 2)

    def _save_image(self, res: ExposureResult, timing: str, data: np.ndarray | None = None) -> Path:
        from astropy.io import fits
        from astropy.time import Time

        simulated = data is not None
        data = self.download_image() if data is None else data
        h = fits.Header()
        if simulated:
            h["SIMSKY"] = (True, "picture drawn by a sky simulator, not the camera")
        start = Time(res.jd_start, format="jd", scale="utc")
        h["DATE-OBS"] = (start.isot, "UTC exposure start")
        h["TIMESRC"] = (timing[:68], "where DATE-OBS comes from")
        h["EXPTIME"] = (float(res.duration_s), "exposure length (s)")
        h["FILTER"] = res.filter_name
        h["IMAGETYP"] = "Light"
        if self.site:
            h["SITELAT"], h["SITELONG"], h["SITEELEV"] = self.site.lat_deg, self.site.lon_deg, self.site.alt_m
        if math.isfinite(res.ra_deg):
            h["RA"], h["DEC"] = (res.ra_deg, "mount pointing, ICRS deg"), (res.dec_deg, "mount pointing, ICRS deg")
            if self.pixel_scale_arcsec:
                from asteroid_tracker_agent.imaging.frames import cd_matrix

                ny, nx = data.shape[:2]
                cd = cd_matrix(self.pixel_scale_arcsec, self.camera_rotation_deg) / 3600.0
                h["CTYPE1"], h["CTYPE2"] = "RA---TAN", "DEC--TAN"
                h["CRVAL1"], h["CRVAL2"] = res.ra_deg, res.dec_deg
                h["CRPIX1"], h["CRPIX2"] = (nx + 1) / 2.0, (ny + 1) / 2.0
                for i in range(2):
                    for j in range(2):
                        h[f"CD{i + 1}_{j + 1}"] = cd[i, j]
                h["COMMENT"] = "WCS is the mount's pointing only (not plate-solved)"
        self.image_dir.mkdir(parents=True, exist_ok=True)
        stamp = start.isot.replace("-", "").replace(":", "").replace(".", "_")
        path = self.image_dir / f"img_{stamp}_{res.filter_name}.fits"
        fits.PrimaryHDU(data=np.asarray(data, np.float32), header=h).writeto(path, overwrite=False)
        return path

    # ------------------------------------------------------------------ the safety path (always attempted)
    def abort(self) -> CommandResult:
        """Stop any slew and any exposure; ok only if the mount confirms it is not slewing and the camera is
        not exposing."""
        notes, ok_all = [], True
        if self._value("atpark", kind=bool) is True:
            notes.append("mount parked: nothing to abort")
        else:
            ok, msg, _ = self._put("abortslew")
            if not ok:
                notes.append(f"abortslew: {msg}")
            done, dmsg = self._poll("slewing", lambda v: v is False, max_s=min(self.max_wait_s, 60.0))
            ok_all &= done
            notes.append("mount stopped" if done else f"mount NOT confirmed stopped: {dmsg}")
        state = self._value("camerastate", self.c)
        if state == 0:
            notes.append("camera idle")
        else:
            path = "abortexposure" if self.can.get("canabortexposure", True) else \
                "stopexposure" if self.can.get("canstopexposure") else None
            if path:
                ok, msg, _ = self._put(path, self.c)
                if not ok:
                    notes.append(f"{path}: {msg}")
            done, dmsg = self._poll("camerastate", lambda v: v in (0, 5), self.c, max_s=min(self.max_wait_s, 60.0))
            ok_all &= done
            notes.append("camera stopped" if done else f"camera NOT confirmed stopped: {dmsg}")
        return CommandResult(ok_all, "; ".join(notes))

    def park(self) -> CommandResult:
        """Park and confirm: AtPark polled until true, the park command retried. ok only when confirmed."""
        if self._value("atpark", kind=bool) is True:
            return CommandResult(True, "already parked (confirmed by AtPark)")
        if self.can and not self.can.get("canpark", False):
            return CommandResult(False, "ALARM: the mount cannot park (CanPark false)")
        notes = []
        if self.can.get("cansettracking", True):
            ok, msg, _ = self._put("tracking", Tracking="false")
            if not ok:
                notes.append(f"tracking off: {msg}")
        for attempt in range(1 + self.park_retries):
            ok, msg, _ = self._put("park", timeout=max(self.timeout, 30.0))   # synchronous in older interfaces
            if not ok:
                notes.append(f"park attempt {attempt + 1}: {msg}")
            done, dmsg = self._poll("atpark", lambda v: v is True)
            if done:
                return CommandResult(True, "; ".join([*notes, "parked (confirmed by AtPark)"]))
            notes.append(f"park attempt {attempt + 1} not confirmed: {dmsg}")
        return CommandResult(False, "ALARM: park not confirmed; " + "; ".join(notes))
