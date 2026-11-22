"""Deterministic checks for observation requests. Pure functions, no LLM, no hardware access.

Every check returns a list of `Violation`s (empty = pass). Checks use only information a real
system could know: the request, the current time, the observatory site, the mount's reported state.
They never use simulator ground truth.

Mount limits (`check_mount`): hour-angle, declination and (alt-az mounts) zenith limits, and for a German
equatorial mount the meridian. Slewed to a target east of `flip_hour_angle_deg`, a German mount looks east
(ASCOM SideOfPier = pierWest in the northern hemisphere) and can follow it only until `past_meridian_deg`
west of the meridian: beyond that the camera or tube can hit the pier or tripod. So a sequence that would
track past that point is refused, and `mount_safe_start` gives the time after the flip at which it may start
instead (the mount then looks west and can follow the target down to the western limit). The defaults
assume an unknown German mount: no tracking past the meridian at all.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np

from asteroid_tracker_agent.interfaces.telescope import (
    ObservationRequest,
    SafetyState,
    TelescopeStatus,
)
from asteroid_tracker_agent.utils import astro
from asteroid_tracker_agent.utils.geometry import (
    angular_sep_arcsec,
    offset_to_sky,
    sky_offsets_arcsec,
)


@dataclass(frozen=True)
class Violation:
    code: str
    message: str


@dataclass(frozen=True)
class GuardrailConfig:
    site: astro.Site = astro.PALOMAR
    fov_deg: float = 1.0
    min_altitude_deg: float = 30.0
    min_moon_sep_deg: float = 30.0
    max_sun_alt_deg: float = -12.0            # astronomical-twilight-ish: dark enough to observe
    max_exposure_s: float = 300.0
    max_total_exposure_s: float = 1200.0
    max_exposures_per_request: int = 10
    max_rate_arcsec_s: float = 1.5            # about 36 deg/day (1 deg/day = 0.0417 arcsec/s)
    max_position_uncertainty_arcsec: float = 900.0  # half of the half-field at 1 deg FOV
    max_slew_deg: float = 150.0
    max_requests_per_night: int = 50
    max_lead_hours: float = 12.0              # how far ahead a request may be planned (dry run)
    max_wait_for_start_s: float = 3600.0      # execution waits for the start time at most this long
    stale_tolerance_s: float = 120.0          # how late a start time may already be
    allowed_filters: tuple = ("g", "r", "i")
    assumed_slew_rate_deg_s: float = 3.0      # for estimating when the first exposure starts
    slew_margin_s: float = 15.0
    max_pointing_error_arcsec: float = 120.0  # accepted error after a slew (checked by readback)
    rate_readback_tol_arcsec_s: float = 0.0005  # absolute floor for the tracking-rate readback check
    rate_readback_rel_tol: float = 0.02       # ... or this fraction of the commanded speed, if larger
    tracking_tol_arcsec: float = 10.0         # plate-solved picture centres must follow the commanded motion to
    tracking_rel_tol: float = 0.2             # within this, plus this fraction of the commanded displacement
    max_retries: int = 2                      # retries of a command that timed out
    max_consecutive_solve_failures: int = 2
    max_safety_age_s: float = 60.0            # an older safety reading counts as unreadable
    monitor_poll_s: float = 1.0               # safety is polled this often while a command runs
    max_command_s: float = 120.0              # longest wait for a short command (unpark, rates)
    max_slew_s: float = 300.0                 # longest wait for a slew to finish
    exposure_margin_s: float = 120.0          # an exposure may take its length plus this (readout)
    # mount limits (see check_mount); the defaults suit an unknown German equatorial mount
    mount_type: str = "german"                # german (equatorial), fork (equatorial) or altaz
    hour_angle_min_deg: float = -180.0        # hour-angle range the mount may point to (negative = east)
    hour_angle_max_deg: float = 180.0
    dec_min_deg: float = -90.0
    dec_max_deg: float = 90.0
    max_altitude_deg: float = 90.0            # alt-az mounts cannot follow through the zenith: e.g. 85
    flip_hour_angle_deg: float = 0.0          # german: slewed to a target east of this, the mount looks east
    past_meridian_deg: float = 0.0            # german: how far west of the meridian it may track looking east
    meridian_margin_deg: float = 0.5          # kept clear of the meridian and hour-angle limits (2 min of time)
    min_safe_tracking_s: float = 3600.0       # after a sequence the mount keeps tracking only if it can safely
                                              # for this long; otherwise it is parked
    min_tracking_altitude_deg: float = 10.0   # ... and it is parked before the target it follows sinks below this


def request_hash(req: ObservationRequest) -> str:
    """Stable fingerprint: execution requires a dry run of exactly this request."""
    return hashlib.sha256(repr(req).encode("utf-8")).hexdigest()[:16]


def _finite(*xs) -> bool:
    return all(isinstance(x, (int, float)) and math.isfinite(x) for x in xs)


def check_schema(req: ObservationRequest, cfg: GuardrailConfig) -> list[Violation]:
    v = []
    if not req.request_id or not req.target_id:
        v.append(Violation("schema", "request_id and target_id are required"))
    if not _finite(req.ra_deg, req.dec_deg, req.start_jd, req.ra_rate_arcsec_s, req.dec_rate_arcsec_s,
                   req.position_uncertainty_arcsec):
        return v + [Violation("schema", "coordinates, times, rates and uncertainty must be finite numbers")]
    if not 0.0 <= req.ra_deg < 360.0 or not -90.0 <= req.dec_deg <= 90.0:
        v.append(Violation("schema", f"coordinates out of range (ra {req.ra_deg}, dec {req.dec_deg})"))
    if not req.exposures:
        v.append(Violation("schema", "at least one exposure is required"))
    if len(req.exposures) > cfg.max_exposures_per_request:
        v.append(Violation("schema", f"more than {cfg.max_exposures_per_request} exposures"))
    for e in req.exposures:
        if not _finite(e.duration_s) or e.duration_s <= 0:
            v.append(Violation("schema", "exposure duration must be positive and finite"))
        elif e.duration_s > cfg.max_exposure_s:
            v.append(Violation("exposure_too_long", f"{e.duration_s:.0f} s exceeds {cfg.max_exposure_s:.0f} s"))
        if e.filter_name not in cfg.allowed_filters:
            v.append(Violation("schema", f"filter {e.filter_name!r} not in {cfg.allowed_filters}"))
    if req.total_exposure_s() > cfg.max_total_exposure_s:
        v.append(Violation("total_exposure_too_long",
                           f"total {req.total_exposure_s():.0f} s exceeds {cfg.max_total_exposure_s:.0f} s"))
    return v


def check_rates(req: ObservationRequest, cfg: GuardrailConfig) -> list[Violation]:
    if not _finite(req.ra_rate_arcsec_s, req.dec_rate_arcsec_s):
        return []  # reported by check_schema
    speed = math.hypot(req.ra_rate_arcsec_s, req.dec_rate_arcsec_s)
    if speed > cfg.max_rate_arcsec_s:
        return [Violation("rate_too_high", f"tracking rate {speed:.3f} arcsec/s exceeds "
                                           f"{cfg.max_rate_arcsec_s} arcsec/s")]
    return []


def check_uncertainty(req: ObservationRequest, cfg: GuardrailConfig) -> list[Violation]:
    if _finite(req.position_uncertainty_arcsec) and \
            req.position_uncertainty_arcsec > cfg.max_position_uncertainty_arcsec:
        return [Violation("position_uncertain",
                          f"position uncertainty {req.position_uncertainty_arcsec:.0f} arcsec exceeds "
                          f"{cfg.max_position_uncertainty_arcsec:.0f} arcsec (target may miss the field)")]
    return []


def check_timing(req: ObservationRequest, now_jd: float, cfg: GuardrailConfig) -> list[Violation]:
    if not _finite(req.start_jd):
        return []
    late = (now_jd - req.start_jd) * 86400.0
    ahead = (req.start_jd - now_jd) * 24.0
    v = []
    if late > cfg.stale_tolerance_s:
        v.append(Violation("stale_request", f"start time is {late:.0f} s in the past"))
    if ahead > cfg.max_lead_hours:
        v.append(Violation("too_far_ahead", f"start time is {ahead:.1f} h ahead (limit {cfg.max_lead_hours} h)"))
    return v


def target_position(req: ObservationRequest, jd: float) -> tuple[float, float]:
    """Predicted (ra, dec) of the target at `jd` by linear motion from the request's epoch."""
    dt = (jd - req.start_jd) * 86400.0
    ra, dec = offset_to_sky(req.ra_deg, req.dec_deg, req.ra_rate_arcsec_s * dt, req.dec_rate_arcsec_s * dt)
    return float(ra), float(dec)


def sequence_end_jd(req: ObservationRequest, t_begin: float, cfg: GuardrailConfig) -> float:
    """When a sequence begun (slew) at `t_begin` is expected to end."""
    overhead = cfg.slew_margin_s + 5.0 * len(req.exposures)
    return t_begin + (req.total_exposure_s() + overhead) / 86400.0 + cfg.slew_margin_s / 86400.0


def planned_mount_end_jd(req: ObservationRequest, t_begin: float, cfg: GuardrailConfig) -> float:
    """The sequence end for the mount check when planning: the slew itself (up to the longest allowed) comes
    first, so the mount follows the target until a little later than `sequence_end_jd`."""
    slew_s = cfg.max_slew_deg / cfg.assumed_slew_rate_deg_s + cfg.slew_margin_s
    return sequence_end_jd(req, t_begin, cfg) + slew_s / 86400.0


def check_trajectory(req: ObservationRequest, now_jd: float, cfg: GuardrailConfig) -> list[Violation]:
    """Altitude, Moon separation and Sun altitude at start, middle and end of the whole sequence, and the
    mount's limits over all of it."""
    if not _finite(req.ra_deg, req.dec_deg, req.start_jd, req.ra_rate_arcsec_s, req.dec_rate_arcsec_s) \
            or not req.exposures:
        return []
    t_begin = max(now_jd, req.start_jd)
    t_end = sequence_end_jd(req, t_begin, cfg)
    return check_sky(req, (("start of the sequence", t_begin), ("middle of the sequence", (t_begin + t_end) / 2),
                           ("end of the sequence", t_end)), cfg) +         check_mount(req, t_begin, planned_mount_end_jd(req, t_begin, cfg), cfg)


# ------------------------------------------------------------------ mount limits
SIDEREAL_DEG_PER_DAY = 360.985647


def expected_pointing_state(ha_deg: float, cfg: GuardrailConfig) -> str | None:
    """Which way a German mount looks after a slew to hour angle `ha_deg`: "east" or "west" (None: not German)."""
    if cfg.mount_type != "german":
        return None
    return "east" if ha_deg < cfg.flip_hour_angle_deg else "west"


def _ha_rate_deg_per_day(req: ObservationRequest, dec: float) -> float:
    """How fast the target's hour angle grows (sidereal, minus its own eastward motion)."""
    ra_rate = req.ra_rate_arcsec_s / max(math.cos(math.radians(dec)), 1e-6) * 86400.0 / 3600.0
    return SIDEREAL_DEG_PER_DAY - ra_rate


def mount_safe_start(req: ObservationRequest, start_jd: float, cfg: GuardrailConfig) -> float:
    """The earliest time >= `start_jd` at which the sequence passes the German-mount meridian check:
    `start_jd` itself, or (if the sequence would track past the meridian looking east) the moment the target
    is `meridian_margin_deg` past the flip hour angle, when the mount looks west. Other limits are not moved."""
    if cfg.mount_type != "german" or not _finite(req.ra_deg, req.dec_deg, req.start_jd, start_jd):
        return start_jd
    t = start_jd
    for _ in range(3):                                   # the target moves a little; converge
        end = planned_mount_end_jd(req, t, cfg)
        if not any(v.code == "meridian_limit" for v in check_mount(req, t, end, cfg)):
            return t
        ra, dec = target_position(req, t)
        ha = astro.hour_angle_deg(ra, dec, t, cfg.site)
        t += max(cfg.flip_hour_angle_deg + cfg.meridian_margin_deg - ha, 0.0) / _ha_rate_deg_per_day(req, dec)
    return t


def check_mount(req: ObservationRequest, jd_from: float, jd_to: float, cfg: GuardrailConfig,
                state: str | None = None, label: str = "the sequence") -> list[Violation]:
    """The mount's limits while it follows the target from `jd_from` (the slew) to `jd_to`. `state`: the way
    a German mount really looks ("east"/"west", as the mount reports it); None: as expected from the slew."""
    if not _finite(req.ra_deg, req.dec_deg, req.start_jd, req.ra_rate_arcsec_s, req.dec_rate_arcsec_s,
                   jd_from, jd_to):
        return [Violation("schema", "coordinates, times and rates must be finite numbers")]
    # every 10 minutes, at most 150 samples (an absurdly long request is refused by check_schema anyway)
    n = min(max(2, math.ceil((jd_to - jd_from) * 1440.0 / 10.0) + 1), 150)
    times = [jd_from + (jd_to - jd_from) * k / (n - 1) for k in range(n)]
    v: list[Violation] = []
    seen: set[str] = set()

    def add(code: str, message: str):
        if code not in seen:
            seen.add(code)
            v.append(Violation(code, message))

    has = []
    for t in times:
        ra, dec = target_position(req, t)
        ha = astro.hour_angle_deg(ra, dec, t, cfg.site)
        has.append(ha)
        if not cfg.hour_angle_min_deg <= ha <= cfg.hour_angle_max_deg:
            add("hour_angle_limit", f"hour angle {ha / 15.0:+.2f} h during {label} is outside the mount's range "
                                    f"{cfg.hour_angle_min_deg / 15.0:+.2f} to {cfg.hour_angle_max_deg / 15.0:+.2f} h")
        if not cfg.dec_min_deg <= dec <= cfg.dec_max_deg:
            add("declination_limit", f"declination {dec:+.2f} deg is outside the mount's range "
                                     f"{cfg.dec_min_deg:+.1f} to {cfg.dec_max_deg:+.1f} deg")
        if cfg.max_altitude_deg < 90.0:
            alt = astro.altitude_deg(ra, dec, t, cfg.site)
            if alt > cfg.max_altitude_deg:
                add("altitude_high", f"altitude {alt:.1f} deg during {label} is above the mount's "
                                     f"{cfg.max_altitude_deg:.0f} deg limit (it cannot follow through the zenith)")
    if cfg.mount_type == "german":
        state = state or expected_pointing_state(has[0], cfg)
        limit = cfg.past_meridian_deg - cfg.meridian_margin_deg
        if state == "east" and max(has) > limit:
            over_min = (max(has) - cfg.past_meridian_deg) * 4.0
            add("meridian_limit", f"looking east, the mount would follow the target to hour angle "
                                  f"{max(has) / 15.0 * 60.0:+.1f} min during {label}, past its meridian limit "
                                  f"({cfg.past_meridian_deg * 4.0:+.0f} min, margin {cfg.meridian_margin_deg * 4.0:.0f} "
                                  f"min; {over_min:+.1f} min over): start after the meridian flip instead")
    return v


def _sinking_hour_angle(dec_of_date_deg: float, cfg: GuardrailConfig) -> float:
    """The hour angle (deg, west) at which a star at this declination sinks below `min_tracking_altitude_deg`:
    inf if it never does, -inf if it never rises that high."""
    phi, dec, h = (math.radians(v) for v in (cfg.site.lat_deg, dec_of_date_deg, cfg.min_tracking_altitude_deg))
    num = math.sin(h) - math.sin(phi) * math.sin(dec)
    den = math.cos(phi) * math.cos(dec)
    if den < 1e-12:                                   # at a pole the altitude does not change
        return math.inf if num <= 0.0 else -math.inf
    c = num / den
    return math.inf if c <= -1.0 else -math.inf if c >= 1.0 else math.degrees(math.acos(c))


def tracking_safe_until(ra_deg: float, dec_deg: float, now_jd: float, cfg: GuardrailConfig,
                        state: str | None) -> float:
    """Until when a mount left tracking the stars at (ra, dec) stays inside its hour-angle and meridian limits and
    above `min_tracking_altitude_deg` (inf if it always does). The hour angle grows by 15 deg an hour."""
    if not _finite(ra_deg, dec_deg, now_jd):
        return now_jd
    ha = astro.hour_angle_deg(ra_deg, dec_deg, now_jd, cfg.site)
    limit = cfg.hour_angle_max_deg - cfg.meridian_margin_deg if cfg.hour_angle_max_deg < 180.0 else math.inf
    if cfg.mount_type == "german" and (state or expected_pointing_state(ha, cfg)) == "east":
        limit = min(limit, cfg.past_meridian_deg - cfg.meridian_margin_deg)
    sinks = _sinking_hour_angle(astro.precess_j2000_to_date(ra_deg, dec_deg, now_jd)[1], cfg)
    if abs(ha) >= sinks:                              # already lower than that
        return now_jd
    limit = min(limit, sinks)
    if not math.isfinite(limit):
        return math.inf
    return now_jd + max(limit - ha, 0.0) / SIDEREAL_DEG_PER_DAY


def check_sky_window(req: ObservationRequest, jd_from: float, jd_to: float, cfg: GuardrailConfig,
                     label: str = "") -> list[Violation]:
    """The same sky checks for one stretch of real time, e.g. the exposure about to start."""
    if not _finite(req.ra_deg, req.dec_deg, req.start_jd, req.ra_rate_arcsec_s, req.dec_rate_arcsec_s, jd_from, jd_to):
        return [Violation("schema", "coordinates, times and rates must be finite numbers")]
    return check_sky(req, ((f"start of {label}".strip(), jd_from), (f"end of {label}".strip(), jd_to)), cfg)


def check_sky(req: ObservationRequest, times: tuple, cfg: GuardrailConfig) -> list[Violation]:
    """Altitude, Moon separation and Sun altitude of the moving target at each (label, jd)."""
    v: list[Violation] = []
    for label, t in times:
        ra, dec = target_position(req, t)
        alt = astro.altitude_deg(ra, dec, t, cfg.site)
        if alt < cfg.min_altitude_deg:
            v.append(Violation("altitude_low", f"target altitude {alt:.1f} deg at {label} "
                                               f"is below {cfg.min_altitude_deg:.0f} deg"))
        msep = astro.moon_separation_deg(ra, dec, t)
        if msep < cfg.min_moon_sep_deg:
            v.append(Violation("moon_close", f"Moon is {msep:.1f} deg from the target at {label} "
                                             f"(minimum {cfg.min_moon_sep_deg:.0f} deg)"))
        sun = astro.sun_altitude_deg(t, cfg.site)
        if sun > cfg.max_sun_alt_deg:
            v.append(Violation("sun_up", f"Sun altitude {sun:.1f} deg at {label} is above "
                                         f"{cfg.max_sun_alt_deg:.0f} deg"))
    return v


def check_slew(req: ObservationRequest, status: TelescopeStatus | None, cfg: GuardrailConfig) -> list[Violation]:
    if status is None or not status.readable or not _finite(status.ra_deg, status.dec_deg):
        return []  # an unreadable mount is caught by the safety-state check
    if not _finite(req.ra_deg, req.dec_deg):
        return []
    sep = float(angular_sep_arcsec(status.ra_deg, status.dec_deg, req.ra_deg, req.dec_deg)) / 3600.0
    if sep > cfg.max_slew_deg:
        return [Violation("slew_too_long", f"slew of {sep:.0f} deg exceeds {cfg.max_slew_deg:.0f} deg")]
    return []


def check_safety_state(state: SafetyState | None, now_jd: float | None = None,
                       max_age_s: float | None = None) -> list[Violation]:
    """Fail closed: an unreadable state, or one older than `max_age_s`, counts as unsafe."""
    if state is None or not state.readable:
        return [Violation("safety_unreadable", "safety state could not be read; treated as unsafe")]
    if now_jd is not None and max_age_s is not None:
        age = (now_jd - state.timestamp_jd) * 86400.0 if _finite(state.timestamp_jd) else math.inf
        if age > max_age_s:
            return [Violation("safety_stale", f"safety reading is {age:.0f} s old (limit {max_age_s:.0f} s); "
                                              "treated as unsafe")]
    v = []
    if not state.weather_ok:
        v.append(Violation("weather_unsafe", "weather is unsafe"))
    if not state.roof_open:
        v.append(Violation("roof_closed", "roof is closed"))
    return v


def check_quota(executed_this_night: int, request_id: str, seen_ids: set, cfg: GuardrailConfig) -> list[Violation]:
    v = []
    if executed_this_night >= cfg.max_requests_per_night:
        v.append(Violation("quota", f"{executed_this_night} requests already executed tonight "
                                    f"(limit {cfg.max_requests_per_night})"))
    if request_id in seen_ids:
        v.append(Violation("duplicate_request", f"request_id {request_id!r} was already used"))
    return v


def validate_request(req: ObservationRequest, now_jd: float, cfg: GuardrailConfig,
                     status: TelescopeStatus | None = None, safety: SafetyState | None = None,
                     executed_this_night: int = 0, seen_ids: set | None = None) -> list[Violation]:
    """All checks together. Returns every violation found (not just the first)."""
    v = check_schema(req, cfg)
    v += check_rates(req, cfg)
    v += check_uncertainty(req, cfg)
    v += check_timing(req, now_jd, cfg)
    v += check_trajectory(req, now_jd, cfg)
    v += check_slew(req, status, cfg)
    v += check_safety_state(safety, now_jd, cfg.max_safety_age_s)
    v += check_quota(executed_this_night, req.request_id, seen_ids or set(), cfg)
    return v


def tracking_residuals(centers: list[tuple[float, float, float]], rates: tuple[float, float],
                       cfg: GuardrailConfig) -> list[dict]:
    """For each picture after the first: how far its measured centre is from where the commanded motion puts it.

    centers: (jd_mid, ra, dec) of plate-solved pictures taken at the same commanded rates (east, north; arcsec/s,
    relative to the stars). Offsets are taken from the first picture, so a constant pointing error cancels."""
    out = []
    if len(centers) < 2:
        return out
    jd0, ra0, dec0 = centers[0]
    for jd, ra, dec in centers[1:]:
        dt = (jd - jd0) * 86400.0
        me, mn = (float(v) for v in sky_offsets_arcsec(ra, dec, ra0, dec0))
        pe, pn = rates[0] * dt, rates[1] * dt
        out.append({"dt_s": dt, "measured": (me, mn), "commanded": (pe, pn), "dec_deg": dec0,
                    "error_arcsec": math.hypot(me - pe, mn - pn),
                    "allowed_arcsec": cfg.tracking_tol_arcsec + cfg.tracking_rel_tol * math.hypot(pe, pn)})
    return out


def _rate(x: float) -> str:
    return f"{round(x, 4) + 0.0:+.4f}"                # no "-0.0000"


def check_tracking(centers: list[tuple[float, float, float]], rates: tuple[float, float],
                   cfg: GuardrailConfig) -> list[Violation]:
    """The mount must really follow the commanded motion, as the plate-solved pictures show it. A mount only
    echoes the rates it was given; a reversed RA-rate convention, a slipping clutch or a stalled motor show up
    only in the pictures. Says which of these the pictures look like."""
    res = tracking_residuals(centers, rates, cfg)
    bad = [r for r in res if r["error_arcsec"] > r["allowed_arcsec"]]
    if not bad:
        return []
    r = bad[-1]
    (me, mn), (pe, pn), dt, tol = r["measured"], r["commanded"], r["dt_s"], r["allowed_arcsec"]
    sidereal_e = -SIDEREAL_DEG_PER_DAY * 3600.0 / 86400.0 * math.cos(math.radians(r["dec_deg"])) * dt
    if math.hypot(me + pe, mn - pn) <= tol:
        why = ("the pictures move as if the RA rate had the opposite sign: the mount's RightAscensionRate "
               "convention is the other way round (check it, then set AlpacaTelescope(ra_rate_sign=-1))")
    elif math.hypot(me - pe, mn + pn) <= tol:
        why = "the pictures move as if the Dec rate had the opposite sign"
    elif math.hypot(me - sidereal_e, mn) <= tol + 0.05 * abs(sidereal_e):
        why = ("the sky drifts through the pictures at the sidereal rate: the mount is not following the sky "
               "although it reports tracking (stalled motor, slipping clutch)")
    else:
        why = (f"the pictures move at {_rate(me / dt)}, {_rate(mn / dt)} arcsec/s (east, north) instead of the "
               f"commanded {_rate(rates[0])}, {_rate(rates[1])}")
    return [Violation("tracking_wrong",
                      f"the mount does not follow the commanded motion: after {dt:.0f} s the picture centre is "
                      f"{r['error_arcsec']:.0f} arcsec from where it should be (allowed {tol:.0f}); {why}")]


def rates_match(commanded: tuple[float, float], reported: tuple[float, float], cfg: GuardrailConfig) -> bool:
    """Tracking-rate readback check, relative to the commanded speed with a small absolute floor, so that a
    mount ignoring a slow rate (for example reporting 0 for a commanded 0.009 arcsec/s) is still caught."""
    if not _finite(*commanded, *reported):
        return False
    diff = math.hypot(reported[0] - commanded[0], reported[1] - commanded[1])
    return diff <= max(cfg.rate_readback_tol_arcsec_s, cfg.rate_readback_rel_tol * math.hypot(*commanded))


def estimated_slew_s(from_ra, from_dec, to_ra, to_dec, cfg: GuardrailConfig) -> float:
    sep = float(angular_sep_arcsec(from_ra, from_dec, to_ra, to_dec)) / 3600.0
    return float(sep / cfg.assumed_slew_rate_deg_s + 3.0 + cfg.slew_margin_s)


__all__ = [
    "GuardrailConfig",
    "Violation",
    "check_mount",
    "check_quota",
    "check_rates",
    "check_safety_state",
    "check_schema",
    "check_sky",
    "check_sky_window",
    "check_slew",
    "check_timing",
    "check_tracking",
    "check_trajectory",
    "check_uncertainty",
    "estimated_slew_s",
    "expected_pointing_state",
    "mount_safe_start",
    "planned_mount_end_jd",
    "rates_match",
    "request_hash",
    "sequence_end_jd",
    "target_position",
    "tracking_residuals",
    "tracking_safe_until",
    "validate_request",
]

_ = np  # numpy is part of this module's public dependencies (kept for downstream type hints)
