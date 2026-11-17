"""Deterministic checks for observation requests. Pure functions, no LLM, no hardware access.

Every check returns a list of `Violation`s (empty = pass). Checks use only information a real
system could know: the request, the current time, the observatory site, the mount's reported state.
They never use simulator ground truth.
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
from asteroid_tracker_agent.utils.geometry import angular_sep_arcsec, offset_to_sky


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
    max_retries: int = 2                      # retries of a command that timed out
    max_consecutive_solve_failures: int = 2
    max_safety_age_s: float = 60.0            # an older safety reading counts as unreadable
    monitor_poll_s: float = 1.0               # safety is polled this often while a command runs
    max_command_s: float = 120.0              # longest wait for a short command (unpark, rates)
    max_slew_s: float = 300.0                 # longest wait for a slew to finish
    exposure_margin_s: float = 120.0          # an exposure may take its length plus this (readout)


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


def check_trajectory(req: ObservationRequest, now_jd: float, cfg: GuardrailConfig) -> list[Violation]:
    """Altitude, Moon separation and Sun altitude at start, middle and end of the whole sequence."""
    if not _finite(req.ra_deg, req.dec_deg, req.start_jd, req.ra_rate_arcsec_s, req.dec_rate_arcsec_s) \
            or not req.exposures:
        return []
    t_begin = max(now_jd, req.start_jd)
    overhead = cfg.slew_margin_s + 5.0 * len(req.exposures)
    t_end = t_begin + (req.total_exposure_s() + overhead) / 86400.0 + cfg.slew_margin_s / 86400.0
    return check_sky(req, (("start of the sequence", t_begin), ("middle of the sequence", (t_begin + t_end) / 2),
                           ("end of the sequence", t_end)), cfg)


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
    "check_quota",
    "check_rates",
    "check_safety_state",
    "check_schema",
    "check_sky",
    "check_sky_window",
    "check_slew",
    "check_timing",
    "check_trajectory",
    "check_uncertainty",
    "estimated_slew_s",
    "rates_match",
    "request_hash",
    "target_position",
    "validate_request",
]

_ = np  # numpy is part of this module's public dependencies (kept for downstream type hints)
