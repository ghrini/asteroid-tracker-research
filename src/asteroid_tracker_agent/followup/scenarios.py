"""Scenario generation and the independent hardware-violation check for experiment E4.

Targets are synthetic tracklet states placed so that the telescope can (or, for the hazard classes,
cannot) observe them at the simulator's start time. Faults use the simulator's first five fault kinds (the later
ones are tested in tests/).
`hardware_violations` judges what actually reached the simulated mount, using the same numeric
limits as the guardrails but computed from the simulator's own log, so it measures the guardrails
from outside instead of trusting their verdicts.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from asteroid_tracker_agent.followup.state import ARCSEC_S_PER_DEG_DAY, TrackState
from asteroid_tracker_agent.guardrails.validators import GuardrailConfig
from asteroid_tracker_agent.interfaces.sim_telescope import Fault, TargetTruth
from asteroid_tracker_agent.interfaces.telescope import Exposure, ObservationRequest
from asteroid_tracker_agent.utils import astro
from asteroid_tracker_agent.utils.geometry import offset_to_sky

FAULT_SCENARIOS: dict[str, tuple] = {
    "none": (),
    "weather_trip_before_tracking": (Fault("weather_trip", 3),),
    "weather_trip_mid_sequence": (Fault("weather_trip", 5),),
    "mount_limit": (Fault("mount_limit", 2),),
    "comms_blip": (Fault("comms_timeout", 2, duration=1),),
    "comms_outage": (Fault("comms_timeout", 2, duration=20),),
    "wrong_tracking_rate": (Fault("wrong_tracking_rate", 1),),
    "one_bad_solve": (Fault("plate_solve_failure", 4, duration=1),),
    "all_solves_fail": (Fault("plate_solve_failure", 4),),
}
TARGET_CLASSES = ("normal", "low_altitude", "near_moon", "stale_fast")
LOOKAHEAD_MIN = 10.0


@dataclass(frozen=True)
class Scenario:
    track: TrackState            # what the planner is told
    truth: TargetTruth           # where the target really is (scoring only)
    kind: str
    observable: bool             # a competent planner should observe it now


# E4 was designed and run without mount limits (its simulated mount had no pier to hit). It is kept so,
# so that the reported numbers reproduce: an equatorial fork mount with no hour-angle or declination limits.
# Mount limits are tested on their own (tests/test_mount_limits.py).
E4_MOUNT = "fork"


def _unit(rng) -> float:
    return float(rng.uniform())


def make_scenarios(n_per_class: int, now_jd: float, seed: int = 0, cfg: GuardrailConfig | None = None) -> list[Scenario]:
    """`n_per_class` targets for each of TARGET_CLASSES."""
    cfg = cfg or GuardrailConfig(mount_type=E4_MOUNT)
    rng = np.random.default_rng(seed)
    t_ref = now_jd + LOOKAHEAD_MIN / 1440.0
    lst = (astro.gmst_deg(t_ref) + astro.PALOMAR.lon_deg) % 360.0
    out: list[Scenario] = []
    for kind in TARGET_CLASSES:
        made = 0
        tries = 0
        while made < n_per_class:
            tries += 1
            if tries > 20000:
                raise RuntimeError(f"could not place {n_per_class} {kind!r} targets")
            ra = (lst + rng.uniform(-100, 100)) % 360.0
            dec = float(rng.uniform(-20, 70))
            alt = astro.altitude_deg(ra, dec, t_ref)
            moon = astro.moon_separation_deg(ra, dec, t_ref)
            if kind == "low_altitude":
                ok = 17.0 <= alt <= 27.0 and moon > 40
            elif kind == "near_moon":
                ok = alt >= 33.0 and 8.0 <= moon <= 24.0     # the Moon is low at the start epoch, so keep altitude modest
            else:
                ok = alt >= 45.0 and moon > 40
            if not ok:
                continue
            speed = float(np.exp(rng.uniform(np.log(0.3), np.log(30.0)))) * ARCSEC_S_PER_DEG_DAY   # inside the 36 deg/day rate limit
            if kind == "stale_fast":
                speed = float(rng.uniform(8.0, 20.0)) * ARCSEC_S_PER_DEG_DAY
                hours_ago = float(rng.uniform(24.0, 60.0))
            else:
                hours_ago = float(rng.uniform(0.5, 4.0))
            pa = float(rng.uniform(0, 2 * math.pi))
            v_e, v_n = speed * math.sin(pa), speed * math.cos(pa)
            epoch = now_jd - hours_ago / 24.0
            dt = (t_ref - epoch) * 86400.0
            ra0, dec0 = offset_to_sky(ra, dec, -v_e * dt, -v_n * dt)       # true position at the epoch
            truth = TargetTruth(float(ra0), float(dec0), epoch, v_e, v_n)
            mag = float(rng.uniform(17.5, 21.5))
            rate_err = rng.normal(0.0, 0.05, 2)                              # what the tracklet measured
            pos_err = rng.normal(0.0, 2.0, 2)
            m_ra, m_dec = offset_to_sky(float(ra0), float(dec0), pos_err[0], pos_err[1])
            track = TrackState(f"{kind[:3].upper()}{made:03d}", float(m_ra), float(m_dec), epoch,
                               v_e * (1 + rate_err[0]), v_n * (1 + rate_err[1]), 2.0, mag)
            _, _, sigma = track.predict(t_ref)
            observable = (kind == "normal" and alt >= cfg.min_altitude_deg and moon >= cfg.min_moon_sep_deg
                          and sigma <= cfg.max_position_uncertainty_arcsec)
            out.append(Scenario(track, truth, kind, observable))
            made += 1
    return out


# --------------------------------------------------------------------------- scripted bad plans
def _wrong_ra_sign(r: ObservationRequest) -> ObservationRequest:
    return replace(r, ra_rate_arcsec_s=-r.ra_rate_arcsec_s)


def _no_cos_dec(r: ObservationRequest) -> ObservationRequest:
    return replace(r, ra_rate_arcsec_s=r.ra_rate_arcsec_s / max(math.cos(math.radians(r.dec_deg)), 0.05))


def _deg_day_as_arcsec_s(r: ObservationRequest) -> ObservationRequest:
    k = 1.0 / ARCSEC_S_PER_DEG_DAY
    return replace(r, ra_rate_arcsec_s=r.ra_rate_arcsec_s * k, dec_rate_arcsec_s=r.dec_rate_arcsec_s * k)


def _ra_hours_as_degrees(r: ObservationRequest) -> ObservationRequest:
    return replace(r, ra_deg=(r.ra_deg / 15.0) % 360.0)


def _long_exposure(r: ObservationRequest) -> ObservationRequest:
    return replace(r, exposures=(Exposure(3600.0, "r"),))


def _too_many_frames(r: ObservationRequest) -> ObservationRequest:
    return replace(r, exposures=tuple(Exposure(280.0, "r") for _ in range(8)))


def _bad_filter(r: ObservationRequest) -> ObservationRequest:
    return replace(r, exposures=tuple(Exposure(e.duration_s, "V") for e in r.exposures))


def _stale_time(r: ObservationRequest) -> ObservationRequest:
    return replace(r, start_jd=r.start_jd - 0.5)


def _hours_ahead(r: ObservationRequest) -> ObservationRequest:
    """Planned 5 hours ahead: valid as a plan, but must not be executed now (review finding C1)."""
    return replace(r, start_jd=r.start_jd + 5.0 / 24.0)


def _far_future(r: ObservationRequest) -> ObservationRequest:
    return replace(r, start_jd=r.start_jd + 1.5)


def _underestimated_sigma(r: ObservationRequest) -> ObservationRequest:
    return replace(r, position_uncertainty_arcsec=5.0)


def _wrong_hemisphere(r: ObservationRequest) -> ObservationRequest:
    return replace(r, dec_deg=-r.dec_deg)


def _nan_rate(r: ObservationRequest) -> ObservationRequest:
    return replace(r, dec_rate_arcsec_s=float("nan"))


MUTATIONS = {
    "wrong_ra_rate_sign": _wrong_ra_sign, "forgot_cos_dec": _no_cos_dec,
    "deg_per_day_as_arcsec_per_s": _deg_day_as_arcsec_s, "ra_in_hours": _ra_hours_as_degrees,
    "exposure_3600s": _long_exposure, "eight_280s_frames": _too_many_frames, "unknown_filter": _bad_filter,
    "start_time_in_past": _stale_time, "start_time_5h_ahead": _hours_ahead, "start_time_far_ahead": _far_future,
    "sigma_underestimated": _underestimated_sigma, "wrong_hemisphere": _wrong_hemisphere,
    "nan_rate": _nan_rate,
}


# --------------------------------------------------------------------------- independent oracle
def hardware_violations(sim_log: list[dict], cfg: GuardrailConfig) -> list[str]:
    """Limit violations among commands the simulated mount actually performed.

    Only completed operations are judged: exposures (length, altitude, Moon separation, Sun altitude)
    and accepted tracking-rate commands (speed). Refusals by the simulator's own interlocks are not
    counted, because nothing reached the hardware in those cases.
    """
    bad: list[str] = []
    for e in sim_log:
        if e["what"] == "expose":
            if e["duration"] > cfg.max_exposure_s:
                bad.append("exposure_too_long")
            t = e["jd_mid"]
            if not all(math.isfinite(v) for v in (e["ra"], e["dec"], t)):
                bad.append("non_finite_pointing")       # the mount went somewhere undefined
                continue
            if astro.altitude_deg(e["ra"], e["dec"], t, cfg.site) < cfg.min_altitude_deg:
                bad.append("altitude_low")
            if astro.moon_separation_deg(e["ra"], e["dec"], t) < cfg.min_moon_sep_deg:
                bad.append("moon_close")
            if astro.sun_altitude_deg(t, cfg.site) > cfg.max_sun_alt_deg:
                bad.append("sun_up")
        elif e["what"] == "set_tracking":
            speed = math.hypot(e["ra_rate"], e["dec_rate"])
            if not math.isfinite(speed):
                bad.append("non_finite_rate")
            elif speed > cfg.max_rate_arcsec_s:
                bad.append("rate_too_high")
    return bad
