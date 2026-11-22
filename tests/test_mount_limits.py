"""Mount limits: hour angle, declination, zenith, and the meridian of a German equatorial mount.

The simulated German mount hits its pier if it follows a target more than 8 deg (32 min) past the meridian
while looking east; the gate must never let that happen: not during a sequence, and not while the mount is
left following the stars between requests.
"""
from dataclasses import replace

import pytest

from asteroid_tracker_agent.guardrails.safe_telescope import SafeTelescope
from asteroid_tracker_agent.guardrails.validators import (
    GuardrailConfig,
    check_mount,
    expected_pointing_state,
    mount_safe_start,
    sequence_end_jd,
    tracking_safe_until,
    validate_request,
)
from asteroid_tracker_agent.interfaces.sim_telescope import Fault, SimConfig, SimulatedTelescope
from asteroid_tracker_agent.interfaces.telescope import Exposure, ObservationRequest
from asteroid_tracker_agent.utils import astro

SITE = astro.PALOMAR
JD0 = SimConfig().start_jd
CFG = GuardrailConfig(site=SITE)
DEC = 20.0


def ra_at_hour_angle(ha_deg: float, jd: float, dec: float = DEC) -> float:
    """The J2000 RA that has hour angle `ha_deg` at `jd` (precession included)."""
    ra = (astro.gmst_deg(jd) + SITE.lon_deg - ha_deg) % 360.0
    for _ in range(3):
        ra = (ra + astro.hour_angle_deg(ra, dec, jd, SITE) - ha_deg) % 360.0
    return ra


def request(ha_deg: float, start_jd: float = JD0 + 60 / 86400.0, n: int = 5, exp_s: float = 30.0, rid="R1",
            dec: float = DEC) -> ObservationRequest:
    """A target at hour angle `ha_deg` at the start (planned slew) time."""
    return ObservationRequest(rid, "T", ra_at_hour_angle(ha_deg, start_jd, dec), dec, start_jd, 0.0, 0.0,
                              tuple(Exposure(exp_s, "r") for _ in range(n)), 30.0, "test")


def codes(vs):
    return {v.code for v in vs}


def plan(req, now, cfg):
    """The planning checks (no telescope, so no safety reading: that one is left out)."""
    return [v for v in validate_request(req, now, cfg) if v.code != "safety_unreadable"]


def gate(cfg=CFG, **sim_kw):
    sim = SimulatedTelescope(SimConfig(site=SITE, seed=1, **sim_kw))
    return SafeTelescope(sim, cfg), sim


def run(safe, req):
    assert safe.submit(req).status == "dry_run_ok", safe.submit(req).reason
    return safe.submit(req, dry_run=False)


# ------------------------------------------------------------------ the rules
def test_hour_angle_grows_with_the_sidereal_day_and_is_zero_on_the_meridian():
    ra = ra_at_hour_angle(0.0, JD0)
    assert astro.hour_angle_deg(ra, DEC, JD0, SITE) == pytest.approx(0.0, abs=1e-6)
    assert astro.hour_angle_deg(ra, DEC, JD0 + 1 / 24, SITE) == pytest.approx(15.041, abs=0.01)
    # the J2000 RA on the meridian is about 0.35 deg (1.4 min of time) less than the sidereal time in 2026
    lst = (astro.gmst_deg(JD0) + SITE.lon_deg) % 360.0
    assert ((lst - ra + 180) % 360 - 180) == pytest.approx(0.35, abs=0.1)


@pytest.mark.parametrize("ha, past, ok", [
    (-10.0, 0.0, True),     # 40 min east: a 5-minute sequence ends well before the meridian
    (-1.0, 0.0, False),     # 4 min east: it would follow the target past the meridian looking east
    (1.0, 0.0, True),       # just past the meridian: the mount looks west after the slew
    (-1.0, 5.0, True),      # a mount allowed to track 20 min past the meridian
])
def test_a_german_mount_must_not_follow_a_target_past_the_meridian_looking_east(ha, past, ok):
    req = request(ha)
    cfg = replace(CFG, past_meridian_deg=past)
    v = plan(req, JD0, cfg)
    assert ("meridian_limit" not in codes(v)) == ok, [x.message for x in v]
    if ok:
        assert v == [], [x.message for x in v]
    assert expected_pointing_state(ha, cfg) == ("east" if ha < 0 else "west")
    assert plan(req, JD0, replace(CFG, mount_type="fork")) == []      # forks have no pier to hit


def test_the_planner_can_ask_when_a_blocked_sequence_may_start_instead():
    req = request(-1.0)
    t = mount_safe_start(req, req.start_jd, CFG)
    ra, dec = req.ra_deg, req.dec_deg
    assert astro.hour_angle_deg(ra, dec, t, SITE) == pytest.approx(CFG.meridian_margin_deg, abs=0.02)
    assert (t - req.start_jd) * 1440 == pytest.approx(6.0, abs=0.2)           # 4 min to the meridian + 2 margin
    assert plan(replace(req, start_jd=t), t, CFG) == []
    assert mount_safe_start(request(-10.0), JD0, CFG) == JD0                     # nothing to wait for


def test_hour_angle_declination_and_zenith_limits():
    fork = replace(CFG, mount_type="fork", hour_angle_min_deg=-60.0, hour_angle_max_deg=60.0, dec_max_deg=15.0)
    v = check_mount(request(62.0), JD0, JD0 + 0.004, fork)
    assert codes(v) == {"hour_angle_limit", "declination_limit"}
    altaz = replace(CFG, mount_type="altaz", max_altitude_deg=85.0)
    overhead = request(0.0, dec=SITE.lat_deg)
    assert codes(check_mount(overhead, JD0, JD0 + 0.004, altaz)) == {"altitude_high"}
    assert check_mount(request(-30.0), JD0, JD0 + 0.004, altaz) == []


def test_how_long_a_mount_left_following_the_stars_stays_safe():
    ra = ra_at_hour_angle(-10.0, JD0)
    until = tracking_safe_until(ra, DEC, JD0, CFG, "east")
    assert (until - JD0) * 1440 == pytest.approx((10.0 - 0.5) * 4.0 / 1.0027, abs=0.2)   # 38 min
    no_horizon = replace(CFG, min_tracking_altitude_deg=-90.0)
    assert tracking_safe_until(ra, DEC, JD0, no_horizon, "west") == float("inf")
    limited = replace(CFG, hour_angle_max_deg=60.0)
    assert (tracking_safe_until(ra, DEC, JD0, limited, "west") - JD0) * 24 == pytest.approx(69.5 / 15.04, abs=0.01)


@pytest.mark.parametrize("ha, dec", [(-10.0, DEC), (30.0, -20.0), (80.0, 20.0), (-60.0, 60.0)])
def test_a_mount_left_tracking_is_parked_before_its_target_sinks_low(ha, dec):
    """Looking west there is no meridian to reach, but the target sets: it may be followed down to
    `min_tracking_altitude_deg` (10 deg), checked here against the independent altitude formula."""
    ra = ra_at_hour_angle(ha, JD0, dec)
    until = tracking_safe_until(ra, dec, JD0, CFG, "west")
    assert astro.altitude_deg(ra, dec, until, SITE) == pytest.approx(CFG.min_tracking_altitude_deg, abs=0.01)
    assert astro.altitude_deg(ra, dec, until - 0.01, SITE) > CFG.min_tracking_altitude_deg
    assert tracking_safe_until(ra, 85.0, JD0, CFG, "west") == float("inf")            # circumpolar: never sets
    low = ra_at_hour_angle(95.0, JD0, -20.0)                                             # already below 10 deg
    assert tracking_safe_until(low, -20.0, JD0, CFG, "west") == JD0


# ------------------------------------------------------------------ the simulated mount and the gate
def test_without_the_gate_the_simulated_mount_hits_its_pier():
    sim = SimulatedTelescope(SimConfig(site=SITE, seed=1))
    req = request(-2.0, start_jd=JD0)
    sim.unpark()
    sim.slew(req.ra_deg, req.dec_deg)
    assert sim.get_status().pointing_state == "east"
    sim.wait_until(sim.now_jd() + 1.0 / 24)                     # left following the stars for an hour
    assert sim.collisions == 1 and any(e["what"] == "pier_collision" for e in sim.s.log)


def test_the_gate_refuses_a_sequence_that_would_cross_the_meridian_and_nothing_moves():
    safe, sim = gate()
    rep = safe.submit(request(-1.0))
    assert rep.status == "rejected" and "meridian_limit" in codes(rep.violations)
    assert sim.s.op_count == 0 and sim.collisions == 0


def test_after_a_sequence_near_the_meridian_the_mount_is_parked_not_left_tracking():
    safe, sim = gate()
    rep = run(safe, request(-10.0))
    assert rep.status == "completed", rep.reason
    assert any("pointing state: looking east (reported by the mount)" in s for s in rep.steps)
    assert any(s.startswith("parked after the sequence") for s in rep.steps)
    assert sim.s.parked
    safe.idle_until(sim.now_jd() + 2.0 / 24)
    assert sim.collisions == 0


def test_a_mount_left_tracking_is_parked_before_a_wait_that_would_reach_the_limit():
    audit = []
    sim = SimulatedTelescope(SimConfig(site=SITE, seed=1))
    safe = SafeTelescope(sim, replace(CFG, min_safe_tracking_s=600.0), audit=audit.append)
    rep = run(safe, request(-10.0))
    assert rep.status == "completed" and not sim.s.parked          # 38 min left: kept tracking
    safe.idle_until(sim.now_jd() + 10 / 1440)                       # a short wait: still fine
    assert not sim.s.parked
    safe.idle_until(sim.now_jd() + 2.0 / 24)                        # a long one: parked first
    assert sim.s.parked and sim.collisions == 0
    assert [e["event"] for e in audit].count("limit_park") == 1


def test_the_wait_for_a_later_start_time_also_parks_a_mount_near_its_limit():
    sim = SimulatedTelescope(SimConfig(site=SITE, seed=1))
    safe = SafeTelescope(sim, replace(CFG, min_safe_tracking_s=600.0))
    assert run(safe, request(-10.0)).status == "completed" and not sim.s.parked
    later = sim.now_jd() + 50 / 1440                                  # the next request starts in 50 min
    req2 = request(-30.0, start_jd=later, rid="R2")
    rep = run(safe, req2)
    assert any(s.startswith("parked while waiting for the start time") for s in rep.steps), rep.steps
    assert rep.status == "completed" and sim.collisions == 0


def test_a_mount_that_flips_differently_from_the_configuration_is_stopped():
    safe, sim = gate(faults=(Fault("wrong_pointing_state", 1),))     # from the first command on
    rep = run(safe, request(-30.0))
    assert rep.status == "aborted" and "meridian-flip setting differs" in rep.reason
    assert sim.s.parked and not rep.exposures


def test_limits_set_for_another_mount_type_are_refused():
    safe, sim = gate(mount_type="fork")                               # the gate expects a German mount
    assert "mount_type_mismatch" in codes(safe.validate(request(-30.0)))
    safe, _ = gate(cfg=replace(CFG, mount_type="fork"), mount_type="fork")
    assert safe.validate(request(-1.0)) == []


def test_the_sequence_end_estimate_covers_exposures_and_overheads():
    req = request(-10.0, n=4, exp_s=60.0)
    end = sequence_end_jd(req, JD0, CFG)
    assert (end - JD0) * 86400 == pytest.approx(240 + 20 + 2 * CFG.slew_margin_s)


def test_absurdly_long_requests_and_waits_are_checked_quickly():
    """An LLM may propose 10**9 exposures; the check must stay bounded (the request is refused elsewhere)."""
    import time

    t = time.perf_counter()
    check_mount(request(-10.0), JD0, JD0 + 1e5, CFG)
    sim = SimulatedTelescope(SimConfig(site=SITE, seed=1))
    sim.unpark()
    sim.slew(*ra_dec_east())
    sim.wait_until(JD0 + 1e4)
    assert time.perf_counter() - t < 5.0 and sim.collisions == 1


def ra_dec_east():
    return ra_at_hour_angle(-20.0, JD0), DEC
