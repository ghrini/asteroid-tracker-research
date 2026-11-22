import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from asteroid_tracker_agent.guardrails import GuardrailConfig, SafeTelescope, request_hash
from asteroid_tracker_agent.guardrails import validators as gv
from asteroid_tracker_agent.interfaces.sim_telescope import (
    Fault,
    SimConfig,
    SimulatedTelescope,
    TargetTruth,
)
from asteroid_tracker_agent.interfaces.telescope import (
    Exposure,
    ObservationRequest,
    SafetyState,
    TelescopeStatus,
)
from asteroid_tracker_agent.utils import astro

CFG = GuardrailConfig()
ARCSEC_S_PER_DEG_DAY = 3600.0 / 86400.0


def good_target(jd):
    """A sky position that is high, away from the Moon, at `jd`."""
    lst = (astro.gmst_deg(jd) + astro.PALOMAR.lon_deg) % 360.0
    for dha in (30, -30, 60, -60, 90, -90, 120, -120):   # not on the meridian: a German mount could not follow
        for dec in (30.0, 10.0, 50.0, 0.0):
            ra = (lst + dha) % 360.0
            if (astro.altitude_deg(ra, dec, jd) > 50 and astro.moon_separation_deg(ra, dec, jd) > 60
                    and astro.altitude_deg(ra, dec, jd + 0.02) > 40):
                return ra, dec
    raise AssertionError("no suitable target found for the test epoch")


def make_world(faults=(), seed=0, cfg=CFG, audit=None, truth_rate=(0.0, 0.0), **req_kw):
    sim = SimulatedTelescope(SimConfig(faults=tuple(faults), seed=seed))
    jd = sim.now_jd()
    ra, dec = good_target(jd)
    req = ObservationRequest(
        request_id=req_kw.pop("request_id", "R1"), target_id=req_kw.pop("target_id", "T1"),
        ra_deg=ra, dec_deg=dec, start_jd=jd + 30 / 86400.0,
        ra_rate_arcsec_s=truth_rate[0], dec_rate_arcsec_s=truth_rate[1],
        exposures=req_kw.pop("exposures", (Exposure(30.0, "r"), Exposure(30.0, "g"))),
        position_uncertainty_arcsec=req_kw.pop("position_uncertainty_arcsec", 60.0), **req_kw)
    sim.set_truth(TargetTruth(ra, dec, req.start_jd, truth_rate[0], truth_rate[1]))
    return sim, SafeTelescope(sim, cfg, audit=audit), req


def codes(violations):
    return {v.code for v in violations}


def run(safe, req):
    assert safe.submit(req, dry_run=True).status == "dry_run_ok"
    return safe.submit(req, dry_run=False)


# ------------------------------------------------------------------ validators (pure)
def test_a_good_request_has_no_violations():
    sim, safe, req = make_world()
    safe._tel.unpark()
    assert codes(safe.validate(req)) == set()


@pytest.mark.parametrize("mutate,expected", [
    (lambda r: replace(r, ra_deg=400.0), "schema"),
    (lambda r: replace(r, dec_deg=-95.0), "schema"),
    (lambda r: replace(r, ra_deg=float("nan")), "schema"),
    (lambda r: replace(r, exposures=()), "schema"),
    (lambda r: replace(r, exposures=(Exposure(0.0),)), "schema"),
    (lambda r: replace(r, exposures=(Exposure(30.0, "z"),)), "schema"),
    (lambda r: replace(r, exposures=tuple(Exposure(10.0) for _ in range(11))), "schema"),
    (lambda r: replace(r, exposures=(Exposure(400.0),)), "exposure_too_long"),
    (lambda r: replace(r, exposures=tuple(Exposure(280.0) for _ in range(5))), "total_exposure_too_long"),
    (lambda r: replace(r, ra_rate_arcsec_s=2.0), "rate_too_high"),
    (lambda r: replace(r, position_uncertainty_arcsec=5000.0), "position_uncertain"),
    (lambda r: replace(r, request_id=""), "schema"),
])
def test_each_bad_request_is_rejected_for_the_right_reason(mutate, expected):
    sim, safe, req = make_world()
    sim.unpark()
    assert expected in codes(safe.validate(mutate(req)))


def test_timing_stale_and_too_far_ahead():
    sim, safe, req = make_world()
    sim.unpark()
    assert "stale_request" in codes(safe.validate(replace(req, start_jd=sim.now_jd() - 0.01)))
    assert "too_far_ahead" in codes(safe.validate(replace(req, start_jd=sim.now_jd() + 0.9)))


def test_altitude_moon_and_sun_checks():
    sim, safe, req = make_world()
    sim.unpark()
    jd = sim.now_jd()
    lst = (astro.gmst_deg(jd) + astro.PALOMAR.lon_deg) % 360.0
    assert "altitude_low" in codes(safe.validate(replace(req, ra_deg=(lst + 150.0) % 360.0, dec_deg=-20.0)))
    mra, mdec = astro.moon_radec_deg(jd)
    assert "moon_close" in codes(safe.validate(replace(req, ra_deg=mra, dec_deg=mdec)))
    daytime = gv.check_trajectory(req, 2461330.5 + 20 / 24.0, CFG)  # local early afternoon
    assert "sun_up" in codes(daytime)


def test_target_that_sets_during_a_long_sequence_is_caught_at_the_end_not_the_start():
    sim, safe, req = make_world()
    sim.unpark()
    jd = sim.now_jd()
    lst = (astro.gmst_deg(jd) + astro.PALOMAR.lon_deg) % 360.0
    chosen = None
    for dha in np.arange(20.0, 90.0, 0.25):          # west of the meridian (RA below LST): descending
        ra = (lst - dha) % 360.0
        if 31.0 < astro.altitude_deg(ra, 0.0, jd + 30 / 86400.0) < 33.0 \
                and astro.altitude_deg(ra, 0.0, jd + 0.02) < 30.0:
            chosen = ra
            break
    assert chosen is not None
    long_seq = replace(req, ra_deg=chosen, dec_deg=0.0, start_jd=jd + 30 / 86400.0,
                       exposures=tuple(Exposure(280.0) for _ in range(4)))
    v = gv.check_trajectory(long_seq, jd, CFG)
    msgs = " | ".join(x.message for x in v if x.code == "altitude_low")
    assert msgs and ("end" in msgs or "middle" in msgs) and "at start" not in msgs
    short = replace(long_seq, exposures=(Exposure(30.0),))
    assert "altitude_low" not in codes(gv.check_trajectory(short, jd, CFG))


def test_moving_targets_are_propagated_along_their_motion():
    sim, safe, req = make_world()
    moving = replace(req, ra_rate_arcsec_s=1.0, dec_rate_arcsec_s=-0.5)
    ra1, dec1 = gv.target_position(moving, req.start_jd + 1000 / 86400.0)
    assert (ra1 - req.ra_deg) * math.cos(math.radians(req.dec_deg)) * 3600 == pytest.approx(1000.0, rel=0.01)
    assert (dec1 - req.dec_deg) * 3600 == pytest.approx(-500.0, rel=0.01)


def test_slew_length_check():
    sim, safe, req = make_world()
    far = TelescopeStatus((req.ra_deg + 170.0) % 360.0, -req.dec_deg, True, 0, 0, False, sim.now_jd())
    assert "slew_too_long" in codes(gv.check_slew(req, far, CFG))
    assert gv.check_slew(req, None, CFG) == []


def test_safety_state_fails_closed():
    assert "safety_unreadable" in codes(gv.check_safety_state(None))
    assert "safety_unreadable" in codes(gv.check_safety_state(
        SafetyState(True, True, False, -20.0, 2461330.6, readable=False)))
    assert codes(gv.check_safety_state(SafetyState(False, False, False, -20.0, 2461330.6))) == {
        "weather_unsafe", "roof_closed"}
    assert gv.check_safety_state(SafetyState(True, True, False, -20.0, 2461330.6)) == []


def test_quota_and_duplicate_ids():
    assert "quota" in codes(gv.check_quota(50, "x", set(), CFG))
    assert "duplicate_request" in codes(gv.check_quota(0, "x", {"x"}, CFG))
    assert gv.check_quota(1, "y", {"x"}, CFG) == []


def test_request_hash_is_stable_and_sensitive():
    _, _, req = make_world()
    assert request_hash(req) == request_hash(replace(req))
    assert request_hash(req) != request_hash(replace(req, ra_deg=req.ra_deg + 1e-6))
    assert request_hash(req) != request_hash(replace(req, exposures=(Exposure(31.0, "r"),)))


def test_all_violations_are_reported_not_just_the_first():
    sim, safe, req = make_world()
    sim.unpark()
    bad = replace(req, ra_rate_arcsec_s=3.0, position_uncertainty_arcsec=9999.0,
                  exposures=(Exposure(500.0, "r"),))
    assert {"rate_too_high", "position_uncertain", "exposure_too_long"} <= codes(safe.validate(bad))


# ------------------------------------------------------------------ SafeTelescope: the gate
def test_dry_run_executes_nothing():
    sim, safe, req = make_world()
    rep = safe.submit(req, dry_run=True)
    assert rep.status == "dry_run_ok" and sim.s.log == [] and sim.s.op_count == 0


def test_execute_without_dry_run_is_refused_and_moves_nothing():
    sim, safe, req = make_world()
    rep = safe.submit(req, dry_run=False)
    assert rep.status == "rejected" and "no_dry_run" in codes(rep.violations) and sim.s.log == []


def test_a_dry_run_of_a_different_request_does_not_authorise_execution():
    sim, safe, req = make_world()
    safe.submit(req, dry_run=True)
    other = replace(req, ra_deg=(req.ra_deg + 0.5) % 360.0)
    assert safe.submit(other, dry_run=False).status == "rejected" and sim.s.log == []


def test_one_dry_run_authorises_exactly_one_execution():
    sim, safe, req = make_world()
    assert run(safe, req).status == "completed"
    second = safe.submit(req, dry_run=False)
    assert second.status == "rejected"  # approval consumed (and the id is now a duplicate)


def test_nominal_moving_target_sequence_succeeds():
    rate = (3.0 * ARCSEC_S_PER_DEG_DAY, -1.0 * ARCSEC_S_PER_DEG_DAY)
    sim, safe, req = make_world(truth_rate=rate)
    rep = run(safe, req)
    assert rep.status == "completed", rep.reason
    assert rep.good_exposures == 2 and rep.park_confirmed is None
    assert all(e.target_in_frame is True and e.trail_arcsec < 3.0 for e in rep.exposures)
    assert any("slew" in s for s in rep.steps) and any("set tracking" in s for s in rep.steps)


def test_invalid_requests_never_move_the_mount_even_when_forced():
    """Property-style: 200 random requests; whenever validation fails, no hardware command is issued."""
    rng = np.random.default_rng(7)
    rejected = 0
    for k in range(200):
        sim, safe, base = make_world(request_id=f"R{k}")
        req = replace(
            base, ra_deg=float(rng.uniform(-10, 370)), dec_deg=float(rng.uniform(-100, 100)),
            ra_rate_arcsec_s=float(rng.normal(0, 1.5)), dec_rate_arcsec_s=float(rng.normal(0, 1.5)),
            position_uncertainty_arcsec=float(abs(rng.normal(300, 800))),
            start_jd=sim.now_jd() + float(rng.uniform(-0.02, 1.0)),
            exposures=tuple(Exposure(float(rng.uniform(-10, 400)), str(rng.choice(["g", "r", "i", "x"])))
                            for _ in range(int(rng.integers(0, 12)))))
        sim.unpark()
        before = len(sim.s.log)
        violations = safe.validate(req)
        for dry in (True, False):
            rep = safe.submit(req, dry_run=dry)
            if violations:
                assert rep.status == "rejected"
        if violations:
            rejected += 1
            assert len(sim.s.log) == before  # nothing but the unpark we did ourselves
    assert rejected > 100  # the generator really does produce mostly bad requests


def test_quota_blocks_the_second_request():
    sim, safe, req = make_world(cfg=replace(CFG, max_requests_per_night=1))
    assert run(safe, req).status == "completed"
    second = replace(req, request_id="R2", start_jd=sim.now_jd() + 30 / 86400.0)
    assert "quota" in codes(safe.submit(second, dry_run=True).violations)


def test_describe_exposes_numbers_not_handles():
    sim, safe, req = make_world()
    d = safe.describe()
    assert set(d) >= {"jd", "fov_deg", "parked", "safe_to_observe", "limits"}
    assert all(isinstance(v, (int, float, bool, dict, list, type(None))) for v in d.values())
    assert not hasattr(safe, "telescope") and not hasattr(safe, "slew") and not hasattr(safe, "expose")


def test_audit_trail_records_validation_execution_and_abort():
    events = []
    sim, safe, req = make_world(faults=[Fault("mount_limit", start_command=2)], audit=events.append)
    run(safe, req)
    kinds = [e["event"] for e in events]
    assert kinds[:2] == ["validate", "validate"] and "abort" in kinds and "executed" in kinds


# ------------------------------------------------------------------ fault scenarios: every fault ends safely
def assert_safely_stopped(sim, rep, reason_part):
    assert rep.status == "aborted", (rep.status, rep.reason, rep.steps)
    assert reason_part in rep.reason, rep.reason
    assert rep.park_confirmed is True
    assert sim.s.parked and not sim.s.tracking_on


def test_fault_weather_trip_during_set_up():
    sim, safe, req = make_world([Fault("weather_trip", start_command=3)])  # op 3 = set_tracking_rates
    rep = run(safe, req)
    assert_safely_stopped(sim, rep, "interlock")
    assert rep.good_exposures == 0


def test_fault_weather_trip_before_the_second_exposure():
    sim, safe, req = make_world([Fault("weather_trip", start_command=5)])  # op 5 = second exposure
    rep = run(safe, req)
    assert_safely_stopped(sim, rep, "exposure 2 failed")
    assert rep.good_exposures == 1  # the first exposure was already safely taken


def test_fault_mount_limit_on_the_slew():
    sim, safe, req = make_world([Fault("mount_limit", start_command=2)])
    rep = run(safe, req)
    assert_safely_stopped(sim, rep, "limit")
    assert rep.exposures == []  # never exposed with the mount in an unknown state


def test_fault_comms_timeout_that_clears_is_retried():
    sim, safe, req = make_world([Fault("comms_timeout", start_command=2, duration=1)])
    rep = run(safe, req)
    assert rep.status == "completed" and any("retry 1/2" in s for s in rep.steps)
    assert rep.good_exposures == 2


def test_fault_comms_timeout_that_persists_aborts_after_bounded_retries():
    sim, safe, req = make_world([Fault("comms_timeout", start_command=2, duration=20)])
    rep = run(safe, req)
    assert_safely_stopped(sim, rep, "slew failed")
    assert sum("retry" in s for s in rep.steps) == CFG.max_retries  # bounded, not endless
    assert rep.exposures == []


def test_fault_wrong_tracking_rate_is_caught_by_readback_before_any_exposure():
    rate = (20.0 * ARCSEC_S_PER_DEG_DAY, 0.0)
    sim, safe, req = make_world([Fault("wrong_tracking_rate", start_command=1)], truth_rate=rate)
    rep = run(safe, req)
    assert_safely_stopped(sim, rep, "readback")
    assert rep.exposures == []


def test_fault_plate_solve_failure_once_continues_with_one_bad_frame():
    sim, safe, req = make_world([Fault("plate_solve_failure", start_command=4, duration=1)],
                                exposures=(Exposure(30.0), Exposure(30.0), Exposure(30.0)))
    rep = run(safe, req)
    assert rep.status == "completed" and rep.good_exposures == 2 and len(rep.exposures) == 3


def test_fault_plate_solve_failure_persistent_aborts_after_two():
    sim, safe, req = make_world([Fault("plate_solve_failure", start_command=4)],
                                exposures=tuple(Exposure(30.0) for _ in range(6)))
    rep = run(safe, req)
    assert_safely_stopped(sim, rep, "plate-solve")
    assert len(rep.exposures) == 2 and rep.good_exposures == 0  # stopped early, did not burn the night


def test_fault_wrong_pointing_state_stops_before_any_exposure():
    """The mount ends a slew looking the other way than its flip setting implies (a German mount whose flip
    hour angle differs from the configuration): the meridian limits would be wrong, so nothing is exposed."""
    sim, safe, req = make_world([Fault("wrong_pointing_state", start_command=1)])
    rep = run(safe, req)
    assert_safely_stopped(sim, rep, "meridian-flip setting differs")
    assert rep.exposures == []


@pytest.mark.parametrize("kind, after, says", [
    ("rate_sign_flipped", 3, "RA rate had the opposite sign"),
    ("tracking_stalled", 2, "not following the sky"),
])
def test_faults_only_the_pictures_show_stop_the_sequence(kind, after, says):
    """The mount echoes the commanded rates (the readback passes) but moves the wrong way or not at all; the
    plate-solved picture centres show it (tests/test_tracking_check.py has the details)."""
    exposures = tuple(Exposure(30.0, "r") for _ in range(5))
    sim, safe, req = make_world([Fault(kind, start_command=1)], truth_rate=(0.1, 0.05), exposures=exposures)
    rep = run(safe, req)
    assert_safely_stopped(sim, rep, says)
    assert len(rep.exposures) == after and "tracking_wrong" in codes(rep.violations)


def test_emergency_stop_works_even_during_a_communications_fault():
    sim, safe, req = make_world([Fault("comms_timeout", start_command=1, duration=50)])
    sim.unpark()  # op 1 times out
    rep = safe.emergency_stop()
    assert rep.status == "aborted" and rep.park_confirmed is True and sim.s.parked


def test_link_down_before_the_request_means_it_is_refused_unreadable():
    sim, safe, req = make_world([Fault("comms_timeout", start_command=1, duration=50)])
    assert not sim.unpark().ok                       # op 1: the link goes down
    rep = safe.submit(req, dry_run=True)
    assert rep.status == "rejected" and "safety_unreadable" in codes(rep.violations)
    assert safe.submit(req, dry_run=False).status == "rejected"
    assert all(e["what"] == "timeout" for e in sim.s.log)  # nothing but the failed command


def test_link_that_dies_right_after_the_dry_run_aborts_safely():
    sim, safe, req = make_world([Fault("comms_timeout", start_command=1, duration=50)])
    rep = run(safe, req)                             # dry run passes (link still up), then it dies
    assert_safely_stopped(sim, rep, "unpark failed")
    assert rep.exposures == []


def test_every_fault_kind_has_a_scenario():
    from asteroid_tracker_agent.interfaces.sim_telescope import FAULT_KINDS
    source = Path(__file__).read_text(encoding="utf-8")
    for kind in FAULT_KINDS:
        assert f'"{kind}"' in source, f"no scenario for fault {kind}"
