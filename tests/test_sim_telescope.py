import numpy as np
import pytest

from asteroid_tracker_agent.interfaces.sim_telescope import (
    Fault,
    SimConfig,
    SimulatedTelescope,
    TargetTruth,
)
from asteroid_tracker_agent.utils import astro

ARCSEC_S_PER_DEG_DAY = 3600.0 / 86400.0  # 1 deg/day = 0.04167 arcsec/s


def zenith_target(jd, dec=30.0):
    """RA/Dec of a point near the meridian (high in the sky) at `jd`."""
    ra = (astro.gmst_deg(jd) + astro.PALOMAR.lon_deg) % 360.0
    return ra, dec


def make_sim(faults=(), seed=0, **kw):
    sim = SimulatedTelescope(SimConfig(faults=tuple(faults), seed=seed, **kw))
    ra, dec = zenith_target(sim.now_jd())
    return sim, ra, dec


def test_start_state_is_night_and_parked():
    sim, _, _ = make_sim()
    st = sim.get_safety_state()
    assert st.sun_alt_deg < -12 and st.parked and not st.safe_to_observe
    assert sim.get_status().parked


def test_nominal_sequence_keeps_a_moving_target_in_frame_with_matching_rates():
    sim, ra, dec = make_sim()
    rate = 3.0 * ARCSEC_S_PER_DEG_DAY  # 3 deg/day eastward
    sim.set_truth(TargetTruth(ra, dec, sim.now_jd(), rate, 0.0))
    assert sim.unpark().ok
    t0 = sim.now_jd()
    assert sim.slew(ra, dec).ok
    assert sim.now_jd() > t0  # slewing takes time
    # the target has moved during the slew; the planner would aim ahead, here we just re-slew onto it
    tx, ty = sim.truth.position(sim.now_jd())
    assert sim.slew(tx, ty).ok
    assert sim.set_tracking_rates(rate, 0.0).ok
    res = sim.expose(60.0, "r")
    assert res.ok and res.solved and res.target_in_frame is True
    assert res.trail_arcsec < 3.0 and res.pointing_error_arcsec < 30.0


def test_sidereal_tracking_loses_a_fast_target_but_matching_rates_keep_it():
    rate = 60.0 * ARCSEC_S_PER_DEG_DAY  # a very fast mover: 60 deg/day = 2.5 arcsec/s
    out = {}
    for label, apply_rates in (("sidereal", False), ("matched", True)):
        sim, ra, dec = make_sim()
        sim.unpark()
        sim.slew(ra, dec)
        sim.set_truth(TargetTruth(ra, dec, sim.now_jd(), rate, 0.0))
        if apply_rates:
            sim.set_tracking_rates(rate, 0.0)
        out[label] = sim.expose(600.0, "r")  # 10 minutes: 0.42 deg of drift at this rate
    assert out["sidereal"].target_in_frame is True  # 0.42 deg < 0.5 deg half field: still in frame...
    assert out["sidereal"].trail_arcsec == pytest.approx(rate * 600.0, rel=0.02)  # ...but badly trailed
    assert out["matched"].trail_arcsec < 5.0
    sim, ra, dec = make_sim()
    sim.unpark()
    sim.slew(ra, dec)
    sim.set_truth(TargetTruth(ra, dec, sim.now_jd(), rate, 0.0))
    assert sim.expose(1200.0, "r").target_in_frame is False  # 20 minutes: 0.83 deg, out of frame


def test_no_truth_means_no_in_frame_verdict():
    sim, ra, dec = make_sim()
    sim.unpark()
    sim.slew(ra, dec)
    res = sim.expose(30.0)
    assert res.ok and res.target_in_frame is None and res.trail_arcsec is None


def test_slew_time_scales_with_distance():
    sim, ra, dec = make_sim()
    sim.unpark()
    sim.slew(ra, dec)
    t0 = sim.now_jd()
    res = sim.slew((ra + 40.0) % 360.0, dec)
    assert res.ok
    expected = (40.0 * np.cos(np.radians(dec)) / 3.0 + 3.0) / 86400.0  # roughly, on-sky distance
    assert (sim.now_jd() - t0) == pytest.approx(expected, rel=0.25)


def test_horizon_limit_and_parked_refusals():
    sim, ra, dec = make_sim()
    assert not sim.slew(ra, dec).ok and "parked" in sim.slew(ra, dec).message
    assert not sim.expose(10.0).ok
    sim.unpark()
    low_ra, low_dec = (ra + 150.0) % 360.0, -40.0
    res = sim.slew(low_ra, low_dec)
    assert not res.ok and "below" in res.message
    assert sim.slew(ra, dec).ok


def test_weather_trip_closes_the_roof_refuses_motion_and_recovers_after_its_duration():
    sim, ra, dec = make_sim([Fault("weather_trip", start_command=3, duration=2)])
    sim.unpark()                              # command 1
    assert sim.slew(ra, dec).ok               # command 2
    res = sim.expose(30.0)                    # command 3: the trip happens here
    assert not res.ok and "interlock" in res.message
    st = sim.get_safety_state()
    assert not st.weather_ok and not st.roof_open and not st.safe_to_observe
    assert not sim.expose(30.0).ok            # command 4: still tripped
    assert sim.expose(30.0).ok                # command 5: window over, weather back
    assert sim.get_safety_state().safe_to_observe


def test_mount_limit_stops_one_slew_then_clears():
    sim, ra, dec = make_sim([Fault("mount_limit", start_command=2)])
    sim.unpark()
    first = sim.slew(ra, dec)
    assert not first.ok and "limit" in first.message
    assert sim.get_status().tracking_on is False
    assert sim.slew(ra, dec).ok and sim.get_status().tracking_on


def test_comms_timeout_blocks_commands_but_never_abort_or_park():
    sim, ra, dec = make_sim([Fault("comms_timeout", start_command=2, duration=3)])
    sim.unpark()                              # 1
    res = sim.slew(ra, dec)                   # 2: timeout
    assert not res.ok and "timeout" in res.message
    status = sim.get_status()
    assert status.readable is False and sim.get_safety_state().readable is False
    assert sim.abort().ok and sim.park().ok   # independent safety path
    assert not sim.set_tracking_rates(0, 0).ok  # 3: still timing out
    assert not sim.expose(10).ok              # 4: still timing out
    sim.unpark()                              # 5: window over
    assert sim.get_status().readable


def test_wrong_tracking_rate_is_accepted_but_not_applied():
    sim, ra, dec = make_sim([Fault("wrong_tracking_rate", start_command=1)])
    rate = 5.0 * ARCSEC_S_PER_DEG_DAY
    sim.unpark()
    sim.slew(ra, dec)
    sim.set_truth(TargetTruth(ra, dec, sim.now_jd(), rate, 0.0))
    res = sim.set_tracking_rates(rate, 0.0)
    assert res.ok                                    # the mount says yes...
    assert sim.get_status().tracking_ra_rate_arcsec_s == 0.0  # ...but readback shows sidereal
    exp = sim.expose(900.0)
    assert exp.trail_arcsec == pytest.approx(rate * 900.0, rel=0.02)  # and the target trails


def test_plate_solve_failure_flags_the_frame_unusable():
    sim, ra, dec = make_sim([Fault("plate_solve_failure", start_command=3)])
    sim.unpark()
    sim.slew(ra, dec)
    res = sim.expose(30.0)
    assert res.ok and res.solved is False and "FAILED" in res.message


def test_pointing_error_is_seeded():
    runs = []
    for seed in (1, 1, 2):
        sim, ra, dec = make_sim(seed=seed)
        sim.unpark()
        sim.slew(ra, dec)
        runs.append(sim.expose(10.0).pointing_error_arcsec)
    assert runs[0] == runs[1] and runs[0] != runs[2]


def test_unknown_fault_kind_is_rejected():
    with pytest.raises(ValueError, match="unknown fault"):
        Fault("meteor_strike", 1)


def test_park_stops_tracking_and_blocks_exposures():
    sim, ra, dec = make_sim()
    sim.unpark()
    sim.slew(ra, dec)
    assert sim.park().ok
    st = sim.get_status()
    assert st.parked and not st.tracking_on
    assert not sim.expose(10.0).ok


def test_log_records_operations_in_order():
    sim, ra, dec = make_sim()
    sim.unpark()
    sim.slew(ra, dec)
    sim.expose(10.0)
    assert [e["what"] for e in sim.s.log] == ["unpark", "slew", "expose"]
