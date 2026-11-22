"""Regression tests for the safety holes found in the 2026-11-16 review (docs/REVIEW_2026-11-16.md).

C1  a request planned for later was validated for its start time but executed at once
C2  an exception from the backend escaped and left the mount unparked and tracking
H1  a completed sequence left the mount at the target's rates; nothing parked it
H5  safety was only checked between exposures, never while a command was running
M1  a slow commanded rate that the mount ignored passed the absolute readback tolerance
"""
import threading
import time
from dataclasses import replace

import pytest

from asteroid_tracker_agent.followup.scenarios import hardware_violations
from asteroid_tracker_agent.guardrails import GuardrailConfig, SafeTelescope
from asteroid_tracker_agent.guardrails import validators as gv
from asteroid_tracker_agent.interfaces.sim_telescope import (
    Fault,
    SimConfig,
    SimulatedTelescope,
    TargetTruth,
)
from asteroid_tracker_agent.interfaces.telescope import (
    Exposure,
    ExposureResult,
    ObservationRequest,
    SafetyState,
)
from asteroid_tracker_agent.utils import astro

CFG = GuardrailConfig()
NIGHT = SimConfig().start_jd
ARCSEC_S_PER_DEG_DAY = 3600.0 / 86400.0


def lst_deg(jd):
    return (astro.gmst_deg(jd) + astro.PALOMAR.lon_deg) % 360.0


def good_target(jd):
    for dha in (30, -30, 60, -60):   # not on the meridian: a German mount could not follow
        for dec in (30.0, 10.0, 50.0):
            ra = (lst_deg(jd) + dha) % 360.0
            if astro.altitude_deg(ra, dec, jd) > 50 and astro.moon_separation_deg(ra, dec, jd) > 60:
                return ra, dec
    raise AssertionError("no suitable target")


def request(ra, dec, start_jd, n=2, exp_s=30.0, rate=(0.0, 0.0), rid="R1"):
    return ObservationRequest(rid, "T1", ra, dec, start_jd, rate[0], rate[1],
                              tuple(Exposure(exp_s, "r") for _ in range(n)), 60.0)


def world(sim_cfg=None, cfg=CFG, sim_cls=SimulatedTelescope, rate=(0.0, 0.0), start_in_s=30.0, **kw):
    sim = sim_cls(sim_cfg or SimConfig())
    ra, dec = good_target(sim.now_jd())
    req = request(ra, dec, sim.now_jd() + start_in_s / 86400.0, rate=rate, **kw)
    sim.set_truth(TargetTruth(ra, dec, req.start_jd, *rate))
    return sim, SafeTelescope(sim, cfg), req


def run(safe, req):
    assert safe.submit(req, dry_run=True).status == "dry_run_ok"
    return safe.submit(req, dry_run=False)


def moved(sim):
    return [e for e in sim.s.log if e["what"] in ("slew", "set_tracking", "expose")]


# ------------------------------------------------------------------ C1: never execute early
def test_request_planned_hours_ahead_is_not_executed_now_in_daylight():
    day = NIGHT - 7.0 / 24.0                                   # Sun about 47 deg up at Palomar
    assert astro.sun_altitude_deg(day) > 30
    ra, dec = (lst_deg(NIGHT) + 15.0) % 360.0, 70.0            # transits an hour after the start, above the mount limit now
    sim = SimulatedTelescope(SimConfig(start_jd=day))
    sim.set_truth(TargetTruth(ra, dec, NIGHT))
    safe = SafeTelescope(sim, CFG)
    req = request(ra, dec, NIGHT, n=3)
    assert safe.submit(req, dry_run=True).status == "dry_run_ok"     # planning ahead is allowed
    rep = safe.submit(req, dry_run=False)
    assert rep.status == "rejected" and [v.code for v in rep.violations] == ["too_early"]
    assert moved(sim) == [] and hardware_violations(sim.s.log, CFG) == []


def test_execution_waits_for_the_start_time_then_runs():
    sim, safe, req = world(start_in_s=20 * 60)
    rep = run(safe, req)
    assert rep.status == "completed", rep.reason
    first = next(e for e in sim.s.log if e["what"] == "expose")
    assert first["jd"] >= req.start_jd and any(e["what"] == "wait" for e in sim.s.log)
    assert any(s.startswith("wait") for s in rep.steps)


def test_conditions_that_change_during_the_wait_are_caught_before_anything_moves():
    sim, safe, req = world(start_in_s=20 * 60)
    assert safe.submit(req, dry_run=True).status == "dry_run_ok"
    sim.s.weather_ok = False                                   # it clouds over after the plan was approved
    rep = safe.submit(req, dry_run=False)
    assert rep.status == "rejected" and "weather_unsafe" in {v.code for v in rep.violations}
    assert moved(sim) == [] and sim.s.parked


def test_sky_is_checked_again_before_every_exposure():
    """A camera with a very slow readout pushes exposure 2 hours later, when the target has set."""
    sim = SimulatedTelescope(SimConfig(readout_s=4 * 3600.0))
    jd = sim.now_jd()
    pick = None
    for ha in (15.0, 20.0, 25.0, 30.0):                       # west of the meridian, already setting
        for dec in (0.0, 10.0, -10.0, 20.0):
            ra = (lst_deg(jd) - ha) % 360.0
            if (astro.altitude_deg(ra, dec, jd) > 45 and astro.moon_separation_deg(ra, dec, jd) > 40
                    and astro.altitude_deg(ra, dec, jd + 4.2 / 24) < 25):
                pick = (ra, dec)
                break
        if pick:
            break
    assert pick, "no setting target found"
    req = request(*pick, jd + 30 / 86400.0, n=2)
    sim.set_truth(TargetTruth(*pick, req.start_jd))
    safe = SafeTelescope(sim, CFG)
    rep = run(safe, req)
    assert rep.status == "aborted" and "before exposure 2" in rep.reason and "altitude" in rep.reason
    assert len(rep.exposures) == 1 and sim.s.parked
    assert hardware_violations(sim.s.log, CFG) == []


# ------------------------------------------------------------------ C2: exceptions end in abort + park
class CrashingDriver(SimulatedTelescope):
    def set_tracking_rates(self, ra_rate_arcsec_s, dec_rate_arcsec_s):
        raise RuntimeError("driver crashed")


class UnreadableStatus(SimulatedTelescope):
    def get_status(self):
        raise TypeError("response had no Value")


def test_backend_exception_mid_sequence_stops_and_parks_instead_of_escaping():
    sim, safe, req = world(sim_cls=CrashingDriver)
    rep = run(safe, req)                                       # must not raise
    assert rep.status == "aborted" and "driver crashed" in rep.reason
    assert rep.park_confirmed is True and sim.s.parked and not sim.s.tracking_on


def test_backend_that_raises_while_being_read_is_refused_not_raised():
    sim = UnreadableStatus(SimConfig())
    ra, dec = good_target(sim.now_jd())
    rep = SafeTelescope(sim, CFG).submit(request(ra, dec, sim.now_jd() + 30 / 86400.0), dry_run=True)
    assert rep.status == "rejected" and "backend_error" in {v.code for v in rep.violations}
    assert sim.s.log == []


# ------------------------------------------------------------------ H1: leave the mount in a known state
def test_completed_sequence_returns_to_sidereal_and_end_session_parks():
    rate = (3.0 * ARCSEC_S_PER_DEG_DAY, -1.0 * ARCSEC_S_PER_DEG_DAY)
    sim, safe, req = world(rate=rate)
    rep = run(safe, req)
    assert rep.status == "completed" and rep.park_confirmed is None
    st = sim.get_status()
    assert (st.tracking_ra_rate_arcsec_s, st.tracking_dec_rate_arcsec_s) == (0.0, 0.0) and st.tracking_on
    assert any(s.startswith("return to sidereal tracking: ok") for s in rep.steps)
    end = safe.end_session()
    assert end.status == "parked" and end.park_confirmed and end.park_verified and sim.s.parked


def test_failed_return_to_sidereal_parks_but_keeps_the_science():
    # ops: unpark 1, slew 2, rates 3, exposure 4, exposure 5, return-to-sidereal 6 (refused: weather)
    sim, safe, req = world(sim_cfg=SimConfig(faults=(Fault("weather_trip", 6),)))
    rep = run(safe, req)
    assert rep.status == "completed" and rep.good_exposures == 2
    assert "could not confirm sidereal tracking" in rep.reason and rep.park_confirmed and sim.s.parked


# ------------------------------------------------------------------ H5: watch safety while commands run
class BlockingCamera(SimulatedTelescope):
    """An exposure that takes real wall-clock time and ends only when aborted (or after 5 s)."""

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self.released = threading.Event()
        self.exposing = threading.Event()
        self.exposing_at = None

    def expose(self, duration_s, filter_name="r"):
        self.exposing_at = time.monotonic()
        self.exposing.set()
        self.released.wait(5.0)
        return ExposureResult(False, "exposure aborted")

    def abort(self):
        self.released.set()
        return super().abort()


def test_weather_turning_bad_during_a_long_exposure_aborts_at_once():
    fast = replace(CFG, monitor_poll_s=0.02)
    sim, safe, req = world(sim_cls=BlockingCamera, cfg=fast)
    assert safe.submit(req, dry_run=True).status == "dry_run_ok"
    def spoil():                                               # clouds come 0.1 s into the exposure
        if sim.exposing.wait(10.0):
            time.sleep(0.1)
            sim.s.weather_ok = False

    threading.Thread(target=spoil, daemon=True).start()
    rep = safe.submit(req, dry_run=False)
    assert sim.exposing_at is not None and time.monotonic() - sim.exposing_at < 2.0   # not the whole 5 s
    assert rep.status == "aborted" and "unsafe while the command was running" in rep.reason
    assert sim.s.parked and rep.exposures == []


def test_a_command_that_hangs_is_aborted_after_its_time_limit():
    fast = replace(CFG, monitor_poll_s=0.02, exposure_margin_s=0.2)
    sim, safe, req = world(sim_cls=BlockingCamera, cfg=fast, exp_s=0.1)
    t0 = time.monotonic()
    rep = run(safe, req)
    assert time.monotonic() - t0 < 2.0
    assert rep.status == "aborted" and "did not finish within" in rep.reason and sim.s.parked


def test_a_stale_safety_reading_counts_as_unsafe():
    ts = 2461330.6
    old = SafetyState(True, True, False, -20.0, ts)
    assert gv.check_safety_state(old, ts + 30 / 86400.0, 60.0) == []
    assert [v.code for v in gv.check_safety_state(old, ts + 120 / 86400.0, 60.0)] == ["safety_stale"]

    class StaleSafety(SimulatedTelescope):
        def get_safety_state(self):
            s = super().get_safety_state()
            return replace(s, timestamp_jd=s.timestamp_jd - 600 / 86400.0)

    sim = StaleSafety(SimConfig())
    ra, dec = good_target(sim.now_jd())
    rep = SafeTelescope(sim, CFG).submit(request(ra, dec, sim.now_jd() + 30 / 86400.0), dry_run=True)
    assert rep.status == "rejected" and "safety_stale" in {v.code for v in rep.violations}


# ------------------------------------------------------------------ M1: relative rate readback
@pytest.mark.parametrize("cmd,reported,ok", [
    ((0.009, 0.009), (0.0, 0.0), False),          # mount ignored a slow rate: must be caught
    ((1.0, 0.0), (1.01, 0.0), True),              # 1% off a fast rate: fine
    ((1.0, 0.0), (1.05, 0.0), False),             # 5% off: caught
    ((0.0001, 0.0), (0.0, 0.0), True),            # negligible rate: below the absolute floor
    ((0.0, 0.0), (float("nan"), 0.0), False),     # unreadable rate never matches
])
def test_rate_readback_is_relative_with_a_small_floor(cmd, reported, ok):
    assert gv.rates_match(cmd, reported, CFG) is ok


def test_slow_rate_ignored_by_the_mount_is_caught_before_any_exposure():
    sim, safe, req = world(sim_cfg=SimConfig(faults=(Fault("wrong_tracking_rate", 1),)), rate=(0.009, 0.009))
    rep = run(safe, req)
    assert rep.status == "aborted" and "readback" in rep.reason and rep.exposures == [] and sim.s.parked
