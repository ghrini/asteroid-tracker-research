"""The watchdog: a separate process that parks the mount when the observing program cannot look after it.

Rules with a fake mount and clock; the gate's heartbeat and interlock; the simulated German mount left tracking
by a frozen program (it would hit its pier); a whole simulated night with the watchdog checking at every
heartbeat (no false alarms); and real processes: a killed program noticed by the real command-line watchdog
over HTTP (a small fake Alpaca mount on 127.0.0.1).
"""
import json
import subprocess
import sys
import threading
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

import pytest

from asteroid_tracker_agent.guardrails.safe_telescope import SafeTelescope
from asteroid_tracker_agent.guardrails.validators import GuardrailConfig
from asteroid_tracker_agent.guardrails.watchdog import (
    AlpacaWatchdogMount,
    Heartbeat,
    HeartbeatInfo,
    MountReading,
    Watchdog,
    WatchdogConfig,
    process_alive,
    read_json,
)
from asteroid_tracker_agent.interfaces.sim_telescope import SimConfig, SimulatedTelescope
from asteroid_tracker_agent.interfaces.telescope import Exposure, ObservationRequest
from asteroid_tracker_agent.utils import astro

ROOT = Path(__file__).resolve().parents[1]
SITE = astro.PALOMAR
JD0 = SimConfig().start_jd
CFG = GuardrailConfig(site=SITE)
T0 = 1.8e9


# ------------------------------------------------------------------ fakes
class Clock:
    def __init__(self, t=T0):
        self.t = t

    def __call__(self):
        return self.t


class FakeMount:
    """Unparked, tracking, 2 h east of the meridian (looking east), high, at night, weather fine."""

    def __init__(self, **kw):
        self.r = replace(MountReading(parked=False, slewing=False, tracking=True, ha_deg=-30.0, dec_deg=20.0,
                                      alt_deg=50.0, pointing_state="east", safe=True, sun_alt_deg=-30.0), **kw)
        self.readable, self.park_ok, self.parks = True, True, 0

    def read(self):
        return replace(self.r) if self.readable else None

    def park_now(self, timeout_s):
        self.parks += 1
        if self.park_ok:
            self.r.parked, self.r.tracking, self.r.pointing_state = True, False, None
            return True, "parked"
        return False, "no answer from the mount"


def setup(tmp_path, alive=lambda pid: True, mount=None, **cfg):
    clock = Clock()
    hb = Heartbeat(tmp_path / "heartbeat.json", clock=clock, require_watchdog=True)
    m = mount or FakeMount()
    wd = Watchdog(m, WatchdogConfig(str(hb.path), **cfg), clock=clock, alive=alive, log=None)
    return clock, m, hb, wd


# ------------------------------------------------------------------ the rules
def test_a_program_that_checks_in_and_a_mount_inside_its_limits_need_nothing(tmp_path):
    clock, m, hb, wd = setup(tmp_path)
    hb.beat("exposure 2 (30 s, r)", 60.0)
    st = wd.check()
    assert st["state"] == "watching" and m.parks == 0 and "exposure 2" in st["note"]
    assert Path(st["heartbeat"]) == hb.path.resolve()
    assert hb.watchdog_problem() is None
    assert read_json(wd.cfg.status_file)["state"] == "watching"


def test_a_program_that_misses_its_check_in_gets_the_mount_parked_and_the_trip_stays(tmp_path):
    clock, m, hb, wd = setup(tmp_path)
    hb.beat("planning the next request", 60.0)
    clock.t += 60.0 + 15.0 - 1.0
    assert wd.check()["state"] == "watching" and m.parks == 0        # within its promise plus the grace
    clock.t += 2.0
    st = wd.check()
    assert st["state"] == "tripped" and m.parks == 1 and m.r.parked
    assert "not checked in for 76 s although it promised to within 60 s (last activity: planning" in \
        st["tripped"]["reason"]
    assert st["tripped"]["park_ok"] is True
    # the program comes back: the watchdog stays tripped and the program may not move the mount
    hb.beat("exposure 1", 60.0)
    clock.t += 1000.0
    assert wd.check()["state"] == "tripped" and m.parks == 1
    assert "parked the mount" in hb.watchdog_problem() and "restart the watchdog" in hb.watchdog_problem()


def test_a_slow_program_is_fine_while_the_mount_is_parked(tmp_path):
    clock, m, hb, wd = setup(tmp_path, mount=FakeMount(parked=True, tracking=False))
    hb.beat("waiting out the weather", 60.0)
    clock.t += 3600.0
    st = wd.check()
    assert st["state"] == "waiting" and "late" in st["note"] and m.parks == 0 and wd.tripped is None
    assert hb.watchdog_problem() is None


def test_a_program_that_died_is_noticed_at_once(tmp_path):
    clock, m, hb, wd = setup(tmp_path, alive=lambda pid: False)
    hb.beat("exposure 3", 600.0)
    st = wd.check()
    assert st["state"] == "tripped" and m.parks == 1
    assert f"(process {hb.pid}) has stopped without parking the mount (last activity: exposure 3" in \
        st["tripped"]["reason"]


def test_an_unparked_mount_that_no_program_looks_after_is_parked(tmp_path):
    clock, m, hb, wd = setup(tmp_path)                                # no heartbeat written at all
    assert wd.check()["state"] == "waiting"
    clock.t += 119.0
    assert wd.check()["state"] == "waiting" and m.parks == 0
    clock.t += 2.0
    st = wd.check()
    assert st["state"] == "tripped" and "no program has checked in" in st["tripped"]["reason"]


def test_a_program_that_ended_without_parking_gets_the_mount_parked(tmp_path):
    clock, m, hb, wd = setup(tmp_path)
    hb.end("night over")
    assert wd.check()["state"] == "idle" and m.parks == 0
    clock.t += 16.0
    st = wd.check()
    assert st["state"] == "tripped" and "ended (night over) but left the mount unparked" in st["tripped"]["reason"]
    clock2, m2, hb2, wd2 = setup(tmp_path / "b", mount=FakeMount(parked=True))
    hb2.end()
    clock2.t += 1e5
    assert wd2.check()["state"] == "idle" and m2.parks == 0


@pytest.mark.parametrize("reading, cfg, reason", [
    ({"ha_deg": 0.3}, {}, "heading for the pier"),                         # looking east 1.2 min past
    ({"ha_deg": 3.0}, {"past_meridian_deg": 2.5}, "heading for the pier"),  # a mount allowed 10 min past
    ({"ha_deg": 61.0, "pointing_state": None}, {"mount_type": "fork", "hour_angle_max_deg": 60.0}, "hour angle"),
    ({"alt_deg": 3.0}, {}, "above the horizon, below 5 deg"),
    ({"sun_alt_deg": 1.0}, {}, "the Sun is 1.0 deg high"),
])
def test_a_mount_past_its_limits_is_parked_whatever_the_program_says(tmp_path, reading, cfg, reason):
    clock, m, hb, wd = setup(tmp_path, mount=FakeMount(**reading), **cfg)
    hb.beat("between requests", 900.0)
    assert wd.check()["state"] == "watching" and m.parks == 0          # one reading is not enough
    st = wd.check()
    assert st["state"] == "tripped" and reason in st["tripped"]["reason"] and m.parks == 1


@pytest.mark.parametrize("reading, cfg", [
    ({"ha_deg": 0.3, "pointing_state": "west"}, {}),      # looking west after the flip: fine
    ({"ha_deg": 0.3}, {"mount_type": "fork"}),            # a fork has no pier to hit
    ({"ha_deg": 0.3}, {"past_meridian_deg": 2.5}),        # allowed 10 min past
    ({"ha_deg": 0.3, "slewing": True}, {}),               # slewing: the path is the mount's business
    ({"alt_deg": 6.0, "sun_alt_deg": -0.5}, {}),
])
def test_inside_the_limits_nothing_happens(tmp_path, reading, cfg):
    clock, m, hb, wd = setup(tmp_path, mount=FakeMount(**reading), **cfg)
    hb.beat("between requests", 900.0)
    for _ in range(3):
        assert wd.check()["state"] == "watching"
    assert m.parks == 0


def test_a_single_odd_reading_is_not_enough(tmp_path):
    clock, m, hb, wd = setup(tmp_path)
    hb.beat("exposure", 60.0)
    m.r.alt_deg = -2.0
    wd.check()
    m.r.alt_deg = 50.0
    wd.check()
    m.r.alt_deg = -2.0
    wd.check()
    assert m.parks == 0 and wd.tripped is None


def test_unsafe_weather_that_lasts_with_the_mount_out_gets_it_parked(tmp_path):
    clock, m, hb, wd = setup(tmp_path, mount=FakeMount(safe=False))
    hb.beat("waiting 1800 s", 1900.0)                    # the program sleeps and does not watch the weather
    wd.check()
    clock.t += 119.0
    assert wd.check()["state"] == "watching" and m.parks == 0
    m.r.safe = True                                       # a short shower: the count starts again
    wd.check()
    m.r.safe = False
    clock.t += 1.0
    wd.check()
    clock.t += 119.0
    assert wd.check()["state"] == "watching"
    clock.t += 2.0
    st = wd.check()
    assert st["state"] == "tripped" and "safety monitor has said unsafe for 121 s" in st["tripped"]["reason"]


def test_a_mount_that_cannot_be_read_makes_the_watchdog_blind_and_the_program_wait(tmp_path):
    clock, m, hb, wd = setup(tmp_path)
    hb.beat("exposure", 60.0)
    m.readable = False
    st = wd.check()
    assert st["state"] == "blind" and m.parks == 0
    assert "the watchdog is blind" in hb.watchdog_problem()


def test_a_park_that_is_not_confirmed_is_an_alarm_and_is_tried_again(tmp_path):
    clock, m, hb, wd = setup(tmp_path, alive=lambda pid: False)
    m.park_ok = False
    hb.beat("exposure", 60.0)
    st = wd.check()
    assert st["tripped"]["park_ok"] is False and "ALARM: park NOT confirmed" in st["note"]
    clock.t += 30.0
    wd.check()
    assert m.parks == 1                                   # not every poll
    m.park_ok = True
    clock.t += 31.0
    st = wd.check()
    assert m.parks == 2 and st["tripped"]["park_ok"] is True and m.r.parked


def test_a_mount_unparked_again_after_a_trip_is_parked_again(tmp_path):
    clock, m, hb, wd = setup(tmp_path, alive=lambda pid: False)
    hb.beat("exposure", 60.0)
    wd.check()
    m.r.parked = False
    clock.t += 61.0
    wd.check()
    assert m.parks == 2 and m.r.parked


def test_the_alert_hook_runs_once_per_trip(tmp_path):
    calls = []
    clock = Clock()
    hb = Heartbeat(tmp_path / "hb.json", clock=clock)
    m = FakeMount()
    wd = Watchdog(m, WatchdogConfig(str(hb.path)), clock=clock, alive=lambda pid: False, log=None,
                  on_trip=calls.append)
    hb.beat("exposure", 60.0)
    wd.check()
    wd.check()
    assert len(calls) == 1 and "has stopped" in calls[0]


# ------------------------------------------------------------------ the heartbeat and the interlock
def test_the_heartbeat_file_says_who_what_and_when_next(tmp_path):
    clock = Clock()
    hb = Heartbeat(tmp_path / "x" / "hb.json", clock=clock)
    assert hb.beat("slew", 300.0)
    info = HeartbeatInfo.parse(read_json(hb.path))
    assert (info.state, info.activity, info.deadline - info.time, info.pid) == ("running", "slew", 300.0, hb.pid)
    n = hb.beats
    hb.beat("slew", 300.0)                                  # nothing new: not written again
    clock.t += 0.5
    hb.beat("slew", 300.0)
    assert hb.beats == n
    clock.t += 5.0
    hb.beat("slew", 300.0)
    assert hb.beats == n + 1
    with Heartbeat(tmp_path / "y.json", clock=clock) as hb2:
        assert HeartbeatInfo.parse(read_json(hb2.path)).activity == "started"
    info = HeartbeatInfo.parse(read_json(hb2.path))
    assert info.state == "ended" and info.deadline is None
    for bad in ({}, {"version": 1}, {"version": 1, "pid": 1, "session": "s", "state": "running", "time": 1.0},
                {"version": 1, "pid": 1, "session": "s", "state": "lost", "time": 1.0, "deadline": 2.0}):
        assert HeartbeatInfo.parse(bad) is None


def test_writing_a_heartbeat_never_raises(tmp_path):
    (tmp_path / "a_file").write_text("x")
    hb = Heartbeat(tmp_path / "a_file" / "hb.json")          # cannot be written: its folder is a file
    assert hb.beat("exposure") is False and hb.write_failures == 1
    hb.beat("exposure", float("nan"))
    assert hb.end() is False


def test_an_unreadable_heartbeat_keeps_the_last_good_one(tmp_path):
    clock, m, hb, wd = setup(tmp_path)
    hb.beat("exposure", 60.0)
    wd.check()
    hb.path.write_text('{"version": 1, "pid": ')            # half a file
    assert wd.check()["state"] == "watching"
    clock.t += 80.0
    assert wd.check()["state"] == "tripped"                 # the old promise ran out


def test_the_program_may_not_move_the_mount_unless_a_watchdog_reports_in(tmp_path):
    clock, m, hb, wd = setup(tmp_path)
    assert "no watchdog is running" in hb.watchdog_problem() and "run_watchdog.py" in hb.watchdog_problem()
    wd.check()
    assert hb.watchdog_problem() is None
    clock.t += 31.0
    assert "has not reported for 31 s" in hb.watchdog_problem()
    other = Watchdog(m, WatchdogConfig(str(tmp_path / "other.json"), status_path=str(hb.status_path)),
                     clock=clock, log=None)
    other.check()
    assert "watches" in hb.watchdog_problem()
    assert Heartbeat(tmp_path / "free.json").watchdog_problem() is None      # not required: no check


def test_the_watchdog_loop_stops_cleanly_and_says_so(tmp_path):
    clock, m, hb, wd = setup(tmp_path, mount=FakeMount(parked=True), poll_s=0.0)
    hb.end()
    wd.run(exit_when_ended=True)
    assert wd.polls == 1
    assert read_json(wd.cfg.status_file)["state"] == "stopped"
    assert "no watchdog" not in (hb.watchdog_problem() or "") and "stopped" in hb.watchdog_problem()
    events = [json.loads(x)["event"] for x in wd.cfg.log_file.read_text().splitlines()]
    assert events[0] == "start" and events[-1] == "stop"


# ------------------------------------------------------------------ with the simulated telescope and the gate
class SimMount:
    """The watchdog's view of the simulated telescope (what the mount itself would report)."""

    def __init__(self, sim):
        self.sim = sim

    def read(self):
        st, s, jd = self.sim.get_status(), self.sim.get_safety_state(), self.sim.now_jd()
        return MountReading(st.parked, False, st.tracking_on, astro.hour_angle_deg(st.ra_deg, st.dec_deg, jd, SITE),
                            st.dec_deg, astro.altitude_deg(st.ra_deg, st.dec_deg, jd, SITE), st.pointing_state,
                            s.weather_ok and s.roof_open, astro.sun_altitude_deg(jd, SITE))

    def park_now(self, timeout_s):
        r = self.sim.park()
        return r.ok, r.message


def sim_clock(sim):
    return lambda: (sim.now_jd() - 2440587.5) * 86400.0


def ra_at_hour_angle(ha_deg, jd, dec=20.0):
    ra = (astro.gmst_deg(jd) + SITE.lon_deg - ha_deg) % 360.0
    for _ in range(3):
        ra = (ra + astro.hour_angle_deg(ra, dec, jd, SITE) - ha_deg) % 360.0
    return ra


def request(ha_deg, start_jd=JD0 + 60 / 86400.0, n=5, rid="R1"):
    return ObservationRequest(rid, "T", ra_at_hour_angle(ha_deg, start_jd), 20.0, start_jd, 0.0, 0.0,
                              tuple(Exposure(30.0, "r") for _ in range(n)), 30.0, "test")


def sim_setup(tmp_path, max_age_s=1e9, between_s=900.0, **gate):
    sim = SimulatedTelescope(SimConfig(site=SITE, seed=1))
    clock = sim_clock(sim)
    hb = Heartbeat(tmp_path / "heartbeat.json", clock=clock, between_requests_s=between_s, require_watchdog=True,
                   watchdog_max_age_s=max_age_s)
    wd = Watchdog(SimMount(sim), WatchdogConfig(str(hb.path), poll_s=60.0), clock=clock, log=None)
    safe = SafeTelescope(sim, replace(CFG, **gate), heartbeat=hb)
    return sim, hb, wd, safe


def run(safe, req):
    assert safe.submit(req).status == "dry_run_ok", safe.submit(req).reason
    return safe.submit(req, dry_run=False)


def let_time_pass(sim, wd, minutes):
    """The program is frozen; the sky turns; the watchdog checks every minute. Minutes until it parked."""
    for k in range(1, minutes + 1):
        sim.wait_until(sim.now_jd() + 60.0 / 86400.0)
        wd.check()
        if sim.s.parked:
            return k
    return None


def test_a_frozen_program_leaves_a_german_mount_tracking_into_its_pier_unless_the_watchdog_parks_it(tmp_path):
    sim, hb, wd, safe = sim_setup(tmp_path, min_safe_tracking_s=600.0)
    wd.check()
    rep = run(safe, request(-10.0))                          # 38 min before the meridian limit: left tracking
    assert rep.status == "completed" and not sim.s.parked
    minutes = let_time_pass(sim, wd, 120)                     # the program froze right after the request
    assert minutes == 16                                      # its promise (15 min) plus the grace, next poll
    assert "not checked in" in wd.tripped["reason"] and sim.collisions == 0
    assert safe.submit(request(-30.0, start_jd=sim.now_jd(), rid="R2")).status == "rejected"
    # the same without a watchdog: the pier
    sim2 = SimulatedTelescope(SimConfig(site=SITE, seed=1))
    run(SafeTelescope(sim2, replace(CFG, min_safe_tracking_s=600.0)), request(-10.0))
    sim2.wait_until(sim2.now_jd() + 2.0 / 24)
    assert sim2.collisions == 1


def test_the_watchdog_catches_a_mount_past_the_meridian_even_while_the_program_checks_in(tmp_path):
    """A program bug: it keeps saying it is fine while the mount it left tracking reaches the meridian."""
    sim, hb, wd, safe = sim_setup(tmp_path, min_safe_tracking_s=600.0)
    wd.check()
    assert run(safe, request(-10.0)).status == "completed" and not sim.s.parked
    t_end = sim.now_jd()
    for _ in range(80):
        hb.beat("thinking", 900.0)                             # ... but never parks or waits through the gate
        sim.wait_until(sim.now_jd() + 60.0 / 86400.0)
        wd.check()
        if sim.s.parked:
            break
    assert "heading for the pier" in wd.tripped["reason"] and sim.collisions == 0
    ha_end = astro.hour_angle_deg(sim.s.ra, sim.s.dec, sim.now_jd(), SITE)
    assert 0.0 < ha_end < 1.0 and 35 < (sim.now_jd() - t_end) * 1440 < 45


def test_the_gate_refuses_to_move_the_mount_without_a_watchdog(tmp_path):
    sim, hb, wd, safe = sim_setup(tmp_path)
    rep = safe.submit(request(-30.0))
    assert rep.status == "rejected" and "watchdog_not_ready" in {v.code for v in rep.violations}
    assert sim.s.op_count == 0
    wd.check()
    assert run(safe, request(-30.0, rid="R2")).status == "completed"


def test_the_gate_stops_a_sequence_when_the_watchdog_goes_away(tmp_path):
    sim, hb, wd, safe = sim_setup(tmp_path)
    wd.check()
    exposures = lambda: sum(1 for e in sim.s.log if e["what"] == "expose")
    real = hb.watchdog_problem
    hb.watchdog_problem = lambda: "the watchdog has not reported for 40 s" if exposures() >= 2 else real()
    rep = run(safe, request(-30.0))
    assert rep.status == "aborted" and "before exposure 3" in rep.reason and "watchdog" in rep.reason
    assert len(rep.exposures) == 2 and sim.s.parked


def test_the_gate_tells_the_watchdog_what_it_does_and_when_it_will_be_back(tmp_path):
    sim, hb, wd, safe = sim_setup(tmp_path)
    seen = []
    write = hb._write
    hb._write = lambda state, activity, now, deadline: (seen.append((activity, deadline - now)),
                                                         write(state, activity, now, deadline))[1]
    wd.check()
    run(safe, request(-30.0))
    labels = [a for a, _ in seen]
    assert any(a.startswith("slew to") for a in labels) and any(a.startswith("exposure 5") for a in labels)
    assert labels[-1].startswith("between requests (last: R1, executed)") and seen[-1][1] == 900.0
    assert all(within == 60.0 for a, within in seen if a.startswith("exposure"))
    safe.idle_until(sim.now_jd() + 0.5 / 24)
    waits = [(a, w) for a, w in seen if a.startswith("waiting")]
    assert waits and waits[-1][1] == pytest.approx(1800.0 + 60.0, abs=1.0)


def test_a_whole_simulated_night_with_the_watchdog_checking_at_every_heartbeat_raises_no_false_alarm(tmp_path):
    from asteroid_tracker_agent.interfaces.solving_telescope import PlateSolvingTelescope
    from asteroid_tracker_agent.observing.night import NightConfig, run_night
    from tests.test_night import FIELDS, atlas

    sky = atlas()
    sim = SimulatedTelescope(SimConfig(site=SITE, scene=sky, image_dir=str(tmp_path / "pictures"),
                                       pointing_sigma_arcsec=40.0, seed=4))
    clock = sim_clock(sim)
    hb = Heartbeat(tmp_path / "heartbeat.json", clock=clock, require_watchdog=True, watchdog_max_age_s=1e9)
    wd = Watchdog(SimMount(sim), WatchdogConfig(str(hb.path)), clock=clock, log=None)
    write = hb._write

    def check_then_write(*a):                     # the watchdog looks before every heartbeat: a late one shows
        wd.check()
        return write(*a)

    hb._write = check_then_write
    wd.check()
    safe = SafeTelescope(PlateSolvingTelescope(sim, sky.catalog_for), CFG, heartbeat=hb)
    res = run_night(safe, FIELDS, sky.catalog_for, tmp_path / "night", NightConfig())
    assert res.ended == "all visits done" and [v.status for v in res.visits] == ["completed"] * 4
    assert wd.tripped is None and wd.polls > 20 and sim.collisions == 0


def test_a_night_stops_when_there_is_no_watchdog(tmp_path):
    from asteroid_tracker_agent.observing.night import NightConfig, run_night
    from tests.test_night import FIELDS, atlas

    sky = atlas()
    sim = SimulatedTelescope(SimConfig(site=SITE, scene=sky, seed=4))
    hb = Heartbeat(tmp_path / "heartbeat.json", clock=sim_clock(sim), require_watchdog=True)
    safe = SafeTelescope(sim, CFG, heartbeat=hb)
    res = run_night(safe, FIELDS, sky.catalog_for, tmp_path / "night", NightConfig())
    assert res.ended.startswith("stopped: no watchdog is running") and len(res.visits) == 1
    assert sim.s.op_count == 0 and sim.s.parked


# ------------------------------------------------------------------ real processes
CHILD = """
import sys, time
from asteroid_tracker_agent.guardrails.watchdog import Heartbeat
hb = Heartbeat(sys.argv[1])
within = float(sys.argv[2])
hb.beat("exposure 3 (30 s, r)", within)
while sys.argv[3] == "beat":
    time.sleep(0.1)
    hb.beat("exposure 3 (30 s, r)", within)
time.sleep(60)
"""


def child(hb_path, within=60.0, mode="beat"):
    p = subprocess.Popen([sys.executable, "-c", CHILD, str(hb_path), str(within), mode])
    wait_for(lambda: hb_path.exists(), 30)
    return p


def wait_for(cond, timeout_s=20.0):
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        v = cond()
        if v:
            return v
        time.sleep(0.05)
    raise AssertionError("timed out")


def test_process_alive_tells_a_running_process_from_a_finished_one():
    assert process_alive(__import__("os").getpid()) is True
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    assert process_alive(p.pid) is False
    assert process_alive(0) is False and process_alive(-5) is False


def test_a_killed_program_and_a_hung_program_are_noticed_across_processes(tmp_path):
    hb_path = tmp_path / "heartbeat.json"
    p = child(hb_path)
    m = FakeMount()
    wd = Watchdog(m, WatchdogConfig(str(hb_path), grace_s=0.5), log=None)
    assert wd.check()["state"] == "watching"
    p.kill()
    p.wait()
    wait_for(lambda: wd.check()["state"] == "tripped", 10)
    assert "has stopped without parking" in wd.tripped["reason"] and m.parks == 1

    hb2 = tmp_path / "hung.json"
    p = child(hb2, within=0.5, mode="hang")                    # one beat, then silence while still running
    try:
        m2 = FakeMount()
        wd2 = Watchdog(m2, WatchdogConfig(str(hb2), grace_s=0.5), log=None)
        t0 = time.monotonic()
        wait_for(lambda: wd2.check()["state"] == "tripped", 10)
        assert "has not checked in" in wd2.tripped["reason"] and time.monotonic() - t0 < 3.0
        assert process_alive(p.pid) is True
    finally:
        p.kill()
        p.wait()


class FakeAlpaca:
    """A tiny Alpaca mount over real HTTP on 127.0.0.1 (a free port)."""

    def __init__(self, **values):
        self.values = {"connected": True, "atpark": False, "slewing": False, "tracking": True,
                       "rightascension": 4.0, "declination": 20.0, "siderealtime": 2.0, "altitude": 50.0,
                       "sideofpier": 1, "alignmentmode": 2, "equatorialsystem": 1, "sitelatitude": 33.0,
                       "sitelongitude": -116.0, "canpark": True, "cansettracking": True, **values}
        self.puts, fake = [], self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _reply(self, value=None, err=0, msg=""):
                body = json.dumps({"Value": value, "ErrorNumber": err, "ErrorMessage": msg,
                                   "ClientTransactionID": 0, "ServerTransactionID": 0}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                prop = self.path.split("?")[0].rstrip("/").split("/")[-1]
                if prop in fake.values:
                    self._reply(fake.values[prop])
                else:
                    self._reply(None, 1024, "not implemented")

            def do_PUT(self):
                prop = self.path.split("?")[0].rstrip("/").split("/")[-1]
                data = parse_qs(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode())
                fake.puts.append(prop)
                if prop == "park":
                    fake.values.update(atpark=True, tracking=False, slewing=False)
                elif prop == "tracking":
                    fake.values["tracking"] = data["Tracking"][0].lower() == "true"
                self._reply()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def test_the_watchdog_program_parks_the_mount_when_the_observing_program_is_killed(tmp_path):
    fake = FakeAlpaca()                                       # tracking 2 h east of the meridian, looking east
    hb_path, status = tmp_path / "heartbeat.json", tmp_path / "watchdog_status.json"
    p = child(hb_path)
    wd = subprocess.Popen([sys.executable, str(ROOT / "scripts" / "run_watchdog.py"), "--url", fake.url,
                           "--heartbeat", str(hb_path), "--poll", "0.2", "--max-sun-alt", "90"],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        wait_for(lambda: (read_json(status) or {}).get("state") == "watching", 30)
        assert Heartbeat(hb_path, require_watchdog=True).watchdog_problem() is None
        assert "park" not in fake.puts
        t0 = time.monotonic()
        p.kill()
        p.wait()
        wait_for(lambda: "park" in fake.puts, 10)
        st = wait_for(lambda: (s := read_json(status)) and s["state"] == "tripped" and s["tripped"]["park_ok"] and s, 10)
        assert time.monotonic() - t0 < 5.0
        assert "has stopped without parking the mount" in st["tripped"]["reason"]
        assert fake.puts.index("tracking") < fake.puts.index("park") and fake.values["atpark"]
        assert "connected" not in fake.puts                   # never disconnects (nor needed to connect)
        assert "parked the mount" in Heartbeat(hb_path, require_watchdog=True).watchdog_problem()
    finally:
        p.kill()
        wd.terminate()
        out = wd.communicate(timeout=20)[0]
        fake.close()
    assert "PARKING THE MOUNT" in out and "park confirmed" in out


def test_the_watchdog_connection_reads_the_mount_and_parks_a_mount_past_the_meridian(tmp_path):
    fake = FakeAlpaca(rightascension=1.99, siderealtime=2.0)     # 0.6 min past the meridian, looking east
    try:
        m = AlpacaWatchdogMount(fake.url)
        r = m.read()
        assert r.pointing_state == "east" and r.ha_deg == pytest.approx(0.15) and r.alt_deg == 50.0
        assert m.mount_type == "german" and r.sun_alt_deg is not None and r.safe is None
        clock = Clock()
        hb = Heartbeat(tmp_path / "hb.json", clock=clock)
        hb.beat("between requests", 900.0)
        wd = Watchdog(m, WatchdogConfig(str(hb.path), max_sun_alt_deg=90.0), clock=clock, alive=lambda p: True,
                      log=None)
        wd.check()
        st = wd.check()
        assert st["state"] == "tripped" and "heading for the pier" in st["tripped"]["reason"]
        assert fake.values["atpark"] and "connected" not in fake.puts
        fake.values["sideofpier"] = 0                             # the other way round: looking west, fine
        assert m.read().parked
    finally:
        fake.close()
    assert AlpacaWatchdogMount("http://127.0.0.1:9", timeout_s=0.5).read() is None   # nothing listening
