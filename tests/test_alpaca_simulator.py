"""AlpacaTelescope and SafeTelescope against the ASCOM Alpaca Simulators (OmniSim) on localhost:32323.

Opt in with `pytest --run-sim` (or ASTEROID_SIM_TESTS=1) after starting the simulators (see README). The
simulated mount is moved to a site where it is night at the time of the test, so the guardrails allow
observing; its original site is put back afterwards and the mount is left parked.
"""
import math
import time
import warnings

import pytest

from asteroid_tracker_agent.interfaces import omnisim
from asteroid_tracker_agent.interfaces.alpaca_telescope import AlpacaTelescope, _tt, icrs_to_mount
from asteroid_tracker_agent.utils import astro
from asteroid_tracker_agent.utils.geometry import angular_sep_arcsec

pytestmark = pytest.mark.simulator
URL = omnisim.DEFAULT_URL


def high_target(site: astro.Site, jd: float) -> tuple[float, float]:
    t = omnisim.find_target(site, jd)
    if t is None:
        pytest.skip("no position high enough and far enough from the Moon right now")
    return t


@pytest.fixture(scope="module")
def site():
    if not omnisim.is_running(URL):
        pytest.skip("the ASCOM Alpaca Simulators are not running on localhost:32323")
    original = omnisim.mount_site(URL)
    s = omnisim.night_site(2440587.5 + time.time() / 86400.0)
    if s is None:
        pytest.skip("no dark site with high sky far from the Moon found")
    omnisim.set_mount_site(s, URL)
    yield s
    omnisim.set_mount_site(original, URL)


def make(site, **kw):
    tel = AlpacaTelescope(URL, site=site, poll_s=0.2, filterwheel_no=0, safetymonitor_no=0,
                          filter_map={"r": "Red", "g": "Green", "clear": "Clear"}, **kw)
    res = tel.connect()
    assert res.ok, res.message
    return tel


def test_connect_checks_the_site_frame_and_capabilities(site):
    tel = make(site)
    assert tel.frame == 1 and tel.capabilities["non_sidereal_rates"] and tel.capabilities["filters"] == ("r", "g", "clear")
    wrong = AlpacaTelescope(URL, site=astro.PALOMAR, poll_s=0.2)
    res = wrong.connect()
    assert not res.ok and "km from the configured site" in res.message and not wrong.slew(10.0, 10.0).ok


def test_the_old_frame_bug_is_caught_by_the_altitude_azimuth_check(site):
    """Re-create review item H3 on the simulator: treat the JNow mount as if it took J2000. The slew lands
    about 20 arcmin off, and the readback in the same (wrong) frame would not notice; the independent
    altitude/azimuth check does."""
    tel = make(site)
    assert tel.unpark().ok
    tel.frame = 2                                             # the old code's assumption
    ra, dec = high_target(site, tel.now_jd())
    res = tel.slew(ra, dec)
    assert not res.ok and "wrong site, clock or coordinate frame" in res.message, res.message
    assert 15.0 < res.data["altaz_error_arcmin"] < 30.0


def test_slews_land_where_an_independent_altitude_azimuth_calculation_says(site):
    """The mount works in JNow; we send ICRS. Its own Altitude/Azimuth must match ours for the ICRS position
    (a missing frame conversion would show as about 20 arcmin)."""
    import erfa

    tel = make(site)
    assert tel.unpark().ok
    ra, dec = high_target(site, tel.now_jd())
    res = tel.slew(ra, dec)
    assert res.ok, res.message
    st = tel.get_status()
    assert float(angular_sep_arcsec(st.ra_deg, st.dec_deg, ra, dec)) < 5.0, res.data
    jd = tel.now_jd()
    alt_m, az_m = tel._value("altitude", kind=float), tel._value("azimuth", kind=float)
    ra_app, dec_app = icrs_to_mount(ra, dec, jd, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", erfa.ErfaWarning)
        t1, t2 = _tt(jd)
        ha = erfa.gst06a(jd, 0.0, t1, t2) + math.radians(site.lon_deg) - math.radians(ra_app)
        az, alt = (math.degrees(v) for v in erfa.hd2ae(ha, math.radians(dec_app), math.radians(site.lat_deg)))
    assert abs(alt_m - alt) * 3600 < 30.0
    assert abs(((az_m - az + 180) % 360 - 180) * math.cos(math.radians(alt))) * 3600 < 30.0


def test_the_simulator_is_a_german_mount_and_reports_which_way_it_looks(site):
    """AlignmentMode gives the mount type; SideOfPier, read after slews east and west of the meridian, must
    give the pointing state the safety layer expects from the hour angle (else every request would abort)."""
    tel = make(site)
    assert tel.capabilities.get("mount_type") == "german"
    assert tel.unpark().ok
    seen = {}
    for ha in (-20.0, 20.0):                                  # 80 minutes east and west of the meridian
        jd = tel.now_jd() + 20.0 / 86400.0
        ra = (astro.gmst_deg(jd) + site.lon_deg - ha) % 360.0
        for _ in range(3):
            ra = (ra + astro.hour_angle_deg(ra, site.lat_deg, jd, site) - ha) % 360.0
        res = tel.slew(ra, site.lat_deg)
        assert res.ok, res.message
        seen[ha] = tel.get_status().pointing_state
    assert tel.park().ok
    assert seen == {-20.0: "east", 20.0: "west"}, (seen, site)


def test_rate_offsets_read_back_in_sky_units(site):
    tel = make(site)
    assert tel.unpark().ok and tel.set_tracking_rates(0.05, -0.02).ok
    st = tel.get_status()
    assert st.tracking_on and (st.tracking_ra_rate_arcsec_s, st.tracking_dec_rate_arcsec_s) == pytest.approx((0.05, -0.02), abs=1e-6)
    assert tel.set_tracking_rates(0.0, 0.0).ok


def test_async_park_is_confirmed_and_aborting_a_parked_mount_is_safe(site):
    tel = make(site)
    assert tel.unpark().ok
    res = tel.park()
    assert res.ok and "confirmed by AtPark" in res.message and tel.get_status().parked
    a = tel.abort()
    assert a.ok and "nothing to abort" in a.message
    assert "parked" in tel.slew(10.0, 10.0).message
    ok, msg, _ = tel._put("abortslew")                       # what the old code did: the driver refuses it
    assert not ok and msg.startswith("driver error 1032 (parked)")
    assert tel.unpark().ok


def test_driver_errors_are_labelled_and_never_called_timeouts(site):
    tel = make(site)
    ok, msg, _ = tel._put("slewtocoordinatesasync", RightAscension="1.0", Declination="200")
    assert not ok and msg.startswith("driver error 1025 (invalid value)")
    ok, msg, _ = tel._put("startexposure", tel.c, Duration="-5", Light="true")
    assert not ok and msg.startswith("driver error 1025")
    tel._put("connected", tel.c, Connected="false")
    ok, msg, _ = tel._get("camerastate", tel.c)
    assert not ok and msg.startswith("driver error 1031 (not connected)")
    assert make(site).ready                                   # connect again


def test_a_picture_is_taken_timed_by_the_camera_downloaded_and_saved(site, tmp_path):
    from astropy.io import fits

    tel = make(site, image_dir=tmp_path, pixel_scale_arcsec=1.5)
    assert tel.unpark().ok
    before = tel.now_jd()
    res = tel.expose(1.0, "g")
    assert res.ok and res.image_path, res.message
    assert abs(res.jd_start - before) * 86400 < 3.0 and res.duration_s == pytest.approx(1.0, abs=0.05)
    data, h = fits.getdata(res.image_path), fits.getheader(res.image_path)
    assert data.shape == (600, 800) and h["FILTER"] == "g" and h["TIMESRC"].startswith("camera")
    assert tel._value("position", tel.fw) == 1                # Green


def test_safe_telescope_runs_a_request_on_the_simulator_and_parks_at_the_end(site, tmp_path):
    """The whole guarded path on simulated hardware: validate, dry run, wait for the start, unpark, slew,
    check the pointing, set and read back rates, check safety and sky before each exposure, expose, return to
    sidereal, then park at the end of the session (confirmed by AtPark)."""
    from asteroid_tracker_agent.guardrails.safe_telescope import SafeTelescope
    from asteroid_tracker_agent.guardrails.validators import GuardrailConfig
    from asteroid_tracker_agent.interfaces.telescope import Exposure, ObservationRequest

    tel = make(site, image_dir=tmp_path, pixel_scale_arcsec=1.5)
    cfg = GuardrailConfig(site=tel.site, allowed_filters=tel.capabilities["filters"], monitor_poll_s=0.5,
                          max_consecutive_solve_failures=3)     # pictures are not plate-solved yet
    events = []
    safe = SafeTelescope(tel, cfg, audit=events.append)
    jd = tel.now_jd()
    ra, dec = high_target(site, jd)
    req = ObservationRequest("sim-1", "test target", ra, dec, jd + 20.0 / 86400.0, 0.01, 0.005,
                             (Exposure(1.0, "r"), Exposure(1.0, "r")), position_uncertainty_arcsec=30.0)
    dry = safe.submit(req, dry_run=True)
    assert dry.status == "dry_run_ok", dry.reason
    rep = safe.submit(req, dry_run=False)
    assert rep.status == "completed", (rep.reason, rep.steps)
    assert len(rep.exposures) == 2 and all(e.ok and e.image_path for e in rep.exposures)
    assert any("wait" in s for s in rep.steps) and any("sidereal" in s for s in rep.steps)
    st = tel.get_status()
    assert (st.tracking_ra_rate_arcsec_s, st.tracking_dec_rate_arcsec_s) == pytest.approx((0.0, 0.0), abs=1e-6)
    end = safe.end_session()
    assert end.park_confirmed and end.park_verified


def test_the_closed_loop_runs_on_the_simulator_and_finds_the_planted_asteroids(site, tmp_path):
    """Request -> safety gate -> simulated mount and camera -> pictures (drawn where the mount points, with a
    known pointing error) -> plate solve -> moving objects -> reports. The camera reports whole seconds only,
    so fast movers show an along-track error worth up to about a second of their motion, and nothing across."""
    from asteroid_tracker_agent.guardrails.safe_telescope import SafeTelescope
    from asteroid_tracker_agent.guardrails.validators import GuardrailConfig
    from asteroid_tracker_agent.imaging.scene import CameraModel, SkyScene, timing_offset_s
    from asteroid_tracker_agent.imaging.synth import Mover
    from asteroid_tracker_agent.interfaces.solving_telescope import PlateSolvingTelescope
    from asteroid_tracker_agent.interfaces.telescope import Exposure, ObservationRequest
    from asteroid_tracker_agent.observing.loop import observe_and_measure
    from asteroid_tracker_agent.utils.geometry import offset_to_sky

    jd0 = 2440587.5 + time.time() / 86400.0
    ra, dec = high_target(site, jd0)
    movers = (Mover("A", *offset_to_sky(ra, dec, 70.0, 40.0), jd0, 0.12, 0.03, 18.0),
              Mover("B", *offset_to_sky(ra, dec, -110.0, -60.0), jd0, 0.45, -0.36, 17.6),
              Mover("C", *offset_to_sky(ra, dec, 30.0, -150.0), jd0, -0.90, 0.75, 17.2))
    camera = CameraModel()
    scene = SkyScene.around(ra, dec, movers, camera, seed=5)
    offset = (30.0, -25.0)                                   # the simulated mount is perfect; give it an error

    def sky(jd_start, exptime_s, pointing_at):
        return scene.render(jd_start, exptime_s, lambda jd: offset_to_sky(*pointing_at(jd), *offset))

    tel = make(site, image_dir=tmp_path / "pictures", pixel_scale_arcsec=camera.scale_arcsec, image_source=sky)
    solving = PlateSolvingTelescope(tel, lambda *_: scene.catalog)
    safe = SafeTelescope(solving, GuardrailConfig(site=site, allowed_filters=tel.capabilities["filters"],
                                                  monitor_poll_s=0.5))
    req = ObservationRequest("sim-loop", "test field", ra, dec, tel.now_jd() + 10 / 86400.0, 0.0, 0.0,
                             tuple(Exposure(8.0, "r") for _ in range(4)), position_uncertainty_arcsec=60.0)
    res = observe_and_measure(safe, req, lambda *_: scene.catalog, tmp_path / "results")
    assert res.report.status == "completed", (res.report.reason, res.report.steps)
    assert len(res.pictures) == 4 and all(e.solved for e in res.report.exposures)
    assert all(abs(e.pointing_error_arcsec - math.hypot(*offset)) < 1.5 for e in res.report.exposures)
    r = scene.residuals(res.sequence.tracklets)
    assert set(r.name) == {"A", "B", "C"} and res.outputs["ades_problems"] == []
    assert r.cross_arcsec.abs().max() < 0.5, r
    assert -0.3 < timing_offset_s(r) < 1.3, r
    assert safe.end_session().park_verified


@pytest.mark.parametrize("sign", [1, -1])
def test_plate_solved_pictures_confirm_the_ra_rate_sign_or_catch_a_wrong_one(site, tmp_path, sign):
    """A target moving 0.5"/s east. With the ASCOM sign (+1) the simulated mount follows it and the picture
    centres confirm it; told to use the opposite sign (-1, like a driver with the other convention), the mount
    moves west, its readback still matches what it was given, and only the pictures show it."""
    from asteroid_tracker_agent.guardrails.safe_telescope import SafeTelescope
    from asteroid_tracker_agent.guardrails.validators import GuardrailConfig
    from asteroid_tracker_agent.imaging.scene import CameraModel, SkyScene
    from asteroid_tracker_agent.interfaces.solving_telescope import PlateSolvingTelescope
    from asteroid_tracker_agent.interfaces.telescope import Exposure, ObservationRequest

    jd0 = 2440587.5 + time.time() / 86400.0
    ra, dec = high_target(site, jd0)
    camera = CameraModel()
    scene = SkyScene.around(ra, dec, (), camera, seed=6)
    tel = make(site, image_dir=tmp_path, pixel_scale_arcsec=camera.scale_arcsec, ra_rate_sign=sign,
               image_source=lambda t0, exp_s, pointing_at: scene.render(t0, exp_s, pointing_at))
    safe = SafeTelescope(PlateSolvingTelescope(tel, lambda *_: scene.catalog),
                         GuardrailConfig(site=site, allowed_filters=tel.capabilities["filters"], monitor_poll_s=0.5))
    req = ObservationRequest("sim-rate", "moving target", ra, dec, tel.now_jd() + 10 / 86400.0, 0.5, 0.0,
                             tuple(Exposure(4.0, "r") for _ in range(6)), position_uncertainty_arcsec=60.0)
    assert safe.submit(req).status == "dry_run_ok"
    rep = safe.submit(req, dry_run=False)
    assert any(s.startswith("set tracking rates: ok") for s in rep.steps)                 # the readback matched
    assert all(e.solved for e in rep.exposures)
    if sign == 1:
        assert rep.status == "completed", (rep.reason, rep.steps)
        assert any(s.startswith("tracking confirmed from 6 plate-solved pictures") for s in rep.steps), rep.steps
        assert safe.end_session().park_verified
    else:
        assert rep.status == "aborted" and "RA rate had the opposite sign" in rep.reason, (rep.reason, rep.steps)
        assert len(rep.exposures) < 6 and rep.park_verified


def test_the_watchdog_parks_the_simulated_mount_when_the_observing_program_is_killed(site, tmp_path):
    """Separate processes, as on a real night: the watchdog (scripts/run_watchdog.py) and an observing program
    that is killed in the middle of a sequence. Without a watchdog the program refuses to move the mount."""
    import json
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "demo_watchdog.py"
    res = subprocess.run([sys.executable, str(script), "--url", URL, "--cases", "refuse", "crash",
                          "--out-dir", str(tmp_path)], check=False, capture_output=True, text=True,
                         timeout=600)
    summary = json.loads(next(tmp_path.glob("*/summary.json")).read_text())
    assert res.returncode == 0, (res.stdout[-3000:], res.stderr[-3000:])
    assert summary["refuse"]["status"] == "rejected" and "no watchdog is running" in summary["refuse"]["reason"]
    assert summary["refuse"]["mount_still_parked"]
    crash = summary["crash"]
    assert crash["mount_tracking_when_killed"] and crash["parked"] and crash["park_confirmed"]
    assert "has stopped without parking the mount" in crash["watchdog_reason"]
    assert crash["seconds_to_park"] < 20.0 and summary["mount_parked_at_the_end"]
