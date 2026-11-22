"""The closed loop offline: simulated telescope (virtual clock) + sky renderer + plate solving + safety gate +
imaging chain. The same loop on the ASCOM simulators is in test_alpaca_simulator.py (--run-sim)."""
import pytest

from asteroid_tracker_agent.guardrails.safe_telescope import SafeTelescope
from asteroid_tracker_agent.guardrails.validators import GuardrailConfig
from asteroid_tracker_agent.imaging import detect
from asteroid_tracker_agent.imaging.scene import CameraModel, SkyScene, timing_offset_s
from asteroid_tracker_agent.imaging.synth import Mover
from asteroid_tracker_agent.interfaces.sim_telescope import Fault, SimConfig, SimulatedTelescope
from asteroid_tracker_agent.interfaces.solving_telescope import PlateSolvingTelescope
from asteroid_tracker_agent.interfaces.telescope import Exposure, ObservationRequest
from asteroid_tracker_agent.observing.loop import observe_and_measure
from asteroid_tracker_agent.utils import astro
from asteroid_tracker_agent.utils.geometry import angular_sep_arcsec, offset_to_sky

SITE, JD0 = astro.PALOMAR, SimConfig().start_jd
RA = (astro.gmst_deg(JD0) + SITE.lon_deg + 10.0) % 360.0
DEC = 30.0
MOVERS = (Mover("A", *offset_to_sky(RA, DEC, 70.0, 40.0), JD0, 0.04, 0.01, 18.3),
          Mover("B", *offset_to_sky(RA, DEC, -110.0, -60.0), JD0, 0.15, -0.12, 18.0),
          Mover("C", *offset_to_sky(RA, DEC, 30.0, -150.0), JD0, -0.30, 0.25, 17.6))


@pytest.fixture(scope="module")
def scene():
    return SkyScene.around(RA, DEC, MOVERS, CameraModel(), seed=3)


def run(scene, tmp_path, faults=(), catalog_for=None, n=5, pointing_sigma=40.0):
    sim = SimulatedTelescope(SimConfig(site=SITE, scene=scene, image_dir=str(tmp_path / "pictures"),
                                       pointing_sigma_arcsec=pointing_sigma, seed=2, faults=faults))
    catalog_for = catalog_for or (lambda *_: scene.catalog)
    tel = PlateSolvingTelescope(sim, catalog_for)
    safe = SafeTelescope(tel, GuardrailConfig(site=SITE))
    req = ObservationRequest("loop-1", "test field", RA, DEC, sim.now_jd() + 20 / 86400, 0.0, 0.0,
                             tuple(Exposure(30.0, "r") for _ in range(n)), position_uncertainty_arcsec=60.0)
    res = observe_and_measure(safe, req, catalog_for, tmp_path / "results")
    return res, sim, safe


# ------------------------------------------------------------------ the sky renderer
def test_stars_are_round_when_tracked_and_trailed_when_the_mount_drifts(scene):
    still = scene.render(JD0, 30.0, lambda jd: (RA, DEC))
    drift = scene.render(JD0, 30.0, lambda jd: offset_to_sky(RA, DEC, 0.5 * (jd - JD0) * 86400.0, 0.0))  # 15" trail
    fwhm_px = scene.camera.fwhm_arcsec / scene.camera.scale_arcsec
    e_still = detect.detect(still, fwhm_px).query("snr > 30 and not sharp").elongation.median()
    e_drift = detect.detect(drift, fwhm_px).query("snr > 30 and not sharp").elongation.median()
    assert e_still < 1.3 and e_drift > 2.5


def test_cloudy_pictures_have_no_stars(scene):
    img = scene.render(JD0, 30.0, lambda jd: (RA, DEC), cloudy=True)
    fwhm_px = scene.camera.fwhm_arcsec / scene.camera.scale_arcsec
    assert len(detect.detect(img, fwhm_px).query("not sharp")) < 3


# ------------------------------------------------------------------ the loop
def test_the_loop_finds_every_planted_asteroid_and_writes_valid_reports(scene, tmp_path):
    res, sim, safe = run(scene, tmp_path)
    assert res.report.status == "completed" and len(res.pictures) == 5 and not res.dropped
    assert res.movers == 3 and res.outputs["ades_problems"] == []
    r = scene.residuals(res.sequence.tracklets)
    assert set(r.name) == {"A", "B", "C"} and r.groupby("name").size().min() >= 4
    assert r.error_arcsec.max() < 0.5, r
    assert abs(timing_offset_s(r)) < 0.3                # the virtual clock is exact: no timing bias
    assert (tmp_path / "results" / "measurements.csv").exists() and (tmp_path / "results" / "report.psv").exists()
    assert safe.end_session().park_verified


def test_plate_solving_measures_the_real_pointing_error(scene, tmp_path):
    res, sim, _ = run(scene, tmp_path, n=3)
    # sidereal tracking, never parked: the mount still points where the slew really left it
    true_err = float(angular_sep_arcsec(sim.s.cmd_ra, sim.s.cmd_dec, sim.s.ra, sim.s.dec))
    measured = [e.pointing_error_arcsec for e in res.report.exposures]
    assert true_err > 10.0 and all(abs(m - true_err) < 1.0 for m in measured), (true_err, measured)


def test_cloudy_pictures_are_not_solved_and_the_gate_stops_and_parks(scene, tmp_path):
    # operational commands: unpark 1, slew 2, rates 3, then exposures 4, 5, ...: clouds from the second picture on
    res, sim, _ = run(scene, tmp_path, faults=(Fault("plate_solve_failure", 5),))
    assert res.report.status == "aborted" and "consecutive plate-solve failures" in res.report.reason
    assert res.report.park_verified is True
    assert len(res.pictures) == 1 and len(res.dropped) == 2 and "plate solve failed" in res.dropped[0]
    assert res.sequence is None and any("solved pictures" in p for p in res.problems)


def test_a_wrong_reference_catalogue_leaves_pictures_unsolved_instead_of_inventing_positions(scene, tmp_path):
    wrong = scene.catalog.assign(ra=scene.catalog.ra + 2.0)
    res, _, _ = run(scene, tmp_path, catalog_for=lambda *_: wrong, n=3)
    assert res.report.status == "aborted" and res.movers == 0
    assert all(not e.solved for e in res.report.exposures)
