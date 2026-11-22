"""Blind plate solving: when the mount's pointing is too far off for the fine solver, ASTAP finds the start.

Offline: ASTAP's result file is read correctly, and a picture 10 arcmin off solves once a blind answer is given
(a stand-in for ASTAP that knows the truth). With ASTAP installed (astap_cli.exe + D50) and the Gaia field cached
(scripts/demo_blind_solve.py fetches it once): the real thing on a C8-sized picture of a real star field.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

from asteroid_tracker_agent.imaging import blind
from asteroid_tracker_agent.imaging.scene import CameraModel, SkyScene
from asteroid_tracker_agent.imaging.solver import solve_file
from asteroid_tracker_agent.interfaces.sim_telescope import SimConfig, SimulatedTelescope
from asteroid_tracker_agent.interfaces.solving_telescope import PlateSolvingTelescope
from asteroid_tracker_agent.utils import astro
from asteroid_tracker_agent.utils.geometry import angular_sep_arcsec

ROOT = Path(__file__).resolve().parents[1]
INI_OK = """PLTSOLVD=T
CRVAL1=40.0
CRVAL2=20.0
CRPIX1=550.5
CRPIX2=550.5
CD1_1=-3.333333E-04
CD1_2=0
CD2_1=0
CD2_2=3.333333E-04
CMDLINE=astap_cli.exe -f picture.fits
"""


def test_astaps_result_file_gives_the_centre_and_the_scale():
    sol = blind.solution_from_ini(blind.parse_ini(INI_OK), (1100, 1100))
    assert sol.solved and sol.ra_deg == pytest.approx(40.0, abs=1e-6) and sol.dec_deg == pytest.approx(20.0, abs=1e-6)
    assert sol.cd == pytest.approx(np.array([[-1.2, 0.0], [0.0, 1.2]]), abs=1e-4)      # arcsec per pixel, east left
    failed = blind.solution_from_ini(blind.parse_ini("PLTSOLVD=F\nERROR=Not enough stars\n"), (100, 100))
    assert not failed.solved and "Not enough stars" in failed.message
    broken = blind.solution_from_ini(blind.parse_ini("PLTSOLVD=T\nCRVAL1=1\n"), (100, 100))
    assert not broken.solved and "lacks a usable WCS" in broken.message


def test_without_astap_installed_the_blind_solver_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(blind, "DEFAULT_HOME", tmp_path)
    monkeypatch.delenv("ASTAP_CLI", raising=False)
    sol = blind.astap_solve(tmp_path / "none.fits")
    assert not sol.solved and "not installed" in sol.message


def sim_far_off(tmp_path, sigma_arcsec=600.0):
    """A simulated telescope whose pointing is about 10 arcmin off, with pictures of a synthetic star field."""
    jd = SimConfig().start_jd
    ra, dec = (astro.gmst_deg(jd) + astro.PALOMAR.lon_deg + 20.0) % 360.0, 30.0
    scene = SkyScene.around(ra, dec, (), CameraModel(), seed=4)
    sim = SimulatedTelescope(SimConfig(scene=scene, image_dir=str(tmp_path), pointing_sigma_arcsec=sigma_arcsec,
                                       seed=5))
    sim.unpark()
    assert sim.slew(ra, dec).ok
    return sim, scene


def truth_of_last_picture(sim):
    e = [x for x in sim.s.log if x["what"] == "expose"][-1]
    return e["ra"], e["dec"]


def test_a_picture_too_far_off_solves_once_the_blind_solver_finds_the_start(tmp_path):
    sim, scene = sim_far_off(tmp_path)
    plain = PlateSolvingTelescope(sim, lambda *_: scene.catalog)
    res = plain.expose(10.0, "r")
    assert res.ok and not res.solved and "plate solve failed" in res.message
    calls = []

    def stand_in(path, ra, dec):                         # what ASTAP would answer: where the picture really points
        calls.append((ra, dec))
        return blind.BlindSolution(True, "stand-in solved it", *truth_of_last_picture(sim))

    solving = PlateSolvingTelescope(sim, lambda *_: scene.catalog, blind=stand_in)
    res = solving.expose(10.0, "r")
    true_ra, true_dec = truth_of_last_picture(sim)
    off = angular_sep_arcsec(res.ra_deg, res.dec_deg, true_ra, true_dec)
    assert res.solved and len(calls) == 1 and off > 300.0, res.message
    assert res.pointing_error_arcsec == pytest.approx(off, abs=2.0)                     # measured against the header
    assert angular_sep_arcsec(res.center_ra_deg, res.center_dec_deg, true_ra, true_dec) < 1.0
    assert "stand-in solved it" in res.message


def test_a_failed_or_broken_blind_solver_leaves_the_picture_unsolved(tmp_path):
    sim, scene = sim_far_off(tmp_path)
    for bad in (lambda *_: blind.BlindSolution(False, "no solution"), lambda *_: 1 / 0):
        res = PlateSolvingTelescope(sim, lambda *_: scene.catalog, blind=bad).expose(10.0, "r")
        assert res.ok and not res.solved and "blind solve" in res.message


# ------------------------------------------------------------------ the real ASTAP
DEMO = ROOT / "scripts" / "demo_blind_solve.py"
CACHE = ROOT / "data" / "real_imaging" / "astap_c8" / "gaia_dr3.csv"
needs_astap = pytest.mark.skipif(blind.find_astap() is None or blind.find_database() is None,
                                 reason="ASTAP (astap_cli.exe and a star database) is not installed")


@needs_astap
@pytest.mark.parametrize("offset_arcmin", [10.0, 45.0])
def test_astap_finds_a_c8_picture_whose_mount_pointing_is_far_off(tmp_path, offset_arcmin):
    if not CACHE.exists():
        pytest.skip("the Gaia field is not cached yet: run scripts/demo_blind_solve.py once")
    sys.path.insert(0, str(DEMO.parent))
    import demo_blind_solve as demo

    path = tmp_path / "picture.fits"
    truth, head, catalog = demo.make_picture(path, offset_arcmin, cache=CACHE)
    assert not solve_file(path, catalog, write_wcs=False).solved                      # too far off on its own
    b = blind.astap_solve(path, *head, radius_deg=5.0, fov_deg=0.37)
    assert b.solved, b.message
    assert angular_sep_arcsec(b.ra_deg, b.dec_deg, *truth) < 5.0
    fine = solve_file(path, catalog, write_wcs=False, start=b)
    assert fine.solved and angular_sep_arcsec(fine.ra_deg, fine.dec_deg, *truth) < 0.5
    assert fine.pointing_error_arcsec == pytest.approx(offset_arcmin * 60.0, abs=2.0)
