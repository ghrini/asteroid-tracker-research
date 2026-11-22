"""The mount must really follow the commanded motion, as the plate-solved pictures show it.

A mount echoes the rates it was given, so the readback cannot see a reversed RA-rate convention, a slipping
clutch or a stalled motor; successive plate-solved picture centres can. Tested on synthetic centres, on the
simulated telescope (its new faults rate_sign_flipped and tracking_stalled), and on simulated pictures that are
really plate-solved.
"""
import pytest

from asteroid_tracker_agent.guardrails.safe_telescope import SafeTelescope
from asteroid_tracker_agent.guardrails.validators import (
    GuardrailConfig,
    check_tracking,
    tracking_residuals,
)
from asteroid_tracker_agent.interfaces.sim_telescope import Fault, SimConfig, SimulatedTelescope
from asteroid_tracker_agent.interfaces.telescope import Exposure, ObservationRequest
from asteroid_tracker_agent.utils import astro
from asteroid_tracker_agent.utils.geometry import offset_to_sky

SITE = astro.PALOMAR
JD0 = SimConfig().start_jd
CFG = GuardrailConfig(site=SITE)
RA0, DEC0 = 40.0, 20.0
SIDEREAL = 15.0411


def centres(rates, n=5, step_s=35.0, offset=(0.0, 0.0), wobble=None):
    """Picture centres of a mount that moves at `rates` (east, north arcsec/s), starting `offset` from RA0/DEC0."""
    out = []
    for k in range(n):
        dt = k * step_s
        e, n_ = offset[0] + rates[0] * dt, offset[1] + rates[1] * dt
        if wobble:
            e, n_ = e + wobble[k][0], n_ + wobble[k][1]
        ra, dec = offset_to_sky(RA0, DEC0, e, n_)
        out.append((JD0 + dt / 86400.0, float(ra), float(dec)))
    return out


def codes(vs):
    return {v.code for v in vs}


# ------------------------------------------------------------------ the rule
def test_a_mount_that_follows_the_commanded_motion_passes():
    assert check_tracking(centres((0.2, -0.1)), (0.2, -0.1), CFG) == []
    assert check_tracking(centres((0.0, 0.0), offset=(40.0, -25.0)), (0.0, 0.0), CFG) == []   # a pointing error cancels
    assert check_tracking(centres((0.2, -0.1))[:1], (0.2, 0.0), CFG) == []                     # one picture: nothing to say
    # periodic error of a cheap mount: a few arcsec of wobble is allowed
    wobble = [(0, 0), (4, -2), (-3, 3), (5, 1), (-4, -3)]
    assert check_tracking(centres((0.1, 0.0), wobble=wobble), (0.1, 0.0), CFG) == []


@pytest.mark.parametrize("real, commanded, says", [
    ((-0.2, 0.05), (0.2, 0.05), "RA rate had the opposite sign"),
    ((0.2, -0.15), (0.2, 0.15), "Dec rate had the opposite sign"),
    ((-SIDEREAL * 0.9397, 0.0), (0.1, 0.05), "the sky drifts through the pictures at the sidereal rate"),
    ((0.5, 0.0), (0.1, 0.0), "the pictures move at +0.5000, +0.0000 arcsec/s"),      # e.g. a rate in the wrong unit
])
def test_a_mount_that_does_not_follow_is_named_for_what_it_looks_like(real, commanded, says):
    v = check_tracking(centres(real), commanded, CFG)
    assert codes(v) == {"tracking_wrong"} and says in v[0].message, v


def test_a_reversed_sign_too_slow_to_matter_is_not_flagged():
    """0.01 arcsec/s (0.25 deg/day, a main-belt asteroid) reversed: 2.8" from where it should be after 140 s,
    about one star image; a reversal shows once the commanded motion over the sequence passes about 6 arcsec."""
    assert check_tracking(centres((-0.01, 0.0)), (0.01, 0.0), CFG) == []
    res = tracking_residuals(centres((-0.01, 0.0)), (0.01, 0.0), CFG)
    assert res[-1]["error_arcsec"] == pytest.approx(2.8, abs=0.05)
    assert check_tracking(centres((-0.05, 0.0)), (0.05, 0.0), CFG) != []            # 7 arcsec commanded: seen


# ------------------------------------------------------------------ the gate on the simulated telescope
def request(rates=(0.1, 0.05), n=5, exp_s=30.0):
    ra = (astro.gmst_deg(JD0) + SITE.lon_deg + 30.0) % 360.0              # 2 h east of the meridian
    return ObservationRequest("R1", "T", ra, 20.0, JD0 + 60 / 86400.0, *rates,
                              tuple(Exposure(exp_s, "r") for _ in range(n)), 30.0, "test")


def run(faults=(), **kw):
    sim = SimulatedTelescope(SimConfig(site=SITE, seed=1, faults=faults))
    safe = SafeTelescope(sim, CFG)
    req = request(**kw)
    assert safe.submit(req).status == "dry_run_ok"
    return safe.submit(req, dry_run=False), sim


def test_the_gate_confirms_tracking_from_the_pictures():
    rep, sim = run()
    assert rep.status == "completed"
    assert any(s.startswith("tracking confirmed from 5 plate-solved pictures") for s in rep.steps), rep.steps


@pytest.mark.parametrize("fault, after, says", [
    ("rate_sign_flipped", 3, "RA rate had the opposite sign"),
    ("tracking_stalled", 2, "not following the sky although it reports tracking"),
])
def test_faults_the_readback_cannot_see_stop_the_sequence(fault, after, says):
    rep, sim = run(faults=(Fault(fault, 1),))
    assert rep.status == "aborted" and rep.reason.startswith(f"after exposure {after}: the mount does not follow")
    assert says in rep.reason and "tracking_wrong" in codes(rep.violations)
    assert any(s.startswith("set tracking rates: ok") for s in rep.steps)             # the readback was fine
    assert not any("readback does not match" in s for s in rep.steps)
    assert len(rep.exposures) == after and sim.s.parked


def test_unsolved_pictures_are_left_out_of_the_check():
    rep, _ = run(faults=(Fault("plate_solve_failure", 1),), n=3)
    assert rep.status == "aborted" and "plate-solve failures" in rep.reason
    assert "tracking_wrong" not in codes(rep.violations)


def test_a_night_stops_when_the_mount_does_not_follow(tmp_path):
    from asteroid_tracker_agent.observing.night import NightConfig, run_night
    from tests.test_night import FIELDS, atlas

    sky = atlas()
    sim = SimulatedTelescope(SimConfig(site=SITE, seed=4, faults=(Fault("tracking_stalled", 1),)))
    res = run_night(SafeTelescope(sim, CFG), FIELDS, sky.catalog_for, tmp_path, NightConfig())
    assert res.ended.startswith("stopped: after exposure 2: the mount does not follow") and len(res.visits) == 1
    assert sim.s.parked


# ------------------------------------------------------------------ real plate solving of simulated pictures
@pytest.mark.parametrize("fault", [None, "rate_sign_flipped"])
def test_plate_solved_pictures_show_a_reversed_rate(tmp_path, fault):
    from asteroid_tracker_agent.imaging.scene import CameraModel, SkyScene
    from asteroid_tracker_agent.interfaces.solving_telescope import PlateSolvingTelescope

    req = request(rates=(0.3, 0.0), n=6, exp_s=10.0)
    scene = SkyScene.around(req.ra_deg, req.dec_deg, (), CameraModel(), seed=3)
    sim = SimulatedTelescope(SimConfig(site=SITE, seed=2, scene=scene, image_dir=str(tmp_path),
                                       faults=(Fault(fault, 1),) if fault else ()))
    safe = SafeTelescope(PlateSolvingTelescope(sim, lambda *_: scene.catalog), CFG)
    assert safe.submit(req).status == "dry_run_ok"
    rep = safe.submit(req, dry_run=False)
    assert all(e.solved for e in rep.exposures)
    if fault is None:
        assert rep.status == "completed" and any(s.startswith("tracking confirmed") for s in rep.steps)
    else:
        assert rep.status == "aborted" and "RA rate had the opposite sign" in rep.reason
        assert len(rep.exposures) < 6 and sim.s.parked
