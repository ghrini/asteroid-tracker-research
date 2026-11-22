"""A night of automatic observing in simulation, supervised mode, and choosing fields."""
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from asteroid_tracker_agent.guardrails.approval import console_approver
from asteroid_tracker_agent.guardrails.safe_telescope import SafeTelescope
from asteroid_tracker_agent.guardrails.validators import GuardrailConfig
from asteroid_tracker_agent.imaging.scene import CameraModel, SkyAtlas, SkyScene
from asteroid_tracker_agent.imaging.synth import Mover
from asteroid_tracker_agent.interfaces.sim_telescope import Fault, SimConfig, SimulatedTelescope
from asteroid_tracker_agent.interfaces.solving_telescope import PlateSolvingTelescope
from asteroid_tracker_agent.interfaces.telescope import Exposure, ObservationRequest
from asteroid_tracker_agent.observing.known import SimulatedKnownObjects
from asteroid_tracker_agent.observing.night import (
    Field,
    NightConfig,
    choose_fields,
    ecliptic_to_equatorial,
    run_night,
)
from asteroid_tracker_agent.utils import astro
from asteroid_tracker_agent.utils.geometry import offset_to_sky

SITE, JD0 = astro.PALOMAR, SimConfig().start_jd
LST = (astro.gmst_deg(JD0) + SITE.lon_deg) % 360.0
FIELDS = [Field("F1", (LST + 5) % 360, 25.0), Field("F2", (LST + 15) % 360, 35.0)]


def atlas():
    scenes = []
    for k, f in enumerate(FIELDS):
        movers = (Mover(f"{f.name}-slow", *offset_to_sky(f.ra_deg, f.dec_deg, -100.0, 60.0), JD0, 0.03, -0.01, 18.2),
                  Mover(f"{f.name}-medium", *offset_to_sky(f.ra_deg, f.dec_deg, 120.0, -80.0), JD0, -0.08, 0.05, 17.8))
        if k == 0:   # an ordinary main-belt asteroid at opposition: 0.25 deg/day westward, too slow within a visit
            movers += (Mover(f"{f.name}-mainbelt", *offset_to_sky(f.ra_deg, f.dec_deg, 50.0, -150.0), JD0,
                             -0.0104, -0.002, 18.0),)
        if k == 1:   # leaves the picture before the second visit
            movers += (Mover(f"{f.name}-fast", *offset_to_sky(f.ra_deg, f.dec_deg, 0.0, -300.0), JD0, 0.05, 0.40, 17.5),)
        scenes.append(SkyScene.around(f.ra_deg, f.dec_deg, movers, CameraModel(), seed=10 + k))
    return SkyAtlas(scenes)


def night(tmp_path, faults=(), approver=None, end_hours=None, cfg=None, known=None):
    sky = atlas()
    sim = SimulatedTelescope(SimConfig(site=SITE, scene=sky, image_dir=str(tmp_path / "pictures"),
                                       pointing_sigma_arcsec=40.0, seed=4, faults=faults))
    safe = SafeTelescope(PlateSolvingTelescope(sim, sky.catalog_for), GuardrailConfig(site=SITE), approver=approver)
    end = None if end_hours is None else JD0 + end_hours / 24.0
    res = run_night(safe, FIELDS, sky.catalog_for, tmp_path / "night", cfg or NightConfig(), night_end_jd=end,
                    known=known(sky) if known else None)
    return res, sky, sim


def catalogue(sky):
    """The simulation's catalogue of known asteroids: four of the six planted ones, one with a poor orbit
    (30" off). Numbered 900001.. in the order of sky.movers."""
    return SimulatedKnownObjects(sky.movers, known={"F1-slow", "F1-mainbelt", "F2-medium", "F2-fast"},
                                 orbit_error_arcsec={"F2-medium": 30.0}, numbered_from=900001)


@pytest.fixture(scope="module")
def clear_night(tmp_path_factory):
    return night(tmp_path_factory.mktemp("clear"), known=catalogue)


def test_a_clear_night_confirms_the_slow_movers_and_keeps_the_fast_one_as_a_candidate(clear_night):
    res, sky, sim = clear_night
    assert res.ended == "all visits done" and [v.status for v in res.visits] == ["completed"] * 4
    by_status = res.objects.groupby("status").size().to_dict()
    assert by_status == {"confirmed": 5, "candidate": 1}
    assert (res.confirmed["visits"] == 2).all() and (res.confirmed["arc_minutes"] > 25).all()
    r = sky.residuals(res.measurements.assign(track_id=res.measurements["object_index"]))
    assert set(r.name) == {m.name for m in sky.movers} and r.error_arcsec.max() < 0.3
    # one planted mover per object, and the single-visit one is the one that left the picture
    assert r.groupby("track_id")["name"].nunique().max() == 1 and r.groupby("name")["track_id"].nunique().max() == 1
    fast = r.loc[r.name == "F2-fast", "track_id"].iloc[0]
    assert res.objects.loc[fast - 1, "status"] == "candidate"
    assert sim.s.parked


def test_the_night_writes_outputs_for_any_software_and_a_valid_ades_test_file(clear_night, tmp_path_factory):
    res, _, _ = clear_night
    out = res.outputs
    objects = pd.read_csv(out["objects_file"])
    meas = pd.read_csv(out["objects_file"].replace("objects.csv", "measurements.csv"))
    assert len(objects) == 6 and len(meas) == res.objects["measurements"].sum()
    assert {"object", "status", "obs_time_utc", "ra_deg", "dec_deg", "sigma_arcsec", "mag"} <= set(meas.columns)
    assert out["ades_rows"] == int(res.confirmed["measurements"].sum()) and out["ades_problems"] == []


def test_bad_weather_parks_and_waits_and_the_night_ends_safely(tmp_path):
    # weather trips at the 12th operational command (during the second field) and never clears
    res, _, sim = night(tmp_path, faults=(Fault("weather_trip", 12),), end_hours=1.5)
    assert res.ended.startswith("no time left")
    assert any(v.status in ("aborted", "rejected") and v.field == "F2" for v in res.visits)
    assert sim.s.parked
    waits = [line for line in (tmp_path / "night" / "night_log.jsonl").read_text().splitlines() if "weather_wait" in line]
    assert len(waits) >= 2
    assert set(res.objects["field"]) == {"F1"}           # what was measured before the weather is kept
    assert (res.objects["status"] == "candidate").all()  # one visit only: nothing could be confirmed


def test_supervised_night_skips_what_the_operator_refuses(tmp_path):
    asked = []

    def operator(req, summary):
        asked.append(summary)
        return not req.request_id.startswith("F2")

    res, _, sim = night(tmp_path, approver=operator)
    statuses = {(v.field, v.number): v.status for v in res.visits}
    assert statuses[("F2", 1)] == "not_approved" and statuses[("F2", 2)] == "not_approved"
    assert statuses[("F1", 1)] == "completed" and set(res.objects["field"]) == {"F1"}
    assert len(asked) == 4 and all("altitude" in s and "exposures" in s for s in asked)
    f2 = FIELDS[1]
    slews = [e for e in sim.s.log if e["what"] == "slew"]
    assert slews and all(abs(e["ra"] - f2.ra_deg) > 1.0 for e in slews)      # never pointed at F2


# ------------------------------------------------------------------ supervised mode in the gate
def test_the_gate_asks_the_operator_and_treats_errors_as_no(tmp_path):
    sim = SimulatedTelescope(SimConfig(site=SITE))
    req = ObservationRequest("r1", "t", FIELDS[0].ra_deg, FIELDS[0].dec_deg, JD0 + 20 / 86400, 0.0, 0.0,
                             (Exposure(10.0, "r"),), position_uncertainty_arcsec=30.0)
    events = []

    def broken(req, summary):
        raise RuntimeError("operator console crashed")

    safe = SafeTelescope(sim, GuardrailConfig(site=SITE), audit=events.append, approver=broken)
    assert safe.submit(req, dry_run=True).status == "dry_run_ok"
    rep = safe.submit(req, dry_run=False)
    assert rep.status == "rejected" and rep.violations[0].code == "not_approved"
    assert not any(e["what"] == "slew" for e in sim.s.log)
    assert {"event": "operator", "request_id": "r1", "approved": False} in events
    safe2 = SafeTelescope(sim, GuardrailConfig(site=SITE), approver=lambda r, s: "yes")   # only True counts
    safe2.submit(req, dry_run=True)
    assert safe2.submit(req, dry_run=False).status == "rejected"


class Tty(io.StringIO):
    def isatty(self):
        return True


@pytest.mark.parametrize("answer,ok", [("yes\n", True), ("YES\n", True), ("y\n", False), ("\n", False), ("no\n", False)])
def test_console_approver_needs_the_word_yes(answer, ok):
    out = io.StringIO()
    assert console_approver(Tty(answer), out)(None, "request summary") is ok
    assert "request summary" in out.getvalue()


def test_console_approver_refuses_without_a_person_at_a_terminal():
    out = io.StringIO()
    assert console_approver(io.StringIO("yes\n"), out)(None, "summary") is False
    assert "REFUSED" in out.getvalue()


# ------------------------------------------------------------------ choosing fields and linking visits
def test_ecliptic_conversion():
    assert ecliptic_to_equatorial(0.0) == pytest.approx((0.0, 0.0), abs=1e-9)
    assert ecliptic_to_equatorial(90.0) == pytest.approx((90.0, 23.4393), abs=1e-6)


def test_fields_are_on_the_ecliptic_high_away_from_the_moon_and_spread_out():
    jd = JD0 + 4.6 / 24.0              # local midnight at Palomar (07:00 UTC): opposition is high
    fields = choose_fields(SITE, jd, n=3, hours=2.0, min_alt_deg=40.0, min_moon_deg=40.0, spacing_deg=5.0)
    assert len(fields) == 3
    sun_ra, sun_dec = astro.sun_radec_deg(jd)
    for f in fields:
        for t in (jd, jd + 1 / 24, jd + 2 / 24):
            assert astro.altitude_deg(f.ra_deg, f.dec_deg, t, SITE) >= 40.0
            assert astro.moon_separation_deg(f.ra_deg, f.dec_deg, t) >= 40.0
        assert astro.separation_deg(f.ra_deg, f.dec_deg, sun_ra, sun_dec) > 120.0
    for a in range(3):
        for b in range(a + 1, 3):
            assert astro.separation_deg(fields[a].ra_deg, fields[a].dec_deg, fields[b].ra_deg, fields[b].dec_deg) >= 5.0


def test_a_main_belt_asteroid_is_too_slow_for_one_visit_but_confirmed_over_two(clear_night):
    """0.25 deg/day moves about 1.5 arcsec during a 2.5-minute visit (too little to call it a mover) and about
    25 arcsec between visits; measuring all pictures of the field together finds it."""
    res, sky, _ = clear_night
    f1_visits = [v for v in res.visits if v.field == "F1"]
    for v in f1_visits:
        names = set(sky.residuals(v.tracklets).name) if len(v.tracklets) else set()
        assert "F1-mainbelt" not in names
    r = sky.residuals(res.measurements.assign(track_id=res.measurements["object_index"]))
    tid = r.loc[r.name == "F1-mainbelt", "track_id"].iloc[0]
    obj = res.objects.iloc[tid - 1]
    assert obj["status"] == "confirmed" and obj["measurements"] >= 8
    assert obj["rate_deg_per_day"] == pytest.approx(np.hypot(0.0104, 0.002) * 24.0, rel=0.05)


def test_the_night_says_which_objects_are_known_and_reports_their_numbers(clear_night):
    res, sky, _ = clear_night
    r = sky.residuals(res.measurements.assign(track_id=res.measurements["object_index"]))
    name = r.groupby("track_id")["name"].first()
    o = res.objects.assign(planted=[name[int(x[1:])] for x in res.objects["object"]]).set_index("planted")
    expect = {"F1-slow": "known", "F1-mainbelt": "known", "F2-fast": "known", "F2-medium": "possibly_known",
              "F1-medium": "unknown", "F2-slow": "unknown"}
    assert o["identification"].to_dict() == expect
    assert o.loc["F1-slow", "known_as"] == "900001 (F1-slow)" and o.loc["F1-slow", "permID"] == "900001"
    assert o.loc["F2-medium", "known_as"] == "900005 (F2-medium)" and o.loc["F2-medium", "permID"] == ""
    assert o.loc["F1-medium", "known_as"] == ""
    # files: the identification is in objects.csv and measurements.csv; the TEST report carries the number of
    # the confirmed objects identified as known, and only theirs
    objects = pd.read_csv(res.outputs["objects_file"])
    meas = pd.read_csv(res.outputs["objects_file"].replace("objects.csv", "measurements.csv"))
    assert {"identification", "known_as", "known_sep_arcsec", "known_chance"} <= set(objects.columns)
    assert set(meas["identification"]) == set(expect.values())
    psv = (res.outputs["objects_file"].replace("objects.csv", "report.psv"))
    lines = Path(psv).read_text(encoding="utf-8").splitlines()
    head = next(i for i, ln in enumerate(lines) if not ln.startswith(("#", "!")))
    cols = [c.strip() for c in lines[head].split("|")]
    numbers = {dict(zip(cols, (v.strip() for v in ln.split("|")), strict=True))["permID"] for ln in lines[head + 1:]}
    assert cols[:3] == ["permID", "provID", "trkSub"] and numbers == {"900001", "900003", ""}
    assert res.outputs["ades_problems"] == []
    summary = json.loads((Path(res.outputs["objects_file"]).parent / "summary.json").read_text())
    assert summary["identification"] == {"known": 3, "unknown": 2, "possibly_known": 1}


def test_a_field_about_to_cross_the_meridian_is_visited_after_the_flip(tmp_path):
    """A German mount must not follow a field past the meridian looking east: the visit waits for the flip."""
    ra = (astro.gmst_deg(JD0) + SITE.lon_deg + 0.5) % 360.0
    for _ in range(3):                                    # 2 minutes (0.5 deg) east of the meridian
        ra = (ra + astro.hour_angle_deg(ra, 20.0, JD0, SITE) + 0.5) % 360.0
    field = Field("M1", ra, 20.0)
    sky = SkyAtlas([SkyScene.around(ra, 20.0, (), CameraModel(), seed=3)])
    sim = SimulatedTelescope(SimConfig(site=SITE, scene=sky, image_dir=str(tmp_path / "pictures"), seed=4))
    safe = SafeTelescope(PlateSolvingTelescope(sim, sky.catalog_for), GuardrailConfig(site=SITE))
    said = []
    res = run_night(safe, [field], sky.catalog_for, tmp_path / "night",
                    NightConfig(visits_per_field=1, exposures_per_visit=3), log=said.append)
    assert [v.status for v in res.visits] == ["completed"], res.visits
    assert any("pass the meridian" in s for s in said)
    events = [json.loads(ln) for ln in (tmp_path / "night" / "night_log.jsonl").read_text().splitlines()]
    assert any(e["event"] == "meridian_wait" for e in events)
    slew_ha = astro.hour_angle_deg(ra, 20.0, res.visits[0].jd, SITE)
    assert slew_ha > 0 and sim.collisions == 0
