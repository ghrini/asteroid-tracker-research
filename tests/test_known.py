"""Known-object identification (observing/known.py): JPL answers, privacy of the site, matching rules."""
import numpy as np
import pandas as pd
import pytest

from asteroid_tracker_agent.imaging.synth import Mover
from asteroid_tracker_agent.observing.known import (
    IdentifyConfig,
    JplSmallBodyIdent,
    SimulatedKnownObjects,
    SourceError,
    _dms_to_deg,
    _hms_to_deg,
    _sexagesimal,
    identify,
    match_object,
    parse_sb_name,
)
from asteroid_tracker_agent.utils import astro
from asteroid_tracker_agent.utils.geometry import offset_to_sky
from tests.conftest import FakeResponse, FakeSession

# a real answer (abridged): ZTF field of 1800 Aguilar, 2026-08-04 08:29:44 UTC, station I41
REAL_ANSWER = {
    "signature": {"source": "NASA/JPL Small-Body Identification API", "version": "1.1"},
    "n_second_pass": 3,
    "fields_second": ["Object name", "Astrometric RA (hh:mm:ss)", "Astrometric Dec (dd mm'ss\")",
                      "Dist. from center RA (\")", "Dist. from center Dec (\")", "Dist. from center Norm (\")",
                      "Visual magnitude (V)", "RA rate (\"/h)", "Dec rate (\"/h)"],
    "data_second_pass": [
        ["1800 Aguilar (1950 RJ)", "23:39:03.49", "-07 41'16.6\"", "7.27", "13.4", "15.24", "15.7",
         "-1.839E+00", "-1.421E+01"],
        ["125401 (2001 VK102)", "23:39:13.75", "-07 41'48.9\"", "160.", "-18.9", "161.0", "20.0",
         "-1.543E+01", "-7.149E+00"],
        ["(2019 AB12)", "23:38:53.56", "-07 39'49.0\"", "-140.", "101.", "172.8", "20.8", "-9.600E+00", "-2.274E+01"],
    ],
}
JD = 2461256.853992436


# ------------------------------------------------------------------ names and formats
@pytest.mark.parametrize("name, expect", [
    ("1800 Aguilar (1950 RJ)", ("1800", "1800", "")),
    ("661321 (2004 OX15)", ("661321", "661321", "")),
    ("(2019 AB12)", ("2019 AB12", "", "2019 AB12")),
    ("433 Eros (A898 PA)", ("433", "433", "")),
])
def test_jpl_names_become_ades_designations(name, expect):
    assert parse_sb_name(name) == expect


def test_sexagesimal_rounds_with_carry_and_marks_negative_declinations():
    assert _sexagesimal(354.76454, -7.68795) == ("23-39-03.49", "M07-41-16.6")
    assert _sexagesimal(14.999999999, 0.0) == ("01-00-00.00", "00-00-00.0")         # 59.99999 s carries
    assert _sexagesimal(359.99999999, 29.999999999) == ("00-00-00.00", "30-00-00.0")
    assert _hms_to_deg("23:39:03.49") == pytest.approx(354.764542, abs=1e-6)
    assert _dms_to_deg("-07 41'16.6\"") == pytest.approx(-7.687944, abs=1e-6)
    assert _dms_to_deg("-00 30'00.0\"") == pytest.approx(-0.5)                         # sign of "-00"


def test_a_real_answer_is_read_with_positions_rates_and_designations():
    k = JplSmallBodyIdent.parse(REAL_ANSWER, JD)
    assert list(k["designation"]) == ["1800", "125401", "2019 AB12"]
    assert list(k["permID"]) == ["1800", "125401", ""] and list(k["provID"]) == ["", "", "2019 AB12"]
    a = k.iloc[0]
    # JPL Horizons for the same time and station: 354.76454, -7.68795, rates -1.83146, -14.2125 "/h
    # (Horizons gives 5 decimals: 0.04")
    assert a["ra"] == pytest.approx(354.76454, abs=1e-5) and a["dec"] == pytest.approx(-7.68795, abs=1e-5)
    assert a["ra_rate"] == pytest.approx(-1.839) and a["dec_rate"] == pytest.approx(-14.21)
    assert a["vmag"] == 15.7 and a["jd"] == JD


def test_an_answer_in_other_units_or_another_version_is_refused():
    other = {**REAL_ANSWER, "fields_second": [f.replace('"/h', "deg/s") for f in REAL_ANSWER["fields_second"]]}
    with pytest.raises(SourceError, match="rate unit"):
        JplSmallBodyIdent.parse(other, JD)
    with pytest.raises(SourceError, match="version"):
        JplSmallBodyIdent.parse({**REAL_ANSWER, "signature": {"version": "2.0"}}, JD)
    assert JplSmallBodyIdent.parse({**REAL_ANSWER, "data_second_pass": [], "n_second_pass": 0}, JD).empty


# ------------------------------------------------------------------ requests and privacy
def test_the_site_is_rounded_before_it_leaves_this_computer():
    site = astro.Site("home", 51.123456, 360.0 - 0.987654, 87.0)        # 359.01 deg east = 0.99 deg west
    p = JplSmallBodyIdent(site=site).params(10.0, 5.0, 0.1, JD)
    assert (p["lat"], p["lon"], p["alt"]) == ("51.100000", "-1.000000", "0.1")
    assert "mpc-code" not in p and p["two-pass"] == "true" and p["suppress-first-pass"] == "true"
    exact = JplSmallBodyIdent(site=site, site_rounding_deg=0).params(10.0, 5.0, 0.1, JD)
    assert exact["lat"] == "51.123456"


def test_the_observer_must_be_one_topocentric_place():
    with pytest.raises(ValueError):
        JplSmallBodyIdent()
    with pytest.raises(ValueError):
        JplSmallBodyIdent(mpc_code="I41", site=astro.PALOMAR)
    with pytest.raises(ValueError):
        JplSmallBodyIdent(mpc_code="500")                                # geocentric: no parallax
    p = JplSmallBodyIdent(mpc_code="I41").params(354.76, -7.69, 0.1, JD)
    assert p["mpc-code"] == "I41" and p["fov-dec-center"].startswith("M07") and p["obs-time"] == f"{JD:.6f}"
    assert float(p["fov-ra-hwidth"]) >= float(p["fov-dec-hwidth"])     # RA half-width widened by 1/cos(dec)


def test_answers_are_cached_and_failures_raise_source_errors(tmp_path):
    sess = FakeSession(lambda url, params: FakeResponse(json_data=REAL_ANSWER))
    src = JplSmallBodyIdent(mpc_code="I41", cache_dir=tmp_path, session=sess)
    a = src.objects_in_field(354.76, -7.69, 0.1, JD)
    b = src.objects_in_field(354.76, -7.69, 0.1, JD)
    assert len(sess.calls) == 1 and src.queries == 1 and a.equals(b)
    bad = JplSmallBodyIdent(mpc_code="I41", session=FakeSession(lambda u, p: FakeResponse(text="busy", status=503)))
    with pytest.raises(SourceError, match="503"):
        bad.objects_in_field(1.0, 1.0, 0.1, JD)

    class Down:
        def get(self, *a, **k):
            raise ConnectionError("no route")

    with pytest.raises(SourceError, match="unreachable"):
        JplSmallBodyIdent(mpc_code="I41", session=Down()).objects_in_field(1.0, 1.0, 0.1, JD)


# ------------------------------------------------------------------ matching
RA0, DEC0 = 150.0, 10.0


def track(rate_e=-30.0, rate_n=-8.0, n=10, span_h=0.75, offset=(0.0, 0.0), sigma=0.15, seed=0, name="A"):
    """Measurements of an object moving rate_e, rate_n "/h over `span_h` hours, with noise."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, span_h, n)
    ra, dec = offset_to_sky(RA0, DEC0, rate_e * t + offset[0] + rng.normal(0, sigma, n),
                            rate_n * t + offset[1] + rng.normal(0, sigma, n))
    return pd.DataFrame({"object": name, "jd_mid": JD + t / 24.0, "ra": ra, "dec": dec, "sigma_arcsec": sigma})


def catalogue(*entries):
    """Known objects at JD + 0.375 h (the middle of `track`): (name, east", north", rate_e, rate_n)."""
    rows = []
    for name, e, nth, re, rn in entries:
        ra, dec = offset_to_sky(RA0, DEC0, re * 0.375 + e, rn * 0.375 + nth)
        d, perm, prov = parse_sb_name(name)
        rows.append({"name": name, "designation": d, "permID": perm, "provID": prov, "ra": float(ra),
                     "dec": float(dec), "ra_rate": re, "dec_rate": rn, "vmag": 19.0, "jd": JD + 0.375 / 24.0})
    return pd.DataFrame(rows)


AREA = (RA0, DEC0, 0.1)


def test_a_known_object_on_its_predicted_path_is_known():
    r = match_object(track(), catalogue(("1800 Aguilar (1950 RJ)", 0.4, -0.3, -30.0, -8.0),
                                        ("125401 (2001 VK102)", 160.0, -19.0, -15.4, -7.1)), area=AREA)
    assert r["identification"] == "known" and r["permID"] == "1800" and r["known_sep_arcsec"] < 1.0
    assert r["known_rate_diff_arcsec_h"] < 1.0 and r["known_chance"] < 1e-4


def test_a_poor_orbit_is_possibly_known_unless_a_chance_alignment_is_likely():
    r = match_object(track(), catalogue(("(2024 XY1)", 35.0, 0.0, -30.0, -8.0)), area=AREA)
    assert r["identification"] == "possibly_known" and r["known_as"] == "(2024 XY1)" and r["permID"] == ""
    # the same distance in a crowded area (40 known objects moving the same way within 0.1 deg): unknown
    crowd = [(f"{1000 + k} (X)", 100.0 + 6.0 * k, 200.0, -30.0, -8.0) for k in range(40)]
    r = match_object(track(), catalogue(("(2024 XY1)", 35.0, 0.0, -30.0, -8.0), *crowd), area=AREA)
    assert r["identification"] == "unknown" and "chance" in r["identification_note"] and r["known_chance"] > 0.05


def test_the_right_place_with_the_wrong_motion_is_not_a_match():
    r = match_object(track(), catalogue(("1800 Aguilar (1950 RJ)", 0.0, 0.0, 30.0, 8.0)), area=AREA)
    assert r["identification"] == "unknown" and "moving differently" in r["identification_note"]
    # far from everything
    r = match_object(track(), catalogue(("1800 Aguilar (1950 RJ)", 400.0, 0.0, -30.0, -8.0)), area=AREA)
    assert r["identification"] == "unknown" and r["known_sep_arcsec"] > 300


def test_two_known_objects_on_the_same_path_are_ambiguous():
    r = match_object(track(), catalogue(("1800 Aguilar (1950 RJ)", 0.5, 0.0, -30.0, -8.0),
                                        ("(2019 AB12)", -3.0, 2.0, -29.0, -8.5)), area=AREA)
    assert r["identification"] == "ambiguous" and "2019 AB12" in r["identification_note"]


def test_no_source_or_a_failing_source_leaves_objects_unchecked_never_unknown():
    m = pd.concat([track(name="N0001"), track(name="N0002", offset=(100.0, 0.0))])
    assert set(identify(m, None, group_col=None)["identification"]) == {"unchecked"}

    class Broken:
        def objects_in_field(self, *a):
            raise SourceError("JPL sb_ident unreachable")

    said = []
    out = identify(m, Broken(), group_col=None, log=said.append)
    assert list(out["object"]) == ["N0001", "N0002"] and set(out["identification"]) == {"unchecked"}
    assert "unreachable" in out["identification_note"].iloc[0] and said


def test_one_query_per_field_covering_all_its_objects():
    jd0 = JD
    movers = (Mover("F1-a", RA0, DEC0, jd0, -0.008, -0.002, 18.0),
              Mover("F1-b", *offset_to_sky(RA0, DEC0, 300.0, 100.0), jd0, -0.009, 0.001, 18.5),
              Mover("F2-a", RA0 + 5.0, DEC0, jd0, -0.02, 0.0, 18.0))
    rows = []
    for m in movers:
        t = np.linspace(0, 0.75, 8) / 24.0
        ra, dec = m.position(jd0 + t)
        rows.append(pd.DataFrame({"object": m.name, "field": m.name[:2], "jd_mid": jd0 + t, "ra": ra, "dec": dec,
                                  "sigma_arcsec": 0.1}))
    m = pd.concat(rows)
    src = SimulatedKnownObjects(movers, known={"F1-a", "F2-a"}, orbit_error_arcsec={"F2-a": 25.0}, numbered_from=900001)
    out = identify(m, src, IdentifyConfig()).set_index("object")
    assert src.queries == 2
    assert out.loc["F1-a", "identification"] == "known" and out.loc["F1-a", "permID"] == "900001"
    assert out.loc["F1-b", "identification"] == "unknown"
    assert out.loc["F2-a", "identification"] == "possibly_known" and out.loc["F2-a", "known_as"] == "900003 (F2-a)"


@pytest.mark.live
def test_live_jpl_identifies_1800_aguilar_in_a_real_ztf_field():
    """The real ZTF measurements of 1800 Aguilar (2026-08-04, I41), first and last of the sequence."""
    m = pd.DataFrame({"object": "L0", "jd_mid": [2461256.853992436, 2461256.872733762],
                      "ra": [354.7645424, 354.7643012], "dec": [-7.6879485, -7.6897243], "sigma_arcsec": 0.065})
    out = identify(m, JplSmallBodyIdent(mpc_code="I41", vmag_lim=21.5), group_col=None)
    assert out["identification"].iloc[0] == "known" and out["permID"].iloc[0] == "1800"
    assert out["known_sep_arcsec"].iloc[0] < 0.5
