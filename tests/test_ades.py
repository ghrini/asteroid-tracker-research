import numpy as np
import pandas as pd
import pytest

from asteroid_tracker_agent.pipeline import ades, tracklets
from asteroid_tracker_agent.pipeline.blind import hide_labels

# A real example from the IAU ADES repository (tests/input/pass_headers.psv), trimmed.
OFFICIAL_SAMPLE = """# version=2022
# observatory
! mpcCode 250
! name Hubble Space Telescope (HST)
# submitter
! name A.N. Astronomer
# telescope
! aperture 2.4
! design Reflector
! detector WFC3/UVIS
# observers
! name A.N. Astronomer
# measurers
! name A.N. Astronomer
permID|trkSub|mode|stn|obsTime         |ra         |dec        |rmsRA  |rmsDec |astCat
|J044S|CCD|250|2025-11-30T17:12:11.500Z|115.9571762|21.25635598|0.00475|0.00517|GaiaDR3
|J044S|CCD|250|2025-11-30T17:17:32.500Z|115.9568947|21.25638951|0.0037 |0.00496|GaiaDR3
"""


def cands_and_members():
    t0 = 2461000.6
    rows = []
    for n, t in enumerate([0, 60, 120]):
        d = 0.25 * t / 1440.0
        rows.append({"candid": 10 + n, "ra": 100.0 + d, "dec": 20.0 + d, "jd": t0 + t / 1440.0,
                     "pid": 1 + n, "drb": 0.99, "rb": 0.8, "ndethist": 1, "isdiffpos": True,
                     "magpsf": 19.23, "sigmapsf": 0.07, "fid": 2, "night": "A", "split": "tune"})
    cands = pd.DataFrame(rows)
    return cands, tracklets.link_night(cands)


def test_official_sample_passes_the_local_checker():
    assert ades.validate_psv(OFFICIAL_SAMPLE) == []


def test_jd_to_iso_known_values():
    assert ades.jd_to_iso(2440587.5) == "1970-01-01T00:00:00.000Z"
    assert ades.jd_to_iso(2451545.0) == "2000-01-01T12:00:00.000Z"
    assert ades.jd_to_iso(2451545.0 + 0.5 / 86400) == "2000-01-01T12:00:00.500Z"


def test_jd_to_iso_carries_into_the_next_second_when_rounding_up():
    assert ades.jd_to_iso(2451545.0 + 29.9996 / 86400) == "2000-01-01T12:00:30.000Z"
    assert ades.jd_to_iso(2451545.0 + 59.9999 / 86400) == "2000-01-01T12:01:00.000Z"
    # mid-exposure times built from start + n * cadence + half the exposure print as whole seconds
    jd = 2461330.6 + 1 * 120.0 / 86400.0 + 30.0 / 86400.0
    assert ades.jd_to_iso(jd).endswith(":30.000Z")


def test_rows_and_psv_round_trip_through_the_checker():
    cands, members = cands_and_members()
    rows = ades.tracklet_rows(cands, members, stn="I41")
    assert list(rows["trkSub"].unique()) == ["T000000"] and len(rows) == 3
    assert rows["obsTime"].is_monotonic_increasing and (rows["band"] == "r").all()
    # the alert's jd is the start of the 30 s exposure; ADES gets the middle
    assert rows["obsTime"].iloc[0] == ades.jd_to_iso(cands["jd"].iloc[0] + 15.0 / 86400.0)
    text = ades.to_psv(rows, mpc_code="I41", submitter="Test Submitter", observers="Test Observer",
                       measurers="Test Measurer", comment_lines=("offline format test",),
                       telescope=ades.ZTF_TELESCOPE)
    assert ades.validate_psv(text) == []
    assert text.startswith("# version=2022\n# observatory\n! mpcCode I41")
    assert "trkSub" in text and "T000000" in text and "2461000" not in text


def test_writer_requires_blind_input():
    cands, members = cands_and_members()
    cands["ssnamenr"] = None
    with pytest.raises(ValueError):
        ades.tracklet_rows(cands, members, stn="I41")
    ades.tracklet_rows(hide_labels(cands), members, stn="I41")  # fine once blind


@pytest.mark.parametrize("mutate,expected", [
    (lambda t: t.replace("# version=2022", "# version=22"), "first line"),
    (lambda t: t.replace("# measurers\n! name A.N. Astronomer\n", ""), "missing header block '# measurers'"),
    (lambda t: t.replace("! mpcCode 250\n", ""), "mpcCode"),
    (lambda t: t.replace("|obsTime         ", "|obstime         "), "missing required column 'obsTime'"),
    (lambda t: t.replace("2025-11-30T17:12:11.500Z", "2025-11-30 17:12:11"), "obsTime"),
    (lambda t: t.replace("|250|", "|25|", 1), "stn"),
    (lambda t: t.replace("115.9571762", "415.9571762"), "ra"),
    (lambda t: t.replace("21.25635598", "95.0"), "dec"),
    (lambda t: t.replace("0.00475", "0"), "rmsRA"),
    (lambda t: t.replace("|J044S|CCD|250|2025-11-30T17:17", "|||250|2025-11-30T17:17"), "identifier"),
])
def test_checker_catches_each_kind_of_error(mutate, expected):
    errors = ades.validate_psv(mutate(OFFICIAL_SAMPLE))
    assert errors and any(expected in e for e in errors), errors


def test_checker_flags_wrong_field_count_and_mag_without_band():
    bad = OFFICIAL_SAMPLE + "|J044S|CCD|250|2025-11-30T17:22:53.500Z|115.0|21.0|0.004\n"
    assert any("fields" in e for e in ades.validate_psv(bad))
    cands, members = cands_and_members()
    rows = ades.tracklet_rows(cands, members, stn="I41")
    rows["band"] = ""
    text = ades.to_psv(rows, "I41", "S", "O", "M", telescope=ades.ZTF_TELESCOPE)
    assert any("without band" in e for e in ades.validate_psv(text))


def test_a_submission_needs_a_telescope_block_with_design_aperture_and_detector():
    """The official validator for submissions (valsubmit) requires it; review item M7."""
    cands, members = cands_and_members()
    rows = ades.tracklet_rows(cands, members, stn="I41")
    assert "missing header block '# telescope'" in ades.validate_psv(ades.to_psv(rows, "I41", "S", "O", "M"))
    no_design = OFFICIAL_SAMPLE.replace("! design Reflector\n", "")
    assert ades.validate_psv(no_design) == ["telescope block needs '! design ...'"]


def test_the_telescope_block_is_written_in_the_official_form():
    c8 = ades.celestron_c8(reducer=True, pixel_scale_arcsec=0.6066, array_size="3008x3008")
    assert c8.lines() == ["# telescope", "! name Celestron C8", "! design Schmidt-Cassegrain", "! aperture 0.203",
                          "! detector CMOS", "! fRatio 6.3", "! arraySize 3008x3008", "! pixelScale 0.6066"]
    assert ades.Telescope("Reflector", 12.3456789, "CCD").lines()[2] == "! aperture 12.346"   # at most 6 characters
    with pytest.raises(ValueError):
        ades.Telescope("Reflector", 0.0, "CCD").lines()
    assert "! design simulated" in ades.SIMULATED_TELESCOPE.lines()


def test_empty_input_reports_problems_instead_of_crashing():
    assert ades.validate_psv("")
    assert ades.validate_psv("# version=2022\n")
    assert np.isnan(np.nan)  # keep numpy import used
