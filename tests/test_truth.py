import math

import numpy as np
import pandas as pd
import pytest

from asteroid_tracker_agent.data import truth


def make_df():
    return pd.DataFrame({
        "objectId": ["A", "B", "C", "D", "E", "F"],
        "candid": [1, 2, 3, 4, 5, 6],
        "jd": [2461000.5] * 6, "fid": [1] * 6,
        "ra": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0], "dec": [0.0] * 6,
        "magpsf": [19.0] * 6, "ssmagnr": [18.5] * 6,
        "ssnamenr": ["1", "1", "2", None, "3", "4"],       # B repeats object "1"
        "ssdistnr": [1.0, 0.5, 9.0, 1.0, 2.0, 3.0],         # C too far from its object
        "isdiffpos": [True, True, True, True, False, True],  # E is a negative detection
    })


def test_angular_sep_known_values():
    assert truth.angular_sep_arcsec(10, 0, 10, 0) == pytest.approx(0.0, abs=1e-9)
    assert truth.angular_sep_arcsec(0, 0, 0, 1) == pytest.approx(3600.0, rel=1e-9)
    # RA offsets shrink with cos(dec): 1 deg of RA at dec 60 is ~0.5 deg on the sky
    assert truth.angular_sep_arcsec(0, 60, 1, 60) == pytest.approx(1800.0, rel=2e-3)
    assert truth.angular_sep_arcsec(359.9999, 0, 0.0001, 0) == pytest.approx(0.72, rel=1e-3)


def test_selection_filters_and_dedupes():
    sample = truth.select_known_object_alerts(make_df(), n=10, max_ssdistnr=5.0)
    assert sorted(sample["ssnamenr"]) == ["1", "4"]  # '2' too far, '3' negative, None dropped


def test_selection_numbered_only_default_and_override():
    df = make_df()
    df.loc[0, "ssnamenr"] = "2017DB37"  # provisional designation
    df.loc[1, "ssnamenr"] = "2017DB37"
    default = truth.select_known_object_alerts(df, n=10)
    assert "2017DB37" not in set(default["ssnamenr"])
    allowed = truth.select_known_object_alerts(df, n=10, numbered_only=False)
    assert "2017DB37" in set(allowed["ssnamenr"])
    assert truth.is_numbered("13279") and not truth.is_numbered("2017DB37")
    assert not truth.is_numbered(None)


def test_selection_is_reproducible_and_capped():
    df = pd.DataFrame({
        "objectId": [str(i) for i in range(100)], "candid": range(100), "jd": 2461000.5,
        "fid": 1, "ra": 1.0, "dec": 1.0, "magpsf": 19.0, "ssmagnr": 18.0,
        "ssnamenr": [str(i) for i in range(100)], "ssdistnr": 1.0, "isdiffpos": True})
    a = truth.select_known_object_alerts(df, 10, seed=3)
    b = truth.select_known_object_alerts(df, 10, seed=3)
    c = truth.select_known_object_alerts(df, 10, seed=4)
    assert len(a) == 10 and a.equals(b) and not a["ssnamenr"].equals(c["ssnamenr"])


def test_spot_check_measures_residuals_and_survives_failures():
    sample = truth.select_known_object_alerts(make_df(), n=10)

    def position_fn(name, jd):
        if name == "4":
            raise RuntimeError("Horizons could not resolve this target")
        return 10.0 + 2.0 / 3600.0, 0.0, 18.0   # exactly 2" from alert A's position

    res = truth.spot_check(sample, position_fn=position_fn, pause_s=0)
    good = res[res["ssnamenr"] == "1"].iloc[0]
    assert good["sep_arcsec"] == pytest.approx(2.0, rel=1e-3) and pd.isna(good["error"])
    bad = res[res["ssnamenr"] == "4"].iloc[0]
    assert math.isnan(bad["sep_arcsec"]) and "RuntimeError" in bad["error"]


def test_summary_statistics():
    res = pd.DataFrame({"sep_arcsec": [1.0, 3.0, 6.0, 12.0, np.nan]})
    s = truth.summarize_spot_check(res)
    assert s["n_checked"] == 5 and s["n_ok"] == 4 and s["n_failed"] == 1
    assert s["frac_within_2"] == 0.25 and s["frac_within_5"] == 0.5 and s["frac_within_10"] == 0.75
    assert s["max_sep_arcsec"] == 12.0


def test_summary_when_everything_failed():
    s = truth.summarize_spot_check(pd.DataFrame({"sep_arcsec": [np.nan, np.nan]}))
    assert s == {"n_checked": 2, "n_ok": 0, "n_failed": 2}


def test_normalize_designation():
    assert truth.normalize_designation("2017DB37") == "2017 DB37"
    assert truth.normalize_designation("2014WN363") == "2014 WN363"
    assert truth.normalize_designation("2003MF7") == "2003 MF7"
    assert truth.normalize_designation("2013RF30") == "2013 RF30"
    assert truth.normalize_designation("13279") == "13279"
    assert truth.normalize_designation("2017 DB37") == "2017 DB37"
    assert truth.normalize_designation(" 1 ") == "1"
