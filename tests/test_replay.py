import numpy as np
import pandas as pd
import pytest

from asteroid_tracker_agent.pipeline import replay

T0 = 2461000.6


def det(candid, ra, dec, jd, pid, name=None):
    return {"candid": candid, "ra": ra, "dec": dec, "jd": jd, "pid": pid, "drb": 0.99, "rb": 0.8,
            "ndethist": 1, "isdiffpos": True, "ssnamenr": name, "ssdistnr": 0.0 if name else np.nan,
            "ssmagnr": np.nan, "magpsf": 19.0, "night": "A", "split": "tune",
            "truth_known": name is not None, "truth_name": name, "truth_stationary": False}


def mover(name, ra0, dec0, rate, pa, times_min, base, pid0):
    rows = []
    for n, t in enumerate(times_min):
        d = rate * t / 1440.0
        rows.append(det(base + n, ra0 + d * np.sin(np.radians(pa)) / np.cos(np.radians(dec0)),
                        dec0 + d * np.cos(np.radians(pa)), T0 + t / 1440.0, pid0 + n, name))
    return rows


def test_tracklet_becomes_ready_only_after_the_second_detection_arrives():
    rows = mover("A", 100.0, 20.0, 0.25, 70.0, [0, 60, 120], 10, 1)
    _, ready = replay.replay_night(pd.DataFrame(rows), update_minutes=15.0)
    r = ready.iloc[0]
    assert r["truth_name"] == "A" and r["intrinsic_min"] == pytest.approx(60.0, abs=1e-3)
    assert r["t_ready"] >= r["t_second"] - 1e-9          # never before the second detection
    assert -1e-4 <= r["after_second_min"] <= 15.0 + 1e-4   # within one update interval
    assert r["total_min"] == pytest.approx(r["intrinsic_min"] + r["after_second_min"], abs=1e-3)


def test_smaller_update_interval_lowers_the_wait():
    rows = mover("A", 100.0, 20.0, 0.25, 70.0, [0, 63], 10, 1)
    _, slow = replay.replay_night(pd.DataFrame(rows), update_minutes=30.0)
    _, fast = replay.replay_night(pd.DataFrame(rows), update_minutes=1.0)
    assert fast.iloc[0]["after_second_min"] <= 1.0 + 1e-6
    assert fast.iloc[0]["after_second_min"] <= slow.iloc[0]["after_second_min"] + 1e-9


def test_alert_delay_shifts_every_time_but_not_the_intrinsic_gap():
    rows = mover("A", 100.0, 20.0, 0.25, 70.0, [0, 60], 10, 1)
    _, a = replay.replay_night(pd.DataFrame(rows), update_minutes=5.0, alert_delay_min=0.0)
    _, b = replay.replay_night(pd.DataFrame(rows), update_minutes=5.0, alert_delay_min=10.0)
    assert b.iloc[0]["intrinsic_min"] == pytest.approx(a.iloc[0]["intrinsic_min"])
    assert b.iloc[0]["t_second"] == pytest.approx(a.iloc[0]["t_second"] + 10.0 / 1440.0)


def test_single_exposure_objects_are_not_reported_and_updates_are_recorded():
    rows = (mover("A", 100.0, 20.0, 0.25, 70.0, [0, 60], 10, 1)
            + mover("S", 105.0, 25.0, 0.25, 70.0, [0], 20, 5))
    updates, ready = replay.replay_night(pd.DataFrame(rows), update_minutes=15.0)
    assert set(ready["truth_name"]) == {"A"}
    assert (updates["compute_s"] >= 0).all() and updates["received"].is_monotonic_increasing
    assert updates["received"].iloc[-1] == 3


def test_object_that_never_links_has_no_ready_time():
    rows = mover("A", 100.0, 20.0, 0.25, 70.0, [0, 400], 10, 1)  # beyond the time window
    _, ready = replay.replay_night(pd.DataFrame(rows), update_minutes=60.0)
    assert len(ready) == 1 and np.isnan(ready.iloc[0]["t_ready"])
