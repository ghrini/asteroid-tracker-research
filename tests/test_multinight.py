import numpy as np
import pandas as pd
import pytest

from asteroid_tracker_agent.eval import multinight_metrics as mm
from asteroid_tracker_agent.pipeline import multinight, tracklets
from asteroid_tracker_agent.pipeline.blind import hide_labels

T0 = 2461000.6


def det(candid, ra, dec, jd, pid, name=None, night="A"):
    return {"candid": candid, "ra": ra, "dec": dec, "jd": jd, "pid": pid, "drb": 0.99, "rb": 0.8,
            "ndethist": 1, "isdiffpos": True, "ssnamenr": name, "ssdistnr": 0.0 if name else np.nan,
            "ssmagnr": np.nan, "magpsf": 19.0, "night": night, "split": "tune",
            "truth_known": name is not None, "truth_name": name, "truth_stationary": False}


def track(name, ra0, dec0, rate, pa, times_min, base, pid0, night, day_offset=0.0):
    """Detections of a straight-line mover; times in minutes from T0 + day_offset days."""
    rows = []
    for n, t in enumerate(times_min):
        d = rate * (day_offset + t / 1440.0)
        ra = ra0 + d * np.sin(np.radians(pa)) / np.cos(np.radians(dec0))
        dec = dec0 + d * np.cos(np.radians(pa))
        rows.append(det(base + n, ra, dec, T0 + day_offset + t / 1440.0, pid0 + n, name, night))
    return rows


def prep(rows_a, rows_b):
    """Blind candidates and within-night tracklets for both nights."""
    fa, fb = pd.DataFrame(rows_a), pd.DataFrame(rows_b)
    ca, cb = hide_labels(fa), hide_labels(fb)
    return fa, fb, ca, tracklets.link_night(ca), cb, tracklets.link_night(cb)


def run(rows_a, rows_b, **kw):
    fa, fb, ca, ma, cb, mb = prep(rows_a, rows_b)
    return multinight.link_block(ca, ma, cb, mb, **kw), (fa, fb, ca, ma, cb, mb)


def links_as_sets(links):
    return sorted(tuple(sorted(g["candid"])) for _, g in links.groupby("link_id"))


def test_tracklet_links_forward_to_a_single_detection():
    a = track("X", 100.0, 20.0, 0.25, 70.0, [0, 60, 120], 10, 1, "A")
    b = track("X", 100.0, 20.0, 0.25, 70.0, [0], 20, 50, "B", day_offset=1.0)
    links, _ = run(a, b)
    assert links_as_sets(links) == [(10, 11, 12, 20)]
    assert set(links["kind"]) == {"tracklet", "single"}


def test_tracklet_links_backward_to_a_single_on_the_earlier_night():
    a = track("X", 100.0, 20.0, 0.25, 70.0, [0], 10, 1, "A")
    b = track("X", 100.0, 20.0, 0.25, 70.0, [0, 60, 120], 20, 50, "B", day_offset=1.0)
    links, _ = run(a, b)
    assert links_as_sets(links) == [(10, 20, 21, 22)]


def test_tracklet_to_tracklet_link():
    a = track("X", 100.0, 20.0, 0.25, 70.0, [0, 60, 120], 10, 1, "A")
    b = track("X", 100.0, 20.0, 0.25, 70.0, [0, 60, 120], 20, 50, "B", day_offset=1.0)
    links, _ = run(a, b)
    assert links_as_sets(links) == [(10, 11, 12, 20, 21, 22)]
    assert set(links["kind"]) == {"tracklet"}


def test_far_detection_is_not_linked_and_neither_is_single_to_single():
    a = track("X", 100.0, 20.0, 0.25, 70.0, [0, 60, 120], 10, 1, "A")
    far = track("Y", 101.5, 20.0, 0.25, 70.0, [0], 20, 50, "B", day_offset=1.0)  # 1.5 deg away
    assert run(a, far)[0].empty
    s1 = track("X", 100.0, 20.0, 0.25, 70.0, [0], 10, 1, "A")
    s2 = track("X", 100.0, 20.0, 0.25, 70.0, [0], 20, 50, "B", day_offset=1.0)
    assert run(s1, s2)[0].empty  # no velocity to extrapolate from


def test_curvature_within_tolerance_still_links_but_a_big_miss_does_not():
    a = track("X", 100.0, 20.0, 0.25, 70.0, [0, 60, 120], 10, 1, "A")
    near = track("X", 100.0, 20.0, 0.25, 70.0, [0], 20, 50, "B", day_offset=1.0)
    near[0]["dec"] += 40 / 3600.0  # 40 arcsec off the straight line (typical curvature)
    assert not run(a, near)[0].empty
    miss = track("X", 100.0, 20.0, 0.25, 70.0, [0], 20, 50, "B", day_offset=1.0)
    miss[0]["dec"] += 600 / 3600.0  # 10 arcmin off
    assert run(a, miss)[0].empty
    wide = run(a, miss, tol_base_arcsec=900.0)[0]
    assert not wide.empty  # tolerance is a real parameter


def test_time_window():
    a = track("X", 100.0, 20.0, 0.25, 70.0, [0, 60, 120], 10, 1, "A")
    late = track("X", 100.0, 20.0, 0.25, 70.0, [0], 20, 50, "B", day_offset=5.0)
    assert run(a, late)[0].empty
    assert not run(a, late, dt_max_days=6.0, tol_base_arcsec=600.0)[0].empty


def test_each_object_is_used_once_and_the_best_match_wins():
    a = track("X", 100.0, 20.0, 0.25, 70.0, [0, 60, 120], 10, 1, "A")
    good = track("X", 100.0, 20.0, 0.25, 70.0, [0], 20, 50, "B", day_offset=1.0)
    ok = track("X", 100.0, 20.0, 0.25, 70.0, [0], 30, 60, "B", day_offset=1.0)
    ok[0]["dec"] += 30 / 3600.0  # a worse but acceptable candidate
    links, _ = run(a, good + ok)
    assert links_as_sets(links) == [(10, 11, 12, 20)]  # the closer one; the other stays unlinked


def test_two_movers_are_linked_to_their_own_continuations():
    a = (track("X", 100.0, 20.0, 0.25, 70.0, [0, 60, 120], 10, 1, "A")
         + track("Y", 100.3, 20.1, 0.25, 250.0, [0, 60, 120], 20, 10, "A"))
    b = (track("X", 100.0, 20.0, 0.25, 70.0, [0], 30, 50, "B", day_offset=1.0)
         + track("Y", 100.3, 20.1, 0.25, 250.0, [0], 40, 60, "B", day_offset=1.0))
    links, parts = run(a, b)
    assert links_as_sets(links) == [(10, 11, 12, 30), (20, 21, 22, 40)]
    res = mm.evaluate_block(pd.concat([parts[0], parts[1]], ignore_index=True),
                            set(pd.concat([parts[2], parts[4]])["candid"]), parts[3], parts[5],
                            links, "A", "B")
    assert res["links_pure"] == 2 and res["links_wrong"] == 0 and res["linkable_recall"] == 1.0


def test_linker_never_reads_labels_and_is_deterministic():
    a = track("X", 100.0, 20.0, 0.25, 70.0, [0, 60, 120], 10, 1, "A")
    b = track("X", 100.0, 20.0, 0.25, 70.0, [0], 20, 50, "B", day_offset=1.0)
    a2 = [dict(r, truth_name="ZZZ", ssnamenr="ZZZ") for r in a]
    pd.testing.assert_frame_equal(run(a, b)[0], run(a2, b)[0])
    pd.testing.assert_frame_equal(run(a, b)[0], run(a, b)[0])


def test_blind_enforced():
    a = track("X", 100.0, 20.0, 0.25, 70.0, [0, 60], 10, 1, "A")
    fa = pd.DataFrame(a)
    with pytest.raises(ValueError):
        multinight.build_objects(fa, tracklets.link_night(hide_labels(fa)))


def test_objects_have_fitted_velocity():
    a = track("X", 100.0, 20.0, 0.25, 90.0, [0, 60, 120], 10, 1, "A")  # due east at 0.25 deg/day
    fa = pd.DataFrame(a)
    ca = hide_labels(fa)
    objs = multinight.build_objects(ca, tracklets.link_night(ca))
    o = objs.iloc[0]
    assert o["kind"] == "tracklet"
    assert o["vx"] == pytest.approx(0.25 * 3600.0, rel=0.02) and abs(o["vy"]) < 5.0


# ------------------------------------------------------------------ metrics
def test_link_classes_pure_wrong_unjudged():
    truth = pd.DataFrame([
        det(1, 0, 0, T0, 1, "A"), det(2, 0, 0, T0 + 1, 2, "A", "B"),
        det(3, 0, 0, T0, 1, "C"), det(4, 0, 0, T0 + 1, 2, "D", "B"),
        det(5, 0, 0, T0, 1), det(6, 0, 0, T0 + 1, 2, "E", "B")])
    links = pd.DataFrame([(0, 1, "A", "single", 0.1), (0, 2, "B", "single", 0.1),
                          (1, 3, "A", "single", 0.1), (1, 4, "B", "single", 0.1),
                          (2, 5, "A", "single", 0.1), (2, 6, "B", "single", 0.1)],
                         columns=["link_id", "candid", "side", "kind", "score"])
    cls = mm.classify_links(links, truth).set_index("link_id")["cls"].to_dict()
    assert cls == {0: "pure", 1: "wrong", 2: "unjudged"}
