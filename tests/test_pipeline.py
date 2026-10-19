import numpy as np
import pandas as pd
import pytest

from asteroid_tracker_agent.eval import tracklet_metrics as tm
from asteroid_tracker_agent.pipeline import candidates, tracklets
from asteroid_tracker_agent.pipeline.blind import assert_blind, hide_labels

T0 = 2461000.6


def alert(candid, ra, dec, jd, pid, drb=0.99, ndethist=1, name=None, stationary=False, magpsf=19.0):
    return {"candid": candid, "ra": ra, "dec": dec, "jd": jd, "pid": pid, "drb": drb, "rb": 0.8,
            "ndethist": ndethist, "isdiffpos": True, "ssnamenr": name, "ssdistnr": 0.0 if name else np.nan,
            "ssmagnr": np.nan, "magpsf": magpsf, "night": "20260929", "split": "tune",
            "truth_known": name is not None, "truth_name": name, "truth_stationary": stationary}


def mover(name, ra0, dec0, rate_deg_day, pa_deg, times_min, base_candid, base_pid):
    rows = []
    for n, t in enumerate(times_min):
        d = rate_deg_day * t / 1440.0
        ra = ra0 + d * np.sin(np.radians(pa_deg)) / np.cos(np.radians(dec0))
        dec = dec0 + d * np.cos(np.radians(pa_deg))
        rows.append(alert(base_candid + n, ra, dec, T0 + t / 1440.0, base_pid + n, name=name))
    return rows


def frame(rows):
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ blind
def test_hide_labels_removes_every_label_column():
    df = frame([alert(1, 10, 10, T0, 1, name="5")]).assign(syn_id=1, synthetic=False)
    blind = hide_labels(df)
    assert not ({"ssnamenr", "ssdistnr", "ssmagnr", "synthetic", "syn_id", "truth_known",
                 "truth_name", "truth_stationary"} & set(blind.columns))
    assert {"candid", "ra", "dec", "jd", "pid", "drb", "ndethist", "night", "split"} <= set(blind.columns)
    assert "ssnamenr" in df.columns  # input untouched
    assert_blind(blind)


def test_assert_blind_raises_on_leaks():
    df = frame([alert(1, 10, 10, T0, 1)])
    with pytest.raises(ValueError, match="label columns"):
        assert_blind(df)
    with pytest.raises(ValueError):
        candidates.select_candidates(df)
    with pytest.raises(ValueError):
        tracklets.link_night(df)


# ------------------------------------------------------------------ candidates
def test_candidate_rules():
    rows = [alert(1, 1, 1, T0, 1), alert(2, 1, 1, T0, 1, drb=0.2), alert(3, 1, 1, T0, 1, ndethist=500),
            alert(4, 1, 1, T0, 1, ndethist=5), alert(5, 1, 1, T0, 1, ndethist=6)]
    df = frame(rows)
    df.loc[3, "isdiffpos"] = False
    out = candidates.select_candidates(hide_labels(df))
    assert set(out["candid"]) == {1}  # low drb, long history, negative detection, ndethist 6 rejected


def test_candidate_falls_back_to_rb_when_drb_missing():
    df = frame([alert(1, 1, 1, T0, 1)])
    df["drb"] = np.nan
    df["rb"] = 0.9
    assert len(candidates.select_candidates(hide_labels(df))) == 1
    df["rb"] = 0.2
    assert len(candidates.select_candidates(hide_labels(df))) == 0


# ------------------------------------------------------------------ linking
def link(rows, **kw):
    return tracklets.link_night(hide_labels(frame(rows)), **kw)


def tracks_by_name(members, rows):
    name = {r["candid"]: r["truth_name"] for r in rows}
    return {tuple(sorted(name[c] or "" for c in g["candid"])): g["kind"].iloc[0]
            for _, g in members.groupby("tracklet_id")}


def test_three_exposure_mover_becomes_one_triple():
    rows = mover("A", 100.0, 20.0, 0.25, 70.0, [0, 60, 120], 10, 1)
    m = link(rows)
    assert m["tracklet_id"].nunique() == 1 and m["kind"].iloc[0] == "triple" and len(m) == 3


def test_two_exposure_mover_becomes_pair():
    rows = mover("A", 100.0, 20.0, 0.25, 10.0, [0, 60], 10, 1)
    m = link(rows)
    assert m["kind"].tolist() == ["pair", "pair"]


def test_four_exposures_extend_into_a_chain():
    rows = mover("A", 100.0, 20.0, 0.3, 200.0, [0, 45, 90, 135], 10, 1)
    m = link(rows)
    assert m["tracklet_id"].nunique() == 1 and len(m) == 4 and m["kind"].iloc[0] == "chain"


def test_separate_movers_are_kept_apart():
    rows = (mover("A", 100.0, 20.0, 0.25, 70.0, [0, 60, 120], 10, 1)
            + mover("B", 100.05, 20.02, 0.25, 250.0, [0, 60, 120], 20, 1))  # opposite directions, close
    m = link(rows)
    t = tracks_by_name(m, rows)
    assert set(t) == {("A", "A", "A"), ("B", "B", "B")}


def test_stationary_pairs_are_not_linked():
    rows = [alert(1, 100.0, 20.0, T0, 1), alert(2, 100.0, 20.0, T0 + 1 / 24, 2)]
    assert link(rows).empty


def test_displacement_below_minimum_is_not_a_pair():
    # 1.5 arcsec in 6 minutes: speed is plausible (0.15 deg/day) but the move is within noise
    d = 1.5 / 3600
    rows = [alert(1, 100.0, 20.0, T0, 1), alert(2, 100.0, 20.0 + d, T0 + 6 / 1440, 2)]
    assert link(rows, sep_min_arcsec=2.0).empty
    assert not link(rows, sep_min_arcsec=1.0).empty


def test_time_gap_window():
    rows = mover("A", 100.0, 20.0, 0.25, 90.0, [0, 400], 10, 1)  # 400 min apart
    assert link(rows).empty
    assert not link(rows, dt_max=500.0, rate_max=2.0).empty
    rows2 = mover("A", 100.0, 20.0, 5.0, 90.0, [0, 60], 10, 1)  # 5 deg/day: too fast
    assert link(rows2).empty


def test_same_exposure_detections_are_never_linked():
    rows = [alert(1, 100.0, 20.0, T0, 7), alert(2, 100.01, 20.0, T0 + 20 / 1440, 7)]
    assert link(rows).empty  # same pid


def test_each_detection_is_in_at_most_one_tracklet():
    rows = []
    rng = np.random.default_rng(1)
    for n in range(30):
        rows += mover(f"M{n}", rng.uniform(100, 101), rng.uniform(20, 21), rng.uniform(0.05, 0.4),
                      rng.uniform(0, 360), [0, 60, 120], 100 * (n + 1), 1)
    m = link(rows)
    assert m["candid"].is_unique


def test_pairs_can_be_disabled():
    rows = mover("A", 100.0, 20.0, 0.25, 10.0, [0, 60], 10, 1)
    assert link(rows, use_pairs=False).empty


def test_linking_is_deterministic():
    rows = []
    rng = np.random.default_rng(5)
    for n in range(40):
        rows += mover(f"M{n}", rng.uniform(100, 100.5), rng.uniform(20, 20.5), 0.2, rng.uniform(0, 360),
                      [0, 60, 120], 100 * (n + 1), 1)
    a, b = link(rows), link(rows)
    pd.testing.assert_frame_equal(a, b)


def test_linker_never_reads_labels():
    # identical geometry, different (hidden) names -> identical tracklets
    r1 = mover("A", 100.0, 20.0, 0.25, 70.0, [0, 60, 120], 10, 1)
    r2 = mover("ZZZ", 100.0, 20.0, 0.25, 70.0, [0, 60, 120], 10, 1)
    pd.testing.assert_frame_equal(link(r1), link(r2))


# ------------------------------------------------------------------ metrics
def make_members(assign):
    """assign: {tracklet_id: [candids]} -> members frame."""
    rows = [(t, c, len(cs), "pair" if len(cs) == 2 else "triple")
            for t, cs in assign.items() for c in cs]
    return pd.DataFrame(rows, columns=["tracklet_id", "candid", "n_det", "kind"])


def test_tracklet_classes():
    truth = frame([
        alert(1, 0, 0, T0, 1, name="A"), alert(2, 0, 0, T0, 2, name="A"),            # pure A
        alert(3, 0, 0, T0, 1, name="A"), alert(4, 0, 0, T0, 2, name="B"),            # wrong (two objects)
        alert(5, 0, 0, T0, 1, name="C"), alert(6, 0, 0, T0, 2),                      # one_known
        alert(7, 0, 0, T0, 1), alert(8, 0, 0, T0, 2),                                # unlabelled
        alert(9, 0, 0, T0, 1, name="D"), alert(10, 0, 0, T0, 2, stationary=True),    # wrong (stationary)
    ])
    members = make_members({1: [1, 2], 2: [3, 4], 3: [5, 6], 4: [7, 8], 5: [9, 10]})
    cls = tm.classify_tracklets(members, truth).set_index("tracklet_id")["cls"].to_dict()
    assert cls == {1: "pure", 2: "wrong", 3: "one_known", 4: "unlabelled", 5: "wrong"}


def test_evaluate_night_end_to_end_on_a_toy_sky():
    a = mover("A", 100.0, 20.0, 0.25, 70.0, [0, 60, 120], 10, 1)       # found as a triple
    b = mover("B", 101.0, 21.0, 0.25, 10.0, [0, 60], 20, 1)            # found as a pair
    c = mover("C", 102.0, 22.0, 0.25, 10.0, [0], 30, 1)                # one exposure: not findable
    d = mover("D", 103.0, 23.0, 0.25, 10.0, [0, 60], 40, 1)            # will be dropped by candidate filter
    for r in d:
        r["drb"] = 0.1
    stat = [alert(50 + n, 110.0, 30.0, T0 + n / 24, 1 + n, ndethist=500, stationary=True) for n in range(2)]
    night = frame(a + b + c + d + stat)
    cands = candidates.select_candidates(hide_labels(night))
    members = tracklets.link_night(cands)
    res = tm.evaluate_night(night, set(cands["candid"]), members)
    s = res["summary"]
    assert s["findable_object_nights"] == 2            # A and B (C has one exposure, D was filtered)
    assert s["findable_object_nights_before_filter"] == 3  # A, B and D could be linked in principle
    assert s["recovered_object_nights"] == 2 and s["object_recall"] == 1.0
    assert s["purity"] == 1.0 and s["tracklets_wrong"] == 0
    assert s["stationary_in_candidates"] == 0 and s["known_in_candidates"] == 6
    assert s["alert_recall_all"] == pytest.approx(5 / 6)  # C's single alert can never be linked


def test_wrong_tracklet_lowers_purity_and_unlabelled_is_not_counted_wrong():
    # A and B cross: a deliberately bad link is injected by hand
    truth = frame([alert(1, 0, 0, T0, 1, name="A"), alert(2, 0, 0, T0, 2, name="A"),
                   alert(3, 0, 0, T0, 1, name="B"), alert(4, 0, 0, T0, 2, name="C"),
                   alert(5, 0, 0, T0, 1), alert(6, 0, 0, T0, 2)])
    members = make_members({1: [1, 2], 2: [3, 4], 3: [5, 6]})
    res = tm.evaluate_night(truth, set(truth["candid"]), members)["summary"]
    assert res["tracklets_pure"] == 1 and res["tracklets_wrong"] == 1 and res["tracklets_unlabelled"] == 1
    assert res["purity"] == 0.5  # the unlabelled tracklet is excluded from the denominator


def test_bootstrap_ci_brackets_the_mean():
    vals = np.array([1] * 90 + [0] * 10, float)
    mean, lo, hi = tm.bootstrap_ci(vals, n_boot=500, seed=1)
    assert mean == pytest.approx(0.9) and lo < 0.9 < hi and hi - lo < 0.15
    assert all(np.isnan(x) for x in tm.bootstrap_ci(np.array([])))
