import numpy as np
import pandas as pd
import pytest

from asteroid_tracker_agent.data import alerts, window
from asteroid_tracker_agent.data import injection as inj

NIGHTS = ("20260929", "20260930")
BOX_RA, BOX_DEC, HALF = 100.0, 20.0, 0.4  # degrees on the sky


def toy_window(seed=0, per_exposure=400):
    """One field/quadrant observed in 2 exposures on each of 2 nights, alerts filling a box."""
    rng = np.random.default_rng(seed)
    exposures = [(1, NIGHTS[0], 2461000.60), (2, NIGHTS[0], 2461000.62),
                 (3, NIGHTS[1], 2461001.60), (4, NIGHTS[1], 2461001.62)]
    frames = []
    for pid, night, jd in exposures:
        n = per_exposure
        df = pd.DataFrame({name: np.nan for name, _ in alerts.SCHEMA_FIELDS}, index=range(n))
        df["objectId"] = [f"ZTF{pid}_{i}" for i in range(n)]
        df["candid"] = pid * 10_000 + np.arange(n)
        df["pid"], df["field"], df["rcid"], df["fid"], df["programid"] = pid, 1, 0, 2, 1
        df["jd"], df["diffmaglim"], df["fwhm"] = jd, 20.5, 2.2
        dx = rng.uniform(-HALF, HALF, n)
        df["ra"] = BOX_RA + dx / np.cos(np.radians(BOX_DEC))
        df["dec"] = BOX_DEC + rng.uniform(-HALF, HALF, n)
        df["magpsf"] = rng.uniform(17, 20.5, n)
        for c in inj.COPY_COLUMNS:
            if c not in ("fwhm",):
                df[c] = rng.uniform(0.5, 1.0, n)
        df["ssnamenr"] = [str(i + 1) if i < n // 2 else None for i in range(n)]  # half are "known"
        df["ssdistnr"] = np.where(df["ssnamenr"].notna(), 0.0, np.nan)
        df["isdiffpos"], df["ndethist"], df["jdstarthist"] = True, 1, jd
        df.insert(0, "night", night)
        frames.append(df)
    out = window.add_truth_columns(pd.concat(frames, ignore_index=True))
    out.insert(1, "split", out["night"].map(lambda n: window.SPLITS.get(n, "dev")))
    return out


@pytest.fixture(scope="module")
def tw():
    return toy_window()


def test_move_on_sphere():
    ra, dec = inj.move_on_sphere(10.0, 0.0, 0.0, 1.0)
    assert (float(ra), float(dec)) == pytest.approx((10.0, 1.0), abs=1e-9)
    ra, dec = inj.move_on_sphere(10.0, 60.0, 90.0, 1.0)  # due east: ~1 deg on the sky
    assert ((ra - 10) * np.cos(np.radians(60))) == pytest.approx(1.0, rel=2e-2)
    ra, dec = inj.move_on_sphere(359.9, 0.0, 90.0, 0.2)  # wraps through RA = 0
    assert 0 <= ra < 360 and ra == pytest.approx(0.1, abs=1e-6)


def test_detection_probability_and_trailing():
    assert inj.detection_probability(20.5, 0.0, 20.5) == pytest.approx(0.5)
    assert inj.detection_probability(19.0, 0.0, 20.5) > 0.99
    assert inj.detection_probability(22.0, 0.0, 20.5) < 0.01
    loss = inj.trail_loss_mag(np.array([0.0, 1.0, 3.0, 10.0]), 2.3)
    assert loss[0] == 0 and np.all(np.diff(loss) > 0)


def test_quadrant_box_recovers_the_true_box(tw):
    boxes = inj.quadrant_boxes(tw, min_alerts=200)
    assert len(boxes) == 1
    b = boxes.iloc[0]
    assert b["hw"] == pytest.approx(HALF, rel=0.05) and b["hh"] == pytest.approx(HALF, rel=0.05)
    assert b["dec_c"] + b["eta_c"] == pytest.approx(BOX_DEC, abs=0.03)


def test_inside_boxes_aligns_rows(tw):
    b = inj.quadrant_boxes(tw).iloc[[0, 0]].reset_index(drop=True)
    inside = inj.inside_boxes(np.array([BOX_RA, BOX_RA + 5]), np.array([BOX_DEC, BOX_DEC]), b)
    assert inside.tolist() == [True, False]


def test_exposure_catalog_has_one_row_per_pid(tw):
    cat = inj.exposure_catalog(tw)
    assert sorted(cat["pid"]) == [1, 2, 3, 4] and (cat["diffmaglim"] == 20.5).all()


def gen(tw, seed=0, **kw):
    return inj.generate_injection(tw, seed=seed, per_cell=6, blocks=[NIGHTS], **kw)


def test_generation_is_deterministic(tw):
    a1, o1 = gen(tw, seed=3, rates=(0.2,), mags=(19.0,))
    a2, o2 = gen(tw, seed=3, rates=(0.2,), mags=(19.0,))
    pd.testing.assert_frame_equal(a1, a2)
    pd.testing.assert_frame_equal(o1, o2)
    a3, _ = gen(tw, seed=4, rates=(0.2,), mags=(19.0,))
    assert not a1["ra"].equals(a3["ra"])


def test_synthetic_alerts_are_wellformed(tw):
    a, o = gen(tw, rates=(0.2, 1.0), mags=(19.0, 20.0))
    assert len(o) == 2 * 2 * 6 and len(a) > 0
    assert a["synthetic"].all() and a["candid"].is_unique and (a["candid"] >= inj.SYN_CANDID_BASE).all()
    assert a["candid"].max() < 9.22e18  # fits int64
    assert a["ssnamenr"].isna().all() and (a["ndethist"] == 1).all() and not a["truth_known"].any()
    assert set(a["night"]) <= set(NIGHTS) and set(a["pid"]) <= {1, 2, 3, 4}
    assert list(a.columns[:len(tw.columns)]) == list(tw.columns)
    # every synthetic alert lies inside its quadrant box (up to astrometric noise)
    boxes = inj.quadrant_boxes(tw)
    merged = a.merge(boxes, on=["field", "rcid"])
    pad = 5e-3
    assert (np.abs(merged["dec"] - (merged["dec_c"] + merged["eta_c"])) <= merged["hh"] + pad).all()


def test_counts_match_and_brightness_matters(tw):
    a, o = gen(tw, rates=(0.2,), mags=(18.0, 22.0))
    assert o["n_detections"].sum() == len(a)
    assert (a.groupby("syn_id").size().reindex(o["syn_id"]).fillna(0).to_numpy()
            == o["n_detections"].to_numpy()).all()
    bright = o[o["mag"] == 18.0]["n_detections"].sum()
    faint = o[o["mag"] == 22.0]["n_detections"].sum()
    assert bright > 0 and faint == 0  # 1.5 mag below the limit: essentially never detected


def test_fast_objects_leave_the_field(tw):
    _, o = gen(tw, rates=(0.2, 30.0), mags=(19.0,))
    slow = o[o["rate"] == 0.2]["n_exposures_covered"].mean()
    fast = o[o["rate"] == 30.0]["n_exposures_covered"].mean()
    assert slow > fast  # 30 deg/day crosses a 0.8 deg quadrant within ~40 minutes


def test_objects_exist_on_both_nights_of_the_block(tw):
    a, o = gen(tw, rates=(0.2,), mags=(18.0,))
    assert set(a["night"]) == set(NIGHTS)  # anchors are spread over both nights, motion runs both ways
    assert (o["n_nights_detected"] == 2).any()


def test_rows_stay_in_their_block(tw):
    a, o = gen(tw, rates=(0.2,), mags=(19.0,))
    assert set(o["block"]) == {NIGHTS[0]} and set(a["night"]) <= set(NIGHTS)


def test_with_injection_flags_real_rows(tw):
    a, _ = gen(tw, rates=(0.2,), mags=(19.0,))
    both = inj.with_injection(tw, a)
    assert len(both) == len(tw) + len(a)
    assert (~both["synthetic"].iloc[:len(tw)].astype(bool)).all() and both["synthetic"].iloc[len(tw):].all()
    assert both["syn_id"].iloc[:len(tw)].isna().all()


def test_efficiency_scales_detections(tw):
    _, full = gen(tw, rates=(0.2,), mags=(19.0,), efficiency=1.0)
    _, none = gen(tw, rates=(0.2,), mags=(19.0,), efficiency=0.0)
    _, half = gen(tw, rates=(0.2,), mags=(19.0,), efficiency=0.5)
    assert none["n_detections"].sum() == 0
    assert 0 < half["n_detections"].sum() < full["n_detections"].sum()
