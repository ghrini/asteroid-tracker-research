import json

import pandas as pd
import pytest

from asteroid_tracker_agent.data import window


def make_df(n=6):
    return pd.DataFrame({
        "objectId": [f"ZTF{i}" for i in range(n)],
        "candid": range(n), "pid": [10, 10, 11, 11, 12, 12][:n],
        "jd": [2461000.5 + i / 100 for i in range(n)], "field": [1, 1, 2, 2, 3, 3][:n],
        "ssnamenr": ["1", "2", "2017DB37", None, "3", "4"][:n],
        "ssdistnr": [0.0, 1.0, 0.0, None, 0.0, 9.0][:n],
        "isdiffpos": [True, True, True, True, False, True][:n],
        "ndethist": [1, 1, 2, 800, 1, 9][:n],
        "jdstarthist": [2461000.5, 2461000.5, 2461000.5, 2458000.5, 2461000.5, 2460000.5][:n],
    })


def test_window_has_ten_consecutive_nights_and_all_are_split():
    assert len(window.WINDOW_NIGHTS) == 10
    assert set(window.WINDOW_NIGHTS) == set(window.SPLITS)
    assert set(window.SPLITS.values()) == {"tune", "test"}


def test_splits_are_two_night_blocks_and_interleaved():
    seq = [window.SPLITS[n] for n in window.WINDOW_NIGHTS]
    assert seq == ["tune", "tune", "test", "test", "tune", "tune", "test", "test", "tune", "tune"]
    assert window.split_of("20261001") == "test"
    with pytest.raises(KeyError):
        window.split_of("20261017")  # the spike night is not in the window


def test_truth_requires_numbered_positive_and_close():
    out = window.add_truth_columns(make_df())
    assert out["truth_known"].tolist() == [True, True, False, False, False, False]
    # provisional (row 2), no name (3), negative detection (4), too far (5) are all excluded
    assert out["truth_name"].tolist()[:2] == ["1", "2"]
    assert out["truth_name"].isna().tolist() == [False, False, True, True, True, True]


def test_truth_does_not_mutate_input():
    df = make_df()
    window.add_truth_columns(df)
    assert "truth_known" not in df.columns


def test_load_night_adds_night_split_and_dev_for_unknown_nights(tmp_path):
    for night in ("20260929", "20261017"):
        make_df().to_parquet(tmp_path / f"ztf_alerts_{night}.parquet")
    a = window.load_night("20260929", tmp_path)
    b = window.load_night("20261017", tmp_path)
    assert a["split"].iloc[0] == "tune" and a["night"].iloc[0] == "20260929"
    assert b["split"].iloc[0] == "dev"


def test_manifest_records_counts_and_hash(tmp_path):
    for night in window.WINDOW_NIGHTS[:2]:
        make_df().to_parquet(tmp_path / f"ztf_alerts_{night}.parquet")
    path = tmp_path / "manifest.json"
    m = window.write_manifest(path, nights=window.WINDOW_NIGHTS[:2], data_dir=tmp_path)
    rec = m["nights"]["20260929"]
    assert rec["alerts"] == 6 and rec["known_alerts"] == 2 and rec["known_objects"] == 2
    assert rec["exposures_pid"] == 3 and rec["tarball_bytes"] is None
    assert len(rec["parquet_sha256"]) == 64
    assert json.loads(path.read_text(encoding="utf-8"))["window"] == window.WINDOW_NIGHTS[:2]
    # hash changes when the file changes
    make_df(4).to_parquet(tmp_path / "ztf_alerts_20260929.parquet")
    assert window.build_manifest(window.WINDOW_NIGHTS[:2], tmp_path)["nights"]["20260929"][
        "parquet_sha256"] != rec["parquet_sha256"]


def test_stationary_label_needs_no_name_long_history_and_many_detections():
    df = make_df()
    out = window.add_truth_columns(df)
    # row 3: no name, 800 detections over years -> stationary. Row 5 has a name -> never stationary.
    assert out["truth_stationary"].tolist() == [False, False, False, True, False, False]
    # a named asteroid that happens to sit on a variable star must not become a negative
    df.loc[0, "ndethist"] = 50
    df.loc[0, "jdstarthist"] = 2455000.5
    assert not window.add_truth_columns(df)["truth_stationary"].iloc[0]
    # many detections but all within one night: not (yet) proven stationary
    df2 = make_df()
    df2.loc[3, "jdstarthist"] = df2.loc[3, "jd"] - 0.2
    assert not window.add_truth_columns(df2)["truth_stationary"].iloc[3]


def test_classes_are_mutually_exclusive():
    out = window.add_truth_columns(make_df())
    assert not (out["truth_known"] & out["truth_stationary"]).any()


def test_duplicate_alerts_are_dropped_and_counted(tmp_path):
    df = make_df()
    pd.concat([df, df.iloc[[0, 1]]], ignore_index=True).to_parquet(
        tmp_path / "ztf_alerts_20260929.parquet")
    out = window.load_night("20260929", tmp_path)
    assert len(out) == 6 and out["candid"].is_unique
    assert out.attrs["duplicates_dropped"] == 2
    m = window.build_manifest(["20260929"], tmp_path)
    assert m["nights"]["20260929"]["duplicates_dropped"] == 2 and m["nights"]["20260929"]["alerts"] == 6
