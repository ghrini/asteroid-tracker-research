from pathlib import Path

import pytest
from astropy.table import Table

from asteroid_tracker_agent import config
from asteroid_tracker_agent.interfaces.ztf_interface import ZTFInterface
from tests.conftest import FakeResponse, FakeSession

ROW = {"filefracday": 20260815499931, "field": 704, "ccdid": 12, "qid": 2,
       "filtercode": "zr", "obsjd": 2461268.0, "seeing": 1.7}


def make(tmp_path, handler=lambda url, params: FakeResponse()):
    session = FakeSession(handler)
    return ZTFInterface(data_dir=tmp_path, session=session), session


def test_filename_and_url_match_irsa_pattern(tmp_path):
    z, _ = make(tmp_path)
    assert z._construct_filename(ROW) == "ztf_20260815499931_000704_zr_c12_o_q2_sciimg.fits"
    assert z._construct_url(ROW) == (
        f"{config.IRSA_IBE_DATA}/2026/0815/499931/ztf_20260815499931_000704_zr_c12_o_q2_sciimg.fits")
    assert z._construct_filename(ROW, "scimrefdiffimg.fits.fz").endswith("_scimrefdiffimg.fits.fz")


def test_filter_falls_back_to_fid(tmp_path):
    z, _ = make(tmp_path)
    row = {k: v for k, v in ROW.items() if k != "filtercode"} | {"fid": 1}
    assert "_zg_" in z._construct_filename(row)


def test_incomplete_row_returns_none(tmp_path):
    z, _ = make(tmp_path)
    assert z._construct_filename({"field": 1}) is None
    assert z._construct_url({"field": 1}) is None


def test_query_recent_builds_public_window_and_filters(tmp_path):
    csv = ("obsjd,field,ccdid,qid,filtercode,filefracday,seeing\n"
           "2461000.5,100,1,1,zg,20260101123456,1.5\n"
           "2461000.7,101,1,1,zg,20260101234567,1.6\n")
    z, session = make(tmp_path, lambda url, params: FakeResponse(text=csv))
    rows = z.query_recent_data(lookback_days=3, seeing_limit=2.5, max_results=2)
    assert len(rows) == 2
    assert rows[0]["obsjd"] >= rows[1]["obsjd"]  # newest first
    where = session.calls[0][1]["WHERE"]
    assert "seeing<2.5" in where and "infobits=0" in where and "ccdid=1 AND qid=1" in where
    # window must end ~60 days in the past (public embargo), never at "now"
    upper = float(where.split("obsjd<")[1].split(" ")[0])
    assert abs((z._jd_now() - upper) - config.PUBLIC_EMBARGO_DAYS) < 0.1


def test_query_recent_returns_none_when_empty(tmp_path):
    z, _ = make(tmp_path, lambda url, params: FakeResponse(text=""))
    assert z.query_recent_data(lookback_days=2, seeing_limit=3.0, max_results=5) is None


def test_query_recent_stops_after_enough_rows(tmp_path):
    csv = "obsjd,field,ccdid,qid,filtercode,filefracday,seeing\n2461000.5,1,1,1,zg,1,1.0\n"
    z, session = make(tmp_path, lambda url, params: FakeResponse(text=csv))
    z.query_recent_data(lookback_days=30, seeing_limit=3.0, max_results=1)
    assert len(session.calls) == 1  # did not keep walking back


def test_resolve_designation(tmp_path):
    def handler(url, params):
        name = params["sstr"]
        if name == "Ceres":
            return FakeResponse(json_data={"object": {"des": "1"}})
        if name == "Ambiguous":
            return FakeResponse(json_data={"list": [{"name": "A"}, {"name": "B"}]})
        return FakeResponse(json_data={})

    z, _ = make(tmp_path, handler)
    assert z._resolve_designation("Ceres") == "1"
    with pytest.raises(ValueError, match="Ambiguous"):
        z._resolve_designation("Ambiguous")
    with pytest.raises(ValueError, match="Could not resolve"):
        z._resolve_designation("nothing")


def test_query_target_uses_most_with_designation_and_embargo(tmp_path, monkeypatch):
    from astroquery.ipac.irsa.most import Most
    captured = {}

    def fake_query(**kwargs):
        captured.update(kwargs)
        return Table({"obsjd": [2461200.1, 2461201.2], "field": [1, 2], "ccdid": [3, 4],
                      "qid": [1, 2], "filtercode": ["zg", "zr"],
                      "filefracday": [20260101100000, 20260102200000],
                      "ra_obj": [10.0, 11.0], "dec_obj": [-5.0, -4.0]})

    monkeypatch.setattr(Most, "query_object", staticmethod(fake_query))
    z, _ = make(tmp_path, lambda url, params: FakeResponse(json_data={"object": {"des": "1"}}))
    rows = z.query_target_data("Ceres", lookback_days=10, max_results=5)
    assert captured["obj_name"] == "1" and captured["catalog"] == "ztf"
    assert captured["obs_begin"] < captured["obs_end"]
    assert rows[0]["obsjd"] > rows[1]["obsjd"]
    assert rows[0]["_target_ra_deg"] == 11.0 and rows[0]["_target_designation"] == "1"
    assert z.get_last_rows() == rows


def test_query_target_none_when_most_empty(tmp_path, monkeypatch):
    from astroquery.ipac.irsa.most import Most
    monkeypatch.setattr(Most, "query_object", staticmethod(lambda **k: None))
    z, _ = make(tmp_path, lambda url, params: FakeResponse(json_data={"object": {"des": "1"}}))
    assert z.query_target_data("Ceres") is None


def test_summarize_rows_compacts_and_indexes():
    rows = [{"obsjd": 2461000.123456789, "field": 5, "junk": "x", "seeing": float("nan")}]
    out = ZTFInterface.summarize_rows(rows)
    assert out == [{"index": 0, "obsjd": 2461000.1235, "field": 5}]
    assert ZTFInterface.summarize_rows(None) == []


def test_download_writes_file_and_skips_existing(tmp_path):
    z, session = make(tmp_path, lambda url, params: FakeResponse(content=b"FITSDATA"))
    paths = z.download_selected_images([ROW], [0])
    assert len(paths) == 1 and Path(paths[0]).read_bytes() == b"FITSDATA"
    z.download_selected_images([ROW], [0])
    assert len(session.calls) == 1  # second call reused the file


def test_download_ignores_invalid_indices(tmp_path):
    z, session = make(tmp_path)
    assert z.download_selected_images([ROW], [5, -1]) == []
    assert z.download_selected_images([], [0]) == []
    assert session.calls == []


def test_download_cutout_sets_params_and_filename(tmp_path):
    z, session = make(tmp_path, lambda url, params: FakeResponse(content=b"x"))
    row = ROW | {"ra_obj": 10.5, "dec_obj": -3.25}
    paths = z.download_selected_images([row], [0], cutout_arcsec=157)
    params = session.calls[0][1]
    assert params["center"] == "10.5,-3.25" and params["size"] == "157arcsec"
    assert "_cutout157" in paths[0]


def test_download_cutout_without_position_is_skipped(tmp_path):
    z, session = make(tmp_path)
    assert z.download_selected_images([ROW], [0], cutout_arcsec=100) == []
    assert session.calls == []


def test_download_failure_leaves_no_partial_file(tmp_path):
    z, _ = make(tmp_path, lambda url, params: FakeResponse(status=500))
    assert z.download_selected_images([ROW], [0]) == []
    assert list(tmp_path.iterdir()) == []


def test_login_is_not_required(tmp_path):
    z, _ = make(tmp_path)
    assert "no login" in z.get_cookie_setup().lower()


@pytest.mark.live
def test_live_ibe_and_sbdb(tmp_path):
    z = ZTFInterface(data_dir=tmp_path)
    assert z._resolve_designation("Ceres") == "1"
    rows = z.query_recent_data(lookback_days=15, seeing_limit=3.0, max_results=3)
    assert rows and {"filefracday", "field", "ccdid", "qid"} <= set(rows[0])
