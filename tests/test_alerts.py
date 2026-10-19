import io
import tarfile
from pathlib import Path

import fastavro
import pyarrow.parquet as pq
import pytest

from asteroid_tracker_agent.data import alerts

AVRO_SCHEMA = {
    "type": "record", "name": "alert",
    "fields": [
        {"name": "objectId", "type": "string"},
        {"name": "candid", "type": "long"},
        {"name": "candidate", "type": {"type": "record", "name": "candidate", "fields": [
            {"name": "jd", "type": "double"},
            {"name": "fid", "type": "int"},
            {"name": "ra", "type": "double"},
            {"name": "dec", "type": "double"},
            {"name": "magpsf", "type": "float"},
            {"name": "rb", "type": ["null", "float"], "default": None},
            {"name": "ssnamenr", "type": ["null", "string"], "default": None},
            {"name": "ssdistnr", "type": ["null", "float"], "default": None},
            {"name": "isdiffpos", "type": "string"},
        ]}},
        {"name": "prv_candidates", "type": ["null", {"type": "array", "items": "int"}],
         "default": None},
    ],
}


def _packet(i, ssname=None, pos="t", prv=None):
    return {"objectId": f"ZTF26abc{i:04d}", "candid": 1000 + i,
            "candidate": {"jd": 2461000.5 + i, "fid": 1, "ra": 10.0 + i, "dec": -5.0,
                          "magpsf": 19.5, "rb": 0.5 if i % 2 else None, "ssnamenr": ssname,
                          "ssdistnr": 1.5 if ssname else None, "isdiffpos": pos},
            "prv_candidates": prv}


def make_tar(path: Path, packets):
    with tarfile.open(path, "w:gz") as tf:
        for i, p in enumerate(packets):
            buf = io.BytesIO()
            fastavro.writer(buf, AVRO_SCHEMA, [p])
            info = tarfile.TarInfo(f"{p['candid']}.avro")
            info.size = buf.tell()
            buf.seek(0)
            tf.addfile(info, buf)
        junk = io.BytesIO(b"not an alert")
        info = tarfile.TarInfo("README.txt")
        info.size = junk.getbuffer().nbytes
        tf.addfile(info, junk)


@pytest.fixture
def tarball(tmp_path):
    path = tmp_path / "ztf_public_20260101.tar.gz"
    make_tar(path, [_packet(1, "13279"), _packet(2, "null", pos="f"), _packet(3, None, prv=[1, 2])])
    return path


def test_night_url_validates():
    assert alerts.night_url("20261017").endswith("/ztf_public_20261017.tar.gz")
    with pytest.raises(ValueError):
        alerts.night_url("2026-10-17")


def test_parse_index_sorts_and_dedupes():
    html = ('<td class="indexcolname"><a href="ztf_public_20260102.tar.gz">x</a></td>'
            '<td class="indexcollastmod">2026-01-02 07:00  </td><td class="indexcolsize">2.0G</td>'
            '<td class="indexcolname"><a href="ztf_public_20260101.tar.gz">x</a></td>'
            '<td class="indexcollastmod">2026-01-01 07:00  </td><td class="indexcolsize">74 </td>'
            '<td class="indexcolname"><a href="ztf_public_20260101.tar.gz">x</a></td>'
            '<td class="indexcollastmod">2026-01-01 07:00  </td><td class="indexcolsize">74 </td>')
    rows = alerts.parse_index(html)
    assert [r["night"] for r in rows] == ["20260101", "20260102"]
    assert rows[1]["size_text"] == "2.0G"


def test_iter_alerts_flattens_and_cleans(tarball):
    rows = list(alerts.iter_alerts(tarball))
    assert len(rows) == 3  # the README member is ignored
    r1, r2, r3 = rows
    assert r1["ssnamenr"] == "13279" and r1["isdiffpos"] is True and r1["n_prv_candidates"] == 0
    assert r2["ssnamenr"] is None  # the string "null" becomes a real None
    assert r2["isdiffpos"] is False
    assert r3["n_prv_candidates"] == 2
    assert r1["objectId"] == "ZTF26abc0001" and r1["candid"] == 1001
    assert r1["scorr"] is None  # fields absent from the packet become None, not errors


def test_iter_alerts_limit(tarball):
    assert len(list(alerts.iter_alerts(tarball, limit=2))) == 2


def test_alerts_to_parquet_roundtrip(tarball, tmp_path):
    out = tmp_path / "out" / "a.parquet"
    n = alerts.alerts_to_parquet(tarball, out, batch_size=2)  # forces two batches
    assert n == 3
    table = pq.read_table(out)
    assert table.schema == alerts.SCHEMA
    df = table.to_pandas()
    assert list(df["candid"]) == [1001, 1002, 1003]
    assert df["isdiffpos"].tolist() == [True, False, True]
    assert df["ssnamenr"].isna().tolist() == [False, True, True]


class _Resp:
    def __init__(self, content=b"", status=200, headers=None):
        self._content, self.status_code, self.headers = content, status, headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)

    def iter_content(self, chunk_size=1):
        for i in range(0, len(self._content), chunk_size):
            yield self._content[i:i + chunk_size]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _Session:
    def __init__(self, payload):
        self.payload, self.range_requests = payload, []

    def head(self, url, **kw):
        return _Resp(headers={"Content-Length": str(len(self.payload))})

    def get(self, url, headers=None, **kw):
        rng = (headers or {}).get("Range")
        self.range_requests.append(rng)
        if rng:
            start = int(rng.split("=")[1].split("-")[0])
            return _Resp(self.payload[start:], status=206)
        return _Resp(self.payload)


def test_download_fresh_resume_and_complete(tmp_path):
    payload = bytes(range(256)) * 10
    s = _Session(payload)
    p = alerts.download_night("20260101", tmp_path, session=s, chunk_size=100)
    assert p.read_bytes() == payload and s.range_requests == [None]

    p.write_bytes(payload[:1000])  # simulate an interrupted download
    s2 = _Session(payload)
    alerts.download_night("20260101", tmp_path, session=s2)
    assert p.read_bytes() == payload and s2.range_requests == ["bytes=1000-"]

    s3 = _Session(payload)  # already complete: no download request at all
    alerts.download_night("20260101", tmp_path, session=s3)
    assert s3.range_requests == []


def test_download_detects_size_mismatch(tmp_path):
    class Short(_Session):
        def get(self, url, headers=None, **kw):
            return _Resp(self.payload[:10])

    with pytest.raises(RuntimeError, match="expected"):
        alerts.download_night("20260101", tmp_path, session=Short(b"x" * 100))
