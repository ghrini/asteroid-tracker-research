"""ZTF public alert archive: list, download, parse to Parquet.

Archive: https://ztf.uw.edu/alerts/public/ (one ztf_public_YYYYMMDD.tar.gz per UTC night, each
holding one AVRO file per alert; ~2-11 GB per night, much of it image stamps). We keep only the
tabular candidate fields here (stamps are skipped to keep tables small); the original tarball
stays on disk if stamps are needed later.

Notes verified against real packets on 2026-10-19:
- `candidate.ssnamenr` / `ssdistnr` / `ssmagnr`: nearest known solar-system object from the MPC
  (name, distance in arcsec, predicted magnitude); None when nothing is nearby. This is a WEAK
  label (it says "a known object is close", not "this detection is that object").
- `isdiffpos` is the string 't'/'f' in the packets; converted to bool here.
"""
from __future__ import annotations

import io
import re
import tarfile
from collections.abc import Iterator
from pathlib import Path

import fastavro
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from asteroid_tracker_agent import config

ARCHIVE_URL = "https://ztf.uw.edu/alerts/public"

# (column, pyarrow type). Everything else in the 100+ candidate fields is dropped on purpose.
SCHEMA_FIELDS = [
    ("objectId", pa.string()), ("candid", pa.int64()),
    ("jd", pa.float64()), ("fid", pa.int32()), ("pid", pa.int64()), ("nid", pa.int32()),
    ("field", pa.int32()), ("rcid", pa.int32()), ("programid", pa.int32()),
    ("ra", pa.float64()), ("dec", pa.float64()),
    ("magpsf", pa.float64()), ("sigmapsf", pa.float64()), ("diffmaglim", pa.float64()),
    ("magap", pa.float64()), ("fwhm", pa.float64()), ("elong", pa.float64()),
    ("nbad", pa.int32()), ("nneg", pa.int32()), ("scorr", pa.float64()),
    ("rb", pa.float64()), ("drb", pa.float64()), ("classtar", pa.float64()),
    ("sgscore1", pa.float64()), ("distpsnr1", pa.float64()),
    ("magnr", pa.float64()), ("distnr", pa.float64()),
    ("ssdistnr", pa.float64()), ("ssmagnr", pa.float64()), ("ssnamenr", pa.string()),
    ("isdiffpos", pa.bool_()),
    ("ndethist", pa.int32()), ("ncovhist", pa.int32()), ("jdstarthist", pa.float64()),
    ("n_prv_candidates", pa.int32()),
]
SCHEMA = pa.schema(SCHEMA_FIELDS)
_TOP_LEVEL = {"objectId", "candid", "n_prv_candidates"}


def night_url(night: str) -> str:
    """URL of the nightly tarball for a UTC date given as YYYYMMDD."""
    if not re.fullmatch(r"\d{8}", night):
        raise ValueError(f"night must look like 20261017, got {night!r}")
    return f"{ARCHIVE_URL}/ztf_public_{night}.tar.gz"


def parse_index(html: str) -> list[dict]:
    """Parse the archive's directory listing into [{night, modified, size_text}] sorted by night."""
    rows = re.findall(
        r'<a href="ztf_public_(\d{8})\.tar\.gz">.*?indexcollastmod">([^<]*)</td>'
        r'<td class="indexcolsize">([^<]*)</td>', html, flags=re.DOTALL)
    uniq = {n: {"night": n, "modified": m.strip(), "size_text": s.strip()} for n, m, s in rows}
    return [uniq[k] for k in sorted(uniq)]


def list_nights(session: requests.Session | None = None) -> list[dict]:
    http = session or requests.Session()
    resp = http.get(f"{ARCHIVE_URL}/", timeout=60)
    resp.raise_for_status()
    return parse_index(resp.text)


def download_night(night: str, dest_dir: str | Path | None = None,
                   session: requests.Session | None = None, chunk_size: int = 1 << 20) -> Path:
    """Download one nightly tarball, resuming a partial file and verifying the final size.

    Returns the path. Raises RuntimeError if the final size does not match the server's.
    """
    http = session or requests.Session()
    dest_dir = Path(dest_dir) if dest_dir else config.DATA_DIR / "alerts"
    dest_dir.mkdir(parents=True, exist_ok=True)
    url = night_url(night)
    path = dest_dir / f"ztf_public_{night}.tar.gz"

    head = http.head(url, allow_redirects=True, timeout=60)
    head.raise_for_status()
    total = int(head.headers["Content-Length"])
    have = path.stat().st_size if path.exists() else 0
    if have == total:
        return path
    if have > total:  # corrupt/partial from something else: start over
        path.unlink()
        have = 0

    headers = {"Range": f"bytes={have}-"} if have else {}
    with http.get(url, headers=headers, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        mode = "ab" if (have and resp.status_code == 206) else "wb"
        with open(path, mode) as f:
            f.writelines(resp.iter_content(chunk_size=chunk_size))
    if path.stat().st_size != total:
        raise RuntimeError(f"{path.name}: size {path.stat().st_size} != expected {total}")
    return path


def _flatten(packet: dict) -> dict:
    cand = packet.get("candidate") or {}
    row = {"objectId": packet.get("objectId"), "candid": packet.get("candid"),
           "n_prv_candidates": len(packet.get("prv_candidates") or [])}
    for name, _ in SCHEMA_FIELDS:
        if name in _TOP_LEVEL:
            continue
        row[name] = cand.get(name)
    ssn = row.get("ssnamenr")
    if isinstance(ssn, str) and ssn.strip().lower() in ("", "null", "none"):
        row["ssnamenr"] = None
    pos = row.get("isdiffpos")
    row["isdiffpos"] = None if pos is None else str(pos).lower() in ("t", "1", "true")
    return row


def iter_alerts(tar_path: str | Path, limit: int | None = None) -> Iterator[dict]:
    """Stream flattened alert rows (no image stamps) out of a nightly tarball."""
    count = 0
    with tarfile.open(tar_path, "r|gz") as tf:
        for member in tf:
            if not member.isfile() or not member.name.endswith(".avro"):
                continue
            data = tf.extractfile(member).read()
            for packet in fastavro.reader(io.BytesIO(data)):
                yield _flatten(packet)
                count += 1
                if limit is not None and count >= limit:
                    return


def alerts_to_parquet(tar_path: str | Path, out_path: str | Path, batch_size: int = 50_000,
                      limit: int | None = None) -> int:
    """Convert a nightly tarball to one Parquet file. Returns the number of alerts written."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    batch: list[dict] = []
    with pq.ParquetWriter(out_path, SCHEMA, compression="zstd") as writer:
        for row in iter_alerts(tar_path, limit=limit):
            batch.append(row)
            if len(batch) >= batch_size:
                writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
                written += len(batch)
                batch = []
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
            written += len(batch)
    return written
