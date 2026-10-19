"""Timestamped snapshots of the live NEO Confirmation Page (NEOCP) and JPL Scout.

Why this exists: neither service publishes history (Scout ephemerides cover only +-30 days
and there is no public NEOCP archive), but the latency experiments need to know what was on
the NEOCP and when. Run `scripts/log_scout_snapshot.py` on a schedule and the history builds up.

MPC terms: NEOCP data are for personal use. Snapshots are written under data/ (gitignored);
do not redistribute them.
"""
from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import requests

from asteroid_tracker_agent import config

log = logging.getLogger(__name__)

SCOUT_URL = "https://ssd-api.jpl.nasa.gov/scout.api"
NEOCP_URL = "https://minorplanetcenter.net/iau/NEO/neocp.txt"


def utc_stamp(now: datetime | None = None) -> str:
    return (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")


def save_snapshots(out_dir: Path | None = None,
                   session: requests.Session | None = None,
                   now: datetime | None = None) -> dict[str, str | None]:
    """Fetch Scout (JSON) and the NEOCP list (text) once and save them with a UTC timestamp.

    A failure of one source does not stop the other.

    Returns:
        {"scout": path or None, "neocp": path or None}
    """
    out_dir = Path(out_dir) if out_dir else config.SNAPSHOT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    http = session or requests.Session()
    stamp = utc_stamp(now)
    result: dict[str, str | None] = {"scout": None, "neocp": None}

    try:
        resp = http.get(SCOUT_URL, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        path = out_dir / f"scout_{stamp}.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        result["scout"] = str(path)
    except Exception as exc:
        log.error("Scout snapshot failed: %s", exc)

    try:
        resp = http.get(NEOCP_URL, timeout=60)
        resp.raise_for_status()
        path = out_dir / f"neocp_{stamp}.txt"
        path.write_text(resp.text, encoding="utf-8")
        result["neocp"] = str(path)
    except Exception as exc:
        log.error("NEOCP snapshot failed: %s", exc)

    return result
