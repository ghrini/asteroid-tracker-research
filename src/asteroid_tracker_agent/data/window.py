"""The replay window: which nights, how they are split, and the alert-level truth table.

Window (chosen 2026-10-19): 10 consecutive full UTC nights, 2026-09-29 .. 2026-10-08, sizes
6.6-11 GB each; moon illumination falls from 0.92 to 0.07 across the window.

Splits are by NIGHT (never by alert, which would leak the same object into both sets) in
alternating two-night blocks. A first-half/second-half split would confound train/test with moon
brightness, which changes steadily; interleaved blocks keep both splits spanning bright and dark
moon, and two consecutive nights stay together so multi-night tracklets are intact.

Truth has three classes: known moving object, verified stationary (variable stars, etc.), and
unlabelled (everything else: new transients, artefacts, unnumbered or unknown movers). The
unlabelled class is never scored as negative. Evaluation is "hide and seek": the pipeline is not
given the ssnamenr label and must find the known movers among the candidates.

Truth (tier A, alert level): an alert is a *known moving object* if ZTF names a nearby object that
is a NUMBERED asteroid within 1.5" (ssdistnr <= 1, the column is rounded to whole arcsec) and the
detection is a positive difference. Verified against JPL Horizons on 2026-10-17: 50/50 within
0.65", median 0.24". Provisional designations are excluded (short arcs; not reliably verifiable).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from asteroid_tracker_agent.data.truth import is_numbered

WINDOW_NIGHTS = ["20260929", "20260930", "20261001", "20261002", "20261003",
                 "20261004", "20261005", "20261006", "20261007", "20261008"]

# Alternating two-night blocks: tune / test / tune / test / tune.
SPLITS = {
    "20260929": "tune", "20260930": "tune",
    "20261001": "test", "20261002": "test",
    "20261003": "tune", "20261004": "tune",
    "20261005": "test", "20261006": "test",
    "20261007": "tune", "20261008": "tune",
}

KNOWN_MAX_SSDISTNR = 1.0  # whole-arcsec rounding: 0 -> <0.5", 1 -> 0.5-1.5"
# Verified stationary: no solar-system name, at least 5 detections over at least 3 days at the
# same position (ZTF assigns an objectId by position, so a long history means it does not move).
STATIONARY_MIN_DETECTIONS = 5
STATIONARY_MIN_SPAN_DAYS = 3.0


def split_of(night: str) -> str:
    """'tune' or 'test'. Raises KeyError for nights outside the window (e.g. the spike night)."""
    return SPLITS[night]


def add_truth_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add truth_known (bool), truth_name (numbered-asteroid id or None) and truth_stationary (bool).

    Alerts that are neither known nor stationary are unlabelled (neither positive nor negative).
    """
    out = df.copy()
    numbered = out["ssnamenr"].map(is_numbered)
    known = (numbered & out["isdiffpos"].fillna(False).astype(bool)
             & (out["ssdistnr"].fillna(1e9) <= KNOWN_MAX_SSDISTNR))
    out["truth_known"] = known
    out["truth_name"] = out["ssnamenr"].where(known)
    span = out["jd"] - out["jdstarthist"]
    out["truth_stationary"] = (out["ssnamenr"].isna()
                               & (out["ndethist"].fillna(0) >= STATIONARY_MIN_DETECTIONS)
                               & (span.fillna(0) >= STATIONARY_MIN_SPAN_DAYS))
    return out


def load_night(night: str, data_dir: str | Path = "data/alerts") -> pd.DataFrame:
    """One night's alert table with `night`, `split` and truth columns added."""
    path = Path(data_dir) / f"ztf_alerts_{night}.parquet"
    raw = pd.read_parquet(path)
    # The archive occasionally publishes the same alert twice in one night (159 of 1.7M in the
    # 2026-09-29..10-08 window, all byte-identical rows); keep the first.
    df = add_truth_columns(raw.drop_duplicates(subset="candid", keep="first").reset_index(drop=True))
    df.attrs["duplicates_dropped"] = int(len(raw) - len(df))
    df.insert(0, "night", night)
    df.insert(1, "split", SPLITS.get(night, "dev"))  # nights outside the window are 'dev'
    return df


def load_window(nights: list[str] | None = None, data_dir: str | Path = "data/alerts") -> pd.DataFrame:
    return pd.concat([load_night(n, data_dir) for n in (nights or WINDOW_NIGHTS)],
                     ignore_index=True)


def sha256_file(path: str | Path, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(nights: list[str] | None = None, data_dir: str | Path = "data/alerts") -> dict:
    """Per-night record of what the replay data is, enough to detect silent changes.

    The tarballs are not hashed (tens of GB); their size is recorded instead and compared with
    the server's Content-Length at download time. The Parquet tables are hashed.
    """
    data_dir = Path(data_dir)
    manifest = {"window": nights or WINDOW_NIGHTS, "splits": SPLITS,
                "known_max_ssdistnr": KNOWN_MAX_SSDISTNR, "nights": {}}
    for night in manifest["window"]:
        table = data_dir / f"ztf_alerts_{night}.parquet"
        tar = data_dir / f"ztf_public_{night}.tar.gz"
        df = load_night(night, data_dir)
        known = df[df["truth_known"]]
        manifest["nights"][night] = {
            "split": df["split"].iloc[0],
            "tarball_bytes": tar.stat().st_size if tar.exists() else None,
            "parquet_sha256": sha256_file(table),
            "parquet_bytes": table.stat().st_size,
            "alerts": len(df),
            "duplicates_dropped": df.attrs.get("duplicates_dropped", 0),
            "objects": int(df["objectId"].nunique()),
            "jd_min": float(df["jd"].min()), "jd_max": float(df["jd"].max()),
            "known_alerts": len(known),
            "known_objects": int(known["truth_name"].nunique()),
            "stationary_alerts": int(df["truth_stationary"].sum()),
            "fields": int(df["field"].nunique()),
            "exposures_pid": int(df["pid"].nunique()),
        }
    return manifest


def write_manifest(path: str | Path = "data/manifest.json", **kwargs) -> dict:
    manifest = build_manifest(**kwargs)
    Path(path).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
