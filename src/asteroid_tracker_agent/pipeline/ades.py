"""Stage 4: ADES observation reports (PSV format) and a local format checker.

ADES (Astrometry Data Exchange Standard, IAU) is the MPC's observation format. This module writes
the pipe-separated (PSV) form for tracklets and checks it against the format rules visible in the
official examples (github.com/IAU-ADES/ADES-Master/tests/input): header blocks, required columns,
time and angle formats.

STATUS: a format writer and checker for offline testing. It does NOT submit anything and has not
been run against the MPC's own validator or test endpoint. Values that the ZTF alert stream does not
provide are explicit placeholders and must be replaced before any real use:
- rmsRA / rmsDec: the alert has no astrometric uncertainty; a configurable placeholder is used.
- astCat: the astrometric reference catalogue of ZTF alerts has not been verified; "Gaia2" is an
  assumption.
- The observatory code, and the submitter/observer/measurer names, are supplied by the caller. For a
  real submission they must be the real observer's; an automated pipeline's use of the ADES
  observer fields needs to be checked with the MPC first.
"""
from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta

import pandas as pd

from asteroid_tracker_agent.pipeline.blind import assert_blind

VERSION = "2022"
COLUMNS = ["trkSub", "mode", "stn", "obsTime", "ra", "dec", "rmsRA", "rmsDec", "astCat",
           "mag", "rmsMag", "band", "photCat"]
REQUIRED = ["mode", "stn", "obsTime", "ra", "dec", "rmsRA", "rmsDec", "astCat"]
ID_COLUMNS = ("permID", "provID", "trkSub")
BAND_BY_FID = {1: "g", 2: "r", 3: "i"}  # ZTF filters (ADES band codes for Sloan-type bands)
TIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z$")
HEADER_BLOCKS = ("observatory", "submitter", "observers", "measurers")


def jd_to_iso(jd: float) -> str:
    """Julian date -> ADES UTC time string, rounded to the nearest millisecond (carrying into the
    next second when needed, so 29.9996 s becomes 30.000, not 29.999)."""
    ms = round((float(jd) - 2440587.5) * 86400000.0)
    t = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(milliseconds=ms)
    return t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{t.microsecond // 1000:03d}Z"


def tracklet_rows(cands: pd.DataFrame, members: pd.DataFrame, stn: str,
                  rms_arcsec: float = 0.5, ast_cat: str = "Gaia2", mode: str = "CCD",
                  trk_prefix: str = "T") -> pd.DataFrame:
    """One ADES row per detection of every tracklet. `cands` must be blind (no labels)."""
    assert_blind(cands)
    m = members.merge(cands[["candid", "jd", "ra", "dec", "magpsf", "sigmapsf", "fid"]], on="candid")
    m = m.sort_values(["tracklet_id", "jd"]).reset_index(drop=True)
    return pd.DataFrame({
        "trkSub": [f"{trk_prefix}{int(t):06d}" for t in m["tracklet_id"]],
        "mode": mode, "stn": stn, "obsTime": [jd_to_iso(j) for j in m["jd"]],
        "ra": m["ra"].round(7), "dec": m["dec"].round(7),
        "rmsRA": rms_arcsec, "rmsDec": rms_arcsec, "astCat": ast_cat,
        "mag": m["magpsf"].round(2), "rmsMag": m["sigmapsf"].round(2),
        "band": m["fid"].map(BAND_BY_FID), "photCat": "",
    })[COLUMNS]


def to_psv(rows: pd.DataFrame, mpc_code: str, submitter: str, observers: str, measurers: str,
           observatory_name: str = "", comment_lines: tuple = ()) -> str:
    """Render header blocks and aligned PSV rows. Empty optional values are left blank."""
    lines = [f"# version={VERSION}", "# observatory", f"! mpcCode {mpc_code}"]
    if observatory_name:
        lines.append(f"! name {observatory_name}")
    for block, name in (("submitter", submitter), ("observers", observers), ("measurers", measurers)):
        lines += [f"# {block}", f"! name {name}"]
    if comment_lines:
        lines.append("# comment")
        lines += [f"! line {c}" for c in comment_lines]
    cols = [c for c in ("permID", "provID", *COLUMNS) if c in rows.columns]
    text = rows[cols].astype(str).replace({"nan": "", "None": ""})
    widths = {c: max(len(c), int(text[c].str.len().max()) if len(text) else 0) for c in cols}
    lines.append("|".join(c.ljust(widths[c]) for c in cols))
    for _, r in text.iterrows():
        lines.append("|".join(str(r[c]).ljust(widths[c]) for c in cols))
    return "\n".join(lines) + "\n"


def validate_psv(text: str) -> list[str]:
    """Return a list of problems (empty if the text passes the local checks)."""
    errors: list[str] = []
    lines = [ln.rstrip("\n") for ln in text.splitlines() if ln.strip()]
    if not lines or not re.match(r"^# version=\d{4}$", lines[0]):
        errors.append("first line must be '# version=YYYY'")
    blocks = {ln[2:].strip() for ln in lines if ln.startswith("# ") and "=" not in ln}
    for b in HEADER_BLOCKS:
        if b not in blocks:
            errors.append(f"missing header block '# {b}'")
    if "! mpcCode" not in text:
        errors.append("observatory block needs '! mpcCode <code>'")
    header_idx = next((i for i, ln in enumerate(lines) if not ln.startswith(("#", "!"))), None)
    if header_idx is None:
        return errors + ["no column header / data rows"]
    cols = [c.strip() for c in lines[header_idx].split("|")]
    if not any(c in cols for c in ID_COLUMNS):
        errors.append("need at least one of permID, provID, trkSub")
    for c in REQUIRED:
        if c not in cols:
            errors.append(f"missing required column '{c}'")
    if errors:
        return errors
    for n, ln in enumerate(lines[header_idx + 1:], start=1):
        vals = [v.strip() for v in ln.split("|")]
        if len(vals) != len(cols):
            errors.append(f"row {n}: {len(vals)} fields, expected {len(cols)}")
            continue
        row = dict(zip(cols, vals, strict=True))
        if not any(row.get(c) for c in ID_COLUMNS):
            errors.append(f"row {n}: no object identifier")
        if not TIME_RE.match(row["obsTime"]):
            errors.append(f"row {n}: obsTime '{row['obsTime']}' is not YYYY-MM-DDThh:mm:ss[.sss]Z")
        if not re.fullmatch(r"[A-Za-z0-9]{3}", row["stn"]):
            errors.append(f"row {n}: stn '{row['stn']}' must be a 3-character station code")
        for key, lo, hi in (("ra", 0.0, 360.0), ("dec", -90.0, 90.0)):
            try:
                if not lo <= float(row[key]) <= hi:
                    errors.append(f"row {n}: {key} {row[key]} out of range")
            except ValueError:
                errors.append(f"row {n}: {key} '{row[key]}' is not a number")
        for key in ("rmsRA", "rmsDec"):
            try:
                if float(row[key]) <= 0:
                    errors.append(f"row {n}: {key} must be positive")
            except ValueError:
                errors.append(f"row {n}: {key} '{row[key]}' is not a number")
        if row.get("mag"):
            try:
                float(row["mag"])
            except ValueError:
                errors.append(f"row {n}: mag '{row['mag']}' is not a number")
            if not row.get("band"):
                errors.append(f"row {n}: mag given without band")
    return errors
