"""Blind plate solving with ASTAP, for pictures whose header pointing is too far off for `solver.py`.

The fine solver here needs the picture's centre within about 2 arcmin of where the mount says it points. A GoTo
mount such as the Celestron Advanced VX can be several arcmin off. ASTAP (by Han Kleijn, hnsky.org, free) finds
where a picture points from its star patterns alone, against its own star database (D50 for fields of about
0.3 to 0.6 deg). Its answer only replaces the starting guess: the fine solver then fits the picture against the
reference catalogue as always, and the mount's pointing error is still measured against the header.

ASTAP is a separate program (the command-line build `astap_cli.exe` and a star database). Where it is looked
for: the arguments, then ASTAP_CLI / ASTAP_DB, then %LOCALAPPDATA%/Programs/ASTAP/cli and .../d50. Nothing here
sends anything anywhere: ASTAP solves locally.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_HOME = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "ASTAP"


@dataclass
class BlindSolution:
    solved: bool
    message: str
    ra_deg: float = float("nan")          # where the picture's centre points (ICRS)
    dec_deg: float = float("nan")
    cd: np.ndarray | None = None          # pixel offset -> (xi east, eta north) arcsec, about the centre
    seconds: float = 0.0


def find_astap(exe: str | Path | None = None) -> Path | None:
    for c in (exe, os.environ.get("ASTAP_CLI"), DEFAULT_HOME / "cli" / "astap_cli.exe"):
        if c and Path(c).is_file():
            return Path(c)
    return None


def find_database(db: str | Path | None = None) -> Path | None:
    for c in (db, os.environ.get("ASTAP_DB"), DEFAULT_HOME / "d50"):
        if c and Path(c).is_dir() and any(Path(c).glob("*.1476")):
            return Path(c)
    return None


def parse_ini(text: str) -> dict[str, str]:
    """ASTAP's result file: KEY=value lines (PLTSOLVD=T, CRVAL1=..., CD1_1=..., ERROR=...)."""
    out = {}
    for line in text.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip().upper()] = v.strip()
    return out


def solution_from_ini(ini: dict[str, str], shape: tuple[int, int]) -> BlindSolution:
    """The picture's centre and linear map from ASTAP's FITS-style WCS (CRVAL, CRPIX 1-based, CD in degrees)."""
    if ini.get("PLTSOLVD", "F").upper() != "T":
        why = ini.get("ERROR") or ini.get("WARNING") or "no solution"
        return BlindSolution(False, f"ASTAP found no solution ({why})")
    from asteroid_tracker_agent.imaging.frames import pointing_from_wcs

    header = {"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "NAXIS": 2, "NAXIS1": shape[1], "NAXIS2": shape[0]}
    try:
        for key in ("CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2"):
            header[key] = float(ini[key])
    except (KeyError, ValueError) as exc:
        return BlindSolution(False, f"ASTAP's result lacks a usable WCS ({exc})")
    from astropy.io.fits import Header

    ra, dec, cd, _ = pointing_from_wcs(Header(header), shape)
    return BlindSolution(True, "", ra, dec, cd)


def astap_solve(path: str | Path, ra_hint: float | None = None, dec_hint: float | None = None,
                radius_deg: float = 5.0, fov_deg: float = 0.0, exe: str | Path | None = None,
                database: str | Path | None = None, timeout_s: float = 120.0) -> BlindSolution:
    """Solve one FITS picture with ASTAP. The hint (degrees) narrows the search to `radius_deg` around it;
    `fov_deg` is the picture's height (0: ASTAP works it out from the header). The picture is copied to a
    temporary folder first, so ASTAP writes nothing next to it."""
    exe, db = find_astap(exe), find_database(database)
    if exe is None:
        return BlindSolution(False, "ASTAP is not installed (astap_cli.exe; ASTAP_CLI)")
    if db is None:
        return BlindSolution(False, "no ASTAP star database found (ASTAP_DB)")
    from astropy.io import fits

    shape = fits.getdata(path).shape[-2:]
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "picture.fits"
        shutil.copyfile(path, copy)
        cmd = [str(exe), "-f", str(copy), "-r", f"{radius_deg:g}", "-fov", f"{fov_deg:g}", "-d", str(db),
               "-D", db.name.lower()[:3], "-z", "0"]
        if ra_hint is not None and dec_hint is not None:
            cmd += ["-ra", f"{(ra_hint % 360.0) / 15.0:.6f}", "-spd", f"{dec_hint + 90.0:.6f}"]
        try:
            run = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
        except subprocess.TimeoutExpired:
            return BlindSolution(False, f"ASTAP took longer than {timeout_s:.0f} s", seconds=timeout_s)
        ini_path = copy.with_suffix(".ini")
        if not ini_path.exists():
            return BlindSolution(False, f"ASTAP wrote no result (exit {run.returncode}: "
                                        f"{(run.stdout + run.stderr).strip()[:200]})",
                                 seconds=time.perf_counter() - t0)
        sol = solution_from_ini(parse_ini(ini_path.read_text(encoding="utf-8", errors="replace")), shape)
    sol.seconds = time.perf_counter() - t0
    if sol.solved:
        sol.message = f"ASTAP solved it in {sol.seconds:.1f} s"
    return sol
