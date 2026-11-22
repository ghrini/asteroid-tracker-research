"""The ADES files this project writes, checked by the official IAU validator for submissions (review item M7).

Needs the IAU ADES tools (github.com/IAU-ADES/ADES-Master) installed in their own environment; the test is
skipped without them. Set ADES_PYTHON to that environment's python, or install it where this computer has it:
%LOCALAPPDATA%/Programs/IAU-ADES/venv (see docs/CLOSED_LOOP.md, "Reports").
"""
import os
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from asteroid_tracker_agent.imaging import pipeline
from asteroid_tracker_agent.pipeline import ades


def ades_python() -> Path | None:
    candidates = [os.environ.get("ADES_PYTHON"),
                  os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "IAU-ADES", "venv", "Scripts",
                               "python.exe")]
    return next((Path(c) for c in candidates if c and Path(c).is_file()), None)


PY = ades_python()
pytestmark = pytest.mark.skipif(PY is None, reason="the official IAU ADES tools are not installed (ADES_PYTHON)")


def official_check(psv: str, folder: Path) -> str:
    """psvtoxml, then valsubmit; returns what valsubmit says ('submit is OK' or the errors)."""
    (folder / "r.psv").write_text(psv, encoding="utf-8")
    conv = subprocess.run([str(PY), "-m", "ades.psvtoxml", "r.psv", "r.xml"], cwd=folder, capture_output=True,
                          text=True, timeout=120, check=False)
    assert conv.returncode == 0, conv.stderr
    val = subprocess.run([str(PY), "-m", "ades.valsubmit", "--report-all-errors", "r.xml"], cwd=folder,
                         capture_output=True, text=True, timeout=120, check=False)
    return (val.stdout + val.stderr).strip()


def tracklets():
    """Two short tracklets as the imaging chain measures them (mid-exposure times, fitted positions)."""
    rows = []
    for track, (ra0, dec0) in enumerate(((22.26, 9.27), (22.25, 9.34))):
        for k in range(5):
            rows.append({"track_id": track, "jd_mid": 2461330.79 + k * 35.0 / 86400.0,
                         "ra": ra0 - k * 6e-4, "dec": dec0 + k * 3e-4, "sigma_arcsec": 0.13,
                         "mag": 18.0 + 0.01 * k, "rms_mag": 0.04, "band": "r"})
    return pd.DataFrame(rows)


def test_reports_of_the_imaging_chain_pass_the_official_validator(tmp_path):
    rows = pipeline.ades_rows(tracklets(), stn="XXX")
    for telescope in (ades.SIMULATED_TELESCOPE, ades.ZTF_TELESCOPE, ades.celestron_c8(reducer=True,
                                                                                         pixel_scale_arcsec=0.61)):
        psv = ades.to_psv(rows, "XXX", "TEST ONLY", "TEST ONLY", "TEST ONLY", telescope=telescope,
                          comment_lines=("TEST FILE",))
        assert ades.validate_psv(psv) == []
        assert official_check(psv, tmp_path) == "submit is OK", telescope


def test_known_objects_named_by_number_pass_too(tmp_path):
    rows = pipeline.ades_rows(tracklets(), stn="XXX")
    rows.insert(0, "provID", "")
    rows.insert(0, "permID", ["900001" if t == "L00001" else "" for t in rows["trkSub"]])
    psv = ades.to_psv(rows, "XXX", "TEST ONLY", "TEST ONLY", "TEST ONLY", telescope=ades.SIMULATED_TELESCOPE)
    assert official_check(psv, tmp_path) == "submit is OK"


def test_the_official_validator_refuses_a_report_without_a_telescope_block(tmp_path):
    """What review item M7 suspected, confirmed by the official tool, and caught by the local checker."""
    psv = ades.to_psv(pipeline.ades_rows(tracklets()), "XXX", "TEST ONLY", "TEST ONLY", "TEST ONLY")
    said = official_check(psv, tmp_path)
    assert "submit has failed" in said and "telescope" in said
    assert "missing header block '# telescope'" in ades.validate_psv(psv)
