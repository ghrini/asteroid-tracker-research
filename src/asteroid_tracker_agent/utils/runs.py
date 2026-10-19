"""Run records: every experiment writes what it needs to be reproduced.

Convention: each run gets runs/<UTC timestamp>_<name>/ containing run.json with the config,
random seed, git commit (and whether the tree was dirty), Python and key package versions, the
exact LLM model ID, and optional data-manifest entries. Results are saved next to it by the caller.
"""
from __future__ import annotations

import json
import platform
import subprocess
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

TRACKED_PACKAGES = ["agno", "google-genai", "astropy", "astroquery", "numpy", "pandas", "requests"]


def _git(args, cwd) -> str | None:
    try:
        out = subprocess.run(["git", *args], check=False, cwd=cwd, capture_output=True, text=True, timeout=15)
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None


def collect_environment(repo_dir: Path | str = ".") -> dict[str, Any]:
    versions = {}
    for pkg in TRACKED_PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    status = _git(["status", "--porcelain"], repo_dir)
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": versions,
        "git_commit": _git(["rev-parse", "HEAD"], repo_dir),
        "git_dirty": bool(status) if status is not None else None,
    }


def new_run(name: str, config: dict[str, Any], seed: int | None = None,
            model_id: str | None = None, data_manifest: dict[str, Any] | None = None,
            runs_dir: Path | str = "runs", repo_dir: Path | str = ".",
            now: datetime | None = None) -> Path:
    """Create runs/<timestamp>_<name>/run.json and return the run directory."""
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    safe = "".join(c if c.isalnum() or c in "-_" else "-" for c in name)
    run_dir = Path(runs_dir) / f"{stamp}_{safe}"
    run_dir.mkdir(parents=True, exist_ok=False)
    record = {
        "name": name,
        "created_utc": stamp,
        "seed": seed,
        "model_id": model_id,
        "config": config,
        "data_manifest": data_manifest,
        "environment": collect_environment(repo_dir),
    }
    (run_dir / "run.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    return run_dir
