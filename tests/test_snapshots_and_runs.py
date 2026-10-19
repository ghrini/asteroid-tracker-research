import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from asteroid_tracker_agent.interfaces import snapshots
from asteroid_tracker_agent.utils.runs import new_run
from tests.conftest import FakeResponse, FakeSession

NOW = datetime(2026, 10, 18, 12, 30, 5, tzinfo=UTC)


def test_snapshots_save_both_sources(tmp_path):
    def handler(url, params):
        if url == snapshots.SCOUT_URL:
            return FakeResponse(json_data={"count": "2", "data": [{"objectName": "P1"}]})
        return FakeResponse(text="P21abc 20.1 ...\n")

    result = snapshots.save_snapshots(tmp_path, session=FakeSession(handler), now=NOW)
    assert result["scout"].endswith("scout_20261018T123005Z.json")
    assert result["neocp"].endswith("neocp_20261018T123005Z.txt")
    assert json.loads(Path(result["scout"]).read_text(encoding="utf-8"))["count"] == "2"


def test_one_failing_source_does_not_stop_the_other(tmp_path):
    def handler(url, params):
        if url == snapshots.SCOUT_URL:
            return FakeResponse(status=503)
        return FakeResponse(text="neocp list")

    result = snapshots.save_snapshots(tmp_path, session=FakeSession(handler), now=NOW)
    assert result["scout"] is None and result["neocp"] is not None
    assert not list(tmp_path.glob("scout_*"))  # no partial file left


def test_new_run_records_config_seed_and_environment(tmp_path):
    run = new_run("E1 baseline", {"nights": 7}, seed=42, model_id="m-1",
                  runs_dir=tmp_path, repo_dir=tmp_path, now=NOW)
    assert run.name == "20261018T123005Z_E1-baseline"
    rec = json.loads((run / "run.json").read_text(encoding="utf-8"))
    assert rec["seed"] == 42 and rec["model_id"] == "m-1" and rec["config"] == {"nights": 7}
    assert rec["environment"]["python"] and "astropy" in rec["environment"]["packages"]


def test_new_run_refuses_to_overwrite(tmp_path):
    new_run("x", {}, runs_dir=tmp_path, repo_dir=tmp_path, now=NOW)
    with pytest.raises(FileExistsError):
        new_run("x", {}, runs_dir=tmp_path, repo_dir=tmp_path, now=NOW)


@pytest.mark.live
def test_live_snapshot(tmp_path):
    result = snapshots.save_snapshots(tmp_path)
    assert result["scout"] and result["neocp"]
