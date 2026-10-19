import importlib

from asteroid_tracker_agent import config
from asteroid_tracker_agent.interfaces.ztf_interface import ZTFInterface


def test_config_model_ids_can_be_overridden(monkeypatch):
    monkeypatch.setenv("ASTEROID_AGENT_MODEL", "some-test-model")
    try:
        reloaded = importlib.reload(config)
        assert reloaded.DEFAULT_MODEL_ID == "some-test-model"
    finally:
        monkeypatch.delenv("ASTEROID_AGENT_MODEL")
        importlib.reload(config)


def test_archive_agent_builds_without_network(tmp_path, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy-key-for-construction-only")
    from asteroid_tracker_agent.agents import ArchiveAgent
    agent = ArchiveAgent(ztf_interface=ZTFInterface(data_dir=tmp_path))
    assert agent.model_id == config.DEFAULT_MODEL_ID
    names = {getattr(t, "name", None) for t in agent.tools}
    assert {"query_recent_data", "query_target_data", "get_last_rows",
            "download_selected_images"} <= names


def test_download_tool_never_asks_llm_for_raw_rows(tmp_path, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy-key-for-construction-only")
    from asteroid_tracker_agent.agents import ArchiveAgent
    agent = ArchiveAgent(ztf_interface=ZTFInterface(data_dir=tmp_path))
    tool = next(t for t in agent.tools if getattr(t, "name", "") == "download_selected_images")
    params = tool.parameters.get("properties", {})
    assert "rows" not in params and "file_indices" in params
