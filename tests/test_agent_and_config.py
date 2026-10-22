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


def test_load_env_file_parses_quotes_comments_and_never_overrides(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# comment\n\nA_TEST_KEY="quoted value"\nexport B_TEST_KEY=plain\n'
                   "C_TEST_KEY='single'\nEXISTING_TEST_KEY=from_file\nnot a pair\n", encoding="utf-8")
    for name in ("A_TEST_KEY", "B_TEST_KEY", "C_TEST_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("EXISTING_TEST_KEY", "from_env")
    names = config.load_env_file(env)
    assert sorted(names) == ["A_TEST_KEY", "B_TEST_KEY", "C_TEST_KEY"]
    import os
    assert os.environ["A_TEST_KEY"] == "quoted value" and os.environ["B_TEST_KEY"] == "plain"
    assert os.environ["C_TEST_KEY"] == "single"
    assert os.environ["EXISTING_TEST_KEY"] == "from_env"  # existing environment wins
    for name in ("A_TEST_KEY", "B_TEST_KEY", "C_TEST_KEY"):
        monkeypatch.delenv(name, raising=False)


def test_load_env_file_missing_file_is_fine(tmp_path):
    assert config.load_env_file(tmp_path / "nope.env") == []


def test_agent_tools_return_errors_instead_of_raising(tmp_path, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy-key-for-construction-only")
    from asteroid_tracker_agent.agents import ArchiveAgent

    class Broken(ZTFInterface):
        def query_target_data(self, *a, **k):
            raise ValueError("Could not resolve target 'x'")

    agent = ArchiveAgent(ztf_interface=Broken(data_dir=tmp_path))
    tool = next(t for t in agent.tools if getattr(t, "name", "") == "query_target_data")
    out = tool.entrypoint(target_name="x")
    assert out == [{"error": "ValueError: Could not resolve target 'x'"}]
