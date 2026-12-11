"""Connect setup and undo write configs safely: comments kept, other entries kept, Undo restores the exact file."""
import json, os

import pytest, yaml

from gateway import connect


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(connect.common, "which", lambda name: f"/usr/bin/{name}" if name in ("opencode", "agy", "gemini", "codex") else None)
    monkeypatch.setattr(connect, "_mcp_stdio", lambda: {"command": "/py", "args": ["-m", "gateway.mcp_server"], "cwd": "/kllm", "env": {}})
    connect._CACHE["rows"] = None
    return tmp_path


def test_opencode_provider_and_mcp_keep_comments_and_undo(home):
    cfg = home / ".config" / "opencode" / "opencode.jsonc"
    cfg.parent.mkdir(parents=True)
    original = '{\n  // my theme\n  "theme": "dark",\n  "provider": {\n    "other": {"name": "x"}\n  }\n}\n'
    cfg.write_text(original, encoding="utf-8")
    connect.setup("opencode", "models", "http://127.0.0.1:8080")
    connect.setup("opencode", "mcp", "http://127.0.0.1:8080")
    text = cfg.read_text(encoding="utf-8")
    data = json.loads(connect._strip_jsonc(text))
    assert "// my theme" in text and data["theme"] == "dark"
    assert set(data["provider"]) == {"other", "kllm"} and data["provider"]["kllm"]["options"]["baseURL"] == "http://127.0.0.1:8080/v1"
    assert data["mcp"]["kllm"]["url"] == "http://127.0.0.1:8080/mcp"
    rows = {r["id"]: r for r in connect.detect(force=True)}
    assert [o["state"] for o in rows["opencode"]["options"]] == ["on", "on"]
    connect.undo("opencode", "mcp")
    connect.undo("opencode", "models")
    assert cfg.read_text(encoding="utf-8") == original


def test_antigravity_mcp_merges_and_undo_restores(home):
    p = home / ".gemini" / "antigravity-cli" / "mcp.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"mcpServers": {"other": {"command": "x"}}}), encoding="utf-8")
    before = p.read_text(encoding="utf-8")
    connect.setup("agy", "mcp")
    servers = json.loads(p.read_text(encoding="utf-8"))["mcpServers"]
    assert set(servers) == {"other", "kllm"} and servers["kllm"]["command"] == "/py"
    with pytest.raises(connect.SetupError):
        connect.setup("agy", "models")
    connect.undo("agy", "mcp")
    assert p.read_text(encoding="utf-8") == before


def test_gemini_settings_created_then_removed_on_undo(home):
    p = home / ".gemini" / "settings.json"
    connect.setup("gemini", "mcp", "http://127.0.0.1:9090")
    assert json.loads(p.read_text(encoding="utf-8"))["mcpServers"]["kllm"] == {"httpUrl": "http://127.0.0.1:9090/mcp"}
    connect.undo("gemini", "mcp")
    assert not p.exists()


def test_codex_appends_provider_profile_and_mcp(home):
    p = home / ".codex" / "config.toml"
    p.parent.mkdir(parents=True)
    p.write_text('model = "o4-mini"\n', encoding="utf-8")
    connect.setup("codex", "models", "http://127.0.0.1:8080")
    connect.setup("codex", "mcp")
    t = p.read_text(encoding="utf-8")
    assert t.startswith('model = "o4-mini"') and "[model_providers.kllm]" in t and "[profiles.kllm]" in t and "[mcp_servers.kllm]" in t
    assert 'base_url = "http://127.0.0.1:8080/v1"' in t
    connect.undo("codex", "mcp"); connect.undo("codex", "models")
    assert p.read_text(encoding="utf-8") == 'model = "o4-mini"\n'


def test_broken_json_is_refused_not_overwritten(home):
    p = home / ".gemini" / "settings.json"
    p.parent.mkdir(parents=True)
    p.write_text("{ not json", encoding="utf-8")
    with pytest.raises(connect.SetupError):
        connect.setup("gemini", "mcp")
    assert p.read_text(encoding="utf-8") == "{ not json"


def test_claude_launcher_undo_leaves_a_foreign_launcher_alone(home):
    b = home / ".local" / "bin"
    b.mkdir(parents=True)
    dst = connect._launcher(b)
    if os.name == "nt":
        dst.write_text("@echo off\r\nsomething-else.exe %*\r\n", encoding="utf-8")   # a launcher someone else wrote
    else:
        other = home / "my-launcher"
        other.write_text("#!/bin/sh\n", encoding="utf-8")
        os.symlink(other, dst)
    assert connect._ours(dst) is False
    before = dst.read_text(encoding="utf-8")
    with pytest.raises(connect.SetupError):
        connect.undo("claude-code", "models")
    assert dst.exists() and dst.read_text(encoding="utf-8") == before


def test_setup_twice_changes_nothing_the_second_time(home):
    cfg = home / ".config" / "opencode" / "opencode.jsonc"
    cfg.parent.mkdir(parents=True)
    cfg.write_text('{\n  "provider": {}\n}\n', encoding="utf-8")
    connect.setup("opencode", "models"); connect.setup("opencode", "mcp")
    once = cfg.read_text(encoding="utf-8")
    assert "already" in connect.setup("opencode", "models") and "already" in connect.setup("opencode", "mcp")
    assert cfg.read_text(encoding="utf-8") == once
    for tool in ("agy", "gemini"):
        connect.setup(tool, "mcp")
        assert "already" in connect.setup(tool, "mcp")
    p = home / ".codex" / "config.toml"
    connect.setup("codex", "models"); connect.setup("codex", "mcp")
    t = p.read_text(encoding="utf-8")
    assert "already" in connect.setup("codex", "models") and "already" in connect.setup("codex", "mcp") and p.read_text(encoding="utf-8") == t


def test_two_changes_in_one_millisecond_undo_back_to_the_original(home, monkeypatch):
    p = home / ".codex" / "config.toml"
    p.parent.mkdir(parents=True)
    p.write_text('model = "o4-mini"\n', encoding="utf-8")
    monkeypatch.setattr(connect.time, "time", lambda: 1_700_000_000.0)
    connect.setup("codex", "models", "http://127.0.0.1:8080")
    connect.setup("codex", "mcp")
    connect.undo("codex", "mcp"); connect.undo("codex", "models")
    assert p.read_text(encoding="utf-8") == 'model = "o4-mini"\n'


def test_qwen_code_provider_selected_and_undo_restores_both_files(home, monkeypatch):
    monkeypatch.setattr(connect.common, "which", lambda name: f"/usr/bin/{name}" if name == "qwen" else None)
    monkeypatch.setattr(connect, "_default_ctx", lambda: 262144)
    s = home / ".qwen" / "settings.json"
    env = home / ".qwen" / ".env"
    s.parent.mkdir(parents=True)
    original = json.dumps({"theme": "dark", "modelProviders": {"openai": [{"id": "mine", "baseUrl": "https://x/v1"}]},
                           "security": {"auth": {"selectedType": "qwen-oauth"}}})
    s.write_text(original, encoding="utf-8")
    env.write_text("OTHER=1\n", encoding="utf-8")
    msg = connect.setup("qwen-code", "models", "http://127.0.0.1:8080")
    assert "selected" in msg
    data = json.loads(s.read_text(encoding="utf-8"))
    ids = [e["id"] for e in data["modelProviders"]["openai"]]
    assert ids == ["mine", "kllm"] and data["theme"] == "dark"
    kllm = data["modelProviders"]["openai"][1]
    assert kllm["baseUrl"] == "http://127.0.0.1:8080/v1" and kllm["envKey"] == "KLLM_API_KEY"
    assert kllm["generationConfig"]["contextWindowSize"] == 262144
    assert data["security"]["auth"]["selectedType"] == "openai" and data["model"]["name"] == "kllm"
    assert "KLLM_API_KEY=" in env.read_text(encoding="utf-8") and "OTHER=1" in env.read_text(encoding="utf-8")
    rows = {r["id"]: r for r in connect.detect(force=True)}
    assert rows["qwen-code"]["options"][0]["state"] == "on"
    assert "already" in connect.setup("qwen-code", "models")
    connect.undo("qwen-code", "models")
    assert s.read_text(encoding="utf-8") == original and env.read_text(encoding="utf-8") == "OTHER=1\n"


def test_qwen_code_not_installed_is_refused(home, monkeypatch):
    monkeypatch.setattr(connect.common, "which", lambda name: None)
    with pytest.raises(connect.SetupError):
        connect.setup("qwen-code", "models")


def test_aider_config_written_and_undo_restores_original(home, monkeypatch):
    monkeypatch.setattr(connect.common, "which", lambda name: f"/usr/bin/{name}" if name == "aider" else None)
    cfg = home / ".aider.conf.yml"
    original = "# keep my comment\ndark-mode: true\nmodel: gpt-4o\n"
    cfg.write_text(original, encoding="utf-8")
    msg = connect.setup("aider", "models", "http://127.0.0.1:8080")
    assert "Configured" in msg
    text = cfg.read_text(encoding="utf-8")
    assert "# keep my comment" in text and "dark-mode: true" in text
    assert 'openai-api-base: "http://127.0.0.1:8080/v1"' in text
    assert 'openai-api-key: "sk-kllm-local"' in text
    assert 'model: "openai/kllm"' in text
    rows = {r["id"]: r for r in connect.detect(force=True)}
    assert rows["aider"]["options"][0]["state"] == "on"
    assert "already" in connect.setup("aider", "models")
    connect.undo("aider", "models")
    assert cfg.read_text(encoding="utf-8") == original


def test_aider_not_installed_is_refused(home, monkeypatch):
    monkeypatch.setattr(connect.common, "which", lambda name: None)
    with pytest.raises(connect.SetupError):
        connect.setup("aider", "models")


def test_continue_appends_model_keeps_comments_and_undo(home):
    p = home / ".continue" / "config.yaml"
    p.parent.mkdir(parents=True)
    original = ("name: mine\nversion: 0.0.1\nschema: v1\n"
                "# models I use\nmodels:\n  - name: local\n    provider: ollama\n    model: qwen\n")
    p.write_text(original, encoding="utf-8")
    assert "Added" in connect.setup("continue", "models", "http://127.0.0.1:8080")
    text = p.read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    assert [m["name"] for m in data["models"]] == ["local", "kllm (Kaggle GPU)"]
    assert data["models"][1] == {"name": "kllm (Kaggle GPU)", "provider": "openai", "model": "kllm",
                                 "apiBase": "http://127.0.0.1:8080/v1", "apiKey": "sk-kllm-local"}
    assert "# models I use" in text and data["name"] == "mine"
    rows = {r["id"]: r for r in connect.detect(force=True)}
    assert rows["continue"]["installed"] and rows["continue"]["options"][0]["state"] == "on"
    assert "already" in connect.setup("continue", "models", "http://127.0.0.1:8080")
    connect.undo("continue", "models")
    assert p.read_text(encoding="utf-8") == original


def test_continue_creates_config_then_undo_removes_it(home):
    (home / ".continue").mkdir()
    connect.setup("continue", "models", "http://127.0.0.1:8080")
    p = home / ".continue" / "config.yaml"
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    assert data["schema"] == "v1" and data["name"] == "kllm" and data["models"][0]["model"] == "kllm"
    connect.undo("continue", "models")
    assert not p.exists()


def test_continue_without_folder_or_with_legacy_json_is_refused(home):
    with pytest.raises(connect.SetupError):
        connect.setup("continue", "models")
    (home / ".continue").mkdir()
    (home / ".continue" / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(connect.SetupError):
        connect.setup("continue", "models")
    assert not (home / ".continue" / "config.yaml").exists()


def test_continue_broken_yaml_is_refused_not_overwritten(home):
    p = home / ".continue" / "config.yaml"
    p.parent.mkdir(parents=True)
    p.write_text("models: [oops\n", encoding="utf-8")
    with pytest.raises(connect.SetupError):
        connect.setup("continue", "models")
    assert p.read_text(encoding="utf-8") == "models: [oops\n"


def test_continue_mcp_is_refused(home):
    (home / ".continue").mkdir()
    with pytest.raises(connect.SetupError):
        connect.setup("continue", "mcp")
