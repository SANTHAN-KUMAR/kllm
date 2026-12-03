"""kllm status --json: one parseable object, no secrets, health reported per backend,
and the plain output unchanged when the flag is absent."""
import argparse, json, time

from gateway import cli, common, orchestrator as orch

SECRET_KEY = "sk-very-secret"
SECRET_URL = "https://secret-tunnel.example.trycloudflare.com"


def _state():
    now = time.time()
    return {
        "backends": [
            {"account": "kg1", "model_key": "qwen", "url": SECRET_URL, "api_key": SECRET_KEY,
             "started": now - 600, "ready_at": now - 500, "session_seconds": 3600},
            {"account": "kg2", "model_key": "glm", "url": SECRET_URL + "/2", "api_key": SECRET_KEY,
             "started": now - 60, "session_seconds": 3600},
        ],
        "pending": {"kg3": {"model_key": "qwen", "status": "RUNNING", "started": now - 30}},
    }


def _run(monkeypatch, capsys, state, cfg=None, healthy_urls=(SECRET_URL,), as_json=True):
    monkeypatch.setattr(common, "read_state", lambda: state)
    monkeypatch.setattr(common, "load_config", lambda: cfg or {})
    monkeypatch.setattr(orch, "health_check", lambda url, key: url in healthy_urls)
    monkeypatch.setattr(cli, "_local_up", lambda url: True)
    cli.cmd_status(argparse.Namespace(json=as_json))
    return capsys.readouterr().out


def test_json_parses_and_has_the_documented_shape(monkeypatch, capsys):
    data = json.loads(_run(monkeypatch, capsys, _state()))
    assert set(data) == {"backends", "pending", "local_fallback"}
    assert [b["account"] for b in data["backends"]] == ["kg1", "kg2"]
    assert set(data["backends"][0]) == {"account", "model", "healthy", "uptime_s", "left_s"}
    assert data["pending"] == [{"account": "kg3", "model": "qwen", "status": "RUNNING"}]
    assert data["local_fallback"] == {"enabled": False, "url": None, "up": None}


def test_json_never_contains_api_key_or_tunnel_url(monkeypatch, capsys):
    out = _run(monkeypatch, capsys, _state())
    assert SECRET_KEY not in out and "trycloudflare" not in out
    assert "api_key" not in out and '"url": "http' not in out


def test_json_reports_health_per_backend(monkeypatch, capsys):
    data = json.loads(_run(monkeypatch, capsys, _state()))
    assert [b["healthy"] for b in data["backends"]] == [True, False]


def test_json_times_are_whole_seconds(monkeypatch, capsys):
    b = json.loads(_run(monkeypatch, capsys, _state()))["backends"][0]
    assert isinstance(b["uptime_s"], int) and 490 <= b["uptime_s"] <= 510
    assert isinstance(b["left_s"], int) and 2990 <= b["left_s"] <= 3010


def test_json_with_an_empty_pool(monkeypatch, capsys):
    data = json.loads(_run(monkeypatch, capsys, {}))
    assert data["backends"] == [] and data["pending"] == []


def test_json_local_fallback_when_enabled(monkeypatch, capsys):
    cfg = {"local_fallback": {"enabled": True, "url": "http://127.0.0.1:8080"}}
    data = json.loads(_run(monkeypatch, capsys, {}, cfg=cfg))
    assert data["local_fallback"] == {"enabled": True, "url": "http://127.0.0.1:8080", "up": True}


def test_plain_output_is_unchanged_without_the_flag(monkeypatch, capsys):
    out = _run(monkeypatch, capsys, _state(), as_json=False)
    assert out.startswith("=== kllm status ===")
    assert "HEALTHY" in out and "UNREACHABLE" in out and "PENDING kg3" in out
