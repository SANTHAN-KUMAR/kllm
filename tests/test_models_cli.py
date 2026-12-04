"""Tests for `kllm models` and `kllm models --json`."""
import json, types
from gateway import cli, common


def test_cmd_models_json_outputs_valid_schema_and_default(tmp_path, monkeypatch, capsys):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("default_model: qwen-coder\n", encoding="utf-8")
    monkeypatch.setattr(common, "CONFIG_FILE", cfg_file)
    monkeypatch.setattr(common, "load_models", lambda: {
        "qwen-coder": {
            "hf": "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
            "quant": "Q4_K_M",
            "vram_gb": 5.5,
            "ctx": 32768,
            "desc": "Fast coding model",
        },
        "flux-schnell": {
            "runtime": "diffusers",
            "kind": "image",
            "hf": "black-forest-labs/FLUX.1-schnell",
            "vram_gb": 12,
            "desc": "Text-to-image",
        },
    })

    cli.cmd_models(types.SimpleNamespace(json_out=True))
    data = json.loads(capsys.readouterr().out)

    assert len(data) == 2
    chat, img = data
    assert chat == {
        "key": "qwen-coder",
        "default": True,
        "kind": "chat",
        "id": "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M",
        "vram_gb": 5.5,
        "ctx": 32768,
        "desc": "Fast coding model",
    }
    assert img == {
        "key": "flux-schnell",
        "default": False,
        "kind": "image",
        "hf": "black-forest-labs/FLUX.1-schnell",
        "vram_gb": 12,
        "desc": "Text-to-image",
    }
    assert "ctx" not in img and "id" not in img


def test_cmd_models_plain_output_unchanged(tmp_path, monkeypatch, capsys):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("default_model: m1\n", encoding="utf-8")
    monkeypatch.setattr(common, "CONFIG_FILE", cfg_file)
    monkeypatch.setattr(common, "load_models", lambda: {
        "m1": {"hf": "org/repo", "quant": "Q4_K_M", "vram_gb": 4, "ctx": 8192, "desc": "Test model"},
    })

    cli.cmd_models(types.SimpleNamespace(json_out=False))
    out = capsys.readouterr().out
    assert "* m1" in out and "org/repo:Q4_K_M" in out and "ctx 8192" in out
