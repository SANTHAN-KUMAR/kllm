"""kllm models --json: the registry as JSON, and the human table unchanged."""
import json

from gateway import cli, common, media


def test_models_json_shape(capsys):
    cli.main(["models", "--json"])
    raw = capsys.readouterr().out
    data = json.loads(raw)
    models = common.load_models()
    assert [x["key"] for x in data] == list(models)
    cfg = common.load_config()
    default = cfg["default_model"]
    marked = [x for x in data if x["default"]]
    assert len(marked) == (1 if default in models else 0)
    assert all(x["key"] == default for x in marked)
    allowed = {"key", "default", "kind", "vram_gb", "desc", "id", "ctx", "hf"}
    for x in data:
        m = models[x["key"]]
        assert set(x) <= allowed
        assert x["kind"] == media.kind(m)
        assert x["vram_gb"] == m.get("vram_gb")
        assert x["desc"] == m.get("desc", "")
        if x["kind"] == "chat":
            assert x["id"] == media.model_id(m)
            assert x["ctx"] == m.get("ctx")
        else:
            assert x["hf"] == m.get("hf") and "ctx" not in x
    assert "KGAT_" not in raw and "api_key" not in raw


def test_models_table_is_unchanged(capsys):
    cli.main(["models", "--json"])
    json.loads(capsys.readouterr().out)
    cli.main(["models"])
    table = capsys.readouterr().out
    assert table and "{" not in table and "\"key\"" not in table
    for key in common.load_models():
        assert key in table

