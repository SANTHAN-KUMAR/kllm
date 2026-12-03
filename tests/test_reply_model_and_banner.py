"""The model name replies report, and the startup banner never stopping `kllm serve`."""
from gateway import banner, relay


def test_vision_fallback_keeps_the_requested_name():
    assert relay._reply_model(True, "qwen2.5-vl-7b", "qwen3.6-35b") == "qwen2.5-vl-7b"


def test_other_calls_report_the_routed_model():
    assert relay._reply_model(False, "kllm", "qwen3.6-35b") == "qwen3.6-35b"
    assert relay._reply_model(False, None, None) is None


class _BrokenTTY:
    def isatty(self):
        return True

    def write(self, s):
        s.encode("cp1252")                     # what an old Windows console does with the block glyphs

    def flush(self):
        pass


def test_banner_that_cannot_be_encoded_is_skipped(monkeypatch):
    monkeypatch.delenv("KLLM_BANNER", raising=False)
    banner.print_banner(stream=_BrokenTTY())  # must not raise
