"""Streaming message through kllm's Anthropic-compatible endpoint."""
import os

from anthropic import Anthropic

# base_url has no /v1: the Anthropic SDK appends /v1/messages itself
client = Anthropic(
    base_url=os.environ.get("ANTHROPIC_BASE_URL", "http://127.0.0.1:8080"),
    api_key=os.environ.get("KLLM_API_KEY", "sk-kllm-local"),
    timeout=900.0,
)

with client.messages.stream(
    model="kllm",
    max_tokens=256,
    messages=[{"role": "user", "content": "Say hello in one sentence."}],
) as stream:
    for text in stream.text_stream:
        print(text, end="", flush=True)
print()
