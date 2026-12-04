"""Streaming chat completion through kllm's OpenAI-compatible relay."""
import os

from openai import OpenAI

client = OpenAI(
    base_url=os.environ.get("KLLM_BASE_URL", "http://127.0.0.1:8080/v1"),
    api_key=os.environ.get("KLLM_API_KEY", "sk-kllm-local"),
    timeout=900.0,  # a cold start can take about 10 minutes
)

stream = client.chat.completions.create(
    model="kllm",
    messages=[{"role": "user", "content": "Say hello in one sentence."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
print()
