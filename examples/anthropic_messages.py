"""Runnable Anthropic Python SDK example against the local kllm relay."""
import os
from anthropic import Anthropic

client = Anthropic(
    base_url=os.environ.get("ANTHROPIC_BASE_URL", "http://127.0.0.1:8080"),
    api_key=os.environ.get("KLLM_API_KEY", "local"),
)


def main() -> None:
    message = client.messages.create(
        model=os.environ.get("KLLM_MODEL", "kllm"),
        max_tokens=256,
        messages=[
            {"role": "user", "content": "Explain binary search time complexity in two sentences."},
        ],
    )
    for block in message.content:
        if getattr(block, "type", None) == "text":
            print(block.text)

    print("\n--- Streaming ---")
    with client.messages.stream(
        model=os.environ.get("KLLM_MODEL", "kllm"),
        max_tokens=256,
        messages=[{"role": "user", "content": "Give 3 short tips for writing clean git commits."}],
    ) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
