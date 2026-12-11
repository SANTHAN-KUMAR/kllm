"""Runnable OpenAI Python SDK example against the local kllm relay."""
import os
from openai import OpenAI

client = OpenAI(
    base_url=os.environ.get("KLLM_BASE_URL", "http://127.0.0.1:8080/v1"),
    api_key=os.environ.get("KLLM_API_KEY", "local"),
)


def main() -> None:
    response = client.chat.completions.create(
        model=os.environ.get("KLLM_MODEL", "kllm"),
        messages=[
            {"role": "system", "content": "You are a concise coding assistant."},
            {"role": "user", "content": "Write a Python function to check if a string is a palindrome."},
        ],
    )
    print(response.choices[0].message.content)

    print("\n--- Streaming ---")
    stream = client.chat.completions.create(
        model=os.environ.get("KLLM_MODEL", "kllm"),
        messages=[{"role": "user", "content": "List 3 benefits of prompt caching in one line each."}],
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            print(delta, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
