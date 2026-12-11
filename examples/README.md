# SDK Examples

Runnable examples for calling the local `kllm` relay (`http://127.0.0.1:8080`) with the official OpenAI and Anthropic SDKs in Python and Node.js.

## Prerequisites

1. Start `kllm` (or run `kllm up`) so the relay is listening on `http://127.0.0.1:8080`
2. Requests from `127.0.0.1` do not need an API key. Over LAN or a tunnel, set `KLLM_API_KEY` to your `gateway_api_key` from `config.yaml`

## Python

```bash
pip install openai anthropic
python examples/openai_chat.py
python examples/anthropic_messages.py
```

## Node.js (ESM)

```bash
npm install openai @anthropic-ai/sdk
node examples/openai_chat.mjs
node examples/anthropic_messages.mjs
```
