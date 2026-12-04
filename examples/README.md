# Examples

Three small clients that stream a reply from a running kllm gateway. The model name `kllm` means
"whatever is running on the pool"; a model key such as `qwen3.8-27b` pins a specific one.

Start kllm first with `kllm` and wait for the panel to report the relay is ready.

| File | Shows |
| --- | --- |
| `openai_python.py` | the OpenAI Python SDK against `http://127.0.0.1:8080/v1` |
| `anthropic_python.py` | the Anthropic Python SDK against `http://127.0.0.1:8080` |
| `openai_node.mjs` | the OpenAI Node SDK, same endpoint |

## Run

```bash
pip install openai
python examples/openai_python.py

pip install anthropic
python examples/anthropic_python.py

npm install openai
node examples/openai_node.mjs
```

Requests from this machine need no real key; the snippets default to the placeholder `sk-kllm-local`.
Set `KLLM_BASE_URL` and `KLLM_API_KEY` to point the OpenAI and Node snippets elsewhere, or
`ANTHROPIC_BASE_URL` (no `/v1`) for the Anthropic one. A relay reached from another device also needs
the gateway key from the panel's Settings page.

The first request after a model starts downloads roughly 20 GB and can take 8 to 10 minutes; the
snippets allow 15 minutes. See [Configuration](../docs/configuration.md) for per-tool setup.
