# Using kllm with Open WebUI

[Open WebUI](https://docs.openwebui.com/) can use `kllm` as an OpenAI-compatible backend.

## 1. Start kllm

```bash
kllm
```

This starts the local relay on `http://127.0.0.1:8080`.

## 2. Run Open WebUI

Start Open WebUI with Docker (from the Open WebUI documentation):

```bash
docker run -d -p 3000:8080 \
  --add-host=host.docker.internal:host-gateway \
  -v open-webui:/app/backend/data \
  --name open-webui \
  ghcr.io/open-webui/open-webui:main
```

> **Note for Docker users:** Inside a container, `127.0.0.1` refers to the container itself, not your host machine. Use `http://host.docker.internal:8080/v1` as the API URL; on Linux, `--add-host=host.docker.internal:host-gateway` ensures `host.docker.internal` resolves to the host.

## 3. Connect Open WebUI to kllm

1. Open Open WebUI in your browser (`http://localhost:3000`).
2. Go to **Settings → Connections → OpenAI API**.
3. Set the base URL and key:
   - **URL (Open WebUI in Docker):** `http://host.docker.internal:8080/v1`
   - **URL (Open WebUI running natively on the host):** `http://127.0.0.1:8080/v1`
   - **API Key:** `sk-kllm-local`
4. Save the connection.

## 4. Pick the model and chat

Select the `kllm` model in a new chat and send a message. The first request starts the Kaggle GPU notebook if one is not already running.
