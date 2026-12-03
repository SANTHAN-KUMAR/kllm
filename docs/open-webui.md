# Using kllm with Open WebUI

[Open WebUI](https://docs.openwebui.com/) can use `kllm` as an OpenAI-compatible backend.

## 1. Start kllm

```bash
kllm
```

This starts the local relay on `http://127.0.0.1:8080`.

## 2. Run Open WebUI

### Windows and macOS (Docker Desktop)

```bash
docker run -d -p 3000:8080 \
  -v open-webui:/app/backend/data \
  --name open-webui \
  ghcr.io/open-webui/open-webui:main
```

Inside a container, `127.0.0.1` refers to the container itself. Docker Desktop provides `host.docker.internal` so Open WebUI can reach the relay on your machine.

### Linux (Docker Engine)

```bash
docker run -d --network=host -e PORT=3000 \
  -v open-webui:/app/backend/data \
  --name open-webui \
  ghcr.io/open-webui/open-webui:main
```

Host networking lets Open WebUI reach kllm at `127.0.0.1`. Setting `PORT=3000` keeps Open WebUI off port `8080`, which kllm already uses.

## 3. Connect Open WebUI to kllm

1. Open Open WebUI in your browser (`http://localhost:3000`).
2. Go to **Settings → Connections → OpenAI API**.
3. Set the base URL and key:
   - **URL (Docker Desktop on Windows or macOS):** `http://host.docker.internal:8080/v1`
   - **URL (Linux with host networking, or Open WebUI running natively):** `http://127.0.0.1:8080/v1`
   - **API Key:** `sk-kllm-local`
4. Save the connection.

## 4. Pick the model and chat

Select the `kllm` model in a new chat and send a message. The first request starts the Kaggle GPU notebook if one is not already running.
