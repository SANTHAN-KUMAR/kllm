# Troubleshooting

Common errors you may see while setting up or using `kllm`, why they happen, and how to fix them. Run `kllm doctor` first when something is unclear — every failing check prints the exact command to fix it.

## `kllm: remote access is disabled until gateway_api_key is set in config.yaml`

- **Why:** Requests from another machine or a Docker container are treated as non-local, and `gateway/auth.py` returns HTTP 403 unless a real `gateway_api_key` is configured.
- **Fix:** Run `kllm init --force` to generate a key, or set `gateway_api_key` in `config.yaml`, then restart the relay.

## `kllm: missing or invalid API key`

- **Why:** `gateway/auth.py` returns HTTP 401 when a non-local caller omits the bearer token or sends a key that does not match `gateway_api_key`.
- **Fix:** Send `Authorization: Bearer <gateway_api_key>` with the exact value from `config.yaml`.

## First request takes 8–10 minutes

- **Why:** On a cold start, Kaggle boots the notebook and downloads roughly 20 GB of model weights before the server can answer.
- **Fix:** Wait for the first request to finish; it stays open and resumes once the GPU is ready. Subsequent requests and warmer launches are much faster.

## `relay` or `pool` failures in `kllm doctor`

- **Why:** `kllm doctor` checks the local relay (`/__relay/health`) and active GPU backends before sending probe requests.
- **Fix:** Copy the `->` fix line `kllm doctor` prints:
  - `relay` failed: run `kllm serve` (or `kllm install-service`).
  - `pool` failed (`no backend`): run `kllm up` (or enable always-on in the panel).
  - `backend <account>` unhealthy: run `kllm rotate`.
  - `rendezvous ntfy` / `rendezvous gist` failed: run `kllm init --force` (for `rendezvous_secret`) or `kllm init --github-token <token>` (for `gist_id`), or check `ntfy_server` / `gist_token`.

## Kaggle token rejected

- **Why:** `gateway/accounts.py` and `gateway/kaggle.py` expect either a Kaggle API token formatted as `KGAT_<32 hex>` or the contents of `kaggle.json`, and Kaggle only grants GPUs to accounts with a verified phone number.
- **Fix:** Open `kaggle.com` → **Settings** → **API** (API Tokens), create a `KGAT_` token (or download `kaggle.json`), verify your phone number if prompted, and paste it again in the panel or save it to `~/.kaggle/access_token`.
