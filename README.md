# Earnings Call AI Terminal

Local-first S&P 500 earnings call transcript fetcher and AI summarizer.

Pulls recent earnings call transcripts from multiple sources (Seeking Alpha, Benzinga, Motley Fool, Yahoo Finance) and generates concise key-point summaries using a local LLM. The default backend is [Ollama](https://ollama.com) on the homelab at `http://192.168.86.35:11434` with model `qwen3.5:9b` (no API key). A vLLM OpenAI-compatible server remains a commented alternative. Built for Canadian/US passive investors who want structured insights without sending transcripts to the cloud.

## Features

- **Multi-source discovery**: Prioritizes Seeking Alpha and Benzinga for faster mega-cap transcripts, falls back to Motley Fool and Yahoo Finance
- **Verbatim transcript parsing** into speaker turns (where available)
- **Local LLM summarization** via Ollama's native `/api/chat` API (sentiment + snippet + markdown key points). Qwen thinking mode is disabled by default for speed (`think: false`); residual `<think>` tags are still stripped.
- **Hourly background sync** for the newest S&P 500 calls
- **Search any company** by ticker or name
- **Clean dark-mode web UI** (Tailwind) with summary / full transcript tabs
- **SQLite** persistence (companies + transcripts)
- **Docker Compose** ready

## Prerequisites

- Docker & Docker Compose (recommended), **or** Python 3.11+
- A running [Ollama](https://ollama.com) server with `qwen3.5:9b` pulled, reachable at `http://192.168.86.35:11434`
  - Ollama must listen on `0.0.0.0` (not just localhost) so Docker containers on the LAN can reach it
  - Start example:
    ```bash
    OLLAMA_HOST=0.0.0.0 ollama serve
    ollama pull qwen3.5:9b
    ```
  - From inside Docker, use the host LAN IP `192.168.86.35`, not `localhost`
- Network access to transcript sites and (optionally) Hugging Face for ticker catalogs

### Optional: vLLM instead of Ollama

To switch back to [vLLM](https://docs.vllm.ai) serving `cyankiwi/Qwen3.5-9B-AWQ-4bit` as `qwen3.5-9b` at `http://192.168.86.35:8001/v1`:

1. Set `USE_OLLAMA=false`
2. Set `LLM_BASE_URL=http://192.168.86.35:8001/v1` and `LLM_MODEL=qwen3.5-9b`
3. Set `LLM_API_KEY` only if your vLLM server requires one (do not commit secrets)
4. Example start: `vllm serve cyankiwi/Qwen3.5-9B-AWQ-4bit --served-model-name qwen3.5-9b --port 8001`

These settings are also commented in `docker-compose.yml` and `.env.example`.

## Quick Start (Docker)

1. Clone the repo:
   ```bash
   git clone https://github.com/jiahualihuanahuan/earnings-summarizer.git
   cd earnings-summarizer
   ```

2. Edit `docker-compose.yml` if needed. Defaults use hourly sync and Ollama at `http://192.168.86.35:11434` (`qwen3.5:9b`).

3. Start:
   ```bash
   docker compose up -d --build
   ```

4. Open http://localhost:8085

The container exposes port 8000 internally, mapped to 8085 on the host. Data is persisted in `./data/earnings.db`.

## Manual Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Optional: copy .env.example and export the values, or set them here:
export USE_OLLAMA=true
export OLLAMA_BASE_URL=http://192.168.86.35:11434
export OLLAMA_MODEL=qwen3.5:9b
export OLLAMA_THINK=false
export SYNC_INTERVAL_HOURS=1
export DATABASE_PATH=./data/earnings.db

uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

## Configuration

Environment variables (see `.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `USE_OLLAMA` | `true` | Use Ollama (`true`) or the vLLM OpenAI-compatible backend (`false`) |
| `OLLAMA_BASE_URL` | `http://192.168.86.35:11434` | Ollama server URL (native `/api/chat` and `/api/tags`; no `/v1` suffix) |
| `OLLAMA_MODEL` | `qwen3.5:9b` | Ollama model name for summarization |
| `OLLAMA_THINK` | `false` | When `false`, the Ollama request sends `think: false` to skip Qwen thinking for faster summaries |
| `OLLAMA_NUM_CTX` | `262144` | Context window sent as `options.num_ctx` (the model maximum). Sized for the homelab Ollama server already running `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q4_0` (see "Context window sizing"). Trimmed to `(num_ctx - 2048) * 3` chars = 780,288 at the default. If `ollama ps` shows a CPU/GPU split, use `131072`. On f16 KV, use `65536` (safer) or at most `81920` |
| `OLLAMA_TIMEOUT_S` | `600` | HTTP timeout in seconds for `/api/chat` (and the vLLM fallback). 300s is tight for a prompt near the 260k-token cap; 600s covers a pessimistic prefill estimate on a 10 GB RTX 3080 (see below) |
| `LLM_BASE_URL` | `http://192.168.86.35:8001/v1` | Base URL of the OpenAI-compatible vLLM server (used only when `USE_OLLAMA=false`) |
| `LLM_API_KEY` | (empty) | Optional API key for vLLM. Leave empty unless the server requires one |
| `LLM_MODEL` | `qwen3.5-9b` | vLLM served model name (used only when `USE_OLLAMA=false`) |
| `SYNC_INTERVAL_HOURS` | `1` | How often the background S&P 500 sync runs (hours) |
| `DATABASE_PATH` | `/app/data/earnings.db` | SQLite database path |
| `HF_TOKEN` | (empty) | Optional Hugging Face token (for higher rate limits) |
| `RECENT_SP500_LIMIT` | `9` | Number of recent S&P 500 calls to keep in the dashboard |

## Context window sizing (`OLLAMA_NUM_CTX`)

Default `262144` (the model's maximum) for `qwen3.5:9b` on a 10 GB GPU (RTX 3080). This repo's `docker-compose.yml` starts only the earnings app, not Ollama. The default is sized for the homelab Ollama server, which already runs with `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q4_0`. Quantized KV cache requires flash attention ([Ollama FAQ](https://docs.ollama.com/faq)).

If you are setting up a new Ollama server, put the variables on that server (not in this app):

systemd (`sudo systemctl edit ollama.service`):

```ini
[Service]
Environment="OLLAMA_FLASH_ATTENTION=1"
Environment="OLLAMA_KV_CACHE_TYPE=q4_0"
```

Then `sudo systemctl daemon-reload && sudo systemctl restart ollama`.

Docker:

```bash
docker run --gpus=all -e OLLAMA_FLASH_ATTENTION=1 -e OLLAMA_KV_CACHE_TYPE=q4_0 \
  -e OLLAMA_HOST=0.0.0.0 -p 11434:11434 ollama/ollama
```

### Measured budget (GiB = 2^30 bytes)

Jenny measured **7.4 GB of VRAM at `num_ctx=49152`** with the server already on q4_0 KV. This write-up treats that 7.4 as **7.4 GiB** (nvidia-smi / `ollama ps` figures are usually binary). If the reading was 7400 MiB, that would be 7.23 GiB and the totals below would be about 0.17 GiB lower.

q4_0 packs 32 values in 18 bytes (`ggml_half` scale + 16 bytes of nibbles; [`block_q4_0`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h)), so 0.5625 B/element. Only 8 of 32 layers keep a KV cache (the other 24 are Gated DeltaNet).

| Item | Value | Source |
|------|-------|--------|
| Measured VRAM at 49152, q4_0 KV | 7.4 GiB | homelab measurement |
| KV / token, q4_0 | 2 (K,V) × 8 full-attn layers × 4 KV heads × 256 head_dim × 18/32 B = 9,216 B (9 KiB) | GGUF / [HF config](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/config.json); [block_q4_0](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h) |
| KV(49152, q4_0) | 0.421875 GiB (~0.42 GiB) | 49152 × 9,216 B |
| fixed + overhead | 7.4 − 0.421875 = **6.978125 GiB** | measurement minus q4_0 KV |
| On-disk weights + projector + recurrent | 5.243 + 0.858 + 0.049 = 6.15 GiB | [registry manifest](https://registry.ollama.ai/v2/library/qwen3.5/manifests/9b) |
| Implied compute graph / runtime | 7.4 − 6.15 − 0.42 ≈ 0.83 GiB | consistent with a ~0.5–1 GiB graph |

Totals from `fixed + overhead + KV(window, type)`:

| Cache / window | KV size | Total | Notes |
|----------------|---------|-------|-------|
| q4_0, 131072 (128k) | 1.125 GiB | **8.103 GiB** | Comfortable (~1.4 GiB headroom vs ~9.5 GiB usable). Fallback if 262144 spills to CPU. |
| q4_0, 262144 (256k, default) | 2.25 GiB | **9.228 GiB** | Borderline (~0.27 GiB headroom). Matches the ~9.2 GB estimate. |
| q8_0, 131072 | 2.125 GiB | **9.103 GiB** | Listed for comparison only (q8_0 is 34 B / 32 values = 17,408 B/token). Not a recommended change; the server already uses q4_0. |
| f16, 81920 | 2.5 GiB | **9.478 GiB** | Tighter than 256k at q4_0. Only ~0.02 GiB vs 9.5 GiB usable, so 81920 is itself borderline on f16. **65536** (2.0 GiB KV → **8.978 GiB**) is the safer f16 cap. |
| f16, 262144 | 4.0 GiB | 10.978 GiB | Does not fit. |

If `ollama ps` shows a CPU/GPU split at 262144, set `OLLAMA_NUM_CTX=131072`. Confirm with `ollama ps` (`100% GPU`) and `nvidia-smi`.

The trim formula stays `(num_ctx − 2048) × 3` = 780,288 characters at the default, so a typical 50k-char transcript is sent whole. That cap is ~260k tokens of transcript.

### HTTP timeout (`OLLAMA_TIMEOUT_S`)

The previous 300 s client timeout is tight for a prompt near that cap. Prefill rate for a 9B hybrid (24 linear-attention + 8 full-attention) Q4 model on a 10 GB RTX 3080 is estimated at roughly 800–2000 tokens/s — this is an estimate, not a measured figure, and long-context full-attention layers get slower as the KV cache grows. At that range, 260k tokens of prefill take about 2–5.5 minutes, plus perhaps 1 minute of summary generation. Mid-range (~1000 tok/s) is already ~260 s of prefill, over 300 s once generation is included. The default is therefore **600 s**, which covers the slower end (~700–800 tok/s plus generation). Raise or lower `OLLAMA_TIMEOUT_S` after a real timing on the homelab.

## API Endpoints

- `GET /` — Web UI
- `GET /api/status` — LLM connectivity + current sync status
- `GET /api/recent-sp500` — Latest summarized S&P 500 earnings calls
- `POST /api/sync-sp500` — Trigger a background sync immediately
- `GET /api/search-companies?q=` — Company autocomplete
- `GET /api/transcript/{symbol}?force=false&model=` — Fetch + summarize a company (or return cached)

## Architecture

- **FastAPI** backend (`app/main.py`)
- **Multi-source scraper** (curl_cffi + BeautifulSoup): Seeking Alpha → Benzinga → Motley Fool → Yahoo Finance
- **Ollama** (`/api/chat`) for local summarization, with optional **vLLM / OpenAI-compatible** fallback
- **SQLite** for companies and transcripts
- **APScheduler** for periodic (default hourly) S&P 500 sync
- **Static frontend** (`app/static/index.html`) with Tailwind + marked.js

## Notes

- Transcript availability depends on source publication speed. Seeking Alpha and Benzinga are typically fastest for large-cap names.
- Summarization quality depends on the local model and transcript length.
- The Ollama client requests `num_ctx` from `OLLAMA_NUM_CTX` (default `262144`), which overrides the server's `OLLAMA_CONTEXT_LENGTH`. This default assumes the server already has `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q4_0`. If `ollama ps` shows a CPU/GPU split, use `131072`. Long transcripts are trimmed to fit; `qwen3.5:9b` has a vision projector, so Ollama returns HTTP 400 instead of silently truncating an oversized prompt. Other clients of the same Ollama (e.g. Open WebUI) that request a different `num_ctx` make Ollama reload the model.
- HTTP errors from Ollama show the status and the server's error text (for example, a prompt that exceeds the context window). "Unreachable" is reserved for connection and timeout failures.
- Run `python3 -m unittest discover -s tests -v` from the repo root to execute the unit tests.
- `data/earnings.db` is included for convenience; delete it to start fresh.

## License

Personal / research use. Not affiliated with any data provider.
