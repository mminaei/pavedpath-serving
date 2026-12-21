# OpenAI-Compatible Server Load Test (Bare vLLM Front Door)

- **Model:** `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` (revision `db1f81ad4b8c7e39777509fac66c652eb0a52f91`)
- **Endpoint:** `http://127.0.0.1:8000/v1/completions` (streaming SSE, `temperature=0.0`, `max_tokens=256`, 32 prompts from `benchmarks/prompts_generation_v1.jsonl`)
- **Chat Completions Smoke Check (`/v1/chat/completions`):** `HTTP 200`

## Load Test Results (Concurrency 1, 8, and 32)

| Concurrency | TTFT Mean / p50 / p99 (ms) | ITL Mean / p50 / p99 (ms/tok) | E2E Mean / p50 / p99 (ms) | Wall (s) | Output Tokens | Aggregate tok/s | Errors |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 25.2 / 26.0 / 36.0 | 8.42 / 8.42 / 8.58 | 1644.6 / 2170.1 / 2188.6 | 52.63 | 6183 | **117.48** | 0 |
| 8 | 33.5 / 30.3 / 46.9 | 8.67 / 8.72 / 8.80 | 1711.7 / 2255.1 / 2281.2 | 7.62 | 6183 | **811.79** | 0 |
| 32 | 109.6 / 138.6 / 138.9 | 12.05 / 11.83 / 13.98 | 2392.6 / 3155.6 / 3157.0 | 3.16 | 6183 | **1956.90** | 0 |

## Prometheus `/metrics` Captured During Concurrency-32 Run

- **Snapshots scraped (0.25s interval):** `14`
- **Peak KV Cache Utilization (`vllm:kv_cache_usage_perc`):** **`12.26%`**
- **Peak Running / Waiting Requests:** `30.0` running / `0.0` waiting
- **Server Counter Deltas:** `1977` prompt tokens, `6183` generation tokens (`1956.9 tok/s` over wall window)

## What the HTTP Server Adds Beyond Offline Engine Numbers

The offline Phase 1 benchmark already proved vLLM's raw GPU kernel speed (`118 tok/s` single-stream, `1,998 tok/s` all-32-at-once). Wrapping the same engine in `vllm serve` adds the operational front door that production clients actually consume: an OpenAI-compatible HTTP/SSE API, streaming time-to-first-token delivery instead of waiting for full completions, dynamic continuous batching as independent concurrent clients arrive and depart at concurrency 8 and 32, and live Prometheus `/metrics` visibility into KV cache saturation and queue depth—at only a small HTTP/SSE framing cost relative to the offline engine.
