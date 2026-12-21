# Canary Rollout & Automatic Rollback Demonstration

- **Target platform:** Bare vLLM OpenAI-compatible server (`hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` @ `db1f81ad4b8c7e39777509fac66c652eb0a52f91`)
- **Request mix:** `72` fixed requests (`32` generation prompts at `max_tokens=256` + `40` structured JSON extraction documents at `max_tokens=128` with `json_schema` decoding), routed at `20%` canary share (`14` canary / `58` stable).
- **Execution mode on 16 GB VRAM:** `sequential_16gb_vram_limit` — Dual-instance startup rejected on 16 GB VRAM (stable=True: ready in 31.1s; canary=False: exited with rc=1: RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}). Executed stable and canary sequentially as real vLLM server processes.

## Pre-Committed Health Gate (`rollout/gate.json`)

Written before any canary run using Phase 3's measured bare-vLLM p99 latency (`2188.6 ms`):

| Metric | Threshold |
| --- | --- |
| Maximum Canary Error Rate | `<= 2.0%` (`0.02`) |
| Maximum Canary p99 Latency | `<= 3282.9 ms` (`1.50x` Phase 3 baseline `2188.6 ms`) |
| Minimum Canary Requests | `>= 10` |

## Demonstration 1: Healthy Canary (Automatic Promotion)

- **Canary config:** `rollout/canary_healthy.json`
- **Timestamps:** start `2026-12-20T20:15:33-06:00` -> canary stage `2026-12-20T20:16:59-06:00` -> gate decision `2026-12-20T20:19:47-06:00` -> post-action verify `2026-12-20T20:19:47-06:00` -> end `2026-12-20T20:20:11-06:00`
- **Gate Verdict:** **`PASS`** -> **`PROMOTE_100_PERCENT`** (all gate checks passed)

| Stage | Server | Requests | Success | Errors | Error Rate | Mean (ms) | p99 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 1 (20% canary) | stable (`:8000`) | 58 | 58 | 0 | 0.0% | 791.3 | 2169.2 |
| Stage 1 (20% canary) | canary (`:8001`) | 14 | 14 | 0 | **0.0%** | 1532.0 | **2173.2** |
| Stage 2 (Post-action) | stable (`:8000`) | **0** | 0 | 0 | 0.0% | 0.0 | 0.0 |
| Stage 2 (Post-action) | canary (`:8001`) | **72** | 72 | 0 | 0.0% | 954.1 | 2235.8 |

## Demonstration 2: Poisoned Canary (`truncated_max_model_len`, Automatic Rollback)

- **Canary config:** `rollout/canary_poisoned.json`
- **Timestamps:** start `2026-12-20T20:20:15-06:00` -> canary stage `2026-12-20T20:20:15-06:00` -> gate decision `2026-12-20T20:23:02-06:00` -> post-action verify `2026-12-20T20:23:02-06:00` -> end `2026-12-20T20:24:13-06:00`
- **Gate Verdict:** **`FAIL`** -> **`ROLLBACK_TO_STABLE`** (error_rate=0.6429 > max=0.0200)

| Stage | Server | Requests | Success | Errors | Error Rate | Mean (ms) | p99 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 1 (20% canary) | stable (`:8000`) | 58 | 58 | 0 | 0.0% | 793.0 | 2176.6 |
| Stage 1 (20% canary) | canary (`:8001`) | 14 | 5 | 9 | **64.3%** | 384.4 | **389.3** |
| Stage 2 (Post-action) | stable (`:8000`) | **72** | 72 | 0 | 0.0% | 955.1 | 2235.0 |
| Stage 2 (Post-action) | canary (`:8001`) | **0** | 0 | 0 | 0.0% | 0.0 | 0.0 |

Sample canary errors triggering automatic rollback:
```text
HTTP 400: {"error":{"message":"max_tokens=256 cannot be greater than max_model_len=192. Please request fewer output tokens. (parameter=max_tokens, value=256)","type":"BadRequestError","param":"max_tokens","code
HTTP 400: {"error":{"message":"max_tokens=256 cannot be greater than max_model_len=192. Please request fewer output tokens. (parameter=max_tokens, value=256)","type":"BadRequestError","param":"max_tokens","code
HTTP 400: {"error":{"message":"max_tokens=256 cannot be greater than max_model_len=192. Please request fewer output tokens. (parameter=max_tokens, value=256)","type":"BadRequestError","param":"max_tokens","code
```
