# Final Run Report — `pavedpath-serving`

- **Run Start Timestamp (Phase 0 start):** `2026-12-20T18:29:58-06:00`
- **Repository:** `mminaei/pavedpath-serving` (`main`)
- **Locked Serving Model:** `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` @ `db1f81ad4b8c7e39777509fac66c652eb0a52f91` (primary model used throughout; fallback `Qwen 2.5 7B AWQ` was **not** needed)
- **Hardware:** AMD Ryzen 9 9955HX3D, 23.6 GiB RAM, NVIDIA GeForce RTX 5080 Laptop GPU (`16,303 MiB`), WSL2, NVIDIA Driver `616.56`

## Phase-by-Phase Status, Evidence, Commits, and Wall-Clock Durations

| Phase | Deliverable | Status | Key Evidence | Commit SHA | Wall Duration |
| --- | --- | --- | --- | --- | ---: |
| **Phase 0** | Scaffold, clean Python 3.12 venv, exact pins, model & template check | **DONE** | [environment.md](environment.md), [requirements.txt](../requirements.txt) | `ea33780` | `103.88 s` (`1m 44s`) |
| **Phase 1** | Both engines (`serve_vllm.py`, `serve_hf.py`) & 32-prompt generation benchmark | **DONE** | [benchmark_generation.md](benchmark_generation.md) (`118.05` vs `35.37 tok/s` single; `1,997.93` vs `444.47 tok/s` batch-32) | `7ea0f6b` | `1,862.82 s` (`31m 03s`) |
| **Phase 2** | Mixed workload: 2a embeddings, 2b prefill scoring, 2c structured output | **DONE** | [benchmark_embeddings.md](benchmark_embeddings.md) (`0.999999` cos), [benchmark_scoring.md](benchmark_scoring.md) (`24/24` top-1, `0.99949` Spearman), [benchmark_extraction.md](benchmark_extraction.md) (`100%`/`100%`, `5.46x` batched) | `d40b34a` | `1,020.65 s` (`17m 01s`) |
| **Phase 3** | Bare vLLM OpenAI-compatible HTTP/SSE server & `/metrics` load test | **DONE** | [server.md](server.md) (`117.48` / `811.79` / `1,956.90 tok/s` at c=1/8/32; `0` errors; `12.26%` peak KV cache) | `e210616` | `202.12 s` (`3m 22s`) |
| **Phase 4** | NVIDIA Triton hosting layer (`26.11-vllm-python-py3`) | **PARKED** | [triton.md](triton.md) (model repo committed; version drift + `2.80 GiB` VRAM tax measured; blocked after 2 genuine attempts by CUDA `13.5` PTX `cudaErrorUnsupportedPtxVersion` on WSL2 driver `616.56`) | `6ba6ded` | `1,069.47 s` (`17m 49s`) |
| **Phase 5** | Digest-pinned `Dockerfile`, `check_pins.py`, CPU tests, GitHub Actions CI, `smoke_gpu.sh` | **DONE** | [image_and_ci.md](image_and_ci.md) (CI run `50709194479` GREEN: `13/13` tests + Docker build; local GPU smoke passed in `166 s`, `vllm=0.33.0`, `cuda=13.0`) | `0b4da56`, `63814eb` | `1,275.77 s` (`21m 16s`) |
| **Phase 6** | Pre-committed health gate & automated canary promotion / rollback | **DONE** | [canary.md](canary.md) (healthy `PASS` -> 100% `72/72`; poisoned `max_model_len=192` `64.3%` HTTP 400 -> `FAIL` -> auto-rollback -> `0/72` canary / `72/72` stable) | `232b4da` | `1,397.57 s` (`23m 18s`) |
| **Phase 7** | MovieLens 25M QLoRA fine-tune (`300` steps), 200-user eval, vLLM LoRA serving | **DONE** | [finetune.md](finetune.md) (`22.50%` -> `90.50%`, `+68.00 pp`; live HTTP serving on Rung 2 AWQ+LoRA `10/10`) | `313a867` | `4,491.11 s` (`1h 14m 51s`) |
| **Phase 8** | Final `README.md`, 1-page `decision_memo.md`, `FINAL_REPORT.md`, final gate | **DONE** | [README.md](../README.md), [decision_memo.md](decision_memo.md), this report (`14/14` CPU tests + `check_pins.py` green) | `7973dee` | `90.26 s` (`1m 30s`) |

- **Total Wall-Clock Time (Phase 0 start to Phase 8 commit):** **`11,513.65 s` (`3h 11m 54s`)** (`2026-12-20T18:29:58-06:00` to `2026-12-20T21:41:52-06:00`; all 5 GitHub Actions CI runs on `main` passed green through run `50722941348`).

## Where Reality Differed From the Brief

1. **Transformers AWQ loader (`transformers==5.20.2` vs. `autoawq` vs. `gptqmodel`):** In `transformers 5.x`, `AutoModelForCausalLM.from_pretrained()` replaced deprecated `autoawq` with `gptqmodel`, which failed to import because its unpinned transitive dependency `tokenicer==0.1.14` removed `Tokenicer`. Direct `AutoAWQForCausalLM.from_quantized(..., fuse_layers=False, safetensors=True, device_map={"": 0})` using pinned `autoawq==0.2.9` loaded the exact locked AWQ safetensors with zero weight substitution or package changes.
2. **Upstream AWQ checkpoint `config.json` shipped `"use_cache": false`:** Initial HF generation ran uncached (`O(N^2)` prefill per decode step, saturating 16 GB VRAM on batch 32). Explicitly passing `use_cache=True` to `model.generate()` restored fair KV-cached generation in Transformers (`35.37` single / `444.47` batch-32 tok/s).
3. **`vllm==0.33.0` API updates:** `GuidedDecodingParams` was replaced by `StructuredOutputsParams(json=...)` in `vllm 0.33.0`; offline `prompt_logprobs=0` requires `max_tokens >= 1` (1 decode token alongside prefill); and offline V1 `EngineCore` subprocess workers required explicit `del llm` teardown before exit to avoid a C++ atexit `SIGABRT`.
4. **Structured output plain-prompt baseline (`100%` vs. expected imperfect):** On our clean 40-document single-record slice at `temperature=0`, plain HF prompting achieved `40/40` (`100.0%`) JSON/schema/exact-match compliance without prompt tuning. We reported the exact measured `100.0%` honestly rather than artificially breaking the prompt; vLLM's guided JSON still delivered `3.32x` lower single latency and `5.46x` higher batched throughput with a formal grammar guarantee.
5. **Phase 4 Triton parked on WSL2 driver `616.56`:** Official `nvcr.io/nvidia/tritonserver:26.11-vllm-python-py3` (Triton `2.75.0`) drifted from our Phase 0 pins (`vllm==0.33.0+908da4f6.dev`, alpha `torch==2.15.0a0`, `CUDA 13.5`), consumed `2.80 GiB` static VRAM before weights loaded, and crashed after weight load with `cudaErrorUnsupportedPtxVersion` because CUDA `13.5` requires Driver `>= 620.70` and WSL2 WDDM does not support CUDA forward compatibility. Parked cleanly after two genuine attempts.
6. **Phase 6 canary execution mode (sequential on 16 GB VRAM):** Dual-instance startup (`stable` + `canary` simultaneously) failed VRAM initialization on 16 GB (`stable=True, canary=False`), so Phase 6 ran real vLLM server processes sequentially (never simulated) and documented that explicitly in `results/canary.md`.
7. **Phase 7 unquantized base mirror & Rung 2 serving:** `meta-llama/Meta-Llama-3.1-8B-Instruct` returned `401 GatedRepoError` without an `HF_TOKEN` on host, so QLoRA trained on the unmodified ungated BF16 mirror `NousResearch/Meta-Llama-3.1-8B-Instruct` (`d10aef7999a2...`). For serving, Rung 1 (BF16 base + LoRA) failed on `14.61 GiB` free VRAM (`< 15.10 GiB` required for 8B BF16 weights), so the ladder stepped cleanly to Rung 2 (`vllm serve --enable-lora` on the locked AWQ weights), serving `10/10` live HTTP requests cleanly without merging or re-quantizing.

## Agent Time & Harness Token Accounting

Token counters below are taken directly from the Antigravity harness log (`transcript.jsonl`) through step `174` (immediately prior to committing Phase 8; the final closing turn writing this commit and final summary is not yet flushed on disk at commit time). No numbers are estimated.

| Agent Role | LLM Steps | Uncached Input Tokens | Cache-Read Input Tokens | Output Tokens |
| --- | ---: | ---: | ---: | ---: |
| Planner (Planning Model) | `25` | `426,633` | `2,910,557` | `73,007` |
| Executor (Execution Model) | `149` | `1,095,706` | `43,435,153` | `152,827` |
| **Combined Total (through step 174)** | **`174`** | **`1,522,339`** | **`46,345,710`** | **`225,834`** |

*(Total prompt tokens processed = `47,868,049`, of which `96.8%` were cache hits; `1,522,339` uncached input + `225,834` output tokens.)*
