# pavedpath-serving

A laptop-scale rebuild and empirical audit of Netflix's paved-path LLM serving thesis: standardize on **vLLM** behind an OpenAI-compatible front door (and evaluate **NVIDIA Triton** as a unified hosting layer), enforce version-pinned container builds and automated canary rollbacks, and carry house-adapted **QLoRA** recommendation adapters on the same serving platform—measured head-to-head against do-it-yourself **Hugging Face Transformers** on identical model weights.

## Locked Model & Pinned Stack

| Component | Exact Pin | Source |
| --- | --- | --- |
| Locked Serving Model | `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` (`5.34 GiB`) | [results/environment.md](results/environment.md) |
| Model Revision SHA | `db1f81ad4b8c7e39777509fac66c652eb0a52f91` (no fallback used) | [results/environment.md](results/environment.md) |
| Hardware | NVIDIA GeForce RTX 5080 Laptop GPU (`16,303 MiB`), WSL2, Driver `616.56` | [results/environment.md](results/environment.md) |
| Python / PyTorch / CUDA | `Python 3.12.16` / `torch==2.14.0+cu130` / CUDA `13.0` | [requirements.txt](requirements.txt) |
| vLLM / Transformers / AutoAWQ | `vllm==0.33.0` / `transformers==5.20.2` / `autoawq==0.2.9` | [requirements.txt](requirements.txt) |
| Triton Container Pin | `nvcr.io/nvidia/tritonserver:26.11-vllm-python-py3` (Triton `2.75.0`) | [scripts/run_triton.sh](scripts/run_triton.sh) |

## Headline Mixed-Workload Results (Identical AWQ Weights)

Every offline comparison ran both engines in isolated clean-VRAM processes on identical `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` weights, identical token IDs (`add_special_tokens=False` on chat-rendered prompts), and `temperature=0.0` (with explicit `use_cache=True` in Transformers to override the checkpoint's `"use_cache": false` export flag).

| Workload | Dataset | vLLM Quality / Agreement | HF Transformers Quality / Agreement | vLLM Speed | HF Transformers Speed | Speedup (vLLM / HF) | Report |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| **Generation** (`max_tokens=256`) | 32 prompts (`6,173` out tok) | `6,173` tokens (same-prompt parity verified) | `6,173` tokens (same-prompt parity verified) | **`118.05 tok/s`** single / **`1,997.93 tok/s`** batch-32 | `35.37 tok/s` single / `444.47 tok/s` batch-32 | **`3.34x`** single / **`4.50x`** batch-32 | [benchmark_generation.md](results/benchmark_generation.md) |
| **Embeddings** (`MEAN` pooled, L2) | 128 texts (8 twin pairs) | `7/8` pairs rank twin #1; **`0.999999`** mean / **`0.999997`** min cos vs HF | `7/8` pairs rank twin #1 | **`73.12 texts/s`** single / **`187.44 texts/s`** batch-128 | `35.69 texts/s` single / `96.97 texts/s` batch-128 | **`2.05x`** single / **`1.93x`** batch-128 | [benchmark_embeddings.md](results/benchmark_embeddings.md) |
| **Prefill-Only Scoring** ($\sum \log P(C \mid Q)$) | 24 queries × 10 cands (`240` pairs) | **`24/24` (100%)** top-1 agree; **`0.99949`** mean Spearman vs HF | Baseline reference (`mean |Δlogp| = 0.0242`) | **`111.30 prompts/s`** (`4,126.8 in-tok/s`) batched | `38.49 prompts/s` (`1,427.1 in-tok/s`) batched | **`2.89x`** batched (`1.99x` single) | [benchmark_scoring.md](results/benchmark_scoring.md) |
| **Structured Output** (Person JSON Schema) | 40 invoice docs | **`100.0%`** JSON / **`100.0%`** schema / `100.0%` exact (grammar-enforced) | `100.0%` JSON / `100.0%` schema / `100.0%` exact (prompt-only) | **`373.4 ms`** single / **`53.12 docs/s`** batch-40 | `1240.5 ms` single / `9.72 docs/s` batch-40 | **`3.32x`** single / **`5.46x`** batch-40 | [benchmark_extraction.md](results/benchmark_extraction.md) |

## OpenAI-Compatible Front Door (`vllm serve`)

Streaming SSE load test (`benchmarks/load_test.py`) over all 32 generation prompts (`temperature=0`, `max_tokens=256`, `/v1/chat/completions` verified HTTP `200`, Prometheus `/metrics` scraped at `0.25 s` during concurrency `32`):

| Concurrency | TTFT Mean / p50 / p99 (ms) | ITL p50 (ms/tok) | E2E p50 / p99 (ms) | Aggregate Output tok/s | Errors |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `25.2 / 26.0 / 36.0` | `8.42` | `2170.1 / 2188.6` | **`117.48`** | `0` |
| 8 | `33.5 / 30.3 / 46.9` | `8.72` | `2255.1 / 2281.2` | **`811.79`** | `0` |
| 32 | `109.6 / 138.6 / 138.9` | `11.83` | `3155.6 / 3157.0` | **`1,956.90`** | `0` |

During concurrency `32`, Prometheus reported **`12.26%`** peak KV cache utilization (`vllm:kv_cache_usage_perc`), `30` peak running / `0` waiting requests, and `1,977` prompt / `6,183` generation tokens ([results/server.md](results/server.md)).

## Platform Layers & Adaptation Summary

- **Triton Hosting Layer ([results/triton.md](results/triton.md)):** NVIDIA's official `tritonserver:26.11-vllm-python-py3` container (Triton `2.75.0`) drifted from our Phase 0 pin (`vllm==0.33.0+908da4f6.dev`, alpha `torch==2.15.0a0`, and `CUDA 13.5`) and imposed a `2.80 GiB` static VRAM tax before model load (`11.81` vs. `14.61 GiB` free on 16 GB). After two genuine attempts (lowering `gpu_memory_utilization` to `0.70` loaded weights and compiled graphs, then hit `cudaErrorUnsupportedPtxVersion` on WSL2 driver `616.56` / CUDA `13.4`), Phase 4 was parked per guardrail—directly illustrating why owning a self-pinned CUDA `13.0` serving image ([Dockerfile](Dockerfile), [results/image_and_ci.md](results/image_and_ci.md)) avoids vendor-container drift.
- **Canary Rollout & Automatic Rollback ([results/canary.md](results/canary.md)):** Against pre-committed thresholds in [`rollout/gate.json`](rollout/gate.json) (`max_error_rate <= 2.0%`, `p99 <= 3282.9 ms`), the healthy canary passed (`0.0%` errors, `2173.2 ms` p99) and promoted automatically to 100% (`72/72` served cleanly), running sequentially as real vLLM processes because 16 GB VRAM cannot hold two 8B AWQ instances simultaneously. The poisoned canary (`truncated_max_model_len=192`) tripped `64.3%` real HTTP 400 errors, failed the gate automatically, and rolled back to stable with post-rollback verification proving `0/72` requests reached the canary (`72/72` succeeded on stable).
- **QLoRA Fine-Tune & Adapter Serving ([results/finetune.md](results/finetune.md)):** A rank-16 QLoRA adapter trained for 300 steps (`65.0 min`, `13.80 GiB` peak VRAM) on 2,000 zero-leakage MovieLens 25M examples using unquantized BF16 base weights in 4-bit NF4 lifted held-out 200-user top-1 accuracy from **`22.50%`** (`45/200`) to **`90.50%`** (`181/200`, `+68.00 pp`). Because 16 GB VRAM could not hold unquantized BF16 base weights + LoRA (Rung 1), the adapter served live via Rung 2 (`vllm serve --enable-lora` on the locked AWQ serving weights), answering `10/10` held-out HTTP `/v1/chat/completions` requests correctly.

## Explicit Limitations

1. **Single laptop GPU (16 GB VRAM):** Measurements reflect one RTX 5080 Laptop GPU under WSL2 WDDM, not multi-GPU H100/B200 tensor-parallel datacenter clusters, disaggregated prefill/decode pools, or multi-node autoscaling.
2. **4-bit AWQ serving checkpoint:** Benchmarks compare INT4 AWQ weights (`hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4`), where AutoAWQ's pure-Python/Triton GEMM path in Transformers lacks fused Marlin kernels; FP8/BF16 datacenter speedups will differ in magnitude.
3. **Triton load delta unmeasured on host driver `616.56`:** Triton `26.11`'s CUDA `13.5` FlashAttention PTX failed on WSL2 driver `616.56` (CUDA `13.4` UMD, no forward-compat support on WSL2), so Phase 4 measured Triton's version drift and `2.80 GiB` VRAM tax but could not collect live Triton latency/throughput tables.
4. **Sequential canary processes:** Because 16 GB VRAM rejected two concurrent 8B AWQ vLLM processes, Phase 6 verified real server lifecycle, gate evaluation, promotion, and post-rollback zero-canary routing sequentially rather than simultaneously.
5. **Small fixed benchmark slices & clean extraction prompts:** The 32-prompt generation set, 128-text embeddings set, 24-query scoring set, and 40 clean single-record extraction documents (where even plain HF prompting scored `100%` at `temperature=0`) are too small to surface rare 1-in-1,000 format failures or long-context (`>4k` token) KV-cache pressure.
6. **1-of-10 verbalized ranking vs. full-catalog retrieval:** The Phase 7 QLoRA accuracy jump (`22.5% -> 90.5%`) is evaluated on 1 positive vs. 9 uniform train-catalog negatives using a standalone evaluator (Project 3's harness is not yet built), which is dramatically easier than Project 1's 59,047-item full-catalog ranking.
7. **Loopback HTTP & CPU-only CI:** Load tests ran over `127.0.0.1` without TLS/gateway hops, and GitHub Actions CI verifies pins, CPU tests, and Docker build only—GPU execution depends on local `scripts/smoke_gpu.sh`.

## Key Reports

- [Environment & Pins](results/environment.md)
- [Generation Benchmark](results/benchmark_generation.md) | [Embeddings](results/benchmark_embeddings.md) | [Prefill Scoring](results/benchmark_scoring.md) | [Structured Output](results/benchmark_extraction.md)
- [Bare vLLM Server Load Test](results/server.md) | [Triton Hosting Layer (Parked)](results/triton.md)
- [Pinned Image & CI](results/image_and_ci.md) | [Canary & Automatic Rollback](results/canary.md) | [QLoRA Fine-Tune & Adapter Serving](results/finetune.md)
- [One-Page Decision Memo](results/decision_memo.md) | [Final Run Report](results/FINAL_REPORT.md)
