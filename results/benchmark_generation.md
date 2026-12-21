# Generation Benchmark: vLLM vs. Hugging Face Transformers

- **Model:** `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` (revision `db1f81ad4b8c7e39777509fac66c652eb0a52f91`)
- **Dataset:** `benchmarks/prompts_generation_v1.jsonl` (`32` fixed prompts: 11 short factual, 11 medium explanation, 10 long-form)
- **Sampling settings:** `temperature=0.0`, `max_tokens=256`, identical Llama 3.1 chat-template token IDs (`add_special_tokens=False`), `2` untimed warmup prompts, each engine isolated in its own process for clean 16 GB VRAM.

> **AWQ Loader & KV Cache Note:** Hugging Face Transformers loads the locked AWQ checkpoint via `transformers + AutoAWQForCausalLM.from_quantized (fuse_layers=False, safetensors=True, device_map={'': 0})` (pinned `autoawq==0.2.9`). Direct `AutoModelForCausalLM.from_pretrained` on `transformers==5.20.2` delegates to `gptqmodel`, which currently fails to import due to an unpinned transitive `tokenicer==0.1.14` breaking change (`ImportError: cannot import name 'Tokenicer'`). Using `AutoAWQForCausalLM.from_quantized` loads the exact locked AWQ safetensors with zero weight substitution. Because the upstream checkpoint `config.json` ships `"use_cache": false`, `use_cache=True` is passed explicitly to `model.generate()` so Hugging Face uses KV caching fairly alongside vLLM.

## Single-Request Latency (32 Prompts, Batch Size 1)

| Engine | Mean (ms) | p50 (ms) | p99 (ms) | Total Output Tokens | Wall Time (s) | Output tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| vLLM (offline) | 1634.1 | 2159.3 | 2165.5 | 6173 | 52.29 | **118.05** |
| HF Transformers (AWQ) | 5452.7 | 7194.6 | 7384.6 | 6173 | 174.53 | **35.37** |

## Batched Throughput (All 32 Prompts Submitted Together)

| Engine | Batch Size | Total Output Tokens | Wall Time (s) | Aggregate Output tok/s |
| --- | ---: | ---: | ---: | ---: |
| vLLM (offline) | 32 | 6173 | 3.09 | **1997.93** |
| HF Transformers (AWQ) | 32 | 6173 | 13.89 | **444.47** |

- **Single-request speedup (vLLM / HF):** `3.34x`
- **Batched-32 speedup (vLLM / HF):** `4.50x`

## Same-Prompt Comparison Pair (`temperature=0`, `gen_12`)

**Prompt:** Explain how continuous batching improves GPU utilization for autoregressive LLM serving compared with static batching.

### vLLM (`output_tokens=256`, `latency=2165.3 ms`)

```text
**Continuous Batching vs Static Batching: Improving GPU Utilization for Autoregressive LLM Serving**

Autoregressive Language Models (LLMs) are widely used in natural language processing tasks, such as text generation and language translation. When serving these models, efficient GPU utilization is crucial to handle a large number of requests. Two batching strategies are commonly used: static batching and continuous batching. In this explanation, we'll discuss how continuous batching improves GPU utilization compared to static batching.

**Static Batching**

In static batching, the model is batched with a fixed number of inputs (e.g., 32 or 64) and processed in a single forward pass. This approach has some limitations:

1.  **Inefficient GPU utilization**: If the batch size is too small, the GPU may not be fully utilized, leading to wasted computational resources. Conversely, if the batch size is too large, the model may not fit in the GPU's memory, causing out-of-memory errors.
2.  **Inconsistent latency**: The latency of processing a batch can vary significantly due to the fixed batch size, leading to inconsistent response times.

**Continuous Batching**

Continuous batching, also known as dynamic batching or adaptive batching, involves processing inputs as they arrive, rather than batching
```

### HF Transformers (`output_tokens=256`, `latency=7210.5 ms`)

```text
**Continuous Batching vs Static Batching: Improving GPU Utilization for Autoregressive LLM Serving**

Autoregressive Language Models (LLMs) are widely used in natural language processing tasks, such as text generation and language translation. When serving these models, efficient GPU utilization is crucial to handle a large number of requests. Two batching strategies are commonly employed: static batching and continuous batching. In this explanation, we'll delve into the differences between these two approaches and how continuous batching improves GPU utilization for autoregressive LLM serving.

**Static Batching**

In static batching, the model is batched in fixed-size groups, and each batch is processed independently. The batch size is typically set to a power of 2 (e.g., 8, 16, 32) to optimize memory access patterns. When a new request arrives, it is added to the current batch. If the batch is full, the model processes the batch and then starts a new one. This approach has some limitations:

1.  **Inefficient GPU utilization**: When the batch is not full, the GPU is underutilized, leading to wasted computational resources.
2.  **Increased latency**: The model has to wait for the batch to be full before processing it, resulting in
```

## What These Numbers Do and Do Not Show

These numbers measure steady-state GPU prefill and autoregressive decode speed on one RTX 5080 Laptop GPU (16 GB) using identical 4-bit AWQ weights, identical chat-template token IDs, and greedy decoding (`temperature=0`, `max_tokens=256`). They show the raw kernel and scheduler advantage of vLLM (fused Marlin/AWQ matmuls, CUDA graphs, and continuous slot scheduling when short prompts finish early inside a 32-prompt batch) over static left-padded `model.generate()` in Transformers, where every sequence waits for the longest completion in the batch. They do **not** measure cold engine startup time, HTTP/network serialization overhead, streaming time-to-first-token under asynchronous arrivals (measured separately in Phase 3), multi-GPU tensor parallelism, or full-precision BF16/FP8 datacenter serving.
