# Prefill-Only Scoring Benchmark: vLLM vs. Hugging Face Transformers

- **Model:** `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` (revision `db1f81ad4b8c7e39777509fac66c652eb0a52f91`)
- **Dataset:** `benchmarks/scoring_v1.jsonl` (`24` queries × 10 candidate passages = `240` pairs, `8,899` total input tokens)
- **Score definition:** Exact conditional candidate log-probability $\sum_{t=|Q|}^{|Q|+|C|-1} \log P(x_t \mid x_{<t})$ with boundary-safe concatenated token IDs (`prefix_ids + cand_ids`).
- **API Difference Note:** Hugging Face Transformers executes a pure forward pass (`model(input_ids, use_cache=False).logits`, zero generation). vLLM's `LLM.generate()` requires `max_tokens >= 1` when returning `prompt_logprobs=0`, so each scored pair incurs one mandatory 1-token decode step alongside prefill.

## Throughput (240 Candidate Pairs)

| Engine | Mode | Wall Time (s) | Prompts / sec | Input Tokens / sec |
| --- | --- | ---: | ---: | ---: |
| vLLM (`prompt_logprobs=0`) | Single (1 pair/call) | 4.562 | 52.61 | 1950.7 |
| vLLM (`prompt_logprobs=0`) | Batched | 2.156 | **111.30** | **4126.8** |
| HF Transformers (forward pass) | Single (1 pair/call) | 9.056 | 26.50 | 982.6 |
| HF Transformers (forward pass) | Batched | 6.236 | **38.49** | **1427.1** |

## Ranking Agreement Across 24 Queries

- **Top-1 candidate agreement (vLLM vs. HF):** **`24/24` (`100.0%`)**
- **Mean Spearman rank correlation:** **`0.99949`** (min `0.98788`)
- **Mean absolute candidate logprob difference:** `0.0242`
- **Ground-truth relevant passage ranked #1 (raw logprob sum):** vLLM `0/24`, HF `0/24`

## What These Numbers Do and Do Not Show

This benchmark measures prefill-heavy candidate scoring over 240 short `(query, passage)` pairs (~40–55 tokens each) and verifies ranking fidelity between vLLM's Marlin AWQ prefill and Hugging Face's AutoAWQ forward pass. Notice two real-world systems tradeoffs: first, vLLM's offline `generate()` API requires `max_tokens=1` and per-call scheduling overhead when invoked one pair at a time, whereas submitting all 240 pairs together amortizes dispatch and enables prefix-sharing/chunked prefill; second, raw unnormalized $\sum \log P(C \mid Q)$ naturally favors shorter passages when lengths vary (length-normalized scoring or dedicated cross-encoder heads are normally used in production rankers). These numbers do not cover long-context (4k–32k token) prefill saturation where prefix caching dominates even more strongly.
