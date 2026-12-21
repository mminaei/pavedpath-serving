# Embeddings Benchmark: vLLM vs. Hugging Face Transformers

- **Model:** `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` (revision `db1f81ad4b8c7e39777509fac66c652eb0a52f91`)
- **Dataset:** `benchmarks/texts_embeddings_v1.jsonl` (`128` short texts, including 8 planted near-duplicate pairs)
- **Pooling & Tokenization Parity:** Identical token IDs (`add_special_tokens=True`), `MEAN` pooling over last hidden state in `float32`, L2-normalized. vLLM runs with `runner="pooling", convert="embed", pooler_config=PoolerConfig(pooling_type="MEAN")`; HF Transformers runs `model.model(..., use_cache=False).last_hidden_state` (skipping the unused LM head, matching vLLM's pooling runner).

## Latency & Throughput

| Engine | Single Mean (ms) | Single p50 (ms) | Single p99 (ms) | Single texts/s | Batched-128 Wall (s) | Batched-128 texts/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| vLLM (embed, MEAN) | 13.67 | 13.66 | 15.57 | **73.12** | 0.683 | **187.44** |
| HF Transformers (AWQ, MEAN) | 28.01 | 28.23 | 30.53 | **35.69** | 1.320 | **96.97** |

## Cross-Engine Vector Agreement (128 Texts)

- **Embedding dimension:** `4096`
- **Mean cosine similarity (vLLM vs. HF):** **`0.999999`**
- **Minimum cosine similarity (vLLM vs. HF):** **`0.999997`**
- **Median cosine similarity (vLLM vs. HF):** `0.999999`

## Near-Duplicate Sanity Check (8 Planted Pairs / 16 Directional Queries)

| Engine | Anchor->Twin Rank-1 | Mutual Both-Ways Rank-1 | Directional Rank-1 | Mean Twin Cosine | Mean Unrelated Cosine |
| --- | ---: | ---: | ---: | ---: | ---: |
| vLLM (embed, MEAN) | **7/8** | 7/8 | 14/16 | 0.8660 | 0.5157 |
| HF Transformers (AWQ, MEAN) | **7/8** | 7/8 | 14/16 | 0.8661 | 0.5157 |

## What These Numbers Do and Do Not Show

This benchmark verifies that vLLM's pooling runner and Hugging Face Transformers produce nearly identical mean-pooled representations from the same 4-bit AWQ causal LLM weights and compares their single-text and batched prefill throughput on 128 short texts. Because Llama 3.1 8B Instruct is a causal decoder rather than a contrastively trained bi-encoder, absolute cosine separation between unrelated texts is naturally narrower than a dedicated embedding model (causal hidden states are anisotropic), so the 8-pair sanity check validates directional semantic fidelity rather than MTEB retrieval quality. In production, serving embeddings through the same vLLM engine is most valuable when teams already host a specialized embedding checkpoint on the same serving fleet and want unified batching and operations.
