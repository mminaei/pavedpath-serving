# Structured Output Benchmark: vLLM Guided JSON vs. HF Plain Prompting

- **Model:** `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` (revision `db1f81ad4b8c7e39777509fac66c652eb0a52f91`)
- **Dataset:** `benchmarks/extraction_v1.jsonl` (`40` short financial/invoice documents)
- **Schema:** `PERSON_RECORD_SCHEMA` (`name`: string, `date`: `YYYY-MM-DD`, `city`: string, `amount`: number, `additionalProperties: false`)
- **Settings:** Frozen plain-English JSON extraction prompt (`temperature=0.0`, `max_tokens=128`), strict `json.loads()` without stripping markdown fences or prose preambles, followed by `jsonschema` validation. vLLM enforces the schema via `StructuredOutputsParams(json=PERSON_RECORD_SCHEMA)` (the `vllm==0.33.0` successor to `GuidedDecodingParams`); HF Transformers uses plain greedy prompting with no grammar constraint.

## Validity & Latency Summary (40 Documents)

| Engine | Valid JSON (`json.loads`) | Valid Schema | Exact Field Match | Single Mean (ms) | Single p50 (ms) | Single p99 (ms) | Batched-40 docs/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vLLM (Guided JSON) | **100.0%** (40/40) | **100.0%** (40/40) | 100.0% (40/40) | 373.4 | 375.1 | 405.2 | **53.12** |
| HF Transformers (Plain Prompt) | **100.0%** (40/40) | **100.0%** (40/40) | 100.0% (40/40) | 1240.5 | 1244.0 | 1369.4 | **9.72** |

## What These Numbers Do and Do Not Show

On this clean 40-document single-record slice at `temperature=0`, Llama 3.1 8B Instruct honored the explicit JSON prompt on every document even under plain Hugging Face prompting (`100.0%` valid JSON, `100.0%` schema-valid, `100.0%` exact field match), so this particular small dataset did not trigger the prompt-only format-drift failure mode. Even so, vLLM's `StructuredOutputsParams` delivered the same `100.0%` validity and exact-field accuracy with a hard grammar guarantee (removing tail risk under `temperature > 0`, noisier multi-paragraph inputs, nested schemas, or checkpoint upgrades) while running `3.32x` faster per document (`373.4 ms` vs `1240.5 ms` mean) and `5.46x` faster batched (`53.12` vs `9.72 docs/s`). Grammar constraints guarantee structural conformance—not semantic truthfulness—and this 40-document slice is too small and uniform to measure rare 1-in-1000 formatting failures.
