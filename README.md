# pavedpath-serving

Laptop-scale rebuild of a paved-path LLM serving platform (vLLM hosted inside NVIDIA Triton behind an OpenAI-compatible front door) benchmarked head-to-head against a do-it-yourself Hugging Face Transformers baseline on identical weights across a mixed workload (generation, embeddings, prefill-only scoring, and structured output), complete with a version-pinned Docker image and CI pin checks, automated canary rollout with rollback, and a QLoRA MovieLens recommendation adapter served through the same platform.

## Locked Model

- **Serving checkpoint:** `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4`
- **Pinned revision SHA:** `db1f81ad4b8c7e39777509fac66c652eb0a52f91`

## Repository Layout

- `src/` — Engine wrappers (`serve_vllm.py`, `serve_hf.py`), shared tokenization/schema utilities.
- `benchmarks/` — Fixed benchmark datasets (`*_v1.jsonl`) and runners for generation, embeddings, prefill scoring, structured extraction, and HTTP load testing.
- `triton/model_repository/` — NVIDIA Triton vLLM backend model repository (`config.pbtxt`, `1/model.json`; weights excluded).
- `rollout/` — Stable/canary serving configs, pre-committed health gate (`gate.json`), and automated canary/rollback controller.
- `finetune/` — MovieLens 25M verbalized recommendation ranking dataset builder, QLoRA trainer, evaluator, and adapter serving verification.
- `scripts/` — Environment verification, version-pin guard (`check_pins.py`), Triton launcher, and local GPU container smoke test.
- `tests/` — CPU-only schema, dataset, and pin-drift unit tests.
- `results/` — Environment record, benchmark tables, Triton delta, CI/image report, canary verdicts, fine-tune evaluation, decision memo, and final report.

## Results

*To be populated in Phase 8 once all phases complete.*
