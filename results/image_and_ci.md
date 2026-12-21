# Pinned Serving Image, CI Verification, and Local GPU Smoke Test

## Pinned Image Specification

- **Dockerfile:** `Dockerfile`
- **Base Image:** `python:3.12-slim-bookworm@sha256:139b4d7d7a59d354cc889099e972f4b3e1652b71ee03209024e74c76660d8ac7` (digest-pinned `linux/amd64`)
- **Dependencies:** Installed verbatim from `requirements.txt` (`pip install --no-cache-dir -r /app/requirements.txt`) with an in-build assertion checking `importlib.metadata.version('vllm') == '0.33.0'`.
- **Pinned Model Env:** `MODEL_REPO=hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4`, `MODEL_REVISION=db1f81ad4b8c7e39777509fac66c652eb0a52f91`, `VLLM_USE_FLASHINFER_SAMPLER=0`.
- **Pin Guard (`scripts/check_pins.py`):** Verifies agreement of `vllm` across `requirements.txt`, `Dockerfile`, and `results/environment.md`; `MODEL_REPO` and `MODEL_REVISION` across `Dockerfile` and `results/environment.md`; and Triton image tag across `scripts/run_triton.sh` and `results/environment.md`.

## GitHub Actions CI Verification (`gh run list` / `gh run view`)

- **Workflow:** `.github/workflows/ci.yml` (actions pinned by full commit SHA, `permissions: contents: read`)
- **Verified Commit:** `0b4da56a6563a8566405e56f2bec2b2d21d87ec6`
- **Run ID:** `50709194479` ([GitHub Actions Run](https://github.com/mminaei/pavedpath-serving/actions/runs/50709194479))
- **Overall Conclusion:** **`success`**
  - `Pin Checks and CPU Unit Tests`: **PASSED** in `8 s` (`scripts/check_pins.py` + `13/13` `pytest` unit tests covering dataset schemas, strict JSON extraction schema validation, and synthetic pin-drift failure checks).
  - `Pinned Docker Image Build (Build Only, No GPU)`: **PASSED** in `14m 16s` (built `pavedpath-serving:ci` from `Dockerfile` and confirmed in-image `vllm==0.33.0` matches `requirements.txt`).

## Local GPU Container Smoke Test (`scripts/smoke_gpu.sh`)

Executed on WSL2 Docker Desktop with `--gpus all` on the NVIDIA GeForce RTX 5080 Laptop GPU (16 GB), mounting `~/.cache/huggingface` read/write into `/root/.cache/huggingface`:

```text
=== Starting container with GPU access ===
=== Waiting for /health ===
Container healthy after 166s
=== In-container package versions ===
vllm=0.33.0 torch=2.14.0+cu130 cuda=13.0 transformers=5.20.2
=== Sending completion request ===
{
    "id": "chatcmpl-92fd5ec17da4a055",
    "object": "chat.completion",
    "created": 1797818469,
    "model": "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4",
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "Version pinning in GPU serving containers matters because it ensures that the exact versions of dependencies, including CUDA, cuDNN, and other libraries, are locked in place, preventing unexpected changes or updates from breaking the application's functionality or performance.",
                "refusal": null,
                "annotations": null,
                "audio": null,
                "function_call": null,
                "reasoning": null
            },
            "logprobs": null,
            "finish_reason": "stop",
            "stop_reason": null,
            "token_ids": null,
            "routed_experts": null,
            "weight_versions": null
        }
    ],
    "service_tier": null,
    "system_fingerprint": "vllm-0.33.0-16aabe8c",
    "usage": {
        "prompt_tokens": 50,
        "total_tokens": 99,
        "completion_tokens": 49,
        "prompt_tokens_details": null,
        "completion_tokens_details": null
    }
}
=== GPU smoke check passed ===
```

Notice the contrast with Phase 4: because this self-owned image pins `torch==2.14.0+cu130` (`CUDA 13.0`) and `vllm==0.33.0` rather than inheriting NVIDIA Triton `26.11`'s bundled `CUDA 13.5` toolchain, it boots and serves the exact locked AWQ weights cleanly on the same WSL2 `616.56` driver.

## What GitHub Actions CI Could Not Verify Without a GPU

Because GitHub-hosted `ubuntu-latest` runners have no NVIDIA GPU, CI **cannot** verify:
1. CUDA runtime compatibility with the host NVIDIA driver (e.g., `cudaErrorUnsupportedPtxVersion` failures like Phase 4).
2. AWQ safetensors weight loading into VRAM, Marlin kernel dispatch, `torch.compile`, or CUDA graph capture on Blackwell (`sm_120`).
3. Live `/health` readiness within memory limits (`gpu_memory_utilization=0.85` on 16 GB VRAM) or end-to-end token generation quality from `/v1/chat/completions`.

All three require the local (or self-hosted GPU runner) execution of `scripts/smoke_gpu.sh`.
