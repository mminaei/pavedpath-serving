#!/usr/bin/env bash
set -euo pipefail

# Pinned official NVIDIA Triton Inference Server image with the vLLM backend.
TRITON_IMAGE="nvcr.io/nvidia/tritonserver:26.11-vllm-python-py3"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONTAINER_NAME="${TRITON_CONTAINER_NAME:-pavedpath-triton}"

docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

exec docker run --rm \
  --name "${CONTAINER_NAME}" \
  --gpus all \
  --shm-size=2g \
  -e VLLM_USE_FLASHINFER_SAMPLER=0 \
  -v "${HOME}/.cache/huggingface:/root/.cache/huggingface" \
  -v "${REPO_ROOT}/triton/model_repository:/models:ro" \
  -p 8000:8000 \
  -p 8001:8001 \
  -p 8002:8002 \
  "${TRITON_IMAGE}" \
  tritonserver --model-repository=/models
