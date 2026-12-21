#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE_TAG="${IMAGE_TAG:-pavedpath-serving:pinned}"
CONTAINER_NAME="${CONTAINER_NAME:-pavedpath-smoke-gpu}"

echo "=== Building pinned Docker image (${IMAGE_TAG}) ==="
docker build -t "${IMAGE_TAG}" "${REPO_ROOT}"

docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
cleanup() {
  docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "=== Starting container with GPU access ==="
docker run -d \
  --name "${CONTAINER_NAME}" \
  --gpus all \
  --shm-size=2g \
  -v "${HOME}/.cache/huggingface:/root/.cache/huggingface" \
  -p 8000:8000 \
  "${IMAGE_TAG}" >/dev/null

echo "=== Waiting for /health ==="
READY=0
for i in $(seq 1 300); do
  if curl -sf http://127.0.0.1:8000/health >/dev/null; then
    echo "Container healthy after ${i}s"
    READY=1
    break
  fi
  if [ "$(docker inspect -f '{{.State.Running}}' "${CONTAINER_NAME}" 2>/dev/null || echo false)" != "true" ]; then
    echo "Container exited prematurely:"
    docker logs --tail 60 "${CONTAINER_NAME}"
    exit 1
  fi
  sleep 1
done

if [ "${READY}" -ne 1 ]; then
  echo "Timed out waiting for /health"
  docker logs --tail 60 "${CONTAINER_NAME}"
  exit 1
fi

echo "=== In-container package versions ==="
docker exec "${CONTAINER_NAME}" python -c \
  "import torch, transformers, vllm; print(f'vllm={vllm.__version__} torch={torch.__version__} cuda={torch.version.cuda} transformers={transformers.__version__}')"

echo "=== Sending completion request ==="
curl -sf http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4",
    "messages": [{"role": "user", "content": "Explain why version pinning matters in GPU serving containers in one sentence."}],
    "temperature": 0.0,
    "max_tokens": 64
  }' | python3 -m json.tool

echo "=== GPU smoke check passed ==="
