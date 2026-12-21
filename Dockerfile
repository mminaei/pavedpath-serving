# Pinned serving image for pavedpath-serving.
# Base digest pinned to python:3.12-slim-bookworm (linux/amd64) to prevent silent OS/Python drift.
FROM python:3.12-slim-bookworm@sha256:139b4d7d7a59d354cc889099e972f4b3e1652b71ee03209024e74c76660d8ac7

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VLLM_VERSION=0.33.0 \
    MODEL_REPO=hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 \
    MODEL_REVISION=db1f81ad4b8c7e39777509fac66c652eb0a52f91 \
    VLLM_USE_FLASHINFER_SAMPLER=0

# build-essential/cmake/ninja/libpcre2-dev are needed for pinned sdist builds (pypcre)
# and runtime OpenAI Triton C-stub compilation on GPU startup.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    ninja-build \
    pkg-config \
    libpcre2-dev \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt /app/requirements.txt

RUN pip install --no-cache-dir -r /app/requirements.txt && \
    python -c "import importlib.metadata as m; v = m.version('vllm'); assert v == '${VLLM_VERSION}', f'Expected vllm==${VLLM_VERSION}, got {v}'"

EXPOSE 8000

CMD ["sh", "-c", "exec vllm serve \"${MODEL_REPO}\" --revision \"${MODEL_REVISION}\" --host 0.0.0.0 --port 8000 --max-model-len 4096 --gpu-memory-utilization 0.85"]
