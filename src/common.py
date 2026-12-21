"""Shared constants, tokenization parity helpers, and metrics utilities."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

MODEL_REPO = "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4"
MODEL_REVISION = "db1f81ad4b8c7e39777509fac66c652eb0a52f91"
LLAMA3_EOS_TOKEN_IDS = [128001, 128008, 128009]
DEFAULT_MAX_MODEL_LEN = 4096
DEFAULT_GPU_MEMORY_UTILIZATION = 0.85


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def render_chat_prompt(
    tokenizer: Any,
    user_text: str,
    system_text: str | None = None,
) -> tuple[str, list[int]]:
    """Render a Llama 3.1 chat prompt and tokenize with add_special_tokens=False.

    Using add_special_tokens=False prevents duplicating <|begin_of_text|>, which
    Llama 3.1's chat template already prepends, guaranteeing bit-for-bit identical
    token IDs across Hugging Face Transformers and vLLM.
    """
    messages: list[dict[str, str]] = []
    if system_text is not None:
        messages.append({"role": "system", "content": system_text})
    messages.append({"role": "user", "content": user_text})
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    token_ids = tokenizer.encode(rendered, add_special_tokens=False)
    return rendered, token_ids


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile over a non-empty list of floats."""
    if not values:
        return math.nan
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return float(ordered[lo])
    frac = rank - lo
    return float(ordered[lo] + frac * (ordered[hi] - ordered[lo]))


def summarize_latencies_ms(latencies_ms: list[float]) -> dict[str, float]:
    return {
        "count": len(latencies_ms),
        "mean_ms": sum(latencies_ms) / len(latencies_ms) if latencies_ms else math.nan,
        "p50_ms": percentile(latencies_ms, 50.0),
        "p99_ms": percentile(latencies_ms, 99.0),
        "min_ms": min(latencies_ms) if latencies_ms else math.nan,
        "max_ms": max(latencies_ms) if latencies_ms else math.nan,
    }


def load_hf_awq_model(
    model_repo: str = MODEL_REPO,
    revision: str = MODEL_REVISION,
    backend: str | None = None,
) -> tuple[Any, Any, str]:
    """Load the locked AWQ checkpoint via Hugging Face Transformers + AutoAWQ.

    Returns (model, tokenizer, loader_note). Never silently substitutes weights.
    """
    from awq import AutoAWQForCausalLM
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    del backend  # AutoAWQ uses its Triton/PyTorch GEMM dequantization path.
    snapshot_dir = snapshot_download(repo_id=model_repo, revision=revision)
    tokenizer = AutoTokenizer.from_pretrained(model_repo, revision=revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = LLAMA3_EOS_TOKEN_IDS[-1]

    awq_wrapper = AutoAWQForCausalLM.from_quantized(
        snapshot_dir,
        fuse_layers=False,
        safetensors=True,
        device_map={"": 0},
    )
    model = awq_wrapper.model
    model.eval()
    loader_note = (
        "transformers + AutoAWQForCausalLM.from_quantized "
        "(fuse_layers=False, safetensors=True, device_map={'': 0})"
    )
    return model, tokenizer, loader_note
