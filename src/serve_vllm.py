"""Offline vLLM single-prompt serving CLI for the locked AWQ model."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

from src.common import (
    DEFAULT_GPU_MEMORY_UTILIZATION,
    DEFAULT_MAX_MODEL_LEN,
    LLAMA3_EOS_TOKEN_IDS,
    MODEL_REPO,
    MODEL_REVISION,
    render_chat_prompt,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", type=str, required=True, help="User prompt text.")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_MODEL_LEN)
    parser.add_argument(
        "--gpu-memory-utilization", type=float, default=DEFAULT_GPU_MEMORY_UTILIZATION
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO, revision=MODEL_REVISION)
    _, token_ids = render_chat_prompt(tokenizer, args.prompt)

    llm = LLM(
        model=MODEL_REPO,
        revision=MODEL_REVISION,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    params = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        stop_token_ids=LLAMA3_EOS_TOKEN_IDS,
    )
    outputs = llm.generate([TokensPrompt(prompt_token_ids=token_ids)], params)
    completion = outputs[0].outputs[0]
    print(completion.text)
    print(f"\n[vllm] output_tokens={len(completion.token_ids)}")


if __name__ == "__main__":
    main()
