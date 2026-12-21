"""Hugging Face Transformers AWQ single-prompt serving CLI for the locked model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from src.common import (
    LLAMA3_EOS_TOKEN_IDS,
    MODEL_REPO,
    MODEL_REVISION,
    load_hf_awq_model,
    render_chat_prompt,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", type=str, required=True, help="User prompt text.")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--awq-backend",
        type=str,
        default=None,
        help="Optional explicit AwqConfig backend (e.g. 'torch_awq', 'gemm').",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model, tokenizer, loader_note = load_hf_awq_model(
        model_repo=MODEL_REPO,
        revision=MODEL_REVISION,
        backend=args.awq_backend,
    )
    _, token_ids = render_chat_prompt(tokenizer, args.prompt)
    input_ids = torch.tensor([token_ids], dtype=torch.long, device="cuda")
    attention_mask = torch.ones_like(input_ids)

    gen_kwargs: dict[str, object] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": args.max_tokens,
        "do_sample": args.temperature > 0.0,
        "use_cache": True,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": LLAMA3_EOS_TOKEN_IDS,
    }
    if args.temperature > 0.0:
        gen_kwargs["temperature"] = args.temperature
    else:
        gen_kwargs["temperature"] = None
        gen_kwargs["top_p"] = None

    with torch.inference_mode():
        output_ids = model.generate(**gen_kwargs)

    gen_tokens = output_ids[0][len(token_ids) :]
    # Exclude trailing EOS token from output count when comparing with vLLM token_ids.
    gen_list = gen_tokens.tolist()
    while gen_list and gen_list[-1] in LLAMA3_EOS_TOKEN_IDS:
        gen_list.pop()
    text = tokenizer.decode(gen_list, skip_special_tokens=True)
    print(text)
    print(f"\n[hf] output_tokens={len(gen_list)} loader={loader_note}")


if __name__ == "__main__":
    main()
