"""Evaluate base vs. QLoRA fine-tuned model on the same 200 held-out MovieLens examples."""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common import LLAMA3_EOS_TOKEN_IDS, load_jsonl

EVAL_DATA_PATH = REPO_ROOT / "finetune" / "data" / "eval_200_seed42.jsonl"
ADAPTER_DIR = REPO_ROOT / "finetune" / "adapter"
TRAIN_SUMMARY_PATH = REPO_ROOT / "results" / "raw_finetune_train.json"
EVAL_OUT_PATH = REPO_ROOT / "results" / "raw_finetune_eval.json"

BATCH_SIZE = 16
MAX_NEW_TOKENS = 48


def parse_predicted_letter(raw_output: str, candidates: list[dict[str, Any]]) -> str | None:
    """Deterministically map model output to candidate letter A..J via letter or title match."""
    text = raw_output.strip()
    if not text:
        return None
    # 1. Leading letter pattern (e.g. "C. Toy Story (1995)", "C)", "C:")
    m = re.match(r"^(?:Option\s+|Candidate\s+|Answer:\s*)?([A-J])(?:\s*[\.\)\:\-]|$|\s+)", text)
    if m:
        return m.group(1)

    # 2. Exact candidate title substring match (longest title first to avoid prefix collisions)
    lowered = text.lower()
    for cand in sorted(candidates, key=lambda c: len(c["title"]), reverse=True):
        if cand["title"].lower() in lowered:
            return str(cand["letter"])

    # 3. Standalone capital letter A..J anywhere in short reply
    m2 = re.search(r"\b([A-J])\b", text)
    if m2:
        return m2.group(1)
    return None


def generate_batch_predictions(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    tag: str,
) -> list[dict[str, Any]]:
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)

    prompts_ids: list[list[int]] = []
    for row in rows:
        msgs = [
            {"role": "system", "content": row["system_prompt"]},
            {"role": "user", "content": row["user_prompt"]},
        ]
        rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts_ids.append(tokenizer.encode(rendered, add_special_tokens=False))

    preds: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for start in range(0, len(rows), BATCH_SIZE):
        chunk_rows = rows[start : start + BATCH_SIZE]
        chunk_ids = prompts_ids[start : start + BATCH_SIZE]
        max_len = max(len(ids) for ids in chunk_ids)
        b_ids = torch.tensor(
            [[pad_id] * (max_len - len(ids)) + ids for ids in chunk_ids],
            dtype=torch.long,
            device="cuda",
        )
        b_mask = torch.tensor(
            [[0] * (max_len - len(ids)) + [1] * len(ids) for ids in chunk_ids],
            dtype=torch.long,
            device="cuda",
        )
        with torch.inference_mode():
            out_ids = model.generate(
                input_ids=b_ids,
                attention_mask=b_mask,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
                temperature=None,
                top_p=None,
                pad_token_id=pad_id,
                eos_token_id=LLAMA3_EOS_TOKEN_IDS,
            )
        for i, row in enumerate(chunk_rows):
            gen_toks = out_ids[i][max_len:].tolist()
            while gen_toks and gen_toks[-1] in LLAMA3_EOS_TOKEN_IDS:
                gen_toks.pop()
            text = tokenizer.decode(gen_toks, skip_special_tokens=True).strip()
            pred_letter = parse_predicted_letter(text, row["candidates"])
            correct = pred_letter == row["correct_letter"]
            preds.append(
                {
                    "id": row["id"],
                    "user_id": row["user_id"],
                    "target_reply": row["target_reply"],
                    "correct_letter": row["correct_letter"],
                    "raw_output": text,
                    "predicted_letter": pred_letter,
                    "correct": correct,
                }
            )
        print(
            f"[eval:{tag}] {min(start + BATCH_SIZE, len(rows))}/{len(rows)} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
    return preds


def main() -> None:
    train_summary = json.loads(TRAIN_SUMMARY_PATH.read_text(encoding="utf-8"))
    base_repo = train_summary["base_model_repo"]
    base_sha = train_summary["base_model_revision"]
    eval_rows = load_jsonl(EVAL_DATA_PATH)

    tokenizer = AutoTokenizer.from_pretrained(base_repo, revision=base_sha)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        base_repo,
        revision=base_sha,
        quantization_config=bnb_config,
        dtype=torch.bfloat16,
        device_map={"": 0},
    )
    base_model.eval()

    # (a) Base model evaluation
    t_b0 = time.perf_counter()
    base_preds = generate_batch_predictions(base_model, tokenizer, eval_rows, tag="base")
    base_wall_s = time.perf_counter() - t_b0

    # (b) Fine-tuned LoRA adapter attached to the EXACT same loaded base model
    tuned_model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))
    tuned_model.eval()
    t_t0 = time.perf_counter()
    tuned_preds = generate_batch_predictions(tuned_model, tokenizer, eval_rows, tag="qlora")
    tuned_wall_s = time.perf_counter() - t_t0

    base_correct = sum(1 for p in base_preds if p["correct"])
    tuned_correct = sum(1 for p in tuned_preds if p["correct"])
    n = len(eval_rows)

    side_by_side = []
    for row, bp, tp in zip(eval_rows[:10], base_preds[:10], tuned_preds[:10]):
        side_by_side.append(
            {
                "id": row["id"],
                "user_id": row["user_id"],
                "target": row["target_reply"],
                "base_output": bp["raw_output"],
                "base_correct": bp["correct"],
                "tuned_output": tp["raw_output"],
                "tuned_correct": tp["correct"],
            }
        )

    out = {
        "eval_dataset": "finetune/data/eval_200_seed42.jsonl",
        "num_examples": n,
        "sampling": {"temperature": 0.0, "do_sample": False, "max_new_tokens": MAX_NEW_TOKENS},
        "base": {
            "correct": base_correct,
            "total": n,
            "top1_accuracy_pct": round(100.0 * base_correct / n, 2),
            "unparsed_count": sum(1 for p in base_preds if p["predicted_letter"] is None),
            "wall_time_s": round(base_wall_s, 2),
        },
        "finetuned": {
            "correct": tuned_correct,
            "total": n,
            "top1_accuracy_pct": round(100.0 * tuned_correct / n, 2),
            "unparsed_count": sum(1 for p in tuned_preds if p["predicted_letter"] is None),
            "wall_time_s": round(tuned_wall_s, 2),
        },
        "delta_pp": round(100.0 * (tuned_correct - base_correct) / n, 2),
        "side_by_side_10": side_by_side,
    }
    EVAL_OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"[eval] Base={out['base']['top1_accuracy_pct']}% ({base_correct}/{n}) | "
        f"QLoRA={out['finetuned']['top1_accuracy_pct']}% ({tuned_correct}/{n}) | "
        f"Delta={out['delta_pp']:+.2f} pp",
        flush=True,
    )


if __name__ == "__main__":
    main()
