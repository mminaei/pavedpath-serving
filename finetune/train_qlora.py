"""QLoRA fine-tuning of unquantized Llama 3.1 8B Instruct (4-bit NF4) on MovieLens ranking.

Explicitly trains on UNQUANTIZED Llama 3.1 8B Instruct base weights loaded in 4-bit NF4
via bitsandbytes; the AWQ serving checkpoint is NEVER fine-tuned.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import HfApi, hf_hub_download
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common import load_jsonl

TRAIN_DATA_PATH = REPO_ROOT / "finetune" / "data" / "train_2000_seed42.jsonl"
CHECKPOINT_DIR = REPO_ROOT / "finetune" / "checkpoints"
ADAPTER_DIR = REPO_ROOT / "finetune" / "adapter"
TRAIN_SUMMARY_PATH = REPO_ROOT / "results" / "raw_finetune_train.json"

OFFICIAL_GATED_BASE = "meta-llama/Meta-Llama-3.1-8B-Instruct"
UNGATED_UNQUANTIZED_BASE = "NousResearch/Meta-Llama-3.1-8B-Instruct"

MAX_SEQ_LENGTH = 1024
MAX_STEPS = 300
SAVE_STEPS = 100
TIMEBOX_SECONDS = 3 * 3600  # 3-hour timebox


class ChatCompletionDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, max_len: int) -> None:
        self.samples: list[dict[str, list[int]]] = []
        eos_id = tokenizer.eos_token_id
        for row in rows:
            prompt_msgs = [
                {"role": "system", "content": row["system_prompt"]},
                {"role": "user", "content": row["user_prompt"]},
            ]
            prompt_str = tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True
            )
            prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
            answer_ids = tokenizer.encode(
                row["target_reply"], add_special_tokens=False
            ) + [eos_id]

            input_ids = (prompt_ids + answer_ids)[:max_len]
            prompt_keep = min(len(prompt_ids), len(input_ids))
            labels = [-100] * prompt_keep + input_ids[prompt_keep:]
            self.samples.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": [1] * len(input_ids),
                    "labels": labels,
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


class PadCollator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        batch_ids = []
        batch_mask = []
        batch_labels = []
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            batch_ids.append(f["input_ids"] + [self.pad_token_id] * pad_n)
            batch_mask.append(f["attention_mask"] + [0] * pad_n)
            batch_labels.append(f["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


class TimeboxAndLossCallback(TrainerCallback):
    def __init__(self, start_time: float, timebox_s: float) -> None:
        self.start_time = start_time
        self.timebox_s = timebox_s
        self.timebox_triggered = False
        self.loss_history: list[dict[str, Any]] = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self.loss_history.append(
                {
                    "step": int(state.global_step),
                    "loss": round(float(logs["loss"]), 5),
                    "learning_rate": logs.get("learning_rate"),
                }
            )
            print(
                f"[qlora] step={state.global_step}/{MAX_STEPS} loss={logs['loss']:.4f} "
                f"elapsed={time.perf_counter() - self.start_time:.0f}s",
                flush=True,
            )

    def on_step_end(self, args, state, control, **kwargs):
        if time.perf_counter() - self.start_time >= self.timebox_s:
            self.timebox_triggered = True
            control.should_save = True
            control.should_training_stop = True
        return control


def resolve_unquantized_base() -> tuple[str, str, str | None]:
    gated_error: str | None = None
    try:
        hf_hub_download(OFFICIAL_GATED_BASE, "config.json")
        info = HfApi().model_info(OFFICIAL_GATED_BASE)
        return OFFICIAL_GATED_BASE, str(info.sha), None
    except Exception as exc:  # noqa: BLE001
        gated_error = f"{type(exc).__name__}: {str(exc).splitlines()[0]}"

    info = HfApi().model_info(UNGATED_UNQUANTIZED_BASE)
    return UNGATED_UNQUANTIZED_BASE, str(info.sha), gated_error


def main() -> None:
    torch.manual_seed(42)
    base_repo, base_sha, gated_err = resolve_unquantized_base()
    print(f"[qlora] Base model: {base_repo} @ {base_sha} (gated probe: {gated_err})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(base_repo, revision=base_sha)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_rows = load_jsonl(TRAIN_DATA_PATH)
    dataset = ChatCompletionDataset(train_rows, tokenizer, max_len=MAX_SEQ_LENGTH)
    seq_lens = [len(s["input_ids"]) for s in dataset.samples]
    print(
        f"[qlora] Tokenized {len(dataset)} examples: min={min(seq_lens)} mean={sum(seq_lens)/len(seq_lens):.1f} max={max(seq_lens)} tokens",
        flush=True,
    )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    model = AutoModelForCausalLM.from_pretrained(
        base_repo,
        revision=base_sha,
        quantization_config=bnb_config,
        dtype=torch.bfloat16,
        device_map={"": 0},
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules="all-linear",
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    trainable_params, total_params = model.get_nb_trainable_parameters()
    print(
        f"[qlora] Trainable params: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.3f}%)",
        flush=True,
    )

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(CHECKPOINT_DIR),
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        warmup_steps=15,
        max_steps=MAX_STEPS,
        save_steps=SAVE_STEPS,
        save_strategy="steps",
        logging_steps=10,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        seed=42,
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )

    cb = TimeboxAndLossCallback(start_time=t0, timebox_s=TIMEBOX_SECONDS)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=PadCollator(tokenizer.pad_token_id),
        callbacks=[cb],
    )

    train_out = trainer.train()
    wall_s = time.perf_counter() - t0
    peak_vram_gib = torch.cuda.max_memory_allocated() / (1024**3)
    peak_reserved_gib = torch.cuda.max_memory_reserved() / (1024**3)

    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ADAPTER_DIR))
    tokenizer.save_pretrained(str(ADAPTER_DIR))

    ckpt_losses: dict[str, float | None] = {}
    by_step = {entry["step"]: entry["loss"] for entry in cb.loss_history}
    for s in (100, 200, 300):
        ckpt_losses[str(s)] = by_step.get(s)

    summary = {
        "base_model_repo": base_repo,
        "base_model_revision": base_sha,
        "official_gated_repo_probe": gated_err,
        "awq_finetuned": False,
        "quantization": "4-bit NF4 (bitsandbytes, double_quant=True, compute_dtype=bfloat16)",
        "lora_config": {
            "r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.05,
            "target_modules": "all-linear",
        },
        "hyperparameters": {
            "learning_rate": 1e-4,
            "lr_scheduler_type": "cosine",
            "warmup_steps": 15,
            "per_device_train_batch_size": 4,
            "gradient_accumulation_steps": 4,
            "effective_batch_size": 16,
            "max_seq_length": MAX_SEQ_LENGTH,
            "max_steps": MAX_STEPS,
            "save_steps": SAVE_STEPS,
            "seed": 42,
        },
        "trainable_params": int(trainable_params),
        "total_params": int(total_params),
        "dataset_tokens_stats": {
            "min": min(seq_lens),
            "mean": round(sum(seq_lens) / len(seq_lens), 1),
            "max": max(seq_lens),
        },
        "global_step_completed": int(train_out.global_step),
        "timebox_cut": cb.timebox_triggered,
        "checkpoint_losses": ckpt_losses,
        "final_train_loss": round(float(train_out.training_loss), 5),
        "loss_history": cb.loss_history,
        "wall_time_s": round(wall_s, 2),
        "peak_vram_allocated_gib": round(peak_vram_gib, 3),
        "peak_vram_reserved_gib": round(peak_reserved_gib, 3),
    }
    TRAIN_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[qlora] DONE in {wall_s:.1f}s | peak_vram={peak_vram_gib:.2f} GiB | ckpt_losses={ckpt_losses}", flush=True)


if __name__ == "__main__":
    main()
