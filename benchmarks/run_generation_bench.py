"""Generation benchmark: vLLM vs Hugging Face Transformers on identical AWQ weights."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common import (
    DEFAULT_GPU_MEMORY_UTILIZATION,
    DEFAULT_MAX_MODEL_LEN,
    LLAMA3_EOS_TOKEN_IDS,
    MODEL_REPO,
    MODEL_REVISION,
    load_jsonl,
    render_chat_prompt,
    summarize_latencies_ms,
)

PROMPTS_PATH = REPO_ROOT / "benchmarks" / "prompts_generation_v1.jsonl"
RAW_OUT_PATH = REPO_ROOT / "results" / "raw_generation.json"
MD_OUT_PATH = REPO_ROOT / "results" / "benchmark_generation.md"
MAX_TOKENS = 256
TEMPERATURE = 0.0
WARMUP_COUNT = 2


def _strip_trailing_eos(token_ids: list[int]) -> list[int]:
    out = list(token_ids)
    while out and out[-1] in LLAMA3_EOS_TOKEN_IDS:
        out.pop()
    return out


def run_vllm_worker(prompts: list[dict[str, Any]], out_json: Path) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO, revision=MODEL_REVISION)
    encoded = [render_chat_prompt(tokenizer, row["prompt"]) for row in prompts]
    token_prompts = [TokensPrompt(prompt_token_ids=ids) for _, ids in encoded]

    t_load0 = time.perf_counter()
    llm = LLM(
        model=MODEL_REPO,
        revision=MODEL_REVISION,
        max_model_len=DEFAULT_MAX_MODEL_LEN,
        gpu_memory_utilization=DEFAULT_GPU_MEMORY_UTILIZATION,
    )
    load_s = time.perf_counter() - t_load0

    params = SamplingParams(
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        stop_token_ids=LLAMA3_EOS_TOKEN_IDS,
    )

    for i in range(WARMUP_COUNT):
        llm.generate([token_prompts[i]], params, use_tqdm=False)

    # (a) Single-request latency over all 32 prompts, 1 at a time
    single_latencies_ms: list[float] = []
    single_outputs: list[dict[str, Any]] = []
    single_total_tokens = 0
    t_single_wall0 = time.perf_counter()
    for row, tp in zip(prompts, token_prompts):
        t0 = time.perf_counter()
        outs = llm.generate([tp], params, use_tqdm=False)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        comp = outs[0].outputs[0]
        n_tok = len(_strip_trailing_eos(list(comp.token_ids)))
        single_latencies_ms.append(dt_ms)
        single_total_tokens += n_tok
        single_outputs.append(
            {
                "id": row["id"],
                "category": row["category"],
                "latency_ms": round(dt_ms, 2),
                "output_tokens": n_tok,
                "text": comp.text,
            }
        )
    single_wall_s = time.perf_counter() - t_single_wall0

    # (b) Batched throughput: all 32 at once
    t_batch0 = time.perf_counter()
    batch_outs = llm.generate(token_prompts, params, use_tqdm=False)
    batch_wall_s = time.perf_counter() - t_batch0
    batch_total_tokens = sum(
        len(_strip_trailing_eos(list(o.outputs[0].token_ids))) for o in batch_outs
    )

    result = {
        "engine": "vllm",
        "status": "ok",
        "loader_note": f"vLLM offline LLM (max_model_len={DEFAULT_MAX_MODEL_LEN}, gpu_memory_utilization={DEFAULT_GPU_MEMORY_UTILIZATION}, VLLM_USE_FLASHINFER_SAMPLER=0)",
        "load_time_s": round(load_s, 2),
        "single": {
            "latency": summarize_latencies_ms(single_latencies_ms),
            "wall_time_s": round(single_wall_s, 3),
            "total_output_tokens": single_total_tokens,
            "output_tok_per_s": round(single_total_tokens / single_wall_s, 2),
        },
        "batched": {
            "batch_size": len(prompts),
            "wall_time_s": round(batch_wall_s, 3),
            "total_output_tokens": batch_total_tokens,
            "output_tok_per_s": round(batch_total_tokens / batch_wall_s, 2),
        },
        "samples": single_outputs,
    }
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")


def run_hf_worker(
    prompts: list[dict[str, Any]],
    out_json: Path,
    awq_backend: str | None = None,
) -> None:
    import torch
    from src.common import load_hf_awq_model

    autoawq_probe_err = None
    try:
        from awq import AutoAWQForCausalLM  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        autoawq_probe_err = f"{type(exc).__name__}: {exc}"

    try:
        t_load0 = time.perf_counter()
        model, tokenizer, loader_note = load_hf_awq_model(
            model_repo=MODEL_REPO,
            revision=MODEL_REVISION,
            backend=awq_backend,
        )
        torch.cuda.synchronize()
        load_s = time.perf_counter() - t_load0

        encoded = [render_chat_prompt(tokenizer, row["prompt"]) for row in prompts]
        gen_common: dict[str, Any] = {
            "max_new_tokens": MAX_TOKENS,
            "do_sample": False,
            "use_cache": True,
            "temperature": None,
            "top_p": None,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": LLAMA3_EOS_TOKEN_IDS,
        }

        for i in range(WARMUP_COUNT):
            ids = torch.tensor([encoded[i][1]], dtype=torch.long, device="cuda")
            mask = torch.ones_like(ids)
            with torch.inference_mode():
                model.generate(input_ids=ids, attention_mask=mask, **gen_common)
            torch.cuda.synchronize()

        # (a) Single-request latency over all 32 prompts, 1 at a time
        single_latencies_ms: list[float] = []
        single_outputs: list[dict[str, Any]] = []
        single_total_tokens = 0
        t_single_wall0 = time.perf_counter()
        for idx, (row, (_, prompt_ids)) in enumerate(zip(prompts, encoded), start=1):
            ids = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
            mask = torch.ones_like(ids)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                out_ids = model.generate(input_ids=ids, attention_mask=mask, **gen_common)
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            gen_list = _strip_trailing_eos(out_ids[0][len(prompt_ids) :].tolist())
            text = tokenizer.decode(gen_list, skip_special_tokens=True)
            single_latencies_ms.append(dt_ms)
            single_total_tokens += len(gen_list)
            single_outputs.append(
                {
                    "id": row["id"],
                    "category": row["category"],
                    "latency_ms": round(dt_ms, 2),
                    "output_tokens": len(gen_list),
                    "text": text,
                }
            )
            if idx % 8 == 0 or idx == len(prompts):
                print(
                    f"[hf-gen] single {idx}/{len(prompts)} last={dt_ms:.0f}ms tok={len(gen_list)}",
                    flush=True,
                )
        single_wall_s = time.perf_counter() - t_single_wall0
        print(f"[hf-gen] single done in {single_wall_s:.1f}s; starting batch-32", flush=True)

        # (b) Batched throughput: all 32 at once with left padding
        max_len = max(len(ids) for _, ids in encoded)
        pad_id = int(tokenizer.pad_token_id)
        batch_input_ids = []
        batch_attn_mask = []
        for _, ids in encoded:
            pad_n = max_len - len(ids)
            batch_input_ids.append([pad_id] * pad_n + ids)
            batch_attn_mask.append([0] * pad_n + [1] * len(ids))
        b_ids = torch.tensor(batch_input_ids, dtype=torch.long, device="cuda")
        b_mask = torch.tensor(batch_attn_mask, dtype=torch.long, device="cuda")

        torch.cuda.synchronize()
        t_batch0 = time.perf_counter()
        with torch.inference_mode():
            batch_out_ids = model.generate(
                input_ids=b_ids, attention_mask=b_mask, **gen_common
            )
        torch.cuda.synchronize()
        batch_wall_s = time.perf_counter() - t_batch0

        batch_total_tokens = 0
        for row_idx in range(len(prompts)):
            gen_list = _strip_trailing_eos(batch_out_ids[row_idx][max_len:].tolist())
            batch_total_tokens += len(gen_list)

        result = {
            "engine": "hf",
            "status": "ok",
            "loader_note": loader_note,
            "autoawq_probe_err": autoawq_probe_err,
            "load_time_s": round(load_s, 2),
            "single": {
                "latency": summarize_latencies_ms(single_latencies_ms),
                "wall_time_s": round(single_wall_s, 3),
                "total_output_tokens": single_total_tokens,
                "output_tok_per_s": round(single_total_tokens / single_wall_s, 2),
            },
            "batched": {
                "batch_size": len(prompts),
                "wall_time_s": round(batch_wall_s, 3),
                "total_output_tokens": batch_total_tokens,
                "output_tok_per_s": round(batch_total_tokens / batch_wall_s, 2),
            },
            "samples": single_outputs,
        }
    except Exception as exc:  # noqa: BLE001
        result = {
            "engine": "hf",
            "status": "failed",
            "autoawq_probe_err": autoawq_probe_err,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")


def write_markdown(prompts: list[dict[str, Any]], vllm_res: dict[str, Any], hf_res: dict[str, Any]) -> None:
    lines: list[str] = [
        "# Generation Benchmark: vLLM vs. Hugging Face Transformers",
        "",
        f"- **Model:** `{MODEL_REPO}` (revision `{MODEL_REVISION}`)",
        f"- **Dataset:** `benchmarks/prompts_generation_v1.jsonl` (`{len(prompts)}` fixed prompts: 11 short factual, 11 medium explanation, 10 long-form)",
        f"- **Sampling settings:** `temperature={TEMPERATURE}`, `max_tokens={MAX_TOKENS}`, identical Llama 3.1 chat-template token IDs (`add_special_tokens=False`), `{WARMUP_COUNT}` untimed warmup prompts, each engine isolated in its own process for clean 16 GB VRAM.",
        "",
    ]

    lines.append(
        f"> **AWQ Loader & KV Cache Note:** Hugging Face Transformers loads the locked AWQ checkpoint via `{hf_res.get('loader_note', 'n/a')}` (pinned `autoawq==0.2.9`). Direct `AutoModelForCausalLM.from_pretrained` on `transformers==5.20.2` delegates to `gptqmodel`, which currently fails to import due to an unpinned transitive `tokenicer==0.1.14` breaking change (`ImportError: cannot import name 'Tokenicer'`). Using `AutoAWQForCausalLM.from_quantized` loads the exact locked AWQ safetensors with zero weight substitution. Because the upstream checkpoint `config.json` ships `\"use_cache\": false`, `use_cache=True` is passed explicitly to `model.generate()` so Hugging Face uses KV caching fairly alongside vLLM."
    )
    lines.append("")

    if hf_res["status"] != "ok":
        lines.extend(
            [
                "## Transformers AWQ Load Failure (Verbatim Error)",
                "",
                "Per guardrail rules, weights were **not** substituted.",
                "",
                "```text",
                hf_res.get("traceback", hf_res.get("error", "unknown error")).strip(),
                "```",
                "",
            ]
        )

    lines.extend(["## Single-Request Latency (32 Prompts, Batch Size 1)", ""])
    lines.append(
        "| Engine | Mean (ms) | p50 (ms) | p99 (ms) | Total Output Tokens | Wall Time (s) | Output tok/s |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for label, res in [("vLLM (offline)", vllm_res), ("HF Transformers (AWQ)", hf_res)]:
        if res["status"] == "ok":
            s = res["single"]
            lat = s["latency"]
            lines.append(
                f"| {label} | {lat['mean_ms']:.1f} | {lat['p50_ms']:.1f} | {lat['p99_ms']:.1f} | {s['total_output_tokens']} | {s['wall_time_s']:.2f} | **{s['output_tok_per_s']:.2f}** |"
            )
        else:
            lines.append(f"| {label} | FAILED | FAILED | FAILED | — | — | — |")

    lines.extend(["", "## Batched Throughput (All 32 Prompts Submitted Together)", ""])
    lines.append("| Engine | Batch Size | Total Output Tokens | Wall Time (s) | Aggregate Output tok/s |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for label, res in [("vLLM (offline)", vllm_res), ("HF Transformers (AWQ)", hf_res)]:
        if res["status"] == "ok":
            b = res["batched"]
            lines.append(
                f"| {label} | {b['batch_size']} | {b['total_output_tokens']} | {b['wall_time_s']:.2f} | **{b['output_tok_per_s']:.2f}** |"
            )
        else:
            lines.append(f"| {label} | 32 | — | — | FAILED |")

    if vllm_res["status"] == "ok" and hf_res["status"] == "ok":
        s_speedup = vllm_res["single"]["output_tok_per_s"] / hf_res["single"]["output_tok_per_s"]
        b_speedup = vllm_res["batched"]["output_tok_per_s"] / hf_res["batched"]["output_tok_per_s"]
        lines.extend(
            [
                "",
                f"- **Single-request speedup (vLLM / HF):** `{s_speedup:.2f}x`",
                f"- **Batched-32 speedup (vLLM / HF):** `{b_speedup:.2f}x`",
            ]
        )

    # Same-prompt comparison pair (gen_12: medium explanation of continuous batching)
    sample_idx = 11  # gen_12
    sample_prompt = prompts[sample_idx]["prompt"]
    v_sample = vllm_res["samples"][sample_idx]
    lines.extend(
        [
            "",
            "## Same-Prompt Comparison Pair (`temperature=0`, `gen_12`)",
            "",
            f"**Prompt:** {sample_prompt}",
            "",
            f"### vLLM (`output_tokens={v_sample['output_tokens']}`, `latency={v_sample['latency_ms']:.1f} ms`)",
            "",
            "```text",
            v_sample["text"].strip(),
            "```",
            "",
        ]
    )
    if hf_res["status"] == "ok":
        h_sample = hf_res["samples"][sample_idx]
        lines.extend(
            [
                f"### HF Transformers (`output_tokens={h_sample['output_tokens']}`, `latency={h_sample['latency_ms']:.1f} ms`)",
                "",
                "```text",
                h_sample["text"].strip(),
                "```",
                "",
            ]
        )

    lines.extend(
        [
            "## What These Numbers Do and Do Not Show",
            "",
            "These numbers measure steady-state GPU prefill and autoregressive decode speed on one RTX 5080 Laptop GPU (16 GB) using identical 4-bit AWQ weights, identical chat-template token IDs, and greedy decoding (`temperature=0`, `max_tokens=256`). They show the raw kernel and scheduler advantage of vLLM (fused Marlin/AWQ matmuls, CUDA graphs, and continuous slot scheduling when short prompts finish early inside a 32-prompt batch) over static left-padded `model.generate()` in Transformers, where every sequence waits for the longest completion in the batch. They do **not** measure cold engine startup time, HTTP/network serialization overhead, streaming time-to-first-token under asynchronous arrivals (measured separately in Phase 3), multi-GPU tensor parallelism, or full-precision BF16/FP8 datacenter serving.",
            "",
        ]
    )
    MD_OUT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--engine", choices=["both", "vllm", "hf"], default="both"
    )
    parser.add_argument("--worker-out", type=Path, default=None)
    parser.add_argument("--awq-backend", type=str, default=None)
    args = parser.parse_args()

    prompts = load_jsonl(PROMPTS_PATH)
    if args.engine == "vllm":
        assert args.worker_out is not None
        run_vllm_worker(prompts, args.worker_out)
        return
    if args.engine == "hf":
        assert args.worker_out is not None
        run_hf_worker(prompts, args.worker_out, awq_backend=args.awq_backend)
        return

    tmp_vllm = REPO_ROOT / "results" / "_tmp_vllm_gen.json"
    tmp_hf = REPO_ROOT / "results" / "_tmp_hf_gen.json"
    for p in (tmp_vllm, tmp_hf):
        if p.exists():
            p.unlink()

    subprocess.run(
        [sys.executable, str(__file__), "--engine", "vllm", "--worker-out", str(tmp_vllm)],
        check=True,
    )
    hf_cmd = [sys.executable, str(__file__), "--engine", "hf", "--worker-out", str(tmp_hf)]
    if args.awq_backend:
        hf_cmd.extend(["--awq-backend", args.awq_backend])
    subprocess.run(hf_cmd, check=True)

    vllm_res = json.loads(tmp_vllm.read_text(encoding="utf-8"))
    hf_res = json.loads(tmp_hf.read_text(encoding="utf-8"))
    tmp_vllm.unlink(missing_ok=True)
    tmp_hf.unlink(missing_ok=True)

    RAW_OUT_PATH.write_text(
        json.dumps({"vllm": vllm_res, "hf": hf_res}, indent=2), encoding="utf-8"
    )
    write_markdown(prompts, vllm_res, hf_res)
    print(f"Wrote {RAW_OUT_PATH} and {MD_OUT_PATH}")
    print(f"vLLM single tok/s={vllm_res['single']['output_tok_per_s']} batch32 tok/s={vllm_res['batched']['output_tok_per_s']}")
    if hf_res["status"] == "ok":
        print(f"HF   single tok/s={hf_res['single']['output_tok_per_s']} batch32 tok/s={hf_res['batched']['output_tok_per_s']}")
    else:
        print(f"HF   FAILED: {hf_res['error']}")


if __name__ == "__main__":
    main()
