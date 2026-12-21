"""Phase 2b Prefill-only Scoring benchmark: vLLM prompt_logprobs vs HF forward pass."""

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

import numpy as np
from scipy.stats import spearmanr

from src.common import (
    DEFAULT_GPU_MEMORY_UTILIZATION,
    MODEL_REPO,
    MODEL_REVISION,
    load_jsonl,
)

SCORING_PATH = REPO_ROOT / "benchmarks" / "scoring_v1.jsonl"
RAW_OUT_PATH = REPO_ROOT / "results" / "raw_scoring.json"
MD_OUT_PATH = REPO_ROOT / "results" / "benchmark_scoring.md"
MAX_MODEL_LEN = 2048
WARMUP_COUNT = 2


def _build_pairs(queries: list[dict[str, Any]], tokenizer: Any) -> list[dict[str, Any]]:
    """Build exact BPE-boundary-safe (query, candidate) token ID sequences."""
    pairs: list[dict[str, Any]] = []
    for q in queries:
        prefix_ids = tokenizer.encode(f"Query: {q['query']}\nPassage:", add_special_tokens=True)
        for cand in q["candidates"]:
            cand_ids = tokenizer.encode(" " + cand["text"], add_special_tokens=False)
            full_ids = prefix_ids + cand_ids
            pairs.append(
                {
                    "query_id": q["query_id"],
                    "cand_id": cand["cand_id"],
                    "relevant": bool(cand["relevant"]),
                    "prefix_len": len(prefix_ids),
                    "cand_len": len(cand_ids),
                    "full_ids": full_ids,
                }
            )
    return pairs


def run_vllm_worker(queries: list[dict[str, Any]], out_json: Path) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO, revision=MODEL_REVISION)
    pairs = _build_pairs(queries, tokenizer)
    prompts = [TokensPrompt(prompt_token_ids=p["full_ids"]) for p in pairs]
    total_input_tokens = sum(len(p["full_ids"]) for p in pairs)

    llm = LLM(
        model=MODEL_REPO,
        revision=MODEL_REVISION,
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=DEFAULT_GPU_MEMORY_UTILIZATION,
    )
    # vLLM generate() requires max_tokens >= 1; prompt_logprobs=0 returns the logprob of each prompt token.
    params = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0)

    for i in range(WARMUP_COUNT):
        llm.generate([prompts[i]], params, use_tqdm=False)

    def _extract_score(out: Any, pair: dict[str, Any]) -> float:
        plp = out.prompt_logprobs
        full_ids = pair["full_ids"]
        total = 0.0
        for pos in range(pair["prefix_len"], len(full_ids)):
            tok_id = full_ids[pos]
            entry = plp[pos]
            total += float(entry[tok_id].logprob)
        return total

    # Batched: all 240 pairs submitted together
    t_b0 = time.perf_counter()
    batch_outs = llm.generate(prompts, params, use_tqdm=False)
    batch_wall_s = time.perf_counter() - t_b0
    scores = [_extract_score(o, p) for o, p in zip(batch_outs, pairs)]

    # Single-pair sequential timing across all 240 pairs
    t_s0 = time.perf_counter()
    for idx, p in enumerate(prompts, start=1):
        llm.generate([p], params, use_tqdm=False)
        if idx % 60 == 0:
            print(f"[vllm-score] single {idx}/{len(prompts)}", flush=True)
    single_wall_s = time.perf_counter() - t_s0

    result = {
        "engine": "vllm",
        "status": "ok",
        "num_pairs": len(pairs),
        "total_input_tokens": total_input_tokens,
        "single": {
            "wall_time_s": round(single_wall_s, 3),
            "prompts_per_s": round(len(pairs) / single_wall_s, 2),
            "input_tok_per_s": round(total_input_tokens / single_wall_s, 1),
        },
        "batched": {
            "wall_time_s": round(batch_wall_s, 3),
            "prompts_per_s": round(len(pairs) / batch_wall_s, 2),
            "input_tok_per_s": round(total_input_tokens / batch_wall_s, 1),
        },
        "scores": [
            {
                "query_id": p["query_id"],
                "cand_id": p["cand_id"],
                "relevant": p["relevant"],
                "logprob_sum": round(s, 6),
                "cand_len": p["cand_len"],
            }
            for p, s in zip(pairs, scores)
        ],
    }
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    del llm
    time.sleep(1.5)
    sys.stdout.flush()
    os._exit(0)


def run_hf_worker(queries: list[dict[str, Any]], out_json: Path) -> None:
    import torch
    import torch.nn.functional as F
    from src.common import load_hf_awq_model

    try:
        model, tokenizer, loader_note = load_hf_awq_model(MODEL_REPO, MODEL_REVISION)
        pairs = _build_pairs(queries, tokenizer)
        total_input_tokens = sum(len(p["full_ids"]) for p in pairs)
        pad_id = int(tokenizer.pad_token_id)

        def _score_single(pair: dict[str, Any]) -> float:
            full_ids = pair["full_ids"]
            ids = torch.tensor([full_ids], dtype=torch.long, device="cuda")
            with torch.inference_mode():
                logits = model(input_ids=ids, use_cache=False).logits
                logp = F.log_softmax(logits[0, :-1, :].float(), dim=-1)
                target = ids[0, 1:]
                tok_lp = logp.gather(1, target.unsqueeze(-1)).squeeze(-1)
                start = pair["prefix_len"] - 1
                end = len(full_ids) - 1
                return float(tok_lp[start:end].sum().item())

        for i in range(WARMUP_COUNT):
            _score_single(pairs[i])
        torch.cuda.synchronize()

        # Single-pair forward pass timing across all 240 pairs
        scores: list[float] = []
        t_s0 = time.perf_counter()
        for idx, p in enumerate(pairs, start=1):
            scores.append(_score_single(p))
            if idx % 60 == 0:
                print(f"[hf-score] single {idx}/{len(pairs)}", flush=True)
        torch.cuda.synchronize()
        single_wall_s = time.perf_counter() - t_s0

        # Batched forward pass: 10 candidates per query (24 batches of 10, right-padded)
        t_b0 = time.perf_counter()
        batch_scores: list[float] = []
        for q_idx in range(0, len(pairs), 10):
            chunk = pairs[q_idx : q_idx + 10]
            max_len = max(len(p["full_ids"]) for p in chunk)
            b_ids = torch.tensor(
                [p["full_ids"] + [pad_id] * (max_len - len(p["full_ids"])) for p in chunk],
                dtype=torch.long,
                device="cuda",
            )
            b_mask = torch.tensor(
                [[1] * len(p["full_ids"]) + [0] * (max_len - len(p["full_ids"])) for p in chunk],
                dtype=torch.long,
                device="cuda",
            )
            with torch.inference_mode():
                logits = model(input_ids=b_ids, attention_mask=b_mask, use_cache=False).logits
                logp = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
                targets = b_ids[:, 1:]
                tok_lp = logp.gather(2, targets.unsqueeze(-1)).squeeze(-1)
                for row_i, p in enumerate(chunk):
                    s = p["prefix_len"] - 1
                    e = len(p["full_ids"]) - 1
                    batch_scores.append(float(tok_lp[row_i, s:e].sum().item()))
        torch.cuda.synchronize()
        batch_wall_s = time.perf_counter() - t_b0

        result = {
            "engine": "hf",
            "status": "ok",
            "loader_note": loader_note,
            "num_pairs": len(pairs),
            "total_input_tokens": total_input_tokens,
            "single": {
                "wall_time_s": round(single_wall_s, 3),
                "prompts_per_s": round(len(pairs) / single_wall_s, 2),
                "input_tok_per_s": round(total_input_tokens / single_wall_s, 1),
            },
            "batched": {
                "batch_note": "24 per-query batches of 10 candidates",
                "wall_time_s": round(batch_wall_s, 3),
                "prompts_per_s": round(len(pairs) / batch_wall_s, 2),
                "input_tok_per_s": round(total_input_tokens / batch_wall_s, 1),
            },
            "scores": [
                {
                    "query_id": p["query_id"],
                    "cand_id": p["cand_id"],
                    "relevant": p["relevant"],
                    "logprob_sum": round(s, 6),
                    "cand_len": p["cand_len"],
                }
                for p, s in zip(pairs, scores)
            ],
            "max_abs_diff_single_vs_batch": round(
                float(max(abs(a - b) for a, b in zip(scores, batch_scores))), 5
            ),
        }
    except Exception as exc:  # noqa: BLE001
        result = {
            "engine": "hf",
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")


def _compute_agreement(vllm_res: dict[str, Any], hf_res: dict[str, Any]) -> dict[str, Any]:
    if vllm_res["status"] != "ok" or hf_res["status"] != "ok":
        return {}
    by_q_v: dict[str, list[tuple[str, float, bool]]] = {}
    by_q_h: dict[str, list[tuple[str, float, bool]]] = {}
    for s in vllm_res["scores"]:
        by_q_v.setdefault(s["query_id"], []).append((s["cand_id"], s["logprob_sum"], s["relevant"]))
    for s in hf_res["scores"]:
        by_q_h.setdefault(s["query_id"], []).append((s["cand_id"], s["logprob_sum"], s["relevant"]))

    top1_agree = 0
    v_rel_top1 = 0
    h_rel_top1 = 0
    rhos: list[float] = []
    diffs: list[float] = []
    for qid in sorted(by_q_v):
        vs = by_q_v[qid]
        hs = by_q_h[qid]
        v_scores = [x[1] for x in vs]
        h_scores = [x[1] for x in hs]
        v_top = int(np.argmax(v_scores))
        h_top = int(np.argmax(h_scores))
        if v_top == h_top:
            top1_agree += 1
        if vs[v_top][2]:
            v_rel_top1 += 1
        if hs[h_top][2]:
            h_rel_top1 += 1
        rho = float(spearmanr(v_scores, h_scores).statistic)
        rhos.append(rho)
        diffs.extend(abs(a - b) for a, b in zip(v_scores, h_scores))

    n_q = len(by_q_v)
    return {
        "num_queries": n_q,
        "top1_agree_count": top1_agree,
        "top1_agree_pct": round(100.0 * top1_agree / n_q, 2),
        "mean_spearman": round(float(np.mean(rhos)), 5),
        "min_spearman": round(float(np.min(rhos)), 5),
        "mean_abs_logprob_diff": round(float(np.mean(diffs)), 4),
        "vllm_relevant_top1": v_rel_top1,
        "hf_relevant_top1": h_rel_top1,
    }


def write_markdown(
    queries: list[dict[str, Any]],
    vllm_res: dict[str, Any],
    hf_res: dict[str, Any],
    agreement: dict[str, Any],
) -> None:
    lines = [
        "# Prefill-Only Scoring Benchmark: vLLM vs. Hugging Face Transformers",
        "",
        f"- **Model:** `{MODEL_REPO}` (revision `{MODEL_REVISION}`)",
        f"- **Dataset:** `benchmarks/scoring_v1.jsonl` (`{len(queries)}` queries × 10 candidate passages = `{vllm_res['num_pairs']}` pairs, `{vllm_res['total_input_tokens']:,}` total input tokens)",
        "- **Score definition:** Exact conditional candidate log-probability $\\sum_{t=|Q|}^{|Q|+|C|-1} \\log P(x_t \\mid x_{<t})$ with boundary-safe concatenated token IDs (`prefix_ids + cand_ids`).",
        "- **API Difference Note:** Hugging Face Transformers executes a pure forward pass (`model(input_ids, use_cache=False).logits`, zero generation). vLLM's `LLM.generate()` requires `max_tokens >= 1` when returning `prompt_logprobs=0`, so each scored pair incurs one mandatory 1-token decode step alongside prefill.",
        "",
        "## Throughput (240 Candidate Pairs)",
        "",
        "| Engine | Mode | Wall Time (s) | Prompts / sec | Input Tokens / sec |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for label, res in [("vLLM (`prompt_logprobs=0`)", vllm_res), ("HF Transformers (forward pass)", hf_res)]:
        if res["status"] == "ok":
            s = res["single"]
            b = res["batched"]
            lines.append(
                f"| {label} | Single (1 pair/call) | {s['wall_time_s']:.3f} | {s['prompts_per_s']:.2f} | {s['input_tok_per_s']:.1f} |"
            )
            lines.append(
                f"| {label} | Batched | {b['wall_time_s']:.3f} | **{b['prompts_per_s']:.2f}** | **{b['input_tok_per_s']:.1f}** |"
            )

    if agreement:
        lines.extend(
            [
                "",
                "## Ranking Agreement Across 24 Queries",
                "",
                f"- **Top-1 candidate agreement (vLLM vs. HF):** **`{agreement['top1_agree_count']}/{agreement['num_queries']}` (`{agreement['top1_agree_pct']:.1f}%`)**",
                f"- **Mean Spearman rank correlation:** **`{agreement['mean_spearman']:.5f}`** (min `{agreement['min_spearman']:.5f}`)",
                f"- **Mean absolute candidate logprob difference:** `{agreement['mean_abs_logprob_diff']:.4f}`",
                f"- **Ground-truth relevant passage ranked #1 (raw logprob sum):** vLLM `{agreement['vllm_relevant_top1']}/{agreement['num_queries']}`, HF `{agreement['hf_relevant_top1']}/{agreement['num_queries']}`",
            ]
        )

    lines.extend(
        [
            "",
            "## What These Numbers Do and Do Not Show",
            "",
            "This benchmark measures prefill-heavy candidate scoring over 240 short `(query, passage)` pairs (~40–55 tokens each) and verifies ranking fidelity between vLLM's Marlin AWQ prefill and Hugging Face's AutoAWQ forward pass. Notice two real-world systems tradeoffs: first, vLLM's offline `generate()` API requires `max_tokens=1` and per-call scheduling overhead when invoked one pair at a time, whereas submitting all 240 pairs together amortizes dispatch and enables prefix-sharing/chunked prefill; second, raw unnormalized $\\sum \\log P(C \\mid Q)$ naturally favors shorter passages when lengths vary (length-normalized scoring or dedicated cross-encoder heads are normally used in production rankers). These numbers do not cover long-context (4k–32k token) prefill saturation where prefix caching dominates even more strongly.",
            "",
        ]
    )
    MD_OUT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["both", "vllm", "hf"], default="both")
    parser.add_argument("--worker-out", type=Path, default=None)
    args = parser.parse_args()

    queries = load_jsonl(SCORING_PATH)
    if args.engine == "vllm":
        assert args.worker_out
        run_vllm_worker(queries, args.worker_out)
        return
    if args.engine == "hf":
        assert args.worker_out
        run_hf_worker(queries, args.worker_out)
        return

    tmp_v = REPO_ROOT / "results" / "_tmp_vllm_score.json"
    tmp_h = REPO_ROOT / "results" / "_tmp_hf_score.json"
    subprocess.run(
        [sys.executable, str(__file__), "--engine", "vllm", "--worker-out", str(tmp_v)],
        check=True,
    )
    subprocess.run(
        [sys.executable, str(__file__), "--engine", "hf", "--worker-out", str(tmp_h)],
        check=True,
    )

    vllm_res = json.loads(tmp_v.read_text(encoding="utf-8"))
    hf_res = json.loads(tmp_h.read_text(encoding="utf-8"))
    tmp_v.unlink(missing_ok=True)
    tmp_h.unlink(missing_ok=True)

    agreement = _compute_agreement(vllm_res, hf_res)
    RAW_OUT_PATH.write_text(
        json.dumps({"vllm": vllm_res, "hf": hf_res, "agreement": agreement}, indent=2),
        encoding="utf-8",
    )
    write_markdown(queries, vllm_res, hf_res, agreement)
    print(f"Wrote {MD_OUT_PATH}: agreement={agreement}", flush=True)


if __name__ == "__main__":
    main()
