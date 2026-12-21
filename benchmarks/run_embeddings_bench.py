"""Phase 2a Embeddings benchmark: vLLM embed mode vs HF Transformers mean-pooled hidden state."""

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

from src.common import (
    DEFAULT_GPU_MEMORY_UTILIZATION,
    MODEL_REPO,
    MODEL_REVISION,
    load_jsonl,
    summarize_latencies_ms,
)

TEXTS_PATH = REPO_ROOT / "benchmarks" / "texts_embeddings_v1.jsonl"
RAW_OUT_PATH = REPO_ROOT / "results" / "raw_embeddings.json"
MD_OUT_PATH = REPO_ROOT / "results" / "benchmark_embeddings.md"
MAX_MODEL_LEN = 2048
WARMUP_COUNT = 2


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return mat / norms


def _pair_sanity_metrics(rows: list[dict[str, Any]], emb_norm: np.ndarray) -> dict[str, Any]:
    id_to_idx = {row["id"]: i for i, row in enumerate(rows)}
    sim = emb_norm @ emb_norm.T
    np.fill_diagonal(sim, -2.0)

    twin_sims: list[float] = []
    unrelated_sims: list[float] = []
    directional_hits = 0
    directional_total = 0
    pair_both_hits: dict[int, list[bool]] = {}

    for i, row in enumerate(rows):
        twin_id = row.get("twin_id")
        pair_id = row.get("pair_id")
        if twin_id is None:
            continue
        j = id_to_idx[twin_id]
        directional_total += 1
        top1_idx = int(np.argmax(sim[i]))
        hit = top1_idx == j
        if hit:
            directional_hits += 1
        pair_both_hits.setdefault(int(pair_id), []).append(hit)
        twin_sims.append(float(sim[i, j]))
        mask = np.ones(len(rows), dtype=bool)
        mask[i] = False
        mask[j] = False
        unrelated_sims.append(float(np.mean(sim[i, mask])))

    pair_anchor_hits = sum(1 for hits in pair_both_hits.values() if hits[0])
    pair_mutual_hits = sum(1 for hits in pair_both_hits.values() if all(hits))
    return {
        "total_pairs": len(pair_both_hits),
        "anchor_rank1_hits": pair_anchor_hits,
        "mutual_rank1_hits": pair_mutual_hits,
        "directional_hits": directional_hits,
        "directional_total": directional_total,
        "mean_twin_cosine": round(float(np.mean(twin_sims)), 5),
        "min_twin_cosine": round(float(np.min(twin_sims)), 5),
        "mean_unrelated_cosine": round(float(np.mean(unrelated_sims)), 5),
    }


def run_vllm_worker(rows: list[dict[str, Any]], out_json: Path, vec_npy: Path) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM
    from vllm.config import PoolerConfig
    from vllm.inputs import TokensPrompt

    tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO, revision=MODEL_REVISION)
    token_ids_list = [tokenizer.encode(r["text"], add_special_tokens=True) for r in rows]
    prompts = [TokensPrompt(prompt_token_ids=ids) for ids in token_ids_list]

    llm = LLM(
        model=MODEL_REPO,
        revision=MODEL_REVISION,
        runner="pooling",
        convert="embed",
        pooler_config=PoolerConfig(pooling_type="MEAN"),
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=DEFAULT_GPU_MEMORY_UTILIZATION,
    )

    for i in range(WARMUP_COUNT):
        llm.embed([prompts[i]], use_tqdm=False)

    # Single-text latency over all 128 texts
    single_lat_ms: list[float] = []
    single_vecs: list[list[float]] = []
    t_s0 = time.perf_counter()
    for idx, p in enumerate(prompts, start=1):
        t0 = time.perf_counter()
        out = llm.embed([p], use_tqdm=False)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        single_lat_ms.append(dt_ms)
        single_vecs.append(list(out[0].outputs.embedding))
        if idx % 32 == 0:
            print(f"[vllm-emb] single {idx}/{len(prompts)} last={dt_ms:.1f}ms", flush=True)
    single_wall_s = time.perf_counter() - t_s0

    # Batched all 128 texts at once
    t_b0 = time.perf_counter()
    batch_out = llm.embed(prompts, use_tqdm=False)
    batch_wall_s = time.perf_counter() - t_b0
    batch_vecs = np.asarray([o.outputs.embedding for o in batch_out], dtype=np.float32)

    single_mat = _l2_normalize(np.asarray(single_vecs, dtype=np.float32))
    batch_mat = _l2_normalize(batch_vecs)
    self_cos = np.sum(single_mat * batch_mat, axis=-1)
    np.save(vec_npy, single_mat)

    result = {
        "engine": "vllm",
        "status": "ok",
        "dim": int(single_mat.shape[1]),
        "single": {
            "latency": summarize_latencies_ms(single_lat_ms),
            "wall_time_s": round(single_wall_s, 3),
            "texts_per_s": round(len(rows) / single_wall_s, 2),
        },
        "batched": {
            "batch_size": len(rows),
            "wall_time_s": round(batch_wall_s, 3),
            "texts_per_s": round(len(rows) / batch_wall_s, 2),
        },
        "self_batch_vs_single_min_cos": round(float(np.min(self_cos)), 6),
        "sanity": _pair_sanity_metrics(rows, single_mat),
    }
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    del llm
    time.sleep(1.5)
    sys.stdout.flush()
    os._exit(0)


def run_hf_worker(rows: list[dict[str, Any]], out_json: Path, vec_npy: Path) -> None:
    import torch
    from src.common import load_hf_awq_model

    try:
        model, tokenizer, loader_note = load_hf_awq_model(MODEL_REPO, MODEL_REVISION)
        backbone = model.model  # LlamaModel outputs last_hidden_state directly without lm_head overhead.
        token_ids_list = [tokenizer.encode(r["text"], add_special_tokens=True) for r in rows]

        def _embed_single(ids: list[int]) -> np.ndarray:
            t_ids = torch.tensor([ids], dtype=torch.long, device="cuda")
            t_mask = torch.ones_like(t_ids)
            with torch.inference_mode():
                out = backbone(input_ids=t_ids, attention_mask=t_mask, use_cache=False)
                hidden = out.last_hidden_state.float()
                pooled = hidden.mean(dim=1)
            return pooled[0].cpu().numpy()

        for i in range(WARMUP_COUNT):
            _embed_single(token_ids_list[i])
        torch.cuda.synchronize()

        single_lat_ms: list[float] = []
        single_vecs: list[np.ndarray] = []
        t_s0 = time.perf_counter()
        for idx, ids in enumerate(token_ids_list, start=1):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            vec = _embed_single(ids)
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            single_lat_ms.append(dt_ms)
            single_vecs.append(vec)
            if idx % 32 == 0:
                print(f"[hf-emb] single {idx}/{len(rows)} last={dt_ms:.1f}ms", flush=True)
        single_wall_s = time.perf_counter() - t_s0

        # Batched: all 128 padded (right-padded with attention mask weighting)
        max_len = max(len(ids) for ids in token_ids_list)
        pad_id = int(tokenizer.pad_token_id)
        b_ids = torch.tensor(
            [ids + [pad_id] * (max_len - len(ids)) for ids in token_ids_list],
            dtype=torch.long,
            device="cuda",
        )
        b_mask = torch.tensor(
            [[1] * len(ids) + [0] * (max_len - len(ids)) for ids in token_ids_list],
            dtype=torch.long,
            device="cuda",
        )
        torch.cuda.synchronize()
        t_b0 = time.perf_counter()
        with torch.inference_mode():
            b_out = backbone(input_ids=b_ids, attention_mask=b_mask, use_cache=False)
            h = b_out.last_hidden_state.float()
            mask_f = b_mask.unsqueeze(-1).float()
            b_pooled = (h * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
            b_np = b_pooled.cpu().numpy()
        torch.cuda.synchronize()
        batch_wall_s = time.perf_counter() - t_b0

        single_mat = _l2_normalize(np.asarray(single_vecs, dtype=np.float32))
        batch_mat = _l2_normalize(b_np.astype(np.float32))
        self_cos = np.sum(single_mat * batch_mat, axis=-1)
        np.save(vec_npy, single_mat)

        result = {
            "engine": "hf",
            "status": "ok",
            "loader_note": loader_note,
            "dim": int(single_mat.shape[1]),
            "single": {
                "latency": summarize_latencies_ms(single_lat_ms),
                "wall_time_s": round(single_wall_s, 3),
                "texts_per_s": round(len(rows) / single_wall_s, 2),
            },
            "batched": {
                "batch_size": len(rows),
                "wall_time_s": round(batch_wall_s, 3),
                "texts_per_s": round(len(rows) / batch_wall_s, 2),
            },
            "self_batch_vs_single_min_cos": round(float(np.min(self_cos)), 6),
            "sanity": _pair_sanity_metrics(rows, single_mat),
        }
    except Exception as exc:  # noqa: BLE001
        result = {
            "engine": "hf",
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")


def write_markdown(
    rows: list[dict[str, Any]],
    vllm_res: dict[str, Any],
    hf_res: dict[str, Any],
    agreement: dict[str, Any],
) -> None:
    lines = [
        "# Embeddings Benchmark: vLLM vs. Hugging Face Transformers",
        "",
        f"- **Model:** `{MODEL_REPO}` (revision `{MODEL_REVISION}`)",
        f"- **Dataset:** `benchmarks/texts_embeddings_v1.jsonl` (`{len(rows)}` short texts, including 8 planted near-duplicate pairs)",
        "- **Pooling & Tokenization Parity:** Identical token IDs (`add_special_tokens=True`), `MEAN` pooling over last hidden state in `float32`, L2-normalized. vLLM runs with `runner=\"pooling\", convert=\"embed\", pooler_config=PoolerConfig(pooling_type=\"MEAN\")`; HF Transformers runs `model.model(..., use_cache=False).last_hidden_state` (skipping the unused LM head, matching vLLM's pooling runner).",
        "",
        "## Latency & Throughput",
        "",
        "| Engine | Single Mean (ms) | Single p50 (ms) | Single p99 (ms) | Single texts/s | Batched-128 Wall (s) | Batched-128 texts/s |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, res in [("vLLM (embed, MEAN)", vllm_res), ("HF Transformers (AWQ, MEAN)", hf_res)]:
        if res["status"] == "ok":
            lat = res["single"]["latency"]
            lines.append(
                f"| {label} | {lat['mean_ms']:.2f} | {lat['p50_ms']:.2f} | {lat['p99_ms']:.2f} | **{res['single']['texts_per_s']:.2f}** | {res['batched']['wall_time_s']:.3f} | **{res['batched']['texts_per_s']:.2f}** |"
            )
        else:
            lines.append(f"| {label} | FAILED | — | — | — | — | — |")

    lines.extend(
        [
            "",
            "## Cross-Engine Vector Agreement (128 Texts)",
            "",
            f"- **Embedding dimension:** `{agreement.get('dim', 'n/a')}`",
            f"- **Mean cosine similarity (vLLM vs. HF):** **`{agreement.get('mean_cos', 'n/a')}`**",
            f"- **Minimum cosine similarity (vLLM vs. HF):** **`{agreement.get('min_cos', 'n/a')}`**",
            f"- **Median cosine similarity (vLLM vs. HF):** `{agreement.get('p50_cos', 'n/a')}`",
            "",
            "## Near-Duplicate Sanity Check (8 Planted Pairs / 16 Directional Queries)",
            "",
            "| Engine | Anchor->Twin Rank-1 | Mutual Both-Ways Rank-1 | Directional Rank-1 | Mean Twin Cosine | Mean Unrelated Cosine |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for label, res in [("vLLM (embed, MEAN)", vllm_res), ("HF Transformers (AWQ, MEAN)", hf_res)]:
        if res["status"] == "ok":
            s = res["sanity"]
            lines.append(
                f"| {label} | **{s['anchor_rank1_hits']}/{s['total_pairs']}** | {s['mutual_rank1_hits']}/{s['total_pairs']} | {s['directional_hits']}/{s['directional_total']} | {s['mean_twin_cosine']:.4f} | {s['mean_unrelated_cosine']:.4f} |"
            )

    lines.extend(
        [
            "",
            "## What These Numbers Do and Do Not Show",
            "",
            "This benchmark verifies that vLLM's pooling runner and Hugging Face Transformers produce nearly identical mean-pooled representations from the same 4-bit AWQ causal LLM weights and compares their single-text and batched prefill throughput on 128 short texts. Because Llama 3.1 8B Instruct is a causal decoder rather than a contrastively trained bi-encoder, absolute cosine separation between unrelated texts is naturally narrower than a dedicated embedding model (causal hidden states are anisotropic), so the 8-pair sanity check validates directional semantic fidelity rather than MTEB retrieval quality. In production, serving embeddings through the same vLLM engine is most valuable when teams already host a specialized embedding checkpoint on the same serving fleet and want unified batching and operations.",
            "",
        ]
    )
    MD_OUT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["both", "vllm", "hf"], default="both")
    parser.add_argument("--worker-out", type=Path, default=None)
    parser.add_argument("--vec-out", type=Path, default=None)
    args = parser.parse_args()

    rows = load_jsonl(TEXTS_PATH)
    if args.engine == "vllm":
        assert args.worker_out and args.vec_out
        run_vllm_worker(rows, args.worker_out, args.vec_out)
        return
    if args.engine == "hf":
        assert args.worker_out and args.vec_out
        run_hf_worker(rows, args.worker_out, args.vec_out)
        return

    tmp_v = REPO_ROOT / "results" / "_tmp_vllm_emb.json"
    tmp_h = REPO_ROOT / "results" / "_tmp_hf_emb.json"
    vec_v = REPO_ROOT / "results" / "_tmp_vllm_emb.npy"
    vec_h = REPO_ROOT / "results" / "_tmp_hf_emb.npy"

    subprocess.run(
        [sys.executable, str(__file__), "--engine", "vllm", "--worker-out", str(tmp_v), "--vec-out", str(vec_v)],
        check=True,
    )
    subprocess.run(
        [sys.executable, str(__file__), "--engine", "hf", "--worker-out", str(tmp_h), "--vec-out", str(vec_h)],
        check=True,
    )

    vllm_res = json.loads(tmp_v.read_text(encoding="utf-8"))
    hf_res = json.loads(tmp_h.read_text(encoding="utf-8"))
    agreement: dict[str, Any] = {}
    if vllm_res["status"] == "ok" and hf_res["status"] == "ok":
        mv = np.load(vec_v)
        mh = np.load(vec_h)
        cos = np.sum(mv * mh, axis=-1)
        agreement = {
            "dim": int(mv.shape[1]),
            "mean_cos": round(float(np.mean(cos)), 6),
            "min_cos": round(float(np.min(cos)), 6),
            "p50_cos": round(float(np.median(cos)), 6),
            "max_cos": round(float(np.max(cos)), 6),
        }

    for p in (tmp_v, tmp_h, vec_v, vec_h):
        p.unlink(missing_ok=True)

    RAW_OUT_PATH.write_text(
        json.dumps({"vllm": vllm_res, "hf": hf_res, "agreement": agreement}, indent=2),
        encoding="utf-8",
    )
    write_markdown(rows, vllm_res, hf_res, agreement)
    print(f"Wrote {MD_OUT_PATH}: agreement={agreement}", flush=True)


if __name__ == "__main__":
    main()
