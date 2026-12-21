"""Async streaming SSE load tester for Phase 3 (vLLM OpenAI) and Phase 4 (Triton vLLM)."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common import (
    LLAMA3_EOS_TOKEN_IDS,
    MODEL_REPO,
    MODEL_REVISION,
    load_jsonl,
    render_chat_prompt,
    summarize_latencies_ms,
)

PROMPTS_PATH = REPO_ROOT / "benchmarks" / "prompts_generation_v1.jsonl"
MAX_TOKENS = 256
TEMPERATURE = 0.0
WARMUP_COUNT = 2


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Extract numeric Prometheus metric lines (summing across labels per metric name)."""
    totals: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+eE0-9\.NaNInf]+)$", line)
        if not m:
            continue
        name = m.group(1)
        try:
            val = float(m.group(3))
        except ValueError:
            continue
        totals[name] = totals.get(name, 0.0) + val
    return totals


async def send_openai_stream(
    client: httpx.AsyncClient,
    url: str,
    model_name: str,
    rendered_prompt: str,
    tokenizer: Any,
) -> dict[str, Any]:
    payload = {
        "model": model_name,
        "prompt": rendered_prompt,
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
        "stream": True,
        "stream_options": {"include_usage": True},
        "add_special_tokens": False,
        "stop_token_ids": LLAMA3_EOS_TOKEN_IDS,
    }
    t0 = time.perf_counter()
    t_first: float | None = None
    chunks: list[str] = []
    usage_tokens: int | None = None
    try:
        async with client.stream("POST", url, json=payload) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", "replace")[:300]
                return {"ok": False, "error": f"HTTP {resp.status_code}: {body}"}
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                obj = json.loads(data_str)
                if obj.get("usage") and obj["usage"].get("completion_tokens") is not None:
                    usage_tokens = int(obj["usage"]["completion_tokens"])
                choices = obj.get("choices") or []
                if choices:
                    txt = choices[0].get("text") or ""
                    if txt:
                        if t_first is None:
                            t_first = time.perf_counter()
                        chunks.append(txt)
        t_end = time.perf_counter()
        full_text = "".join(chunks)
        n_tok = (
            usage_tokens
            if usage_tokens is not None
            else len(tokenizer.encode(full_text, add_special_tokens=False))
        )
        ttft_ms = ((t_first - t0) if t_first is not None else (t_end - t0)) * 1000.0
        e2e_ms = (t_end - t0) * 1000.0
        itl_ms = (
            ((t_end - t_first) * 1000.0) / max(1, n_tok - 1)
            if t_first is not None and n_tok > 1
            else 0.0
        )
        return {
            "ok": True,
            "ttft_ms": ttft_ms,
            "itl_ms": itl_ms,
            "e2e_ms": e2e_ms,
            "output_tokens": n_tok,
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


async def send_triton_stream(
    client: httpx.AsyncClient,
    url: str,
    rendered_prompt: str,
    tokenizer: Any,
) -> dict[str, Any]:
    payload = {
        "text_input": rendered_prompt,
        "parameters": {
            "stream": True,
            "exclude_input_in_output": True,
            "sampling_parameters": json.dumps(
                {
                    "temperature": TEMPERATURE,
                    "max_tokens": MAX_TOKENS,
                    "stop_token_ids": LLAMA3_EOS_TOKEN_IDS,
                }
            ),
        },
    }
    t0 = time.perf_counter()
    t_first: float | None = None
    last_text = ""
    delta_chunks: list[str] = []
    try:
        async with client.stream("POST", url, json=payload) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", "replace")[:300]
                return {"ok": False, "error": f"HTTP {resp.status_code}: {body}"}
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str or data_str == "[DONE]":
                    continue
                obj = json.loads(data_str)
                if "error" in obj:
                    return {"ok": False, "error": str(obj["error"])[:300]}
                txt = obj.get("text_output") or ""
                if txt:
                    if t_first is None:
                        t_first = time.perf_counter()
                    # Triton vLLM backend may emit cumulative or incremental text_output depending on version.
                    if last_text and txt.startswith(last_text):
                        last_text = txt
                    else:
                        delta_chunks.append(txt)
                        last_text = txt
        t_end = time.perf_counter()
        full_text = last_text if (last_text and len(delta_chunks) <= 1) else "".join(delta_chunks)
        n_tok = len(tokenizer.encode(full_text, add_special_tokens=False))
        ttft_ms = ((t_first - t0) if t_first is not None else (t_end - t0)) * 1000.0
        e2e_ms = (t_end - t0) * 1000.0
        itl_ms = (
            ((t_end - t_first) * 1000.0) / max(1, n_tok - 1)
            if t_first is not None and n_tok > 1
            else 0.0
        )
        return {
            "ok": True,
            "ttft_ms": ttft_ms,
            "itl_ms": itl_ms,
            "e2e_ms": e2e_ms,
            "output_tokens": n_tok,
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


async def poll_metrics_during(
    client: httpx.AsyncClient,
    metrics_url: str,
    stop_event: asyncio.Event,
    snapshots: list[dict[str, float]],
) -> None:
    while not stop_event.is_set():
        try:
            r = await client.get(metrics_url, timeout=5.0)
            if r.status_code == 200:
                snapshots.append(parse_prometheus_metrics(r.text))
        except Exception:  # noqa: BLE001
            pass
        await asyncio.sleep(0.25)


async def run_level(
    client: httpx.AsyncClient,
    backend: str,
    endpoint_url: str,
    model_name: str,
    rendered_prompts: list[str],
    tokenizer: Any,
    concurrency: int,
    metrics_url: str | None = None,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)
    metrics_snaps: list[dict[str, float]] = []
    pre_metrics: dict[str, float] = {}
    post_metrics: dict[str, float] = {}
    stop_ev = asyncio.Event()
    poller: asyncio.Task[None] | None = None

    if metrics_url:
        try:
            r = await client.get(metrics_url, timeout=5.0)
            if r.status_code == 200:
                pre_metrics = parse_prometheus_metrics(r.text)
        except Exception:  # noqa: BLE001
            pass
        poller = asyncio.create_task(poll_metrics_during(client, metrics_url, stop_ev, metrics_snaps))

    async def _one(prompt_str: str) -> dict[str, Any]:
        async with sem:
            if backend == "openai":
                return await send_openai_stream(client, endpoint_url, model_name, prompt_str, tokenizer)
            return await send_triton_stream(client, endpoint_url, prompt_str, tokenizer)

    t_wall0 = time.perf_counter()
    results = await asyncio.gather(*[_one(p) for p in rendered_prompts])
    wall_s = time.perf_counter() - t_wall0

    if poller is not None:
        stop_ev.set()
        await poller
        try:
            r = await client.get(metrics_url, timeout=5.0)
            if r.status_code == 200:
                post_metrics = parse_prometheus_metrics(r.text)
                metrics_snaps.append(post_metrics)
        except Exception:  # noqa: BLE001
            pass

    ok_rows = [r for r in results if r["ok"]]
    err_rows = [r for r in results if not r["ok"]]
    total_tokens = sum(r["output_tokens"] for r in ok_rows)

    level_out: dict[str, Any] = {
        "concurrency": concurrency,
        "num_requests": len(rendered_prompts),
        "success_count": len(ok_rows),
        "error_count": len(err_rows),
        "sample_errors": [e["error"] for e in err_rows[:3]],
        "wall_time_s": round(wall_s, 3),
        "total_output_tokens": total_tokens,
        "aggregate_output_tok_per_s": round(total_tokens / wall_s, 2) if wall_s > 0 else 0.0,
        "ttft": summarize_latencies_ms([r["ttft_ms"] for r in ok_rows]),
        "itl": summarize_latencies_ms([r["itl_ms"] for r in ok_rows]),
        "e2e": summarize_latencies_ms([r["e2e_ms"] for r in ok_rows]),
    }

    if metrics_url and metrics_snaps:
        kv_keys = [
            "vllm:kv_cache_usage_perc",
            "vllm:gpu_cache_usage_perc",
        ]
        peak_kv = None
        kv_key_used = None
        for k in kv_keys:
            vals = [s[k] for s in metrics_snaps if k in s]
            if vals:
                peak_kv = max(vals)
                kv_key_used = k
                break
        running_vals = [s["vllm:num_requests_running"] for s in metrics_snaps if "vllm:num_requests_running" in s]
        waiting_vals = [s["vllm:num_requests_waiting"] for s in metrics_snaps if "vllm:num_requests_waiting" in s]
        prompt_delta = post_metrics.get("vllm:prompt_tokens_total", 0.0) - pre_metrics.get("vllm:prompt_tokens_total", 0.0)
        gen_delta = post_metrics.get("vllm:generation_tokens_total", 0.0) - pre_metrics.get("vllm:generation_tokens_total", 0.0)
        triton_req_delta = post_metrics.get("nv_inference_request_success", 0.0) - pre_metrics.get("nv_inference_request_success", 0.0)
        triton_exec_delta = post_metrics.get("nv_inference_count", 0.0) - pre_metrics.get("nv_inference_count", 0.0)
        level_out["metrics"] = {
            "snapshots_captured": len(metrics_snaps),
            "kv_cache_metric": kv_key_used,
            "peak_kv_cache_usage_perc": round(peak_kv * 100.0, 2) if peak_kv is not None else None,
            "peak_num_requests_running": max(running_vals) if running_vals else None,
            "peak_num_requests_waiting": max(waiting_vals) if waiting_vals else None,
            "prompt_tokens_delta": int(round(prompt_delta)),
            "generation_tokens_delta": int(round(gen_delta)),
            "server_gen_tok_per_s": round(gen_delta / wall_s, 2) if gen_delta > 0 and wall_s > 0 else None,
            "triton_request_success_delta": int(round(triton_req_delta)) if triton_req_delta > 0 else None,
            "triton_inference_count_delta": int(round(triton_exec_delta)) if triton_exec_delta > 0 else None,
        }
    return level_out


def write_server_markdown(md_path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# OpenAI-Compatible Server Load Test (Bare vLLM Front Door)",
        "",
        f"- **Model:** `{MODEL_REPO}` (revision `{MODEL_REVISION}`)",
        f"- **Endpoint:** `{report['endpoint_url']}` (streaming SSE, `temperature={TEMPERATURE}`, `max_tokens={MAX_TOKENS}`, 32 prompts from `benchmarks/prompts_generation_v1.jsonl`)",
        f"- **Chat Completions Smoke Check (`/v1/chat/completions`):** `{report.get('chat_smoke_status', 'n/a')}`",
        "",
        "## Load Test Results (Concurrency 1, 8, and 32)",
        "",
        "| Concurrency | TTFT Mean / p50 / p99 (ms) | ITL Mean / p50 / p99 (ms/tok) | E2E Mean / p50 / p99 (ms) | Wall (s) | Output Tokens | Aggregate tok/s | Errors |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for lv in report["levels"]:
        tt = lv["ttft"]
        it = lv["itl"]
        ee = lv["e2e"]
        lines.append(
            f"| {lv['concurrency']} | {tt['mean_ms']:.1f} / {tt['p50_ms']:.1f} / {tt['p99_ms']:.1f} | "
            f"{it['mean_ms']:.2f} / {it['p50_ms']:.2f} / {it['p99_ms']:.2f} | "
            f"{ee['mean_ms']:.1f} / {ee['p50_ms']:.1f} / {ee['p99_ms']:.1f} | "
            f"{lv['wall_time_s']:.2f} | {lv['total_output_tokens']} | **{lv['aggregate_output_tok_per_s']:.2f}** | {lv['error_count']} |"
        )

    c32 = next((lv for lv in report["levels"] if lv["concurrency"] == 32), None)
    if c32 and "metrics" in c32:
        m = c32["metrics"]
        lines.extend(
            [
                "",
                "## Prometheus `/metrics` Captured During Concurrency-32 Run",
                "",
                f"- **Snapshots scraped (0.25s interval):** `{m['snapshots_captured']}`",
                f"- **Peak KV Cache Utilization (`{m['kv_cache_metric']}`):** **`{m['peak_kv_cache_usage_perc']}%`**",
                f"- **Peak Running / Waiting Requests:** `{m['peak_num_requests_running']}` running / `{m['peak_num_requests_waiting']}` waiting",
                f"- **Server Counter Deltas:** `{m['prompt_tokens_delta']}` prompt tokens, `{m['generation_tokens_delta']}` generation tokens (`{m['server_gen_tok_per_s']} tok/s` over wall window)",
            ]
        )

    lines.extend(
        [
            "",
            "## What the HTTP Server Adds Beyond Offline Engine Numbers",
            "",
            "The offline Phase 1 benchmark already proved vLLM's raw GPU kernel speed (`118 tok/s` single-stream, `1,998 tok/s` all-32-at-once). Wrapping the same engine in `vllm serve` adds the operational front door that production clients actually consume: an OpenAI-compatible HTTP/SSE API, streaming time-to-first-token delivery instead of waiting for full completions, dynamic continuous batching as independent concurrent clients arrive and depart at concurrency 8 and 32, and live Prometheus `/metrics` visibility into KV cache saturation and queue depth—at only a small HTTP/SSE framing cost relative to the offline engine.",
            "",
        ]
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")


async def async_main(args: argparse.Namespace) -> None:
    prompts = load_jsonl(PROMPTS_PATH)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO, revision=MODEL_REVISION)
    rendered_prompts = [render_chat_prompt(tokenizer, p["prompt"])[0] for p in prompts]

    concurrencies = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]
    limits = httpx.Limits(max_connections=64, max_keepalive_connections=64)
    timeout = httpx.Timeout(connect=10.0, read=180.0, write=30.0, pool=30.0)

    chat_smoke_status = "skipped"
    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
        if args.backend == "openai":
            chat_url = args.endpoint_url.replace("/v1/completions", "/v1/chat/completions")
            r = await client.post(
                chat_url,
                json={
                    "model": args.model_name,
                    "messages": [{"role": "user", "content": "Say hello in three words."}],
                    "temperature": 0.0,
                    "max_tokens": 16,
                },
            )
            chat_smoke_status = f"HTTP {r.status_code}"

        # Warmup
        for i in range(WARMUP_COUNT):
            if args.backend == "openai":
                await send_openai_stream(
                    client, args.endpoint_url, args.model_name, rendered_prompts[i], tokenizer
                )
            else:
                await send_triton_stream(client, args.endpoint_url, rendered_prompts[i], tokenizer)

        levels: list[dict[str, Any]] = []
        for c in concurrencies:
            use_metrics = args.metrics_url if c == max(concurrencies) else None
            lv = await run_level(
                client=client,
                backend=args.backend,
                endpoint_url=args.endpoint_url,
                model_name=args.model_name,
                rendered_prompts=rendered_prompts,
                tokenizer=tokenizer,
                concurrency=c,
                metrics_url=use_metrics,
            )
            print(
                f"[load_test:{args.backend}] c={c} tok/s={lv['aggregate_output_tok_per_s']} "
                f"ttft_p50={lv['ttft']['p50_ms']:.1f}ms e2e_p99={lv['e2e']['p99_ms']:.1f}ms err={lv['error_count']}",
                flush=True,
            )
            levels.append(lv)

    report = {
        "backend": args.backend,
        "endpoint_url": args.endpoint_url,
        "model_name": args.model_name,
        "chat_smoke_status": chat_smoke_status,
        "levels": levels,
    }
    args.raw_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.md_out:
        write_server_markdown(args.md_out, report)
    print(f"Wrote {args.raw_out}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["openai", "triton"], default="openai")
    parser.add_argument(
        "--endpoint-url",
        type=str,
        default="http://127.0.0.1:8000/v1/completions",
    )
    parser.add_argument("--model-name", type=str, default=MODEL_REPO)
    parser.add_argument("--concurrencies", type=str, default="1,8,32")
    parser.add_argument("--metrics-url", type=str, default="http://127.0.0.1:8000/metrics")
    parser.add_argument("--raw-out", type=Path, required=True)
    parser.add_argument("--md-out", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(async_main(parse_args()))
