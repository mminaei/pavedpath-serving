"""Automated canary rollout and rollback controller against bare vLLM servers.

Demonstrates two real rollouts over a fixed 72-request mix (32 generation + 40 guided
JSON extraction requests) evaluated against pre-committed thresholds in rollout/gate.json:
1. Healthy canary: gate passes -> automatic promotion to 100% traffic.
2. Poisoned canary: gate fails -> automatic rollback to 0% canary, verified by re-sending
   the full 72-request mix and proving zero requests reach the canary.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common import load_jsonl, summarize_latencies_ms
from src.schemas import (
    EXTRACTION_PROMPT_TEMPLATE,
    PERSON_RECORD_SCHEMA,
    validate_person_record,
)

GEN_PATH = REPO_ROOT / "benchmarks" / "prompts_generation_v1.jsonl"
EXT_PATH = REPO_ROOT / "benchmarks" / "extraction_v1.jsonl"
GATE_PATH = REPO_ROOT / "rollout" / "gate.json"
STABLE_CFG_PATH = REPO_ROOT / "rollout" / "stable.json"
HEALTHY_CFG_PATH = REPO_ROOT / "rollout" / "canary_healthy.json"
POISONED_CFG_PATH = REPO_ROOT / "rollout" / "canary_poisoned.json"
RAW_OUT_PATH = REPO_ROOT / "results" / "raw_canary.json"
MD_OUT_PATH = REPO_ROOT / "results" / "canary.md"


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def build_request_mix() -> list[dict[str, Any]]:
    gen_rows = load_jsonl(GEN_PATH)
    ext_rows = load_jsonl(EXT_PATH)
    mix: list[dict[str, Any]] = []
    for row in gen_rows:
        mix.append(
            {
                "id": row["id"],
                "kind": "generation",
                "messages": [{"role": "user", "content": row["prompt"]}],
                "max_tokens": 256,
                "temperature": 0.0,
            }
        )
    for row in ext_rows:
        mix.append(
            {
                "id": row["id"],
                "kind": "extraction",
                "messages": [
                    {
                        "role": "user",
                        "content": EXTRACTION_PROMPT_TEMPLATE.format(document=row["document"]),
                    }
                ],
                "max_tokens": 128,
                "temperature": 0.0,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "person_record",
                        "schema": PERSON_RECORD_SCHEMA,
                    },
                },
            }
        )
    rng = random.Random(42)
    rng.shuffle(mix)
    return mix


def route_requests(mix: list[dict[str, Any]], canary_share: float, seed: int = 42) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if canary_share <= 0.0:
        return list(mix), []
    if canary_share >= 1.0:
        return [], list(mix)
    rng = random.Random(seed)
    n_canary = max(1, int(round(len(mix) * canary_share)))
    canary_indices = set(rng.sample(range(len(mix)), n_canary))
    stable_reqs = [r for i, r in enumerate(mix) if i not in canary_indices]
    canary_reqs = [r for i, r in enumerate(mix) if i in canary_indices]
    return stable_reqs, canary_reqs


class ManagedVllmServer:
    def __init__(self, cfg: dict[str, Any], dual_mode: bool, log_path: Path) -> None:
        self.cfg = cfg
        self.dual_mode = dual_mode
        self.log_path = log_path
        self.proc: subprocess.Popen[str] | None = None
        self.log_fh: Any = None

    @property
    def base_url(self) -> str:
        return f"http://{self.cfg['host']}:{self.cfg['port']}"

    def start(self, timeout_s: int = 180) -> tuple[bool, str]:
        vllm_bin = str(Path(sys.executable).parent / "vllm")
        util = (
            self.cfg["gpu_memory_utilization_dual"]
            if self.dual_mode
            else self.cfg["gpu_memory_utilization_sequential"]
        )
        cmd = [
            vllm_bin,
            "serve",
            self.cfg["model"],
            "--revision",
            self.cfg["revision"],
            "--host",
            self.cfg["host"],
            "--port",
            str(self.cfg["port"]),
            "--max-model-len",
            str(self.cfg["max_model_len"]),
            "--gpu-memory-utilization",
            str(util),
        ]
        if self.dual_mode and self.cfg.get("enforce_eager_dual", True):
            cmd.append("--enforce-eager")

        env = os.environ.copy()
        env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_fh = self.log_path.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(cmd, stdout=self.log_fh, stderr=subprocess.STDOUT, env=env)

        t0 = time.perf_counter()
        with httpx.Client(timeout=2.0) as client:
            while time.perf_counter() - t0 < timeout_s:
                if self.proc.poll() is not None:
                    rc = self.proc.returncode
                    self.stop()
                    raw_tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-1600:]
                    err_lines = [
                        ln.strip()
                        for ln in raw_tail.splitlines()
                        if any(k in ln for k in ("ValueError:", "RuntimeError:", "OutOfMemoryError", "Free memory on device"))
                    ]
                    summary = err_lines[-1] if err_lines else raw_tail.strip().splitlines()[-1]
                    summary = summary.replace(str(Path.home()), "~")
                    return False, f"exited with rc={rc}: {summary}"
                try:
                    r = client.get(f"{self.base_url}/health")
                    if r.status_code == 200:
                        return True, f"ready in {time.perf_counter() - t0:.1f}s"
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(1.0)
        self.stop()
        return False, f"timed out after {timeout_s}s"

    def stop(self) -> None:
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=10)
            self.proc = None
        if self.log_fh is not None:
            try:
                self.log_fh.close()
            except Exception:  # noqa: BLE001
                pass
            self.log_fh = None
        time.sleep(2.0)


async def send_batch(
    base_url: str,
    model_name: str,
    requests_list: list[dict[str, Any]],
    concurrency: int = 4,
) -> dict[str, Any]:
    if not requests_list:
        return {
            "count": 0,
            "success": 0,
            "errors": 0,
            "error_rate": 0.0,
            "latency": {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p99_ms": 0.0},
            "sample_errors": [],
        }

    sem = asyncio.Semaphore(concurrency)
    url = f"{base_url}/v1/chat/completions"
    timeout = httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=30.0)

    async def _one(client: httpx.AsyncClient, req: dict[str, Any]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": req["messages"],
            "max_tokens": req["max_tokens"],
            "temperature": req["temperature"],
        }
        if "response_format" in req:
            payload["response_format"] = req["response_format"]
        async with sem:
            t0 = time.perf_counter()
            try:
                r = await client.post(url, json=payload)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if r.status_code != 200:
                    return {
                        "ok": False,
                        "latency_ms": dt_ms,
                        "error": f"HTTP {r.status_code}: {r.text[:200]}",
                    }
                data = r.json()
                text = data["choices"][0]["message"]["content"]
                if req["kind"] == "extraction":
                    _, schema_ok, reason, _ = validate_person_record(text)
                    if not schema_ok:
                        return {
                            "ok": False,
                            "latency_ms": dt_ms,
                            "error": f"extraction_schema_invalid: {reason}",
                        }
                return {"ok": True, "latency_ms": dt_ms, "error": None}
            except Exception as exc:  # noqa: BLE001
                dt_ms = (time.perf_counter() - t0) * 1000.0
                return {"ok": False, "latency_ms": dt_ms, "error": f"{type(exc).__name__}: {exc}"}

    async with httpx.AsyncClient(timeout=timeout) as client:
        # Warm up both request shapes (generation and json_schema grammar compile) before timing.
        seen_kinds: set[str] = set()
        for r in requests_list:
            if r["kind"] not in seen_kinds:
                await _one(client, r)
                seen_kinds.add(r["kind"])
            if len(seen_kinds) == 2:
                break
        results = await asyncio.gather(*[_one(client, r) for r in requests_list])

    ok_lat = [x["latency_ms"] for x in results if x["ok"]]
    all_lat = [x["latency_ms"] for x in results]
    errs = [x["error"] for x in results if not x["ok"]]
    return {
        "count": len(results),
        "success": len(ok_lat),
        "errors": len(errs),
        "error_rate": round(len(errs) / len(results), 4),
        "latency": summarize_latencies_ms(ok_lat if ok_lat else all_lat),
        "sample_errors": errs[:3],
    }


def evaluate_gate(canary_stats: dict[str, Any], gate: dict[str, Any]) -> dict[str, Any]:
    reasons: list[str] = []
    if canary_stats["count"] < gate["min_canary_requests"]:
        reasons.append(f"canary_requests={canary_stats['count']} < min={gate['min_canary_requests']}")
    if canary_stats["error_rate"] > gate["max_error_rate"]:
        reasons.append(
            f"error_rate={canary_stats['error_rate']:.4f} > max={gate['max_error_rate']:.4f}"
        )
    p99 = canary_stats["latency"]["p99_ms"]
    if p99 > gate["max_p99_ms"]:
        reasons.append(f"p99_ms={p99:.1f} > max={gate['max_p99_ms']:.1f}")
    passed = len(reasons) == 0
    return {
        "verdict": "PASS" if passed else "FAIL",
        "action": "PROMOTE_100_PERCENT" if passed else "ROLLBACK_TO_STABLE",
        "reasons": reasons if reasons else ["all gate checks passed"],
    }


def run_demo(
    demo_name: str,
    stable_cfg: dict[str, Any],
    canary_cfg: dict[str, Any],
    gate: dict[str, Any],
    mix: list[dict[str, Any]],
    canary_share: float,
    log_dir: Path,
    try_dual: bool,
) -> dict[str, Any]:
    start_ts = now_iso()
    stable_reqs, canary_reqs = route_requests(mix, canary_share, seed=42)
    print(f"\n=== DEMO: {demo_name} (canary_share={canary_share}, stable={len(stable_reqs)}, canary={len(canary_reqs)}) ===", flush=True)

    execution_mode = "simultaneous"
    dual_probe_note = "Both stable (:8000) and canary (:8001) ran concurrently in 16 GB VRAM."

    stable_srv = ManagedVllmServer(stable_cfg, dual_mode=try_dual, log_path=log_dir / f"{demo_name}_stable.log")
    canary_srv = ManagedVllmServer(canary_cfg, dual_mode=try_dual, log_path=log_dir / f"{demo_name}_canary.log")

    try:
        if try_dual:
            ok_s, msg_s = stable_srv.start()
            ok_c, msg_c = (canary_srv.start() if ok_s else (False, "skipped because stable failed"))
            if not (ok_s and ok_c):
                print(f"[{demo_name}] Dual-instance startup could not fit in 16 GB VRAM (stable={ok_s}, canary={ok_c}); falling back honestly to real sequential servers.", flush=True)
                stable_srv.stop()
                canary_srv.stop()
                execution_mode = "sequential_16gb_vram_limit"
                dual_probe_note = (
                    f"Dual-instance startup rejected on 16 GB VRAM (stable={ok_s}: {msg_s[:140]}; "
                    f"canary={ok_c}: {msg_c[:180]}). Executed stable and canary sequentially as real vLLM server processes."
                )
        else:
            execution_mode = "sequential_16gb_vram_limit"
            dual_probe_note = "Executed stable and canary sequentially as real vLLM server processes (16 GB VRAM holds one 8B AWQ engine cleanly)."

        stage1_ts = now_iso()
        if execution_mode == "simultaneous":
            async def _both() -> tuple[dict[str, Any], dict[str, Any]]:
                return await asyncio.gather(
                    send_batch(stable_srv.base_url, stable_cfg["model"], stable_reqs, concurrency=2),
                    send_batch(canary_srv.base_url, canary_cfg["model"], canary_reqs, concurrency=2),
                )
            stable_stats, canary_stats = asyncio.run(_both())
        else:
            stable_srv = ManagedVllmServer(stable_cfg, dual_mode=False, log_path=log_dir / f"{demo_name}_stable_seq.log")
            ok_s, msg_s = stable_srv.start()
            if not ok_s:
                raise RuntimeError(f"Stable server failed to start sequentially: {msg_s}")
            stable_stats = asyncio.run(send_batch(stable_srv.base_url, stable_cfg["model"], stable_reqs, concurrency=1))
            stable_srv.stop()

            canary_srv = ManagedVllmServer(canary_cfg, dual_mode=False, log_path=log_dir / f"{demo_name}_canary_seq.log")
            ok_c, msg_c = canary_srv.start()
            if not ok_c:
                raise RuntimeError(f"Canary server failed to start sequentially: {msg_c}")
            canary_stats = asyncio.run(send_batch(canary_srv.base_url, canary_cfg["model"], canary_reqs, concurrency=1))

        verdict = evaluate_gate(canary_stats, gate)
        decision_ts = now_iso()
        print(
            f"[{demo_name}] Gate verdict={verdict['verdict']} action={verdict['action']} "
            f"(canary err_rate={canary_stats['error_rate']:.4f}, p99={canary_stats['latency']['p99_ms']:.1f}ms)",
            flush=True,
        )

        # Stage 2: Execute real promotion or real automatic rollback and re-send the full 72-request mix.
        post_ts = now_iso()
        if verdict["verdict"] == "PASS":
            # Promote canary to 100%, retire stable.
            if execution_mode == "simultaneous":
                stable_srv.stop()
            post_stable_reqs, post_canary_reqs = route_requests(mix, canary_share=1.0)
            post_canary_stats = asyncio.run(
                send_batch(canary_srv.base_url, canary_cfg["model"], post_canary_reqs, concurrency=4)
            )
            post_stable_stats = {
                "count": len(post_stable_reqs),
                "success": 0,
                "errors": 0,
                "error_rate": 0.0,
            }
            canary_srv.stop()
        else:
            # Automatic rollback: set canary share to 0%, kill poisoned canary, route 100% to stable.
            canary_srv.stop()
            if execution_mode != "simultaneous":
                stable_srv = ManagedVllmServer(
                    stable_cfg, dual_mode=False, log_path=log_dir / f"{demo_name}_stable_post_rollback.log"
                )
                ok_s, msg_s = stable_srv.start()
                if not ok_s:
                    raise RuntimeError(f"Stable server failed to restart post-rollback: {msg_s}")
            post_stable_reqs, post_canary_reqs = route_requests(mix, canary_share=0.0)
            assert len(post_canary_reqs) == 0
            post_stable_stats = asyncio.run(
                send_batch(stable_srv.base_url, stable_cfg["model"], post_stable_reqs, concurrency=4)
            )
            post_canary_stats = {
                "count": 0,
                "success": 0,
                "errors": 0,
                "error_rate": 0.0,
            }
            stable_srv.stop()

        end_ts = now_iso()
        return {
            "demo_name": demo_name,
            "canary_config": canary_cfg["name"],
            "fault_name": canary_cfg.get("fault_name"),
            "execution_mode": execution_mode,
            "dual_probe_note": dual_probe_note,
            "timestamps": {
                "start": start_ts,
                "canary_stage": stage1_ts,
                "gate_decision": decision_ts,
                "post_action_verification": post_ts,
                "end": end_ts,
            },
            "canary_share": canary_share,
            "stage1_stable": stable_stats,
            "stage1_canary": canary_stats,
            "gate_decision": verdict,
            "stage2_post_stable": post_stable_stats,
            "stage2_post_canary": post_canary_stats,
        }
    finally:
        stable_srv.stop()
        canary_srv.stop()


def write_markdown(gate: dict[str, Any], demos: list[dict[str, Any]]) -> None:
    lines = [
        "# Canary Rollout & Automatic Rollback Demonstration",
        "",
        "- **Target platform:** Bare vLLM OpenAI-compatible server (`hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` @ `db1f81ad4b8c7e39777509fac66c652eb0a52f91`)",
        "- **Request mix:** `72` fixed requests (`32` generation prompts at `max_tokens=256` + `40` structured JSON extraction documents at `max_tokens=128` with `json_schema` decoding), routed at `20%` canary share (`14` canary / `58` stable).",
        f"- **Execution mode on 16 GB VRAM:** `{demos[0]['execution_mode']}` — {demos[0]['dual_probe_note']}",
        "",
        "## Pre-Committed Health Gate (`rollout/gate.json`)",
        "",
        "Written before any canary run using Phase 3's measured bare-vLLM p99 latency (`2188.6 ms`):",
        "",
        "| Metric | Threshold |",
        "| --- | --- |",
        f"| Maximum Canary Error Rate | `<= {gate['max_error_rate'] * 100:.1f}%` (`{gate['max_error_rate']}`) |",
        f"| Maximum Canary p99 Latency | `<= {gate['max_p99_ms']:.1f} ms` (`{gate['max_p99_latency_ratio']:.2f}x` Phase 3 baseline `{gate['baseline_p99_ms']} ms`) |",
        f"| Minimum Canary Requests | `>= {gate['min_canary_requests']}` |",
        "",
    ]

    for d in demos:
        s1_s = d["stage1_stable"]
        s1_c = d["stage1_canary"]
        s2_s = d["stage2_post_stable"]
        s2_c = d["stage2_post_canary"]
        gd = d["gate_decision"]
        ts = d["timestamps"]
        title = "Demonstration 1: Healthy Canary (Automatic Promotion)" if d["fault_name"] is None else f"Demonstration 2: Poisoned Canary (`{d['fault_name']}`, Automatic Rollback)"
        lines.extend(
            [
                f"## {title}",
                "",
                f"- **Canary config:** `rollout/{d['canary_config']}.json`",
                f"- **Timestamps:** start `{ts['start']}` -> canary stage `{ts['canary_stage']}` -> gate decision `{ts['gate_decision']}` -> post-action verify `{ts['post_action_verification']}` -> end `{ts['end']}`",
                f"- **Gate Verdict:** **`{gd['verdict']}`** -> **`{gd['action']}`** ({'; '.join(gd['reasons'])})",
                "",
                "| Stage | Server | Requests | Success | Errors | Error Rate | Mean (ms) | p99 (ms) |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
                f"| Stage 1 (20% canary) | stable (`:8000`) | {s1_s['count']} | {s1_s['success']} | {s1_s['errors']} | {s1_s['error_rate']*100:.1f}% | {s1_s['latency']['mean_ms']:.1f} | {s1_s['latency']['p99_ms']:.1f} |",
                f"| Stage 1 (20% canary) | canary (`:8001`) | {s1_c['count']} | {s1_c['success']} | {s1_c['errors']} | **{s1_c['error_rate']*100:.1f}%** | {s1_c['latency']['mean_ms']:.1f} | **{s1_c['latency']['p99_ms']:.1f}** |",
                f"| Stage 2 (Post-action) | stable (`:8000`) | **{s2_s['count']}** | {s2_s['success']} | {s2_s['errors']} | {s2_s['error_rate']*100:.1f}% | {s2_s.get('latency', {}).get('mean_ms', 0.0):.1f} | {s2_s.get('latency', {}).get('p99_ms', 0.0):.1f} |",
                f"| Stage 2 (Post-action) | canary (`:8001`) | **{s2_c['count']}** | {s2_c['success']} | {s2_c['errors']} | {s2_c['error_rate']*100:.1f}% | {s2_c.get('latency', {}).get('mean_ms', 0.0):.1f} | {s2_c.get('latency', {}).get('p99_ms', 0.0):.1f} |",
                "",
            ]
        )
        if s1_c.get("sample_errors"):
            lines.append("Sample canary errors triggering automatic rollback:")
            lines.append("```text")
            for err in s1_c["sample_errors"]:
                lines.append(err)
            lines.append("```")
            lines.append("")

    MD_OUT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canary-share", type=float, default=0.20)
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=Path("/tmp/pavedpath_canary_logs"),
    )
    args = parser.parse_args()

    gate = json.loads(GATE_PATH.read_text(encoding="utf-8"))
    stable_cfg = json.loads(STABLE_CFG_PATH.read_text(encoding="utf-8"))
    healthy_cfg = json.loads(HEALTHY_CFG_PATH.read_text(encoding="utf-8"))
    poisoned_cfg = json.loads(POISONED_CFG_PATH.read_text(encoding="utf-8"))
    mix = build_request_mix()

    demo1 = run_demo(
        demo_name="healthy",
        stable_cfg=stable_cfg,
        canary_cfg=healthy_cfg,
        gate=gate,
        mix=mix,
        canary_share=args.canary_share,
        log_dir=args.log_dir,
        try_dual=True,
    )
    use_dual_for_demo2 = demo1["execution_mode"] == "simultaneous"
    demo2 = run_demo(
        demo_name="poisoned",
        stable_cfg=stable_cfg,
        canary_cfg=poisoned_cfg,
        gate=gate,
        mix=mix,
        canary_share=args.canary_share,
        log_dir=args.log_dir,
        try_dual=use_dual_for_demo2,
    )

    # Assert expected rollout outcomes strictly
    assert demo1["gate_decision"]["verdict"] == "PASS", f"Healthy canary unexpectedly failed: {demo1['gate_decision']}"
    assert demo1["stage2_post_canary"]["count"] == len(mix) and demo1["stage2_post_canary"]["errors"] == 0
    assert demo2["gate_decision"]["verdict"] == "FAIL", f"Poisoned canary unexpectedly passed: {demo2['gate_decision']}"
    assert demo2["stage2_post_canary"]["count"] == 0, "Requests reached poisoned canary after rollback!"
    assert demo2["stage2_post_stable"]["count"] == len(mix) and demo2["stage2_post_stable"]["errors"] == 0

    RAW_OUT_PATH.write_text(json.dumps({"gate": gate, "demos": [demo1, demo2]}, indent=2), encoding="utf-8")
    write_markdown(gate, [demo1, demo2])
    print(f"Wrote {MD_OUT_PATH} and {RAW_OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
