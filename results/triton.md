# Triton Hosting Layer Findings (Phase 4 — Parked After Two Genuine Attempts)

- **Status:** **PARKED** (two genuine attempts executed on Docker Desktop WSL2 + RTX 5080 Laptop 16 GB; blocked by CUDA 13.5 PTX / WSL2 host driver `616.56` incompatibility — per the project guardrail, no silent tag substitution was performed and subsequent phases proceed cleanly).
- **Pinned Container Image:** `nvcr.io/nvidia/tritonserver:26.11-vllm-python-py3`
- **Image Digest:** `sha256:6e33b9d1956c2e2ce89db49b7f2f6d870c2a9274562a735932908ec2251ce057`
- **Triton Version:** `2.75.0` (NVIDIA Release `26.11`, build `80720975`)
- **Model Repository Committed:** `triton/model_repository/llama31_8b_awq/` (`config.pbtxt`, `1/model.json`; weights excluded and mounted from `~/.cache/huggingface`)
- **Launch Script:** `scripts/run_triton.sh`

## Prominent Version-Drift Finding (Phase 0 Pin vs. Triton 26.11 Container)

Inspecting the official NVIDIA Triton container immediately surfaced real upstream version drift against our Phase 0 pinned environment—mirroring the exact vendor-container coupling problem Netflix cited when building its own version-pinned serving artifacts:

| Component | Phase 0 Pinned Stack | Triton `26.11-vllm-python-py3` Bundled | Match / Drift |
| --- | --- | --- | --- |
| vLLM | `0.33.0` | `0.33.0+908da4f6.dev` | **DRIFT** (pre-release dev snapshot) |
| PyTorch | `2.14.0+cu130` | `2.15.0a0+fd23299d96.nv26.11` | **DRIFT** (NVIDIA internal alpha) |
| CUDA Runtime | `13.0` | `13.5` (requires Driver `>= 620.70`) | **DRIFT** (host WSL2 driver is `616.56` / CUDA UMD `13.4`) |
| Transformers | `5.20.2` | `5.20.2` | Match |
| Startup Free VRAM (`15.89 GiB` total) | `14.61 GiB` free (bare vLLM) | `11.81 GiB` free (inside Triton) | **`2.80 GiB` Triton static VRAM tax** |

## Bare vLLM Baseline vs. Triton Load Comparison

| Concurrency | Bare vLLM (Phase 3) TTFT p50 (ms) | Bare vLLM (Phase 3) E2E p99 (ms) | Bare vLLM (Phase 3) tok/s | Triton 26.11 + vLLM |
| ---: | ---: | ---: | ---: | --- |
| 1 | `26.0` | `2188.6` | `117.48` | Blocked (`cudaErrorUnsupportedPtxVersion`) |
| 8 | `30.3` | `2281.2` | `811.79` | Blocked (`cudaErrorUnsupportedPtxVersion`) |
| 32 | `138.6` | `3157.0` | `1956.90` | Blocked (`cudaErrorUnsupportedPtxVersion`) |

## Verbatim Failure Evidence (Two Genuine Attempts)

### Attempt 1 (`gpu_memory_utilization=0.85`, matching Phase 3)

Triton's C++ runtime, CUDA memory pool, and Python backend stub consumed `2.80 GiB` more VRAM before vLLM initialized than bare vLLM, leaving `11.81 / 15.89 GiB` free and causing vLLM's startup memory reservation check to fail:

```text
ERROR: This container was built for NVIDIA Driver Release 620.70 or later, but
       version 616.56 was detected and compatibility mode is UNAVAILABLE.

(EngineCore pid=556) ERROR [core.py:1584]   File "/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/utils.py", line 762, in request_memory
(EngineCore pid=556) ERROR [core.py:1584]     raise ValueError(
(EngineCore pid=556) ERROR [core.py:1584] ValueError: Free memory on device cuda:0 (11.81/15.89 GiB) on startup is less than desired GPU memory utilization (0.85, 13.51 GiB). Decrease GPU memory utilization or reduce GPU memory used by other processes.
```

### Attempt 2 (Fix: `gpu_memory_utilization=0.70` in `1/model.json`)

Lowering `gpu_memory_utilization` to `0.70` bypassed the VRAM check: all `5.39 GiB` of AWQ safetensors loaded (`35.26 s`) and `torch.compile` succeeded (`13.79 s`). However, CUDA graph / FlashAttention warmup failed because Triton `26.11`'s FlashAttention binaries were compiled for CUDA `13.5` PTX, which the WSL2 `616.56` (CUDA `13.4`) driver cannot JIT without datacenter forward-compatibility libraries (unsupported on WSL2 WDDM):

```text
ERROR: This container was built for NVIDIA Driver Release 620.70 or later, but
       version 616.56 was detected and compatibility mode is UNAVAILABLE.

(EngineCore pid=555) INFO [model_runner.py:431] Model loading took 5.39 GiB memory and 35.259071 seconds
(EngineCore pid=555) INFO [monitor.py:62] [backbone] torch.compile took 13.79 s in total
(EngineCore pid=555) ERROR [core.py:1584]   File "/usr/local/lib/python3.12/dist-packages/vllm/vllm_flash_attn/flash_attn_interface.py", line 356, in flash_attn_varlen_func
(EngineCore pid=555) ERROR [core.py:1584]     out, softmax_lse = torch.ops._vllm_fa2_C.varlen_fwd(
(EngineCore pid=555) ERROR [core.py:1584] RuntimeError: CUDA error: the provided PTX was compiled with an unsupported toolchain.
(EngineCore pid=555) ERROR [core.py:1584] Search for `cudaErrorUnsupportedPtxVersion' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html for more information.
error: creating server: Internal - failed to load all models
```

## What Triton Buys vs. What It Costs

NVIDIA Triton buys an organization one uniform serving surface (`HTTP`/`gRPC` v2 inference protocol, `/v2/health/ready`, `:8002/metrics`, and standardized model-repository lifecycle management) across PyTorch, TensorRT, ONNX, Python, and vLLM backends—crucial when a platform team operates hundreds of heterogeneous model types behind a single gateway. What this phase proved empirically is the real operational cost of adopting a vendor-bundled Triton container: a `2.80 GiB` static VRAM tax (`17.6%` of a 16 GB GPU before weights load) and tight coupling to NVIDIA's monthly container bundle (`vllm==0.33.0+908da4f6.dev`, alpha `torch==2.15.0a0`, and `CUDA 13.5` PTX that broke on host driver `616.56` where our self-pinned `CUDA 13.0` + `vllm==0.33.0` stack runs cleanly). This directly motivates Phase 5's version-pinned image owned by the serving repository.
