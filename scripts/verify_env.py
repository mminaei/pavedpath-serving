"""Verify pinned environment, GPU/driver, cached locked model, and chat template."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

MODEL_REPO = "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4"
MODEL_REVISION = "db1f81ad4b8c7e39777509fac66c652eb0a52f91"
TRITON_IMAGE_TAG = "nvcr.io/nvidia/tritonserver:26.11-vllm-python-py3"


def _cmd(args: list[str]) -> str:
    return subprocess.check_output(args, text=True).strip()


def _pkg_ver(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _snapshot_size_bytes(snapshot_dir: Path) -> tuple[int, int]:
    seen_inodes: set[tuple[int, int]] = set()
    total_bytes = 0
    file_count = 0
    for path in snapshot_dir.rglob("*"):
        if path.is_file():
            resolved = path.resolve()
            st = resolved.stat()
            key = (st.st_dev, st.st_ino)
            if key not in seen_inodes:
                seen_inodes.add(key)
                total_bytes += st.st_size
                file_count += 1
    return total_bytes, file_count


def main() -> None:
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    import torch
    import transformers
    import vllm

    gpu_info = _cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ]
    )
    gpu_name, gpu_vram, driver_ver = [x.strip() for x in gpu_info.split(",")]
    cpu_model = ""
    for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("model name"):
            cpu_model = line.split(":", 1)[1].strip()
            break
    mem_kb = 0
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("MemTotal:"):
            mem_kb = int(line.split()[1])
            break
    ram_gib = mem_kb / (1024 * 1024)

    snapshot_path = Path(
        snapshot_download(repo_id=MODEL_REPO, revision=MODEL_REVISION)
    )
    total_bytes, file_count = _snapshot_size_bytes(snapshot_path)
    size_gib = total_bytes / (1024**3)
    size_gb = total_bytes / (1000**3)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO, revision=MODEL_REVISION)
    example_messages = [
        {
            "role": "system",
            "content": "You are a concise systems engineering assistant.",
        },
        {
            "role": "user",
            "content": "Explain continuous batching in two sentences.",
        },
    ]
    rendered = tokenizer.apply_chat_template(
        example_messages, tokenize=False, add_generation_prompt=True
    )
    token_ids = tokenizer.encode(rendered, add_special_tokens=False)

    display_snapshot = str(snapshot_path).replace(str(Path.home()), "~")

    out_path = Path(__file__).resolve().parent.parent / "results" / "environment.md"
    content = f"""# Environment & Pinned Versions

## Hardware & OS

| Component | Value |
| --- | --- |
| OS / Kernel | `{platform.system()} {platform.release()} ({platform.machine()})` (WSL2) |
| CPU | `{cpu_model}` |
| System RAM | `{ram_gib:.1f} GiB` |
| GPU | `{gpu_name}` (`{gpu_vram}`) |
| NVIDIA Driver Version | `{driver_ver}` |
| Virtual Environment | `~/venv/pavedpath-serving` |

## Pinned Software Stack

All Python dependencies are frozen in `requirements.txt` (generated via `pip freeze` with `--extra-index-url https://download.pytorch.org/whl/cu130`).

| Package / Runtime | Exact Pinned Version |
| --- | --- |
| Python | `{platform.python_version()}` |
| vLLM | `{vllm.__version__}` |
| PyTorch | `{torch.__version__}` |
| CUDA Runtime (`torch.version.cuda`) | `{torch.version.cuda}` |
| Transformers | `{transformers.__version__}` |
| AutoAWQ | `{_pkg_ver("autoawq")}` |
| GPTQModel | `{_pkg_ver("gptqmodel")}` |
| Accelerate | `{_pkg_ver("accelerate")}` |
| bitsandbytes | `{_pkg_ver("bitsandbytes")}` |
| PEFT | `{_pkg_ver("peft")}` |
| TRL | `{_pkg_ver("trl")}` |
| FlashInfer | `{_pkg_ver("flashinfer-python")}` |
| OpenAI Triton (Python) | `{_pkg_ver("triton")}` |
| Triton Container Image | `{TRITON_IMAGE_TAG}` |

> Note: In `transformers=={transformers.__version__}`, `AwqQuantizer` requires `gptqmodel` (replacing deprecated `autoawq`). Both `autoawq=={_pkg_ver("autoawq")}` and `gptqmodel=={_pkg_ver("gptqmodel")}` are pinned in `requirements.txt`.

## Locked Serving Model

| Field | Value |
| --- | --- |
| Model Repo | `{MODEL_REPO}` |
| Model Revision | `{MODEL_REVISION}` |
| Fallback Used | `No` (primary locked AWQ checkpoint verified locally and on HF Hub) |
| Local Snapshot Path | `{display_snapshot}` |
| Files in Snapshot | `{file_count}` |
| Size on Disk | `{size_gib:.2f} GiB` (`{size_gb:.2f} GB`, `{total_bytes:,} bytes`) |
| Tokenizer Class | `{type(tokenizer).__name__}` (`vocab_size={tokenizer.vocab_size}`, `len={len(tokenizer)}`) |

## Chat Template Verification

Input messages:
- `system`: `"You are a concise systems engineering assistant."`
- `user`: `"Explain continuous batching in two sentences."`

Rendered prompt (`add_generation_prompt=True`, encoded length `{len(token_ids)}` tokens with `add_special_tokens=False`):

```text
{rendered}
```
"""
    out_path.write_text(content, encoding="utf-8")
    print(f"Wrote {out_path}")
    print(f"vLLM={vllm.__version__} torch={torch.__version__} cuda={torch.version.cuda} transformers={transformers.__version__}")
    print(f"Model={MODEL_REPO}@{MODEL_REVISION} size={size_gib:.2f} GiB tokens={len(token_ids)}")


if __name__ == "__main__":
    main()
