# Environment & Pinned Versions

## Hardware & OS

| Component | Value |
| --- | --- |
| OS / Kernel | `Linux 6.18.58.1-microsoft-standard-WSL2 (x86_64)` (WSL2) |
| CPU | `AMD Ryzen 9 9955HX3D 16-Core Processor` |
| System RAM | `23.6 GiB` |
| GPU | `NVIDIA GeForce RTX 5080 Laptop GPU` (`16303 MiB`) |
| NVIDIA Driver Version | `616.56` |
| Virtual Environment | `~/venv/pavedpath-serving` |

## Pinned Software Stack

All Python dependencies are frozen in `requirements.txt` (generated via `pip freeze` with `--extra-index-url https://download.pytorch.org/whl/cu130`).

| Package / Runtime | Exact Pinned Version |
| --- | --- |
| Python | `3.12.16` |
| vLLM | `0.33.0` |
| PyTorch | `2.14.0+cu130` |
| CUDA Runtime (`torch.version.cuda`) | `13.0` |
| Transformers | `5.20.2` |
| AutoAWQ | `0.2.9` |
| GPTQModel | `7.6.0` |
| Accelerate | `1.16.0` |
| bitsandbytes | `0.51.0` |
| PEFT | `0.22.0` |
| TRL | `1.20.0` |
| FlashInfer | `0.7.2.post1` |
| OpenAI Triton (Python) | `3.8.0` |
| Triton Container Image | `nvcr.io/nvidia/tritonserver:26.11-vllm-python-py3` |
| Triton Image Digest | `sha256:6e33b9d1956c2e2ce89db49b7f2f6d870c2a9274562a735932908ec2251ce057` |

> Note: In `transformers==5.20.2`, `AwqQuantizer` requires `gptqmodel` (replacing deprecated `autoawq`). Both `autoawq==0.2.9` and `gptqmodel==7.6.0` are pinned in `requirements.txt`.

## Locked Serving Model

| Field | Value |
| --- | --- |
| Model Repo | `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` |
| Model Revision | `db1f81ad4b8c7e39777509fac66c652eb0a52f91` |
| Fallback Used | `No` (primary locked AWQ checkpoint verified locally and on HF Hub) |
| Local Snapshot Path | `~/.cache/huggingface/hub/models--hugging-quants--Meta-Llama-3.1-8B-Instruct-AWQ-INT4/snapshots/db1f81ad4b8c7e39777509fac66c652eb0a52f91` |
| Files in Snapshot | `12` |
| Size on Disk | `5.34 GiB` (`5.74 GB`, `5,737,168,343 bytes`) |
| Tokenizer Class | `TokenizersBackend` (`vocab_size=128000`, `len=128256`) |

## Chat Template Verification

Input messages:
- `system`: `"You are a concise systems engineering assistant."`
- `user`: `"Explain continuous batching in two sentences."`

Rendered prompt (`add_generation_prompt=True`, encoded length `51` tokens with `add_special_tokens=False`):

```text
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

Cutting Knowledge Date: December 2023
Today Date: 26 Jul 2024

You are a concise systems engineering assistant.<|eot_id|><|start_header_id|>user<|end_header_id|>

Explain continuous batching in two sentences.<|eot_id|><|start_header_id|>assistant<|end_header_id|>


```
