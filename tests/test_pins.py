"""CPU-only unit tests verifying version-pin agreement and drift detection."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from scripts.check_pins import verify_all_pins

REPO_ROOT = Path(__file__).resolve().parent.parent


def _copy_pin_files(dst: Path) -> Path:
    (dst / "results").mkdir(parents=True)
    (dst / "scripts").mkdir(parents=True)
    shutil.copy2(REPO_ROOT / "requirements.txt", dst / "requirements.txt")
    shutil.copy2(REPO_ROOT / "Dockerfile", dst / "Dockerfile")
    shutil.copy2(REPO_ROOT / "results" / "environment.md", dst / "results" / "environment.md")
    shutil.copy2(REPO_ROOT / "scripts" / "run_triton.sh", dst / "scripts" / "run_triton.sh")
    return dst


def test_repo_pins_agree() -> None:
    agreed = verify_all_pins(REPO_ROOT)
    assert agreed["vllm_version"] == "0.33.0"
    assert agreed["model_repo"] == "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4"
    assert agreed["model_revision"] == "db1f81ad4b8c7e39777509fac66c652eb0a52f91"
    assert agreed["triton_image_tag"] == "nvcr.io/nvidia/tritonserver:26.11-vllm-python-py3"


def test_vllm_drift_fails_loudly(tmp_path: Path) -> None:
    root = _copy_pin_files(tmp_path)
    df = root / "Dockerfile"
    df.write_text(df.read_text(encoding="utf-8").replace("VLLM_VERSION=0.33.0", "VLLM_VERSION=0.99.0"), encoding="utf-8")
    with pytest.raises(RuntimeError, match="PIN DRIFT in vllm_version"):
        verify_all_pins(root)


def test_model_revision_drift_fails_loudly(tmp_path: Path) -> None:
    root = _copy_pin_files(tmp_path)
    df = root / "Dockerfile"
    df.write_text(
        df.read_text(encoding="utf-8").replace(
            "db1f81ad4b8c7e39777509fac66c652eb0a52f91",
            "0000000000000000000000000000000000000000",
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="PIN DRIFT in model_revision"):
        verify_all_pins(root)


def test_triton_tag_drift_fails_loudly(tmp_path: Path) -> None:
    root = _copy_pin_files(tmp_path)
    sh = root / "scripts" / "run_triton.sh"
    sh.write_text(
        sh.read_text(encoding="utf-8").replace("26.11-vllm-python-py3", "25.01-vllm-python-py3"),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="PIN DRIFT in triton_image_tag"):
        verify_all_pins(root)
