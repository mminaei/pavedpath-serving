"""Verify strict version and revision pin agreement across repo files.

Checks:
1. vLLM version matches across requirements.txt, Dockerfile, and results/environment.md.
2. Model repo and revision SHA match across Dockerfile and results/environment.md.
3. Triton container image tag matches across scripts/run_triton.sh and results/environment.md.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path


def _must_match(pattern: str, text: str, label: str) -> str:
    m = re.search(pattern, text, flags=re.MULTILINE)
    if not m:
        raise ValueError(f"Could not locate {label} using pattern {pattern!r}")
    return m.group(1).strip()


def extract_pins(repo_root: Path) -> dict[str, dict[str, str]]:
    req_text = (repo_root / "requirements.txt").read_text(encoding="utf-8")
    df_text = (repo_root / "Dockerfile").read_text(encoding="utf-8")
    env_text = (repo_root / "results" / "environment.md").read_text(encoding="utf-8")
    triton_text = (repo_root / "scripts" / "run_triton.sh").read_text(encoding="utf-8")

    return {
        "vllm_version": {
            "requirements.txt": _must_match(r"^vllm==([^\s#]+)$", req_text, "vllm in requirements.txt"),
            "Dockerfile": _must_match(r"VLLM_VERSION=([^\s\\]+)", df_text, "VLLM_VERSION in Dockerfile"),
            "results/environment.md": _must_match(
                r"^\|\s*vLLM\s*\|\s*`([^`]+)`\s*\|$", env_text, "vLLM in results/environment.md"
            ),
        },
        "model_repo": {
            "Dockerfile": _must_match(r"MODEL_REPO=([^\s\\]+)", df_text, "MODEL_REPO in Dockerfile"),
            "results/environment.md": _must_match(
                r"^\|\s*Model Repo\s*\|\s*`([^`]+)`\s*\|$",
                env_text,
                "Model Repo in results/environment.md",
            ),
        },
        "model_revision": {
            "Dockerfile": _must_match(
                r"MODEL_REVISION=([^\s\\]+)", df_text, "MODEL_REVISION in Dockerfile"
            ),
            "results/environment.md": _must_match(
                r"^\|\s*Model Revision\s*\|\s*`([^`]+)`\s*\|$",
                env_text,
                "Model Revision in results/environment.md",
            ),
        },
        "triton_image_tag": {
            "scripts/run_triton.sh": _must_match(
                r'^TRITON_IMAGE="([^"]+)"$', triton_text, "TRITON_IMAGE in scripts/run_triton.sh"
            ),
            "results/environment.md": _must_match(
                r"^\|\s*Triton Container Image\s*\|\s*`([^`]+)`\s*\|$",
                env_text,
                "Triton Container Image in results/environment.md",
            ),
        },
    }


def verify_all_pins(repo_root: Path) -> dict[str, str]:
    pins = extract_pins(repo_root)
    errors: list[str] = []
    agreed: dict[str, str] = {}

    df_text = (repo_root / "Dockerfile").read_text(encoding="utf-8")
    if "pip install --no-cache-dir -r /app/requirements.txt" not in df_text and "pip install -r" not in df_text:
        errors.append("Dockerfile must install exact pinned requirements.txt")

    for pin_name, sources in pins.items():
        unique_vals = set(sources.values())
        if len(unique_vals) != 1:
            detail = ", ".join(f"{k}={v!r}" for k, v in sources.items())
            errors.append(f"PIN DRIFT in {pin_name}: {detail}")
        else:
            agreed[pin_name] = next(iter(unique_vals))

    if errors:
        raise RuntimeError("\n".join(errors))
    return agreed


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    try:
        agreed = verify_all_pins(repo_root)
    except Exception as exc:  # noqa: BLE001
        print(f"PIN CHECK FAILED:\n{exc}", file=sys.stderr)
        sys.exit(1)

    print("PIN CHECK PASSED:")
    for key, val in agreed.items():
        print(f"  {key}: {val}")


if __name__ == "__main__":
    main()
