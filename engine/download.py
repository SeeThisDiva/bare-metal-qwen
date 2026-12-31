"""Model file locator and Hugging Face Hub downloader.

Downloads weights into Hugging Face's local cache (~/.cache/huggingface/hub)
by default so large binaries stay outside the workspace directory.
"""

from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import snapshot_download

DEFAULT_REPO_ID = "Qwen/Qwen2.5-0.5B-Instruct"
_MODEL_ALLOW_PATTERNS = ["*.json", "*.txt", "*.safetensors"]


def _has_required_files(directory: Path) -> bool:
    return (directory / "model.safetensors").is_file() and (
        directory / "config.json"
    ).is_file()


def ensure_model_downloaded(
    repo_id: str = DEFAULT_REPO_ID,
    model_dir: str | Path | None = None,
) -> Path:
    """Return a local directory containing the model files, downloading if needed.

    Resolution order:
    1. Explicit ``model_dir`` argument (if provided).
    2. ``QWEN_MODEL_DIR`` environment variable (if set).
    3. Local Hugging Face Hub cache via ``huggingface_hub.snapshot_download``.
    """
    candidate = model_dir if model_dir is not None else os.environ.get("QWEN_MODEL_DIR")
    if candidate:
        resolved = Path(candidate).expanduser().resolve()
        if not _has_required_files(resolved):
            raise FileNotFoundError(
                f"Specified model directory '{resolved}' must contain both "
                "'model.safetensors' and 'config.json'."
            )
        return resolved

    snapshot_path = snapshot_download(
        repo_id=repo_id,
        allow_patterns=_MODEL_ALLOW_PATTERNS,
    )
    resolved = Path(snapshot_path).resolve()
    if not _has_required_files(resolved):
        raise FileNotFoundError(
            f"Downloaded snapshot '{resolved}' for '{repo_id}' is missing "
            "'model.safetensors' or 'config.json'."
        )
    return resolved
