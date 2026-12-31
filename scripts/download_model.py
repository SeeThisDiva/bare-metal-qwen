"""Download Qwen2.5-0.5B-Instruct into the local Hugging Face cache."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.config import ModelConfig
from engine.download import DEFAULT_REPO_ID, ensure_model_downloaded


def _format_size(num_bytes: int) -> str:
    mib = num_bytes / (1024 * 1024)
    if mib >= 1.0:
        return f"{mib:,.2f} MiB ({num_bytes:,} B)"
    kib = num_bytes / 1024
    return f"{kib:,.2f} KiB ({num_bytes:,} B)"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download Qwen2.5-0.5B-Instruct files into local cache."
    )
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="Hugging Face repo ID.")
    parser.add_argument(
        "--model-dir",
        default=None,
        help="Optional local directory containing model.safetensors and config.json.",
    )
    args = parser.parse_args()

    model_dir = ensure_model_downloaded(repo_id=args.repo_id, model_dir=args.model_dir)
    cfg = ModelConfig.from_json_file(model_dir / "config.json")

    print(f"Model directory: {model_dir}")
    print("\nFiles:")
    for path in sorted(p for p in model_dir.iterdir() if p.is_file()):
        print(f"  - {path.name:<25} {_format_size(path.stat().st_size)}")

    print("\nParsed ModelConfig:")
    print(f"  architectures           : {cfg.architectures}")
    print(f"  model_type              : {cfg.model_type}")
    print(f"  torch_dtype             : {cfg.torch_dtype}")
    print(f"  vocab_size              : {cfg.vocab_size:,}")
    print(f"  hidden_size             : {cfg.hidden_size}")
    print(f"  intermediate_size       : {cfg.intermediate_size}")
    print(f"  num_hidden_layers       : {cfg.num_hidden_layers}")
    print(
        f"  attention heads (Q/KV)  : {cfg.num_attention_heads} / {cfg.num_key_value_heads} "
        f"(head_dim={cfg.head_dim}, GQA ratio={cfg.num_key_value_groups}:1)"
    )
    print(f"  rms_norm_eps            : {cfg.rms_norm_eps}")
    print(f"  rope_theta              : {cfg.rope_theta:,.1f}")
    print(f"  max_position_embeddings : {cfg.max_position_embeddings:,}")
    print(f"  tie_word_embeddings     : {cfg.tie_word_embeddings}")
    print(f"  bos / eos token IDs     : {cfg.bos_token_id} / {cfg.eos_token_id}")


if __name__ == "__main__":
    main()
