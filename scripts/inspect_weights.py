"""Inspect safetensors binary layout, all layer names, shapes, and memory footprint."""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.config import ModelConfig
from engine.download import DEFAULT_REPO_ID, ensure_model_downloaded
from engine.safetensors import SafetensorsFile


def _format_mib(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parse model.safetensors from scratch and print layer names & shapes."
    )
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="Hugging Face repo ID.")
    parser.add_argument("--model-dir", default=None, help="Optional local model directory.")
    parser.add_argument(
        "--raw-order",
        action="store_true",
        help="Print tensors in raw JSON header order instead of natural layer order.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum number of tensors to display (0 = print all tensors).",
    )
    parser.add_argument(
        "--verify-sample",
        action="store_true",
        help="Decode sample tensors to FP32 and print summary statistics.",
    )
    args = parser.parse_args()

    model_dir = ensure_model_downloaded(repo_id=args.repo_id, model_dir=args.model_dir)
    cfg = ModelConfig.from_json_file(model_dir / "config.json")
    safetensors_path = model_dir / "model.safetensors"

    header_len_bytes = struct.pack("<Q", 0)
    with safetensors_path.open("rb") as f:
        header_len_bytes = f.read(8)

    with SafetensorsFile(safetensors_path) as sf:
        print("=" * 104)
        print("SAFETENSORS BINARY LAYOUT")
        print("=" * 104)
        print(f"File path          : {safetensors_path}")
        print(f"Total file size    : {sf.file_size:,} bytes ({sf.file_size / (1024**2):.2f} MiB)")
        print(
            f"Bytes [0..8)       : uint64 LE header length = {sf.header_size:,} bytes "
            f"(hex: {header_len_bytes.hex(' ')})"
        )
        print(f"Bytes [8..{sf.data_start}) : UTF-8 JSON header ({sf.header_size:,} bytes)")
        print(
            f"Bytes [{sf.data_start}..{sf.file_size}) : Raw tensor data section "
            f"({sf.file_size - sf.data_start:,} bytes)"
        )
        print(f"__metadata__       : {sf.metadata}")
        print(f"Total tensors      : {len(sf)}")

        names = sf.keys(natural_sort=not args.raw_order)
        display_names = names[: args.limit] if args.limit > 0 else names

        print("\n" + "=" * 104)
        print(
            f"TENSOR TABLE ({len(display_names)} of {len(names)} shown; "
            f"order={'raw header' if args.raw_order else 'natural layer'})"
        )
        print("=" * 104)
        header = (
            f"{'Idx':>3}  {'Tensor Name':<48} {'Dtype':<5} {'Shape':<16} "
            f"{'Params':>11} {'Data Offsets [begin, end)':<26} {'Size MiB':>9}"
        )
        print(header)
        print("-" * len(header))

        total_params = 0
        total_data_bytes = 0
        embed_params = 0
        block_params = 0
        norm_params = 0

        for idx, name in enumerate(names):
            spec = sf.spec(name)
            total_params += spec.num_elements
            total_data_bytes += spec.nbytes
            if "embed_tokens" in name:
                embed_params += spec.num_elements
            elif ".layers." in name:
                block_params += spec.num_elements
            else:
                norm_params += spec.num_elements

            if idx < len(display_names):
                shape_str = str(list(spec.shape))
                off_str = f"[{spec.data_offsets[0]:,}, {spec.data_offsets[1]:,})"
                print(
                    f"{idx:>3}  {spec.name:<48} {spec.dtype:<5} {shape_str:<16} "
                    f"{spec.num_elements:>11,} {off_str:<26} {_format_mib(spec.nbytes):>9}"
                )

        print("\n" + "=" * 104)
        print("ARCHITECTURE & MEMORY SUMMARY")
        print("=" * 104)
        print(f"Total parameters       : {total_params:,}")
        print(f"  - embed_tokens       : {embed_params:,} ({100 * embed_params / total_params:.2f}%)")
        print(
            f"  - {cfg.num_hidden_layers} transformer blocks: {block_params:,} "
            f"({100 * block_params / total_params:.2f}%)"
        )
        print(f"  - final RMSNorm      : {norm_params:,}")
        print(
            f"  - lm_head.weight     : tied to embed_tokens.weight "
            f"(tie_word_embeddings={cfg.tie_word_embeddings})"
        )
        print(f"Raw data bytes summed  : {total_data_bytes:,} bytes")
        print("\nEstimated weight memory footprint across precisions:")
        for label, bits_per_param in (
            ("FP32 (32-bit)", 32),
            ("BF16 / FP16 (16-bit)", 16),
            ("INT8 (8-bit)", 8),
            ("INT4 (4-bit)", 4),
        ):
            mib = (total_params * bits_per_param / 8) / (1024 * 1024)
            print(f"  - {label:<22}: {mib:8.2f} MiB")

        if args.verify_sample:
            print("\nSample BF16 -> FP32 decoded statistics:")
            for sample_name in (
                "model.embed_tokens.weight",
                "model.layers.0.self_attn.q_proj.weight",
                "model.layers.0.self_attn.q_proj.bias",
                "model.norm.weight",
            ):
                arr = sf.get_tensor(sample_name, dtype=np.float32)
                print(
                    f"  - {sample_name:<40} shape={arr.shape!s:<14} "
                    f"min={arr.min():+.5f} max={arr.max():+.5f} "
                    f"mean={arr.mean():+.6f} std={arr.std():.5f}"
                )


if __name__ == "__main__":
    main()
