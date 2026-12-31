"""Phase 1 verification tests: pure-Python/NumPy safetensors parser & BF16 decoder."""

from __future__ import annotations

import ast
import json
import struct
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest
from safetensors import safe_open
from safetensors.numpy import save_file

from engine.config import ModelConfig
from engine.download import ensure_model_downloaded
from engine.safetensors import SafetensorsError, SafetensorsFile, bf16_to_fp32

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN_ENGINE_IMPORTS = {
    "torch",
    "transformers",
    "safetensors",
    "tokenizers",
    "ml_dtypes",
    "llama_cpp",
    "cupy",
    "triton",
}


def test_engine_zero_forbidden_imports() -> None:
    """Ensure engine/ uses only stdlib, numpy, and huggingface_hub (in download.py)."""
    engine_dir = PROJECT_ROOT / "engine"
    py_files = sorted(engine_dir.rglob("*.py"))
    assert py_files, "Expected Python files inside engine/"

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_pkg = alias.name.split(".")[0]
                    assert top_pkg not in FORBIDDEN_ENGINE_IMPORTS, (
                        f"Forbidden import '{top_pkg}' in {py_file}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_pkg = node.module.split(".")[0]
                assert top_pkg not in FORBIDDEN_ENGINE_IMPORTS, (
                    f"Forbidden import '{top_pkg}' in {py_file}"
                )


def test_bf16_to_fp32_exhaustive_all_65536_bit_patterns() -> None:
    """Verify bf16_to_fp32 against ml_dtypes.bfloat16 on all 65,536 16-bit patterns."""
    all_u16 = np.arange(65536, dtype=np.uint16)
    ours = bf16_to_fp32(all_u16)
    ref = all_u16.view(ml_dtypes.bfloat16).astype(np.float32)

    assert ours.dtype == np.float32
    assert ours.shape == (65536,)

    ref_nan = np.isnan(ref)
    ours_nan = np.isnan(ours)
    assert np.array_equal(ours_nan, ref_nan), "NaN classification mismatch"

    # Every non-NaN bit pattern must match IEEE-754 float32 bits identically (including -0.0, +/-Inf).
    non_nan = ~ref_nan
    assert np.array_equal(
        ours[non_nan].view(np.uint32),
        ref[non_nan].view(np.uint32),
    )

    # Explicit edge-case checks: +0.0, -0.0, +1.0, -1.0, +Inf, -Inf
    assert ours[0x0000].view(np.uint32) == np.uint32(0x00000000)
    assert ours[0x8000].view(np.uint32) == np.uint32(0x80000000)
    assert ours[0x3F80] == np.float32(1.0)
    assert ours[0xBF80] == np.float32(-1.0)
    assert np.isposinf(ours[0x7F80])
    assert np.isneginf(ours[0xFF80])

    # Shape preservation across 0-D scalar, 1-D, 2-D, and 3-D inputs.
    scalar_arr = np.array(0x3F80, dtype=np.uint16)
    assert bf16_to_fp32(scalar_arr).shape == ()
    assert bf16_to_fp32(scalar_arr) == np.float32(1.0)
    assert bf16_to_fp32(np.uint16(0xBF80)) == np.float32(-1.0)

    for shape in ((8,), (4, 16), (2, 3, 5)):
        sample = np.arange(int(np.prod(shape)), dtype=np.uint16).reshape(shape)
        out = bf16_to_fp32(sample)
        expected = sample.view(ml_dtypes.bfloat16).astype(np.float32)
        assert out.shape == shape
        assert np.array_equal(out.view(np.uint32), expected.view(np.uint32))


def test_synthetic_safetensors_roundtrip_all_dtypes(tmp_path: Path) -> None:
    """Round-trip synthetic tensors across NumPy dtypes against official safetensors writer."""
    tensors = {
        "f64": np.array([[1.5, -2.25], [0.0, 3.125]], dtype=np.float64),
        "f32": np.linspace(-5.0, 5.0, 12, dtype=np.float32).reshape(3, 4),
        "f16": np.array([0.5, -1.5, 42.0], dtype=np.float16),
        "i64": np.array([-10**12, 0, 10**12], dtype=np.int64),
        "i32": np.array([-100, 0, 100], dtype=np.int32),
        "i16": np.array([-32000, 123, 32000], dtype=np.int16),
        "i8": np.array([-128, 0, 127], dtype=np.int8),
        "u8": np.array([0, 128, 255], dtype=np.uint8),
        "bool": np.array([True, False, True], dtype=np.bool_),
        "scalar_f32": np.array(3.5, dtype=np.float32),
        "empty_f32": np.empty((0, 4), dtype=np.float32),
    }
    metadata = {"format": "pt", "source": "unit-test"}
    file_path = tmp_path / "synthetic.safetensors"
    save_file(tensors, str(file_path), metadata=metadata)

    with SafetensorsFile(file_path) as sf:
        assert sf.metadata == metadata
        assert set(sf.keys()) == set(tensors.keys())
        for name, expected in tensors.items():
            loaded = sf.get_tensor(name, dtype=None, copy=True)
            assert loaded.dtype == expected.dtype
            assert loaded.shape == expected.shape
            assert np.array_equal(loaded, expected)

    # Confirm Windows file handles are fully released after context manager exit.
    file_path.unlink()
    assert not file_path.exists()


def _write_raw_safetensors(path: Path, header_bytes: bytes, data_bytes: bytes) -> None:
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        f.write(data_bytes)


def test_malformed_safetensors_rejected(tmp_path: Path) -> None:
    """Reject truncated, malformed, out-of-bounds, and overlapping safetensors files."""
    # 1. File shorter than 8-byte header size prefix.
    p_short = tmp_path / "short.safetensors"
    p_short.write_bytes(b"\x01\x02\x03")
    with pytest.raises(SafetensorsError):
        SafetensorsFile(p_short)

    # 2. Header size == 0.
    p_zero_hdr = tmp_path / "zero_hdr.safetensors"
    p_zero_hdr.write_bytes(struct.pack("<Q", 0) + b"{}")
    with pytest.raises(SafetensorsError):
        SafetensorsFile(p_zero_hdr)

    # 3. Header size larger than actual file.
    p_oob_hdr = tmp_path / "oob_hdr.safetensors"
    p_oob_hdr.write_bytes(struct.pack("<Q", 4096) + b"{}")
    with pytest.raises(SafetensorsError):
        SafetensorsFile(p_oob_hdr)

    # 4. Invalid UTF-8 in header.
    p_bad_utf8 = tmp_path / "bad_utf8.safetensors"
    _write_raw_safetensors(p_bad_utf8, b"\xff\xfe\xfd", b"")
    with pytest.raises(SafetensorsError):
        SafetensorsFile(p_bad_utf8)

    # 5. Invalid JSON in header.
    p_bad_json = tmp_path / "bad_json.safetensors"
    _write_raw_safetensors(p_bad_json, b"{not valid json", b"")
    with pytest.raises(SafetensorsError):
        SafetensorsFile(p_bad_json)

    # 6. Out-of-bounds data_offsets.
    p_oob_data = tmp_path / "oob_data.safetensors"
    hdr_oob = json.dumps(
        {"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}
    ).encode("utf-8")
    _write_raw_safetensors(p_oob_data, hdr_oob, b"\x00" * 8)
    with pytest.raises(SafetensorsError):
        SafetensorsFile(p_oob_data)

    # 7. Mismatched shape * itemsize vs data_offsets span.
    p_mismatch = tmp_path / "mismatch.safetensors"
    hdr_mismatch = json.dumps(
        {"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 8]}}
    ).encode("utf-8")
    _write_raw_safetensors(p_mismatch, hdr_mismatch, b"\x00" * 16)
    with pytest.raises(SafetensorsError):
        SafetensorsFile(p_mismatch)

    # 8. Overlapping tensor buffers.
    p_overlap = tmp_path / "overlap.safetensors"
    hdr_overlap = json.dumps(
        {
            "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]},
        }
    ).encode("utf-8")
    _write_raw_safetensors(p_overlap, hdr_overlap, b"\x00" * 16)
    with pytest.raises(SafetensorsError):
        SafetensorsFile(p_overlap)

    # 9. Unknown dtype.
    p_dtype = tmp_path / "bad_dtype.safetensors"
    hdr_dtype = json.dumps(
        {"w": {"dtype": "FP99", "shape": [1], "data_offsets": [0, 4]}}
    ).encode("utf-8")
    _write_raw_safetensors(p_dtype, hdr_dtype, b"\x00" * 4)
    with pytest.raises(SafetensorsError):
        SafetensorsFile(p_dtype)


def test_qwen25_05b_matches_reference_safetensors() -> None:
    """Verify Qwen2.5-0.5B-Instruct metadata, 290 shapes/dtypes, and BF16 values."""
    model_dir = ensure_model_downloaded()
    cfg = ModelConfig.from_json_file(model_dir / "config.json")

    assert cfg.model_type == "qwen2"
    assert cfg.vocab_size == 151936
    assert cfg.hidden_size == 896
    assert cfg.intermediate_size == 4864
    assert cfg.num_hidden_layers == 24
    assert cfg.num_attention_heads == 14
    assert cfg.num_key_value_heads == 2
    assert cfg.head_dim == 64
    assert cfg.num_key_value_groups == 7
    assert cfg.tie_word_embeddings is True

    sf_path = model_dir / "model.safetensors"
    with SafetensorsFile(sf_path) as ours, safe_open(
        str(sf_path), framework="np"
    ) as ref:
        assert ours.metadata == ref.metadata()
        assert ours.metadata == {"format": "pt"}

        our_keys = set(ours.keys())
        ref_keys = set(ref.keys())
        assert our_keys == ref_keys
        assert len(our_keys) == 290

        total_params = 0
        for name in sorted(ref_keys):
            spec = ours.spec(name)
            ref_slice = ref.get_slice(name)
            assert list(spec.shape) == list(ref_slice.get_shape())
            assert spec.dtype == ref_slice.get_dtype()
            assert spec.dtype == "BF16"
            total_params += spec.num_elements

        assert total_params == 494_032_768
        assert "lm_head.weight" not in our_keys

        # Verify bit-exact BF16 -> FP32 decoding on representative slices & layers.
        embed_raw = ours.get_raw_bf16("model.embed_tokens.weight")
        embed_ours = ours.get_tensor("model.embed_tokens.weight", dtype=np.float32)
        for row_slice in (slice(0, 64), slice(75000, 75064), slice(-64, None)):
            ref_fp32 = (
                embed_raw[row_slice].view(ml_dtypes.bfloat16).astype(np.float32)
            )
            assert np.array_equal(
                embed_ours[row_slice].view(np.uint32),
                ref_fp32.view(np.uint32),
            )
        del embed_raw

        layer_tensors_to_check = [
            f"model.layers.{layer_idx}.{suffix}"
            for layer_idx in (0, 23)
            for suffix in (
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "self_attn.q_proj.weight",
                "self_attn.q_proj.bias",
                "self_attn.k_proj.weight",
                "self_attn.k_proj.bias",
                "self_attn.v_proj.weight",
                "self_attn.v_proj.bias",
                "self_attn.o_proj.weight",
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "mlp.down_proj.weight",
            )
        ] + ["model.norm.weight"]

        for name in layer_tensors_to_check:
            raw_u16 = ours.get_raw_bf16(name)
            ours_fp32 = ours.get_tensor(name, dtype=np.float32)
            ref_fp32 = raw_u16.view(ml_dtypes.bfloat16).astype(np.float32)
            assert np.array_equal(
                ours_fp32.view(np.uint32),
                ref_fp32.view(np.uint32),
            ), f"BF16 -> FP32 mismatch on {name}"
            del raw_u16
