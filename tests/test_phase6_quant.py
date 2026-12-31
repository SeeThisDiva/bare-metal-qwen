"""Phase 6 verification tests: INT8/INT4 quantization accuracy, memory, and perplexity delta."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from benchmarks.eval_corpus import get_eval_token_ids
from engine.download import ensure_model_downloaded
from engine.generate import greedy_generate
from engine.model import Qwen2Model
from engine.quant import (
    QuantizedQwen2Model,
    compute_perplexity,
    quantize_int4_groupwise,
    quantize_int8_per_channel,
)
from engine.tokenizer import BPETokenizer


@pytest.fixture(scope="module")
def model_dir() -> Path:
    return ensure_model_downloaded()


@pytest.fixture(scope="module")
def tokenizer(model_dir: Path) -> BPETokenizer:
    return BPETokenizer.from_pretrained(model_dir)


def test_int8_and_int4_unit_roundtrip_and_bounds() -> None:
    """Verify INT8 per-channel and INT4 group-wise packing/unpacking & error bounds."""
    rng = np.random.default_rng(123)
    w = rng.normal(0.0, 0.25, size=(32, 128)).astype(np.float32)
    b = rng.normal(0.0, 0.05, size=(32,)).astype(np.float32)
    # Include an all-zero row to verify zero-scale guard.
    w[5, :] = 0.0

    # INT8 per-channel.
    q8 = quantize_int8_per_channel(w, bias=b)
    assert q8.q.dtype == np.int8 and q8.q.shape == (32, 128)
    assert q8.scales.dtype == np.float32 and q8.scales.shape == (32,)
    w8 = q8.dequantize()
    assert w8.dtype == np.float32
    assert np.allclose(w8[5], 0.0)
    max_err8 = np.max(np.abs(w - w8), axis=1)
    assert np.all(max_err8 <= q8.scales * 0.5 + 1e-6)

    x = rng.normal(0.0, 1.0, size=(3, 128)).astype(np.float32)
    y8 = q8.matmul(x)
    assert y8.dtype == np.float32
    assert np.allclose(y8, x @ w8.T + b, atol=1e-4)

    # INT4 group-wise (group_size=64).
    q4 = quantize_int4_groupwise(w, bias=b, group_size=64)
    assert q4.packed.dtype == np.uint8 and q4.packed.shape == (32, 64)
    assert q4.scales.dtype == np.float32 and q4.scales.shape == (32, 2)
    w4 = q4.dequantize()
    assert w4.dtype == np.float32
    assert np.allclose(w4[5], 0.0)
    # Max reconstruction error inside each 64-wide group <= half step + epsilon.
    err4_grouped = np.max(np.abs((w - w4).reshape(32, 2, 64)), axis=-1)
    assert np.all(err4_grouped <= q4.scales * 0.5 + 1e-6)
    y4 = q4.matmul(x)
    assert y4.dtype == np.float32
    assert np.allclose(y4, x @ w4.T + b, atol=1e-5)

    with pytest.raises(ValueError):
        quantize_int4_groupwise(np.zeros((4, 70), dtype=np.float32), group_size=64)


@pytest.mark.slow
def test_quantized_models_compression_equivalence_and_perplexity(
    model_dir: Path,
    tokenizer: BPETokenizer,
) -> None:
    """Verify INT8/INT4 weight footprints, KV-cache equivalence, generation, and PPL delta."""
    eval_ids = get_eval_token_ids(tokenizer)
    assert len(eval_ids) >= 250

    chat_q = tokenizer.apply_chat_template(
        [{"role": "user", "content": "What is the capital of France?"}],
        add_generation_prompt=True,
        tokenize=True,
    )
    assert isinstance(chat_q, list)

    # 1. FP32 baseline perplexity (then release FP32 weights before loading quantized models).
    fp32_model = Qwen2Model.from_pretrained(model_dir)
    fp32_mib = fp32_model.weights.nbytes / (1024 * 1024)
    fp32_ppl = compute_perplexity(fp32_model, eval_ids)
    del fp32_model

    # 2. INT8 model.
    int8_model = QuantizedQwen2Model.from_pretrained(model_dir, precision="int8")
    int8_mib = int8_model.weights.nbytes / (1024 * 1024)
    assert int8_mib < fp32_mib * 0.30

    # Verify cached vs uncached equivalence on INT8.
    uncached8 = int8_model.forward(chat_q)
    cache8 = int8_model.create_kv_cache(max_seq_len=len(chat_q))
    split = len(chat_q) // 2
    rows8 = [int8_model.forward(chat_q[:split], kv_cache=cache8)] + [
        int8_model.forward(chat_q[t : t + 1], kv_cache=cache8)
        for t in range(split, len(chat_q))
    ]
    cached8 = np.concatenate(rows8, axis=0)
    assert float(np.max(np.abs(cached8 - uncached8))) <= 5e-4
    assert np.array_equal(np.argmax(cached8, -1), np.argmax(uncached8, -1))

    int8_gen = greedy_generate(int8_model, chat_q, max_new_tokens=16)
    int8_text = tokenizer.decode(int8_gen, skip_special_tokens=True)
    assert "Paris" in int8_text
    int8_ppl = compute_perplexity(int8_model, eval_ids)
    int8_delta = int8_ppl - fp32_ppl
    del int8_model

    # 3. INT4 model (group_size=64).
    int4_model = QuantizedQwen2Model.from_pretrained(model_dir, precision="int4", group_size=64)
    int4_mib = int4_model.weights.nbytes / (1024 * 1024)
    assert int4_mib < int8_mib * 0.75

    int4_gen = greedy_generate(int4_model, chat_q, max_new_tokens=16)
    int4_text = tokenizer.decode(int4_gen, skip_special_tokens=True)
    assert "Paris" in int4_text
    int4_ppl = compute_perplexity(int4_model, eval_ids)
    int4_delta = int4_ppl - fp32_ppl
    del int4_model

    print(
        f"\n[quant] eval_tokens={len(eval_ids)} | "
        f"FP32: {fp32_mib:.2f} MiB, PPL={fp32_ppl:.3f} | "
        f"INT8: {int8_mib:.2f} MiB, PPL={int8_ppl:.3f} (delta={int8_delta:+.3f}) | "
        f"INT4: {int4_mib:.2f} MiB, PPL={int4_ppl:.3f} (delta={int4_delta:+.3f})"
    )
    assert abs(int8_delta) < 0.5
    assert abs(int4_delta) < 6.0
