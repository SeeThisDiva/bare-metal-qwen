"""Phase 3 verification tests: naive FP32 forward pass, greedy decode, and HF logit parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import AutoModelForCausalLM

from engine.download import ensure_model_downloaded
from engine.generate import greedy_generate
from engine.model import Qwen2Model, apply_rope, rms_norm, rope_cos_sin
from engine.tokenizer import BPETokenizer


@pytest.fixture(scope="module")
def model_dir() -> Path:
    return ensure_model_downloaded()


@pytest.fixture(scope="module")
def tokenizer(model_dir: Path) -> BPETokenizer:
    return BPETokenizer.from_pretrained(model_dir)


@pytest.fixture(scope="module")
def our_model(model_dir: Path) -> Qwen2Model:
    return Qwen2Model.from_pretrained(model_dir)


@pytest.fixture(scope="module")
def hf_model(model_dir: Path) -> AutoModelForCausalLM:
    try:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            dtype=torch.float32,
            attn_implementation="eager",
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            torch_dtype=torch.float32,
            attn_implementation="eager",
        )
    model.eval()
    return model


def test_rms_norm_matches_fp64_reference() -> None:
    """Verify rms_norm stays FP32 and matches an explicit float64 formula."""
    rng = np.random.default_rng(42)
    x = rng.standard_normal((5, 896)).astype(np.float32)
    w = rng.uniform(0.5, 1.5, size=(896,)).astype(np.float32)
    eps = 1e-6

    ours = rms_norm(x, w, eps)
    assert ours.dtype == np.float32
    assert ours.shape == x.shape

    x64 = x.astype(np.float64)
    w64 = w.astype(np.float64)
    expected = (x64 / np.sqrt(np.mean(x64**2, axis=-1, keepdims=True) + eps)) * w64
    assert np.allclose(ours, expected.astype(np.float32), atol=1e-6, rtol=1e-6)


def test_rope_properties() -> None:
    """Verify RoPE identity at position 0, norm preservation, and relative-position dot products."""
    rng = np.random.default_rng(7)
    head_dim = 64
    theta = 1_000_000.0
    num_heads = 4
    seq_len = 16

    positions = np.arange(seq_len, dtype=np.int64)
    cos, sin = rope_cos_sin(positions, head_dim, theta)
    assert cos.dtype == np.float32 and sin.dtype == np.float32
    assert cos.shape == (seq_len, head_dim)
    assert sin.shape == (seq_len, head_dim)

    # Position 0 must act as exact identity (cos=1, sin=0).
    assert np.allclose(cos[0], 1.0, atol=1e-7)
    assert np.allclose(sin[0], 0.0, atol=1e-7)

    x = rng.standard_normal((num_heads, seq_len, head_dim)).astype(np.float32)
    x_rot = apply_rope(x, cos, sin)
    assert x_rot.dtype == np.float32
    assert x_rot.shape == x.shape

    # Per-2D-pair norm preservation across split-half pairs (i, i + head_dim // 2).
    half = head_dim // 2
    norm_before = x[..., :half] ** 2 + x[..., half:] ** 2
    norm_after = x_rot[..., :half] ** 2 + x_rot[..., half:] ** 2
    assert np.allclose(norm_before, norm_after, atol=1e-5)

    # Relative-position property: <RoPE(q, m), RoPE(k, n)> depends only on (m - n).
    q_vec = rng.standard_normal((1, 1, head_dim)).astype(np.float32)
    k_vec = rng.standard_normal((1, 1, head_dim)).astype(np.float32)
    q_m1 = apply_rope(q_vec, cos[3:4], sin[3:4])[0, 0]
    k_n1 = apply_rope(k_vec, cos[1:2], sin[1:2])[0, 0]
    q_m2 = apply_rope(q_vec, cos[11:12], sin[11:12])[0, 0]
    k_n2 = apply_rope(k_vec, cos[9:10], sin[9:10])[0, 0]
    assert np.isclose(float(np.dot(q_m1, k_n1)), float(np.dot(q_m2, k_n2)), atol=1e-5)


@pytest.mark.slow
def test_causal_masking_and_input_validation(
    our_model: Qwen2Model,
    tokenizer: BPETokenizer,
) -> None:
    """Verify future tokens cannot affect earlier logits and invalid inputs raise ValueError."""
    ids = tokenizer.encode("The quick brown fox jumps over the lazy dog.")
    assert len(ids) >= 7

    logits_prefix = our_model.forward(ids[:5])
    logits_full = our_model.forward(ids)
    max_diff = float(np.max(np.abs(logits_prefix - logits_full[:5])))
    assert max_diff <= 1e-4, f"Causal mask violation: earlier logits shifted by {max_diff}"

    with pytest.raises(ValueError):
        our_model.forward([])
    with pytest.raises(ValueError):
        our_model.forward([-1])
    with pytest.raises(ValueError):
        our_model.forward([our_model.cfg.vocab_size])
    with pytest.raises(ValueError):
        greedy_generate(our_model, ids, max_new_tokens=0)
    with pytest.raises(ValueError):
        greedy_generate(our_model, [], max_new_tokens=4)


@pytest.mark.slow
def test_logits_match_hf_reference_within_1e3(
    our_model: Qwen2Model,
    hf_model: AutoModelForCausalLM,
    tokenizer: BPETokenizer,
) -> None:
    """Verify FP32 logits match Hugging Face Qwen2ForCausalLM within <= 1e-3 at every position."""
    long_paragraph = (
        "In a grouped-query attention transformer, multiple query heads share a single "
        "key and value head to reduce KV-cache memory bandwidth during autoregressive decoding. "
        "For Qwen2.5-0.5B-Instruct, 14 query heads map to 2 key-value heads with head dimension 64, "
        "giving a 7:1 grouping ratio across 24 layers. Rotary position embeddings rotate pairs of "
        "coordinates in the query and key projections before computing scaled dot-product attention. "
        "Meanwhile, the SwiGLU feed-forward network applies SiLU to the gate projection and multiplies "
        "elementwise with the up projection prior to projecting back to hidden dimension 896.\n\n"
        "def rms_norm(x, weight, eps=1e-6):\n"
        "    variance = (x ** 2).mean(axis=-1, keepdims=True)\n"
        "    return (x / np.sqrt(variance + eps)) * weight\n\n"
        "Testing numerical accuracy across roughly two hundred tokens ensures that rotary "
        "frequencies, attention scaling, causal masking, RMSNorm epsilon handling, and residual "
        "accumulations do not drift noticeably across all twenty-four layers of the network."
    )
    long_ids = tokenizer.encode(long_paragraph)
    assert 180 <= len(long_ids) <= 260, f"Unexpected long prompt length: {len(long_ids)}"

    chat_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": "What is the capital of France?"}],
        add_generation_prompt=True,
        tokenize=True,
    )
    assert isinstance(chat_ids, list)

    prompts: list[tuple[str, list[int]]] = [
        ("short", tokenizer.encode("Hello")),
        ("chatml", chat_ids),
        ("long_200tok", long_ids),
        ("multilingual_emoji", tokenizer.encode("你好世界！Bonjour le monde! مرحبا بالعالم! 🚀")),
    ]

    for label, ids in prompts:
        ours_logits = our_model.forward(ids)
        assert ours_logits.dtype == np.float32

        input_tensor = torch.tensor([ids], dtype=torch.long)
        attn_mask = torch.ones_like(input_tensor)
        with torch.inference_mode():
            ref_logits = (
                hf_model(input_ids=input_tensor, attention_mask=attn_mask)
                .logits[0]
                .float()
                .numpy()
            )

        assert ours_logits.shape == ref_logits.shape == (len(ids), our_model.cfg.vocab_size)
        max_abs_diff = float(np.max(np.abs(ours_logits - ref_logits)))
        print(f"\n[logit parity] {label} (T={len(ids)}): max_abs_diff={max_abs_diff:.6e}")
        assert max_abs_diff <= 1e-3, (
            f"Logit diff exceeded 1e-3 on '{label}': max_abs_diff={max_abs_diff:.6e}"
        )
        assert np.array_equal(
            np.argmax(ours_logits, axis=-1),
            np.argmax(ref_logits, axis=-1),
        ), f"Argmax mismatch on '{label}'"


@pytest.mark.slow
def test_greedy_generate_exact_match_vs_hf(
    our_model: Qwen2Model,
    hf_model: AutoModelForCausalLM,
    tokenizer: BPETokenizer,
) -> None:
    """Verify greedy decoding produces identical token IDs to HF generate() on 3 prompts."""
    chat_q = tokenizer.apply_chat_template(
        [{"role": "user", "content": "What is the capital of France?"}],
        add_generation_prompt=True,
        tokenize=True,
    )
    chat_haiku = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Write a haiku about GPUs."}],
        add_generation_prompt=True,
        tokenize=True,
    )
    raw_ids = tokenizer.encode("The three primary colors are")
    assert isinstance(chat_q, list) and isinstance(chat_haiku, list)

    cases: list[tuple[str, list[int]]] = [
        ("chat_france", chat_q),
        ("chat_haiku", chat_haiku),
        ("raw_colors", raw_ids),
    ]

    max_new_tokens = 32
    for label, prompt_ids in cases:
        ours_gen = greedy_generate(
            our_model,
            prompt_ids,
            max_new_tokens=max_new_tokens,
            eos_token_ids=(151645, 151643),
        )

        input_tensor = torch.tensor([prompt_ids], dtype=torch.long)
        attn_mask = torch.ones_like(input_tensor)
        with torch.inference_mode():
            hf_out = hf_model.generate(
                input_ids=input_tensor,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.0,
                temperature=None,
                top_p=None,
                top_k=None,
                eos_token_id=[151645, 151643],
                pad_token_id=151643,
            )
        ref_gen = hf_out[0, len(prompt_ids) :].tolist()

        ours_text = tokenizer.decode(ours_gen)
        ref_text = tokenizer.decode(ref_gen)
        print(f"\n[greedy] {label} ({len(ours_gen)} tokens): {ours_text!r}")
        assert ours_gen == ref_gen, (
            f"Greedy decode mismatch on '{label}':\nours={ours_gen}\nref ={ref_gen}\n"
            f"ours_text={ours_text!r}\nref_text={ref_text!r}"
        )
