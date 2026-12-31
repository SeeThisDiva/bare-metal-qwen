"""Phase 4 verification tests: 7:1 GQA KV cache invariants, equivalence, and speedup."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import AutoModelForCausalLM

from engine.download import ensure_model_downloaded
from engine.generate import greedy_generate, greedy_generate_timed
from engine.kv_cache import KVCache
from engine.model import Qwen2Model
from engine.tokenizer import BPETokenizer

pytestmark = pytest.mark.slow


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


def test_kv_cache_unit_invariants_and_errors(our_model: Qwen2Model) -> None:
    """Verify 7:1 GQA KV cache sizing, updates, truncate/reset, and error handling."""
    cfg = our_model.cfg
    cache = KVCache.from_config(cfg, max_seq_len=128)

    # 24 layers * 2 KV heads * 64 head_dim * 2 (K+V) * 4 bytes (FP32) = 24,576 B/token.
    assert cache.bytes_per_token == 24_576
    assert cache.nbytes == 128 * 24_576
    assert cache.seq_len == 0
    assert cache.used_bytes == 0

    k_in = np.ones((cfg.num_key_value_heads, 4, cfg.head_dim), dtype=np.float32)
    v_in = np.full((cfg.num_key_value_heads, 4, cfg.head_dim), 2.0, dtype=np.float32)
    cache.validate_write(start_pos=0, num_new=4)
    k_view, v_view = cache.update(0, k_in, v_in, start_pos=0)
    assert k_view.shape == (cfg.num_key_value_heads, 4, cfg.head_dim)
    assert v_view.shape == (cfg.num_key_value_heads, 4, cfg.head_dim)
    cache.advance(4)
    assert cache.seq_len == 4
    assert cache.used_bytes == 4 * 24_576

    kv_l0_k, kv_l0_v = cache.layer_view(0)
    assert np.array_equal(kv_l0_k, k_in)
    assert np.array_equal(kv_l0_v, v_in)

    cache.truncate(2)
    assert cache.seq_len == 2
    assert cache.used_bytes == 2 * 24_576

    with pytest.raises(ValueError):
        cache.truncate(3)
    with pytest.raises(ValueError):
        cache.truncate(-1)

    cache.reset()
    assert cache.seq_len == 0
    assert cache.used_bytes == 0

    # Overflow must fail upfront without mutating cache.seq_len.
    small_cache = our_model.create_kv_cache(max_seq_len=4)
    _ = our_model.forward([1, 2, 3], last_only=True, kv_cache=small_cache)
    assert small_cache.seq_len == 3
    with pytest.raises(ValueError):
        our_model.forward([4, 5], last_only=True, kv_cache=small_cache)
    assert small_cache.seq_len == 3

    # Dimension mismatch must raise ValueError.
    wrong_cache = KVCache(
        num_layers=cfg.num_hidden_layers - 1,
        num_kv_heads=cfg.num_key_value_heads,
        max_seq_len=16,
        head_dim=cfg.head_dim,
    )
    with pytest.raises(ValueError):
        our_model.forward([1, 2], last_only=True, kv_cache=wrong_cache)


def test_cached_vs_uncached_step_by_step_and_chunked_prefill_logits(
    our_model: Qwen2Model,
    tokenizer: BPETokenizer,
) -> None:
    """Prove numerical equivalence between cached (1-by-1, split, chunked) and uncached forward."""
    chat_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": "What is the capital of France?"}],
        add_generation_prompt=True,
        tokenize=True,
    )
    assert isinstance(chat_ids, list)

    prompts: list[tuple[str, list[int]]] = [
        ("short", tokenizer.encode("Hello")),
        ("chatml", chat_ids),
        ("multilingual_emoji", tokenizer.encode("你好世界！Bonjour! 🚀")),
    ]

    for label, ids in prompts:
        T = len(ids)
        uncached = our_model.forward(ids)
        assert uncached.dtype == np.float32

        # 1. Token-by-token cached forward pass across all T steps.
        cache_step = our_model.create_kv_cache(max_seq_len=T)
        step_rows = [
            our_model.forward(ids[t : t + 1], kv_cache=cache_step) for t in range(T)
        ]
        cached_step = np.concatenate(step_rows, axis=0)
        assert cached_step.dtype == np.float32
        assert cached_step.shape == uncached.shape
        diff_step = float(np.max(np.abs(cached_step - uncached)))
        print(f"\n[kv equivalence] {label} token-by-token (T={T}): max_abs_diff={diff_step:.6e}")
        assert diff_step <= 5e-4
        assert np.array_equal(
            np.argmax(cached_step, axis=-1), np.argmax(uncached, axis=-1)
        )

        # 2. Prefill + decode split.
        split = max(1, T // 2)
        cache_split = our_model.create_kv_cache(max_seq_len=T)
        prefill_logits = our_model.forward(ids[:split], kv_cache=cache_split)
        uncached_prefix = our_model.forward(ids[:split])
        assert float(np.max(np.abs(prefill_logits - uncached_prefix))) == 0.0

        split_rows = [prefill_logits]
        for t in range(split, T):
            split_rows.append(our_model.forward(ids[t : t + 1], kv_cache=cache_split))
        cached_split = np.concatenate(split_rows, axis=0)
        diff_split = float(np.max(np.abs(cached_split - uncached)))
        print(f"[kv equivalence] {label} prefill+decode (T={T}, split={split}): max_abs_diff={diff_split:.6e}")
        assert diff_split <= 5e-4
        assert np.array_equal(
            np.argmax(cached_split, axis=-1), np.argmax(uncached, axis=-1)
        )

        # 3. Multi-chunk prefill (e.g., 5 + 6 + rest) on longer prompts.
        if T >= 12:
            cache_chunk = our_model.create_kv_cache(max_seq_len=T)
            c1 = our_model.forward(ids[:5], kv_cache=cache_chunk)
            c2 = our_model.forward(ids[5:11], kv_cache=cache_chunk)
            c3 = our_model.forward(ids[11:], kv_cache=cache_chunk)
            cached_chunked = np.concatenate([c1, c2, c3], axis=0)
            diff_chunk = float(np.max(np.abs(cached_chunked - uncached)))
            print(f"[kv equivalence] {label} chunked prefill (T={T}): max_abs_diff={diff_chunk:.6e}")
            assert diff_chunk <= 5e-4
            assert np.array_equal(
                np.argmax(cached_chunked, axis=-1), np.argmax(uncached, axis=-1)
            )


def test_cached_vs_uncached_greedy_equivalence_and_speedup(
    our_model: Qwen2Model,
    tokenizer: BPETokenizer,
) -> None:
    """Verify cached greedy generation matches uncached IDs identically and speeds up decode."""
    chat_q = tokenizer.apply_chat_template(
        [{"role": "user", "content": "What is the capital of France?"}],
        add_generation_prompt=True,
        tokenize=True,
    )
    assert isinstance(chat_q, list)
    raw_ids = tokenizer.encode("The three primary colors are")

    cases: list[tuple[str, list[int], int]] = [
        ("chat_france", chat_q, 16),
        ("raw_colors", raw_ids, 10),
    ]

    for label, prompt_ids, max_new in cases:
        uncached = greedy_generate_timed(
            our_model, prompt_ids, max_new_tokens=max_new, use_cache=False
        )
        cached = greedy_generate_timed(
            our_model, prompt_ids, max_new_tokens=max_new, use_cache=True
        )
        assert cached.token_ids == uncached.token_ids, (
            f"Cached vs uncached greedy mismatch on '{label}':\n"
            f"cached  ={cached.token_ids}\nuncached={uncached.token_ids}"
        )
        assert cached.kv_cache_bytes == (len(prompt_ids) + len(cached.token_ids) - 1) * 24_576
        assert uncached.kv_cache_bytes == 0

        speedup = uncached.decode_s / cached.decode_s
        print(
            f"\n[kv speedup] {label} (prompt={len(prompt_ids)}, gen={len(cached.token_ids)}): "
            f"uncached_decode={uncached.decode_s:.3f}s, cached_decode={cached.decode_s:.3f}s, "
            f"speedup={speedup:.2f}x"
        )
        min_speedup = 3.0 if len(prompt_ids) >= 30 else 1.5
        assert speedup > min_speedup


def test_cached_matches_hf_logits_and_greedy_generate(
    our_model: Qwen2Model,
    hf_model: AutoModelForCausalLM,
    tokenizer: BPETokenizer,
) -> None:
    """Verify cached prefill+decode logits and 32-token greedy outputs match HF reference."""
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

    # 1. Logits check (prefill half + step-by-step decode half) vs HF on ChatML prompt.
    split = len(chat_q) // 2
    cache = our_model.create_kv_cache(max_seq_len=len(chat_q))
    rows = [our_model.forward(chat_q[:split], kv_cache=cache)]
    for t in range(split, len(chat_q)):
        rows.append(our_model.forward(chat_q[t : t + 1], kv_cache=cache))
    ours_logits = np.concatenate(rows, axis=0)

    input_tensor = torch.tensor([chat_q], dtype=torch.long)
    attn_mask = torch.ones_like(input_tensor)
    with torch.inference_mode():
        ref_logits = (
            hf_model(input_ids=input_tensor, attention_mask=attn_mask)
            .logits[0]
            .float()
            .numpy()
        )
    max_abs_diff = float(np.max(np.abs(ours_logits - ref_logits)))
    print(f"\n[kv vs HF logits] chat_france (T={len(chat_q)}): max_abs_diff={max_abs_diff:.6e}")
    assert max_abs_diff <= 1e-3
    assert np.array_equal(
        np.argmax(ours_logits, axis=-1), np.argmax(ref_logits, axis=-1)
    )

    # 2. Exact 32-token greedy match vs HF across all 3 prompts.
    max_new_tokens = 32
    for label, prompt_ids in (
        ("chat_france", chat_q),
        ("chat_haiku", chat_haiku),
        ("raw_colors", raw_ids),
    ):
        ours_gen = greedy_generate(
            our_model,
            prompt_ids,
            max_new_tokens=max_new_tokens,
            eos_token_ids=(151645, 151643),
            use_cache=True,
        )

        inp = torch.tensor([prompt_ids], dtype=torch.long)
        mask = torch.ones_like(inp)
        with torch.inference_mode():
            hf_out = hf_model.generate(
                input_ids=inp,
                attention_mask=mask,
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
        print(f"[kv vs HF greedy] {label} ({len(ours_gen)} tokens): {tokenizer.decode(ours_gen)!r}")
        assert ours_gen == ref_gen
