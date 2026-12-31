"""Phase 5 verification tests: temperature, top-k, top-p, repetition penalty, seedable RNG."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from engine.download import ensure_model_downloaded
from engine.generate import generate, greedy_generate
from engine.model import Qwen2Model
from engine.sampling import SamplingConfig, apply_repetition_penalty, sample_next_token
from engine.tokenizer import BPETokenizer


def test_sampling_config_validation() -> None:
    """Reject invalid temperature, top_k, top_p, repetition_penalty, or seed values."""
    with pytest.raises(ValueError):
        SamplingConfig(temperature=-0.1)
    with pytest.raises(ValueError):
        SamplingConfig(temperature=float("nan"))
    with pytest.raises(ValueError):
        SamplingConfig(top_k=-1)
    with pytest.raises(ValueError):
        SamplingConfig(top_k=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SamplingConfig(top_p=0.0)
    with pytest.raises(ValueError):
        SamplingConfig(top_p=1.2)
    with pytest.raises(ValueError):
        SamplingConfig(repetition_penalty=0.0)
    with pytest.raises(ValueError):
        SamplingConfig(repetition_penalty=-1.0)
    with pytest.raises(ValueError):
        SamplingConfig(seed=True)  # type: ignore[arg-type]


def test_greedy_and_extreme_top_p_edge_cases() -> None:
    """Verify temperature=0.0, top_k=1, and tiny top_p always return exact argmax safely."""
    logits = np.array([-2.5, 0.5, 4.2, 1.1, -0.3], dtype=np.float32)

    assert sample_next_token(logits, SamplingConfig(temperature=0.0)) == 2
    assert sample_next_token(logits, SamplingConfig(temperature=1.2, top_k=1)) == 2
    assert (
        sample_next_token(
            logits,
            SamplingConfig(temperature=0.8, top_p=1e-12, seed=42),
        )
        == 2
    )

    with pytest.raises(ValueError):
        sample_next_token(np.array([], dtype=np.float32), SamplingConfig())
    with pytest.raises(ValueError):
        sample_next_token(np.zeros((2, 3), dtype=np.float32), SamplingConfig())


def test_top_k_distribution_and_support() -> None:
    """Verify top_k restricts support to top-k IDs and matches analytical softmax."""
    logits = np.array([0.0, 1.0, 2.0, 3.0, 0.5, -3.0], dtype=np.float32)
    temp = 0.7
    cfg = SamplingConfig(temperature=temp, top_k=3, top_p=1.0, seed=123)
    rng = np.random.default_rng(cfg.seed)

    draws = 6000
    counts = Counter(sample_next_token(logits, cfg, rng=rng) for _ in range(draws))
    assert set(counts.keys()).issubset({1, 2, 3})

    # Analytical probabilities for top-3 indices [1, 2, 3].
    sub = logits[[1, 2, 3]].astype(np.float64) / temp
    probs = np.exp(sub - np.max(sub))
    probs /= probs.sum()
    for tid, expected_p in zip((1, 2, 3), probs):
        emp_p = counts[tid] / draws
        assert abs(emp_p - float(expected_p)) < 0.025


def test_top_p_nucleus_filtering() -> None:
    """Verify top_p nucleus restricts sampling to the minimal prefix summing >= top_p."""
    # Exact probabilities at temp=1.0: [0.60, 0.25, 0.10, 0.05] -> nucleus for top_p=0.80 is {0, 1}.
    probs_target = np.array([0.60, 0.25, 0.10, 0.05], dtype=np.float64)
    logits = np.log(probs_target).astype(np.float32)

    cfg = SamplingConfig(temperature=1.0, top_k=0, top_p=0.80, seed=99)
    rng = np.random.default_rng(cfg.seed)

    draws = 5000
    counts = Counter(sample_next_token(logits, cfg, rng=rng) for _ in range(draws))
    assert set(counts.keys()) == {0, 1}
    # Expected conditional probs inside nucleus {0, 1}: 0.60 / 0.85 ≈ 0.706, 0.25 / 0.85 ≈ 0.294.
    assert abs(counts[0] / draws - (0.60 / 0.85)) < 0.025
    assert abs(counts[1] / draws - (0.25 / 0.85)) < 0.025


def test_repetition_penalty_behavior() -> None:
    """Verify positive logits divide by penalty and negative logits multiply by penalty."""
    logits = np.array([4.0, -2.0, 0.0, 3.0], dtype=np.float32)
    penalized = apply_repetition_penalty(logits, seen_token_ids=[0, 1, 0], penalty=2.0)

    assert np.isclose(penalized[0], 2.0)
    assert np.isclose(penalized[1], -4.0)
    assert np.isclose(penalized[2], 0.0)
    assert np.isclose(penalized[3], 3.0)
    # Original array untouched.
    assert np.isclose(logits[0], 4.0)
    # Token 3 now beats penalized token 0.
    assert sample_next_token(
        logits, SamplingConfig(temperature=0.0, repetition_penalty=2.0), seen_token_ids=[0]
    ) == 3


@pytest.mark.slow
def test_end_to_end_seed_reproducibility_on_qwen2() -> None:
    """Verify bit-for-bit seed reproducibility and greedy equivalence on Qwen2.5-0.5B-Instruct."""
    model_dir = ensure_model_downloaded()
    tok = BPETokenizer.from_pretrained(model_dir)
    model = Qwen2Model.from_pretrained(model_dir)

    prompt_ids = tok.apply_chat_template(
        [{"role": "user", "content": "Write a 1-sentence fun fact about ocean waves."}],
        add_generation_prompt=True,
        tokenize=True,
    )
    assert isinstance(prompt_ids, list)

    # 1. SamplingConfig(temperature=0.0) matches greedy_generate identically.
    g1 = greedy_generate(model, prompt_ids, max_new_tokens=16)
    g2 = generate(
        model,
        prompt_ids,
        max_new_tokens=16,
        sampling=SamplingConfig(temperature=0.0),
    )
    assert g1 == g2

    # 2. Same seed produces identical token IDs; different seed diverges.
    cfg_a = SamplingConfig(
        temperature=0.8, top_k=40, top_p=0.9, repetition_penalty=1.05, seed=1234
    )
    cfg_b = SamplingConfig(
        temperature=0.8, top_k=40, top_p=0.9, repetition_penalty=1.05, seed=5678
    )
    run1 = generate(model, prompt_ids, max_new_tokens=20, sampling=cfg_a)
    run2 = generate(model, prompt_ids, max_new_tokens=20, sampling=cfg_a)
    run3 = generate(model, prompt_ids, max_new_tokens=20, sampling=cfg_b)

    print(f"\n[sampling seed=1234]: {tok.decode(run1)!r}")
    print(f"[sampling seed=5678]: {tok.decode(run3)!r}")
    assert run1 == run2
    assert run1 != run3
