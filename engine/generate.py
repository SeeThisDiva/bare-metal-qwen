"""Autoregressive decoding loops for Qwen2 inference (greedy and sampled, cached or uncached)."""

from __future__ import annotations

import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from engine.kv_cache import KVCache
from engine.sampling import SamplingConfig, sample_next_token

DEFAULT_EOS_TOKEN_IDS: tuple[int, ...] = (151645, 151643)


class CausalLMProtocol(Protocol):
    """Minimal model interface required by decoding loops."""

    def create_kv_cache(self, max_seq_len: int | None = None) -> KVCache: ...

    def forward(
        self,
        token_ids: Sequence[int] | np.ndarray,
        *,
        last_only: bool = False,
        kv_cache: KVCache | None = None,
    ) -> np.ndarray: ...


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """Generated token IDs alongside separate prefill/decode timings and KV usage."""

    token_ids: list[int]
    prefill_s: float
    decode_s: float
    kv_cache_bytes: int = 0


def generate(
    model: CausalLMProtocol,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    *,
    sampling: SamplingConfig | None = None,
    eos_token_ids: Iterable[int] = DEFAULT_EOS_TOKEN_IDS,
    use_cache: bool = True,
) -> list[int]:
    """Generate up to ``max_new_tokens`` IDs using ``SamplingConfig`` (greedy by default)."""
    return generate_timed(
        model=model,
        prompt_ids=prompt_ids,
        max_new_tokens=max_new_tokens,
        sampling=sampling,
        eos_token_ids=eos_token_ids,
        use_cache=use_cache,
    ).token_ids


def generate_timed(
    model: CausalLMProtocol,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    *,
    sampling: SamplingConfig | None = None,
    eos_token_ids: Iterable[int] = DEFAULT_EOS_TOKEN_IDS,
    use_cache: bool = True,
) -> GenerationResult:
    """Timed autoregressive generation returning ``GenerationResult``."""
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}.")
    seq = list(prompt_ids)
    if not seq:
        raise ValueError("prompt_ids must be non-empty.")

    if use_cache:
        delegate = getattr(model, "generate_timed", None)
        if callable(delegate):
            return delegate(
                prompt_ids,
                max_new_tokens,
                sampling=sampling,
                eos_token_ids=eos_token_ids,
            )

    cfg = sampling if sampling is not None else SamplingConfig(temperature=0.0)
    eos_set = set(eos_token_ids)
    generated: list[int] = []
    rng = np.random.default_rng(cfg.seed)
    track_seen = cfg.repetition_penalty != 1.0
    seen_ids: set[int] = set(seq) if track_seen else set()

    kv_cache = (
        model.create_kv_cache(max_seq_len=len(seq) + max_new_tokens)
        if use_cache
        else None
    )
    try:
        t0 = time.perf_counter()
        logits = model.forward(seq, last_only=True, kv_cache=kv_cache)
        t1 = time.perf_counter()
        next_id = sample_next_token(
            logits[-1], cfg, rng=rng, seen_token_ids=seen_ids if track_seen else ()
        )
        generated.append(next_id)
        if track_seen:
            seen_ids.add(next_id)
        if kv_cache is None:
            seq.append(next_id)

        t_dec0 = time.perf_counter()
        if next_id not in eos_set:
            for _ in range(max_new_tokens - 1):
                if kv_cache is not None:
                    logits = model.forward([next_id], last_only=True, kv_cache=kv_cache)
                else:
                    logits = model.forward(seq, last_only=True)
                next_id = sample_next_token(
                    logits[-1],
                    cfg,
                    rng=rng,
                    seen_token_ids=seen_ids if track_seen else (),
                )
                generated.append(next_id)
                if track_seen:
                    seen_ids.add(next_id)
                if kv_cache is None:
                    seq.append(next_id)
                if next_id in eos_set:
                    break
        t_dec1 = time.perf_counter()
        used_bytes = kv_cache.used_bytes if kv_cache is not None else 0
    finally:
        if kv_cache is not None:
            close_fn = getattr(kv_cache, "close", None)
            if callable(close_fn):
                close_fn()

    return GenerationResult(
        token_ids=generated,
        prefill_s=t1 - t0,
        decode_s=t_dec1 - t_dec0,
        kv_cache_bytes=used_bytes,
    )


def greedy_generate(
    model: CausalLMProtocol,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    eos_token_ids: Iterable[int] = DEFAULT_EOS_TOKEN_IDS,
    *,
    use_cache: bool = True,
) -> list[int]:
    """Autoregressively generate up to ``max_new_tokens`` IDs via greedy argmax."""
    return generate(
        model=model,
        prompt_ids=prompt_ids,
        max_new_tokens=max_new_tokens,
        sampling=SamplingConfig(temperature=0.0),
        eos_token_ids=eos_token_ids,
        use_cache=use_cache,
    )


def greedy_generate_timed(
    model: CausalLMProtocol,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    eos_token_ids: Iterable[int] = DEFAULT_EOS_TOKEN_IDS,
    *,
    use_cache: bool = True,
) -> GenerationResult:
    """Timed greedy decoding returning ``GenerationResult`` (prefill vs decode breakdown)."""
    return generate_timed(
        model=model,
        prompt_ids=prompt_ids,
        max_new_tokens=max_new_tokens,
        sampling=SamplingConfig(temperature=0.0),
        eos_token_ids=eos_token_ids,
        use_cache=use_cache,
    )
