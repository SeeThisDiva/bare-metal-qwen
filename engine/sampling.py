"""Temperature, top-k, top-p (nucleus) sampling, repetition penalty, and seedable RNG."""

from __future__ import annotations

import math
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class SamplingConfig:
    """Sampling hyperparameters for autoregressive token selection.

    - ``temperature == 0.0`` (or ``top_k == 1``) selects greedy ``argmax``.
    - ``top_k > 0`` restricts sampling to the ``top_k`` highest-logit tokens.
    - ``top_p < 1.0`` restricts sampling to the smallest nucleus whose cumulative
      probability is at least ``top_p``.
    - ``repetition_penalty != 1.0`` rescales logits of previously seen token IDs.
    - ``seed`` initializes a reproducible NumPy PCG64 ``Generator``.
    """

    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    seed: int | None = None

    def __post_init__(self) -> None:
        if math.isnan(self.temperature) or self.temperature < 0.0:
            raise ValueError(
                f"temperature must be >= 0.0, got {self.temperature!r}."
            )
        if (
            not isinstance(self.top_k, int)
            or isinstance(self.top_k, bool)
            or self.top_k < 0
        ):
            raise ValueError(f"top_k must be a non-negative int, got {self.top_k!r}.")
        if math.isnan(self.top_p) or not (0.0 < self.top_p <= 1.0):
            raise ValueError(
                f"top_p must lie in (0.0, 1.0], got {self.top_p!r}."
            )
        if math.isnan(self.repetition_penalty) or self.repetition_penalty <= 0.0:
            raise ValueError(
                f"repetition_penalty must be > 0.0, got {self.repetition_penalty!r}."
            )
        if self.seed is not None and (
            not isinstance(self.seed, int) or isinstance(self.seed, bool)
        ):
            raise ValueError(f"seed must be an int or None, got {self.seed!r}.")


def apply_repetition_penalty(
    logits: np.ndarray,
    seen_token_ids: Sequence[int] | AbstractSet[int],
    penalty: float,
) -> np.ndarray:
    """Return a copy of 1-D ``logits`` with repetition penalty applied to seen tokens.

    Follows Keskar et al. (CTRL) / Hugging Face convention: positive logits are
    divided by ``penalty``, and negative/zero logits are multiplied by ``penalty``.
    """
    if math.isnan(penalty) or penalty <= 0.0:
        raise ValueError(f"repetition_penalty must be > 0.0, got {penalty!r}.")
    out = np.array(logits, dtype=np.float32, copy=True)
    if out.ndim != 1 or out.size == 0:
        raise ValueError(f"logits must be a non-empty 1-D array, got shape {out.shape}.")
    if penalty == 1.0 or not seen_token_ids:
        return out

    vocab_size = out.shape[0]
    pen_f32 = np.float32(penalty)
    seen_unique = {int(tid) for tid in seen_token_ids if 0 <= int(tid) < vocab_size}
    if not seen_unique:
        return out

    idx = np.fromiter(seen_unique, dtype=np.int64)
    vals = out[idx]
    out[idx] = np.where(vals > np.float32(0.0), vals / pen_f32, vals * pen_f32)
    return out


def _stable_softmax_f64(logits_f64: np.ndarray) -> np.ndarray:
    """Compute numerically stable softmax probabilities in float64."""
    shifted = logits_f64 - np.max(logits_f64)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals)


def sample_next_token(
    logits: np.ndarray,
    config: SamplingConfig,
    rng: np.random.Generator | None = None,
    seen_token_ids: Sequence[int] | AbstractSet[int] = (),
) -> int:
    """Sample a single token ID from 1-D ``logits`` according to ``SamplingConfig``."""
    arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"logits must be a non-empty 1-D array, got shape {arr.shape}.")
    if np.isnan(arr).any() or np.isposinf(arr).any() or not np.isfinite(arr).any():
        raise ValueError(
            "logits must not contain NaN or +inf, and must have at least one finite entry."
        )

    work = (
        apply_repetition_penalty(arr, seen_token_ids, config.repetition_penalty)
        if (config.repetition_penalty != 1.0 and seen_token_ids)
        else arr
    )

    if config.temperature == 0.0 or config.top_k == 1:
        return int(np.argmax(work))

    vocab_size = work.shape[0]
    scaled = work.astype(np.float64) / float(config.temperature)

    if 0 < config.top_k < vocab_size:
        cand_ids = np.argpartition(scaled, -config.top_k)[-config.top_k :]
        cand_logits = scaled[cand_ids]
    else:
        cand_ids = np.arange(vocab_size, dtype=np.int64)
        cand_logits = scaled

    if config.top_p < 1.0:
        order = np.argsort(cand_logits, kind="stable")[::-1]
        sorted_ids = cand_ids[order]
        sorted_logits = cand_logits[order]
        probs = _stable_softmax_f64(sorted_logits)
        cum_probs = np.cumsum(probs)
        # Keep index 0 plus every subsequent token whose preceding cumulative mass < top_p.
        keep = np.ones(probs.shape[0], dtype=bool)
        if probs.shape[0] > 1:
            keep[1:] = cum_probs[:-1] < config.top_p
        cand_ids = sorted_ids[keep]
        probs = probs[keep]
        probs = probs / np.sum(probs)
    else:
        probs = _stable_softmax_f64(cand_logits)

    gen = rng if rng is not None else np.random.default_rng(config.seed)
    cdf = np.cumsum(probs)
    cdf[-1] = 1.0
    u = float(gen.random())
    idx = int(np.searchsorted(cdf, u, side="right"))
    return int(cand_ids[min(idx, cand_ids.shape[0] - 1)])
