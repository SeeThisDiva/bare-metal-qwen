"""Pre-allocated FP32 KV cache for Grouped-Query Attention (7:1 GQA)."""

from __future__ import annotations

import numpy as np

from engine.config import ModelConfig


class KVCache:
    """Contiguous pre-allocated FP32 key/value cache across all transformer layers.

    Stores un-repeated KV heads (``num_kv_heads=2`` instead of ``num_attention_heads=14``),
    giving a 7x memory reduction (24 KiB per token across 24 layers for Qwen2.5-0.5B).
    """

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
    ) -> None:
        for name, val in (
            ("num_layers", num_layers),
            ("num_kv_heads", num_kv_heads),
            ("max_seq_len", max_seq_len),
            ("head_dim", head_dim),
        ):
            if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
                raise ValueError(f"{name} must be a positive integer, got {val!r}.")

        self._num_layers = num_layers
        self._num_kv_heads = num_kv_heads
        self._max_seq_len = max_seq_len
        self._head_dim = head_dim
        self._seq_len = 0

        shape = (num_layers, num_kv_heads, max_seq_len, head_dim)
        self._k = np.empty(shape, dtype=np.float32)
        self._v = np.empty(shape, dtype=np.float32)

    @classmethod
    def from_config(
        cls,
        cfg: ModelConfig,
        max_seq_len: int | None = None,
    ) -> KVCache:
        """Allocate a ``KVCache`` sized from ``ModelConfig``."""
        if max_seq_len is None:
            resolved_max = min(cfg.max_position_embeddings, 2048)
        else:
            if (
                not isinstance(max_seq_len, int)
                or isinstance(max_seq_len, bool)
                or max_seq_len < 1
                or max_seq_len > cfg.max_position_embeddings
            ):
                raise ValueError(
                    f"max_seq_len must lie in [1, {cfg.max_position_embeddings}], "
                    f"got {max_seq_len!r}."
                )
            resolved_max = max_seq_len

        return cls(
            num_layers=cfg.num_hidden_layers,
            num_kv_heads=cfg.num_key_value_heads,
            max_seq_len=resolved_max,
            head_dim=cfg.head_dim,
        )

    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def num_kv_heads(self) -> int:
        return self._num_kv_heads

    @property
    def max_seq_len(self) -> int:
        return self._max_seq_len

    @property
    def head_dim(self) -> int:
        return self._head_dim

    @property
    def seq_len(self) -> int:
        """Number of cached token positions currently populated."""
        return self._seq_len

    @property
    def bytes_per_token(self) -> int:
        """Active FP32 KV bytes consumed per cached token across all layers."""
        return 2 * self._num_layers * self._num_kv_heads * self._head_dim * 4

    @property
    def nbytes(self) -> int:
        """Total pre-allocated buffer capacity in bytes."""
        return self._k.nbytes + self._v.nbytes

    @property
    def used_bytes(self) -> int:
        """Bytes currently occupied by ``seq_len`` cached positions."""
        return self._seq_len * self.bytes_per_token

    def validate_write(self, start_pos: int, num_new: int) -> None:
        """Verify an upcoming cache write matches ``seq_len`` and fits capacity."""
        if not isinstance(start_pos, int) or isinstance(start_pos, bool):
            raise ValueError(f"start_pos must be an int, got {start_pos!r}.")
        if not isinstance(num_new, int) or isinstance(num_new, bool) or num_new < 1:
            raise ValueError(f"num_new must be >= 1, got {num_new!r}.")
        if start_pos != self._seq_len:
            raise ValueError(
                f"Expected start_pos == cache.seq_len ({self._seq_len}), got {start_pos}."
            )
        if start_pos + num_new > self._max_seq_len:
            raise ValueError(
                f"KVCache overflow: start_pos ({start_pos}) + num_new ({num_new}) "
                f"exceeds max_seq_len ({self._max_seq_len})."
            )

    def update(
        self,
        layer_idx: int,
        k_new: np.ndarray,
        v_new: np.ndarray,
        start_pos: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Write ``k_new``/``v_new`` at ``[start_pos, start_pos + num_new)`` and return ``0..end_pos`` views."""
        if not isinstance(layer_idx, int) or isinstance(layer_idx, bool):
            raise ValueError(f"layer_idx must be an int, got {layer_idx!r}.")
        if not (0 <= layer_idx < self._num_layers):
            raise ValueError(
                f"layer_idx {layer_idx} out of range [0, {self._num_layers})."
            )
        if k_new.ndim != 3 or v_new.ndim != 3:
            raise ValueError(
                f"k_new and v_new must be 3-D, got {k_new.shape} and {v_new.shape}."
            )
        num_new = k_new.shape[1]
        expected_shape = (self._num_kv_heads, num_new, self._head_dim)
        if k_new.shape != expected_shape or v_new.shape != expected_shape or num_new < 1:
            raise ValueError(
                f"Expected k_new/v_new shape {expected_shape} with num_new >= 1, "
                f"got {k_new.shape} and {v_new.shape}."
            )
        if not isinstance(start_pos, int) or isinstance(start_pos, bool) or start_pos < 0:
            raise ValueError(f"start_pos must be a non-negative int, got {start_pos!r}.")
        end_pos = start_pos + num_new
        if end_pos > self._max_seq_len:
            raise ValueError(
                f"KVCache overflow on layer {layer_idx}: end_pos ({end_pos}) "
                f"exceeds max_seq_len ({self._max_seq_len})."
            )

        self._k[layer_idx, :, start_pos:end_pos, :] = k_new
        self._v[layer_idx, :, start_pos:end_pos, :] = v_new
        return (
            self._k[layer_idx, :, :end_pos, :],
            self._v[layer_idx, :, :end_pos, :],
        )

    def advance(self, num_new: int) -> None:
        """Advance populated ``seq_len`` after all layers have been updated."""
        if not isinstance(num_new, int) or isinstance(num_new, bool) or num_new < 0:
            raise ValueError(f"num_new must be non-negative int, got {num_new!r}.")
        if self._seq_len + num_new > self._max_seq_len:
            raise ValueError(
                f"Cannot advance seq_len ({self._seq_len}) by {num_new} beyond "
                f"max_seq_len ({self._max_seq_len})."
            )
        self._seq_len += num_new

    def reset(self) -> None:
        """Reset populated sequence length to zero without reallocating buffers."""
        self._seq_len = 0

    def truncate(self, new_len: int) -> None:
        """Roll back populated sequence length to ``new_len``."""
        if (
            not isinstance(new_len, int)
            or isinstance(new_len, bool)
            or not (0 <= new_len <= self._seq_len)
        ):
            raise ValueError(
                f"new_len must lie in [0, {self._seq_len}], got {new_len!r}."
            )
        self._seq_len = new_len

    def layer_view(self, layer_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Return active ``(k, v)`` views of shape ``[num_kv_heads, seq_len, head_dim]``."""
        if not isinstance(layer_idx, int) or isinstance(layer_idx, bool):
            raise ValueError(f"layer_idx must be an int, got {layer_idx!r}.")
        if not (0 <= layer_idx < self._num_layers):
            raise ValueError(
                f"layer_idx {layer_idx} out of range [0, {self._num_layers})."
            )
        return (
            self._k[layer_idx, :, : self._seq_len, :],
            self._v[layer_idx, :, : self._seq_len, :],
        )
