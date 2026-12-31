"""From-scratch FP32 Qwen2 transformer forward pass (pure NumPy, uncached or 7:1 GQA KV cache).

Implements the exact Qwen2.5-0.5B-Instruct causal decoder architecture:
- Tied token embedding / LM head (`vocab_size=151936`, `hidden_size=896`)
- Pre-norm RMSNorm (`rms_norm_eps=1e-6`)
- Grouped-Query Attention (14 query heads, 2 KV heads, 7:1 GQA, `head_dim=64`, Q/K/V biases)
- Rotary Position Embeddings (`rope_theta=1,000,000.0`, split-half convention)
- SwiGLU MLP (`intermediate_size=4864`, no biases)

All computations stay strictly in IEEE-754 ``float32`` to prevent accidental
``float64`` promotion and preserve numerical parity with PyTorch FP32 reference.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from engine.config import ModelConfig
from engine.kv_cache import KVCache
from engine.safetensors import SafetensorsFile


@dataclass(slots=True)
class LayerWeights:
    """FP32 weight tensors for a single Qwen2 transformer decoder block."""

    input_norm: np.ndarray
    q_w: np.ndarray
    q_b: np.ndarray
    k_w: np.ndarray
    k_b: np.ndarray
    v_w: np.ndarray
    v_b: np.ndarray
    o_w: np.ndarray
    post_norm: np.ndarray
    gate_w: np.ndarray
    up_w: np.ndarray
    down_w: np.ndarray

    @property
    def nbytes(self) -> int:
        """Total bytes occupied by all arrays in this layer."""
        return (
            self.input_norm.nbytes
            + self.q_w.nbytes
            + self.q_b.nbytes
            + self.k_w.nbytes
            + self.k_b.nbytes
            + self.v_w.nbytes
            + self.v_b.nbytes
            + self.o_w.nbytes
            + self.post_norm.nbytes
            + self.gate_w.nbytes
            + self.up_w.nbytes
            + self.down_w.nbytes
        )


@dataclass(slots=True)
class Qwen2Weights:
    """All FP32 weights for a Qwen2 causal language model."""

    embed: np.ndarray
    layers: list[LayerWeights]
    final_norm: np.ndarray

    @property
    def nbytes(self) -> int:
        """Total memory footprint in bytes across embeddings, layers, and final norm."""
        return (
            self.embed.nbytes
            + sum(layer.nbytes for layer in self.layers)
            + self.final_norm.nbytes
        )


def _load_checked(
    sf: SafetensorsFile,
    name: str,
    expected_shape: tuple[int, ...],
) -> np.ndarray:
    """Load tensor ``name`` as an owned FP32 array and verify its exact shape."""
    arr = sf.get_tensor(name, dtype=np.float32, copy=True)
    if arr.shape != expected_shape:
        raise ValueError(
            f"Tensor '{name}' has shape {arr.shape}, expected {expected_shape}."
        )
    return arr


def load_qwen2_weights(
    model_dir: str | Path,
    cfg: ModelConfig | None = None,
) -> tuple[Qwen2Weights, ModelConfig]:
    """Load all Qwen2 weights into FP32 RAM using the from-scratch safetensors parser."""
    root = Path(model_dir)
    if cfg is None:
        cfg = ModelConfig.from_json_file(root / "config.json")

    sf_path = root / "model.safetensors"
    with SafetensorsFile(sf_path) as sf:
        embed = _load_checked(
            sf, "model.embed_tokens.weight", (cfg.vocab_size, cfg.hidden_size)
        )
        layers: list[LayerWeights] = []
        for idx in range(cfg.num_hidden_layers):
            prefix = f"model.layers.{idx}"
            layers.append(
                LayerWeights(
                    input_norm=_load_checked(
                        sf, f"{prefix}.input_layernorm.weight", (cfg.hidden_size,)
                    ),
                    q_w=_load_checked(
                        sf,
                        f"{prefix}.self_attn.q_proj.weight",
                        (cfg.q_dim, cfg.hidden_size),
                    ),
                    q_b=_load_checked(
                        sf, f"{prefix}.self_attn.q_proj.bias", (cfg.q_dim,)
                    ),
                    k_w=_load_checked(
                        sf,
                        f"{prefix}.self_attn.k_proj.weight",
                        (cfg.kv_dim, cfg.hidden_size),
                    ),
                    k_b=_load_checked(
                        sf, f"{prefix}.self_attn.k_proj.bias", (cfg.kv_dim,)
                    ),
                    v_w=_load_checked(
                        sf,
                        f"{prefix}.self_attn.v_proj.weight",
                        (cfg.kv_dim, cfg.hidden_size),
                    ),
                    v_b=_load_checked(
                        sf, f"{prefix}.self_attn.v_proj.bias", (cfg.kv_dim,)
                    ),
                    o_w=_load_checked(
                        sf,
                        f"{prefix}.self_attn.o_proj.weight",
                        (cfg.hidden_size, cfg.q_dim),
                    ),
                    post_norm=_load_checked(
                        sf,
                        f"{prefix}.post_attention_layernorm.weight",
                        (cfg.hidden_size,),
                    ),
                    gate_w=_load_checked(
                        sf,
                        f"{prefix}.mlp.gate_proj.weight",
                        (cfg.intermediate_size, cfg.hidden_size),
                    ),
                    up_w=_load_checked(
                        sf,
                        f"{prefix}.mlp.up_proj.weight",
                        (cfg.intermediate_size, cfg.hidden_size),
                    ),
                    down_w=_load_checked(
                        sf,
                        f"{prefix}.mlp.down_proj.weight",
                        (cfg.hidden_size, cfg.intermediate_size),
                    ),
                )
            )
        final_norm = _load_checked(sf, "model.norm.weight", (cfg.hidden_size,))

    return Qwen2Weights(embed=embed, layers=layers, final_norm=final_norm), cfg


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    """Apply Root Mean Square Layer Normalization along the last axis in FP32.

    Computes ``(x / sqrt(mean(x^2) + eps)) * weight`` with no mean centering or bias.
    """
    x_f32 = np.asarray(x, dtype=np.float32)
    w_f32 = np.asarray(weight, dtype=np.float32)
    eps_f32 = np.float32(eps)
    variance = np.mean(x_f32 * x_f32, axis=-1, keepdims=True)
    inv_rms = np.float32(1.0) / np.sqrt(variance + eps_f32)
    return (x_f32 * inv_rms) * w_f32


def rope_cos_sin(
    positions: np.ndarray,
    head_dim: int,
    theta: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute RoPE cosine and sine tables of shape ``[seq_len, head_dim]`` in FP32.

    Uses Hugging Face's split-half frequency layout:
    ``inv_freq[k] = theta ** (-2k / head_dim)`` for ``k in 0..head_dim/2 - 1``,
    concatenated as ``[freqs, freqs]`` across the last dimension.
    """
    pos_f32 = np.asarray(positions, dtype=np.float32)
    exponents = np.arange(0, head_dim, 2, dtype=np.int64).astype(np.float32) / np.float32(
        head_dim
    )
    inv_freq = np.float32(1.0) / (np.float32(theta) ** exponents)
    freqs = np.outer(pos_f32, inv_freq)
    emb = np.concatenate((freqs, freqs), axis=-1)
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


def rotate_half(x: np.ndarray) -> np.ndarray:
    """Rotate the second half of the last dimension negated in front of the first half."""
    half = x.shape[-1] // 2
    return np.concatenate((-x[..., half:], x[..., :half]), axis=-1)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Apply rotary position embeddings to ``x`` (``[num_heads, seq_len, head_dim]``)."""
    return (x * cos) + (rotate_half(x) * sin)


def silu(x: np.ndarray) -> np.ndarray:
    """Apply Sigmoid Linear Unit activation ``x * sigmoid(x)`` in FP32."""
    x_f32 = np.asarray(x, dtype=np.float32)
    with np.errstate(over="ignore"):
        return x_f32 / (np.float32(1.0) + np.exp(-x_f32))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Compute numerically stable softmax along ``axis`` in FP32."""
    x_f32 = np.asarray(x, dtype=np.float32)
    shifted = x_f32 - np.max(x_f32, axis=axis, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


class Qwen2Model:
    """FP32 Qwen2 causal transformer supporting uncached and 7:1 GQA KV-cached forward passes."""

    def __init__(self, weights: Qwen2Weights, cfg: ModelConfig) -> None:
        self.weights = weights
        self.cfg = cfg
        self._attn_scale = np.float32(1.0 / np.sqrt(np.float32(cfg.head_dim)))

    @classmethod
    def from_pretrained(cls, model_dir: str | Path) -> Qwen2Model:
        """Load ``ModelConfig`` and FP32 weights from a local model directory."""
        weights, cfg = load_qwen2_weights(model_dir)
        return cls(weights=weights, cfg=cfg)

    def create_kv_cache(self, max_seq_len: int | None = None) -> KVCache:
        """Allocate a ``KVCache`` matching this model's configuration."""
        return KVCache.from_config(self.cfg, max_seq_len=max_seq_len)

    def attention(
        self,
        x_normed: np.ndarray,
        layer: LayerWeights,
        cos: np.ndarray,
        sin: np.ndarray,
        causal_mask: np.ndarray | None = None,
        kv_cache: KVCache | None = None,
        layer_idx: int = 0,
        start_pos: int = 0,
    ) -> np.ndarray:
        """Compute causal Grouped-Query Attention for one decoder layer."""
        seq_len = x_normed.shape[0]
        cfg = self.cfg

        q = (x_normed @ layer.q_w.T + layer.q_b).reshape(
            seq_len, cfg.num_attention_heads, cfg.head_dim
        ).transpose(1, 0, 2)
        k = (x_normed @ layer.k_w.T + layer.k_b).reshape(
            seq_len, cfg.num_key_value_heads, cfg.head_dim
        ).transpose(1, 0, 2)
        v = (x_normed @ layer.v_w.T + layer.v_b).reshape(
            seq_len, cfg.num_key_value_heads, cfg.head_dim
        ).transpose(1, 0, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if kv_cache is not None:
            k, v = kv_cache.update(layer_idx, k, v, start_pos=start_pos)
        total_len = k.shape[1]

        # Contiguous GQA repeat: Q heads 0..6 -> KV 0, Q heads 7..13 -> KV 1.
        k = np.repeat(k, cfg.num_key_value_groups, axis=0)
        v = np.repeat(v, cfg.num_key_value_groups, axis=0)

        scores = (q @ k.transpose(0, 2, 1)) * self._attn_scale
        if seq_len > 1:
            if causal_mask is None:
                causal_mask = np.triu(
                    np.ones((seq_len, total_len), dtype=bool), k=start_pos + 1
                )
            scores[:, causal_mask] = np.float32(-np.inf)

        probs = softmax(scores, axis=-1)
        attn_out = (probs @ v).transpose(1, 0, 2).reshape(seq_len, cfg.q_dim)
        return attn_out @ layer.o_w.T

    def mlp(self, x_normed: np.ndarray, layer: LayerWeights) -> np.ndarray:
        """Compute SwiGLU feed-forward block: ``(silu(x @ gate.T) * (x @ up.T)) @ down.T``."""
        gate = silu(x_normed @ layer.gate_w.T)
        up = x_normed @ layer.up_w.T
        return (gate * up) @ layer.down_w.T

    def forward(
        self,
        token_ids: Sequence[int] | np.ndarray,
        *,
        last_only: bool = False,
        kv_cache: KVCache | None = None,
    ) -> np.ndarray:
        """Run FP32 forward pass (uncached or incremental with ``kv_cache``) and return logits."""
        if isinstance(token_ids, np.ndarray):
            if token_ids.ndim != 1 or not np.issubdtype(token_ids.dtype, np.integer):
                raise ValueError(
                    f"token_ids array must be 1-D integer, got shape={token_ids.shape}, dtype={token_ids.dtype}"
                )
            ids = token_ids.astype(np.int64, copy=False)
        else:
            raw_list = list(token_ids)
            if any(not isinstance(t, int) or isinstance(t, bool) for t in raw_list):
                raise ValueError("All token_ids must be plain integers.")
            ids = np.asarray(raw_list, dtype=np.int64)

        seq_len = int(ids.shape[0])
        if seq_len == 0:
            raise ValueError("token_ids must be non-empty.")
        if np.any(ids < 0) or np.any(ids >= self.cfg.vocab_size):
            raise ValueError(
                f"token_ids must lie in [0, {self.cfg.vocab_size}), "
                f"got min={int(np.min(ids))}, max={int(np.max(ids))}."
            )

        cfg = self.cfg
        if kv_cache is not None:
            if (
                kv_cache.num_layers != cfg.num_hidden_layers
                or kv_cache.num_kv_heads != cfg.num_key_value_heads
                or kv_cache.head_dim != cfg.head_dim
            ):
                raise ValueError(
                    "KVCache shape mismatch: expected "
                    f"({cfg.num_hidden_layers}, {cfg.num_key_value_heads}, *, {cfg.head_dim}), "
                    f"got ({kv_cache.num_layers}, {kv_cache.num_kv_heads}, {kv_cache.max_seq_len}, {kv_cache.head_dim})."
                )
            start_pos = kv_cache.seq_len
            kv_cache.validate_write(start_pos, seq_len)
        else:
            start_pos = 0

        total_len = start_pos + seq_len
        if total_len > cfg.max_position_embeddings:
            raise ValueError(
                f"Sequence length {total_len} exceeds max_position_embeddings "
                f"({cfg.max_position_embeddings})."
            )

        h = self.weights.embed[ids]
        positions = np.arange(start_pos, total_len, dtype=np.int64)
        cos, sin = rope_cos_sin(positions, cfg.head_dim, cfg.rope_theta)
        causal_mask = (
            np.triu(np.ones((seq_len, total_len), dtype=bool), k=start_pos + 1)
            if seq_len > 1
            else None
        )

        for layer_idx, layer in enumerate(self.weights.layers):
            h_norm = rms_norm(h, layer.input_norm, cfg.rms_norm_eps)
            h = h + self.attention(
                h_norm,
                layer,
                cos,
                sin,
                causal_mask=causal_mask,
                kv_cache=kv_cache,
                layer_idx=layer_idx,
                start_pos=start_pos,
            )
            h_post = rms_norm(h, layer.post_norm, cfg.rms_norm_eps)
            h = h + self.mlp(h_post, layer)

        if kv_cache is not None:
            kv_cache.advance(seq_len)

        h_out = h[-1:] if last_only else h
        h_final = rms_norm(h_out, self.weights.final_norm, cfg.rms_norm_eps)
        return h_final @ self.weights.embed.T
