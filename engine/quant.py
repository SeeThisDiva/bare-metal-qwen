"""INT8 per-channel and INT4 group-wise weight quantization + perplexity evaluation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from engine.config import ModelConfig
from engine.generate import CausalLMProtocol
from engine.kv_cache import KVCache
from engine.model import apply_rope, rms_norm, rope_cos_sin, silu, softmax
from engine.safetensors import SafetensorsFile

QuantPrecision = Literal["int8", "int4"]


@dataclass(slots=True)
class QuantizedLinearInt8:
    """Symmetric per-output-channel INT8 weight matrix ``[out, in]``."""

    q: np.ndarray
    scales: np.ndarray
    bias: np.ndarray | None = None

    @property
    def out_features(self) -> int:
        return int(self.q.shape[0])

    @property
    def in_features(self) -> int:
        return int(self.q.shape[1])

    @property
    def nbytes(self) -> int:
        return (
            self.q.nbytes
            + self.scales.nbytes
            + (self.bias.nbytes if self.bias is not None else 0)
        )

    def dequantize(self) -> np.ndarray:
        """Reconstruct FP32 weight matrix ``[out, in]``."""
        return self.q.astype(np.float32) * self.scales[:, None]

    def matmul(self, x: np.ndarray) -> np.ndarray:
        """Compute ``x @ W.T (+ bias)`` in FP32."""
        out = (x @ self.q.astype(np.float32).T) * self.scales
        if self.bias is not None:
            out = out + self.bias
        return out


@dataclass(slots=True)
class QuantizedLinearInt4:
    """Symmetric group-wise INT4 weight matrix packed 2 nibbles per ``uint8``."""

    packed: np.ndarray
    scales: np.ndarray
    in_features: int
    group_size: int = 64
    bias: np.ndarray | None = None

    @property
    def out_features(self) -> int:
        return int(self.packed.shape[0])

    @property
    def num_groups(self) -> int:
        return self.in_features // self.group_size

    @property
    def nbytes(self) -> int:
        return (
            self.packed.nbytes
            + self.scales.nbytes
            + (self.bias.nbytes if self.bias is not None else 0)
        )

    def dequantize(self) -> np.ndarray:
        """Unpack 4-bit nibbles and rescale per group to FP32 ``[out, in]``."""
        out_f = self.out_features
        low = (self.packed & np.uint8(0x0F)).astype(np.float32) - np.float32(8.0)
        high = (self.packed >> np.uint8(4)).astype(np.float32) - np.float32(8.0)
        w = np.empty((out_f, self.in_features), dtype=np.float32)
        w[:, 0::2] = low
        w[:, 1::2] = high
        w_grouped = w.reshape(out_f, self.num_groups, self.group_size)
        return (w_grouped * self.scales[..., None]).reshape(out_f, self.in_features)

    def matmul(self, x: np.ndarray) -> np.ndarray:
        """Compute ``x @ W.T (+ bias)`` in FP32."""
        out = x @ self.dequantize().T
        if self.bias is not None:
            out = out + self.bias
        return out


QuantizedLinear = QuantizedLinearInt8 | QuantizedLinearInt4


@dataclass(slots=True)
class QuantizedEmbeddingInt8:
    """Per-row INT8 quantized embedding table supporting fast lookup & chunked LM head."""

    linear: QuantizedLinearInt8

    @property
    def vocab_size(self) -> int:
        return self.linear.out_features

    @property
    def hidden_size(self) -> int:
        return self.linear.in_features

    @property
    def nbytes(self) -> int:
        return self.linear.nbytes

    def lookup(self, token_ids: np.ndarray) -> np.ndarray:
        """Gather and dequantize selected embedding rows to FP32 ``[T, hidden]``."""
        return self.linear.q[token_ids].astype(np.float32) * self.linear.scales[token_ids, None]

    def lm_head(self, h: np.ndarray, chunk_size: int = 16_384) -> np.ndarray:
        """Project ``h [T, hidden]`` to logits ``[T, vocab]`` in vocab chunks to bound RSS."""
        seq_len = int(h.shape[0])
        vocab_size = self.vocab_size
        logits = np.empty((seq_len, vocab_size), dtype=np.float32)
        q = self.linear.q
        scales = self.linear.scales
        for start in range(0, vocab_size, chunk_size):
            end = min(start + chunk_size, vocab_size)
            logits[:, start:end] = (
                h @ q[start:end].astype(np.float32).T
            ) * scales[start:end]
        return logits


def quantize_int8_per_channel(
    weight: np.ndarray,
    bias: np.ndarray | None = None,
) -> QuantizedLinearInt8:
    """Quantize a 2-D weight matrix ``[out, in]`` to symmetric per-row INT8 (``-127..127``)."""
    w = np.asarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Expected 2-D weight matrix, got shape {w.shape}.")
    abs_max = np.max(np.abs(w), axis=1)
    scales = np.where(
        abs_max > np.float32(0.0),
        abs_max / np.float32(127.0),
        np.float32(1.0),
    ).astype(np.float32)
    q = np.clip(np.rint(w / scales[:, None]), -127, 127).astype(np.int8)
    bias_f32 = np.array(bias, dtype=np.float32, copy=True) if bias is not None else None
    return QuantizedLinearInt8(q=q, scales=scales, bias=bias_f32)


def quantize_int4_groupwise(
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    group_size: int = 64,
) -> QuantizedLinearInt4:
    """Quantize a 2-D weight matrix ``[out, in]`` to symmetric group-wise packed INT4 (``-7..7``)."""
    w = np.asarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Expected 2-D weight matrix, got shape {w.shape}.")
    out_f, in_f = w.shape
    if group_size < 2 or group_size % 2 != 0:
        raise ValueError(f"group_size must be an even integer >= 2, got {group_size}.")
    if in_f % group_size != 0:
        raise ValueError(
            f"in_features ({in_f}) must be divisible by group_size ({group_size})."
        )

    num_groups = in_f // group_size
    w_g = w.reshape(out_f, num_groups, group_size)
    abs_max = np.max(np.abs(w_g), axis=-1)
    scales = np.where(
        abs_max > np.float32(0.0),
        abs_max / np.float32(7.0),
        np.float32(1.0),
    ).astype(np.float32)
    q = np.clip(np.rint(w_g / scales[..., None]), -7, 7).astype(np.int8)
    # Offset by +8 so signed -7..+7 fits in unsigned nibble 1..15 (zero-point = 8).
    u4 = (q.astype(np.int16) + 8).astype(np.uint8).reshape(out_f, in_f)
    packed = (u4[:, 0::2] & np.uint8(0x0F)) | (
        (u4[:, 1::2] & np.uint8(0x0F)) << np.uint8(4)
    )
    bias_f32 = np.array(bias, dtype=np.float32, copy=True) if bias is not None else None
    return QuantizedLinearInt4(
        packed=packed,
        scales=scales,
        in_features=in_f,
        group_size=group_size,
        bias=bias_f32,
    )


@dataclass(slots=True)
class QuantizedLayerWeights:
    """Quantized linear projections + FP32 norms for one Qwen2 decoder layer."""

    input_norm: np.ndarray
    q_proj: QuantizedLinear
    k_proj: QuantizedLinear
    v_proj: QuantizedLinear
    o_proj: QuantizedLinear
    post_norm: np.ndarray
    gate_proj: QuantizedLinear
    up_proj: QuantizedLinear
    down_proj: QuantizedLinear

    @property
    def nbytes(self) -> int:
        return (
            self.input_norm.nbytes
            + self.q_proj.nbytes
            + self.k_proj.nbytes
            + self.v_proj.nbytes
            + self.o_proj.nbytes
            + self.post_norm.nbytes
            + self.gate_proj.nbytes
            + self.up_proj.nbytes
            + self.down_proj.nbytes
        )


@dataclass(slots=True)
class QuantizedQwen2Weights:
    """All weights for a quantized Qwen2 model."""

    embed: QuantizedEmbeddingInt8
    layers: list[QuantizedLayerWeights]
    final_norm: np.ndarray

    @property
    def nbytes(self) -> int:
        return (
            self.embed.nbytes
            + sum(layer.nbytes for layer in self.layers)
            + self.final_norm.nbytes
        )


def _load_and_quantize_linear(
    sf: SafetensorsFile,
    weight_name: str,
    bias_name: str | None,
    expected_shape: tuple[int, int],
    precision: QuantPrecision,
    group_size: int,
) -> QuantizedLinear:
    w = sf.get_tensor(weight_name, dtype=np.float32, copy=True)
    if w.shape != expected_shape:
        raise ValueError(
            f"Tensor '{weight_name}' has shape {w.shape}, expected {expected_shape}."
        )
    bias: np.ndarray | None = None
    if bias_name is not None:
        bias = sf.get_tensor(bias_name, dtype=np.float32, copy=True)
        if bias.shape != (expected_shape[0],):
            raise ValueError(
                f"Tensor '{bias_name}' has shape {bias.shape}, expected {(expected_shape[0],)}."
            )
    if precision == "int8":
        return quantize_int8_per_channel(w, bias=bias)
    if precision == "int4":
        return quantize_int4_groupwise(w, bias=bias, group_size=group_size)
    raise ValueError(f"Unsupported quantization precision: {precision!r}.")


def load_quantized_qwen2_weights(
    model_dir: str | Path,
    precision: QuantPrecision = "int8",
    *,
    group_size: int = 64,
    cfg: ModelConfig | None = None,
) -> tuple[QuantizedQwen2Weights, ModelConfig]:
    """Stream tensors from ``model.safetensors`` and quantize layer-by-layer."""
    if precision not in ("int8", "int4"):
        raise ValueError(f"precision must be 'int8' or 'int4', got {precision!r}.")
    root = Path(model_dir)
    if cfg is None:
        cfg = ModelConfig.from_json_file(root / "config.json")

    sf_path = root / "model.safetensors"
    with SafetensorsFile(sf_path) as sf:
        embed_fp32 = sf.get_tensor(
            "model.embed_tokens.weight", dtype=np.float32, copy=True
        )
        if embed_fp32.shape != (cfg.vocab_size, cfg.hidden_size):
            raise ValueError(
                f"embed_tokens shape {embed_fp32.shape} != {(cfg.vocab_size, cfg.hidden_size)}"
            )
        embed = QuantizedEmbeddingInt8(quantize_int8_per_channel(embed_fp32))
        del embed_fp32

        layers: list[QuantizedLayerWeights] = []
        for idx in range(cfg.num_hidden_layers):
            prefix = f"model.layers.{idx}"
            input_norm = sf.get_tensor(
                f"{prefix}.input_layernorm.weight", dtype=np.float32, copy=True
            )
            post_norm = sf.get_tensor(
                f"{prefix}.post_attention_layernorm.weight", dtype=np.float32, copy=True
            )
            layers.append(
                QuantizedLayerWeights(
                    input_norm=input_norm,
                    q_proj=_load_and_quantize_linear(
                        sf,
                        f"{prefix}.self_attn.q_proj.weight",
                        f"{prefix}.self_attn.q_proj.bias",
                        (cfg.q_dim, cfg.hidden_size),
                        precision,
                        group_size,
                    ),
                    k_proj=_load_and_quantize_linear(
                        sf,
                        f"{prefix}.self_attn.k_proj.weight",
                        f"{prefix}.self_attn.k_proj.bias",
                        (cfg.kv_dim, cfg.hidden_size),
                        precision,
                        group_size,
                    ),
                    v_proj=_load_and_quantize_linear(
                        sf,
                        f"{prefix}.self_attn.v_proj.weight",
                        f"{prefix}.self_attn.v_proj.bias",
                        (cfg.kv_dim, cfg.hidden_size),
                        precision,
                        group_size,
                    ),
                    o_proj=_load_and_quantize_linear(
                        sf,
                        f"{prefix}.self_attn.o_proj.weight",
                        None,
                        (cfg.hidden_size, cfg.q_dim),
                        precision,
                        group_size,
                    ),
                    post_norm=post_norm,
                    gate_proj=_load_and_quantize_linear(
                        sf,
                        f"{prefix}.mlp.gate_proj.weight",
                        None,
                        (cfg.intermediate_size, cfg.hidden_size),
                        precision,
                        group_size,
                    ),
                    up_proj=_load_and_quantize_linear(
                        sf,
                        f"{prefix}.mlp.up_proj.weight",
                        None,
                        (cfg.intermediate_size, cfg.hidden_size),
                        precision,
                        group_size,
                    ),
                    down_proj=_load_and_quantize_linear(
                        sf,
                        f"{prefix}.mlp.down_proj.weight",
                        None,
                        (cfg.hidden_size, cfg.intermediate_size),
                        precision,
                        group_size,
                    ),
                )
            )
        final_norm = sf.get_tensor("model.norm.weight", dtype=np.float32, copy=True)

    return QuantizedQwen2Weights(embed=embed, layers=layers, final_norm=final_norm), cfg


class QuantizedQwen2Model:
    """Quantized INT8 / INT4 Qwen2 model with dequantize-on-the-fly CPU matmul."""

    def __init__(
        self,
        weights: QuantizedQwen2Weights,
        cfg: ModelConfig,
        precision: QuantPrecision,
        group_size: int = 64,
    ) -> None:
        self.weights = weights
        self.cfg = cfg
        self.precision: QuantPrecision = precision
        self.group_size = group_size
        self._attn_scale = np.float32(1.0 / np.sqrt(np.float32(cfg.head_dim)))

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        precision: QuantPrecision = "int8",
        *,
        group_size: int = 64,
    ) -> QuantizedQwen2Model:
        """Load and quantize weights from ``model_dir``."""
        weights, cfg = load_quantized_qwen2_weights(
            model_dir, precision=precision, group_size=group_size
        )
        return cls(
            weights=weights, cfg=cfg, precision=precision, group_size=group_size
        )

    def create_kv_cache(self, max_seq_len: int | None = None) -> KVCache:
        """Allocate a FP32 7:1 GQA ``KVCache`` matching this model's configuration."""
        return KVCache.from_config(self.cfg, max_seq_len=max_seq_len)

    def attention(
        self,
        x_normed: np.ndarray,
        layer: QuantizedLayerWeights,
        cos: np.ndarray,
        sin: np.ndarray,
        causal_mask: np.ndarray | None = None,
        kv_cache: KVCache | None = None,
        layer_idx: int = 0,
        start_pos: int = 0,
    ) -> np.ndarray:
        """Compute causal GQA attention using quantized Q/K/V/O projections."""
        seq_len = x_normed.shape[0]
        cfg = self.cfg

        q = layer.q_proj.matmul(x_normed).reshape(
            seq_len, cfg.num_attention_heads, cfg.head_dim
        ).transpose(1, 0, 2)
        k = layer.k_proj.matmul(x_normed).reshape(
            seq_len, cfg.num_key_value_heads, cfg.head_dim
        ).transpose(1, 0, 2)
        v = layer.v_proj.matmul(x_normed).reshape(
            seq_len, cfg.num_key_value_heads, cfg.head_dim
        ).transpose(1, 0, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if kv_cache is not None:
            k, v = kv_cache.update(layer_idx, k, v, start_pos=start_pos)
        total_len = k.shape[1]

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
        return layer.o_proj.matmul(attn_out)

    def mlp(self, x_normed: np.ndarray, layer: QuantizedLayerWeights) -> np.ndarray:
        """Compute SwiGLU MLP using quantized gate/up/down projections."""
        gate = silu(layer.gate_proj.matmul(x_normed))
        up = layer.up_proj.matmul(x_normed)
        return layer.down_proj.matmul(gate * up)

    def forward(
        self,
        token_ids: Sequence[int] | np.ndarray,
        *,
        last_only: bool = False,
        kv_cache: KVCache | None = None,
    ) -> np.ndarray:
        """Run quantized forward pass (uncached or incremental with ``kv_cache``)."""
        if isinstance(token_ids, np.ndarray):
            if token_ids.ndim != 1 or not np.issubdtype(token_ids.dtype, np.integer):
                raise ValueError(
                    f"token_ids array must be 1-D integer, got shape={token_ids.shape}"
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
                f"token_ids must lie in [0, {self.cfg.vocab_size})."
            )

        cfg = self.cfg
        if kv_cache is not None:
            if (
                kv_cache.num_layers != cfg.num_hidden_layers
                or kv_cache.num_kv_heads != cfg.num_key_value_heads
                or kv_cache.head_dim != cfg.head_dim
            ):
                raise ValueError("KVCache dimension mismatch.")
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

        h = self.weights.embed.lookup(ids)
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
        return self.weights.embed.lm_head(h_final)


def compute_perplexity(
    model: CausalLMProtocol,
    token_ids: Sequence[int],
    *,
    chunk_size: int = 256,
) -> float:
    """Compute held-out autoregressive perplexity ``exp(mean NLL)`` over ``token_ids``."""
    ids = [int(t) for t in token_ids]
    n_tokens = len(ids)
    if n_tokens < 2:
        raise ValueError(f"Need at least 2 tokens for perplexity, got {n_tokens}.")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")

    num_eval_steps = n_tokens - 1
    kv_cache = model.create_kv_cache(max_seq_len=num_eval_steps)
    total_nll = 0.0

    try:
        for start in range(0, num_eval_steps, chunk_size):
            end = min(start + chunk_size, num_eval_steps)
            logits = model.forward(ids[start:end], last_only=False, kv_cache=kv_cache)
            logits_f64 = logits.astype(np.float64)
            max_l = np.max(logits_f64, axis=-1, keepdims=True)
            log_z = max_l[:, 0] + np.log(np.sum(np.exp(logits_f64 - max_l), axis=-1))
            targets = np.asarray(ids[start + 1 : end + 1], dtype=np.int64)
            target_logits = logits_f64[np.arange(len(targets)), targets]
            total_nll += float(np.sum(log_z - target_logits))
    finally:
        close_fn = getattr(kv_cache, "close", None)
        if callable(close_fn):
            close_fn()

    return float(math.exp(total_nll / num_eval_steps))
