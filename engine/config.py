"""Model configuration parser for Qwen2 / causal transformer checkpoints."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Architecture hyperparameters parsed from Hugging Face config.json."""

    model_type: str
    architectures: tuple[str, ...]
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool
    bos_token_id: int
    eos_token_id: int
    hidden_act: str
    torch_dtype: str

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {self.hidden_size}")
        if self.intermediate_size <= 0:
            raise ValueError(
                f"intermediate_size must be positive, got {self.intermediate_size}"
            )
        if self.num_hidden_layers <= 0:
            raise ValueError(
                f"num_hidden_layers must be positive, got {self.num_hidden_layers}"
            )
        if self.num_attention_heads <= 0:
            raise ValueError(
                f"num_attention_heads must be positive, got {self.num_attention_heads}"
            )
        if self.num_key_value_heads <= 0:
            raise ValueError(
                f"num_key_value_heads must be positive, got {self.num_key_value_heads}"
            )
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_attention_heads ({self.num_attention_heads})"
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )
        if self.rms_norm_eps <= 0:
            raise ValueError(f"rms_norm_eps must be positive, got {self.rms_norm_eps}")

    @property
    def head_dim(self) -> int:
        """Dimensionality of each attention head."""
        return self.hidden_size // self.num_attention_heads

    @property
    def num_key_value_groups(self) -> int:
        """Number of query heads sharing each KV head (GQA ratio)."""
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def q_dim(self) -> int:
        """Total query projection output dimension."""
        return self.num_attention_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        """Total key/value projection output dimension."""
        return self.num_key_value_heads * self.head_dim

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ModelConfig:
        """Construct and validate a ModelConfig from a decoded JSON dictionary."""
        required_keys = (
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
        )
        missing = [k for k in required_keys if k not in raw]
        if missing:
            raise ValueError(f"config.json is missing required keys: {missing}")

        architectures = tuple(str(x) for x in raw.get("architectures", ()))
        cfg = cls(
            model_type=str(raw.get("model_type", "unknown")),
            architectures=architectures,
            vocab_size=int(raw["vocab_size"]),
            hidden_size=int(raw["hidden_size"]),
            intermediate_size=int(raw["intermediate_size"]),
            num_hidden_layers=int(raw["num_hidden_layers"]),
            num_attention_heads=int(raw["num_attention_heads"]),
            num_key_value_heads=int(raw["num_key_value_heads"]),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            rope_theta=float(raw.get("rope_theta", 10000.0)),
            max_position_embeddings=int(raw.get("max_position_embeddings", 2048)),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)),
            bos_token_id=int(raw.get("bos_token_id", 0)),
            eos_token_id=int(raw.get("eos_token_id", 0)),
            hidden_act=str(raw.get("hidden_act", "silu")),
            torch_dtype=str(raw.get("torch_dtype", "float32")),
        )

        if cfg.hidden_act != "silu":
            raise ValueError(
                f"hidden_act={cfg.hidden_act!r} is unsupported by this engine (only 'silu')."
            )
        rope_scaling = raw.get("rope_scaling")
        if rope_scaling not in (None, {}):
            raise ValueError(
                f"rope_scaling={rope_scaling!r} is unsupported by this engine."
            )
        if raw.get("use_sliding_window", False):
            raise ValueError(
                "use_sliding_window=True is unsupported by this engine."
            )
        if "head_dim" in raw and raw["head_dim"] is not None:
            explicit_head_dim = int(raw["head_dim"])
            if explicit_head_dim != cfg.head_dim:
                raise ValueError(
                    f"explicit head_dim={explicit_head_dim} does not match "
                    f"hidden_size // num_attention_heads ({cfg.head_dim}) and is "
                    "unsupported by this engine."
                )
        if not cfg.tie_word_embeddings:
            raise ValueError(
                "tie_word_embeddings=False is unsupported by this engine "
                "(separate lm_head.weight is not loaded)."
            )
        return cfg

    @classmethod
    def from_json_file(cls, path: str | Path) -> ModelConfig:
        """Load and validate ModelConfig from a config.json file path."""
        config_path = Path(path)
        data = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in {config_path}")
        return cls.from_dict(data)
