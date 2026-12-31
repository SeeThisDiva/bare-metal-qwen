"""From-scratch LLM inference engine package."""

from engine.config import ModelConfig
from engine.cuda_backend import (
    CudaBuffer,
    CudaError,
    GPUKVCache,
    GPUQwen2Model,
    get_cuda_device_info,
    is_cuda_available,
)
from engine.download import DEFAULT_REPO_ID, ensure_model_downloaded
from engine.generate import (
    DEFAULT_EOS_TOKEN_IDS,
    GenerationResult,
    generate,
    generate_timed,
    greedy_generate,
    greedy_generate_timed,
)
from engine.kv_cache import KVCache
from engine.model import LayerWeights, Qwen2Model, Qwen2Weights, load_qwen2_weights
from engine.quant import (
    QuantizedEmbeddingInt8,
    QuantizedLayerWeights,
    QuantizedLinearInt4,
    QuantizedLinearInt8,
    QuantizedQwen2Model,
    QuantizedQwen2Weights,
    compute_perplexity,
    load_quantized_qwen2_weights,
    quantize_int4_groupwise,
    quantize_int8_per_channel,
)
from engine.safetensors import SafetensorsError, SafetensorsFile, TensorSpec, bf16_to_fp32
from engine.sampling import SamplingConfig, apply_repetition_penalty, sample_next_token
from engine.tokenizer import (
    AddedToken,
    BPETokenizer,
    TokenizerError,
    bytes_to_unicode,
    unicode_to_bytes,
)

__all__ = [
    "DEFAULT_EOS_TOKEN_IDS",
    "DEFAULT_REPO_ID",
    "AddedToken",
    "BPETokenizer",
    "CudaBuffer",
    "CudaError",
    "GPUKVCache",
    "GPUQwen2Model",
    "GenerationResult",
    "KVCache",
    "LayerWeights",
    "ModelConfig",
    "QuantizedEmbeddingInt8",
    "QuantizedLayerWeights",
    "QuantizedLinearInt4",
    "QuantizedLinearInt8",
    "QuantizedQwen2Model",
    "QuantizedQwen2Weights",
    "Qwen2Model",
    "Qwen2Weights",
    "SafetensorsError",
    "SafetensorsFile",
    "SamplingConfig",
    "TensorSpec",
    "TokenizerError",
    "apply_repetition_penalty",
    "bf16_to_fp32",
    "bytes_to_unicode",
    "compute_perplexity",
    "ensure_model_downloaded",
    "generate",
    "generate_timed",
    "get_cuda_device_info",
    "greedy_generate",
    "greedy_generate_timed",
    "is_cuda_available",
    "load_quantized_qwen2_weights",
    "load_qwen2_weights",
    "quantize_int4_groupwise",
    "quantize_int8_per_channel",
    "sample_next_token",
    "unicode_to_bytes",
]
