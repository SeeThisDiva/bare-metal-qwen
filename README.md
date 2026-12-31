# Qwen2.5-0.5B-Instruct Inference Engine (From Scratch)

[![CI](https://github.com/SeeThisDiva/bare-metal-qwen/actions/workflows/ci.yml/badge.svg)](https://github.com/SeeThisDiva/bare-metal-qwen/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)

A correctness-first LLM inference engine built from raw weight files without `transformers`, `llama.cpp`, or PyTorch `generate()`. Every component — safetensors binary parsing, BPE tokenizer, transformer forward pass, 7:1 GQA KV cache, sampling, INT8/INT4 quantization, and hand-written CUDA C GPU kernels — is implemented directly and verified bit-by-bit or within `1e-3` against reference implementations.

## Target Model

- **Target Model**: [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (`494,032,768` parameters, `BF16`, `tie_word_embeddings=True`)
- **Stack**: Python + NumPy + CUDA Driver API / NVRTC via `ctypes`

> All benchmark numbers below are single-machine measurements and should not be generalized without re-running on your hardware.

## Installation

```powershell
# Install CPU-only PyTorch first if you plan to run the reference comparison tests
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu

# Editable install with dev/test tooling (pytest, ruff, mypy, HF reference libraries)
python -m pip install -e ".[dev]"

# Optional: enable custom CUDA kernels (requires an NVIDIA GPU driver + NVRTC)
python -m pip install -e ".[cuda]"
```

For inference-only usage without test dependencies, `python -m pip install -e .` (plus `.[cuda]` for GPU) installs only `numpy` and `huggingface_hub`.

## Known Limitations

- Supports Qwen2-family architectures with **tied word embeddings** (`tie_word_embeddings=True`), `hidden_act="silu"`, no `rope_scaling`, no `use_sliding_window`, and default `head_dim = hidden_size // num_attention_heads`; unsupported configs raise `ValueError` at load time.
- Expects a single `model.safetensors` checkpoint file (sharded multi-file checkpoints are not implemented).
- Exact Byte-Level BPE Unicode category parity is verified on **Python 3.13** (Unicode 15.1 + 16.0 patch table). Python 3.11 and 3.12 ship older Unicode tables (14.0 / 15.0) and may differ on newer codepoints.
- `llama-bench` JSON output does not report separate model-load latency, so Phase 8 `Load (ms)` is shown as `-` for new runs (older persisted rows in `benchmarks/results.jsonl` predate this fix and recorded total subprocess wall time).
- Benchmark figures are single-machine measurements and should not be generalized without re-running on your hardware.

## Build Roadmap

| Phase | Milestone | Status |
| --- | --- | --- |
| 1 | Safetensors binary parser (`mmap`), `BF16 -> FP32` decoder, layer inspector, benchmark harness | Done |
| 2 | From-scratch BPE tokenizer + 10,000-string exact-match verification | Done |
| 3 | Naive FP32 forward pass (no cache), greedy decoding, logit verification (`< 1e-3`) | Done |
| 4 | KV cache implementation + equivalence proof & speedup measurement | Done |
| 5 | Temperature, top-k, and top-p sampling with seedable RNG | Done |
| 6 | INT8 and INT4 weight quantization + held-out perplexity delta measurement | Done |
| 7 | GPU kernel port & optimization (`cuda_kernels.cu` + `ctypes` + NVRTC) | Done |
| 8 | Head-to-head benchmark vs `llama.cpp` | Done |

## Project Layout

- `engine/` — Pure-Python + NumPy + `ctypes` CUDA inference engine (`config.py`, `download.py`, `safetensors.py`, `tokenizer.py`, `model.py`, `kv_cache.py`, `sampling.py`, `generate.py`, `quant.py`, `cuda_kernels.cu`, `cuda_backend.py`). Zero imports of `torch`, `transformers`, `safetensors`, `tokenizers`, `ml_dtypes`, `llama_cpp`, or `cupy`.
- `scripts/` — CLI utilities (`download_model.py`, `inspect_weights.py`, `verify_tokenizer.py`, `generate.py`).
- `benchmarks/` — Cross-phase benchmark runner (`bench.py`), held-out evaluation corpus (`eval_corpus.py`), `llama.cpp` comparison (`compare_llamacpp.py`), and persisted JSONL log (`results.jsonl`).
- `tests/` — Verification suites using reference packages (`safetensors`, `ml_dtypes`, `tokenizers`, `torch`, `transformers`) strictly in test code only.

## Testing

Fast tests run by default (slow full-model tests are skipped unless `--runslow` or `RUN_SLOW=1` is set; GPU tests are auto-skipped when CUDA is unavailable). On first run, tests download `Qwen/Qwen2.5-0.5B-Instruct` (~1 GB) via `huggingface_hub` and cache it locally.

```powershell
# Fast suite (unit, parser, tokenizer 10k parity, hardening, CUDA kernel unit tests)
pytest -q

# Full verification suite including CPU/HF/quantized/GPU end-to-end checks (~12 min)
pytest -v --runslow
```

## Quickstart

```powershell
# 1. Download Qwen2.5-0.5B-Instruct into local Hugging Face cache
python scripts/download_model.py

# 2. Parse model.safetensors from scratch and print all 290 layer names & shapes
python scripts/inspect_weights.py --verify-sample

# 3. Inspect Qwen2.5 BPE tokenizer and run standalone 10,000-string exact-match check
python scripts/verify_tokenizer.py --verify-10k

# 4. Run verification suite (add --runslow for full ~12 min end-to-end suite)
pytest -v

# 5. Generate text on CPU or CUDA (FP32 / INT8 / INT4, greedy or sampled)
python scripts/generate.py --prompt "What is the capital of France?"
python scripts/generate.py --device cuda --precision int4 --prompt "What is the capital of France?"
python scripts/generate.py --device cuda --precision int8 --temperature 0.7 --top-k 40 --top-p 0.9 --seed 42 --prompt "Explain KV caching in 2 sentences."

# 6. Run benchmarks or head-to-head comparison vs llama.cpp
python benchmarks/bench.py --phase 7
python benchmarks/compare_llamacpp.py
python benchmarks/bench.py --history
```

## Benchmark Tracking

_Updated from `benchmarks/results.jsonl` across phases:_

| Phase | Backend | Precision | Load (ms) | Load BW (GB/s) | Prefill (tok/s) | Decode (tok/s) | Total (tok/s) | Weight (MiB) | VRAM (MiB) | Peak RSS (MiB) | PPL | PPL Delta | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| phase1_mmap | numpy_mmap | bf16_raw | 2.0 | - | - | - | - | 942.29 | - | 67.6 | - | - | Parse JSON header + validate 290 offsets + mmap |
| phase1_fp32_load | numpy_cpu | fp32 | 1622.3 | 1.83 | - | - | - | 1884.59 | - | 2895.0 | - | - | Materialize all 290 BF16 tensors to FP32 (BW = R+W) |
| phase2_bpe_tokenizer | python_stdlib | utf8_bpe | 663.1 | - | 499259.72 | 5228051.21 | 455738.37 | 0.00 | - | 222.6 | - | - | Pure-stdlib BPE encode/decode throughput (8,700 tokens; Prefill=encode, Decode=decode) |
| phase3_naive_fp32 | numpy_cpu | fp32 | 7349.2 | - | 4.48 | 0.12 | 0.12 | 1884.59 | - | 2983.9 | - | - | No KV cache; full-sequence recompute per token; greedy |
| phase4_kv_cache_fp32 | numpy_cpu | fp32 | 2250.3 | - | 10.13 | 11.02 | 4.95 | 1884.59 | - | 2986.9 | - | - | 7:1 GQA KV cache (24 KiB/tok); greedy; 91.4x decode speedup vs Phase 3 |
| phase5_sampling_fp32 | numpy_cpu | fp32 | 2184.6 | - | 79.88 | 10.87 | 9.64 | 1884.59 | - | 2986.8 | - | - | 7:1 GQA KV cache; temp=0.7, top_k=40, top_p=0.9, rep=1.05, seed=42 |
| phase6_int8_cpu | numpy_cpu | int8 | 5684.4 | - | 26.80 | 1.19 | 1.16 | 473.09 | - | 1960.2 | 19.167 | -0.005 | INT8 per-channel weights + INT8 embed; greedy; FP32_PPL=19.172 (422 eval tok) |
| phase6_int4_cpu | numpy_cpu | int4 | 7642.4 | - | 4.06 | 0.29 | 0.28 | 322.63 | - | 1960.3 | 23.257 | +4.085 | INT4 group=64 packed weights + INT8 embed; greedy; FP32_PPL=19.172 (422 eval tok) |
| phase7_cuda_fp32 | cuda_ctypes | fp32 | 3095.6 | - | 531.98 | 82.55 | 72.03 | 1884.59 | 1905.7 | 3111.6 | 19.172 | +0.000 | Custom CUDA Graph + kernels (GEMV/GEMM/Flash-GQA); greedy |
| phase7_cuda_int8 | cuda_ctypes | int8 | 20069.9 | - | 661.69 | 205.89 | 154.28 | 473.09 | 494.2 | 2086.5 | 19.167 | -0.005 | Custom CUDA Graph + INT8 GEMV/GEMM + INT8 embed; greedy |
| phase7_cuda_int4 | cuda_ctypes | int4 | 9102.5 | - | 644.74 | 228.75 | 166.00 | 322.63 | 343.7 | 2086.5 | 23.257 | +4.085 | Custom CUDA Graph + vectorized INT4 group=64 GEMV/GEMM + INT8 embed; greedy |
| phase8_llamacpp_cpu_q8_0 | llamacpp_cpu | q8_0 | - | - | 360.33 | 49.48 | 42.70 | 638.74 | - | 950.1 | - | - | llama.cpp CPU (-ngl 0) (CUDA); p=37, n=32 |
| phase8_llamacpp_cpu_q4_0 | llamacpp_cpu | q4_0 | - | - | 471.32 | 71.06 | 60.51 | 403.20 | - | 776.4 | - | - | llama.cpp CPU (-ngl 0) (CUDA); p=37, n=32 |
| phase8_llamacpp_cuda_fp16 | llamacpp_cuda | fp16 | - | - | 3856.00 | 177.77 | 168.78 | 1202.09 | - | 1506.4 | - | - | llama.cpp CUDA (-ngl 99) (CUDA); p=37, n=32 |
| phase8_llamacpp_cuda_q8_0 | llamacpp_cuda | q8_0 | - | - | 5845.71 | 315.83 | 297.26 | 638.74 | - | 959.1 | - | - | llama.cpp CUDA (-ngl 99) (CUDA); p=37, n=32 |
| phase8_llamacpp_cuda_q4_0 | llamacpp_cuda | q4_0 | - | - | 6009.23 | 354.82 | 332.14 | 403.20 | - | 785.5 | - | - | llama.cpp CUDA (-ngl 99) (CUDA); p=37, n=32 |
| phase8_llamacpp_cuda_q4_k_m | llamacpp_cuda | q4_k_m | - | - | 6029.55 | 318.47 | 300.14 | 462.96 | - | 859.0 | - | - | llama.cpp CUDA (-ngl 99) (CUDA); p=37, n=32 |

## Phase 8 Head-to-Head vs `llama.cpp` (CUDA, `p=37, n=128`)

| Our Engine (Prec / Weight / VRAM) | Our Prefill | Our Decode | `llama.cpp` `b13033` (Var / MiB) | `llama.cpp` Prefill | `llama.cpp` Decode | % of `llama.cpp` Decode |
| --- | --- | --- | --- | --- | --- | --- |
| `fp32` (1884.6 / 1905.7 MiB) | 777.4 tok/s | 84.3 tok/s | `fp16` (1202.1 MiB) | 4120.1 tok/s | 170.0 tok/s | 49.6% |
| `int8` (473.1 / 494.2 MiB) | 828.2 tok/s | 199.2 tok/s | `q8_0` (638.7 MiB) | 5689.2 tok/s | 289.4 tok/s | 68.8% |
| `int4` (322.6 / 343.7 MiB) | 834.8 tok/s | 224.6 tok/s | `q4_0` (403.2 MiB) | 5716.6 tok/s | 355.4 tok/s | 63.2% |

**Engineering takeaways:**
- **1,898x total decode speedup** from Phase 3 naive CPU (`0.12 tok/s`) to Phase 7 custom CUDA Graph + vectorized INT4 (`228.75 tok/s` at `n=32`).
- Capturing the 24-layer single-token decode pass into a **CUDA Graph (`cuGraphLaunch`)** eliminated ~`195` per-token Python `ctypes` `cuLaunchKernel` overheads, and vectorizing `gemv_int4_kernel` with `uint32_t` + `float4` loads pushed INT4 ahead of INT8 while decoupled logits scratch keeps INT4 GPU VRAM at **`343.7 MiB`**.
- Our pure-Python `ctypes` + NVRTC CUDA engine reaches **49.6%** (`fp32` vs `fp16`), **68.8%** (`int8` vs `q8_0`), and **63.2%** (`int4` vs `q4_0`) of `llama.cpp`'s decode speed on the same GPU; the remaining GPU gap comes from FP32 weights/activations (vs `llama.cpp` FP16/DP4A MMQ), `gemv_int8` on the tied `151,936`-row LM head, and `16x16` naive shared-memory GEMM (vs cuBLAS Tensor Core prefill). On CPU, `llama.cpp` (`49.5–71.1 tok/s`) leads our NumPy CPU baseline (`0.29–11.02 tok/s`) because `llama.cpp` executes fused AVX2/VNNI SIMD quantized dot products directly in C++ rather than dequantizing to FP32 in Python/NumPy.
