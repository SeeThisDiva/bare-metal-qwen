# Changelog

All notable changes to this project are documented in this file.

## 0.1.0 - 2026-12-28

Initial release of `qwen-inference-engine`, a from-scratch inference engine for `Qwen/Qwen2.5-0.5B-Instruct`.

### Added
- Phase 1: `mmap`-backed safetensors binary parser (`engine/safetensors.py`), bit-exact `BF16 -> FP32` decoder, config parser (`engine/config.py`), Hugging Face downloader (`engine/download.py`), and weight inspector CLI.
- Phase 2: Pure-stdlib Byte-Level BPE tokenizer (`engine/tokenizer.py`) with 10,000/10,000 exact match vs `tokenizers.Tokenizer`.
- Phase 3: Pure-NumPy FP32 causal transformer forward pass (`engine/model.py`) and greedy decoding (`engine/generate.py`), matching Hugging Face within `<= 2.14e-4`.
- Phase 4: Pre-allocated 7:1 GQA KV cache (`engine/kv_cache.py`, `24 KiB/token`).
- Phase 5: Temperature, top-k, top-p (nucleus), repetition penalty, and seedable PCG64 sampling (`engine/sampling.py`).
- Phase 6: Per-channel INT8 and group-64 packed INT4 quantization (`engine/quant.py`) plus FP64 log-sum-exp perplexity evaluation (`benchmarks/eval_corpus.py`).
- Phase 7: 14 custom CUDA C kernels (`engine/cuda_kernels.cu`) loaded via `ctypes` Driver API + NVRTC with CUDA Graph single-token decode (`engine/cuda_backend.py`).
- Phase 8: Head-to-head benchmark harness against `llama.cpp` (`benchmarks/compare_llamacpp.py`).
- Packaging metadata (`[build-system]`, package data for `engine/cuda_kernels.cu`), MIT license, GitHub Actions CI, `CONTRIBUTING.md`, `.gitattributes`, and `--runslow` pytest marker support.
- Regression suite (`tests/test_hardening.py`).

### Fixed
- Prevented ChatML special-token injection in `BPETokenizer.apply_chat_template(..., tokenize=True)` by emitting control token IDs structurally and encoding message roles/contents with `encode_ordinary`.
- Rejected `NaN`, `+inf`, and all-`-inf` logits in `sample_next_token` while continuing to allow partial `-inf` masking.
- Rejected unsupported `config.json` settings (`tie_word_embeddings=False`, `hidden_act != "silu"`, `rope_scaling`, `use_sliding_window=True`, mismatched explicit `head_dim`) in `ModelConfig.from_dict`.
- Rejected duplicate JSON keys in safetensors headers and wrapped `BufferError` on `SafetensorsFile.close()` with `SafetensorsError`.
- Replaced `-1e38f` sentinels with IEEE-754 `-inf` (`__int_as_float((int)0xff800000u)`) in `argmax_f32_kernel` and `gqa_attention_kernel` (guarding `m_i == -inf` in online softmax) for headerless NVRTC compatibility.
- Decoupled `_free_logits_scratch()` from `_free_scratch()`, guarded `CudaBuffer.__del__`, added `GPUQwen2Model.generate()`, delegated `engine.generate.generate_timed()` to `model.generate_timed()` when available, and closed KV caches in `finally`.
- Reported `weight_load_ms=None` for `llama-bench` rows in `benchmarks/compare_llamacpp.py` instead of total subprocess wall time.
