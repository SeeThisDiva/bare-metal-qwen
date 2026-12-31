# Contributing

Thank you for your interest in `qwen-inference-engine`!

## Setup

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
# Optional, for custom CUDA kernels:
python -m pip install -e ".[cuda]"
```

## Engine Purity Rule

Code inside `engine/` must only import Python standard library modules (including `ctypes`) and `numpy` (plus `huggingface_hub` solely inside `engine/download.py`). Reference libraries (`torch`, `transformers`, `safetensors`, `tokenizers`, `ml_dtypes`, `llama_cpp`, `cupy`) belong strictly in `tests/`. `tests/test_phase1_safetensors.py::test_engine_zero_forbidden_imports` enforces this automatically.

## Checks

Before opening a pull request:

```bash
ruff check .
mypy
pytest -q            # fast suite (skips @pytest.mark.slow; GPU auto-skipped without CUDA)
pytest -q --runslow  # full verification suite (~12 min)
```

Note that fast tests download `Qwen/Qwen2.5-0.5B-Instruct` (~1 GB) on first run via `huggingface_hub` and cache it locally.
