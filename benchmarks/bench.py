"""Cross-phase benchmark harness for tracking tokens/sec, latency, RSS, and perplexity.

Phase 1 benchmarks safetensors mmap opening and full BF16 -> FP32 weight
materialization throughput. Phases 3-8 plug into ``run_generation_benchmark`` to
track prefill tok/s, decode tok/s, peak RSS, and perplexity deltas vs FP32.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes
import json
import os
import platform
import subprocess
import sys
import time
import tracemalloc
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmarks.eval_corpus import get_eval_token_ids
from engine.cuda_backend import (
    GPUKVCache,
    GPUPrecision,
    GPUQwen2Model,
    get_cuda_device_info,
    get_cuda_runtime,
)
from engine.download import DEFAULT_REPO_ID, ensure_model_downloaded
from engine.kv_cache import KVCache
from engine.model import Qwen2Model
from engine.quant import QuantizedQwen2Model, QuantPrecision, compute_perplexity
from engine.safetensors import SafetensorsFile
from engine.sampling import SamplingConfig, sample_next_token
from engine.tokenizer import BPETokenizer

DEFAULT_RESULTS_PATH = PROJECT_ROOT / "benchmarks" / "results.jsonl"


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.wintypes.DWORD),
        ("PageFaultCount", ctypes.wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_process_memory_mib() -> tuple[float, float]:
    """Return ``(current_rss_mib, peak_rss_mib)`` without external dependencies."""
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        kernel32.K32GetProcessMemoryInfo.argtypes = [
            ctypes.wintypes.HANDLE,
            ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
            ctypes.wintypes.DWORD,
        ]
        kernel32.K32GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        ok = kernel32.K32GetProcessMemoryInfo(
            handle, ctypes.byref(counters), counters.cb
        )
        if ok:
            mib = 1024 * 1024
            return (
                counters.WorkingSetSize / mib,
                counters.PeakWorkingSetSize / mib,
            )

    try:
        import resource  # type: ignore[import-not-found]

        usage = resource.getrusage(resource.RUSAGE_SELF)
        # macOS reports ru_maxrss in bytes, Linux in KiB.
        divisor = (1024 * 1024) if sys.platform == "darwin" else 1024
        peak_mib = usage.ru_maxrss / divisor
        return peak_mib, peak_mib
    except Exception:
        current, peak = tracemalloc.get_traced_memory() if tracemalloc.is_tracing() else (0, 0)
        mib = 1024 * 1024
        return current / mib, peak / mib


def get_child_peak_rss_mib(proc: subprocess.Popen[Any]) -> float | None:
    """Return peak working set (MiB) of a completed child process on Windows."""
    if sys.platform != "win32":
        return None
    handle_val = getattr(proc, "_handle", None)
    if not handle_val:
        return None
    counters = _PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(counters)
    kernel32 = ctypes.windll.kernel32
    kernel32.K32GetProcessMemoryInfo.argtypes = [
        ctypes.wintypes.HANDLE,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
        ctypes.wintypes.DWORD,
    ]
    kernel32.K32GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
    ok = kernel32.K32GetProcessMemoryInfo(
        ctypes.wintypes.HANDLE(int(handle_val)),
        ctypes.byref(counters),
        counters.cb,
    )
    if ok:
        return counters.PeakWorkingSetSize / (1024 * 1024)
    return None


def collect_hardware_info() -> dict[str, Any]:
    """Collect CPU, GPU, RAM, and Python runtime details."""
    gpu_name = "none"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        if out:
            gpu_name = out.splitlines()[0]
    except Exception:
        pass

    return {
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "logical_cores": os.cpu_count() or 0,
        "gpu": gpu_name,
        "python": platform.python_version(),
        "numpy": np.__version__,
    }


@dataclass(slots=True)
class BenchmarkResult:
    """Single benchmark measurement record persisted to ``results.jsonl``."""

    timestamp: str
    phase: str
    backend: str
    model: str
    precision: str
    prompt_tokens: int
    gen_tokens: int
    weight_load_ms: float | None
    load_bw_gbps: float | None
    prefill_ms: float | None
    prefill_tok_s: float | None
    decode_ms: float | None
    decode_tok_s: float | None
    total_tok_s: float | None
    weight_mem_mib: float
    peak_rss_mib: float
    perplexity: float | None = None
    ppl_delta_vs_fp32: float | None = None
    notes: str = ""
    hardware: dict[str, Any] | None = None
    vram_mib: float | None = None


def append_result(result: BenchmarkResult, path: Path = DEFAULT_RESULTS_PATH) -> None:
    """Append a benchmark record as a single JSON line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(result)) + "\n")


def load_results(path: Path = DEFAULT_RESULTS_PATH) -> list[BenchmarkResult]:
    """Load historical benchmark records from JSONL."""
    if not path.is_file():
        return []
    results: list[BenchmarkResult] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        data = json.loads(line)
        results.append(BenchmarkResult(**data))
    return results


def _fmt_opt(value: float | None, fmt: str = ".2f") -> str:
    return "-" if value is None else format(value, fmt)


def format_markdown_table(results: Sequence[BenchmarkResult]) -> str:
    """Render benchmark records as a Markdown table suitable for README.md."""
    headers = [
        "Phase",
        "Backend",
        "Precision",
        "Load (ms)",
        "Load BW (GB/s)",
        "Prefill (tok/s)",
        "Decode (tok/s)",
        "Total (tok/s)",
        "Weight (MiB)",
        "VRAM (MiB)",
        "Peak RSS (MiB)",
        "PPL",
        "PPL Delta",
        "Notes",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in results:
        row = [
            r.phase,
            r.backend,
            r.precision,
            _fmt_opt(r.weight_load_ms, ".1f"),
            _fmt_opt(r.load_bw_gbps, ".2f"),
            _fmt_opt(r.prefill_tok_s, ".2f"),
            _fmt_opt(r.decode_tok_s, ".2f"),
            _fmt_opt(r.total_tok_s, ".2f"),
            _fmt_opt(r.weight_mem_mib, ".2f"),
            _fmt_opt(r.vram_mib, ".1f"),
            _fmt_opt(r.peak_rss_mib, ".1f"),
            _fmt_opt(r.perplexity, ".3f"),
            _fmt_opt(r.ppl_delta_vs_fp32, "+.3f"),
            r.notes,
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def run_generation_benchmark(
    *,
    phase: str,
    backend_name: str,
    model_name: str,
    precision: str,
    load_fn: Callable[[], tuple[Any, float]],
    prefill_fn: Callable[[Any, Sequence[int]], tuple[int, Any]],
    decode_step_fn: Callable[[Any, int, Any], tuple[int, Any]],
    prompt_ids: Sequence[int],
    gen_tokens: int,
    warmup: int = 1,
    repeats: int = 3,
    perplexity: float | None = None,
    fp32_baseline_ppl: float | None = None,
    vram_mib: float | None = None,
    notes: str = "",
) -> BenchmarkResult:
    """Generic benchmark runner for Phases 3-8 inference implementations.

    ``load_fn()`` returns ``(model_state, weight_mem_mib)``.
    ``prefill_fn(model_state, prompt_ids)`` returns ``(first_token_id, kv_state)``.
    ``decode_step_fn(model_state, token_id, kv_state)`` returns ``(next_token_id, kv_state)``.
    """
    if gen_tokens <= 0:
        raise ValueError(f"gen_tokens must be positive, got {gen_tokens}")
    if repeats <= 0:
        raise ValueError(f"repeats must be positive, got {repeats}")

    t_load0 = time.perf_counter()
    model_state, weight_mem_mib = load_fn()
    weight_load_ms = (time.perf_counter() - t_load0) * 1000.0

    for _ in range(warmup):
        tok, kv_state = prefill_fn(model_state, prompt_ids)
        for _ in range(max(0, gen_tokens - 1)):
            tok, kv_state = decode_step_fn(model_state, tok, kv_state)

    prefill_times: list[float] = []
    decode_times: list[float] = []
    total_times: list[float] = []

    for _ in range(repeats):
        t0 = time.perf_counter()
        tok, kv_state = prefill_fn(model_state, prompt_ids)
        t1 = time.perf_counter()
        for _ in range(max(0, gen_tokens - 1)):
            tok, kv_state = decode_step_fn(model_state, tok, kv_state)
        t2 = time.perf_counter()

        prefill_times.append(t1 - t0)
        decode_times.append(t2 - t1)
        total_times.append(t2 - t0)

    median_prefill_s = float(np.median(prefill_times))
    median_decode_s = float(np.median(decode_times))
    median_total_s = float(np.median(total_times))

    prompt_len = len(prompt_ids)
    prefill_tok_s = prompt_len / median_prefill_s if median_prefill_s > 0 else None
    decode_steps = max(0, gen_tokens - 1)
    decode_tok_s = (
        decode_steps / median_decode_s if (decode_steps > 0 and median_decode_s > 0) else None
    )
    total_tok_s = gen_tokens / median_total_s if median_total_s > 0 else None

    _, peak_rss_mib = get_process_memory_mib()
    ppl_delta = (
        (perplexity - fp32_baseline_ppl)
        if (perplexity is not None and fp32_baseline_ppl is not None)
        else None
    )

    return BenchmarkResult(
        timestamp=datetime.now(UTC).isoformat(timespec="seconds"),
        phase=phase,
        backend=backend_name,
        model=model_name,
        precision=precision,
        prompt_tokens=prompt_len,
        gen_tokens=gen_tokens,
        weight_load_ms=weight_load_ms,
        load_bw_gbps=None,
        prefill_ms=median_prefill_s * 1000.0,
        prefill_tok_s=prefill_tok_s,
        decode_ms=median_decode_s * 1000.0,
        decode_tok_s=decode_tok_s,
        total_tok_s=total_tok_s,
        weight_mem_mib=weight_mem_mib,
        peak_rss_mib=peak_rss_mib,
        perplexity=perplexity,
        ppl_delta_vs_fp32=ppl_delta,
        notes=notes,
        hardware=collect_hardware_info(),
        vram_mib=vram_mib,
    )


def run_phase1_loader_benchmark(
    model_dir: Path,
    model_name: str = DEFAULT_REPO_ID,
    repeats: int = 3,
) -> list[BenchmarkResult]:
    """Benchmark Phase 1 safetensors mmap open and full BF16 -> FP32 materialization."""
    safetensors_path = model_dir / "model.safetensors"
    hw = collect_hardware_info()
    now = datetime.now(UTC).isoformat(timespec="seconds")

    # 1. Measure mmap open + JSON header parse & validation.
    open_times_s: list[float] = []
    bf16_data_bytes = 0
    for _ in range(repeats):
        t0 = time.perf_counter()
        with SafetensorsFile(safetensors_path) as sf:
            bf16_data_bytes = sf.file_size - sf.data_start
        t1 = time.perf_counter()
        open_times_s.append(t1 - t0)

    median_open_ms = float(np.median(open_times_s)) * 1000.0
    _, peak_rss_open_mib = get_process_memory_mib()
    mmap_result = BenchmarkResult(
        timestamp=now,
        phase="phase1_mmap",
        backend="numpy_mmap",
        model=model_name,
        precision="bf16_raw",
        prompt_tokens=0,
        gen_tokens=0,
        weight_load_ms=median_open_ms,
        load_bw_gbps=None,
        prefill_ms=None,
        prefill_tok_s=None,
        decode_ms=None,
        decode_tok_s=None,
        total_tok_s=None,
        weight_mem_mib=bf16_data_bytes / (1024 * 1024),
        peak_rss_mib=peak_rss_open_mib,
        notes="Parse JSON header + validate 290 offsets + mmap",
        hardware=hw,
    )

    # 2. Measure full 290-tensor BF16 -> FP32 materialization (read + write throughput).
    mat_times_s: list[float] = []
    fp32_total_bytes = 0
    for _ in range(repeats):
        t0 = time.perf_counter()
        weights: dict[str, np.ndarray] = {}
        with SafetensorsFile(safetensors_path) as sf:
            for name in sf.keys():  # noqa: SIM118
                weights[name] = sf.get_tensor(name, dtype=np.float32)
        t1 = time.perf_counter()
        fp32_total_bytes = sum(arr.nbytes for arr in weights.values())
        mat_times_s.append(t1 - t0)
        del weights

    median_mat_s = float(np.median(mat_times_s))
    # Effective memory bandwidth = BF16 bytes read + FP32 bytes written.
    total_bytes_moved = bf16_data_bytes + fp32_total_bytes
    bw_gbps = (total_bytes_moved / 1e9) / median_mat_s if median_mat_s > 0 else 0.0
    _, peak_rss_mat_mib = get_process_memory_mib()

    mat_result = BenchmarkResult(
        timestamp=now,
        phase="phase1_fp32_load",
        backend="numpy_cpu",
        model=model_name,
        precision="fp32",
        prompt_tokens=0,
        gen_tokens=0,
        weight_load_ms=median_mat_s * 1000.0,
        load_bw_gbps=bw_gbps,
        prefill_ms=None,
        prefill_tok_s=None,
        decode_ms=None,
        decode_tok_s=None,
        total_tok_s=None,
        weight_mem_mib=fp32_total_bytes / (1024 * 1024),
        peak_rss_mib=peak_rss_mat_mib,
        notes="Materialize all 290 BF16 tensors to FP32 (BW = R+W)",
        hardware=hw,
    )

    return [mmap_result, mat_result]


def run_phase2_tokenizer_benchmark(
    model_dir: Path,
    model_name: str = DEFAULT_REPO_ID,
    repeats: int = 3,
) -> list[BenchmarkResult]:
    """Benchmark Phase 2 pure-Python BPE tokenizer load, encode, and decode throughput."""
    hw = collect_hardware_info()
    now = datetime.now(UTC).isoformat(timespec="seconds")

    # 1. Measure cold/warm tokenizer.json load + regex compilation.
    load_times_s: list[float] = []
    tok: BPETokenizer | None = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        tok = BPETokenizer.from_pretrained(model_dir)
        t1 = time.perf_counter()
        load_times_s.append(t1 - t0)
    assert tok is not None
    median_load_ms = float(np.median(load_times_s)) * 1000.0

    # 2. Build a multi-thousand-token mixed corpus (ChatML, code, prose, multilingual, emojis).
    sample_segments = [
        "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n",
        "<|im_start|>user\nWrite a CUDA kernel for matrix multiplication and explain shared-memory tiling. 🚀<|im_end|>\n",
        "def matmul_tile(a, b):\n    # Compute C = A @ B in FP32 without external libraries\n    return [[sum(x * y for x, y in zip(row, col)) for col in zip(*b)] for row in a]\n",
        "你好世界！这是一个从零开始的 Qwen2.5-0.5B-Instruct 推理引擎测试。Don't stop until 100% verified! 1234567890.\n",
    ]
    bench_texts = sample_segments * 60

    # Warmup once to populate BPE word cache as in realistic inference workloads.
    warm_ids: list[list[int]] = [tok.encode(s) for s in bench_texts]
    for ids in warm_ids:
        tok.decode(ids)

    encode_times_s: list[float] = []
    decode_times_s: list[float] = []
    total_tokens = sum(len(ids) for ids in warm_ids)
    for _ in range(repeats):
        t0 = time.perf_counter()
        encoded_batch = [tok.encode(s) for s in bench_texts]
        t1 = time.perf_counter()
        for ids in encoded_batch:
            tok.decode(ids)
        t2 = time.perf_counter()
        encode_times_s.append(t1 - t0)
        decode_times_s.append(t2 - t1)

    median_enc_s = float(np.median(encode_times_s))
    median_dec_s = float(np.median(decode_times_s))
    encode_tok_s = total_tokens / median_enc_s if median_enc_s > 0 else 0.0
    decode_tok_s = total_tokens / median_dec_s if median_dec_s > 0 else 0.0
    _, peak_rss_mib = get_process_memory_mib()

    return [
        BenchmarkResult(
            timestamp=now,
            phase="phase2_bpe_tokenizer",
            backend="python_stdlib",
            model=model_name,
            precision="utf8_bpe",
            prompt_tokens=total_tokens,
            gen_tokens=total_tokens,
            weight_load_ms=median_load_ms,
            load_bw_gbps=None,
            prefill_ms=median_enc_s * 1000.0,
            prefill_tok_s=encode_tok_s,
            decode_ms=median_dec_s * 1000.0,
            decode_tok_s=decode_tok_s,
            total_tok_s=total_tokens / (median_enc_s + median_dec_s),
            weight_mem_mib=0.0,
            peak_rss_mib=peak_rss_mib,
            notes=(
                f"Pure-stdlib BPE encode/decode throughput ({total_tokens:,} tokens; "
                "Prefill=encode, Decode=decode)"
            ),
            hardware=hw,
        )
    ]


def run_phase3_naive_benchmark(
    model_dir: Path,
    model_name: str = DEFAULT_REPO_ID,
    gen_tokens: int = 32,
) -> list[BenchmarkResult]:
    """Benchmark Phase 3 naive FP32 greedy generation (no KV cache)."""
    tok = BPETokenizer.from_pretrained(model_dir)
    prompt_ids = tok.apply_chat_template(
        [{"role": "user", "content": "Explain what a KV cache is."}],
        add_generation_prompt=True,
        tokenize=True,
    )
    assert isinstance(prompt_ids, list)

    def load_fn() -> tuple[Qwen2Model, float]:
        model = Qwen2Model.from_pretrained(model_dir)
        return model, model.weights.nbytes / (1024 * 1024)

    def prefill_fn(model: Qwen2Model, ids: Sequence[int]) -> tuple[int, list[int]]:
        logits = model.forward(ids, last_only=True)
        tok_id = int(np.argmax(logits[-1]))
        return tok_id, list(ids) + [tok_id]

    def decode_step_fn(
        model: Qwen2Model, _tok_id: int, seq: list[int]
    ) -> tuple[int, list[int]]:
        logits = model.forward(seq, last_only=True)
        next_id = int(np.argmax(logits[-1]))
        return next_id, seq + [next_id]

    return [
        run_generation_benchmark(
            phase="phase3_naive_fp32",
            backend_name="numpy_cpu",
            model_name=model_name,
            precision="fp32",
            load_fn=load_fn,
            prefill_fn=prefill_fn,
            decode_step_fn=decode_step_fn,
            prompt_ids=prompt_ids,
            gen_tokens=gen_tokens,
            warmup=0,
            repeats=1,
            notes="No KV cache; full-sequence recompute per token; greedy",
        )
    ]


def run_phase4_kv_cache_benchmark(
    model_dir: Path,
    model_name: str = DEFAULT_REPO_ID,
    gen_tokens: int = 32,
    warmup: int = 1,
    repeats: int = 3,
    results_path: Path = DEFAULT_RESULTS_PATH,
) -> list[BenchmarkResult]:
    """Benchmark Phase 4 FP32 greedy generation with 7:1 GQA KV cache."""
    tok = BPETokenizer.from_pretrained(model_dir)
    prompt_ids = tok.apply_chat_template(
        [{"role": "user", "content": "Explain what a KV cache is."}],
        add_generation_prompt=True,
        tokenize=True,
    )
    assert isinstance(prompt_ids, list)

    def load_fn() -> tuple[Qwen2Model, float]:
        model = Qwen2Model.from_pretrained(model_dir)
        return model, model.weights.nbytes / (1024 * 1024)

    def prefill_fn(model: Qwen2Model, ids: Sequence[int]) -> tuple[int, KVCache]:
        kv_cache = model.create_kv_cache(max_seq_len=len(ids) + gen_tokens)
        logits = model.forward(ids, last_only=True, kv_cache=kv_cache)
        tok_id = int(np.argmax(logits[-1]))
        return tok_id, kv_cache

    def decode_step_fn(
        model: Qwen2Model, tok_id: int, kv_cache: KVCache
    ) -> tuple[int, KVCache]:
        logits = model.forward([tok_id], last_only=True, kv_cache=kv_cache)
        next_id = int(np.argmax(logits[-1]))
        return next_id, kv_cache

    res = run_generation_benchmark(
        phase="phase4_kv_cache_fp32",
        backend_name="numpy_cpu",
        model_name=model_name,
        precision="fp32",
        load_fn=load_fn,
        prefill_fn=prefill_fn,
        decode_step_fn=decode_step_fn,
        prompt_ids=prompt_ids,
        gen_tokens=gen_tokens,
        warmup=warmup,
        repeats=repeats,
        notes="7:1 GQA KV cache (24 KiB/tok); greedy",
    )

    phase3_decode = [
        r.decode_tok_s
        for r in load_results(results_path)
        if r.phase == "phase3_naive_fp32" and r.decode_tok_s
    ]
    if phase3_decode and res.decode_tok_s:
        speedup = res.decode_tok_s / phase3_decode[-1]
        res.notes = (
            f"7:1 GQA KV cache (24 KiB/tok); greedy; "
            f"{speedup:.1f}x decode speedup vs Phase 3"
        )

    return [res]


def run_phase5_sampling_benchmark(
    model_dir: Path,
    model_name: str = DEFAULT_REPO_ID,
    gen_tokens: int = 32,
    warmup: int = 1,
    repeats: int = 3,
) -> list[BenchmarkResult]:
    """Benchmark Phase 5 FP32 KV-cached generation with temperature/top-k/top-p/rep sampling."""
    tok = BPETokenizer.from_pretrained(model_dir)
    prompt_ids = tok.apply_chat_template(
        [{"role": "user", "content": "Explain what a KV cache is."}],
        add_generation_prompt=True,
        tokenize=True,
    )
    assert isinstance(prompt_ids, list)
    sampling = SamplingConfig(
        temperature=0.7, top_k=40, top_p=0.9, repetition_penalty=1.05, seed=42
    )

    def load_fn() -> tuple[Qwen2Model, float]:
        model = Qwen2Model.from_pretrained(model_dir)
        return model, model.weights.nbytes / (1024 * 1024)

    def prefill_fn(
        model: Qwen2Model, ids: Sequence[int]
    ) -> tuple[int, tuple[KVCache, np.random.Generator, set[int]]]:
        rng = np.random.default_rng(sampling.seed)
        seen: set[int] = {int(t) for t in ids}
        kv_cache = model.create_kv_cache(max_seq_len=len(ids) + gen_tokens)
        logits = model.forward(ids, last_only=True, kv_cache=kv_cache)
        tok_id = sample_next_token(
            logits[-1], sampling, rng=rng, seen_token_ids=seen
        )
        seen.add(tok_id)
        return tok_id, (kv_cache, rng, seen)

    def decode_step_fn(
        model: Qwen2Model,
        tok_id: int,
        state: tuple[KVCache, np.random.Generator, set[int]],
    ) -> tuple[int, tuple[KVCache, np.random.Generator, set[int]]]:
        kv_cache, rng, seen = state
        logits = model.forward([tok_id], last_only=True, kv_cache=kv_cache)
        next_id = sample_next_token(
            logits[-1], sampling, rng=rng, seen_token_ids=seen
        )
        seen.add(next_id)
        return next_id, state

    return [
        run_generation_benchmark(
            phase="phase5_sampling_fp32",
            backend_name="numpy_cpu",
            model_name=model_name,
            precision="fp32",
            load_fn=load_fn,
            prefill_fn=prefill_fn,
            decode_step_fn=decode_step_fn,
            prompt_ids=prompt_ids,
            gen_tokens=gen_tokens,
            warmup=warmup,
            repeats=repeats,
            notes="7:1 GQA KV cache; temp=0.7, top_k=40, top_p=0.9, rep=1.05, seed=42",
        )
    ]


def _worker_phase6_fp32_ppl(model_dir: Path) -> float:
    tok = BPETokenizer.from_pretrained(model_dir)
    eval_ids = get_eval_token_ids(tok)
    fp32_model = Qwen2Model.from_pretrained(model_dir)
    ppl = compute_perplexity(fp32_model, eval_ids)
    del fp32_model
    return ppl


def _worker_phase6_quant(
    model_dir: Path,
    model_name: str,
    precision: QuantPrecision,
    fp32_ppl: float,
    gen_tokens: int = 32,
    warmup: int = 1,
    repeats: int = 3,
) -> BenchmarkResult:
    tok = BPETokenizer.from_pretrained(model_dir)
    prompt_ids = tok.apply_chat_template(
        [{"role": "user", "content": "Explain what a KV cache is."}],
        add_generation_prompt=True,
        tokenize=True,
    )
    assert isinstance(prompt_ids, list)
    eval_ids = get_eval_token_ids(tok)

    phase_tag = f"phase6_{precision}_cpu"
    note_prefix = (
        "INT8 per-channel weights + INT8 embed; greedy"
        if precision == "int8"
        else "INT4 group=64 packed weights + INT8 embed; greedy"
    )

    q_model = QuantizedQwen2Model.from_pretrained(model_dir, precision=precision)
    ppl = compute_perplexity(q_model, eval_ids)
    del q_model

    def _load() -> tuple[QuantizedQwen2Model, float]:
        m = QuantizedQwen2Model.from_pretrained(model_dir, precision=precision)
        return m, m.weights.nbytes / (1024 * 1024)

    def prefill_fn(m: QuantizedQwen2Model, ids: Sequence[int]) -> tuple[int, KVCache]:
        kv_cache = m.create_kv_cache(max_seq_len=len(ids) + gen_tokens)
        logits = m.forward(ids, last_only=True, kv_cache=kv_cache)
        return int(np.argmax(logits[-1])), kv_cache

    def decode_step_fn(
        m: QuantizedQwen2Model, tok_id: int, kv_cache: KVCache
    ) -> tuple[int, KVCache]:
        logits = m.forward([tok_id], last_only=True, kv_cache=kv_cache)
        return int(np.argmax(logits[-1])), kv_cache

    return run_generation_benchmark(
        phase=phase_tag,
        backend_name="numpy_cpu",
        model_name=model_name,
        precision=precision,
        load_fn=_load,
        prefill_fn=prefill_fn,
        decode_step_fn=decode_step_fn,
        prompt_ids=prompt_ids,
        gen_tokens=gen_tokens,
        warmup=warmup,
        repeats=repeats,
        perplexity=ppl,
        fp32_baseline_ppl=fp32_ppl,
        notes=f"{note_prefix}; FP32_PPL={fp32_ppl:.3f} ({len(eval_ids)} eval tok)",
    )


def _worker_phase7_gpu(
    model_dir: Path,
    model_name: str,
    precision: GPUPrecision,
    fp32_ppl: float | None = None,
    gen_tokens: int = 32,
    warmup: int = 3,
    repeats: int = 5,
) -> BenchmarkResult:
    tok = BPETokenizer.from_pretrained(model_dir)
    prompt_ids = tok.apply_chat_template(
        [{"role": "user", "content": "Explain what a KV cache is."}],
        add_generation_prompt=True,
        tokenize=True,
    )
    assert isinstance(prompt_ids, list)
    eval_ids = get_eval_token_ids(tok)
    gpu_info = get_cuda_device_info()

    greedy_cfg = SamplingConfig(temperature=0.0)
    rng = np.random.default_rng(0)
    prompt_arr = np.asarray(prompt_ids, dtype=np.int32)
    step_arr = np.empty((1,), dtype=np.int32)

    notes_map: dict[GPUPrecision, tuple[str, str]] = {
        "fp32": (
            "phase7_cuda_fp32",
            "Custom CUDA Graph + kernels (GEMV/GEMM/Flash-GQA)",
        ),
        "int8": (
            "phase7_cuda_int8",
            "Custom CUDA Graph + INT8 GEMV/GEMM + INT8 embed",
        ),
        "int4": (
            "phase7_cuda_int4",
            "Custom CUDA Graph + vectorized INT4 group=64 GEMV/GEMM + INT8 embed",
        ),
    }
    phase_tag, note_prefix = notes_map[precision]

    rt = get_cuda_runtime()
    rt.reset_peak_memory_stats()
    holder: dict[str, Any] = {}

    def _load() -> tuple[tuple[GPUQwen2Model, GPUKVCache], float]:
        gm = GPUQwen2Model.from_pretrained(model_dir, precision=precision)
        kv = gm.create_kv_cache(max_seq_len=len(prompt_ids) + gen_tokens)
        holder["model"] = gm
        holder["kv"] = kv
        return (gm, kv), gm.weights_nbytes / (1024 * 1024)

    def prefill_fn(
        state: tuple[GPUQwen2Model, GPUKVCache], _ids: Sequence[int]
    ) -> tuple[int, tuple[GPUQwen2Model, GPUKVCache]]:
        gm, kv = state
        kv.reset()
        tok_id = gm.sample_next_from_device(prompt_arr, kv, greedy_cfg, rng)
        return tok_id, state

    def decode_step_fn(
        state: tuple[GPUQwen2Model, GPUKVCache],
        tok_id: int,
        _kv_state: tuple[GPUQwen2Model, GPUKVCache],
    ) -> tuple[int, tuple[GPUQwen2Model, GPUKVCache]]:
        gm, kv = state
        step_arr[0] = tok_id
        next_id = gm.sample_next_from_device(step_arr, kv, greedy_cfg, rng)
        return next_id, state

    res = run_generation_benchmark(
        phase=phase_tag,
        backend_name="cuda_ctypes",
        model_name=model_name,
        precision=precision,
        load_fn=_load,
        prefill_fn=prefill_fn,
        decode_step_fn=decode_step_fn,
        prompt_ids=prompt_ids,
        gen_tokens=gen_tokens,
        warmup=warmup,
        repeats=repeats,
        notes=f"{note_prefix}; {gpu_info['name']}; greedy",
    )
    gen_peak_vram_mib = rt.peak_allocated_bytes / (1024 * 1024)

    gm_loaded: GPUQwen2Model = holder["model"]
    kv_loaded: GPUKVCache = holder["kv"]
    kv_loaded.close()
    ppl = compute_perplexity(gm_loaded, eval_ids)
    gm_loaded.close()
    holder.clear()

    base_ppl = ppl if fp32_ppl is None else fp32_ppl
    res.vram_mib = gen_peak_vram_mib
    res.perplexity = ppl
    res.ppl_delta_vs_fp32 = ppl - base_ppl
    return res


def _run_bench_worker(
    worker_name: str,
    *,
    model_dir: Path,
    model_name: str,
    repeats: int,
    warmup: int | None = None,
    fp32_ppl: float | None = None,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--_worker",
        worker_name,
        "--model-dir",
        str(model_dir),
        "--repo-id",
        model_name,
        "--repeats",
        str(repeats),
    ]
    if warmup is not None:
        cmd.extend(["--_warmup", str(warmup)])
    if fp32_ppl is not None:
        cmd.extend(["--_fp32-ppl", repr(fp32_ppl)])
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    last_line = proc.stdout.strip().splitlines()[-1]
    return json.loads(last_line)


def run_phase6_quant_benchmark(
    model_dir: Path,
    model_name: str = DEFAULT_REPO_ID,
    gen_tokens: int = 32,
    warmup: int = 1,
    repeats: int = 3,
) -> list[BenchmarkResult]:
    """Benchmark Phase 6 INT8 and INT4 CPU inference in isolated subprocesses."""
    del gen_tokens
    fp32_payload = _run_bench_worker(
        "phase6_fp32_ppl",
        model_dir=model_dir,
        model_name=model_name,
        repeats=repeats,
    )
    fp32_ppl = float(fp32_payload["fp32_ppl"])

    results: list[BenchmarkResult] = []
    for worker_name in ("phase6_int8", "phase6_int4"):
        payload = _run_bench_worker(
            worker_name,
            model_dir=model_dir,
            model_name=model_name,
            repeats=repeats,
            warmup=warmup,
            fp32_ppl=fp32_ppl,
        )
        results.append(BenchmarkResult(**payload))
    return results


def run_phase7_gpu_benchmark(
    model_dir: Path,
    model_name: str = DEFAULT_REPO_ID,
    gen_tokens: int = 32,
    warmup: int = 3,
    repeats: int = 5,
) -> list[BenchmarkResult]:
    """Benchmark Phase 7 custom CUDA C kernels (FP32, INT8, INT4) in isolated subprocesses."""
    del gen_tokens
    results: list[BenchmarkResult] = []
    fp32_ppl: float | None = None
    for worker_name in ("phase7_fp32", "phase7_int8", "phase7_int4"):
        payload = _run_bench_worker(
            worker_name,
            model_dir=model_dir,
            model_name=model_name,
            repeats=repeats,
            warmup=warmup,
            fp32_ppl=fp32_ppl,
        )
        res = BenchmarkResult(**payload)
        if fp32_ppl is None and res.perplexity is not None:
            fp32_ppl = res.perplexity
        results.append(res)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cross-phase LLM inference engine benchmark suite."
    )
    parser.add_argument(
        "--phase",
        choices=("1", "2", "3", "4", "5", "6", "7", "8", "all"),
        default="8",
        help="Which implemented phase(s) to benchmark.",
    )
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="Hugging Face repo ID.")
    parser.add_argument("--model-dir", default=None, help="Optional local model directory.")
    parser.add_argument("--repeats", type=int, default=3, help="Timed repeats per benchmark.")
    parser.add_argument(
        "--results-path",
        type=Path,
        default=DEFAULT_RESULTS_PATH,
        help="Path to JSONL benchmark history.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Run benchmarks without appending to results.jsonl.",
    )
    parser.add_argument(
        "--history",
        action="store_true",
        help="Print stored benchmark history table without running new benchmarks.",
    )
    parser.add_argument(
        "--_worker",
        choices=(
            "phase6_fp32_ppl",
            "phase6_int8",
            "phase6_int4",
            "phase7_fp32",
            "phase7_int8",
            "phase7_int4",
        ),
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--_warmup", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_fp32-ppl", type=float, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._worker is not None:
        model_dir = ensure_model_downloaded(repo_id=args.repo_id, model_dir=args.model_dir)
        if args._worker == "phase6_fp32_ppl":
            print(json.dumps({"fp32_ppl": _worker_phase6_fp32_ppl(model_dir)}))
        elif args._worker in ("phase6_int8", "phase6_int4"):
            prec: QuantPrecision = "int8" if args._worker == "phase6_int8" else "int4"
            if args._fp32_ppl is None:
                raise SystemExit("--_fp32-ppl is required for phase6 worker")
            res = _worker_phase6_quant(
                model_dir,
                args.repo_id,
                prec,
                args._fp32_ppl,
                warmup=args._warmup if args._warmup is not None else 1,
                repeats=args.repeats,
            )
            print(json.dumps(asdict(res)))
        else:
            gprec: GPUPrecision = (
                "fp32"
                if args._worker == "phase7_fp32"
                else ("int8" if args._worker == "phase7_int8" else "int4")
            )
            res = _worker_phase7_gpu(
                model_dir,
                args.repo_id,
                gprec,
                fp32_ppl=args._fp32_ppl,
                warmup=args._warmup if args._warmup is not None else 3,
                repeats=args.repeats,
            )
            print(json.dumps(asdict(res)))
        return

    if args.history:
        history = load_results(args.results_path)
        if not history:
            print(f"No benchmark results recorded yet at {args.results_path}")
            return
        print(format_markdown_table(history))
        return

    model_dir = ensure_model_downloaded(repo_id=args.repo_id, model_dir=args.model_dir)
    new_results: list[BenchmarkResult] = []
    if args.phase in ("1", "all"):
        new_results.extend(
            run_phase1_loader_benchmark(
                model_dir=model_dir,
                model_name=args.repo_id,
                repeats=args.repeats,
            )
        )
    if args.phase in ("2", "all"):
        new_results.extend(
            run_phase2_tokenizer_benchmark(
                model_dir=model_dir,
                model_name=args.repo_id,
                repeats=args.repeats,
            )
        )
    if args.phase in ("3", "all"):
        new_results.extend(
            run_phase3_naive_benchmark(
                model_dir=model_dir,
                model_name=args.repo_id,
            )
        )
    if args.phase in ("4", "all"):
        new_results.extend(
            run_phase4_kv_cache_benchmark(
                model_dir=model_dir,
                model_name=args.repo_id,
                repeats=args.repeats,
                results_path=args.results_path,
            )
        )
    if args.phase in ("5", "all"):
        new_results.extend(
            run_phase5_sampling_benchmark(
                model_dir=model_dir,
                model_name=args.repo_id,
                repeats=args.repeats,
            )
        )
    if args.phase in ("6", "all"):
        new_results.extend(
            run_phase6_quant_benchmark(
                model_dir=model_dir,
                model_name=args.repo_id,
                repeats=args.repeats,
            )
        )
    if args.phase in ("7", "all"):
        new_results.extend(
            run_phase7_gpu_benchmark(
                model_dir=model_dir,
                model_name=args.repo_id,
                repeats=max(args.repeats, 5),
            )
        )
    if args.phase in ("8", "all"):
        from benchmarks.compare_llamacpp import run_llamacpp_comparison_records

        new_results.extend(
            run_llamacpp_comparison_records(
                model_dir=model_dir,
                model_name=args.repo_id,
                repeats=args.repeats,
            )
        )

    if not args.no_save:
        for res in new_results:
            append_result(res, path=args.results_path)

    print("Latest benchmark results:")
    print(format_markdown_table(new_results))
    if not args.no_save:
        print(f"\nSaved {len(new_results)} record(s) to {args.results_path}")


if __name__ == "__main__":
    main()
