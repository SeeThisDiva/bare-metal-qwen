"""Phase 8 head-to-head benchmark: from-scratch engine vs llama.cpp (CPU & CUDA)."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import hf_hub_download

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmarks.bench import (
    DEFAULT_RESULTS_PATH,
    BenchmarkResult,
    append_result,
    collect_hardware_info,
    format_markdown_table,
    get_child_peak_rss_mib,
    load_results,
)
from engine.cuda_backend import GPUPrecision, GPUQwen2Model, is_cuda_available
from engine.download import DEFAULT_REPO_ID, ensure_model_downloaded
from engine.sampling import SamplingConfig
from engine.tokenizer import BPETokenizer

GGUF_REPO_ID = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
GGUF_FILES: dict[str, str] = {
    "fp16": "qwen2.5-0.5b-instruct-fp16.gguf",
    "q8_0": "qwen2.5-0.5b-instruct-q8_0.gguf",
    "q4_0": "qwen2.5-0.5b-instruct-q4_0.gguf",
    "q4_k_m": "qwen2.5-0.5b-instruct-q4_k_m.gguf",
}
DEFAULT_LLAMA_DIR = PROJECT_ROOT / "tools" / "llama.cpp"


def find_llama_binary(name: str, llama_dir: Path | None = None) -> Path:
    """Locate a llama.cpp binary (e.g. ``llama-bench``) in ``tools/llama.cpp`` or PATH."""
    base = llama_dir if llama_dir is not None else DEFAULT_LLAMA_DIR
    candidates = [
        base / f"{name}.exe",
        base / name,
    ]
    for c in candidates:
        if c.is_file():
            return c
    on_path = shutil.which(name) or shutil.which(f"{name}.exe")
    if on_path:
        return Path(on_path)
    raise FileNotFoundError(
        f"Could not find '{name}' in '{base}' or on PATH."
    )


def ensure_gguf_downloaded(variant: str) -> Path:
    """Download an official Qwen2.5-0.5B-Instruct GGUF into the local HF cache."""
    if variant not in GGUF_FILES:
        raise ValueError(f"Unknown GGUF variant {variant!r}; expected one of {tuple(GGUF_FILES)}.")
    return Path(hf_hub_download(repo_id=GGUF_REPO_ID, filename=GGUF_FILES[variant]))


def run_llama_bench(
    llama_bench_exe: Path,
    gguf_path: Path,
    *,
    n_prompt: int,
    n_gen: int,
    ngl: int,
    repeats: int = 3,
) -> tuple[float | None, float | None, float, str, float | None]:
    """Run ``llama-bench -o json`` and return ``(prefill_tok_s, decode_tok_s, weight_mib, backend_desc, child_peak_rss_mib)``."""
    cmd = [
        str(llama_bench_exe),
        "-m",
        str(gguf_path),
        "-p",
        str(n_prompt),
        "-n",
        str(n_gen),
        "-ngl",
        str(ngl),
        "-r",
        str(repeats),
        "-o",
        "json",
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        raw, _ = proc.communicate(timeout=180)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        raise
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd, output=raw)
    child_peak_rss_mib = get_child_peak_rss_mib(proc)
    entries = json.loads(raw)
    prefill_ts: float | None = None
    decode_ts: float | None = None
    weight_mib = gguf_path.stat().st_size / (1024 * 1024)
    backends = "CUDA" if ngl > 0 else "CPU"
    for row in entries:
        if row.get("model_size"):
            weight_mib = float(row["model_size"]) / (1024 * 1024)
        if row.get("backends"):
            backends = str(row["backends"])
        if int(row.get("n_prompt", 0)) > 0 and int(row.get("n_gen", 0)) == 0:
            prefill_ts = float(row["avg_ts"])
        elif int(row.get("n_gen", 0)) > 0 and int(row.get("n_prompt", 0)) == 0:
            decode_ts = float(row["avg_ts"])
    return prefill_ts, decode_ts, weight_mib, backends, child_peak_rss_mib


def run_llamacpp_comparison_records(
    *,
    model_dir: Path,
    model_name: str = DEFAULT_REPO_ID,
    llama_dir: Path | None = None,
    n_prompt: int | None = None,
    n_gen: int = 32,
    repeats: int = 3,
) -> list[BenchmarkResult]:
    """Run llama.cpp CPU & CUDA benchmarks and return ``BenchmarkResult`` rows."""
    llama_bench = find_llama_binary("llama-bench", llama_dir=llama_dir)
    if n_prompt is None:
        tok = BPETokenizer.from_pretrained(model_dir)
        prompt_ids = tok.apply_chat_template(
            [{"role": "user", "content": "Explain what a KV cache is."}],
            add_generation_prompt=True,
            tokenize=True,
        )
        assert isinstance(prompt_ids, list)
        n_prompt = len(prompt_ids)
    hw = collect_hardware_info()
    now = datetime.now(UTC).isoformat(timespec="seconds")

    configs: list[tuple[str, str, int, str]] = [
        ("phase8_llamacpp_cpu_q8_0", "q8_0", 0, "llama.cpp CPU (-ngl 0)"),
        ("phase8_llamacpp_cpu_q4_0", "q4_0", 0, "llama.cpp CPU (-ngl 0)"),
    ]
    if is_cuda_available():
        configs.extend(
            [
                ("phase8_llamacpp_cuda_fp16", "fp16", 99, "llama.cpp CUDA (-ngl 99)"),
                ("phase8_llamacpp_cuda_q8_0", "q8_0", 99, "llama.cpp CUDA (-ngl 99)"),
                ("phase8_llamacpp_cuda_q4_0", "q4_0", 99, "llama.cpp CUDA (-ngl 99)"),
                ("phase8_llamacpp_cuda_q4_k_m", "q4_k_m", 99, "llama.cpp CUDA (-ngl 99)"),
            ]
        )

    results: list[BenchmarkResult] = []
    for phase_tag, variant, ngl, desc in configs:
        gguf_path = ensure_gguf_downloaded(variant)
        prefill_ts, decode_ts, weight_mib, backends_str, child_peak_rss = run_llama_bench(
            llama_bench,
            gguf_path,
            n_prompt=n_prompt,
            n_gen=n_gen,
            ngl=ngl,
            repeats=repeats,
        )
        prefill_ms = (n_prompt / prefill_ts * 1000.0) if prefill_ts else None
        decode_ms = (n_gen / decode_ts * 1000.0) if decode_ts else None
        total_tok_s = (
            n_gen / ((prefill_ms or 0.0) / 1000.0 + (decode_ms or 0.0) / 1000.0)
            if (prefill_ms is not None and decode_ms is not None)
            else decode_ts
        )
        results.append(
            BenchmarkResult(
                timestamp=now,
                phase=phase_tag,
                backend="llamacpp_cuda" if ngl > 0 else "llamacpp_cpu",
                model=model_name,
                precision=variant,
                prompt_tokens=n_prompt,
                gen_tokens=n_gen,
                weight_load_ms=None,
                load_bw_gbps=None,
                prefill_ms=prefill_ms,
                prefill_tok_s=prefill_ts,
                decode_ms=decode_ms,
                decode_tok_s=decode_ts,
                total_tok_s=total_tok_s,
                weight_mem_mib=weight_mib,
                peak_rss_mib=child_peak_rss if child_peak_rss is not None else 0.0,
                notes=f"{desc} ({backends_str}); p={n_prompt}, n={n_gen}",
                hardware=hw,
            )
        )
    return results


def measure_steady_state_128_comparison(
    model_dir: Path,
    llama_dir: Path | None = None,
    n_gen: int = 128,
) -> list[dict[str, Any]]:
    """Compare steady-state 128-token CUDA generation between our engine and llama.cpp."""
    tok = BPETokenizer.from_pretrained(model_dir)
    prompt_ids = tok.apply_chat_template(
        [{"role": "user", "content": "Explain what a KV cache is."}],
        add_generation_prompt=True,
        tokenize=True,
    )
    assert isinstance(prompt_ids, list)
    n_prompt = len(prompt_ids)

    llama_bench = find_llama_binary("llama-bench", llama_dir=llama_dir)
    summary_rows: list[dict[str, Any]] = []

    pairs: list[tuple[GPUPrecision, str]] = [
        ("fp32", "fp16"),
        ("int8", "q8_0"),
        ("int4", "q4_0"),
    ]
    for our_prec, gguf_var in pairs:
        with GPUQwen2Model.from_pretrained(model_dir, precision=our_prec) as gm:
            # Warmup twice so the GPU boosts into P0 clocks before 3 timed repeats.
            for _ in range(2):
                _ = gm.generate_timed(
                    prompt_ids,
                    max_new_tokens=n_gen,
                    sampling=SamplingConfig(temperature=0.0),
                    eos_token_ids=(),
                )
            prefill_rates: list[float] = []
            decode_rates: list[float] = []
            for _ in range(3):
                r = gm.generate_timed(
                    prompt_ids,
                    max_new_tokens=n_gen,
                    sampling=SamplingConfig(temperature=0.0),
                    eos_token_ids=(),
                )
                prefill_rates.append(n_prompt / r.prefill_s)
                decode_rates.append((n_gen - 1) / r.decode_s)
            our_prefill = float(np.median(prefill_rates))
            our_decode = float(np.median(decode_rates))
            our_mib = gm.weights_nbytes / (1024 * 1024)

        gguf_path = ensure_gguf_downloaded(gguf_var)
        llama_pf, llama_dc, llama_mib, _, _ = run_llama_bench(
            llama_bench,
            gguf_path,
            n_prompt=n_prompt,
            n_gen=n_gen,
            ngl=99,
            repeats=3,
        )
        pct_decode = (100.0 * our_decode / llama_dc) if llama_dc else 0.0
        summary_rows.append(
            {
                "our_precision": our_prec,
                "our_mib": our_mib,
                "our_prefill": our_prefill,
                "our_decode": our_decode,
                "llama_variant": gguf_var,
                "llama_mib": llama_mib,
                "llama_prefill": llama_pf,
                "llama_decode": llama_dc,
                "pct_of_llamacpp_decode": pct_decode,
            }
        )
    return summary_rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Phase 8 head-to-head comparison vs llama.cpp."
    )
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="Hugging Face repo ID.")
    parser.add_argument("--model-dir", default=None, help="Optional local model directory.")
    parser.add_argument("--llama-dir", type=Path, default=DEFAULT_LLAMA_DIR, help="Path to llama.cpp binaries.")
    parser.add_argument("--repeats", type=int, default=3, help="Repeats per benchmark.")
    parser.add_argument("--no-save", action="store_true", help="Do not append to results.jsonl.")
    args = parser.parse_args()

    model_dir = ensure_model_downloaded(repo_id=args.repo_id, model_dir=args.model_dir)
    records = run_llamacpp_comparison_records(
        model_dir=model_dir,
        model_name=args.repo_id,
        llama_dir=args.llama_dir,
        n_prompt=None,
        n_gen=32,
        repeats=args.repeats,
    )
    if not args.no_save:
        for rec in records:
            append_result(rec, path=DEFAULT_RESULTS_PATH)

    n_p = records[0].prompt_tokens if records else 37
    print(f"=== llama.cpp Benchmark Rows (p={n_p}, n=32) ===")
    print(format_markdown_table(records))

    if is_cuda_available():
        rows = measure_steady_state_128_comparison(
            model_dir=model_dir, llama_dir=args.llama_dir, n_gen=128
        )
        print(f"\n=== Steady-State CUDA Comparison (p={n_p}, n=128) ===")
        print("| Ours (Prec / MiB) | Ours Prefill | Ours Decode | llama.cpp (Var / MiB) | llama.cpp Prefill | llama.cpp Decode | % of llama.cpp Decode |")
        print("| --- | --- | --- | --- | --- | --- | --- |")
        for r in rows:
            print(
                f"| {r['our_precision']} ({r['our_mib']:.1f} MiB) | "
                f"{r['our_prefill']:.1f} tok/s | {r['our_decode']:.1f} tok/s | "
                f"{r['llama_variant']} ({r['llama_mib']:.1f} MiB) | "
                f"{(r['llama_prefill'] or 0.0):.1f} tok/s | {(r['llama_decode'] or 0.0):.1f} tok/s | "
                f"{r['pct_of_llamacpp_decode']:.1f}% |"
            )

    all_history = load_results(DEFAULT_RESULTS_PATH)
    print(f"\nTotal benchmark records in {DEFAULT_RESULTS_PATH}: {len(all_history)}")


if __name__ == "__main__":
    main()
