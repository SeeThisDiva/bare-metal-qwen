"""Tests for the cross-phase benchmark harness."""

from __future__ import annotations

from pathlib import Path

from benchmarks.bench import (
    DEFAULT_RESULTS_PATH,
    append_result,
    format_markdown_table,
    get_process_memory_mib,
    load_results,
    run_generation_benchmark,
)


def test_generation_benchmark_harness_and_persistence(tmp_path: Path) -> None:
    """Verify run_generation_benchmark metrics, JSONL persistence, and Markdown rendering."""

    def load_fn() -> tuple[dict[str, int], float]:
        return {"step": 0}, 942.29

    def prefill_fn(state: dict[str, int], prompt_ids: list[int]) -> tuple[int, int]:
        return (prompt_ids[-1] + 1) % 100, len(prompt_ids)

    def decode_step_fn(
        state: dict[str, int], token_id: int, kv_pos: int
    ) -> tuple[int, int]:
        return (token_id + 1) % 100, kv_pos + 1

    result = run_generation_benchmark(
        phase="phase_test",
        backend_name="dummy_cpu",
        model_name="Qwen/Qwen2.5-0.5B-Instruct",
        precision="fp32",
        load_fn=load_fn,
        prefill_fn=prefill_fn,
        decode_step_fn=decode_step_fn,
        prompt_ids=[1, 2, 3, 4, 5],
        gen_tokens=8,
        warmup=1,
        repeats=2,
        perplexity=14.25,
        fp32_baseline_ppl=14.0,
        vram_mib=636.0,
        notes="harness self-test",
    )

    assert result.prompt_tokens == 5
    assert result.gen_tokens == 8
    assert result.weight_mem_mib == 942.29
    assert result.vram_mib == 636.0
    assert result.prefill_tok_s is not None and result.prefill_tok_s > 0
    assert result.decode_tok_s is not None and result.decode_tok_s > 0
    assert result.total_tok_s is not None and result.total_tok_s > 0
    assert result.ppl_delta_vs_fp32 == 0.25

    rss_curr, rss_peak = get_process_memory_mib()
    assert rss_curr > 0 and rss_peak >= rss_curr

    jsonl_path = tmp_path / "results.jsonl"
    append_result(result, path=jsonl_path)
    # Verify backward compatibility when older JSONL rows omit vram_mib.
    legacy_line = (
        '{"timestamp": "2026-01-01T00:00:00+00:00", "phase": "legacy", "backend": "cpu", '
        '"model": "m", "precision": "fp32", "prompt_tokens": 1, "gen_tokens": 1, '
        '"weight_load_ms": 1.0, "load_bw_gbps": null, "prefill_ms": null, "prefill_tok_s": null, '
        '"decode_ms": null, "decode_tok_s": null, "total_tok_s": null, "weight_mem_mib": 10.0, '
        '"peak_rss_mib": 20.0}\n'
    )
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(legacy_line)

    loaded = load_results(jsonl_path)
    assert len(loaded) == 2
    assert loaded[0].phase == "phase_test"
    assert loaded[0].vram_mib == 636.0
    assert loaded[1].phase == "legacy"
    assert loaded[1].vram_mib is None

    table = format_markdown_table(loaded)
    assert "| Phase |" in table
    assert "VRAM (MiB)" in table
    assert "636.0" in table
    assert "phase_test" in table
    assert "+0.250" in table


def test_persisted_results_jsonl_schema_and_markdown() -> None:
    """Verify persisted benchmarks/results.jsonl parses cleanly across all recorded phases."""
    if not DEFAULT_RESULTS_PATH.is_file():
        return
    history = load_results(DEFAULT_RESULTS_PATH)
    assert len(history) >= 1
    table = format_markdown_table(history)
    assert "| Phase |" in table
    phases = {r.phase for r in history}
    for expected in (
        "phase1_mmap",
        "phase2_bpe_tokenizer",
        "phase3_naive_fp32",
        "phase4_kv_cache_fp32",
        "phase6_int8_cpu",
        "phase7_cuda_int4",
    ):
        assert expected in phases, f"Missing expected benchmark phase {expected!r}"
