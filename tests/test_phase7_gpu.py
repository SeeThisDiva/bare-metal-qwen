"""Phase 7 verification tests: hand-written CUDA C kernels & GPUQwen2Model parity."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import pytest

from benchmarks.eval_corpus import get_eval_token_ids
from engine.cuda_backend import (
    GPUQwen2Model,
    get_cuda_device_info,
    get_cuda_runtime,
    is_cuda_available,
)
from engine.download import ensure_model_downloaded
from engine.generate import greedy_generate
from engine.model import Qwen2Model, rms_norm, silu
from engine.quant import (
    QuantizedQwen2Model,
    compute_perplexity,
    quantize_int4_groupwise,
    quantize_int8_per_channel,
)
from engine.sampling import SamplingConfig
from engine.tokenizer import BPETokenizer

pytestmark = pytest.mark.skipif(
    not is_cuda_available(), reason="CUDA GPU / NVRTC not available on this host"
)


@pytest.fixture(scope="module")
def model_dir() -> Path:
    return ensure_model_downloaded()


@pytest.fixture(scope="module")
def tokenizer(model_dir: Path) -> BPETokenizer:
    return BPETokenizer.from_pretrained(model_dir)


@pytest.mark.gpu
def test_cuda_kernels_unit_parity() -> None:
    """Verify individual CUDA kernels (RMSNorm, SwiGLU, GEMV/GEMM FP32/INT8/INT4, argmax)."""
    rt = get_cuda_runtime()
    info = get_cuda_device_info()
    print(f"\n[CUDA device] {info['name']} (CC {info['compute_capability']}, {info['vram_mib']:.0f} MiB)")

    rng = np.random.default_rng(77)

    # 1. RMSNorm kernel.
    x = rng.normal(0.0, 1.0, size=(5, 896)).astype(np.float32)
    w_norm = rng.uniform(0.5, 1.5, size=(896,)).astype(np.float32)
    d_x = rt.upload(x)
    d_w = rt.upload(w_norm)
    d_out = rt.alloc(x.nbytes)
    rt.launch(
        "rms_norm_kernel",
        (5, 1, 1),
        (256, 1, 1),
        (d_x.c_ptr, d_w.c_ptr, d_out.c_ptr, ctypes.c_int(5), ctypes.c_int(896), ctypes.c_float(1e-6)),
    )
    rt.synchronize()
    gpu_norm = rt.copy_dtoh(d_out, x.shape, np.float32)
    cpu_norm = rms_norm(x, w_norm, 1e-6)
    assert np.max(np.abs(gpu_norm - cpu_norm)) <= 1e-5
    d_x.free(); d_w.free(); d_out.free()

    # 2. SwiGLU kernel.
    g = rng.normal(0.0, 2.0, size=(4, 256)).astype(np.float32)
    u = rng.normal(0.0, 1.0, size=(4, 256)).astype(np.float32)
    d_g = rt.upload(g); d_u = rt.upload(u); d_sw = rt.alloc(g.nbytes)
    rt.launch(
        "swiglu_kernel",
        ((g.size + 255) // 256, 1, 1),
        (256, 1, 1),
        (d_g.c_ptr, d_u.c_ptr, d_sw.c_ptr, ctypes.c_int(g.size)),
    )
    rt.synchronize()
    gpu_sw = rt.copy_dtoh(d_sw, g.shape, np.float32)
    cpu_sw = silu(g) * u
    assert np.max(np.abs(gpu_sw - cpu_sw)) <= 1e-5
    d_g.free(); d_u.free(); d_sw.free()

    # 3. GEMV (M=1) & GEMM (M=7) across FP32, INT8, INT4.
    N, K = 64, 256
    W = rng.normal(0.0, 0.2, size=(N, K)).astype(np.float32)
    B = rng.normal(0.0, 0.05, size=(N,)).astype(np.float32)
    X_1 = rng.normal(0.0, 1.0, size=(1, K)).astype(np.float32)
    X_m = rng.normal(0.0, 1.0, size=(7, K)).astype(np.float32)

    q8 = quantize_int8_per_channel(W, bias=B)
    q4 = quantize_int4_groupwise(W, bias=B, group_size=64)

    d_X1 = rt.upload(X_1); d_Xm = rt.upload(X_m); d_B = rt.upload(B)
    d_Y1 = rt.alloc(N * 4); d_Ym = rt.alloc(7 * N * 4)

    # FP32
    d_Wf = rt.upload(W)
    rt.launch("gemv_f32_kernel", ((N + 7) // 8, 1, 1), (256, 1, 1), (d_X1.c_ptr, d_Wf.c_ptr, d_B.c_ptr, d_Y1.c_ptr, ctypes.c_int(N), ctypes.c_int(K)))
    rt.launch("gemm_f32_kernel", ((N + 15) // 16, (7 + 15) // 16, 1), (16, 16, 1), (d_Xm.c_ptr, d_Wf.c_ptr, d_B.c_ptr, d_Ym.c_ptr, ctypes.c_int(7), ctypes.c_int(N), ctypes.c_int(K)))
    rt.synchronize()
    assert np.max(np.abs(rt.copy_dtoh(d_Y1, (1, N), np.float32) - (X_1 @ W.T + B))) <= 1e-4
    assert np.max(np.abs(rt.copy_dtoh(d_Ym, (7, N), np.float32) - (X_m @ W.T + B))) <= 1e-4
    d_Wf.free()

    # INT8
    d_Q8 = rt.upload(q8.q); d_S8 = rt.upload(q8.scales)
    rt.launch("gemv_int8_kernel", ((N + 7) // 8, 1, 1), (256, 1, 1), (d_X1.c_ptr, d_Q8.c_ptr, d_S8.c_ptr, d_B.c_ptr, d_Y1.c_ptr, ctypes.c_int(N), ctypes.c_int(K)))
    rt.launch("gemm_int8_kernel", ((N + 15) // 16, (7 + 15) // 16, 1), (16, 16, 1), (d_Xm.c_ptr, d_Q8.c_ptr, d_S8.c_ptr, d_B.c_ptr, d_Ym.c_ptr, ctypes.c_int(7), ctypes.c_int(N), ctypes.c_int(K)))
    rt.synchronize()
    assert np.max(np.abs(rt.copy_dtoh(d_Y1, (1, N), np.float32) - q8.matmul(X_1))) <= 1e-4
    assert np.max(np.abs(rt.copy_dtoh(d_Ym, (7, N), np.float32) - q8.matmul(X_m))) <= 1e-4
    d_Q8.free(); d_S8.free()

    # INT4
    d_Q4 = rt.upload(q4.packed); d_S4 = rt.upload(q4.scales)
    rt.launch("gemv_int4_kernel", ((N + 7) // 8, 1, 1), (256, 1, 1), (d_X1.c_ptr, d_Q4.c_ptr, d_S4.c_ptr, d_B.c_ptr, d_Y1.c_ptr, ctypes.c_int(N), ctypes.c_int(K), ctypes.c_int(64)))
    rt.launch("gemm_int4_kernel", ((N + 15) // 16, (7 + 15) // 16, 1), (16, 16, 1), (d_Xm.c_ptr, d_Q4.c_ptr, d_S4.c_ptr, d_B.c_ptr, d_Ym.c_ptr, ctypes.c_int(7), ctypes.c_int(N), ctypes.c_int(K), ctypes.c_int(64)))
    rt.synchronize()
    assert np.max(np.abs(rt.copy_dtoh(d_Y1, (1, N), np.float32) - q4.matmul(X_1))) <= 1e-4
    assert np.max(np.abs(rt.copy_dtoh(d_Ym, (7, N), np.float32) - q4.matmul(X_m))) <= 1e-4
    d_Q4.free(); d_S4.free()

    # 4. Argmax kernel over 151,936 logits.
    logits = rng.normal(0.0, 5.0, size=(151_936,)).astype(np.float32)
    logits[98765] = 42.5
    d_lg = rt.upload(logits)
    d_idx = rt.alloc(4)
    rt.launch("argmax_f32_kernel", (1, 1, 1), (256, 1, 1), (d_lg.c_ptr, d_idx.c_ptr, ctypes.c_int(logits.size)))
    rt.synchronize()
    assert int(rt.copy_dtoh(d_idx, (1,), np.int32)[0]) == 98765
    d_lg.free(); d_idx.free(); d_X1.free(); d_Xm.free(); d_B.free(); d_Y1.free(); d_Ym.free()


@pytest.mark.gpu
@pytest.mark.slow
def test_gpu_fp32_matches_cpu_logits_and_greedy(
    model_dir: Path,
    tokenizer: BPETokenizer,
) -> None:
    """Verify full 24-layer GPU FP32 logits (<= 1e-3) and greedy generation vs CPU FP32."""
    chat_q = tokenizer.apply_chat_template(
        [{"role": "user", "content": "What is the capital of France?"}],
        add_generation_prompt=True,
        tokenize=True,
    )
    assert isinstance(chat_q, list)
    prompts = [
        ("short", tokenizer.encode("Hello")),
        ("chatml", chat_q),
        ("multilingual_emoji", tokenizer.encode("你好世界！Bonjour! 🚀")),
    ]

    cpu_model = Qwen2Model.from_pretrained(model_dir)
    cpu_ref_logits = {label: cpu_model.forward(ids) for label, ids in prompts}
    cpu_greedy = greedy_generate(cpu_model, chat_q, max_new_tokens=32)
    del cpu_model

    with GPUQwen2Model.from_pretrained(model_dir, precision="fp32") as gpu_model:
        assert gpu_model._d_logits is not None
        assert gpu_model._d_logits.nbytes == gpu_model.cfg.vocab_size * 4
        assert get_cuda_runtime().allocated_bytes > 0
        for label, ids in prompts:
            gpu_logits = gpu_model.forward(ids)
            diff = float(np.max(np.abs(gpu_logits - cpu_ref_logits[label])))
            print(f"\n[GPU FP32 vs CPU] {label} (T={len(ids)}): max_abs_diff={diff:.6e}")
            assert diff <= 1e-3
            assert np.array_equal(
                np.argmax(gpu_logits, axis=-1),
                np.argmax(cpu_ref_logits[label], axis=-1),
            )

        gpu_res = gpu_model.generate_timed(chat_q, max_new_tokens=32)
        assert gpu_res.token_ids == cpu_greedy

        # Seeded sampling reproducibility on GPU.
        s1 = gpu_model.generate_timed(
            chat_q,
            max_new_tokens=16,
            sampling=SamplingConfig(temperature=0.8, top_k=40, top_p=0.9, seed=1234),
        ).token_ids
        s2 = gpu_model.generate_timed(
            chat_q,
            max_new_tokens=16,
            sampling=SamplingConfig(temperature=0.8, top_k=40, top_p=0.9, seed=1234),
        ).token_ids
        assert s1 == s2


@pytest.mark.gpu
@pytest.mark.slow
def test_gpu_int8_and_int4_match_cpu_quantized(
    model_dir: Path,
    tokenizer: BPETokenizer,
) -> None:
    """Verify GPU INT8 and INT4 models match CPU quantized logits, greedy IDs, and PPL."""
    eval_ids = get_eval_token_ids(tokenizer, max_tokens=200)
    chat_q = tokenizer.apply_chat_template(
        [{"role": "user", "content": "What is the capital of France?"}],
        add_generation_prompt=True,
        tokenize=True,
    )
    assert isinstance(chat_q, list)

    for prec in ("int8", "int4"):
        cpu_q = QuantizedQwen2Model.from_pretrained(model_dir, precision=prec)
        cpu_logits = cpu_q.forward(chat_q)
        cpu_gen = greedy_generate(cpu_q, chat_q, max_new_tokens=24)
        cpu_ppl = compute_perplexity(cpu_q, eval_ids)
        del cpu_q

        with GPUQwen2Model.from_pretrained(model_dir, precision=prec) as gpu_q:
            gpu_logits = gpu_q.forward(chat_q)
            diff = float(np.max(np.abs(gpu_logits - cpu_logits)))
            gpu_gen = gpu_q.generate_timed(chat_q, max_new_tokens=24).token_ids
            gpu_ppl = compute_perplexity(gpu_q, eval_ids)
            print(
                f"\n[GPU {prec.upper()} vs CPU] max_abs_diff={diff:.6e} | "
                f"CPU_PPL={cpu_ppl:.3f}, GPU_PPL={gpu_ppl:.3f}"
            )
            assert diff <= 1e-3
            assert np.array_equal(
                np.argmax(gpu_logits, axis=-1), np.argmax(cpu_logits, axis=-1)
            )
            assert gpu_gen == cpu_gen
            assert abs(gpu_ppl - cpu_ppl) < 1e-2
