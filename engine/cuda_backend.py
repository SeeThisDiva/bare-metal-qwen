"""Pure-ctypes CUDA Driver API + NVRTC GPU inference backend for Qwen2.5-0.5B-Instruct."""

from __future__ import annotations

import ctypes
import glob
import itertools
import math
import os
import sys
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from engine.config import ModelConfig
from engine.generate import DEFAULT_EOS_TOKEN_IDS, GenerationResult
from engine.model import load_qwen2_weights
from engine.quant import (
    QuantizedLinearInt4,
    QuantizedLinearInt8,
    load_quantized_qwen2_weights,
)
from engine.sampling import SamplingConfig, sample_next_token

GPUPrecision = Literal["fp32", "int8", "int4"]

_CU_DEV_ATTR_MULTIPROCESSOR_COUNT = 16
_CU_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR = 75
_CU_DEV_ATTR_COMPUTE_CAPABILITY_MINOR = 76
_KERNELS_PATH = Path(__file__).resolve().with_name("cuda_kernels.cu")


class CudaError(RuntimeError):
    """Raised when a CUDA Driver API or NVRTC call fails."""


def _find_nvrtc_dll() -> Path | None:
    """Locate NVRTC shared library installed via ``nvidia-cuda-nvrtc`` or CUDA Toolkit."""
    search_roots: list[Path] = []
    for entry in sys.path:
        if entry:
            p = Path(entry) / "nvidia"
            if p.is_dir():
                search_roots.append(p)
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        search_roots.append(Path(cuda_path))
    if sys.platform.startswith("linux"):
        for fallback in (Path("/usr/local/cuda"), Path("/usr/lib/x86_64-linux-gnu")):
            if fallback.is_dir():
                search_roots.append(fallback)

    patterns = ("nvrtc64_*.dll",) if sys.platform == "win32" else ("libnvrtc.so*",)
    for root in search_roots:
        for pattern in patterns:
            for hit in sorted(root.rglob(pattern), reverse=True):
                if hit.is_file():
                    return hit
    return None


class CudaRuntime:
    """Thin ``ctypes`` wrapper over the CUDA Driver API and NVRTC."""

    def __init__(self) -> None:
        if sys.platform == "win32":
            nvrtc_path = _find_nvrtc_dll()
            if nvrtc_path is None:
                raise CudaError(
                    "Could not locate nvrtc64_*.dll. Install via: pip install nvidia-cuda-nvrtc"
                )
            nvrtc_dir = str(nvrtc_path.parent)
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(nvrtc_dir)
            os.environ["PATH"] = nvrtc_dir + os.pathsep + os.environ.get("PATH", "")
            for builtin_dll in glob.glob(os.path.join(nvrtc_dir, "nvrtc-builtins64_*.dll")):
                ctypes.WinDLL(builtin_dll)
            try:
                self._nvcuda = ctypes.WinDLL("nvcuda.dll")
            except OSError as exc:
                raise CudaError(f"Failed to load nvcuda.dll: {exc}") from exc
            self._nvrtc = ctypes.WinDLL(str(nvrtc_path))
        elif sys.platform.startswith("linux"):
            nvrtc_path = _find_nvrtc_dll()
            if nvrtc_path is None:
                raise CudaError(
                    "Could not locate libnvrtc.so. Install via: pip install nvidia-cuda-nvrtc"
                )
            nvrtc_dir = str(nvrtc_path.parent)
            for builtin_so in sorted(glob.glob(os.path.join(nvrtc_dir, "libnvrtc-builtins.so*"))):
                ctypes.CDLL(builtin_so, mode=ctypes.RTLD_GLOBAL)
            try:
                self._nvcuda = ctypes.CDLL("libcuda.so.1")
            except OSError as exc:
                raise CudaError(f"Failed to load libcuda.so.1: {exc}") from exc
            self._nvrtc = ctypes.CDLL(str(nvrtc_path), mode=ctypes.RTLD_GLOBAL)
        else:
            raise CudaError(
                f"CUDA Driver wrapper supports Windows and Linux, got platform {sys.platform!r}."
            )

        self._allocated_bytes: int = 0
        self._peak_allocated_bytes: int = 0

        self._bind_signatures()
        self._check_cu(self._nvcuda.cuInit(0), "cuInit")

        count = ctypes.c_int(0)
        self._check_cu(self._nvcuda.cuDeviceGetCount(ctypes.byref(count)), "cuDeviceGetCount")
        if count.value < 1:
            raise CudaError("No CUDA-capable GPU devices detected.")

        dev = ctypes.c_int(0)
        self._check_cu(self._nvcuda.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
        self.device = dev.value

        ctx = ctypes.c_void_p()
        self._check_cu(
            self._nvcuda.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), self.device),
            "cuDevicePrimaryCtxRetain",
        )
        self._check_cu(self._nvcuda.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
        self.context = ctx

        name_buf = ctypes.create_string_buffer(256)
        self._check_cu(
            self._nvcuda.cuDeviceGetName(name_buf, 256, self.device), "cuDeviceGetName"
        )
        self.device_name = name_buf.value.decode("utf-8", errors="replace")

        maj = ctypes.c_int(0)
        min_ = ctypes.c_int(0)
        mp_count = ctypes.c_int(0)
        total_mem = ctypes.c_size_t(0)
        self._check_cu(
            self._nvcuda.cuDeviceGetAttribute(
                ctypes.byref(maj), _CU_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR, self.device
            ),
            "cuDeviceGetAttribute(major)",
        )
        self._check_cu(
            self._nvcuda.cuDeviceGetAttribute(
                ctypes.byref(min_), _CU_DEV_ATTR_COMPUTE_CAPABILITY_MINOR, self.device
            ),
            "cuDeviceGetAttribute(minor)",
        )
        self._check_cu(
            self._nvcuda.cuDeviceGetAttribute(
                ctypes.byref(mp_count), _CU_DEV_ATTR_MULTIPROCESSOR_COUNT, self.device
            ),
            "cuDeviceGetAttribute(sm_count)",
        )
        self._check_cu(
            self._nvcuda.cuDeviceTotalMem_v2(ctypes.byref(total_mem), self.device),
            "cuDeviceTotalMem_v2",
        )
        self.compute_capability = (maj.value, min_.value)
        self.sm_count = mp_count.value
        self.total_mem_bytes = total_mem.value

        self._module, self._kernels = self._compile_and_load_kernels()

    def _bind_signatures(self) -> None:
        cu = self._nvcuda
        cu.cuInit.argtypes = [ctypes.c_uint]
        cu.cuInit.restype = ctypes.c_int
        cu.cuGetErrorName.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        cu.cuGetErrorName.restype = ctypes.c_int
        cu.cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
        cu.cuDeviceGetCount.restype = ctypes.c_int
        cu.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        cu.cuDeviceGet.restype = ctypes.c_int
        cu.cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        cu.cuDeviceGetName.restype = ctypes.c_int
        cu.cuDeviceGetAttribute.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
        ]
        cu.cuDeviceGetAttribute.restype = ctypes.c_int
        cu.cuDeviceTotalMem_v2.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.c_int]
        cu.cuDeviceTotalMem_v2.restype = ctypes.c_int
        cu.cuDevicePrimaryCtxRetain.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
        ]
        cu.cuDevicePrimaryCtxRetain.restype = ctypes.c_int
        cu.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
        cu.cuCtxSetCurrent.restype = ctypes.c_int
        cu.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        cu.cuMemAlloc_v2.restype = ctypes.c_int
        cu.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        cu.cuMemFree_v2.restype = ctypes.c_int
        cu.cuMemGetInfo_v2.argtypes = [
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        cu.cuMemGetInfo_v2.restype = ctypes.c_int
        cu.cuMemcpyHtoD_v2.argtypes = [
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        cu.cuMemcpyHtoD_v2.restype = ctypes.c_int
        cu.cuMemcpyDtoH_v2.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_size_t,
        ]
        cu.cuMemcpyDtoH_v2.restype = ctypes.c_int
        cu.cuMemcpyHtoDAsync_v2.argtypes = [
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        cu.cuMemcpyHtoDAsync_v2.restype = ctypes.c_int
        cu.cuMemcpyDtoHAsync_v2.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        cu.cuMemcpyDtoHAsync_v2.restype = ctypes.c_int
        cu.cuStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
        cu.cuStreamCreate.restype = ctypes.c_int
        cu.cuStreamDestroy_v2.argtypes = [ctypes.c_void_p]
        cu.cuStreamDestroy_v2.restype = ctypes.c_int
        cu.cuStreamSynchronize.argtypes = [ctypes.c_void_p]
        cu.cuStreamSynchronize.restype = ctypes.c_int
        cu.cuStreamBeginCapture_v2.argtypes = [ctypes.c_void_p, ctypes.c_int]
        cu.cuStreamBeginCapture_v2.restype = ctypes.c_int
        cu.cuStreamEndCapture.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        cu.cuStreamEndCapture.restype = ctypes.c_int
        cu.cuGraphInstantiateWithFlags.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_uint64,
        ]
        cu.cuGraphInstantiateWithFlags.restype = ctypes.c_int
        cu.cuGraphLaunch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        cu.cuGraphLaunch.restype = ctypes.c_int
        cu.cuGraphExecDestroy.argtypes = [ctypes.c_void_p]
        cu.cuGraphExecDestroy.restype = ctypes.c_int
        cu.cuGraphDestroy.argtypes = [ctypes.c_void_p]
        cu.cuGraphDestroy.restype = ctypes.c_int
        cu.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        cu.cuModuleLoadData.restype = ctypes.c_int
        cu.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        cu.cuModuleGetFunction.restype = ctypes.c_int
        cu.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        cu.cuLaunchKernel.restype = ctypes.c_int
        cu.cuCtxSynchronize.argtypes = []
        cu.cuCtxSynchronize.restype = ctypes.c_int

        nv = self._nvrtc
        nv.nvrtcCreateProgram.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        nv.nvrtcCreateProgram.restype = ctypes.c_int
        nv.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        nv.nvrtcDestroyProgram.restype = ctypes.c_int
        nv.nvrtcCompileProgram.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
        ]
        nv.nvrtcCompileProgram.restype = ctypes.c_int
        nv.nvrtcGetProgramLogSize.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        nv.nvrtcGetProgramLogSize.restype = ctypes.c_int
        nv.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        nv.nvrtcGetProgramLog.restype = ctypes.c_int
        nv.nvrtcGetPTXSize.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        nv.nvrtcGetPTXSize.restype = ctypes.c_int
        nv.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        nv.nvrtcGetPTX.restype = ctypes.c_int

    def _check_cu(self, code: int, op: str) -> None:
        if code != 0:
            err_ptr = ctypes.c_char_p()
            self._nvcuda.cuGetErrorName(code, ctypes.byref(err_ptr))
            name = err_ptr.value.decode("utf-8", errors="replace") if err_ptr.value else str(code)
            raise CudaError(f"{op} failed with {name} (code={code}).")

    def _compile_and_load_kernels(self) -> tuple[ctypes.c_void_p, dict[str, ctypes.c_void_p]]:
        src_bytes = _KERNELS_PATH.read_text(encoding="utf-8").encode("utf-8")
        prog = ctypes.c_void_p()
        rc = self._nvrtc.nvrtcCreateProgram(
            ctypes.byref(prog), src_bytes, b"cuda_kernels.cu", 0, None, None
        )
        if rc != 0:
            raise CudaError(f"nvrtcCreateProgram failed with code {rc}.")

        try:
            arch = f"--gpu-architecture=compute_{self.compute_capability[0]}{self.compute_capability[1]}".encode()
            opts = (ctypes.c_char_p * 1)(arch)
            compile_rc = self._nvrtc.nvrtcCompileProgram(prog, 1, opts)

            log_size = ctypes.c_size_t(0)
            self._nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_size))
            log_text = ""
            if log_size.value > 1:
                buf = ctypes.create_string_buffer(log_size.value)
                self._nvrtc.nvrtcGetProgramLog(prog, buf)
                log_text = buf.value.decode("utf-8", errors="replace")
            if compile_rc != 0:
                raise CudaError(
                    f"nvrtcCompileProgram failed (code={compile_rc}):\n{log_text}"
                )

            ptx_size = ctypes.c_size_t(0)
            self._nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_size))
            ptx_buf = ctypes.create_string_buffer(ptx_size.value)
            self._nvrtc.nvrtcGetPTX(prog, ptx_buf)
        finally:
            self._nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

        module = ctypes.c_void_p()
        self._check_cu(
            self._nvcuda.cuModuleLoadData(ctypes.byref(module), ptx_buf),
            "cuModuleLoadData",
        )

        kernel_names = (
            "embed_lookup_f32_kernel",
            "embed_lookup_int8_kernel",
            "rms_norm_kernel",
            "gemv_f32_kernel",
            "gemv_int8_kernel",
            "gemv_int4_kernel",
            "gemm_f32_kernel",
            "gemm_int8_kernel",
            "gemm_int4_kernel",
            "rope_and_kv_write_kernel",
            "gqa_attention_kernel",
            "swiglu_kernel",
            "residual_add_kernel",
            "argmax_f32_kernel",
        )
        kernels: dict[str, ctypes.c_void_p] = {}
        for kname in kernel_names:
            fn = ctypes.c_void_p()
            self._check_cu(
                self._nvcuda.cuModuleGetFunction(
                    ctypes.byref(fn), module, kname.encode("ascii")
                ),
                f"cuModuleGetFunction({kname})",
            )
            kernels[kname] = fn
        return module, kernels

    @property
    def allocated_bytes(self) -> int:
        """Bytes currently allocated via ``CudaRuntime.alloc``."""
        return self._allocated_bytes

    @property
    def peak_allocated_bytes(self) -> int:
        """Peak bytes allocated via ``CudaRuntime.alloc`` since creation or reset."""
        return self._peak_allocated_bytes

    def reset_peak_memory_stats(self) -> None:
        """Reset ``peak_allocated_bytes`` to the current ``allocated_bytes``."""
        self._peak_allocated_bytes = self._allocated_bytes

    def mem_get_info(self) -> tuple[int, int]:
        """Return ``(free_bytes, total_bytes)`` reported by ``cuMemGetInfo_v2``."""
        free_b = ctypes.c_size_t(0)
        total_b = ctypes.c_size_t(0)
        self._check_cu(
            self._nvcuda.cuMemGetInfo_v2(ctypes.byref(free_b), ctypes.byref(total_b)),
            "cuMemGetInfo_v2",
        )
        return int(free_b.value), int(total_b.value)

    def alloc(self, nbytes: int) -> CudaBuffer:
        """Allocate ``nbytes`` of GPU device memory."""
        alloc_bytes = max(4, int(nbytes))
        ptr = ctypes.c_uint64(0)
        self._check_cu(
            self._nvcuda.cuMemAlloc_v2(ctypes.byref(ptr), alloc_bytes),
            f"cuMemAlloc_v2({alloc_bytes})",
        )
        self._allocated_bytes += alloc_bytes
        self._peak_allocated_bytes = max(self._peak_allocated_bytes, self._allocated_bytes)
        return CudaBuffer(self, ptr.value, alloc_bytes)

    def upload(self, arr: np.ndarray) -> CudaBuffer:
        """Upload a NumPy array into a newly allocated contiguous device buffer."""
        contig = np.ascontiguousarray(arr)
        buf = self.alloc(contig.nbytes)
        if contig.nbytes > 0:
            self._check_cu(
                self._nvcuda.cuMemcpyHtoD_v2(
                    buf.ptr, ctypes.c_void_p(contig.ctypes.data), contig.nbytes
                ),
                "cuMemcpyHtoD_v2",
            )
        return buf

    def copy_htod(self, buf: CudaBuffer, arr: np.ndarray) -> None:
        contig = np.ascontiguousarray(arr)
        if contig.nbytes > buf.nbytes:
            raise CudaError(
                f"HtoD copy ({contig.nbytes} B) exceeds buffer size ({buf.nbytes} B)."
            )
        if contig.nbytes > 0:
            self._check_cu(
                self._nvcuda.cuMemcpyHtoD_v2(
                    buf.ptr, ctypes.c_void_p(contig.ctypes.data), contig.nbytes
                ),
                "cuMemcpyHtoD_v2",
            )

    def copy_dtoh(
        self, buf: CudaBuffer, shape: tuple[int, ...], dtype: np.dtype[Any] | type[Any]
    ) -> np.ndarray:
        out = np.empty(shape, dtype=dtype)
        if out.nbytes > buf.nbytes:
            raise CudaError(
                f"DtoH copy ({out.nbytes} B) exceeds buffer size ({buf.nbytes} B)."
            )
        if out.nbytes > 0:
            self._check_cu(
                self._nvcuda.cuMemcpyDtoH_v2(
                    ctypes.c_void_p(out.ctypes.data), buf.ptr, out.nbytes
                ),
                "cuMemcpyDtoH_v2",
            )
        return out

    def launch(
        self,
        kernel_name: str,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        params: Sequence[ctypes._SimpleCData],
        shared_mem: int = 0,
        stream: ctypes.c_void_p | None = None,
    ) -> None:
        fn = self._kernels[kernel_name]
        param_ptrs = (ctypes.c_void_p * len(params))(
            *[ctypes.addressof(p) for p in params]
        )
        self._check_cu(
            self._nvcuda.cuLaunchKernel(
                fn,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                shared_mem,
                stream,
                param_ptrs,
                None,
            ),
            f"cuLaunchKernel({kernel_name})",
        )

    def synchronize(self) -> None:
        self._check_cu(self._nvcuda.cuCtxSynchronize(), "cuCtxSynchronize")


class CudaBuffer:
    """RAII handle for a CUDA device memory allocation."""

    def __init__(self, runtime: CudaRuntime, ptr: int, nbytes: int) -> None:
        self._runtime = runtime
        self.ptr = ptr
        self.nbytes = nbytes

    @property
    def c_ptr(self) -> ctypes.c_uint64:
        if self.ptr == 0:
            raise CudaError("Attempted to use a freed CudaBuffer.")
        return ctypes.c_uint64(self.ptr)

    def free(self) -> None:
        if self.ptr != 0:
            try:
                self._runtime._nvcuda.cuMemFree_v2(ctypes.c_uint64(self.ptr))
            finally:
                self.ptr = 0
                self._runtime._allocated_bytes = max(
                    0, self._runtime._allocated_bytes - self.nbytes
                )

    def __del__(self) -> None:
        try:
            self.free()
        except Exception:
            pass


_RUNTIME_SINGLETON: CudaRuntime | None = None


def get_cuda_runtime() -> CudaRuntime:
    """Return the shared initialized ``CudaRuntime``."""
    global _RUNTIME_SINGLETON
    if _RUNTIME_SINGLETON is None:
        _RUNTIME_SINGLETON = CudaRuntime()
    return _RUNTIME_SINGLETON


def is_cuda_available() -> bool:
    """Return ``True`` if ``nvcuda.dll`` + NVRTC + a CUDA GPU initialize cleanly."""
    try:
        get_cuda_runtime()
        return True
    except CudaError:
        return False


def get_cuda_device_info() -> dict[str, Any]:
    """Return basic GPU device metadata (name, compute capability, VRAM, SM count)."""
    rt = get_cuda_runtime()
    return {
        "name": rt.device_name,
        "compute_capability": f"{rt.compute_capability[0]}.{rt.compute_capability[1]}",
        "sm_count": rt.sm_count,
        "vram_mib": rt.total_mem_bytes / (1024 * 1024),
    }


_CACHE_ID_COUNTER = itertools.count(1)


class GPUKVCache:
    """GPU-resident FP32 7:1 GQA KV cache across all transformer layers."""

    def __init__(
        self,
        runtime: CudaRuntime,
        num_layers: int,
        num_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
    ) -> None:
        self._runtime = runtime
        self._cache_id: int = next(_CACHE_ID_COUNTER)
        self._num_layers = num_layers
        self._num_kv_heads = num_kv_heads
        self._max_seq_len = max_seq_len
        self._head_dim = head_dim
        self._seq_len = 0

        total_bytes = num_layers * num_kv_heads * max_seq_len * head_dim * 4
        self._k_buf = runtime.alloc(total_bytes)
        self._v_buf = runtime.alloc(total_bytes)

    @classmethod
    def from_config(
        cls,
        cfg: ModelConfig,
        max_seq_len: int | None = None,
        runtime: CudaRuntime | None = None,
    ) -> GPUKVCache:
        rt = runtime if runtime is not None else get_cuda_runtime()
        resolved = min(cfg.max_position_embeddings, 2048) if max_seq_len is None else max_seq_len
        if resolved < 1 or resolved > cfg.max_position_embeddings:
            raise ValueError(f"max_seq_len must lie in [1, {cfg.max_position_embeddings}].")
        return cls(
            runtime=rt,
            num_layers=cfg.num_hidden_layers,
            num_kv_heads=cfg.num_key_value_heads,
            max_seq_len=resolved,
            head_dim=cfg.head_dim,
        )

    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def num_kv_heads(self) -> int:
        return self._num_kv_heads

    @property
    def max_seq_len(self) -> int:
        return self._max_seq_len

    @property
    def head_dim(self) -> int:
        return self._head_dim

    @property
    def seq_len(self) -> int:
        return self._seq_len

    @property
    def bytes_per_token(self) -> int:
        return 2 * self._num_layers * self._num_kv_heads * self._head_dim * 4

    @property
    def nbytes(self) -> int:
        return self._k_buf.nbytes + self._v_buf.nbytes

    @property
    def used_bytes(self) -> int:
        return self._seq_len * self.bytes_per_token

    def validate_write(self, start_pos: int, num_new: int) -> None:
        if start_pos != self._seq_len:
            raise ValueError(
                f"Expected start_pos == cache.seq_len ({self._seq_len}), got {start_pos}."
            )
        if num_new < 1 or start_pos + num_new > self._max_seq_len:
            raise ValueError(
                f"GPUKVCache overflow: start_pos={start_pos}, num_new={num_new}, "
                f"max_seq_len={self._max_seq_len}."
            )

    def advance(self, num_new: int) -> None:
        if num_new < 0 or self._seq_len + num_new > self._max_seq_len:
            raise ValueError("Invalid GPUKVCache advance.")
        self._seq_len += num_new

    def reset(self) -> None:
        self._seq_len = 0

    def close(self) -> None:
        self._k_buf.free()
        self._v_buf.free()

    def __enter__(self) -> GPUKVCache:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


@dataclass(slots=True)
class _GPULinear:
    precision: GPUPrecision
    out_features: int
    in_features: int
    w_buf: CudaBuffer
    scales_buf: CudaBuffer | None
    bias_buf: CudaBuffer | None
    group_size: int = 64

    @property
    def nbytes(self) -> int:
        return (
            self.w_buf.nbytes
            + (self.scales_buf.nbytes if self.scales_buf is not None else 0)
            + (self.bias_buf.nbytes if self.bias_buf is not None else 0)
        )

    def free(self) -> None:
        self.w_buf.free()
        if self.scales_buf is not None:
            self.scales_buf.free()
        if self.bias_buf is not None:
            self.bias_buf.free()


@dataclass(slots=True)
class _GPULayer:
    input_norm: CudaBuffer
    q_proj: _GPULinear
    k_proj: _GPULinear
    v_proj: _GPULinear
    o_proj: _GPULinear
    post_norm: CudaBuffer
    gate_proj: _GPULinear
    up_proj: _GPULinear
    down_proj: _GPULinear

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

    def free(self) -> None:
        for obj in (
            self.input_norm,
            self.q_proj,
            self.k_proj,
            self.v_proj,
            self.o_proj,
            self.post_norm,
            self.gate_proj,
            self.up_proj,
            self.down_proj,
        ):
            obj.free()


class GPUQwen2Model:
    """GPU-resident Qwen2 inference engine using custom CUDA C kernels (FP32, INT8, INT4)."""

    def __init__(
        self,
        runtime: CudaRuntime,
        cfg: ModelConfig,
        precision: GPUPrecision,
        embed_linear: _GPULinear,
        layers: list[_GPULayer],
        final_norm: CudaBuffer,
        max_scratch_tokens: int = 256,
    ) -> None:
        self._rt = runtime
        self.cfg = cfg
        self.precision: GPUPrecision = precision
        self._embed = embed_linear
        self._layers = layers
        self._final_norm = final_norm
        self._attn_scale = float(1.0 / math.sqrt(cfg.head_dim))

        self.weights_nbytes: int = (
            embed_linear.nbytes
            + sum(layer.nbytes for layer in layers)
            + final_norm.nbytes
        )

        self._scratch_cap = 0
        self._logits_cap = 0
        self._scratch_gen = 0
        self._logits_gen = 0
        self._d_ids: CudaBuffer | None = None
        self._d_h: CudaBuffer | None = None
        self._d_norm: CudaBuffer | None = None
        self._d_q: CudaBuffer | None = None
        self._d_k: CudaBuffer | None = None
        self._d_v: CudaBuffer | None = None
        self._d_attn: CudaBuffer | None = None
        self._d_proj: CudaBuffer | None = None
        self._d_gate: CudaBuffer | None = None
        self._d_up: CudaBuffer | None = None
        self._d_swiglu: CudaBuffer | None = None
        self._d_logits: CudaBuffer | None = None
        self._d_argmax = runtime.alloc(4)
        self._d_step_meta = runtime.alloc(8)
        self._h_step_meta = np.zeros((2,), dtype=np.int32)
        self._h_argmax = np.zeros((1,), dtype=np.int32)
        self._h_logits_1d = np.empty((cfg.vocab_size,), dtype=np.float32)

        self._stream = ctypes.c_void_p()
        runtime._check_cu(
            runtime._nvcuda.cuStreamCreate(ctypes.byref(self._stream), 0),
            "cuStreamCreate",
        )
        self._graph_exec: ctypes.c_void_p | None = None
        self._graph_cache_key: tuple[int, int, int, bool] | None = None

        self._ensure_scratch(max_scratch_tokens)
        self._ensure_logits_scratch(1)

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        precision: GPUPrecision = "int4",
        *,
        group_size: int = 64,
        max_scratch_tokens: int = 256,
    ) -> GPUQwen2Model:
        """Load weights (``fp32``, ``int8``, or ``int4``) and upload to GPU VRAM."""
        if precision not in ("fp32", "int8", "int4"):
            raise ValueError(f"Unsupported GPU precision: {precision!r}.")
        rt = get_cuda_runtime()

        def upload_f32_linear(w: np.ndarray, b: np.ndarray | None) -> _GPULinear:
            return _GPULinear(
                precision="fp32",
                out_features=int(w.shape[0]),
                in_features=int(w.shape[1]),
                w_buf=rt.upload(w),
                scales_buf=None,
                bias_buf=rt.upload(b) if b is not None else None,
            )

        def upload_quant_linear(qobj: QuantizedLinearInt8 | QuantizedLinearInt4) -> _GPULinear:
            if isinstance(qobj, QuantizedLinearInt8):
                return _GPULinear(
                    precision="int8",
                    out_features=qobj.out_features,
                    in_features=qobj.in_features,
                    w_buf=rt.upload(qobj.q),
                    scales_buf=rt.upload(qobj.scales),
                    bias_buf=rt.upload(qobj.bias) if qobj.bias is not None else None,
                )
            return _GPULinear(
                precision="int4",
                out_features=qobj.out_features,
                in_features=qobj.in_features,
                w_buf=rt.upload(qobj.packed),
                scales_buf=rt.upload(qobj.scales),
                bias_buf=rt.upload(qobj.bias) if qobj.bias is not None else None,
                group_size=qobj.group_size,
            )

        gpu_layers: list[_GPULayer] = []
        if precision == "fp32":
            weights, cfg = load_qwen2_weights(model_dir)
            embed_lin = upload_f32_linear(weights.embed, None)
            for lw in weights.layers:
                gpu_layers.append(
                    _GPULayer(
                        input_norm=rt.upload(lw.input_norm),
                        q_proj=upload_f32_linear(lw.q_w, lw.q_b),
                        k_proj=upload_f32_linear(lw.k_w, lw.k_b),
                        v_proj=upload_f32_linear(lw.v_w, lw.v_b),
                        o_proj=upload_f32_linear(lw.o_w, None),
                        post_norm=rt.upload(lw.post_norm),
                        gate_proj=upload_f32_linear(lw.gate_w, None),
                        up_proj=upload_f32_linear(lw.up_w, None),
                        down_proj=upload_f32_linear(lw.down_w, None),
                    )
                )
            final_norm_buf = rt.upload(weights.final_norm)
            del weights
        else:
            q_prec: Literal["int8", "int4"] = precision
            qweights, cfg = load_quantized_qwen2_weights(
                model_dir, precision=q_prec, group_size=group_size
            )
            embed_lin = upload_quant_linear(qweights.embed.linear)
            for qlw in qweights.layers:
                gpu_layers.append(
                    _GPULayer(
                        input_norm=rt.upload(qlw.input_norm),
                        q_proj=upload_quant_linear(qlw.q_proj),
                        k_proj=upload_quant_linear(qlw.k_proj),
                        v_proj=upload_quant_linear(qlw.v_proj),
                        o_proj=upload_quant_linear(qlw.o_proj),
                        post_norm=rt.upload(qlw.post_norm),
                        gate_proj=upload_quant_linear(qlw.gate_proj),
                        up_proj=upload_quant_linear(qlw.up_proj),
                        down_proj=upload_quant_linear(qlw.down_proj),
                    )
                )
            final_norm_buf = rt.upload(qweights.final_norm)
            del qweights

        return cls(
            runtime=rt,
            cfg=cfg,
            precision=precision,
            embed_linear=embed_lin,
            layers=gpu_layers,
            final_norm=final_norm_buf,
            max_scratch_tokens=max_scratch_tokens,
        )

    def _destroy_decode_graph(self) -> None:
        if self._graph_exec is not None:
            try:
                self._rt._nvcuda.cuGraphExecDestroy(self._graph_exec)
            finally:
                self._graph_exec = None
                self._graph_cache_key = None

    def _free_scratch(self) -> None:
        self._destroy_decode_graph()
        for buf in (
            self._d_ids,
            self._d_h,
            self._d_norm,
            self._d_q,
            self._d_k,
            self._d_v,
            self._d_attn,
            self._d_proj,
            self._d_gate,
            self._d_up,
            self._d_swiglu,
        ):
            if buf is not None:
                buf.free()
        self._d_ids = None
        self._d_h = None
        self._d_norm = None
        self._d_q = None
        self._d_k = None
        self._d_v = None
        self._d_attn = None
        self._d_proj = None
        self._d_gate = None
        self._d_up = None
        self._d_swiglu = None
        self._scratch_cap = 0

    def _free_logits_scratch(self) -> None:
        self._destroy_decode_graph()
        if self._d_logits is not None:
            self._d_logits.free()
            self._d_logits = None
        self._logits_cap = 0

    def _ensure_scratch(self, seq_len: int) -> None:
        if seq_len <= self._scratch_cap:
            return
        self._free_scratch()
        cap = max(seq_len, 1)
        cfg = self.cfg
        rt = self._rt
        self._d_ids = rt.alloc(cap * 4)
        self._d_h = rt.alloc(cap * cfg.hidden_size * 4)
        self._d_norm = rt.alloc(cap * cfg.hidden_size * 4)
        self._d_q = rt.alloc(cap * cfg.q_dim * 4)
        self._d_k = rt.alloc(cap * cfg.kv_dim * 4)
        self._d_v = rt.alloc(cap * cfg.kv_dim * 4)
        self._d_attn = rt.alloc(cap * cfg.q_dim * 4)
        self._d_proj = rt.alloc(cap * cfg.hidden_size * 4)
        self._d_gate = rt.alloc(cap * cfg.intermediate_size * 4)
        self._d_up = rt.alloc(cap * cfg.intermediate_size * 4)
        self._d_swiglu = rt.alloc(cap * cfg.intermediate_size * 4)
        self._scratch_cap = cap
        self._scratch_gen += 1

    def _ensure_logits_scratch(self, out_rows: int) -> None:
        if out_rows <= self._logits_cap and self._d_logits is not None:
            return
        self._free_logits_scratch()
        cap = max(out_rows, 1)
        self._d_logits = self._rt.alloc(cap * self.cfg.vocab_size * 4)
        self._logits_cap = cap
        self._logits_gen += 1

    def close(self) -> None:
        """Release all GPU VRAM buffers, CUDA Graph, and stream held by this model."""
        self._free_scratch()
        self._free_logits_scratch()
        self._d_argmax.free()
        self._d_step_meta.free()
        if self._stream.value:
            try:
                self._rt._nvcuda.cuStreamDestroy_v2(self._stream)
            finally:
                self._stream = ctypes.c_void_p()
        self._embed.free()
        for layer in self._layers:
            layer.free()
        self._final_norm.free()

    def __enter__(self) -> GPUQwen2Model:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def create_kv_cache(self, max_seq_len: int | None = None) -> GPUKVCache:
        """Allocate a GPU-resident FP32 7:1 GQA KV cache."""
        return GPUKVCache.from_config(self.cfg, max_seq_len=max_seq_len, runtime=self._rt)

    def _launch_linear(
        self,
        x_ptr: ctypes.c_uint64,
        lin: _GPULinear,
        y_ptr: ctypes.c_uint64,
        M: int,
        stream: ctypes.c_void_p | None = None,
    ) -> None:
        bias_ptr = lin.bias_buf.c_ptr if lin.bias_buf is not None else ctypes.c_uint64(0)
        N = lin.out_features
        K = lin.in_features
        if M == 1:
            grid = ((N + 7) // 8, 1, 1)
            block = (256, 1, 1)
            if lin.precision == "fp32":
                self._rt.launch(
                    "gemv_f32_kernel",
                    grid,
                    block,
                    (x_ptr, lin.w_buf.c_ptr, bias_ptr, y_ptr, ctypes.c_int(N), ctypes.c_int(K)),
                    stream=stream,
                )
            elif lin.precision == "int8":
                assert lin.scales_buf is not None
                self._rt.launch(
                    "gemv_int8_kernel",
                    grid,
                    block,
                    (
                        x_ptr,
                        lin.w_buf.c_ptr,
                        lin.scales_buf.c_ptr,
                        bias_ptr,
                        y_ptr,
                        ctypes.c_int(N),
                        ctypes.c_int(K),
                    ),
                    stream=stream,
                )
            else:
                assert lin.scales_buf is not None
                self._rt.launch(
                    "gemv_int4_kernel",
                    grid,
                    block,
                    (
                        x_ptr,
                        lin.w_buf.c_ptr,
                        lin.scales_buf.c_ptr,
                        bias_ptr,
                        y_ptr,
                        ctypes.c_int(N),
                        ctypes.c_int(K),
                        ctypes.c_int(lin.group_size),
                    ),
                    stream=stream,
                )
        else:
            grid = ((N + 15) // 16, (M + 15) // 16, 1)
            block = (16, 16, 1)
            if lin.precision == "fp32":
                self._rt.launch(
                    "gemm_f32_kernel",
                    grid,
                    block,
                    (
                        x_ptr,
                        lin.w_buf.c_ptr,
                        bias_ptr,
                        y_ptr,
                        ctypes.c_int(M),
                        ctypes.c_int(N),
                        ctypes.c_int(K),
                    ),
                    stream=stream,
                )
            elif lin.precision == "int8":
                assert lin.scales_buf is not None
                self._rt.launch(
                    "gemm_int8_kernel",
                    grid,
                    block,
                    (
                        x_ptr,
                        lin.w_buf.c_ptr,
                        lin.scales_buf.c_ptr,
                        bias_ptr,
                        y_ptr,
                        ctypes.c_int(M),
                        ctypes.c_int(N),
                        ctypes.c_int(K),
                    ),
                    stream=stream,
                )
            else:
                assert lin.scales_buf is not None
                self._rt.launch(
                    "gemm_int4_kernel",
                    grid,
                    block,
                    (
                        x_ptr,
                        lin.w_buf.c_ptr,
                        lin.scales_buf.c_ptr,
                        bias_ptr,
                        y_ptr,
                        ctypes.c_int(M),
                        ctypes.c_int(N),
                        ctypes.c_int(K),
                        ctypes.c_int(lin.group_size),
                    ),
                    stream=stream,
                )

    def _record_forward_kernels(
        self,
        seq_len: int,
        kv_cache: GPUKVCache,
        d_ids_ptr: ctypes.c_uint64,
        host_start_pos: int,
        d_start_pos_ptr: ctypes.c_uint64,
        *,
        last_only: bool,
    ) -> int:
        """Enqueue all transformer kernels for ``seq_len`` tokens onto ``self._stream``."""
        assert (
            self._d_h is not None
            and self._d_norm is not None
            and self._d_q is not None
            and self._d_k is not None
            and self._d_v is not None
            and self._d_attn is not None
            and self._d_proj is not None
            and self._d_gate is not None
            and self._d_up is not None
            and self._d_swiglu is not None
            and self._d_logits is not None
        )
        cfg = self.cfg
        rt = self._rt
        stream = self._stream

        total_h = seq_len * cfg.hidden_size
        if self._embed.precision == "fp32":
            rt.launch(
                "embed_lookup_f32_kernel",
                ((total_h + 255) // 256, 1, 1),
                (256, 1, 1),
                (
                    self._embed.w_buf.c_ptr,
                    d_ids_ptr,
                    self._d_h.c_ptr,
                    ctypes.c_int(seq_len),
                    ctypes.c_int(cfg.hidden_size),
                ),
                stream=stream,
            )
        else:
            assert self._embed.scales_buf is not None
            rt.launch(
                "embed_lookup_int8_kernel",
                ((total_h + 255) // 256, 1, 1),
                (256, 1, 1),
                (
                    self._embed.w_buf.c_ptr,
                    self._embed.scales_buf.c_ptr,
                    d_ids_ptr,
                    self._d_h.c_ptr,
                    ctypes.c_int(seq_len),
                    ctypes.c_int(cfg.hidden_size),
                ),
                stream=stream,
            )

        total_mlp = seq_len * cfg.intermediate_size
        for layer_idx, layer in enumerate(self._layers):
            rt.launch(
                "rms_norm_kernel",
                (seq_len, 1, 1),
                (256, 1, 1),
                (
                    self._d_h.c_ptr,
                    layer.input_norm.c_ptr,
                    self._d_norm.c_ptr,
                    ctypes.c_int(seq_len),
                    ctypes.c_int(cfg.hidden_size),
                    ctypes.c_float(cfg.rms_norm_eps),
                ),
                stream=stream,
            )

            self._launch_linear(
                self._d_norm.c_ptr, layer.q_proj, self._d_q.c_ptr, seq_len, stream=stream
            )
            self._launch_linear(
                self._d_norm.c_ptr, layer.k_proj, self._d_k.c_ptr, seq_len, stream=stream
            )
            self._launch_linear(
                self._d_norm.c_ptr, layer.v_proj, self._d_v.c_ptr, seq_len, stream=stream
            )

            rt.launch(
                "rope_and_kv_write_kernel",
                (seq_len * (cfg.num_attention_heads + cfg.num_key_value_heads), 1, 1),
                (cfg.head_dim // 2, 1, 1),
                (
                    self._d_q.c_ptr,
                    self._d_k.c_ptr,
                    self._d_v.c_ptr,
                    kv_cache._k_buf.c_ptr,
                    kv_cache._v_buf.c_ptr,
                    ctypes.c_int(seq_len),
                    ctypes.c_int(cfg.num_attention_heads),
                    ctypes.c_int(cfg.num_key_value_heads),
                    ctypes.c_int(cfg.head_dim),
                    ctypes.c_int(host_start_pos),
                    ctypes.c_int(kv_cache.max_seq_len),
                    ctypes.c_int(layer_idx),
                    ctypes.c_float(cfg.rope_theta),
                    d_start_pos_ptr,
                ),
                stream=stream,
            )

            rt.launch(
                "gqa_attention_kernel",
                (seq_len * cfg.num_attention_heads, 1, 1),
                (cfg.head_dim, 1, 1),
                (
                    self._d_q.c_ptr,
                    kv_cache._k_buf.c_ptr,
                    kv_cache._v_buf.c_ptr,
                    self._d_attn.c_ptr,
                    ctypes.c_int(seq_len),
                    ctypes.c_int(cfg.num_attention_heads),
                    ctypes.c_int(cfg.num_key_value_heads),
                    ctypes.c_int(cfg.num_key_value_groups),
                    ctypes.c_int(cfg.head_dim),
                    ctypes.c_int(host_start_pos),
                    ctypes.c_int(kv_cache.max_seq_len),
                    ctypes.c_int(layer_idx),
                    ctypes.c_float(self._attn_scale),
                    d_start_pos_ptr,
                ),
                stream=stream,
            )

            self._launch_linear(
                self._d_attn.c_ptr, layer.o_proj, self._d_proj.c_ptr, seq_len, stream=stream
            )
            rt.launch(
                "residual_add_kernel",
                ((total_h + 255) // 256, 1, 1),
                (256, 1, 1),
                (self._d_h.c_ptr, self._d_proj.c_ptr, ctypes.c_int(total_h)),
                stream=stream,
            )

            rt.launch(
                "rms_norm_kernel",
                (seq_len, 1, 1),
                (256, 1, 1),
                (
                    self._d_h.c_ptr,
                    layer.post_norm.c_ptr,
                    self._d_norm.c_ptr,
                    ctypes.c_int(seq_len),
                    ctypes.c_int(cfg.hidden_size),
                    ctypes.c_float(cfg.rms_norm_eps),
                ),
                stream=stream,
            )

            self._launch_linear(
                self._d_norm.c_ptr, layer.gate_proj, self._d_gate.c_ptr, seq_len, stream=stream
            )
            self._launch_linear(
                self._d_norm.c_ptr, layer.up_proj, self._d_up.c_ptr, seq_len, stream=stream
            )
            rt.launch(
                "swiglu_kernel",
                ((total_mlp + 255) // 256, 1, 1),
                (256, 1, 1),
                (
                    self._d_gate.c_ptr,
                    self._d_up.c_ptr,
                    self._d_swiglu.c_ptr,
                    ctypes.c_int(total_mlp),
                ),
                stream=stream,
            )
            self._launch_linear(
                self._d_swiglu.c_ptr, layer.down_proj, self._d_proj.c_ptr, seq_len, stream=stream
            )
            rt.launch(
                "residual_add_kernel",
                ((total_h + 255) // 256, 1, 1),
                (256, 1, 1),
                (self._d_h.c_ptr, self._d_proj.c_ptr, ctypes.c_int(total_h)),
                stream=stream,
            )

        out_rows = 1 if last_only else seq_len
        h_ptr = (
            ctypes.c_uint64(self._d_h.ptr + (seq_len - 1) * cfg.hidden_size * 4)
            if last_only
            else self._d_h.c_ptr
        )
        rt.launch(
            "rms_norm_kernel",
            (out_rows, 1, 1),
            (256, 1, 1),
            (
                h_ptr,
                self._final_norm.c_ptr,
                self._d_norm.c_ptr,
                ctypes.c_int(out_rows),
                ctypes.c_int(cfg.hidden_size),
                ctypes.c_float(cfg.rms_norm_eps),
            ),
            stream=stream,
        )
        self._launch_linear(
            self._d_norm.c_ptr, self._embed, self._d_logits.c_ptr, out_rows, stream=stream
        )
        return out_rows

    def _forward_device(
        self,
        ids: np.ndarray,
        kv_cache: GPUKVCache,
        *,
        last_only: bool,
    ) -> int:
        """Run forward pass on GPU leaving logits in ``self._d_logits``; return output rows."""
        seq_len = int(ids.shape[0])
        cfg = self.cfg
        start_pos = kv_cache.seq_len
        kv_cache.validate_write(start_pos, seq_len)
        if start_pos + seq_len > cfg.max_position_embeddings:
            raise ValueError("Sequence exceeds max_position_embeddings.")

        out_rows = 1 if last_only else seq_len
        self._ensure_scratch(seq_len)
        self._ensure_logits_scratch(out_rows)
        assert self._d_ids is not None

        ids_contig = np.ascontiguousarray(ids, dtype=np.int32)
        self._rt._check_cu(
            self._rt._nvcuda.cuMemcpyHtoDAsync_v2(
                self._d_ids.ptr,
                ctypes.c_void_p(ids_contig.ctypes.data),
                ids_contig.nbytes,
                self._stream,
            ),
            "cuMemcpyHtoDAsync_v2(ids)",
        )
        self._record_forward_kernels(
            seq_len,
            kv_cache,
            self._d_ids.c_ptr,
            start_pos,
            ctypes.c_uint64(0),
            last_only=last_only,
        )
        kv_cache.advance(seq_len)
        return out_rows

    def _capture_decode_graph(self, kv_cache: GPUKVCache, compute_argmax: bool) -> None:
        """Capture single-token (M=1) decode kernels into a reusable CUDA Graph."""
        self._ensure_scratch(1)
        self._ensure_logits_scratch(1)
        assert self._d_logits is not None
        self._destroy_decode_graph()

        rt = self._rt
        cu = rt._nvcuda
        rt._check_cu(cu.cuStreamSynchronize(self._stream), "cuStreamSynchronize")
        rt._check_cu(cu.cuStreamBeginCapture_v2(self._stream, 2), "cuStreamBeginCapture_v2")

        graph = ctypes.c_void_p()
        try:
            d_id_ptr = ctypes.c_uint64(self._d_step_meta.ptr)
            d_pos_ptr = ctypes.c_uint64(self._d_step_meta.ptr + 4)
            self._record_forward_kernels(
                1,
                kv_cache,
                d_id_ptr,
                0,
                d_pos_ptr,
                last_only=True,
            )
            if compute_argmax:
                rt.launch(
                    "argmax_f32_kernel",
                    (1, 1, 1),
                    (256, 1, 1),
                    (
                        self._d_logits.c_ptr,
                        self._d_argmax.c_ptr,
                        ctypes.c_int(self.cfg.vocab_size),
                    ),
                    stream=self._stream,
                )
            rt._check_cu(
                cu.cuStreamEndCapture(self._stream, ctypes.byref(graph)),
                "cuStreamEndCapture",
            )
        except Exception:
            tmp_graph = ctypes.c_void_p()
            rc = cu.cuStreamEndCapture(self._stream, ctypes.byref(tmp_graph))
            if rc == 0 and tmp_graph.value:
                cu.cuGraphDestroy(tmp_graph)
            raise

        graph_exec = ctypes.c_void_p()
        try:
            rt._check_cu(
                cu.cuGraphInstantiateWithFlags(ctypes.byref(graph_exec), graph, 0),
                "cuGraphInstantiateWithFlags",
            )
        finally:
            if graph.value:
                cu.cuGraphDestroy(graph)

        self._graph_exec = graph_exec
        self._graph_cache_key = (
            kv_cache._cache_id,
            self._scratch_gen,
            self._logits_gen,
            compute_argmax,
        )

    def _validate_token_ids(self, token_ids: Sequence[int] | np.ndarray) -> np.ndarray:
        if isinstance(token_ids, np.ndarray):
            if token_ids.ndim != 1 or not np.issubdtype(token_ids.dtype, np.integer):
                raise ValueError("token_ids array must be 1-D integer.")
            ids = token_ids.astype(np.int32, copy=False)
        else:
            raw_list = list(token_ids)
            if any(not isinstance(t, int) or isinstance(t, bool) for t in raw_list):
                raise ValueError("All token_ids must be plain integers.")
            ids = np.asarray(raw_list, dtype=np.int32)
        if ids.shape[0] == 0:
            raise ValueError("token_ids must be non-empty.")
        if np.any(ids < 0) or np.any(ids >= self.cfg.vocab_size):
            raise ValueError(f"token_ids must lie in [0, {self.cfg.vocab_size}).")
        return ids

    def forward(
        self,
        token_ids: Sequence[int] | np.ndarray,
        *,
        last_only: bool = False,
        kv_cache: GPUKVCache | None = None,
    ) -> np.ndarray:
        """Run GPU forward pass and copy FP32 logits ``[T, vocab]`` or ``[1, vocab]`` to host."""
        ids = self._validate_token_ids(token_ids)
        temp_cache: GPUKVCache | None = None
        if kv_cache is None:
            temp_cache = self.create_kv_cache(max_seq_len=int(ids.shape[0]))
            active_cache = temp_cache
        else:
            active_cache = kv_cache

        try:
            out_rows = self._forward_device(ids, active_cache, last_only=last_only)
            self._rt._check_cu(
                self._rt._nvcuda.cuStreamSynchronize(self._stream),
                "cuStreamSynchronize",
            )
            assert self._d_logits is not None
            flat_needed = out_rows * self.cfg.vocab_size
            out = np.empty((out_rows, self.cfg.vocab_size), dtype=np.float32)
            self._rt._check_cu(
                self._rt._nvcuda.cuMemcpyDtoH_v2(
                    ctypes.c_void_p(out.ctypes.data),
                    self._d_logits.ptr,
                    flat_needed * 4,
                ),
                "cuMemcpyDtoH_v2(logits)",
            )
            return out
        finally:
            if temp_cache is not None:
                temp_cache.close()

    def sample_next_from_device(
        self,
        token_ids: np.ndarray,
        kv_cache: GPUKVCache,
        sampling: SamplingConfig,
        rng: np.random.Generator,
        seen_ids: set[int] | tuple[()] = (),
    ) -> int:
        """Run one forward step on GPU and select next token ID (CUDA Graph for M=1)."""
        is_greedy = (
            (sampling.temperature == 0.0 or sampling.top_k == 1)
            and sampling.repetition_penalty == 1.0
        )
        cu = self._rt._nvcuda

        if int(token_ids.shape[0]) == 1:
            start_pos = kv_cache.seq_len
            kv_cache.validate_write(start_pos, 1)
            if start_pos + 1 > self.cfg.max_position_embeddings:
                raise ValueError("Sequence exceeds max_position_embeddings.")

            want_key = (
                kv_cache._cache_id,
                self._scratch_gen,
                self._logits_gen,
                is_greedy,
            )
            if self._graph_exec is None or self._graph_cache_key != want_key:
                self._capture_decode_graph(kv_cache, compute_argmax=is_greedy)

            self._h_step_meta[0] = int(token_ids[0])
            self._h_step_meta[1] = start_pos
            self._rt._check_cu(
                cu.cuMemcpyHtoDAsync_v2(
                    self._d_step_meta.ptr,
                    ctypes.c_void_p(self._h_step_meta.ctypes.data),
                    8,
                    self._stream,
                ),
                "cuMemcpyHtoDAsync_v2(step_meta)",
            )
            self._rt._check_cu(
                cu.cuGraphLaunch(self._graph_exec, self._stream),
                "cuGraphLaunch",
            )
            kv_cache.advance(1)

            if is_greedy:
                self._rt._check_cu(
                    cu.cuMemcpyDtoHAsync_v2(
                        ctypes.c_void_p(self._h_argmax.ctypes.data),
                        self._d_argmax.ptr,
                        4,
                        self._stream,
                    ),
                    "cuMemcpyDtoHAsync_v2(argmax)",
                )
                self._rt._check_cu(cu.cuStreamSynchronize(self._stream), "cuStreamSynchronize")
                return int(self._h_argmax[0])

            assert self._d_logits is not None
            self._rt._check_cu(
                cu.cuMemcpyDtoHAsync_v2(
                    ctypes.c_void_p(self._h_logits_1d.ctypes.data),
                    self._d_logits.ptr,
                    self.cfg.vocab_size * 4,
                    self._stream,
                ),
                "cuMemcpyDtoHAsync_v2(logits_1d)",
            )
            self._rt._check_cu(cu.cuStreamSynchronize(self._stream), "cuStreamSynchronize")
            return sample_next_token(
                self._h_logits_1d, sampling, rng=rng, seen_token_ids=seen_ids
            )

        self._forward_device(token_ids, kv_cache, last_only=True)
        assert self._d_logits is not None
        if is_greedy:
            self._rt.launch(
                "argmax_f32_kernel",
                (1, 1, 1),
                (256, 1, 1),
                (
                    self._d_logits.c_ptr,
                    self._d_argmax.c_ptr,
                    ctypes.c_int(self.cfg.vocab_size),
                ),
                stream=self._stream,
            )
            self._rt._check_cu(
                cu.cuMemcpyDtoHAsync_v2(
                    ctypes.c_void_p(self._h_argmax.ctypes.data),
                    self._d_argmax.ptr,
                    4,
                    self._stream,
                ),
                "cuMemcpyDtoHAsync_v2(argmax)",
            )
            self._rt._check_cu(cu.cuStreamSynchronize(self._stream), "cuStreamSynchronize")
            return int(self._h_argmax[0])

        self._rt._check_cu(
            cu.cuMemcpyDtoHAsync_v2(
                ctypes.c_void_p(self._h_logits_1d.ctypes.data),
                self._d_logits.ptr,
                self.cfg.vocab_size * 4,
                self._stream,
            ),
            "cuMemcpyDtoHAsync_v2(logits_1d)",
        )
        self._rt._check_cu(cu.cuStreamSynchronize(self._stream), "cuStreamSynchronize")
        return sample_next_token(
            self._h_logits_1d, sampling, rng=rng, seen_token_ids=seen_ids
        )

    def generate(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int,
        *,
        sampling: SamplingConfig | None = None,
        eos_token_ids: Iterable[int] = DEFAULT_EOS_TOKEN_IDS,
    ) -> list[int]:
        """Generate up to ``max_new_tokens`` IDs on GPU with device-side KV cache."""
        return self.generate_timed(
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            sampling=sampling,
            eos_token_ids=eos_token_ids,
        ).token_ids

    def generate_timed(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int,
        *,
        sampling: SamplingConfig | None = None,
        eos_token_ids: Iterable[int] = DEFAULT_EOS_TOKEN_IDS,
    ) -> GenerationResult:
        """Timed autoregressive generation on GPU with device-side KV cache."""
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}.")
        ids_arr = self._validate_token_ids(prompt_ids)
        cfg = sampling if sampling is not None else SamplingConfig(temperature=0.0)
        eos_set = set(eos_token_ids)
        rng = np.random.default_rng(cfg.seed)
        track_seen = cfg.repetition_penalty != 1.0
        seen_ids: set[int] = {int(t) for t in ids_arr} if track_seen else set()

        generated: list[int] = []
        with self.create_kv_cache(max_seq_len=int(ids_arr.shape[0]) + max_new_tokens) as kv_cache:
            t0 = time.perf_counter()
            next_id = self.sample_next_from_device(
                ids_arr, kv_cache, cfg, rng, seen_ids if track_seen else ()
            )
            self._rt.synchronize()
            t1 = time.perf_counter()
            generated.append(next_id)
            if track_seen:
                seen_ids.add(next_id)

            t_dec0 = time.perf_counter()
            step_arr = np.empty((1,), dtype=np.int32)
            if next_id not in eos_set:
                for _ in range(max_new_tokens - 1):
                    step_arr[0] = next_id
                    next_id = self.sample_next_from_device(
                        step_arr, kv_cache, cfg, rng, seen_ids if track_seen else ()
                    )
                    generated.append(next_id)
                    if track_seen:
                        seen_ids.add(next_id)
                    if next_id in eos_set:
                        break
            self._rt.synchronize()
            t_dec1 = time.perf_counter()
            used_bytes = kv_cache.used_bytes

        return GenerationResult(
            token_ids=generated,
            prefill_s=t1 - t0,
            decode_s=t_dec1 - t_dec0,
            kv_cache_bytes=used_bytes,
        )
