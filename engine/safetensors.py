"""From-scratch Safetensors binary parser and pure-NumPy BF16 decoder.

Safetensors binary file layout (little-endian):
    [Bytes 0..8]            uint64 (<Q): N = byte length of the JSON header
    [Bytes 8..8+N]          UTF-8 JSON object:
                              - Optional "__metadata__": dict[str, str]
                              - Tensor entries: "<name>": {
                                    "dtype": "BF16" | "F32" | "F16" | ...,
                                    "shape": [d0, d1, ...],
                                    "data_offsets": [begin, end]
                                }
    [Bytes 8+N..file_size]  Contiguous raw tensor byte buffers.
                            "data_offsets" are relative to (8 + N), NOT byte 0.

Why this format exists:
- Upfront bounds checking: Every tensor's exact offset and byte length can be
  validated against file_size before reading a single weight byte.
- Zero-copy mmap: Tensors are stored in raw little-endian row-major order, so
  opening via mmap lets the OS page weights directly without deserialization.
- Security: Unlike Python pickle (.bin/.pt), JSON + raw bytes cannot execute
  arbitrary code during loading.
"""

from __future__ import annotations

import json
import math
import mmap
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Safetensors spec caps header size at 100 MB to prevent OOM DoS on malformed files.
MAX_HEADER_SIZE_BYTES = 100_000_000

# Mapping from Safetensors dtype tag -> (byte_width, little_endian_numpy_dtype)
# Note: NumPy has no built-in bfloat16 dtype, so BF16 raw storage is viewed as
# 2-byte unsigned integers ("<u2") and promoted to float32 via bit-shifting.
SAFETENSORS_DTYPES: dict[str, tuple[int, np.dtype[Any]]] = {
    "F64": (8, np.dtype("<f8")),
    "F32": (4, np.dtype("<f4")),
    "F16": (2, np.dtype("<f2")),
    "BF16": (2, np.dtype("<u2")),
    "I64": (8, np.dtype("<i8")),
    "I32": (4, np.dtype("<i4")),
    "I16": (2, np.dtype("<i2")),
    "I8": (1, np.dtype("|i1")),
    "U8": (1, np.dtype("|u1")),
    "BOOL": (1, np.dtype("|b1")),
}

_LAYER_KEY_RE = re.compile(r"\.layers\.(\d+)\.")


class SafetensorsError(ValueError):
    """Raised when a safetensors file violates the binary or header specification."""


@dataclass(frozen=True, slots=True)
class TensorSpec:
    """Metadata descriptor for a single tensor inside a safetensors file."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    data_offsets: tuple[int, int]

    @property
    def itemsize(self) -> int:
        """Byte width of a single element."""
        return SAFETENSORS_DTYPES[self.dtype][0]

    @property
    def num_elements(self) -> int:
        """Total number of scalar elements (1 for 0-D scalar tensors)."""
        return math.prod(self.shape)

    @property
    def nbytes(self) -> int:
        """Exact byte span reserved in the data section."""
        return self.data_offsets[1] - self.data_offsets[0]


def bf16_to_fp32(raw_u16: np.ndarray) -> np.ndarray:
    """Convert raw BF16 bit patterns (uint16) to IEEE-754 float32.

    BF16 has the exact same 1-bit sign and 8-bit exponent layout as FP32, with
    its 23-bit mantissa truncated to 7 bits:
        BF16: [S (1b) | Exponent (8b) | Mantissa (7b)]
        FP32: [S (1b) | Exponent (8b) | Mantissa (23b)]

    Shifting each 16-bit pattern left by 16 bits zero-pads the lower 16 mantissa
    bits, preserving normal numbers, subnormals, signed zeros (-0.0), +/-Inf,
    and NaN payloads (with NaN quiet/signaling bits preserved in upper bits).
    """
    arr = np.asarray(raw_u16, dtype=np.dtype("<u2"))
    u32 = arr.astype(np.uint32)
    u32 <<= 16
    fp32 = u32.view(np.float32)
    return fp32.reshape(arr.shape)


def _natural_tensor_sort_key(name: str) -> tuple[int, int, str]:
    """Order embeddings first, transformer layers 0..N numerically, final norm last."""
    if "embed_tokens" in name:
        return (0, 0, name)
    match = _LAYER_KEY_RE.search(name)
    if match:
        return (1, int(match.group(1)), name)
    if name.startswith(("model.norm", "lm_head")):
        return (2, 0, name)
    return (3, 0, name)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise SafetensorsError(f"Duplicate key {key!r} in safetensors header.")
        obj[key] = value
    return obj


class SafetensorsFile:
    """Read-only, mmap-backed parser for a single ``.safetensors`` file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._file = self.path.open("rb")
        self._mm: mmap.mmap | None = None
        try:
            self._file.seek(0, 2)
            self.file_size: int = self._file.tell()
            if self.file_size < 8:
                raise SafetensorsError(
                    f"File too small ({self.file_size} bytes) to contain 8-byte header length."
                )

            self._file.seek(0)
            (self.header_size,) = struct.unpack("<Q", self._file.read(8))
            if self.header_size == 0 or self.header_size > MAX_HEADER_SIZE_BYTES:
                raise SafetensorsError(
                    f"Invalid header_size {self.header_size} (must be in 1..{MAX_HEADER_SIZE_BYTES})."
                )

            self.data_start: int = 8 + self.header_size
            if self.data_start > self.file_size:
                raise SafetensorsError(
                    f"Header end ({self.data_start}) exceeds file size ({self.file_size})."
                )

            raw_header = self._file.read(self.header_size)
            if len(raw_header) != self.header_size:
                raise SafetensorsError(
                    f"Truncated header: expected {self.header_size} bytes, got {len(raw_header)}."
                )

            try:
                header_text = raw_header.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise SafetensorsError(f"Header is not valid UTF-8: {exc}") from exc

            try:
                header_obj = json.loads(
                    header_text, object_pairs_hook=_reject_duplicate_keys
                )
            except json.JSONDecodeError as exc:
                raise SafetensorsError(f"Header is not valid JSON: {exc}") from exc

            if not isinstance(header_obj, dict):
                raise SafetensorsError("Top-level safetensors JSON header must be an object.")

            self._metadata: dict[str, str] = {}
            self._specs: dict[str, TensorSpec] = {}
            data_section_size = self.file_size - self.data_start
            self._parse_and_validate_header(header_obj, data_section_size)

            if self.file_size > 0:
                self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        except Exception:
            self.close()
            raise

    def _parse_and_validate_header(
        self,
        header_obj: dict[str, Any],
        data_section_size: int,
    ) -> None:
        intervals: list[tuple[int, int, str]] = []

        for key, value in header_obj.items():
            if not isinstance(key, str):
                raise SafetensorsError(f"Header key must be a string, got {type(key).__name__}.")

            if key == "__metadata__":
                if not isinstance(value, dict):
                    raise SafetensorsError("'__metadata__' must be a JSON object.")
                for mk, mv in value.items():
                    if not isinstance(mk, str) or not isinstance(mv, str):
                        raise SafetensorsError("'__metadata__' keys and values must be strings.")
                    self._metadata[mk] = mv
                continue

            if not isinstance(value, dict):
                raise SafetensorsError(f"Tensor entry '{key}' must be a JSON object.")

            dtype = value.get("dtype")
            if not isinstance(dtype, str) or dtype not in SAFETENSORS_DTYPES:
                raise SafetensorsError(f"Tensor '{key}' has unsupported dtype {dtype!r}.")

            raw_shape = value.get("shape")
            if not isinstance(raw_shape, list) or not all(
                isinstance(dim, int) and not isinstance(dim, bool) and dim >= 0
                for dim in raw_shape
            ):
                raise SafetensorsError(f"Tensor '{key}' has invalid shape {raw_shape!r}.")
            shape = tuple(raw_shape)

            raw_offsets = value.get("data_offsets")
            if (
                not isinstance(raw_offsets, list)
                or len(raw_offsets) != 2
                or not all(
                    isinstance(off, int) and not isinstance(off, bool)
                    for off in raw_offsets
                )
            ):
                raise SafetensorsError(
                    f"Tensor '{key}' has invalid data_offsets {raw_offsets!r}."
                )

            begin, end = raw_offsets
            if begin < 0 or end < begin or end > data_section_size:
                raise SafetensorsError(
                    f"Tensor '{key}' data_offsets [{begin}, {end}] out of bounds "
                    f"for data section of size {data_section_size}."
                )

            itemsize = SAFETENSORS_DTYPES[dtype][0]
            expected_nbytes = math.prod(shape) * itemsize
            if (end - begin) != expected_nbytes:
                raise SafetensorsError(
                    f"Tensor '{key}' byte span {end - begin} does not match "
                    f"shape {shape} * itemsize {itemsize} ({expected_nbytes})."
                )

            spec = TensorSpec(
                name=key,
                dtype=dtype,
                shape=shape,
                data_offsets=(begin, end),
            )
            self._specs[key] = spec
            if end > begin:
                intervals.append((begin, end, key))

        # Verify no two non-empty tensor buffers overlap inside the data section.
        intervals.sort(key=lambda item: (item[0], item[1]))
        prev_end = 0
        prev_name = "<data_start>"
        for begin, end, name in intervals:
            if begin < prev_end:
                raise SafetensorsError(
                    f"Tensor '{name}' [{begin}, {end}] overlaps with '{prev_name}' "
                    f"(ended at {prev_end})."
                )
            prev_end = end
            prev_name = name

    def __enter__(self) -> SafetensorsFile:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the memory map and underlying file descriptor."""
        if self._mm is not None:
            try:
                self._mm.close()
            except BufferError as exc:
                raise SafetensorsError(
                    "Cannot close: zero-copy tensor views are still alive; "
                    "use get_tensor(copy=True) or delete views first."
                ) from exc
            self._mm = None
        if self._file is not None and not self._file.closed:
            self._file.close()

    @property
    def metadata(self) -> dict[str, str]:
        """Return a shallow copy of the ``__metadata__`` dictionary."""
        return dict(self._metadata)

    def keys(self, natural_sort: bool = False) -> list[str]:
        """List tensor names in file header order, or natural layer order."""
        names = list(self._specs.keys())
        if natural_sort:
            names.sort(key=_natural_tensor_sort_key)
        return names

    def spec(self, name: str) -> TensorSpec:
        """Return the ``TensorSpec`` for ``name``."""
        try:
            return self._specs[name]
        except KeyError as exc:
            raise KeyError(f"Tensor '{name}' not found in {self.path}") from exc

    def __len__(self) -> int:
        return len(self._specs)

    def __contains__(self, name: object) -> bool:
        return name in self._specs

    def _ensure_open(self) -> mmap.mmap:
        if self._mm is None:
            raise RuntimeError(f"SafetensorsFile '{self.path}' is closed.")
        return self._mm

    def get_raw_view(self, name: str) -> np.ndarray:
        """Return a zero-copy NumPy view into the mmap buffer for ``name``.

        For ``BF16`` tensors, the returned array has dtype ``<u2`` (uint16).
        Note: On Windows, holding an active zero-copy view keeps the mmap
        buffer pointer exported; release views or use ``get_tensor(..., copy=True)``
        before calling ``close()``.
        """
        mm = self._ensure_open()
        tensor_spec = self.spec(name)
        _, np_dtype = SAFETENSORS_DTYPES[tensor_spec.dtype]
        begin, _ = tensor_spec.data_offsets
        if tensor_spec.num_elements == 0:
            return np.empty(tensor_spec.shape, dtype=np_dtype)
        flat = np.frombuffer(
            mm,
            dtype=np_dtype,
            count=tensor_spec.num_elements,
            offset=self.data_start + begin,
        )
        return flat.reshape(tensor_spec.shape)

    def get_raw_bf16(self, name: str) -> np.ndarray:
        """Return a zero-copy ``uint16`` view of a ``BF16`` tensor."""
        tensor_spec = self.spec(name)
        if tensor_spec.dtype != "BF16":
            raise SafetensorsError(
                f"Tensor '{name}' has dtype {tensor_spec.dtype}, expected BF16."
            )
        return self.get_raw_view(name)

    def get_tensor(
        self,
        name: str,
        dtype: np.dtype[Any] | type[Any] | None = np.float32,
        copy: bool = False,
    ) -> np.ndarray:
        """Load tensor ``name`` as a NumPy array.

        - If ``dtype`` is ``np.float32`` (default), ``BF16`` is promoted via
          ``bf16_to_fp32`` and other numeric dtypes are cast to ``float32``.
        - If ``dtype`` is ``None``, returns the native NumPy dtype (for ``BF16``,
          still promotes to ``np.float32`` since NumPy has no native bfloat16;
          use ``get_raw_bf16`` for raw uint16 words).
        - If ``copy=True``, guarantees the returned array owns its memory and
          does not hold a reference to the underlying mmap.
        """
        tensor_spec = self.spec(name)
        raw = self.get_raw_view(name)

        if tensor_spec.dtype == "BF16":
            arr = bf16_to_fp32(raw)
            if dtype is not None and np.dtype(dtype) != np.float32:
                arr = arr.astype(dtype, copy=False)
            return arr.copy() if copy else arr

        if dtype is None or raw.dtype == np.dtype(dtype):
            return raw.copy() if copy else raw

        return raw.astype(dtype, copy=True)
