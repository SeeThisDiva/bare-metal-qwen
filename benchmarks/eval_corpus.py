"""Deterministic multi-domain held-out corpus for perplexity evaluation across Phases 6–7."""

from __future__ import annotations

from engine.tokenizer import BPETokenizer

HELD_OUT_EVAL_TEXT = (
    "In numerical linear algebra and modern machine learning systems, memory bandwidth "
    "often dictates autoregressive token generation latency far more strongly than peak "
    "floating-point arithmetic throughput. When a transformer decodes one token at a time, "
    "each linear projection performs a matrix-vector product whose arithmetic intensity is "
    "close to one operation per loaded parameter byte. Consequently, compressing weights from "
    "32-bit floating point to 8-bit or 4-bit representations reduces memory traffic by roughly "
    "four to eight times while preserving the vast majority of next-token probability mass.\n\n"
    "Grouped-query attention further reduces memory pressure during long-context generation. "
    "Instead of storing independent key and value vectors for every query head, a compact "
    "model shares each key-value head across a fixed group of query heads. With fourteen query "
    "heads and two key-value heads, the cache shrinks by a factor of seven without requiring "
    "any changes to the feed-forward layers or rotary position embeddings.\n\n"
    "Rotary position embeddings encode relative token distances directly inside attention dot "
    "products by rotating pairs of coordinates through position-dependent angles. Because "
    "each rotation matrix is orthogonal, norms are preserved and the inner product between a "
    "rotated query at position m and a rotated key at position n depends solely on their "
    "displacement m minus n. Combined with causal masking, this ensures every generated token "
    "attends exclusively to preceding positions in the sequence.\n\n"
    "def binary_search(sorted_values: list[int], target: int) -> int:\n"
    "    low, high = 0, len(sorted_values) - 1\n"
    "    while low <= high:\n"
    "        mid = low + (high - low) // 2\n"
    "        if sorted_values[mid] == target:\n"
    "            return mid\n"
    "        if sorted_values[mid] < target:\n"
    "            low = mid + 1\n"
    "        else:\n"
    "            high = mid - 1\n"
    "    return -1\n\n"
    "Historically, the transition from vacuum tubes to silicon transistors and integrated "
    "circuits enabled exponential improvements in compute density, culminating in massively "
    "parallel graphics processors capable of executing thousands of concurrent threads across "
    "shared on-chip memory tiles. Carefully aligning warp reductions and minimizing host-to-device "
    "synchronization remain essential engineering practices for achieving predictable tail latency."
)


def get_eval_token_ids(
    tokenizer: BPETokenizer,
    max_tokens: int | None = None,
) -> list[int]:
    """Encode the deterministic held-out evaluation corpus."""
    ids = tokenizer.encode(HELD_OUT_EVAL_TEXT)
    if max_tokens is not None:
        return ids[:max_tokens]
    return ids
