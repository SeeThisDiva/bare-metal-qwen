"""From-scratch Byte-Level BPE tokenizer for Qwen2.5-0.5B-Instruct (pure stdlib).

Implements the exact tokenization pipeline defined by Qwen2.5's ``tokenizer.json``
and ``tokenizer_config.json`` using only Python's standard library:

1. Added-token extraction (longest-match first, before normalization when
   ``normalized=False``, supporting ``special=True`` and ``special=False``).
2. Unicode NFC normalization on non-special text segments.
3. Qwen2 regex pre-tokenization (contractions, letters, single digits,
   punctuation runs, and Unicode ``White_Space`` trailing/newline rules).
4. GPT-2 reversible byte-to-Unicode mapping (UTF-8 bytes -> 256 printable glyphs).
5. Rank-ordered Byte Pair Encoding (BPE) merges from ``merges.txt`` / ``tokenizer.json``.
6. Lossless streaming UTF-8 byte decoding across multi-token characters.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

# Exact 25 Unicode White_Space codepoints used by Rust regex/fancy-regex `\s`.
# Unlike Python `re`'s `\s`, this excludes ASCII control separators \x1c..\x1f.
_UNICODE_WS_CHARS = (
    "\t-\r \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000"
)

# Codepoints added to Unicode Letter (\p{L}) and Number (\p{N}) categories in
# Unicode 16.0 (used by Rust `tokenizers`) beyond Python 3.13's Unicode 15.1
# `unicodedata` tables, ensuring 100% parity across all 1,112,064 scalar values.
_UNICODE_EXTRA_L_RANGES: tuple[tuple[int, int], ...] = (
    (7305, 7306),
    (42955, 42957),
    (42970, 42972),
    (67008, 67059),
    (68938, 68965),
    (68975, 68997),
    (69314, 69316),
    (70528, 70537),
    (70539, 70539),
    (70542, 70542),
    (70544, 70581),
    (70583, 70583),
    (70609, 70609),
    (70611, 70611),
    (72640, 72672),
    (78944, 82938),
    (90368, 90397),
    (93504, 93548),
    (101631, 101631),
    (124368, 124397),
    (124400, 124400),
)

_UNICODE_EXTRA_N_RANGES: tuple[tuple[int, int], ...] = (
    (68928, 68937),
    (71376, 71395),
    (72688, 72697),
    (90416, 90425),
    (93552, 93561),
    (118000, 118009),
    (124401, 124410),
)

# Combining marks treated as Canonical_Combining_Class=0 (starters) by Rust
# `tokenizers` (`unicode-normalization` crate) relative to Python 3.13's
# Unicode 15.1 `unicodedata`. Keeping them as NFC boundaries ensures exact
# normalization parity without altering any standard NFC compositions.
_TOKENIZERS_CCC0_MARKS: tuple[int, ...] = (
    0x07FD, 0x0898, 0x0899, 0x089A, 0x089B, 0x089C, 0x089D, 0x089E, 0x089F,
    0x08CA, 0x08CB, 0x08CC, 0x08CD, 0x08CE, 0x08CF, 0x08D0, 0x08D1, 0x08D2,
    0x08D3, 0x09FE, 0x0C3C, 0x0D3B, 0x0D3C, 0x0EBA, 0x1715, 0x1ABF, 0x1AC0,
    0x1AC1, 0x1AC2, 0x1AC3, 0x1AC4, 0x1AC5, 0x1AC6, 0x1AC7, 0x1AC8, 0x1AC9,
    0x1ACA, 0x1ACB, 0x1ACC, 0x1ACD, 0x1ACE, 0x1DF6, 0x1DF7, 0x1DF8, 0x1DF9,
    0x1DFA, 0xA82C, 0x10D24, 0x10D25, 0x10D26, 0x10D27, 0x10EAB, 0x10EAC,
    0x10EFD, 0x10EFE, 0x10EFF, 0x10F46, 0x10F47, 0x10F48, 0x10F49, 0x10F4A,
    0x10F4B, 0x10F4C, 0x10F4D, 0x10F4E, 0x10F4F, 0x10F50, 0x10F82, 0x10F83,
    0x10F84, 0x10F85, 0x11070, 0x1133B, 0x1145E, 0x11839, 0x1183A, 0x1193D,
    0x1193E, 0x11943, 0x119E0, 0x11A34, 0x11A47, 0x11A99, 0x11D42, 0x11D44,
    0x11D45, 0x11D97, 0x11F41, 0x11F42, 0x16FF0, 0x16FF1, 0x1E08F, 0x1E130,
    0x1E131, 0x1E132, 0x1E133, 0x1E134, 0x1E135, 0x1E136, 0x1E2AE, 0x1E2EC,
    0x1E2ED, 0x1E2EE, 0x1E2EF, 0x1E4EC, 0x1E4ED, 0x1E4EE, 0x1E4EF,
)
_TOKENIZERS_CCC0_RE = re.compile(
    "([" + "".join(re.escape(chr(cp)) for cp in _TOKENIZERS_CCC0_MARKS) + "])"
)


def _normalize_nfc(text: str) -> str:
    """Apply NFC normalization matching Hugging Face ``tokenizers``."""
    if unicodedata.is_normalized("NFC", text):
        return text
    if not _TOKENIZERS_CCC0_RE.search(text):
        return unicodedata.normalize("NFC", text)
    parts = _TOKENIZERS_CCC0_RE.split(text)
    return "".join(
        p if (i % 2 == 1 or not p) else unicodedata.normalize("NFC", p)
        for i, p in enumerate(parts)
    )

_DEFAULT_CHAT_SYSTEM_PROMPT = (
    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
)
_MAX_BPE_CACHE_ENTRIES = 131_072
_MAX_BPE_CACHE_CHUNK_LEN = 256
_INF_RANK = 1_000_000_000


class TokenizerError(ValueError):
    """Raised when tokenizer assets or inputs violate format/vocabulary rules."""


@dataclass(frozen=True, slots=True)
class AddedToken:
    """Descriptor for an added or special vocabulary entry."""

    id: int
    content: str
    special: bool = True
    normalized: bool = False
    lstrip: bool = False
    rstrip: bool = False
    single_word: bool = False


@lru_cache(maxsize=1)
def bytes_to_unicode() -> dict[int, str]:
    """Return GPT-2's reversible bijection from raw bytes ``0..255`` to Unicode chars.

    Printable ASCII (``'!'..'~'``) and printable Latin-1 (``'¡'..'¬'``, ``'®'..'ÿ'``)
    map to themselves (188 bytes). The remaining 68 control/whitespace bytes map
    sequentially to Unicode codepoints ``U+0100..U+0143`` (``'Ā'..'Ń'``).
    """
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    offset = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + offset)
            offset += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


@lru_cache(maxsize=1)
def unicode_to_bytes() -> dict[str, int]:
    """Return the exact inverse of :func:`bytes_to_unicode`."""
    return {ch: b for b, ch in bytes_to_unicode().items()}


def _build_category_class(
    category_prefix: str,
    extra_ranges: tuple[tuple[int, int], ...],
) -> str:
    """Build a compact ``re`` character-class body for a Unicode general category."""
    extra_codepoints: set[int] = set()
    for lo, hi in extra_ranges:
        extra_codepoints.update(range(lo, hi + 1))

    ranges: list[tuple[int, int]] = []
    start: int | None = None
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            if start is not None:
                ranges.append((start, cp - 1))
                start = None
            continue
        in_cat = unicodedata.category(chr(cp))[0] == category_prefix or (
            cp in extra_codepoints
        )
        if in_cat:
            if start is None:
                start = cp
        elif start is not None:
            ranges.append((start, cp - 1))
            start = None

    if start is not None:
        ranges.append((start, 0x10FFFF))

    parts: list[str] = []
    for a, b in ranges:
        if a == b:
            parts.append(re.escape(chr(a)))
        else:
            parts.append(f"{re.escape(chr(a))}-{re.escape(chr(b))}")
    return "".join(parts)


@lru_cache(maxsize=1)
def _compile_qwen2_pretokenizer_regex() -> re.Pattern[str]:
    """Compile Qwen2.5's pre-tokenizer regex using only Python stdlib ``re``."""
    letter_cls = _build_category_class("L", _UNICODE_EXTRA_L_RANGES)
    number_cls = _build_category_class("N", _UNICODE_EXTRA_N_RANGES)
    ws_cls = _UNICODE_WS_CHARS
    pattern = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|"
        rf"[^\r\n{letter_cls}{number_cls}]?[{letter_cls}]+|"
        rf"[{number_cls}]|"
        rf" ?[^{ws_cls}{letter_cls}{number_cls}]+[\r\n]*|"
        rf"[{ws_cls}]*[\r\n]+|"
        rf"[{ws_cls}]+(?![^{ws_cls}])|"
        rf"[{ws_cls}]+"
    )
    return re.compile(pattern)


def _extract_token_str(value: Any) -> str | None:
    """Extract token text from either a plain string or an HF AddedToken dict."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("content"), str):
        return value["content"]
    return None


def _parse_added_tokens_list(raw_added: Any) -> list[AddedToken]:
    """Parse the ``added_tokens`` list from ``tokenizer.json``."""
    if raw_added is None:
        return []
    if not isinstance(raw_added, list):
        raise TokenizerError("'added_tokens' in tokenizer.json must be a list.")

    parsed: list[AddedToken] = []
    for idx, item in enumerate(raw_added):
        if not isinstance(item, dict):
            raise TokenizerError(f"added_tokens[{idx}] must be an object.")
        tid = item.get("id")
        content = item.get("content")
        if not isinstance(tid, int) or isinstance(tid, bool) or tid < 0:
            raise TokenizerError(f"added_tokens[{idx}] has invalid id {tid!r}.")
        if not isinstance(content, str) or not content:
            raise TokenizerError(f"added_tokens[{idx}] has invalid content {content!r}.")
        parsed.append(
            AddedToken(
                id=tid,
                content=content,
                special=bool(item.get("special", True)),
                normalized=bool(item.get("normalized", False)),
                lstrip=bool(item.get("lstrip", False)),
                rstrip=bool(item.get("rstrip", False)),
                single_word=bool(item.get("single_word", False)),
            )
        )
    return parsed


def _parse_added_tokens_decoder(raw_decoder: Any) -> list[AddedToken]:
    """Parse ``added_tokens_decoder`` from ``tokenizer_config.json``."""
    if raw_decoder is None:
        return []
    if not isinstance(raw_decoder, dict):
        raise TokenizerError("'added_tokens_decoder' must be an object.")

    parsed: list[AddedToken] = []
    for key, item in raw_decoder.items():
        try:
            tid = int(key)
        except (TypeError, ValueError) as exc:
            raise TokenizerError(
                f"Invalid token id key {key!r} in added_tokens_decoder."
            ) from exc
        if tid < 0 or not isinstance(item, dict):
            raise TokenizerError(f"Invalid added_tokens_decoder entry for id {tid}.")
        content = item.get("content")
        if not isinstance(content, str) or not content:
            raise TokenizerError(
                f"added_tokens_decoder[{tid}] has invalid content {content!r}."
            )
        parsed.append(
            AddedToken(
                id=tid,
                content=content,
                special=bool(item.get("special", True)),
                normalized=bool(item.get("normalized", False)),
                lstrip=bool(item.get("lstrip", False)),
                rstrip=bool(item.get("rstrip", False)),
                single_word=bool(item.get("single_word", False)),
            )
        )
    parsed.sort(key=lambda t: t.id)
    return parsed


def _parse_merges_entries(raw_merges: Sequence[Any]) -> list[tuple[str, str]]:
    """Parse BPE merges from either ``'a b'`` strings or ``['a', 'b']`` pairs."""
    merges: list[tuple[str, str]] = []
    for idx, entry in enumerate(raw_merges):
        if isinstance(entry, str):
            parts = entry.split(" ")
            if len(parts) != 2 or not parts[0] or not parts[1]:
                raise TokenizerError(
                    f"Malformed merge string at index {idx}: {entry!r}"
                )
            merges.append((parts[0], parts[1]))
        elif isinstance(entry, (list, tuple)) and len(entry) == 2:
            left, right = entry
            if (
                not isinstance(left, str)
                or not isinstance(right, str)
                or not left
                or not right
            ):
                raise TokenizerError(f"Malformed merge pair at index {idx}: {entry!r}")
            merges.append((left, right))
        else:
            raise TokenizerError(
                f"Unsupported merge entry type at index {idx}: {entry!r}"
            )
    return merges


def _load_tokenizer_config(
    config_path: Path | None,
) -> tuple[str | None, str | None, str | None, str | None, list[AddedToken]]:
    """Read optional ``tokenizer_config.json`` metadata."""
    if config_path is None or not config_path.is_file():
        return None, None, None, None, []
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TokenizerError(f"Failed to read {config_path}: {exc}") from exc
    if not isinstance(cfg, dict):
        raise TokenizerError(f"Expected JSON object in {config_path}.")

    eos_token = _extract_token_str(cfg.get("eos_token"))
    pad_token = _extract_token_str(cfg.get("pad_token"))
    bos_token = _extract_token_str(cfg.get("bos_token"))
    raw_template = cfg.get("chat_template")
    chat_template = raw_template if isinstance(raw_template, str) else None
    added = _parse_added_tokens_decoder(cfg.get("added_tokens_decoder"))
    return eos_token, pad_token, bos_token, chat_template, added


class BPETokenizer:
    """Pure-Python Byte-Level BPE tokenizer compatible with Qwen2.5-0.5B-Instruct."""

    def __init__(
        self,
        vocab: Mapping[str, int],
        merges: Sequence[tuple[str, str]],
        *,
        added_tokens: Sequence[AddedToken] = (),
        normalize_nfc: bool = True,
        eos_token: str | None = "<|im_end|>",
        pad_token: str | None = "<|endoftext|>",
        bos_token: str | None = None,
        chat_template: str | None = None,
    ) -> None:
        if not vocab:
            raise TokenizerError("Base BPE vocabulary must not be empty.")

        self._vocab: dict[str, int] = {}
        self._id_to_token: dict[int, str] = {}
        for tok, tid in vocab.items():
            if not isinstance(tok, str) or not tok:
                raise TokenizerError(f"Invalid vocab token key: {tok!r}")
            if not isinstance(tid, int) or isinstance(tid, bool) or tid < 0:
                raise TokenizerError(f"Invalid vocab token id {tid!r} for {tok!r}.")
            if tid in self._id_to_token:
                raise TokenizerError(
                    f"Duplicate vocab token id {tid} for {tok!r} and "
                    f"{self._id_to_token[tid]!r}."
                )
            self._vocab[tok] = tid
            self._id_to_token[tid] = tok

        self._merge_ranks: dict[tuple[str, str], int] = {}
        for rank, pair in enumerate(merges):
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise TokenizerError(f"Merge entry at rank {rank} must be a 2-tuple.")
            left, right = pair
            if left not in self._vocab or right not in self._vocab:
                raise TokenizerError(
                    f"Merge rank {rank} references unknown symbol(s): {pair!r}"
                )
            merged = left + right
            if merged not in self._vocab:
                raise TokenizerError(
                    f"Merged token {merged!r} at rank {rank} is missing from vocab."
                )
            if pair in self._merge_ranks:
                raise TokenizerError(f"Duplicate merge pair at rank {rank}: {pair!r}")
            self._merge_ranks[pair] = rank

        self._added_by_content: dict[str, AddedToken] = {}
        self._added_by_id: dict[int, AddedToken] = {}
        for at in added_tokens:
            if not at.content:
                raise TokenizerError("AddedToken content must be non-empty.")
            if at.id < 0:
                raise TokenizerError(f"AddedToken id must be non-negative, got {at.id}.")
            existing_by_id = self._id_to_token.get(at.id)
            if existing_by_id is not None and existing_by_id != at.content:
                raise TokenizerError(
                    f"AddedToken id {at.id} ({at.content!r}) collides with "
                    f"existing token {existing_by_id!r}."
                )
            existing_by_str = self._added_by_content.get(at.content)
            if existing_by_str is not None and existing_by_str.id != at.id:
                raise TokenizerError(
                    f"Duplicate AddedToken {at.content!r} with conflicting IDs "
                    f"{existing_by_str.id} and {at.id}."
                )
            self._added_by_content[at.content] = at
            self._added_by_id[at.id] = at
            self._id_to_token[at.id] = at.content

        self._special_ids: frozenset[int] = frozenset(
            at.id for at in self._added_by_id.values() if at.special
        )

        b2u = bytes_to_unicode()
        u2b = unicode_to_bytes()
        self._byte_to_char: tuple[str, ...] = tuple(b2u[b] for b in range(256))
        self._single_byte_token_ids: tuple[int | None, ...] = tuple(
            self._vocab.get(self._byte_to_char[b]) for b in range(256)
        )

        # Precompute exact UTF-8 byte sequence for every token ID so decode()
        # can concatenate raw bytes across tokens before UTF-8 decoding.
        self._id_to_bytes: dict[int, bytes] = {}
        for tid, tok in self._id_to_token.items():
            if tid in self._added_by_id:
                self._id_to_bytes[tid] = tok.encode("utf-8")
            else:
                try:
                    self._id_to_bytes[tid] = bytes(u2b[ch] for ch in tok)
                except KeyError:
                    self._id_to_bytes[tid] = tok.encode("utf-8")

        self._normalize_nfc = normalize_nfc
        self._eos_token = eos_token
        self._pad_token = pad_token
        self._bos_token = bos_token
        self._chat_template = chat_template

        self._pre_re = _compile_qwen2_pretokenizer_regex()
        self._bpe_cache: dict[str, tuple[int, ...]] = {}
        self._split_re_cache: dict[
            frozenset[str], tuple[re.Pattern[str], bool, tuple[str, ...]] | None
        ] = {}

        # Pre-populate split regexes for default "all" active added tokens.
        self._all_raw_added = frozenset(
            at.content for at in self._added_by_id.values() if not at.normalized
        )
        self._all_norm_added = frozenset(
            at.content for at in self._added_by_id.values() if at.normalized
        )

    @classmethod
    def from_tokenizer_json(
        cls,
        path: str | Path,
        tokenizer_config_path: str | Path | None = None,
    ) -> BPETokenizer:
        """Load tokenizer from Hugging Face ``tokenizer.json`` (and optional config)."""
        json_path = Path(path)
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise TokenizerError(f"Failed to parse {json_path}: {exc}") from exc
        if not isinstance(data, dict):
            raise TokenizerError(f"Expected JSON object in {json_path}.")

        model = data.get("model")
        if not isinstance(model, dict) or model.get("type") != "BPE":
            model_type = model.get("type") if isinstance(model, dict) else None
            raise TokenizerError(
                f"Expected BPE model in {json_path}, got {model_type!r}."
            )

        vocab = model.get("vocab")
        raw_merges = model.get("merges")
        if not isinstance(vocab, dict):
            raise TokenizerError(f"Missing or invalid 'model.vocab' in {json_path}.")
        if not isinstance(raw_merges, list):
            raise TokenizerError(f"Missing or invalid 'model.merges' in {json_path}.")

        merges = _parse_merges_entries(raw_merges)
        added_tokens = _parse_added_tokens_list(data.get("added_tokens"))

        normalizer = data.get("normalizer")
        normalize_nfc = (
            isinstance(normalizer, dict) and normalizer.get("type") == "NFC"
        )

        cfg_path = Path(tokenizer_config_path) if tokenizer_config_path else None
        eos_tok, pad_tok, bos_tok, chat_tpl, _ = _load_tokenizer_config(cfg_path)

        return cls(
            vocab=vocab,
            merges=merges,
            added_tokens=added_tokens,
            normalize_nfc=normalize_nfc,
            eos_token=eos_tok if cfg_path is not None else "<|im_end|>",
            pad_token=pad_tok if cfg_path is not None else "<|endoftext|>",
            bos_token=bos_tok,
            chat_template=chat_tpl,
        )

    @classmethod
    def from_files(
        cls,
        vocab_path: str | Path,
        merges_path: str | Path,
        tokenizer_config_path: str | Path | None = None,
    ) -> BPETokenizer:
        """Load tokenizer directly from ``vocab.json``, ``merges.txt``, and optional config."""
        v_path = Path(vocab_path)
        m_path = Path(merges_path)
        try:
            vocab = json.loads(v_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise TokenizerError(f"Failed to parse {v_path}: {exc}") from exc
        if not isinstance(vocab, dict):
            raise TokenizerError(f"Expected JSON object in {v_path}.")

        try:
            lines = m_path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            raise TokenizerError(f"Failed to read {m_path}: {exc}") from exc

        if lines and lines[0].startswith("#version"):
            lines = lines[1:]
        merges = _parse_merges_entries([ln for ln in lines if ln.strip()])

        cfg_path = Path(tokenizer_config_path) if tokenizer_config_path else None
        eos_tok, pad_tok, bos_tok, chat_tpl, added = _load_tokenizer_config(cfg_path)

        return cls(
            vocab=vocab,
            merges=merges,
            added_tokens=added,
            normalize_nfc=True,
            eos_token=eos_tok if cfg_path is not None else "<|im_end|>",
            pad_token=pad_tok if cfg_path is not None else "<|endoftext|>",
            bos_token=bos_tok,
            chat_template=chat_tpl,
        )

    @classmethod
    def from_pretrained(cls, model_dir: str | Path) -> BPETokenizer:
        """Load tokenizer from a local Hugging Face model directory."""
        root = Path(model_dir)
        cfg_path = root / "tokenizer_config.json"
        cfg_arg = cfg_path if cfg_path.is_file() else None

        tok_json = root / "tokenizer.json"
        if tok_json.is_file():
            return cls.from_tokenizer_json(tok_json, tokenizer_config_path=cfg_arg)

        vocab_path = root / "vocab.json"
        merges_path = root / "merges.txt"
        if vocab_path.is_file() and merges_path.is_file():
            return cls.from_files(
                vocab_path, merges_path, tokenizer_config_path=cfg_arg
            )

        raise FileNotFoundError(
            f"Tokenizer files not found in '{root}'. Expected 'tokenizer.json' "
            "or ('vocab.json' and 'merges.txt')."
        )

    @property
    def base_vocab_size(self) -> int:
        """Number of base BPE tokens (excluding added/special tokens)."""
        return len(self._vocab)

    @property
    def vocab_size(self) -> int:
        """Total vocabulary size including base BPE and added tokens."""
        return len(self._id_to_token)

    @property
    def num_merges(self) -> int:
        """Total number of BPE merge rules."""
        return len(self._merge_ranks)

    @property
    def added_tokens(self) -> tuple[AddedToken, ...]:
        """All registered added/special tokens sorted by token ID."""
        return tuple(self._added_by_id[tid] for tid in sorted(self._added_by_id))

    @property
    def normalize_nfc(self) -> bool:
        """Whether Unicode NFC normalization is applied prior to pre-tokenization."""
        return self._normalize_nfc

    @property
    def eos_token(self) -> str | None:
        return self._eos_token

    @property
    def pad_token(self) -> str | None:
        return self._pad_token

    @property
    def bos_token(self) -> str | None:
        return self._bos_token

    @property
    def chat_template(self) -> str | None:
        return self._chat_template

    @property
    def eos_token_id(self) -> int | None:
        return self.token_to_id(self._eos_token) if self._eos_token else None

    @property
    def pad_token_id(self) -> int | None:
        return self.token_to_id(self._pad_token) if self._pad_token else None

    @property
    def bos_token_id(self) -> int | None:
        return self.token_to_id(self._bos_token) if self._bos_token else None

    @property
    def im_start_id(self) -> int | None:
        return self.token_to_id("<|im_start|>")

    @property
    def im_end_id(self) -> int | None:
        return self.token_to_id("<|im_end|>")

    def token_to_id(self, token: str) -> int | None:
        """Look up the integer ID for a base or added token string."""
        added = self._added_by_content.get(token)
        if added is not None:
            return added.id
        return self._vocab.get(token)

    def id_to_token(self, token_id: int) -> str:
        """Return the raw token string for ``token_id``, raising if out of range."""
        if not isinstance(token_id, int) or isinstance(token_id, bool):
            raise TokenizerError(f"Token ID must be an int, got {token_id!r}.")
        try:
            return self._id_to_token[token_id]
        except KeyError as exc:
            raise TokenizerError(f"Unknown token ID: {token_id}") from exc

    def _get_split_spec(
        self, tokens: frozenset[str]
    ) -> tuple[re.Pattern[str], bool, tuple[str, ...]] | None:
        """Return a cached ``(regex, has_flags, ordered_tokens)`` spec for ``tokens``."""
        if not tokens:
            return None
        if tokens in self._split_re_cache:
            return self._split_re_cache[tokens]
        ordered = tuple(sorted(tokens, key=lambda s: (-len(s), s)))
        has_flags = any(
            (at := self._added_by_content[s]).lstrip or at.rstrip or at.single_word
            for s in ordered
        )
        if not has_flags:
            compiled = re.compile("(" + "|".join(re.escape(s) for s in ordered) + ")")
        else:
            branches: list[str] = []
            for s in ordered:
                at = self._added_by_content[s]
                left_ws = r"[ \t]*" if at.lstrip else ""
                left_sw = r"(?<!\w)" if at.single_word else ""
                right_sw = r"(?!\w)" if at.single_word else ""
                right_ws = r"[ \t]*" if at.rstrip else ""
                branches.append(f"{left_ws}{left_sw}{re.escape(s)}{right_sw}{right_ws}")
            compiled = re.compile("(" + "|".join(branches) + ")")
        spec = (compiled, has_flags, ordered)
        self._split_re_cache[tokens] = spec
        return spec

    def _match_flagged_added_token(
        self, span: str, ordered: tuple[str, ...]
    ) -> AddedToken | None:
        """Resolve a matched span (possibly with stripped whitespace) to its AddedToken."""
        for s in ordered:
            at = self._added_by_content[s]
            if not at.lstrip and not at.rstrip:
                if span == s:
                    return at
            elif at.lstrip and not at.rstrip:
                if span.endswith(s) and all(
                    ch in " \t" for ch in span[: len(span) - len(s)]
                ):
                    return at
            elif not at.lstrip and at.rstrip:
                if span.startswith(s) and all(ch in " \t" for ch in span[len(s) :]):
                    return at
            else:
                idx = span.find(s)
                if (
                    idx != -1
                    and all(ch in " \t" for ch in span[:idx])
                    and all(ch in " \t" for ch in span[idx + len(s) :])
                ):
                    return at
        return None

    def _split_with_spec(
        self,
        text: str,
        active: frozenset[str],
        spec: tuple[re.Pattern[str], bool, tuple[str, ...]] | None,
    ) -> list[tuple[str, int | None]]:
        """Split ``text`` into ``(segment, added_token_id_or_None)`` pairs."""
        if spec is None:
            return [(text, None)] if text else []
        regex, has_flags, ordered = spec
        if not has_flags:
            out: list[tuple[str, int | None]] = []
            for part in regex.split(text):
                if not part:
                    continue
                if part in active:
                    out.append((part, self._added_by_content[part].id))
                else:
                    out.append((part, None))
            return out

        out = []
        pos = 0
        for m in regex.finditer(text):
            if m.start() > pos:
                out.append((text[pos : m.start()], None))
            span = m.group(0)
            at = self._match_flagged_added_token(span, ordered)
            if at is not None:
                out.append((span, at.id))
            else:
                out.append((span, None))
            pos = m.end()
        if pos < len(text):
            out.append((text[pos:], None))
        return out

    def _resolve_active_added_tokens(
        self,
        allowed_special: Literal["all", "none"] | AbstractSet[str],
    ) -> tuple[frozenset[str], frozenset[str]]:
        """Resolve which non-normalized and normalized added tokens are active."""
        if allowed_special == "all":
            return self._all_raw_added, self._all_norm_added
        if allowed_special == "none":
            return frozenset(), frozenset()
        if isinstance(allowed_special, AbstractSet):
            raw_set: set[str] = set()
            norm_set: set[str] = set()
            for tok in allowed_special:
                at = self._added_by_content.get(tok)
                if at is None:
                    raise TokenizerError(
                        f"Unknown special/added token in allowed_special: {tok!r}"
                    )
                if at.normalized:
                    norm_set.add(tok)
                else:
                    raw_set.add(tok)
            return frozenset(raw_set), frozenset(norm_set)
        raise TypeError(
            "allowed_special must be 'all', 'none', or a set of token strings."
        )

    def _bpe_encode_chunk(self, chunk: str) -> tuple[int, ...]:
        """Apply rank-ordered BPE merges to a single pre-tokenized chunk."""
        cached = self._bpe_cache.get(chunk)
        if cached is not None:
            return cached

        raw = chunk.encode("utf-8")
        if len(raw) == 1:
            tid = self._single_byte_token_ids[raw[0]]
            if tid is None:
                raise TokenizerError(
                    f"Single-byte glyph {self._byte_to_char[raw[0]]!r} missing from vocab."
                )
            res = (tid,)
            if len(self._bpe_cache) < _MAX_BPE_CACHE_ENTRIES:
                self._bpe_cache[chunk] = res
            return res

        byte_to_char = self._byte_to_char
        word = [byte_to_char[b] for b in raw]
        merge_ranks = self._merge_ranks

        while len(word) > 1:
            best_rank = _INF_RANK
            best_pair: tuple[str, str] | None = None
            prev = word[0]
            for i in range(1, len(word)):
                cur = word[i]
                pair = (prev, cur)
                rank = merge_ranks.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair
                prev = cur

            if best_pair is None:
                break

            p0, p1 = best_pair
            merged_sym = p0 + p1
            new_word: list[str] = []
            i = 0
            n = len(word)
            while i < n:
                if i < n - 1 and word[i] == p0 and word[i + 1] == p1:
                    new_word.append(merged_sym)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word

        vocab = self._vocab
        try:
            ids = tuple(vocab[sym] for sym in word)
        except KeyError as exc:
            raise TokenizerError(
                f"BPE produced symbol {exc.args[0]!r} absent from vocabulary."
            ) from exc

        if (
            len(chunk) <= _MAX_BPE_CACHE_CHUNK_LEN
            and len(self._bpe_cache) < _MAX_BPE_CACHE_ENTRIES
        ):
            self._bpe_cache[chunk] = ids
        return ids

    def _encode_plain_segment(self, text: str, out: list[int]) -> None:
        """Pre-tokenize a normalized plain text segment and append BPE token IDs."""
        if not text:
            return
        for chunk in self._pre_re.findall(text):
            out.extend(self._bpe_encode_chunk(chunk))

    def encode(
        self,
        text: str,
        *,
        allowed_special: Literal["all", "none"] | AbstractSet[str] = "all",
    ) -> list[int]:
        """Encode ``text`` into a list of Qwen2.5 token IDs."""
        if not isinstance(text, str):
            raise TypeError(f"Expected str for encode(), got {type(text).__name__}.")
        if not text:
            return []

        raw_added, norm_added = self._resolve_active_added_tokens(allowed_special)
        raw_spec = self._get_split_spec(raw_added)
        norm_spec = self._get_split_spec(norm_added)

        out: list[int] = []
        for part, raw_tid in self._split_with_spec(text, raw_added, raw_spec):
            if raw_tid is not None:
                out.append(raw_tid)
                continue

            norm_part = _normalize_nfc(part) if self._normalize_nfc else part
            for sub, norm_tid in self._split_with_spec(norm_part, norm_added, norm_spec):
                if norm_tid is not None:
                    out.append(norm_tid)
                else:
                    self._encode_plain_segment(sub, out)

        return out

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode ``text`` treating any special/added tokens as ordinary text."""
        return self.encode(text, allowed_special="none")

    def decode(
        self,
        token_ids: Iterable[int],
        *,
        skip_special_tokens: bool = False,
    ) -> str:
        """Decode token IDs back into a UTF-8 string.

        Accumulates raw byte buffers across all kept tokens before UTF-8 decoding
        so multi-byte characters split across BPE subwords reconstruct losslessly.
        """
        chunks: list[bytes] = []
        id_to_bytes = self._id_to_bytes
        special_ids = self._special_ids

        for tid in token_ids:
            if not isinstance(tid, int) or isinstance(tid, bool):
                raise TokenizerError(f"Token ID must be an int, got {tid!r}.")
            raw = id_to_bytes.get(tid)
            if raw is None:
                raise TokenizerError(f"Unknown token ID in decode(): {tid}")
            if skip_special_tokens and tid in special_ids:
                continue
            chunks.append(raw)

        return b"".join(chunks).decode("utf-8", errors="replace")

    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        add_generation_prompt: bool = True,
        tokenize: bool = True,
    ) -> list[int] | str:
        """Render Qwen2.5 ChatML conversation messages and optionally encode to IDs.

        When ``tokenize=True``, ChatML delimiters are emitted structurally as
        control token IDs and message roles/contents are encoded with
        ``encode_ordinary`` so untrusted message text cannot inject fake turns.
        """
        turns: list[tuple[str, str]] = []
        if not messages or messages[0].get("role") != "system":
            turns.append(("system", _DEFAULT_CHAT_SYSTEM_PROMPT))
        for msg in messages:
            turns.append((msg["role"], msg.get("content", "")))

        if not tokenize:
            parts = [f"<|im_start|>{role}\n{content}<|im_end|>\n" for role, content in turns]
            if add_generation_prompt:
                parts.append("<|im_start|>assistant\n")
            return "".join(parts)

        im_start = self.im_start_id
        im_end = self.im_end_id
        if im_start is None or im_end is None:
            raise TokenizerError(
                "Chat template requires '<|im_start|>' and '<|im_end|>' special tokens."
            )

        ids: list[int] = []
        newline_ids = self.encode_ordinary("\n")
        for role, content in turns:
            ids.append(im_start)
            ids.extend(self.encode_ordinary(f"{role}\n{content}"))
            ids.append(im_end)
            ids.extend(newline_ids)
        if add_generation_prompt:
            ids.append(im_start)
            ids.extend(self.encode_ordinary("assistant\n"))
        return ids
