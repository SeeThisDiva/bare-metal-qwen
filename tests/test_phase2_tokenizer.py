"""Phase 2 verification tests: pure-Python BPE tokenizer & 10,000-string parity."""

from __future__ import annotations

import json
import random
import unicodedata
from pathlib import Path

import pytest
from tokenizers import Tokenizer as HFTokenizer

from engine.download import ensure_model_downloaded
from engine.tokenizer import (
    AddedToken,
    BPETokenizer,
    TokenizerError,
    bytes_to_unicode,
    unicode_to_bytes,
)

# Exact 25 Unicode White_Space codepoints.
UNICODE_WHITESPACE_CPS: tuple[int, ...] = (
    0x0009,
    0x000A,
    0x000B,
    0x000C,
    0x000D,
    0x0020,
    0x0085,
    0x00A0,
    0x1680,
    0x2000,
    0x2001,
    0x2002,
    0x2003,
    0x2004,
    0x2005,
    0x2006,
    0x2007,
    0x2008,
    0x2009,
    0x200A,
    0x2028,
    0x2029,
    0x202F,
    0x205F,
    0x3000,
)

QWEN25_ADDED_TOKEN_STRINGS: tuple[str, ...] = (
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|object_ref_start|>",
    "<|object_ref_end|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|quad_start|>",
    "<|quad_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<tool_call>",
    "</tool_call>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
    "<|repo_name|>",
    "<|file_sep|>",
)


def build_10k_verification_corpus(seed: int = 202602) -> list[str]:
    """Generate a deterministic, diverse 10,000-string verification corpus."""
    rng = random.Random(seed)
    corpus: list[str] = []

    # 1. English prose, contractions, punctuation bursts, and numbers (1,500 strings).
    subjects = [
        "Alice",
        "The kernel",
        "Our inference engine",
        "Byte-pair encoding",
        "Qwen2.5",
        "The benchmark harness",
        "Someone",
        "They",
        "We",
        "It",
    ]
    contractions = [
        "'s", "'t", "'re", "'ve", "'m", "'ll", "'d",
        "'S", "'T", "'RE", "'Re", "'VE", "'Ve", "'M", "'LL", "'Ll", "'D",
        "'\u017f",
    ]
    verbs = [
        "compiles",
        "tokenizes",
        "verifies",
        "aligns",
        "allocates",
        "decodes",
        "caches",
        "normalizes",
    ]
    puncts = ["!", "?", "...", "?!", "--", "::", ";;", "()[]{}", "\"''\"", ",.;:"]
    unicode_digits = ["0123456789", "٣٤٥", "१२३", "𝟙𝟚𝟛", "½¾⅓", "⁴²"]
    for i in range(1500):
        mode = i % 5
        if mode == 0:
            s = (
                f"{rng.choice(subjects)}{rng.choice(contractions)} "
                f"{rng.choice(verbs)} {rng.randint(0, 999999)} tokens"
                f"{rng.choice(puncts)}"
            )
        elif mode == 1:
            s = (
                f"Value={rng.uniform(-1e6, 1e6):.6f}, sci={rng.uniform(1, 9):.3e}, "
                f"hex=0x{rng.randrange(1, 0xFFFFFF):x}, pct={rng.randint(0, 100)}%"
            )
        elif mode == 2:
            s = (
                f"{rng.choice(subjects)} {rng.choice(verbs)} "
                + " ".join(rng.choices(unicode_digits, k=3))
                + f" #{i}"
            )
        elif mode == 3:
            s = (
                f"Don't, won't, can't, you've, they'LL, we'Re, I'M, she'D — "
                f"case #{i}: {rng.choice(puncts)}"
            )
        else:
            words = rng.choices(
                [
                    "alpha", "beta", "gamma", "delta", "tensor", "matrix", "logit",
                    "attention", "softmax", "residual", "vocab", "merge", "utf8",
                ],
                k=rng.randint(2, 12),
            )
            s = " ".join(words) + rng.choice(["", ".", "!", "?"])
        corpus.append(s)

    # 2. Source code, paths, JSON, SQL, Markdown, and special-token lookalikes (1,500 strings).
    code_templates = [
        lambda i: f"def fn_{i}(x: list[int]) -> int:\n    return sum(v * 2 for v in x if v > {i % 7})\n",
        lambda i: f"__global__ void gemm_{i}(const float* A, float* C, int N) {{ int idx = blockIdx.x * blockDim.x + threadIdx.x; if (idx < N) C[idx] = A[idx] * 0.5f; }}",
        lambda i: json.dumps({"id": i, "path": f"C:\\Users\\Dev\\file_{i}.py", "tags": ["bpe", "qwen2.5", "ok"]}),
        lambda i: f"SELECT id, name FROM models WHERE params > {i * 100} AND dtype = 'BF16' ORDER BY id DESC LIMIT 10;",
        lambda i: f"# Heading {i}\n- **Item** `{i}`: [link](https://example.com/{i}?a=1&b=2)\n```py\nx = {i} << 16\n```\n",
        lambda i: f"C:\\Program Files\\Inference\\v{i % 10}\\model.safetensors --flag={i}",
        lambda i: f"<|im_start|not_closed {i} <|endoftext <tool_call_fake> <tag attr='val_{i}'>x &amp; y</tag>",
        lambda i: r"r'(?i:\'s|\'t)|[^\r\n\p{L}\p{N}]?\p{L}+' // regex #" + str(i),
    ]
    for i in range(1500):
        corpus.append(code_templates[i % len(code_templates)](i))

    # 3. Multilingual scripts (NFC + deliberate NFD/NFKD decomposed forms) (2,000 strings).
    script_snippets = [
        "你好世界！这是一个从零开始的推理引擎。",
        "東京の天気は晴れです。カタカナとひらがなと漢字123。",
        "안녕하세요! 한국어 토크나이저 테스트입니다.",
        "مرحبا بالعالم! اختبار المعالجة اللغوية 42.",
        "שלום עולם! בדיקת טוקניזר בעברית.",
        "Bonjour le monde ! Test d'encodage multilingue 123.",
        "สวัสดีชาวโลก ทดสอบภาษาไทยและตัวเลข ๙๘๗",
        "Привет, мир! Проверка кириллицы и чисел №42.",
        "Γειά σου Κόσμε! Δοκιμή ελληνικών χαρακτήρων.",
        "Xin chào thế giới! Tiếng Việt có dấu đầy đủ: ệ, ồ, ử, ă, đ.",
        "Café, naïve, résumé, façade,über, mañana, Ångström, Łódź.",
    ]
    hangul_jamo = ["\u1100\u1161\u11a8", "\u1112\u1161\u11ab\u1100\u1173\u11af", "\u1109\u1165\u110b\u116e\u11af"]
    nfd_bases = ["cafe\u0301", "nai\u0308ve", "re\u0301sume\u0301", "a\u030a", "o\u0302\u0323", "e\u0302\u0309", "u\u031b\u0301"]
    for i in range(2000):
        if i < 250:
            # Explicit NFD / decomposed sequences to exercise NFC normalizer parity.
            parts = rng.choices(nfd_bases + hangul_jamo, k=rng.randint(1, 5))
            s = (" " if i % 2 else "").join(parts) + f" #{i}"
        else:
            a = rng.choice(script_snippets)
            b = rng.choice(script_snippets)
            s = f"{a} {b} [{i}]" if i % 3 else a + f" ({i})"
        corpus.append(s)

    # 4. Emojis, ZWJ sequences, math/box symbols, and SMP historic planes (1,500 strings).
    emoji_pool = [
        "🚀", "🔥", "🧪", "⚡", "🎯", "🧠",
        "👨‍👩‍👧‍👦", "👩‍💻", "🧑‍🔬", "👍🏽", "🏳️‍🌈", "🇺🇸", "🇯🇵",
        "∑∏∫√∞≈≠≤≥", "┌─┬─┐│├─┼─┤└─┴─┘", "$€£¥₿₩",
        "𐐷𐑏", "𐌀𐌁𐌂", "𓀀𓀁𓀂", "𝄞𝄢", "𝕳𝖊𝖑𝖑𝖔",
    ]
    for i in range(1500):
        k = rng.randint(1, 8)
        sep = rng.choice(["", " ", "\n", "-"])
        corpus.append(sep.join(rng.choices(emoji_pool, k=k)) + (f"_{i}" if i % 4 == 0 else ""))

    # 5. Whitespace, control chars, single-byte edge cases (1,500 strings).
    ws_edge_cases: list[str] = [""]
    # All 256 single-byte-equivalent codepoints 0..255 + 25 Unicode White_Space chars.
    ws_edge_cases.extend(chr(b) for b in range(256))
    ws_edge_cases.extend(chr(cp) for cp in UNICODE_WHITESPACE_CPS)
    ws_edge_cases.extend(
        [
            "\x1c", "\x1d", "\x1e", "\x1f",
            "a\x1cb\x1dc\x1ed\x1fe",
            "   \x1c   ",
            "\r", "\n", "\r\n", "\n\r", "\r\n\r\n",
            "   \r\n  ", "   \t   ", "word   ", "   word   \n",
            "  \u2003\u3000word\u00a0  ",
            "\ufeffBOM\u200bZWSP",
        ]
    )
    corpus.extend(ws_edge_cases)
    while len(corpus) < 8000:
        idx = len(corpus)
        ws1 = "".join(chr(rng.choice(UNICODE_WHITESPACE_CPS)) for _ in range(rng.randint(1, 5)))
        ws2 = "".join(chr(rng.choice(UNICODE_WHITESPACE_CPS)) for _ in range(rng.randint(1, 4)))
        ctrl = chr(rng.choice((0x00, 0x09, 0x0A, 0x0D, 0x1C, 0x1D, 0x1E, 0x1F, 0x7F)))
        body = rng.choice(["abc", "123", "!", "你好", ""])
        corpus.append(f"{ws1}{ctrl}{body}{ws2}" if idx % 2 == 0 else f"{ws1}{body}{ws2}")

    # 6. Qwen2.5 ChatML & all 22 added/special tokens (1,000 strings).
    # First include every added token standalone and adjacent pairs.
    corpus.extend(QWEN25_ADDED_TOKEN_STRINGS)
    for i in range(1000 - len(QWEN25_ADDED_TOKEN_STRINGS)):
        t1 = QWEN25_ADDED_TOKEN_STRINGS[i % len(QWEN25_ADDED_TOKEN_STRINGS)]
        t2 = QWEN25_ADDED_TOKEN_STRINGS[(i * 7 + 3) % len(QWEN25_ADDED_TOKEN_STRINGS)]
        if i % 3 == 0:
            s = (
                f"<|im_start|>system\nYou are Qwen.<|im_end|>\n"
                f"<|im_start|>user\nTest {i}: {t1} {rng.choice(script_snippets)}<|im_end|>\n"
                f"<|im_start|>assistant\n{t2}"
            )
        elif i % 9 == 1:
            # Verify added tokens with normalized=False match even beside combining marks.
            s = f"e\u0301{t1}cafe\u0301{t2}🚀"
        else:
            s = f"{t1}{t2}   {i}\n{t1}"
        corpus.append(s)

    # 7. Seeded random Unicode fuzz strings (1,000 strings).
    # Build safe scalar codepoint pool (no surrogates, mix of ASCII, BMP, SMP).
    ascii_chars = [chr(c) for c in range(0x20, 0x7F)]
    bmp_sample = [chr(c) for c in range(0x80, 0x3000, 7)]
    cjk_sample = [chr(c) for c in range(0x4E00, 0x9FFF, 23)]
    smp_sample = [chr(c) for c in range(0x1F300, 0x1F9FF, 5)] + [chr(c) for c in range(0x10400, 0x1044F)]
    fuzz_pool = ascii_chars * 3 + bmp_sample + cjk_sample + smp_sample + list("'\r\n\t \x1c\x1f")

    for _ in range(1000):
        length = rng.randint(1, 64)
        s = "".join(rng.choices(fuzz_pool, k=length))
        corpus.append(s)

    assert len(corpus) == 10_000, f"Expected 10,000 strings, got {len(corpus)}"
    return corpus


def test_bytes_to_unicode_bijection_and_base_vocab() -> None:
    """Verify GPT-2 byte-to-Unicode bijection and full 256-byte base vocab coverage."""
    b2u = bytes_to_unicode()
    u2b = unicode_to_bytes()

    assert len(b2u) == 256
    assert len(u2b) == 256
    assert len(set(b2u.values())) == 256
    assert set(b2u.keys()) == set(range(256))
    for b, ch in b2u.items():
        assert u2b[ch] == b

    # Printable ASCII and Latin-1 ranges map to themselves (188 characters).
    for b in range(ord("!"), ord("~") + 1):
        assert b2u[b] == chr(b)
    for b in range(ord("¡"), ord("¬") + 1):
        assert b2u[b] == chr(b)
    for b in range(ord("®"), ord("ÿ") + 1):
        assert b2u[b] == chr(b)

    # Space (0x20) maps to 'Ġ' (U+0120) and newline (0x0A) maps to 'Ċ' (U+010A).
    assert b2u[0x20] == "Ġ"
    assert b2u[0x0A] == "Ċ"

    model_dir = ensure_model_downloaded()
    tok = BPETokenizer.from_pretrained(model_dir)
    for b in range(256):
        tid = tok.token_to_id(b2u[b])
        assert tid is not None and 0 <= tid < tok.base_vocab_size


def test_synthetic_bpe_edge_cases_and_malformed_inputs(tmp_path: Path) -> None:
    """Verify left-to-right BPE tie-breaking, special-token handling, and error guards."""
    vocab = {
        "a": 0,
        "b": 1,
        "aa": 2,
        "ab": 3,
        "aaa": 4,
        "aaaa": 5,
        "<": 10,
        "|": 11,
        "i": 12,
        "m": 13,
        "_": 14,
        "e": 15,
        "n": 16,
        "d": 17,
        ">": 18,
    }
    merges = [("a", "a"), ("a", "b"), ("aa", "aa"), ("aa", "a")]
    added = [
        AddedToken(id=6, content="<|im_end|>", special=True, normalized=False),
        AddedToken(id=7, content="<tool_call>", special=False, normalized=False),
    ]
    tok = BPETokenizer(vocab=vocab, merges=merges, added_tokens=added, normalize_nfc=True)

    # Left-to-right greedy merge: "aaa" merges first ("a","a") -> ["aa", "a"], then ("aa","a") -> ["aaa"].
    assert tok.encode("aaa") == [4]
    # "aaaa" merges ("a","a") twice -> ["aa", "aa"] -> ("aa","aa") -> ["aaaa"].
    assert tok.encode("aaaa") == [5]

    # Verify allowed_special modes and skip_special_tokens behavior.
    text = "<tool_call>aa<|im_end|>"
    assert tok.encode(text, allowed_special="all") == [7, 2, 6]
    assert tok.encode(text, allowed_special={"<tool_call>"}) == [
        7, 2, 10, 11, 12, 13, 14, 15, 16, 17, 11, 18
    ]
    assert tok.decode([7, 2, 6], skip_special_tokens=False) == "<tool_call>aa<|im_end|>"
    # Only special=True tokens (<|im_end|>) are stripped; special=False (<tool_call>) is kept.
    assert tok.decode([7, 2, 6], skip_special_tokens=True) == "<tool_call>aa"

    with pytest.raises(TokenizerError):
        tok.encode(text, allowed_special={"<|nonexistent|>"})

    for bad_id in (-1, 999, True):
        with pytest.raises(TokenizerError):
            tok.decode([bad_id])  # type: ignore[list-item]

    # Malformed tokenizer.json / merges.txt checks.
    bad_json = tmp_path / "bad_tokenizer.json"
    bad_json.write_text("{invalid", encoding="utf-8")
    with pytest.raises(TokenizerError):
        BPETokenizer.from_tokenizer_json(bad_json)

    bad_merges = tmp_path / "bad_merges.txt"
    bad_merges.write_text("a b c\n", encoding="utf-8")
    vocab_json = tmp_path / "vocab.json"
    vocab_json.write_text(json.dumps({"a": 0, "b": 1}), encoding="utf-8")
    with pytest.raises(TokenizerError):
        BPETokenizer.from_files(vocab_json, bad_merges)

    with pytest.raises(TokenizerError):
        BPETokenizer(vocab={"a": 0, "b": 1}, merges=[("a", "b")])  # "ab" missing from vocab


def test_added_token_lstrip_rstrip_single_word() -> None:
    """Verify AddedToken lstrip, rstrip, and single_word matching behavior."""
    vocab = {ch: idx for idx, ch in enumerate("abcdefghijklmnopqrstuvwxyz ")}
    # Also include GPT-2 space glyph 'Ġ' for spaces that aren't stripped.
    vocab["Ġ"] = len(vocab)
    added = [
        AddedToken(id=100, content="CMD", special=True, normalized=False, lstrip=True),
        AddedToken(id=101, content="END", special=True, normalized=False, rstrip=True),
        AddedToken(id=102, content="cat", special=True, normalized=False, single_word=True),
    ]
    tok = BPETokenizer(vocab=vocab, merges=[], added_tokens=added, normalize_nfc=False)

    # lstrip consumes preceding spaces/tabs before "CMD".
    assert tok.encode("a  CMD") == [vocab["a"], 100]
    # rstrip consumes trailing spaces/tabs after "END".
    assert tok.encode("END   b") == [101, vocab["b"]]
    # single_word matches standalone "cat" but not inside "scatter" or "cater".
    assert tok.encode("a cat b") == [
        vocab["a"],
        vocab["Ġ"],
        102,
        vocab["Ġ"],
        vocab["b"],
    ]
    assert tok.encode("scatter") == [vocab[ch] for ch in "scatter"]
    assert tok.encode("cater") == [vocab[ch] for ch in "cater"]


def test_qwen25_loaders_and_metadata_equivalence() -> None:
    """Verify from_pretrained, from_tokenizer_json, from_files, and ChatML template."""
    model_dir = ensure_model_downloaded()
    tok_pre = BPETokenizer.from_pretrained(model_dir)
    tok_json = BPETokenizer.from_tokenizer_json(
        model_dir / "tokenizer.json",
        tokenizer_config_path=model_dir / "tokenizer_config.json",
    )
    tok_files = BPETokenizer.from_files(
        model_dir / "vocab.json",
        model_dir / "merges.txt",
        tokenizer_config_path=model_dir / "tokenizer_config.json",
    )
    ref = HFTokenizer.from_file(str(model_dir / "tokenizer.json"))

    for tok in (tok_pre, tok_json, tok_files):
        assert tok.base_vocab_size == 151_643
        assert tok.vocab_size == 151_665
        assert tok.num_merges == 151_387
        assert len(tok.added_tokens) == 22
        assert tok.normalize_nfc is True
        assert tok.eos_token == "<|im_end|>"
        assert tok.eos_token_id == 151_645
        assert tok.pad_token == "<|endoftext|>"
        assert tok.pad_token_id == 151_643
        assert tok.bos_token_id is None
        assert tok.im_start_id == 151_644
        assert tok.im_end_id == 151_645

    messages = [{"role": "user", "content": "What is 2 + 2?"}]
    rendered = tok_pre.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    expected_rendered = (
        "<|im_start|>system\n"
        "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    assert rendered == expected_rendered
    ids_pre = tok_pre.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
    ids_files = tok_files.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
    ids_json = tok_json.encode(expected_rendered)
    ids_ref = ref.encode(expected_rendered, add_special_tokens=True).ids
    assert ids_pre == ids_files == ids_json == ids_ref


def test_multibyte_utf8_split_across_tokens_decode() -> None:
    """Verify multi-byte UTF-8 sequences split across tokens decode identically to reference."""
    model_dir = ensure_model_downloaded()
    ours = BPETokenizer.from_pretrained(model_dir)
    ref = HFTokenizer.from_file(str(model_dir / "tokenizer.json"))

    b2u = bytes_to_unicode()
    # Split a 4-byte emoji ("🚀" = F0 9F 9A 80) into 4 single-byte token IDs.
    rocket_bytes = "🚀".encode()
    split_ids = [ours.token_to_id(b2u[b]) for b in rocket_bytes]
    assert all(tid is not None for tid in split_ids)
    byte_ids = [tid for tid in split_ids if tid is not None]

    assert ours.decode(byte_ids) == "🚀"
    assert ref.decode(byte_ids) == "🚀"

    # Incomplete / invalid UTF-8 byte prefixes must produce U+FFFD identically.
    incomplete_ids = byte_ids[:2]
    assert ours.decode(incomplete_ids) == ref.decode(incomplete_ids)


def test_unicode_whitespace_and_category_edge_cases_against_reference() -> None:
    """Verify Python re alignment on Unicode White_Space, ASCII controls, and Unicode 16 deltas."""
    model_dir = ensure_model_downloaded()
    ours = BPETokenizer.from_pretrained(model_dir)
    ref = HFTokenizer.from_file(str(model_dir / "tokenizer.json"))

    edge_strings = [
        # ASCII separators \x1c..\x1f (must NOT be treated as \s!)
        "a\x1cb\x1dc\x1ed\x1fe",
        "   \x1c\x1d\x1e\x1f   \r\n",
        # Every Unicode White_Space char before/after words and punctuation
        *[f"x{chr(cp)}y{chr(cp)} " for cp in UNICODE_WHITESPACE_CPS],
        # Contractions + Long-S + trailing whitespace lookahead
        "don'ſ don'S you'Ve they'LL we'Re I'M she'D",
        "   \t  word   \r\n\n   tail   ",
        # Unicode 16.0 L/N delta sample codepoints
        "\U00010D40\U00010D41 \U00016D40\U00016D70 \U0001CCF0\U0001E5F1",
    ]
    for s in edge_strings:
        assert ours.encode(s) == ref.encode(s, add_special_tokens=True).ids, f"Failed on {s!r}"


def test_10000_strings_exact_match_and_roundtrip_against_reference() -> None:
    """Verify exact token-ID match and round-trip across 10,000 diverse strings."""
    model_dir = ensure_model_downloaded()
    ours = BPETokenizer.from_pretrained(model_dir)
    ref = HFTokenizer.from_file(str(model_dir / "tokenizer.json"))

    corpus = build_10k_verification_corpus()
    assert len(corpus) == 10_000

    literal_nfc_count = 0
    for idx, text in enumerate(corpus):
        our_ids = ours.encode(text)
        ref_ids = ref.encode(text, add_special_tokens=True).ids
        assert our_ids == ref_ids, (
            f"Token-ID mismatch at corpus[{idx}]: text={text!r}\n"
            f"ours={our_ids}\nref ={ref_ids}"
        )

        our_dec = ours.decode(our_ids, skip_special_tokens=False)
        ref_dec = ref.decode(ref_ids, skip_special_tokens=False)
        assert our_dec == ref_dec, (
            f"Decode mismatch at corpus[{idx}]: text={text!r}\n"
            f"ours={our_dec!r}\nref ={ref_dec!r}"
        )

        our_dec_skip = ours.decode(our_ids, skip_special_tokens=True)
        ref_dec_skip = ref.decode(ref_ids, skip_special_tokens=True)
        assert our_dec_skip == ref_dec_skip, (
            f"Decode(skip_special=True) mismatch at corpus[{idx}]: text={text!r}\n"
            f"ours={our_dec_skip!r}\nref ={ref_dec_skip!r}"
        )

        # Exact round-trip check matching reference normalization; for all already-NFC
        # strings, decode(encode(s)) == s literally.
        expected_norm = ref.normalizer.normalize_str(text)
        assert our_dec == expected_norm, (
            f"Round-trip normalization mismatch at corpus[{idx}]: text={text!r}\n"
            f"decoded={our_dec!r}\nexpected={expected_norm!r}"
        )
        if text == expected_norm and text == unicodedata.normalize("NFC", text):
            literal_nfc_count += 1
            assert our_dec == text

    assert literal_nfc_count >= 9_000
