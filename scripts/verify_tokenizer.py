"""Inspect the from-scratch Qwen2.5 BPE tokenizer and run 10,000-string verification."""

from __future__ import annotations

import argparse
import sys
import time
import unicodedata
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.download import DEFAULT_REPO_ID, ensure_model_downloaded
from engine.tokenizer import BPETokenizer


def _verify_10k(tok: BPETokenizer, model_dir: Path) -> None:
    try:
        from tokenizers import Tokenizer as HFTokenizer
    except ImportError as exc:
        raise SystemExit(
            "Reference package 'tokenizers' is required for --verify-10k. "
            "Install dev dependencies with: pip install -e '.[dev]'"
        ) from exc

    from tests.test_phase2_tokenizer import build_10k_verification_corpus

    ref = HFTokenizer.from_file(str(model_dir / "tokenizer.json"))
    corpus = build_10k_verification_corpus()

    print("\n" + "=" * 96)
    print(f"10,000-STRING EXACT-MATCH & ROUND-TRIP VERIFICATION ({len(corpus):,} strings)")
    print("=" * 96)

    total_tokens = 0
    literal_nfc_matches = 0
    t0 = time.perf_counter()
    for idx, text in enumerate(corpus):
        our_ids = tok.encode(text)
        ref_ids = ref.encode(text, add_special_tokens=True).ids
        if our_ids != ref_ids:
            raise AssertionError(
                f"Token-ID mismatch at index {idx}: text={text!r}\n"
                f"ours={our_ids}\nref ={ref_ids}"
            )

        our_dec = tok.decode(our_ids, skip_special_tokens=False)
        ref_dec = ref.decode(ref_ids, skip_special_tokens=False)
        if our_dec != ref_dec:
            raise AssertionError(
                f"Decode mismatch at index {idx}: ours={our_dec!r} ref={ref_dec!r}"
            )

        our_dec_skip = tok.decode(our_ids, skip_special_tokens=True)
        ref_dec_skip = ref.decode(ref_ids, skip_special_tokens=True)
        if our_dec_skip != ref_dec_skip:
            raise AssertionError(
                f"Decode(skip_special=True) mismatch at index {idx}: "
                f"ours={our_dec_skip!r} ref={ref_dec_skip!r}"
            )

        expected_norm = ref.normalizer.normalize_str(text)
        if our_dec != expected_norm:
            raise AssertionError(
                f"Round-trip mismatch at index {idx}: "
                f"decoded={our_dec!r} expected={expected_norm!r}"
            )
        if text == expected_norm and text == unicodedata.normalize("NFC", text):
            literal_nfc_matches += 1

        total_tokens += len(our_ids)
    elapsed_s = time.perf_counter() - t0

    print(f"Exact token-ID match          : {len(corpus):,} / {len(corpus):,} (100.00%)")
    print(f"Decode parity (both modes)    : {len(corpus):,} / {len(corpus):,} (100.00%)")
    print(f"Literal NFC round-trip        : {literal_nfc_matches:,} strings")
    print(f"Total tokens encoded+decoded  : {total_tokens:,}")
    print(
        f"Verification runtime          : {elapsed_s:.2f} s "
        f"({len(corpus) / elapsed_s:,.0f} strings/s)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect Qwen2.5 BPE tokenizer and optionally verify 10,000 strings."
    )
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="Hugging Face repo ID.")
    parser.add_argument("--model-dir", default=None, help="Optional local model directory.")
    parser.add_argument(
        "--verify-10k",
        action="store_true",
        help="Run exact token-ID & round-trip verification on 10,000 diverse strings.",
    )
    args = parser.parse_args()

    model_dir = ensure_model_downloaded(repo_id=args.repo_id, model_dir=args.model_dir)
    t0 = time.perf_counter()
    tok = BPETokenizer.from_pretrained(model_dir)
    load_ms = (time.perf_counter() - t0) * 1000.0

    print("=" * 96)
    print("QWEN2.5 FROM-SCRATCH BPE TOKENIZER SUMMARY")
    print("=" * 96)
    print(f"Model directory   : {model_dir}")
    print(f"Load time         : {load_ms:.1f} ms")
    print(f"Normalizer        : {'NFC' if tok.normalize_nfc else 'None'}")
    print("Pre-tokenizer     : Qwen2 regex Split + ByteLevel (256 reversible UTF-8 byte glyphs)")
    print(f"Base BPE vocab    : {tok.base_vocab_size:,} tokens (IDs 0..{tok.base_vocab_size - 1:,})")
    print(f"BPE merge rules   : {tok.num_merges:,}")
    print(f"Added tokens      : {len(tok.added_tokens)} (IDs {tok.added_tokens[0].id}..{tok.added_tokens[-1].id})")
    print(f"Total vocab size  : {tok.vocab_size:,}")
    print(f"EOS / IM_END ID   : {tok.eos_token_id} ({tok.eos_token!r})")
    print(f"PAD / ENDOFTEXT   : {tok.pad_token_id} ({tok.pad_token!r})")
    print(f"IM_START ID       : {tok.im_start_id} ('<|im_start|>')")

    print("\nAdded tokens:")
    for at in tok.added_tokens:
        print(
            f"  - {at.id:>6}  {at.content:<22} "
            f"special={at.special!s:<5} normalized={at.normalized!s:<5}"
        )

    sample_messages = [
        {"role": "user", "content": "Explain BPE tokenization in 1 sentence! 🚀"}
    ]
    sample_prompt = tok.apply_chat_template(
        sample_messages, add_generation_prompt=True, tokenize=False
    )
    assert isinstance(sample_prompt, str)
    sample_ids = tok.encode(sample_prompt)
    print("\nSample ChatML encoding:")
    print(f"  Prompt ({len(sample_ids)} tokens):")
    for tid in sample_ids:
        print(f"    {tid:>6} -> {tok.id_to_token(tid)!r}")
    print(f"  Round-trip match  : {tok.decode(sample_ids) == sample_prompt}")

    if args.verify_10k:
        _verify_10k(tok, model_dir)


if __name__ == "__main__":
    main()
