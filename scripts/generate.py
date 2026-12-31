"""Run text generation with the from-scratch Qwen2 engine (CPU or CUDA; FP32, INT8, or INT4)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.cuda_backend import GPUQwen2Model
from engine.download import DEFAULT_REPO_ID, ensure_model_downloaded
from engine.generate import DEFAULT_EOS_TOKEN_IDS, generate_timed
from engine.model import Qwen2Model
from engine.quant import QuantizedQwen2Model
from engine.sampling import SamplingConfig
from engine.tokenizer import BPETokenizer


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Qwen2.5-0.5B-Instruct text generation on CPU or CUDA (FP32, INT8, INT4; greedy or sampled)."
    )
    parser.add_argument(
        "--prompt",
        default="What is the capital of France?",
        help="Input user prompt (or raw prompt when --raw is set).",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Encode --prompt directly without applying the ChatML chat template.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable the 7:1 GQA KV cache and recompute the full sequence every step.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=32,
        help="Maximum number of new tokens to generate.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (0.0 = greedy argmax).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=0,
        help="Top-k candidate cutoff (0 = disabled).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        help="Top-p (nucleus) cumulative probability cutoff (1.0 = disabled).",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.0,
        help="Repetition penalty on seen tokens (1.0 = disabled).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducible sampling.",
    )
    parser.add_argument(
        "--precision",
        choices=("fp32", "int8", "int4"),
        default="fp32",
        help="Weight precision (fp32, int8, or int4).",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Execution backend (cpu or cuda).",
    )
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="Hugging Face repo ID.")
    parser.add_argument("--model-dir", default=None, help="Optional local model directory.")
    args = parser.parse_args()

    model_dir = ensure_model_downloaded(repo_id=args.repo_id, model_dir=args.model_dir)

    t_load0 = time.perf_counter()
    tok = BPETokenizer.from_pretrained(model_dir)
    if args.device == "cuda":
        if args.no_cache:
            raise SystemExit("--no-cache is only supported with --device cpu.")
        model: Qwen2Model | QuantizedQwen2Model | GPUQwen2Model = GPUQwen2Model.from_pretrained(
            model_dir, precision=args.precision
        )
    elif args.precision == "fp32":
        model = Qwen2Model.from_pretrained(model_dir)
    else:
        model = QuantizedQwen2Model.from_pretrained(
            model_dir, precision=args.precision
        )
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    if args.raw:
        prompt_ids = tok.encode(args.prompt)
    else:
        prompt_ids = tok.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            add_generation_prompt=True,
            tokenize=True,
        )
        assert isinstance(prompt_ids, list)

    use_cache = not args.no_cache
    sampling = SamplingConfig(
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        seed=args.seed,
    )
    try:
        if isinstance(model, GPUQwen2Model):
            result = model.generate_timed(
                prompt_ids=prompt_ids,
                max_new_tokens=args.max_new_tokens,
                sampling=sampling,
                eos_token_ids=DEFAULT_EOS_TOKEN_IDS,
            )
        else:
            result = generate_timed(
                model=model,
                prompt_ids=prompt_ids,
                max_new_tokens=args.max_new_tokens,
                sampling=sampling,
                eos_token_ids=DEFAULT_EOS_TOKEN_IDS,
                use_cache=use_cache,
            )
    finally:
        if isinstance(model, GPUQwen2Model):
            model.close()
    generated_text = tok.decode(result.token_ids, skip_special_tokens=True)

    num_gen = len(result.token_ids)
    decode_steps = max(0, num_gen - 1)
    prefill_tok_s = len(prompt_ids) / result.prefill_s if result.prefill_s > 0 else 0.0
    decode_tok_s = (
        decode_steps / result.decode_s
        if (decode_steps > 0 and result.decode_s > 0)
        else 0.0
    )
    avg_step_ms = (
        (result.decode_s * 1000.0) / decode_steps if decode_steps > 0 else 0.0
    )
    total_s = result.prefill_s + result.decode_s
    total_tok_s = num_gen / total_s if total_s > 0 else 0.0

    mode_label = "KV cache (7:1 GQA)" if use_cache else "Naive (no KV cache)"
    sample_label = (
        "greedy"
        if (sampling.temperature == 0.0 or sampling.top_k == 1)
        else (
            f"temp={sampling.temperature}, top_k={sampling.top_k}, "
            f"top_p={sampling.top_p}, rep={sampling.repetition_penalty}, seed={sampling.seed}"
        )
    )
    print("=" * 88)
    print(
        f"QWEN2.5 {args.device.upper()} {args.precision.upper()} GENERATION — "
        f"{mode_label} ({sample_label})"
    )
    print("=" * 88)
    print(f"Load time        : {load_ms:.1f} ms")
    print(f"Prompt tokens    : {len(prompt_ids)}")
    print(f"Generated tokens : {num_gen}")
    print(f"Generated IDs    : {result.token_ids}")
    if use_cache:
        print(f"KV cache used    : {result.kv_cache_bytes / 1024:.1f} KiB")
    print(
        f"Prefill          : {result.prefill_s * 1000.0:.1f} ms ({prefill_tok_s:.2f} tok/s)"
    )
    print(
        f"Decode           : {result.decode_s * 1000.0:.1f} ms total "
        f"({avg_step_ms:.1f} ms/step, {decode_tok_s:.2f} tok/s)"
    )
    print(f"End-to-end       : {total_s * 1000.0:.1f} ms ({total_tok_s:.2f} tok/s)")
    print("-" * 88)
    print(generated_text)
    print("=" * 88)


if __name__ == "__main__":
    main()
