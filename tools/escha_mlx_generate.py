#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0

"""Load and run the full Escha-W2 checkpoint with the native MLX runtime."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Any

import mlx.core as mx

from escha_mlx_load import (
    current_rss_bytes,
    load_escha_model,
    peak_rss_bytes,
)


DEFAULT_PROMPT = "The capital of France is"
DEFAULT_Q4_REFERENCE = [11751, 11, 264, 3177, 34756, 364, 1141, 25438]
DEFAULT_PREFILL_BUCKETS: tuple[int, ...] = ()
STANDARD_PREFILL_BUCKETS = (8, 16, 32, 64, 128)


def parse_prefill_buckets(value: str) -> tuple[int, ...]:
    if value.strip().lower() in {"", "none", "off", "exact"}:
        return ()
    buckets = tuple(
        sorted({int(part) for part in value.split(",") if part.strip()})
    )
    if not buckets or any(bucket <= 0 for bucket in buckets):
        raise argparse.ArgumentTypeError(
            "prefill buckets must be positive comma-separated integers"
        )
    return buckets


def padded_prompt_chunk(
    token_ids: list[int],
    buckets: tuple[int, ...],
    pad_token_id: int,
) -> tuple[list[int], int]:
    """Right-pad one prompt chunk to the smallest configured compile bucket."""

    valid_tokens = len(token_ids)
    target = next(
        (bucket for bucket in buckets if bucket >= valid_tokens),
        valid_tokens,
    )
    return (
        token_ids + [pad_token_id] * (target - valid_tokens),
        valid_tokens,
    )


def _cache_state(cache: list[Any]) -> list[Any]:
    return [entry.state for entry in cache]


def _top_logits(logits: Any, count: int = 8) -> list[dict[str, Any]]:
    vector = logits[..., -1, :].reshape(-1)
    indices = mx.argpartition(vector, kth=-count)[-count:]
    values = mx.take(vector, indices)
    order = mx.argsort(values)[::-1]
    indices = mx.take(indices, order)
    values = mx.take(values, order)
    mx.eval(indices, values)
    return [
        {"token_id": int(index), "logit": float(value)}
        for index, value in zip(indices.tolist(), values.tolist())
    ]


def _logit_digest(top: list[dict[str, Any]]) -> str:
    payload = json.dumps(top, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _prefill_chunk(
    model: Any,
    token_ids: list[int],
    cache: list[Any],
    *,
    return_logits: bool,
    valid_tokens: int | None = None,
) -> Any:
    """Run the text backbone and project only the final prompt position."""

    language_model = model.language_model
    if valid_tokens is None:
        valid_tokens = len(token_ids)
    if not 0 < valid_tokens <= len(token_ids):
        raise ValueError(
            f"valid prompt tokens must be in [1, {len(token_ids)}], "
            f"found {valid_tokens}"
        )
    inputs = mx.array([token_ids], dtype=mx.uint32)
    hidden = language_model.model(inputs, cache=cache)
    last_hidden = hidden[..., valid_tokens - 1 : valid_tokens, :]
    if not return_logits:
        return last_hidden
    if language_model.args.tie_word_embeddings:
        return language_model.model.embed_tokens.as_linear(last_hidden)
    return language_model.lm_head(last_hidden)


def _evaluate_prefill_chunk(
    model: Any,
    token_ids: list[int],
    cache: list[Any],
    *,
    valid_tokens: int,
    return_logits: bool,
) -> Any:
    """Evaluate a right-padded chunk and restore cache state to valid tokens."""

    padding = len(token_ids) - valid_tokens
    prepared = []
    if padding:
        for entry in cache:
            prepare = getattr(entry, "prepare", None)
            if prepare is not None:
                prepare(lengths=[valid_tokens])
                prepared.append(entry)
    try:
        output = _prefill_chunk(
            model,
            token_ids,
            cache,
            return_logits=return_logits,
            valid_tokens=valid_tokens,
        )
        mx.eval(output, _cache_state(cache))
    finally:
        for entry in prepared:
            entry.finalize()
    if padding:
        for entry in cache:
            if (
                hasattr(entry, "trim")
                and hasattr(entry, "is_trimmable")
                and entry.is_trimmable()
            ):
                entry.trim(padding)
    return output


def warm_batched_prefill(
    model: Any,
    prompt_ids: list[int],
    *,
    prefill_chunk_size: int,
    prefill_buckets: tuple[int, ...] = DEFAULT_PREFILL_BUCKETS,
    pad_token_id: int = 0,
) -> float:
    """Compile/evaluate the prompt path once without retaining its cache."""

    from mlx_lm.models.cache import make_prompt_cache

    cache = make_prompt_cache(model)
    started = time.perf_counter()
    starts = list(range(0, len(prompt_ids), prefill_chunk_size))
    for chunk_index, start in enumerate(starts):
        valid_chunk = prompt_ids[start : start + prefill_chunk_size]
        chunk, valid_tokens = padded_prompt_chunk(
            valid_chunk,
            prefill_buckets,
            pad_token_id,
        )
        output = _evaluate_prefill_chunk(
            model,
            chunk,
            cache,
            valid_tokens=valid_tokens,
            return_logits=chunk_index + 1 == len(starts),
        )
    elapsed = time.perf_counter() - started
    del cache, output
    gc.collect()
    return elapsed


def generate_with_batched_prefill(
    model: Any,
    prompt_ids: list[int],
    generate_tokens: int,
    *,
    prefill_chunk_size: int,
    prefill_buckets: tuple[int, ...] = DEFAULT_PREFILL_BUCKETS,
    pad_token_id: int = 0,
) -> dict[str, Any]:
    from mlx_lm.models.cache import make_prompt_cache

    cache = make_prompt_cache(model)
    prompt_latencies = []
    prompt_chunk_sizes = []
    prompt_compute_sizes = []
    logits = None
    starts = list(range(0, len(prompt_ids), prefill_chunk_size))
    for chunk_index, start in enumerate(starts):
        valid_chunk = prompt_ids[start : start + prefill_chunk_size]
        chunk, valid_tokens = padded_prompt_chunk(
            valid_chunk,
            prefill_buckets,
            pad_token_id,
        )
        started = time.perf_counter()
        output = _evaluate_prefill_chunk(
            model,
            chunk,
            cache,
            valid_tokens=valid_tokens,
            return_logits=chunk_index + 1 == len(starts),
        )
        prompt_latencies.append(time.perf_counter() - started)
        prompt_chunk_sizes.append(valid_tokens)
        prompt_compute_sizes.append(len(chunk))
    logits = output

    first_top = _top_logits(logits)
    generated = []
    decode_latencies = []
    for index in range(generate_tokens):
        token = mx.argmax(logits[:, -1, :], axis=-1)
        mx.eval(token)
        token_id = int(token.item())
        generated.append(token_id)
        if index + 1 == generate_tokens:
            break
        started = time.perf_counter()
        logits = model(
            mx.array([[token_id]], dtype=mx.uint32),
            cache=cache,
        )
        mx.eval(logits, _cache_state(cache))
        decode_latencies.append(time.perf_counter() - started)

    return {
        "prompt_latencies_s": prompt_latencies,
        "prompt_chunk_sizes": prompt_chunk_sizes,
        "prompt_compute_sizes": prompt_compute_sizes,
        "decode_latencies_s": decode_latencies,
        "generated_token_ids": generated,
        "first_token_top_logits": first_top,
        "first_token_top_logits_sha256": _logit_digest(first_top),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    from mlx_lm.utils import load_tokenizer

    model, config, load_report = load_escha_model(
        args.local_dir,
        progress=not args.quiet,
        memory_limit_gib=args.memory_limit_gib,
    )
    text_config = config.get("text_config", config)
    tokenizer = load_tokenizer(
        args.local_dir,
        eos_token_ids=text_config.get("eos_token_id"),
    )
    prompt_ids = tokenizer.encode(
        args.prompt,
        add_special_tokens=False,
    )
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = 0
    warmup_latencies = [
        warm_batched_prefill(
            model,
            [int(value) for value in prompt_ids],
            prefill_chunk_size=args.prefill_chunk_size,
            prefill_buckets=args.prefill_buckets,
            pad_token_id=int(pad_token_id),
        )
        for _ in range(args.prefill_warmups)
    ]
    mx.reset_peak_memory()
    generation = generate_with_batched_prefill(
        model,
        [int(value) for value in prompt_ids],
        args.generate,
        prefill_chunk_size=args.prefill_chunk_size,
        prefill_buckets=args.prefill_buckets,
        pad_token_id=int(pad_token_id),
    )
    generated = generation["generated_token_ids"]
    reference = (
        DEFAULT_Q4_REFERENCE[: args.generate]
        if args.prompt == DEFAULT_PROMPT
        else []
    )
    match_count = 0
    for actual, expected in zip(generated, reference):
        if actual != expected:
            break
        match_count += 1

    decode_latencies = generation["decode_latencies_s"]
    prompt_seconds = sum(generation["prompt_latencies_s"])
    report = {
        "kind": "escha_w2_mlx_generate",
        "prompt": args.prompt,
        "prompt_token_ids": [int(value) for value in prompt_ids],
        "prompt_token_count": len(prompt_ids),
        "generated_token_ids": generated,
        "generated_text": tokenizer.decode(generated),
        "full_text": args.prompt + tokenizer.decode(generated),
        "q4_reference_token_ids": reference,
        "q4_prefix_match_count": match_count,
        "q4_prefix_match": bool(reference) and match_count == len(reference),
        "first_token_top_logits": generation["first_token_top_logits"],
        "first_token_top_logits_sha256": generation[
            "first_token_top_logits_sha256"
        ],
        "performance": {
            "prompt_seconds": prompt_seconds,
            "prompt_chunks": len(generation["prompt_chunk_sizes"]),
            "prompt_chunk_sizes": generation["prompt_chunk_sizes"],
            "prompt_compute_sizes": generation["prompt_compute_sizes"],
            "prefill_chunk_size": args.prefill_chunk_size,
            "prefill_buckets": list(args.prefill_buckets),
            "prefill_warmups": args.prefill_warmups,
            "prefill_warmup_seconds": warmup_latencies,
            "prompt_tokens_per_second": (
                len(prompt_ids) / prompt_seconds if prompt_seconds else 0.0
            ),
            "decode_samples": len(decode_latencies),
            "decode_median_seconds": (
                statistics.median(decode_latencies)
                if decode_latencies
                else None
            ),
            "decode_tokens_per_second": (
                1.0 / statistics.median(decode_latencies)
                if decode_latencies
                else None
            ),
            "decode_latency_samples_s": decode_latencies,
        },
        "memory": {
            "active_metal_bytes": int(mx.get_active_memory()),
            "peak_metal_since_generation_bytes": int(mx.get_peak_memory()),
            "cache_metal_bytes": int(mx.get_cache_memory()),
            "rss_bytes": current_rss_bytes(),
            "peak_rss_bytes": peak_rss_bytes(),
        },
        "load": load_report,
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run full Escha-W2 generation with native MLX kernels"
    )
    parser.add_argument("--local-dir", required=True)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--generate", type=int, default=8)
    parser.add_argument("--memory-limit-gib", type=float, default=17.0)
    parser.add_argument("--prefill-chunk-size", type=int, default=128)
    parser.add_argument(
        "--prefill-buckets",
        type=parse_prefill_buckets,
        default=DEFAULT_PREFILL_BUCKETS,
        help="optional right-padding buckets, e.g. 8,16,32,64,128",
    )
    parser.add_argument("--prefill-warmups", type=int, default=0)
    parser.add_argument("--out")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    if args.generate <= 0:
        parser.error("--generate must be positive")
    if args.prefill_chunk_size <= 0:
        parser.error("--prefill-chunk-size must be positive")
    if args.prefill_warmups < 0:
        parser.error("--prefill-warmups must be non-negative")

    report = run(args)
    encoded = json.dumps(report, indent=2, sort_keys=True)
    print(encoded)
    if args.out:
        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(encoded + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
