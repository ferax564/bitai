#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0

"""Benchmark warm token-batched Escha-W2 prefill at several prompt lengths."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import mlx.core as mx

from escha_mlx_generate import (
    DEFAULT_PREFILL_BUCKETS,
    _evaluate_prefill_chunk,
    padded_prompt_chunk,
    parse_prefill_buckets,
)
from escha_mlx_load import load_escha_model


def parse_lengths(value: str) -> list[int]:
    lengths = [int(part) for part in value.split(",") if part.strip()]
    if not lengths or any(length <= 0 for length in lengths):
        raise argparse.ArgumentTypeError("lengths must be positive integers")
    return lengths


def prompt_ids_at_length(seed_ids: list[int], length: int) -> list[int]:
    repeats = (length + len(seed_ids) - 1) // len(seed_ids)
    return (seed_ids * repeats)[:length]


def prefill_once(
    model: Any,
    prompt_ids: list[int],
    chunk_size: int,
    buckets: tuple[int, ...],
    pad_token_id: int,
) -> tuple[float, int]:
    from mlx_lm.models.cache import make_prompt_cache

    cache = make_prompt_cache(model)
    starts = list(range(0, len(prompt_ids), chunk_size))
    started = time.perf_counter()
    for chunk_index, start in enumerate(starts):
        valid_chunk = prompt_ids[start : start + chunk_size]
        chunk, valid_tokens = padded_prompt_chunk(
            valid_chunk,
            buckets,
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
    token = mx.argmax(output[:, -1, :], axis=-1)
    mx.eval(token)
    return elapsed, int(token.item())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark full-model Escha MLX prefill"
    )
    parser.add_argument("--local-dir", required=True)
    parser.add_argument("--lengths", type=parse_lengths, default=[5, 32, 128])
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument(
        "--prefill-buckets",
        type=parse_prefill_buckets,
        default=DEFAULT_PREFILL_BUCKETS,
    )
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--memory-limit-gib", type=float, default=17.0)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    if args.chunk_size <= 0:
        parser.error("--chunk-size must be positive")
    if args.iterations <= 0:
        parser.error("--iterations must be positive")

    from mlx_lm.utils import load_tokenizer

    model, config, load_report = load_escha_model(
        Path(args.local_dir),
        progress=not args.quiet,
        memory_limit_gib=args.memory_limit_gib,
    )
    text_config = config.get("text_config", config)
    tokenizer = load_tokenizer(
        args.local_dir,
        eos_token_ids=text_config.get("eos_token_id"),
    )
    seed_ids = [
        int(value)
        for value in tokenizer.encode(
            "The capital of France is",
            add_special_tokens=False,
        )
    ]
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = 0

    rows = []
    for length in args.lengths:
        prompt_ids = prompt_ids_at_length(seed_ids, length)
        compile_seconds, warmup_token = prefill_once(
            model,
            prompt_ids,
            args.chunk_size,
            args.prefill_buckets,
            int(pad_token_id),
        )
        mx.reset_peak_memory()
        samples = []
        token_ids = []
        for _ in range(args.iterations):
            elapsed, token_id = prefill_once(
                model,
                prompt_ids,
                args.chunk_size,
                args.prefill_buckets,
                int(pad_token_id),
            )
            samples.append(elapsed)
            token_ids.append(token_id)
        median = statistics.median(samples)
        rows.append(
            {
                "tokens": length,
                "chunks": (length + args.chunk_size - 1) // args.chunk_size,
                "compute_tokens": sum(
                    len(
                        padded_prompt_chunk(
                            prompt_ids[start : start + args.chunk_size],
                            args.prefill_buckets,
                            int(pad_token_id),
                        )[0]
                    )
                    for start in range(0, length, args.chunk_size)
                ),
                "compile_warmup_seconds": compile_seconds,
                "warmup_token_id": warmup_token,
                "measured_token_ids": token_ids,
                "samples_seconds": samples,
                "median_seconds": median,
                "median_tokens_per_second": length / median,
                "peak_metal_bytes": int(mx.get_peak_memory()),
            }
        )

    report = {
        "kind": "escha_w2_mlx_prefill_benchmark",
        "chunk_size": args.chunk_size,
        "prefill_buckets": list(args.prefill_buckets),
        "iterations": args.iterations,
        "seed_token_ids": seed_ids,
        "rows": rows,
        "load": load_report,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
