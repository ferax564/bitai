#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0

"""Benchmark Escha's largest int8 projection on the local MLX device."""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import mlx.core as mx
from safetensors import safe_open

from escha_mlx_int8 import symmetric_int8_matvec_metal


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--tokens", type=int, default=1)
    args = parser.parse_args()
    if args.tokens <= 0:
        parser.error("--tokens must be positive")

    checkpoint = args.checkpoint.expanduser().resolve()
    with open(
        checkpoint / "model.safetensors.index.json", encoding="utf-8"
    ) as handle:
        index = json.load(handle)
    shard = checkpoint / index["weight_map"]["lm_head.weight_int8"]

    mx.set_default_device(mx.gpu)
    with safe_open(shard, framework="np") as handle:
        weight = mx.array(handle.get_tensor("lm_head.weight_int8"))
        scale = mx.array(handle.get_tensor("lm_head.weight_scale"))
    mx.eval(weight, scale)

    input_dims = int(weight.shape[1])
    x_row = mx.array(
        [math.sin(index * 0.19) for index in range(input_dims)],
        dtype=mx.float16,
    )
    x = mx.stack(
        [x_row + token * 1e-4 for token in range(args.tokens)]
    )

    cold_started = time.perf_counter()
    output = symmetric_int8_matvec_metal(x, weight, scale)
    mx.eval(output)
    cold_seconds = time.perf_counter() - cold_started

    times = []
    for _ in range(args.iterations):
        started = time.perf_counter()
        output = symmetric_int8_matvec_metal(x, weight, scale)
        mx.eval(output)
        times.append(time.perf_counter() - started)

    reference_rows = min(128, int(weight.shape[0]))
    reference_weight = (
        weight[:reference_rows].astype(mx.float32)
        * scale[:reference_rows, None].astype(mx.float32)
    ).astype(mx.float16)
    reference = x @ reference_weight.T
    mx.eval(reference)
    max_abs_error = float(
        mx.max(
            mx.abs(
                output[:, :reference_rows]
                - reference.astype(output.dtype)
            )
        ).item()
    )

    report = {
        "shape": list(weight.shape),
        "tokens": args.tokens,
        "cold_seconds": cold_seconds,
        "warm_seconds": times,
        "median_warm_seconds": sorted(times)[len(times) // 2],
        "median_warm_tokens_per_second": (
            args.tokens / sorted(times)[len(times) // 2]
        ),
        "max_abs_error_first_128_rows": max_abs_error,
        "active_metal_gib": int(mx.get_active_memory()) / 1024**3,
        "peak_metal_gib": int(mx.get_peak_memory()) / 1024**3,
    }
    print(json.dumps(report, indent=2))

    del output, reference, reference_weight, x, x_row, scale, weight
    gc.collect()
    mx.clear_cache()


if __name__ == "__main__":
    main()
