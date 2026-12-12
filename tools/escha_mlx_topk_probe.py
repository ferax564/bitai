#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0

"""Benchmark one batched top-k Escha expert bank on real checkpoint rows."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from typing import Any

import escha_mlx_format as fmt
import escha_mlx_kernels as kernels
from escha_mlx_expert_probe import load_expert_projection, run_expert


def _parse_experts(value: str) -> list[int]:
    result = [int(part) for part in value.split(",") if part.strip()]
    if not result:
        raise argparse.ArgumentTypeError("provide at least one expert id")
    if len(set(result)) != len(result):
        raise argparse.ArgumentTypeError("expert ids must be unique")
    return result


def _stack_projection(rows: list[dict[str, Any]], mx: Any) -> dict[str, Any]:
    return {
        field: mx.stack([row[field] for row in rows])
        for field in ("code", "rin", "rout")
    }


def _individual_bank(
    x: Any,
    gate_up: dict[str, Any],
    down: dict[str, Any],
    experts: int,
    mx: Any,
) -> Any:
    outputs = []
    for expert in range(experts):
        outputs.append(
            run_expert(
                x,
                {
                    field: gate_up[field][expert]
                    for field in ("code", "rin", "rout")
                },
                {
                    field: down[field][expert]
                    for field in ("code", "rin", "rout")
                },
                layout="escha",
                mx=mx,
            )
        )
    return mx.stack(outputs)


def _batched_bank(
    x: Any,
    gate_up: dict[str, Any],
    down: dict[str, Any],
    mx: Any,
) -> Any:
    return kernels.escha_expert_bank_metal(
        x,
        gate_up["code"],
        gate_up["rin"],
        gate_up["rout"],
        down["code"],
        down["rin"],
        down["rout"],
        mx=mx,
    )


def _indexed_bank(
    x: Any,
    expert_ids: Any,
    gate_up: dict[str, Any],
    down: dict[str, Any],
    mx: Any,
) -> Any:
    return kernels.escha_indexed_expert_bank_metal(
        x,
        expert_ids,
        gate_up["code"],
        gate_up["rin"],
        gate_up["rout"],
        down["code"],
        down["rin"],
        down["rout"],
        mx=mx,
    )


def _benchmark(
    function: Any,
    x: Any,
    warmup: int,
    iterations: int,
    mx: Any,
) -> tuple[dict[str, Any], Any]:
    for _ in range(warmup):
        output = function(x)
        mx.eval(output)
    mx.reset_peak_memory()
    samples = []
    output = None
    for iteration in range(iterations):
        started = time.perf_counter()
        output = function(x + iteration * 1e-6)
        mx.eval(output)
        samples.append((time.perf_counter() - started) * 1000.0)
    assert output is not None
    return (
        {
            "median": statistics.median(samples),
            "minimum": min(samples),
            "maximum": max(samples),
            "samples": samples,
            "metal_peak_bytes": int(mx.get_peak_memory()),
        },
        output,
    )


def probe(args: argparse.Namespace) -> dict[str, Any]:
    import mlx.core as mx

    mx.set_default_device(mx.gpu)
    config, index, tensors = fmt._load_tensor_meta(
        args.model, args.revision, args.local_dir
    )
    format_report = fmt.inspect_escha_format(config, index, tensors)
    if not format_report["valid"]:
        raise fmt.EschaFormatError("; ".join(format_report["errors"]))
    specs, _, _ = fmt.build_projection_specs(config, tensors)
    selected = {
        spec.projection: spec for spec in specs if spec.layer == args.layer
    }
    if set(selected) != {"gate_up_proj", "down_proj"}:
        raise fmt.EschaFormatError(
            f"layer {args.layer} does not have both routed projections"
        )

    expert_count = selected["gate_up_proj"].experts
    for expert in args.experts:
        if not 0 <= expert < expert_count:
            raise IndexError(f"expert {expert} outside [0, {expert_count})")

    header_cache: dict[str, int] = {}
    projection_rows = {"gate_up_proj": [], "down_proj": []}
    metadata = []
    for expert in args.experts:
        for projection in ("gate_up_proj", "down_proj"):
            arrays, row = load_expert_projection(
                selected[projection],
                tensors,
                expert,
                model=args.model,
                revision=args.revision,
                local_dir=args.local_dir,
                header_cache=header_cache,
                mx=mx,
                repack_row_major=False,
            )
            projection_rows[projection].append(arrays)
            metadata.append(dict(row, expert=expert))

    gate_up = _stack_projection(projection_rows["gate_up_proj"], mx)
    down = _stack_projection(projection_rows["down_proj"], mx)
    mx.eval(
        gate_up["code"],
        gate_up["rin"],
        gate_up["rout"],
        down["code"],
        down["rin"],
        down["rout"],
    )
    input_width = selected["gate_up_proj"].in_features
    x = (
        mx.sin(mx.arange(input_width, dtype=mx.float32) * 0.03125)
        * 0.125
    )
    mx.eval(x)

    individual, individual_output = _benchmark(
        lambda value: _individual_bank(
            value, gate_up, down, len(args.experts), mx
        ),
        x,
        args.warmup,
        args.iterations,
        mx,
    )
    batched, batched_output = _benchmark(
        lambda value: _batched_bank(value, gate_up, down, mx),
        x,
        args.warmup,
        args.iterations,
        mx,
    )
    slot_order = list(reversed(range(len(args.experts))))
    expert_ids = mx.array(slot_order, dtype=mx.uint32)
    indexed, indexed_output = _benchmark(
        lambda value: _indexed_bank(
            value, expert_ids, gate_up, down, mx
        ),
        x,
        args.warmup,
        args.iterations,
        mx,
    )
    prefill_ids = mx.tile(
        expert_ids.reshape(1, len(args.experts)),
        (args.prefill_tokens, 1),
    ).reshape(-1)
    token_inputs = mx.stack(
        [x + token * 1e-4 for token in range(args.prefill_tokens)]
    )
    selected_inputs = mx.broadcast_to(
        token_inputs[:, None, :],
        (args.prefill_tokens, len(args.experts), input_width),
    ).reshape(-1, input_width)
    prefill, prefill_output = _benchmark(
        lambda value: _indexed_bank(
            value, prefill_ids, gate_up, down, mx
        ),
        selected_inputs,
        args.warmup,
        args.iterations,
        mx,
    )
    prefill["tokens"] = args.prefill_tokens
    prefill["tokens_per_second"] = (
        args.prefill_tokens / (prefill["median"] / 1000.0)
    )
    reordered_batched = mx.take(batched_output, expert_ids, axis=0)
    mx.eval(
        individual_output,
        batched_output,
        indexed_output,
        reordered_batched,
        prefill_output,
    )
    maximum_error = float(
        mx.max(mx.abs(individual_output - batched_output)).item()
    )
    indexed_error = float(
        mx.max(mx.abs(indexed_output - reordered_batched)).item()
    )
    router_scores = mx.array(
        [0.12 - index * 0.005 for index in range(len(args.experts))],
        dtype=mx.float32,
    )
    weighted = kernels.escha_indexed_expert_bank_metal(
        x,
        expert_ids,
        gate_up["code"],
        gate_up["rin"],
        gate_up["rout"],
        down["code"],
        down["rin"],
        down["rout"],
        router_scores=router_scores,
        mx=mx,
    )
    weighted_expected = (
        reordered_batched * router_scores.reshape(-1, 1)
    ).sum(axis=0)
    mx.eval(weighted, weighted_expected)
    weighted_error = float(
        mx.max(mx.abs(weighted - weighted_expected)).item()
    )
    values = batched_output.tolist()
    finite = all(math.isfinite(value) for row in values for value in row)
    return {
        "kind": "escha_w2_mlx_topk_probe",
        "model": args.model,
        "revision": args.revision,
        "layer": args.layer,
        "experts": args.experts,
        "downloaded_bytes": sum(row["bytes"] for row in metadata),
        "warmup": args.warmup,
        "iterations": args.iterations,
        "individual": individual,
        "batched": batched,
        "indexed": indexed,
        "prefill_indexed": prefill,
        "speedup": individual["median"] / indexed["median"],
        "maximum_absolute_error": maximum_error,
        "indexed_maximum_absolute_error": indexed_error,
        "weighted_maximum_absolute_error": weighted_error,
        "router_score_sum": float(router_scores.sum().item()),
        "output_shape": list(batched_output.shape),
        "finite": finite,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare individual and batched real Escha expert execution"
    )
    parser.add_argument("--model", default=fmt.DEFAULT_MODEL)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--local-dir")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument(
        "--experts",
        type=_parse_experts,
        default=list(range(8)),
        help="comma-separated expert ids (default: 0,1,2,3,4,5,6,7)",
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=11)
    parser.add_argument("--prefill-tokens", type=int, default=5)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    if args.iterations <= 0:
        parser.error("--iterations must be positive")
    if args.prefill_tokens <= 0:
        parser.error("--prefill-tokens must be positive")

    report = probe(args)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(
            f"layer {report['layer']} experts {report['experts']}: "
            f"{report['downloaded_bytes'] / 1024**2:.3f} MiB range-read"
        )
        print(
            f"individual {report['individual']['median']:.3f} ms; "
            f"batched {report['batched']['median']:.3f} ms; "
            f"indexed {report['indexed']['median']:.3f} ms; "
            f"{report['speedup']:.2f}x"
        )
        print(
            f"prefill {report['prefill_indexed']['tokens']} tokens: "
            f"{report['prefill_indexed']['median']:.3f} ms, "
            f"{report['prefill_indexed']['tokens_per_second']:.1f} tok/s"
        )
        print(
            f"parity max abs error={report['maximum_absolute_error']:.3g}; "
            f"indexed={report['indexed_maximum_absolute_error']:.3g}; "
            f"weighted={report['weighted_maximum_absolute_error']:.3g}; "
            f"finite={report['finite']}"
        )
    return 0 if report["finite"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
