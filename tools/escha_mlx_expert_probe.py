#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0

"""Range-read and execute one real Escha-W2 expert with MLX Metal.

This is a checkpoint compatibility and kernel-shape probe, not a serving
benchmark. It fetches only one expert's packed code and transform scales.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from typing import Any

import numpy as np

import escha_mlx_format as fmt
import escha_mlx_kernels as kernels
import escha_mlx_reference as ref


def _mlx_array(payload: bytes, numpy_dtype: str, mlx_dtype: Any, mx: Any) -> Any:
    host = np.frombuffer(payload, dtype=numpy_dtype)
    return mx.array(host, dtype=mlx_dtype)


def load_expert_projection(
    spec: fmt.ProjectionSpec,
    tensors: dict[str, dict[str, Any]],
    expert: int,
    *,
    model: str,
    revision: str,
    local_dir: str | None,
    header_cache: dict[str, int],
    mx: Any,
    repack_row_major: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load packed code/rin/rout for one expert and return arrays plus metadata."""

    if repack_row_major:
        raise ValueError(
            "row-major field repacking is invalid for Escha cbA trellis weights"
        )
    payloads = {}
    for suffix in ("escha_code", "escha_rin", "escha_rout"):
        name = f"{spec.prefix}.{suffix}"
        payloads[suffix] = fmt.read_tensor_row(
            tensors[name],
            expert,
            model=model,
            revision=revision,
            local_dir=local_dir,
            header_cache=header_cache,
        )

    arrays = {
        "code": _mlx_array(payloads["escha_code"], "<i2", mx.int16, mx),
        "rin": _mlx_array(payloads["escha_rin"], "<f2", mx.float16, mx),
        "rout": _mlx_array(payloads["escha_rout"], "<f2", mx.float16, mx),
    }
    metadata = {
        "projection": spec.projection,
        "k": spec.k,
        "in_features": spec.in_features,
        "out_features": spec.out_features,
        "bytes": sum(len(payload) for payload in payloads.values()),
        "sha256": {
            suffix: hashlib.sha256(payload).hexdigest()
            for suffix, payload in payloads.items()
        },
    }
    return arrays, metadata


def run_expert(
    x: Any,
    gate_up: dict[str, Any],
    down: dict[str, Any],
    *,
    layout: str,
    mx: Any,
) -> Any:
    if layout != "escha":
        raise ValueError(f"only native Escha layout is valid, found {layout!r}")
    gate_up_output = kernels.escha_linear_vector_metal(
        x,
        gate_up["code"],
        gate_up["rin"],
        gate_up["rout"],
        2,
        layout=layout,
        mx=mx,
    )
    hidden = ref.contiguous_swiglu_mlx(gate_up_output)
    return kernels.escha_linear_vector_metal(
        hidden,
        down["code"],
        down["rin"],
        down["rout"],
        3,
        layout=layout,
        mx=mx,
    )


def probe(args: argparse.Namespace) -> dict[str, Any]:
    import mlx.core as mx

    mx.set_default_device(mx.gpu)
    config, index, tensors = fmt._load_tensor_meta(
        args.model, args.revision, args.local_dir
    )
    report = fmt.inspect_escha_format(config, index, tensors)
    if not report["valid"]:
        raise fmt.EschaFormatError("; ".join(report["errors"]))
    specs, _, _ = fmt.build_projection_specs(config, tensors)
    selected = {
        spec.projection: spec for spec in specs if spec.layer == args.layer
    }
    if set(selected) != {"gate_up_proj", "down_proj"}:
        raise fmt.EschaFormatError(
            f"layer {args.layer} does not have both routed projections"
        )

    header_cache: dict[str, int] = {}
    arrays = {}
    rows = []
    for projection in ("gate_up_proj", "down_proj"):
        arrays[projection], metadata = load_expert_projection(
            selected[projection],
            tensors,
            args.expert,
            model=args.model,
            revision=args.revision,
            local_dir=args.local_dir,
            header_cache=header_cache,
            mx=mx,
        )
        rows.append(metadata)
    mx.eval(
        arrays["gate_up_proj"]["code"],
        arrays["gate_up_proj"]["rin"],
        arrays["gate_up_proj"]["rout"],
        arrays["down_proj"]["code"],
        arrays["down_proj"]["rin"],
        arrays["down_proj"]["rout"],
    )

    input_width = selected["gate_up_proj"].in_features
    x = (
        mx.sin(mx.arange(input_width, dtype=mx.float32) * 0.03125)
        * 0.125
    )
    mx.eval(x)
    layouts = (args.layout,)
    benchmarks = {}
    outputs = {}
    for layout in layouts:
        for _ in range(args.warmup):
            output = run_expert(
                x,
                arrays["gate_up_proj"],
                arrays["down_proj"],
                layout=layout,
                mx=mx,
            )
            mx.eval(output)

        mx.reset_peak_memory()
        latencies = []
        output = None
        for iteration in range(args.iterations):
            varied_input = x + iteration * 1e-6
            start = time.perf_counter()
            output = run_expert(
                varied_input,
                arrays["gate_up_proj"],
                arrays["down_proj"],
                layout=layout,
                mx=mx,
            )
            mx.eval(output)
            latencies.append((time.perf_counter() - start) * 1000.0)
        assert output is not None
        outputs[layout] = output.tolist()
        benchmarks[layout] = {
            "latency_ms": {
                "median": statistics.median(latencies),
                "minimum": min(latencies),
                "maximum": max(latencies),
                "samples": latencies,
            },
            "metal_peak_bytes_during_timed_loop": int(mx.get_peak_memory()),
        }

    output_layout = layouts[0]
    values = outputs[output_layout]
    finite = all(math.isfinite(value) for value in values)
    return {
        "kind": "escha_w2_mlx_expert_probe",
        "model": args.model,
        "revision": args.revision,
        "layer": args.layer,
        "expert": args.expert,
        "downloaded_bytes": sum(row["bytes"] for row in rows),
        "projections": rows,
        "layouts": list(layouts),
        "warmup": args.warmup,
        "iterations": args.iterations,
        "benchmarks": benchmarks,
        "output": {
            "layout": output_layout,
            "shape": list(output.shape),
            "finite": finite,
            "minimum": min(values),
            "maximum": max(values),
            "mean": statistics.fmean(values),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Execute one range-read Escha-W2 expert on MLX Metal"
    )
    parser.add_argument("--model", default=fmt.DEFAULT_MODEL)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--local-dir")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--expert", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument(
        "--layout",
        choices=("escha",),
        default="escha",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    if args.iterations <= 0:
        parser.error("--iterations must be positive")

    report = probe(args)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        output = report["output"]
        print(
            f"layer {report['layer']} expert {report['expert']}: "
            f"{report['downloaded_bytes'] / 1024**2:.3f} MiB range-read"
        )
        for layout, benchmark in report["benchmarks"].items():
            latency = benchmark["latency_ms"]
            print(
                f"{layout:9s} gate_up + SwiGLU + down: "
                f"{latency['median']:.3f} ms median "
                f"({latency['minimum']:.3f}–{latency['maximum']:.3f} ms), "
                f"peak "
                f"{benchmark['metal_peak_bytes_during_timed_loop'] / 1024**2:.2f} MiB"
            )
        print(
            f"output {output['shape']}: finite={output['finite']} "
            f"range=[{output['minimum']:.6g}, {output['maximum']:.6g}]"
        )
    return 0 if report["output"]["finite"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
