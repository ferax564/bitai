#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0

"""Header-only loader inventory and memory gate for the Escha-W2 MLX port."""

from __future__ import annotations

import argparse
import json
from typing import Any

import escha_mlx_format as fmt


DROP_SUFFIXES = (".escha_s_in", ".escha_s_out", ".escha_config")
PACKED_SUFFIXES = (".escha_code", ".escha_rin", ".escha_rout")


def _mlx_module_path(checkpoint_base: str) -> str:
    if checkpoint_base.startswith("model.language_model"):
        return checkpoint_base.replace(
            "model.language_model", "language_model.model", 1
        )
    if checkpoint_base.startswith("language_model."):
        return checkpoint_base
    return f"language_model.{checkpoint_base}"


def build_loader_plan(
    config: dict[str, Any],
    index: dict[str, Any],
    tensors: dict[str, dict[str, Any]],
    *,
    memory_gib: float = 18.0,
) -> dict[str, Any]:
    format_report = fmt.inspect_escha_format(config, index, tensors)
    errors = list(format_report["errors"])
    warnings = list(format_report["warnings"])

    int8_weights = {
        name[: -len(".weight_int8")]: meta
        for name, meta in tensors.items()
        if name.endswith(".weight_int8")
    }
    int8_scales = {
        name[: -len(".weight_scale")]: meta
        for name, meta in tensors.items()
        if name.endswith(".weight_scale")
    }
    missing_scales = sorted(set(int8_weights) - set(int8_scales))
    missing_weights = sorted(set(int8_scales) - set(int8_weights))
    if missing_scales:
        errors.append(f"int8 weights missing scales: {missing_scales}")
    if missing_weights:
        errors.append(f"int8 scales missing weights: {missing_weights}")

    module_paths = {}
    for base in sorted(set(int8_weights) & set(int8_scales)):
        weight = int8_weights[base]
        scale = int8_scales[base]
        shape = [int(value) for value in weight.get("shape", ())]
        scale_shape = [int(value) for value in scale.get("shape", ())]
        if weight.get("dtype") != "I8" or len(shape) != 2:
            errors.append(
                f"{base}.weight_int8 must be rank-2 I8, found "
                f"{weight.get('dtype')} {shape}"
            )
            continue
        if scale.get("dtype") != "F16" or scale_shape != [shape[0]]:
            errors.append(
                f"{base}.weight_scale must be F16 [{shape[0]}], found "
                f"{scale.get('dtype')} {scale_shape}"
            )
        path = _mlx_module_path(base)
        if path in module_paths:
            errors.append(
                f"int8 module path collision: {base} and {module_paths[path]}"
            )
        module_paths[path] = base

    categories = {
        "packed_runtime": [],
        "int8_runtime": [],
        "plain_runtime": [],
        "drop_mtp": [],
        "drop_folded_recovery": [],
    }
    for name, meta in tensors.items():
        if "mtp." in name:
            category = "drop_mtp"
        elif name.endswith(DROP_SUFFIXES):
            category = "drop_folded_recovery"
        elif name.endswith(PACKED_SUFFIXES):
            category = "packed_runtime"
        elif name.endswith(".weight_int8") or name.endswith(".weight_scale"):
            category = "int8_runtime"
        else:
            category = "plain_runtime"
        categories[category].append((name, fmt.tensor_nbytes(meta)))

    category_report = {
        name: {
            "tensors": len(rows),
            "bytes": sum(size for _, size in rows),
        }
        for name, rows in categories.items()
    }
    payload_bytes = int(index.get("metadata", {}).get("total_size") or 0)
    drop_bytes = (
        category_report["drop_mtp"]["bytes"]
        + category_report["drop_folded_recovery"]["bytes"]
    )
    serving_bytes = payload_bytes - drop_bytes
    memory_bytes = int(memory_gib * 1024**3)
    headroom_bytes = memory_bytes - serving_bytes
    if headroom_bytes < 4 * 1024**3:
        warnings.append(
            "predicted serving headroom is below 4 GiB before KV/cache/scratch"
        )

    shards = sorted(set(index.get("weight_map", {}).values()))
    return {
        "kind": "escha_w2_mlx_loader_plan",
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "tensor_count": len(tensors),
        "shards": shards,
        "shard_count": len(shards),
        "payload_bytes": payload_bytes,
        "serving_bytes": serving_bytes,
        "memory_budget_bytes": memory_bytes,
        "predicted_headroom_bytes": headroom_bytes,
        "int8_pairs": len(set(int8_weights) & set(int8_scales)),
        "int8_module_paths": sorted(module_paths),
        "categories": category_report,
        "gates": {
            "escha_geometry": format_report["valid"],
            "all_int8_pairs_complete": not missing_scales and not missing_weights,
            "headroom_at_least_4_gib": headroom_bytes >= 4 * 1024**3,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate Escha-W2 MLX loader coverage from tensor headers"
    )
    parser.add_argument("--model", default=fmt.DEFAULT_MODEL)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--local-dir")
    parser.add_argument("--memory-gib", type=float, default=18.0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.memory_gib <= 0:
        parser.error("--memory-gib must be positive")
    config, index, tensors = fmt._load_tensor_meta(
        args.model, args.revision, args.local_dir
    )
    report = build_loader_plan(
        config, index, tensors, memory_gib=args.memory_gib
    )
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(
            f"valid={report['valid']} tensors={report['tensor_count']} "
            f"shards={report['shard_count']} int8_pairs={report['int8_pairs']}"
        )
        print(
            f"payload={report['payload_bytes'] / 1024**3:.3f} GiB "
            f"serving={report['serving_bytes'] / 1024**3:.3f} GiB "
            f"headroom={report['predicted_headroom_bytes'] / 1024**3:.3f} GiB"
        )
        for name, row in report["categories"].items():
            print(
                f"{name:22s} {row['tensors']:4d} tensors "
                f"{row['bytes'] / 1024**2:9.2f} MiB"
            )
        for warning in report["warnings"]:
            print(f"warning: {warning}")
        for error in report["errors"]:
            print(f"error: {error}")
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
