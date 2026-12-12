#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0

"""Inspect and range-probe Escha-W2 safetensors without downloading the model.

The Escha routed-expert format stores one packed tensor per projection:

    [experts, in_features / 16, out_features / 16, 16 * K] int16

The final dimension therefore carries K bitplanes for every 16x16 weight
block. Qwen3.6 Escha-W2 uses K=2 for gate_up and K=3 for down.

This module is deliberately independent of MLX. It establishes the checkpoint
contract that the MLX reference and future Metal kernel consume.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import hashlib
import json
import os
import re
import struct
import sys
import urllib.request
from typing import Any, Iterable


DEFAULT_MODEL = "EschaLabs/Qwen3.6-35B-A3B-Escha-W2"
PROJECTION_RE = re.compile(
    r"^(?P<prefix>.*\.layers\.(?P<layer>\d+)\.mlp\.experts\."
    r"(?P<projection>gate_up_proj|down_proj))\.escha_code$"
)
DTYPE_BYTES = {
    "BOOL": 1,
    "F16": 2,
    "BF16": 2,
    "F32": 4,
    "F64": 8,
    "I8": 1,
    "U8": 1,
    "I16": 2,
    "U16": 2,
    "I32": 4,
    "U32": 4,
    "I64": 8,
    "U64": 8,
}
COMPANION_CONTRACT = {
    "escha_config": ("I32", "config"),
    "escha_rin": ("F16", "input"),
    "escha_rout": ("F16", "output"),
    "escha_s_in": ("F32", "input"),
    "escha_s_out": ("F32", "output"),
}


class EschaFormatError(ValueError):
    """Raised when tensor metadata cannot satisfy the Escha-W2 contract."""


@dataclasses.dataclass(frozen=True)
class ProjectionSpec:
    layer: int
    projection: str
    prefix: str
    code_name: str
    experts: int
    in_features: int
    out_features: int
    k: int
    code_shape: tuple[int, int, int, int]
    code_bytes: int
    resident_bytes: int

    @property
    def code_bytes_per_expert(self) -> int:
        return self.code_bytes // self.experts

    @property
    def resident_bytes_per_expert(self) -> int:
        return self.resident_bytes // self.experts

    @property
    def effective_code_bits(self) -> float:
        denominator = self.experts * self.in_features * self.out_features
        return self.code_bytes * 8.0 / denominator

    def as_dict(self) -> dict[str, Any]:
        row = dataclasses.asdict(self)
        row["code_shape"] = list(self.code_shape)
        row["code_bytes_per_expert"] = self.code_bytes_per_expert
        row["resident_bytes_per_expert"] = self.resident_bytes_per_expert
        row["effective_code_bits"] = self.effective_code_bits
        return row


def _product(values: Iterable[int]) -> int:
    result = 1
    for value in values:
        result *= int(value)
    return result


def tensor_nbytes(meta: dict[str, Any]) -> int:
    if "data_offsets" in meta:
        start, end = (int(v) for v in meta["data_offsets"])
        if end < start:
            raise EschaFormatError(f"invalid tensor offsets: {meta['data_offsets']}")
        return end - start
    dtype = str(meta["dtype"])
    if dtype not in DTYPE_BYTES:
        raise EschaFormatError(f"unsupported dtype {dtype!r}")
    return _product(meta["shape"]) * DTYPE_BYTES[dtype]


def _text_config(config: dict[str, Any]) -> dict[str, Any]:
    return config.get("text_config", config)


def _expected_projection_dims(
    text: dict[str, Any], projection: str
) -> tuple[int, int, int]:
    experts = int(text["num_experts"])
    hidden = int(text["hidden_size"])
    intermediate = int(text["moe_intermediate_size"])
    if projection == "gate_up_proj":
        return experts, hidden, 2 * intermediate
    if projection == "down_proj":
        return experts, intermediate, hidden
    raise EschaFormatError(f"unsupported projection {projection!r}")


def _companion_shape(
    role: str, experts: int, in_features: int, out_features: int
) -> list[int]:
    if role == "config":
        return [9]
    if role == "input":
        return [experts, in_features]
    if role == "output":
        return [experts, out_features]
    raise AssertionError(role)


def build_projection_specs(
    config: dict[str, Any],
    tensors: dict[str, dict[str, Any]],
) -> tuple[list[ProjectionSpec], list[str], list[str]]:
    """Return projection specs plus validation errors and warnings."""

    text = _text_config(config)
    errors: list[str] = []
    warnings: list[str] = []
    specs: list[ProjectionSpec] = []
    seen: set[tuple[int, str]] = set()

    for name, meta in sorted(tensors.items()):
        match = PROJECTION_RE.match(name)
        if not match:
            continue
        layer = int(match.group("layer"))
        projection = match.group("projection")
        prefix = match.group("prefix")
        key = (layer, projection)
        if key in seen:
            errors.append(f"duplicate {projection} code tensor for layer {layer}")
            continue
        seen.add(key)

        shape = tuple(int(v) for v in meta.get("shape", ()))
        if len(shape) != 4:
            errors.append(f"{name}: expected rank 4, found shape {list(shape)}")
            continue
        if meta.get("dtype") != "I16":
            errors.append(f"{name}: expected I16, found {meta.get('dtype')}")

        experts, in_blocks, out_blocks, plane_words = shape
        if plane_words <= 0 or plane_words % 16:
            errors.append(
                f"{name}: final dimension {plane_words} is not 16*K"
            )
            continue
        k = plane_words // 16
        in_features = in_blocks * 16
        out_features = out_blocks * 16
        expected = _expected_projection_dims(text, projection)
        actual = (experts, in_features, out_features)
        if actual != expected:
            errors.append(
                f"{name}: decoded geometry {actual} does not match config {expected}"
            )
        expected_k = 2 if projection == "gate_up_proj" else 3
        if k != expected_k:
            errors.append(f"{name}: expected K={expected_k}, found K={k}")

        code_bytes = tensor_nbytes(meta)
        theoretical_code_bytes = experts * in_features * out_features * k // 8
        if code_bytes != theoretical_code_bytes:
            errors.append(
                f"{name}: {code_bytes} code bytes != K-bit geometry "
                f"{theoretical_code_bytes}"
            )

        resident_bytes = code_bytes
        for suffix, (dtype, role) in COMPANION_CONTRACT.items():
            companion_name = f"{prefix}.{suffix}"
            companion = tensors.get(companion_name)
            if companion is None:
                errors.append(f"{name}: missing {companion_name}")
                continue
            expected_shape = _companion_shape(
                role, experts, in_features, out_features
            )
            actual_shape = [int(v) for v in companion.get("shape", ())]
            if actual_shape != expected_shape:
                errors.append(
                    f"{companion_name}: expected shape {expected_shape}, "
                    f"found {actual_shape}"
                )
            if companion.get("dtype") != dtype:
                errors.append(
                    f"{companion_name}: expected {dtype}, "
                    f"found {companion.get('dtype')}"
                )
            resident_bytes += tensor_nbytes(companion)

        specs.append(
            ProjectionSpec(
                layer=layer,
                projection=projection,
                prefix=prefix,
                code_name=name,
                experts=experts,
                in_features=in_features,
                out_features=out_features,
                k=k,
                code_shape=shape,
                code_bytes=code_bytes,
                resident_bytes=resident_bytes,
            )
        )

    expected_layers = int(text["num_hidden_layers"])
    expected_projection_count = 2 * expected_layers
    if len(specs) != expected_projection_count:
        errors.append(
            f"expected {expected_projection_count} routed projections across "
            f"{expected_layers} layers, found {len(specs)}"
        )
    for layer in range(expected_layers):
        for projection in ("gate_up_proj", "down_proj"):
            if (layer, projection) not in seen:
                errors.append(f"missing layer {layer} {projection}")

    explicit_norm = text.get("norm_topk_prob")
    if explicit_norm is False:
        errors.append(
            "norm_topk_prob=false conflicts with the Escha Qwen3.6 runtime "
            "contract (selected probabilities are renormalized)"
        )
    if explicit_norm is None:
        warnings.append(
            "norm_topk_prob is absent; the Escha adapter must force true to "
            "match native Qwen3.5/3.6 routing"
        )
    return specs, errors, warnings


def inspect_escha_format(
    config: dict[str, Any],
    index: dict[str, Any],
    tensors: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    specs, errors, warnings = build_projection_specs(config, tensors)
    text = _text_config(config)
    active = int(text["num_experts_per_tok"])
    by_projection: dict[str, dict[str, int]] = collections.defaultdict(
        lambda: {"code_bytes": 0, "resident_bytes": 0}
    )
    for spec in specs:
        by_projection[spec.projection]["code_bytes"] += spec.code_bytes
        by_projection[spec.projection]["resident_bytes"] += spec.resident_bytes

    code_bytes = sum(spec.code_bytes for spec in specs)
    resident_bytes = sum(spec.resident_bytes for spec in specs)
    active_code_bytes = sum(spec.code_bytes_per_expert for spec in specs) * active
    active_resident_bytes = (
        sum(spec.resident_bytes_per_expert for spec in specs) * active
    )
    layers = sorted({spec.layer for spec in specs})
    return {
        "kind": "escha_w2_mlx_format",
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "checkpoint_payload_bytes": index.get("metadata", {}).get("total_size"),
        "model_type": text.get("model_type", config.get("model_type")),
        "layers": len(layers),
        "experts": int(text["num_experts"]),
        "experts_per_token": active,
        "normalize_topk_prob": True,
        "projection_count": len(specs),
        "routed_code_bytes": code_bytes,
        "routed_resident_bytes": resident_bytes,
        "active_routed_code_bytes_per_token": active_code_bytes,
        "active_routed_resident_bytes_per_token": active_resident_bytes,
        "by_projection": dict(by_projection),
        "projections": [spec.as_dict() for spec in specs],
    }


def resolve_normalize_topk(config: dict[str, Any]) -> bool:
    """Return Escha routing semantics, rejecting incompatible checkpoints."""

    value = _text_config(config).get("norm_topk_prob")
    if value is False:
        raise EschaFormatError(
            "Escha Qwen3.6 requires norm_topk_prob=true; checkpoint declares false"
        )
    return True


def _fetch(url: str, start: int | None = None, end: int | None = None) -> bytes:
    headers = {}
    if start is not None or end is not None:
        if start is None or end is None:
            raise ValueError("both range endpoints are required")
        headers["Range"] = f"bytes={start}-{end}"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def hf_url(model: str, filename: str, revision: str = "main") -> str:
    return f"https://huggingface.co/{model}/resolve/{revision}/{filename}"


def _remote_header_bytes(model: str, revision: str, shard: str) -> int:
    raw = _fetch(hf_url(model, shard, revision), 0, 7)
    if len(raw) != 8:
        raise EschaFormatError(f"{shard}: expected 8 header bytes, found {len(raw)}")
    return struct.unpack("<Q", raw)[0]


def _local_header_bytes(path: str) -> int:
    with open(path, "rb") as handle:
        raw = handle.read(8)
    if len(raw) != 8:
        raise EschaFormatError(f"{path}: truncated safetensors header")
    return struct.unpack("<Q", raw)[0]


def tensor_row_byte_range(
    meta: dict[str, Any], row: int, header_bytes: int
) -> tuple[int, int]:
    """Return the inclusive file byte range for one first-axis tensor row."""

    shape = [int(v) for v in meta.get("shape", ())]
    if not shape or shape[0] <= 0:
        raise EschaFormatError(f"tensor has no row axis: {shape}")
    if not 0 <= row < shape[0]:
        raise IndexError(f"row {row} outside [0, {shape[0]})")
    start, end = (int(v) for v in meta["data_offsets"])
    payload_bytes = end - start
    if payload_bytes % shape[0]:
        raise EschaFormatError(
            f"tensor payload {payload_bytes} is not divisible by {shape[0]} rows"
        )
    row_bytes = payload_bytes // shape[0]
    data_start = 8 + int(header_bytes)
    row_start = data_start + start + row * row_bytes
    return row_start, row_start + row_bytes - 1


def read_tensor_row(
    meta: dict[str, Any],
    row: int,
    *,
    model: str = DEFAULT_MODEL,
    revision: str = "main",
    local_dir: str | None = None,
    header_cache: dict[str, int] | None = None,
) -> bytes:
    """Read exactly one first-axis row locally or with an HTTP range request."""

    shard = meta.get("shard")
    if not shard:
        raise EschaFormatError("tensor metadata is missing its shard")
    cache = header_cache if header_cache is not None else {}
    if shard not in cache:
        if local_dir:
            cache[shard] = _local_header_bytes(os.path.join(local_dir, shard))
        else:
            cache[shard] = _remote_header_bytes(model, revision, shard)
    start, end = tensor_row_byte_range(meta, row, cache[shard])
    if local_dir:
        with open(os.path.join(local_dir, shard), "rb") as handle:
            handle.seek(start)
            payload = handle.read(end - start + 1)
    else:
        payload = _fetch(hf_url(model, shard, revision), start, end)
    expected = end - start + 1
    if len(payload) != expected:
        raise EschaFormatError(
            f"{shard}: expected {expected} row bytes, received {len(payload)}"
        )
    return payload


def read_tensor_payload(
    meta: dict[str, Any],
    *,
    model: str = DEFAULT_MODEL,
    revision: str = "main",
    local_dir: str | None = None,
    header_cache: dict[str, int] | None = None,
) -> bytes:
    """Read one complete tensor payload locally or with one HTTP range request."""

    shard = meta.get("shard")
    if not shard:
        raise EschaFormatError("tensor metadata is missing its shard")
    cache = header_cache if header_cache is not None else {}
    if shard not in cache:
        if local_dir:
            cache[shard] = _local_header_bytes(os.path.join(local_dir, shard))
        else:
            cache[shard] = _remote_header_bytes(model, revision, shard)
    relative_start, relative_end = (int(v) for v in meta["data_offsets"])
    data_start = 8 + cache[shard]
    start = data_start + relative_start
    end = data_start + relative_end - 1
    if local_dir:
        with open(os.path.join(local_dir, shard), "rb") as handle:
            handle.seek(start)
            payload = handle.read(end - start + 1)
    else:
        payload = _fetch(hf_url(model, shard, revision), start, end)
    expected = tensor_nbytes(meta)
    if len(payload) != expected:
        raise EschaFormatError(
            f"{shard}: expected {expected} tensor bytes, received {len(payload)}"
        )
    return payload


def probe_expert_rows(
    specs: list[ProjectionSpec],
    tensors: dict[str, dict[str, Any]],
    layer: int,
    expert: int,
    *,
    model: str = DEFAULT_MODEL,
    revision: str = "main",
    local_dir: str | None = None,
) -> dict[str, Any]:
    """Range-read code/rin/rout for one expert and return checksums."""

    selected = [spec for spec in specs if spec.layer == layer]
    if len(selected) != 2:
        raise EschaFormatError(
            f"layer {layer}: expected two routed projections, found {len(selected)}"
        )
    header_cache: dict[str, int] = {}
    rows = []
    configs = []
    for spec in sorted(selected, key=lambda item: item.projection):
        if not 0 <= expert < spec.experts:
            raise IndexError(f"expert {expert} outside [0, {spec.experts})")
        for suffix in ("escha_code", "escha_rin", "escha_rout"):
            name = f"{spec.prefix}.{suffix}"
            payload = read_tensor_row(
                tensors[name],
                expert,
                model=model,
                revision=revision,
                local_dir=local_dir,
                header_cache=header_cache,
            )
            rows.append(
                {
                    "tensor": name,
                    "bytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
            )
        config_name = f"{spec.prefix}.escha_config"
        config_payload = read_tensor_payload(
            tensors[config_name],
            model=model,
            revision=revision,
            local_dir=local_dir,
            header_cache=header_cache,
        )
        configs.append(
            {
                "tensor": config_name,
                "int32_le": list(
                    struct.unpack(
                        f"<{len(config_payload) // 4}i", config_payload
                    )
                ),
            }
        )
    return {
        "kind": "escha_w2_expert_range_probe",
        "model": model,
        "revision": revision,
        "layer": layer,
        "expert": expert,
        "total_bytes": sum(row["bytes"] for row in rows),
        "configs": configs,
        "rows": rows,
    }


def _load_tensor_meta(
    model: str, revision: str, local_dir: str | None
) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    # Keep the generic HTTP/safetensors plumbing in the existing probe.
    import qwen_moe_probe

    return qwen_moe_probe.load_tensor_meta(model, revision, local_dir)


def _fmt_gib(value: int | None) -> str:
    if value is None:
        return "unknown"
    return f"{value / 1024**3:.3f} GiB"


def print_report(report: dict[str, Any]) -> None:
    print(f"valid: {report['valid']}")
    print(f"checkpoint payload: {_fmt_gib(report['checkpoint_payload_bytes'])}")
    print(
        f"MoE: {report['layers']} layers, {report['experts']} experts, "
        f"top-{report['experts_per_token']}, "
        f"normalize_topk_prob={report['normalize_topk_prob']}"
    )
    print(
        "routed packed code: "
        f"{_fmt_gib(report['routed_code_bytes'])}; "
        "code + transform scales: "
        f"{_fmt_gib(report['routed_resident_bytes'])}"
    )
    print(
        "active routed traffic/token: "
        f"{report['active_routed_code_bytes_per_token'] / 1024**2:.2f} MiB code; "
        f"{report['active_routed_resident_bytes_per_token'] / 1024**2:.2f} MiB "
        "including scales"
    )
    for projection, row in sorted(report["by_projection"].items()):
        print(
            f"  {projection:12s} "
            f"code={_fmt_gib(row['code_bytes'])} "
            f"resident={_fmt_gib(row['resident_bytes'])}"
        )
    for warning in report["warnings"]:
        print(f"warning: {warning}")
    for error in report["errors"]:
        print(f"error: {error}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate Escha-W2 tensor geometry without downloading weights"
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--local-dir")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--probe-layer", type=int)
    parser.add_argument("--probe-expert", type=int, default=0)
    args = parser.parse_args(argv)

    config, index, tensors = _load_tensor_meta(
        args.model, args.revision, args.local_dir
    )
    report = inspect_escha_format(config, index, tensors)
    if args.probe_layer is not None and report["valid"]:
        specs, _, _ = build_projection_specs(config, tensors)
        report["range_probe"] = probe_expert_rows(
            specs,
            tensors,
            args.probe_layer,
            args.probe_expert,
            model=args.model,
            revision=args.revision,
            local_dir=args.local_dir,
        )
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print_report(report)
        if "range_probe" in report:
            print(json.dumps(report["range_probe"], indent=2, sort_keys=True))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
