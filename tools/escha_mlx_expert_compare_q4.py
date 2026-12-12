#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0

"""Compare one Escha expert projection with the local known-good MLX q4."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import ml_dtypes  # noqa: F401
import mlx.core as mx
from safetensors import safe_open

import escha_mlx_kernels as kernels


def _index(directory: Path) -> dict[str, Any]:
    with open(
        directory / "model.safetensors.index.json", encoding="utf-8"
    ) as handle:
        return json.load(handle)["weight_map"]


def _row(
    directory: Path,
    index: dict[str, str],
    name: str,
    row: int,
) -> Any:
    with safe_open(directory / index[name], framework="np") as handle:
        return mx.array(handle.get_slice(name)[row])


def _tensor(
    directory: Path,
    index: dict[str, str],
    name: str,
) -> Any:
    with safe_open(directory / index[name], framework="np") as handle:
        return mx.array(handle.get_tensor(name))


def _q4_projection(
    x: Any,
    directory: Path,
    index: dict[str, str],
    base: str,
    expert: int,
) -> Any:
    weight = _row(directory, index, base + ".weight", expert)
    scales = _row(directory, index, base + ".scales", expert)
    biases = _row(directory, index, base + ".biases", expert)
    return mx.quantized_matmul(
        x,
        weight,
        scales=scales,
        biases=biases,
        group_size=64,
        bits=4,
    )


def _metrics(actual: Any, reference: Any) -> dict[str, float]:
    left = actual.reshape(-1).astype(mx.float32)
    right = reference.reshape(-1).astype(mx.float32)
    cosine = (left * right).sum() / (
        mx.sqrt((left * left).sum()) * mx.sqrt((right * right).sum())
    )
    mae = mx.mean(mx.abs(left - right))
    left_rms = mx.sqrt(mx.mean(left * left))
    right_rms = mx.sqrt(mx.mean(right * right))
    mx.eval(cosine, mae, left_rms, right_rms)
    return {
        "cosine": float(cosine.item()),
        "mae": float(mae.item()),
        "escha_rms": float(left_rms.item()),
        "q4_rms": float(right_rms.item()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--escha", type=Path, required=True)
    parser.add_argument("--q4", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--expert", type=int, default=0)
    args = parser.parse_args()

    escha = args.escha.expanduser().resolve()
    q4 = args.q4.expanduser().resolve()
    escha_index = _index(escha)
    q4_index = _index(q4)
    layer = args.layer
    expert = args.expert

    x = mx.array(
        [math.sin(column * 0.19) for column in range(2048)],
        dtype=mx.float32,
    )
    expert_root = (
        f"model.language_model.layers.{layer}.mlp.experts"
    )
    q4_root = (
        f"language_model.model.layers.{layer}.mlp.switch_mlp"
    )

    gate_code = _row(
        escha,
        escha_index,
        expert_root + ".gate_up_proj.escha_code",
        expert,
    )
    gate_rin = _row(
        escha,
        escha_index,
        expert_root + ".gate_up_proj.escha_rin",
        expert,
    )
    gate_rout = _row(
        escha,
        escha_index,
        expert_root + ".gate_up_proj.escha_rout",
        expert,
    )
    down_code = _row(
        escha,
        escha_index,
        expert_root + ".down_proj.escha_code",
        expert,
    )
    down_rin = _row(
        escha,
        escha_index,
        expert_root + ".down_proj.escha_rin",
        expert,
    )
    down_rout = _row(
        escha,
        escha_index,
        expert_root + ".down_proj.escha_rout",
        expert,
    )
    active_hidden = (gate_rout[:512] != 0) & (gate_rout[512:] != 0)
    mx.eval(active_hidden)
    active_indices = mx.array(
        [
            index
            for index, enabled in enumerate(active_hidden.tolist())
            if enabled
        ],
        dtype=mx.uint32,
    )
    hidden = (
        mx.array(
            [math.cos(column * 0.23) for column in range(512)],
            dtype=mx.float32,
        )
        * active_hidden
    )

    escha_gate_up = kernels.escha_linear_vector_metal(
        x, gate_code, gate_rin, gate_rout, 2, mx=mx
    )
    q4_gate = _q4_projection(
        x, q4, q4_index, q4_root + ".gate_proj", expert
    )
    q4_up = _q4_projection(
        x, q4, q4_index, q4_root + ".up_proj", expert
    )
    q4_gate_up = mx.concatenate([q4_gate, q4_up])

    escha_down = kernels.escha_linear_vector_metal(
        hidden, down_code, down_rin, down_rout, 3, mx=mx
    )
    q4_down = _q4_projection(
        hidden, q4, q4_index, q4_root + ".down_proj", expert
    )
    mx.eval(escha_gate_up, q4_gate_up, escha_down, q4_down)

    report = {
        "layer": layer,
        "expert": expert,
        "gate_up": _metrics(escha_gate_up, q4_gate_up),
        "gate_half": _metrics(escha_gate_up[:512], q4_gate),
        "up_half": _metrics(escha_gate_up[512:], q4_up),
        "active_gate_half": _metrics(
            mx.take(escha_gate_up[:512], active_indices),
            mx.take(q4_gate, active_indices),
        ),
        "active_up_half": _metrics(
            mx.take(escha_gate_up[512:], active_indices),
            mx.take(q4_up, active_indices),
        ),
        "active_hidden_channels": int(mx.sum(active_hidden).item()),
        "swapped_gate_half": _metrics(escha_gate_up[:512], q4_up),
        "swapped_up_half": _metrics(escha_gate_up[512:], q4_gate),
        "down": _metrics(escha_down, q4_down),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
