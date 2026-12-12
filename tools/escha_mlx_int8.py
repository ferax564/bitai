#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0

"""Decode-first MLX kernels for Escha's per-output symmetric int8 weights."""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import mlx.nn as nn


_MATVEC_KERNEL: Any | None = None
_EMBEDDING_KERNEL: Any | None = None


def _matvec_kernel() -> Any:
    global _MATVEC_KERNEL
    if _MATVEC_KERNEL is None:
        source = """
            uint elem = thread_position_in_grid.x;
            uint output_row = elem / TOKEN_COUNT;
            uint token = elem - output_row * TOKEN_COUNT;
            float row_scale = float(scale[output_row]);
            float accumulator = 0.0f;
            uint weight_base = output_row * IN_FEATURES;
            uint input_base = token * IN_FEATURES;
            for (uint column = 0u; column < IN_FEATURES; ++column) {
                half dequantized = half(
                    float(weight[weight_base + column])
                    * row_scale
                );
                accumulator +=
                    float(x[input_base + column]) * float(dequantized);
            }
            out[token * OUT_FEATURES + output_row] = accumulator;
        """
        _MATVEC_KERNEL = mx.fast.metal_kernel(
            name="escha_symmetric_int8_matvec",
            input_names=["x", "weight", "scale"],
            output_names=["out"],
            source=source,
        )
    return _MATVEC_KERNEL


def _embedding_kernel() -> Any:
    global _EMBEDDING_KERNEL
    if _EMBEDDING_KERNEL is None:
        source = """
            uint elem = thread_position_in_grid.x;
            uint token = elem / EMBED_DIM;
            uint column = elem - token * EMBED_DIM;
            uint row = uint(ids[token]);
            half value = half(
                float(weight[row * EMBED_DIM + column])
                * float(scale[row])
            );
            out[elem] = value;
        """
        _EMBEDDING_KERNEL = mx.fast.metal_kernel(
            name="escha_symmetric_int8_embedding",
            input_names=["ids", "weight", "scale"],
            output_names=["out"],
            source=source,
        )
    return _EMBEDDING_KERNEL


def symmetric_int8_matvec_metal(
    x: Any,
    weight_int8: Any,
    weight_scale: Any,
    *,
    mx_module: Any = mx,
    verbose: bool = False,
) -> Any:
    """Compute a token batch against symmetric per-output int8 weights."""

    if len(weight_int8.shape) != 2:
        raise ValueError("weight_int8 must have shape [out, in]")
    out_features, in_features = (int(value) for value in weight_int8.shape)
    if not x.shape or int(x.shape[-1]) != in_features:
        raise ValueError(
            f"int8 linear requires last dimension {in_features}, "
            f"found {tuple(int(value) for value in x.shape)}"
        )
    leading_shape = tuple(int(value) for value in x.shape[:-1])
    token_count = int(x.size) // in_features
    if int(weight_scale.size) != out_features:
        raise ValueError(
            f"int8 matvec requires {out_features} scales, "
            f"found {int(weight_scale.size)}"
        )
    return _matvec_kernel()(
        inputs=[
            x.reshape(token_count * in_features),
            weight_int8.reshape(out_features * in_features).astype(
                mx_module.int8
            ),
            weight_scale.reshape(out_features),
        ],
        template=[
            ("IN_FEATURES", in_features),
            ("OUT_FEATURES", out_features),
            ("TOKEN_COUNT", token_count),
        ],
        grid=(token_count * out_features, 1, 1),
        threadgroup=(min(256, token_count * out_features), 1, 1),
        output_shapes=[(*leading_shape, out_features)],
        output_dtypes=[mx_module.float32],
        verbose=verbose,
    )[0]


def symmetric_int8_embedding_metal(
    ids: Any,
    weight_int8: Any,
    weight_scale: Any,
    *,
    mx_module: Any = mx,
    verbose: bool = False,
) -> Any:
    """Gather embedding rows and dequantize them directly to float16."""

    if len(weight_int8.shape) != 2:
        raise ValueError("weight_int8 must have shape [vocab, dim]")
    rows, embed_dim = (int(value) for value in weight_int8.shape)
    if int(weight_scale.size) != rows:
        raise ValueError(
            f"int8 embedding requires {rows} scales, "
            f"found {int(weight_scale.size)}"
        )
    token_shape = tuple(int(value) for value in ids.shape)
    token_count = int(ids.size)
    output_size = token_count * embed_dim
    return _embedding_kernel()(
        inputs=[
            ids.reshape(token_count).astype(mx_module.uint32),
            weight_int8.reshape(rows * embed_dim).astype(mx_module.int8),
            weight_scale.reshape(rows),
        ],
        template=[("EMBED_DIM", embed_dim)],
        grid=(output_size, 1, 1),
        threadgroup=(min(256, output_size), 1, 1),
        output_shapes=[(*token_shape, embed_dim)],
        output_dtypes=[mx_module.float16],
        verbose=verbose,
    )[0]


class SymmetricInt8Linear(nn.Module):
    """MLX module for Escha `weight_int8` + per-output `weight_scale`."""

    def __init__(self, weight_int8: Any, weight_scale: Any):
        super().__init__()
        self.weight_int8 = weight_int8
        self.weight_scale = weight_scale
        self.input_dims = int(weight_int8.shape[1])
        self.output_dims = int(weight_int8.shape[0])

    def __call__(self, x: Any) -> Any:
        return symmetric_int8_matvec_metal(
            x,
            self.weight_int8,
            self.weight_scale,
        )


class SymmetricInt8Embedding(nn.Module):
    """MLX embedding module that keeps the checkpoint weight int8."""

    def __init__(self, weight_int8: Any, weight_scale: Any):
        super().__init__()
        self.weight_int8 = weight_int8
        self.weight_scale = weight_scale
        self.num_embeddings = int(weight_int8.shape[0])
        self.dims = int(weight_int8.shape[1])

    def __call__(self, ids: Any) -> Any:
        return symmetric_int8_embedding_metal(
            ids,
            self.weight_int8,
            self.weight_scale,
        )

    def as_linear(self, x: Any) -> Any:
        return SymmetricInt8Linear(
            self.weight_int8, self.weight_scale
        )(x)


def dequantize_symmetric_int8_module(module: Any) -> nn.Module:
    """Expand an Escha int8 module to the FP16 form used by its runtime.

    Escha's reference loader computes the dequantized weight as
    ``half(float(weight_int8) * float(weight_scale[:, None]))``.  Keeping this
    conversion here gives MLX its optimized dense kernels while preserving the
    checkpoint's exact dequantization order and rounding.
    """

    weight_int8 = module.weight_int8
    weight_scale = module.weight_scale
    if len(weight_int8.shape) != 2:
        raise ValueError("weight_int8 must have shape [out, in]")
    rows, columns = (int(value) for value in weight_int8.shape)
    weight = (
        weight_int8.astype(mx.float32)
        * weight_scale.reshape(rows, 1).astype(mx.float32)
    ).astype(mx.float16)
    mx.eval(weight)

    if module.__class__.__name__ == "SymmetricInt8Embedding":
        replacement = nn.Embedding(rows, columns)
    elif module.__class__.__name__ == "SymmetricInt8Linear":
        replacement = nn.Linear(columns, rows, bias=False)
    else:
        raise TypeError(
            "expected SymmetricInt8Linear or SymmetricInt8Embedding, found "
            f"{module.__class__.__name__}"
        )
    replacement.weight = weight
    return replacement


def mlx_module_path(checkpoint_base: str) -> str:
    """Map a Hugging Face Qwen3.5 tensor base to MLX-LM's module path."""

    if checkpoint_base.startswith("model.language_model"):
        return checkpoint_base.replace(
            "model.language_model", "language_model.model", 1
        )
    if checkpoint_base.startswith("language_model."):
        return checkpoint_base
    return f"language_model.{checkpoint_base}"


def _child(parent: Any, part: str) -> Any:
    if part.isdigit():
        return parent[int(part)]
    return getattr(parent, part)


def _replace_child(parent: Any, part: str, value: Any) -> None:
    if part.isdigit():
        parent[int(part)] = value
    else:
        setattr(parent, part, value)


def install_symmetric_int8_pair(
    model: Any,
    checkpoint_base: str,
    weight_int8: Any,
    weight_scale: Any,
) -> Any:
    """Replace one MLX-LM module using a checkpoint int8/scale pair."""

    path = mlx_module_path(checkpoint_base)
    parts = path.split(".")
    parent = model
    for part in parts[:-1]:
        parent = _child(parent, part)
    if path.endswith(".embed_tokens"):
        replacement = SymmetricInt8Embedding(weight_int8, weight_scale)
    else:
        replacement = SymmetricInt8Linear(weight_int8, weight_scale)
    _replace_child(parent, parts[-1], replacement)
    return replacement
