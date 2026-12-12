#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0

"""MLX-LM adapter for the packed Escha-W2 routed expert runtime."""

from __future__ import annotations

from typing import Any, Iterable

import mlx.core as mx
import mlx.nn as nn

import escha_mlx_kernels as kernels


class EschaSwitchGLU(nn.Module):
    """Token-batched SwitchGLU backed by resident packed Escha expert banks."""

    def __init__(
        self,
        gate_up_code: Any,
        gate_up_rin: Any,
        gate_up_rout: Any,
        down_code: Any,
        down_rin: Any,
        down_rout: Any,
        *,
        expert_lookup: Any | None = None,
    ):
        super().__init__()
        self.gate_up_code = gate_up_code
        self.gate_up_rin = gate_up_rin
        self.gate_up_rout = gate_up_rout
        self.down_code = down_code
        self.down_rin = down_rin
        self.down_rout = down_rout
        self.expert_lookup = expert_lookup

        self.input_features = int(gate_up_rin.shape[-1])
        self.output_features = int(down_rout.shape[-1])
        self.slots = int(gate_up_rin.shape[0])
        if self.input_features != self.output_features:
            raise ValueError(
                "Escha SwitchGLU input and output widths must match"
            )
        if int(gate_up_rout.shape[0]) != self.slots:
            raise ValueError("gate/up banks have different slot counts")
        if int(down_rin.shape[0]) != self.slots:
            raise ValueError("down bank slot count does not match gate/up")
        if int(down_rout.shape[0]) != self.slots:
            raise ValueError("down banks have different slot counts")

    def __call__(self, x: Any, expert_ids: Any) -> Any:
        leading_shape = tuple(int(value) for value in x.shape[:-1])
        token_count = int(x.size) // self.input_features
        selected = int(expert_ids.size)
        if token_count <= 0 or selected % token_count:
            raise ValueError(
                f"{selected} selected expert IDs cannot be divided across "
                f"{token_count} tokens"
            )
        experts_per_token = selected // token_count
        ids = expert_ids.reshape(selected).astype(mx.uint32)
        if self.expert_lookup is not None:
            ids = mx.take(self.expert_lookup, ids, axis=0)
        token_rows = x.reshape(token_count, self.input_features)
        selected_rows = mx.broadcast_to(
            token_rows[:, None, :],
            (token_count, experts_per_token, self.input_features),
        ).reshape(selected, self.input_features)
        output = kernels.escha_indexed_expert_bank_metal(
            selected_rows,
            ids,
            self.gate_up_code,
            self.gate_up_rin,
            self.gate_up_rout,
            self.down_code,
            self.down_rin,
            self.down_rout,
            mx=mx,
        )
        return output.reshape(
            *leading_shape,
            experts_per_token,
            self.output_features,
        )


def _model_layers(model: Any) -> Iterable[Any]:
    if hasattr(model, "language_model"):
        language_model = model.language_model
        if hasattr(language_model, "layers"):
            return language_model.layers
    if hasattr(model, "layers"):
        return model.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise ValueError("could not locate Qwen decoder layers on model")


def install_escha_switch_glu(
    model: Any,
    layer_banks: dict[int, dict[str, Any]],
) -> None:
    """Replace MLX-LM routed SwitchGLU modules with packed Escha banks."""

    layers = list(_model_layers(model))
    missing = sorted(set(range(len(layers))) - set(layer_banks))
    if missing:
        raise ValueError(f"missing Escha banks for layers {missing}")
    for layer_index, layer in enumerate(layers):
        mlp = layer.mlp
        bank = layer_banks[layer_index]
        mlp.switch_mlp = EschaSwitchGLU(
            bank["gate_up_code"],
            bank["gate_up_rin"],
            bank["gate_up_rout"],
            bank["down_code"],
            bank["down_rin"],
            bank["down_rout"],
            expert_lookup=bank.get("expert_lookup"),
        )
        # The public checkpoint omits this field while MLX-LM defaults it true.
        mlp.norm_topk_prob = True
