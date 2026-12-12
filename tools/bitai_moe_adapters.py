#!/usr/bin/env python3
"""Multi-model MoE Path B adapters — tensor layout + strip rules.

Path B (expert bank) applies only to MoE models whose routed experts are
stacked SwitchGLU rows in safetensors. PLD applies to any causal LM.

Adapter fields:
  model_type / aliases   — mlx_lm config model_type keys
  n_experts, top_k       — routing arity
  expert_key_substr      — safetensor keys to page (not loaded into core)
  switch_attr_path       — how to reach switch_mlp from a decoder layer
  dense_layers           — first N layers without MoE (LFM-style)
  weight_prefix          — tensor name prefix before layers.{i}
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MoePathBAdapter:
    name: str
    model_types: tuple[str, ...]
    n_experts: int
    top_k: int
    # Substring that marks expert stacks to strip from core load.
    expert_key_substr: str
    # Callable(layer_module) -> switch_mlp module slot assignable
    # encoded as path segments from decoder layer, e.g. ("mlp", "switch_mlp")
    # or ("feed_forward", "switch_mlp")
    switch_path: tuple[str, ...]
    # Tensor key template for one expert field:
    #   {prefix}.layers.{layer}.…switch_mlp.{proj}.{field}
    layer_key_template: str
    dense_layers: int = 0
    group_size: int = 64
    bits: int = 4
    quant_mode: str = "affine"
    projections: tuple[str, ...] = ("up_proj", "gate_proj", "down_proj")
    fields: tuple[str, ...] = ("weight", "scales", "biases")
    # HF cache repo hints for discovery
    hf_repos: tuple[str, ...] = ()

    @property
    def field_specs(self) -> tuple[tuple[str, str], ...]:
        return tuple((p, f) for p in self.projections for f in self.fields)

    def expert_tensor_key(self, layer: int, projection: str, field: str) -> str:
        return self.layer_key_template.format(
            layer=layer, projection=projection, field=field
        )


# Qwen3.5 / Qwen3.6 35B-A3B family (mlx model_type often qwen3_5_moe / qwen3_moe)
QWEN35_35B_A3B = MoePathBAdapter(
    name="qwen35-35b-a3b",
    model_types=(
        "qwen3_5_moe",
        "qwen3_moe",
        "qwen3_5",
        "qwen2_moe",
    ),
    n_experts=256,
    top_k=8,
    expert_key_substr=".mlp.switch_mlp.",
    switch_path=("mlp", "switch_mlp"),
    # Unsloth MLX q4 layout (language_model prefix on multimodal packs)
    layer_key_template=(
        "language_model.model.layers.{layer}.mlp.switch_mlp.{projection}.{field}"
    ),
    dense_layers=0,
    hf_repos=(
        "unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit",
        "unsloth/Qwen3.5-35B-A3B-UD-MLX-4bit",
        "mlx-community/Qwen3.5-35B-A3B-4bit",
    ),
)

# Liquid LFM2 / LFM2.5 8B-A1B
LFM2_8B_A1B = MoePathBAdapter(
    name="lfm2-8b-a1b",
    model_types=("lfm2_moe",),
    n_experts=32,
    top_k=4,
    expert_key_substr=".feed_forward.switch_mlp.",
    switch_path=("feed_forward", "switch_mlp"),
    layer_key_template=(
        "model.layers.{layer}.feed_forward.switch_mlp.{projection}.{field}"
    ),
    dense_layers=2,
    hf_repos=(
        "mlx-community/LFM2.5-8B-A1B-MLX-4bit",
        "LiquidAI/LFM2.5-8B-A1B-MLX-4bit",
        "LiquidAI/LFM2-8B-A1B-MLX-4bit",
    ),
)

ADAPTERS: tuple[MoePathBAdapter, ...] = (QWEN35_35B_A3B, LFM2_8B_A1B)


def adapter_for_config(config: dict) -> MoePathBAdapter | None:
    """Pick adapter from mlx/HF config.json (handles nested text_config)."""
    mt = str(config.get("model_type") or "")
    text = config.get("text_config") or {}
    mt2 = str(text.get("model_type") or "")
    for ad in ADAPTERS:
        if mt in ad.model_types or mt2 in ad.model_types:
            return ad
    # Heuristic: large expert count → Qwen-style
    n_exp = int(text.get("num_experts") or config.get("num_experts") or 0)
    if n_exp >= 128:
        return QWEN35_35B_A3B
    if n_exp == 32:
        return LFM2_8B_A1B
    return None


def adapter_by_name(name: str) -> MoePathBAdapter:
    for ad in ADAPTERS:
        if ad.name == name or name in ad.model_types:
            return ad
    raise KeyError(f"unknown MoE adapter {name!r}; known={[a.name for a in ADAPTERS]}")


def set_switch_mlp(decoder: Any, layer_idx: int, module: Any, adapter: MoePathBAdapter) -> None:
    """Install OnDemandSwitchGLU at the adapter switch path."""
    if adapter.dense_layers and layer_idx < adapter.dense_layers:
        return
    parent = decoder
    for attr in adapter.switch_path[:-1]:
        parent = getattr(parent, attr)
    setattr(parent, adapter.switch_path[-1], module)
