#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0

"""Streaming full-checkpoint loader for the Escha-W2 native MLX runtime."""

from __future__ import annotations

import gc
import json
import os
import platform
import resource
import time
from pathlib import Path
from typing import Any

import mlx.core as mx

import escha_mlx_int8 as int8_runtime
import escha_mlx_runtime as escha_runtime


DROP_SUFFIXES = (".escha_s_in", ".escha_s_out", ".escha_config")
PACKED_FIELDS = {
    ("gate_up_proj", "escha_code"): "gate_up_code",
    ("gate_up_proj", "escha_rin"): "gate_up_rin",
    ("gate_up_proj", "escha_rout"): "gate_up_rout",
    ("down_proj", "escha_code"): "down_code",
    ("down_proj", "escha_rin"): "down_rin",
    ("down_proj", "escha_rout"): "down_rout",
}
REQUIRED_BANK_FIELDS = frozenset(PACKED_FIELDS.values())
NORM_SUFFIXES = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    "model.norm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
)


def peak_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if platform.system() == "Darwin" else value * 1024


def current_rss_bytes() -> int:
    if platform.system() == "Darwin":
        try:
            import subprocess

            result = subprocess.run(
                ["ps", "-o", "rss=", "-p", str(os.getpid())],
                check=True,
                capture_output=True,
                text=True,
            )
            return int(result.stdout.strip()) * 1024
        except Exception:
            pass
    return peak_rss_bytes()


def checkpoint_to_mlx_path(name: str) -> str:
    if name.startswith("model.language_model"):
        return name.replace(
            "model.language_model", "language_model.model", 1
        )
    if name.startswith("language_model."):
        return name
    return f"language_model.{name}"


def _child(parent: Any, part: str) -> Any:
    if part.isdigit():
        return parent[int(part)]
    return getattr(parent, part)


def assign_path(model: Any, path: str, value: Any) -> None:
    parts = path.split(".")
    parent = model
    for part in parts[:-1]:
        parent = _child(parent, part)
    final = parts[-1]
    if final.isdigit():
        parent[int(final)] = value
    else:
        if not hasattr(parent, final):
            raise AttributeError(f"model path does not exist: {path}")
        setattr(parent, final, value)


def packed_bank_field(name: str) -> tuple[int, str] | None:
    marker = ".layers."
    if marker not in name or ".mlp.experts." not in name:
        return None
    layer_text = name.split(marker, 1)[1].split(".", 1)[0]
    try:
        layer = int(layer_text)
    except ValueError:
        return None
    for (projection, suffix), field in PACKED_FIELDS.items():
        if name.endswith(f".mlp.experts.{projection}.{suffix}"):
            return layer, field
    return None


def is_int8_weight(name: str) -> bool:
    return name.endswith(".weight_int8")


def is_int8_scale(name: str) -> bool:
    return name.endswith(".weight_scale")


def int8_base(name: str) -> str:
    if is_int8_weight(name):
        return name[: -len(".weight_int8")]
    if is_int8_scale(name):
        return name[: -len(".weight_scale")]
    raise ValueError(f"not an int8 pair tensor: {name}")


def _load_array(handle: Any, name: str) -> Any:
    host = handle.get_tensor(name)
    value = mx.array(host)
    del host
    mx.eval(value)
    return value


def _load_plain_array(handle: Any, name: str) -> tuple[str, Any]:
    import numpy as np

    host = handle.get_tensor(name)
    path = checkpoint_to_mlx_path(name)
    if "conv1d.weight" in path and host.shape[-1] != 1:
        host = np.moveaxis(host, 2, 1)
    value = mx.array(host)
    del host
    if any(path.endswith(suffix) for suffix in NORM_SUFFIXES):
        value = value + mx.array(1.0, dtype=value.dtype)
    mx.eval(value)
    return path, value


def _construct_model(config: dict[str, Any]) -> Any:
    from mlx_lm.utils import _get_classes

    model_class, args_class = _get_classes(config)
    model = model_class(args_class.from_dict(config))
    model.eval()
    return model


def load_escha_model(
    local_dir: str | Path,
    *,
    progress: bool = True,
    memory_limit_gib: float | None = None,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Load all target-model tensors while avoiding fp16 expansion."""

    import ml_dtypes  # noqa: F401
    from safetensors import safe_open

    directory = Path(local_dir).expanduser().resolve()
    with open(directory / "config.json", encoding="utf-8") as handle:
        config = json.load(handle)
    with open(
        directory / "model.safetensors.index.json", encoding="utf-8"
    ) as handle:
        index = json.load(handle)

    config = dict(config)
    text_config = dict(config.get("text_config", config))
    text_config["norm_topk_prob"] = True
    if "text_config" in config:
        config["text_config"] = text_config
    else:
        config.update(text_config)

    if memory_limit_gib is not None:
        mx.set_memory_limit(int(memory_limit_gib * 1024**3))
    mx.set_default_device(mx.gpu)
    mx.reset_peak_memory()
    started = time.perf_counter()
    model = _construct_model(config)

    shards = sorted(set(index["weight_map"].values()))
    pending_int8: dict[str, dict[str, Any]] = {}
    pending_banks: dict[int, dict[str, Any]] = {}
    installed_int8 = 0
    installed_banks = 0
    plain_tensors = 0
    dropped_tensors = 0
    loaded_bytes = 0
    shard_reports = []

    for shard_index, shard_name in enumerate(shards, 1):
        shard_started = time.perf_counter()
        shard_path = directory / shard_name
        if progress:
            print(
                f"[escha-load] shard {shard_index}/{len(shards)} "
                f"{shard_name}",
                flush=True,
            )
        with safe_open(shard_path, framework="np") as handle:
            for name in handle.keys():
                if "mtp." in name or name.endswith(DROP_SUFFIXES):
                    dropped_tensors += 1
                    continue

                bank_target = packed_bank_field(name)
                if bank_target is not None:
                    layer, field = bank_target
                    value = _load_array(handle, name)
                    loaded_bytes += int(value.nbytes)
                    bank = pending_banks.setdefault(layer, {})
                    bank[field] = value
                    if REQUIRED_BANK_FIELDS.issubset(bank):
                        layer_module = model.language_model.layers[layer].mlp
                        switch_mlp = escha_runtime.EschaSwitchGLU(
                            bank["gate_up_code"],
                            bank["gate_up_rin"],
                            bank["gate_up_rout"],
                            bank["down_code"],
                            bank["down_rin"],
                            bank["down_rout"],
                        )
                        layer_module.switch_mlp = switch_mlp
                        layer_module.norm_topk_prob = True
                        del pending_banks[layer]
                        installed_banks += 1
                    continue

                if is_int8_weight(name) or is_int8_scale(name):
                    base = int8_base(name)
                    pair = pending_int8.setdefault(base, {})
                    field = "weight" if is_int8_weight(name) else "scale"
                    value = _load_array(handle, name)
                    loaded_bytes += int(value.nbytes)
                    pair[field] = value
                    if {"weight", "scale"}.issubset(pair):
                        int8_runtime.install_symmetric_int8_pair(
                            model,
                            base,
                            pair["weight"],
                            pair["scale"],
                        )
                        del pending_int8[base]
                        installed_int8 += 1
                    continue

                path, value = _load_plain_array(handle, name)
                loaded_bytes += int(value.nbytes)
                assign_path(model, path, value)
                plain_tensors += 1

        gc.collect()
        mx.clear_cache()
        shard_report = {
            "shard": shard_name,
            "seconds": time.perf_counter() - shard_started,
            "active_metal_bytes": int(mx.get_active_memory()),
            "peak_metal_bytes": int(mx.get_peak_memory()),
            "rss_bytes": current_rss_bytes(),
        }
        shard_reports.append(shard_report)
        if progress:
            print(
                f"[escha-load] installed banks={installed_banks}/40 "
                f"int8={installed_int8}/252 "
                f"Metal={shard_report['active_metal_bytes'] / 1024**3:.3f} GiB "
                f"RSS={shard_report['rss_bytes'] / 1024**3:.3f} GiB",
                flush=True,
            )

    if pending_int8:
        raise RuntimeError(
            f"incomplete int8 pairs after all shards: {sorted(pending_int8)}"
        )
    if pending_banks:
        raise RuntimeError(
            f"incomplete Escha banks after all shards: {sorted(pending_banks)}"
        )
    expected_layers = int(text_config["num_hidden_layers"])
    if installed_banks != expected_layers:
        raise RuntimeError(
            f"installed {installed_banks} Escha banks, expected {expected_layers}"
        )
    if installed_int8 != 252:
        raise RuntimeError(
            f"installed {installed_int8} int8 pairs, expected 252"
        )

    telemetry = {
        "kind": "escha_w2_mlx_load",
        "local_dir": str(directory),
        "shards": shard_reports,
        "installed_escha_banks": installed_banks,
        "installed_int8_pairs": installed_int8,
        "plain_tensors": plain_tensors,
        "dropped_tensors": dropped_tensors,
        "loaded_runtime_bytes": loaded_bytes,
        "load_seconds": time.perf_counter() - started,
        "active_metal_bytes": int(mx.get_active_memory()),
        "peak_metal_bytes": int(mx.get_peak_memory()),
        "rss_bytes": current_rss_bytes(),
        "peak_rss_bytes": peak_rss_bytes(),
    }
    return model, config, telemetry
