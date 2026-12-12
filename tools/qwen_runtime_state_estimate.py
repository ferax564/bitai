#!/usr/bin/env python3
"""Estimate Qwen3.6 decode cache state memory from config."""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Any


DTYPE_BYTES = {"fp32": 4, "bf16": 2, "fp16": 2}


def load_json(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def estimate(config: dict[str, Any], contexts: list[int], dtype: str, q4_cache_bytes: int = 0, scratch_bytes: int = 0) -> dict[str, Any]:
    text = config["text_config"]
    layers = text["layer_types"]
    full_layers = sum(1 for x in layers if x == "full_attention")
    linear_layers = sum(1 for x in layers if x == "linear_attention")
    elem = DTYPE_BYTES[dtype]

    kv_elems_per_token_layer = 2 * int(text["num_key_value_heads"]) * int(text["head_dim"])
    kv_bytes_per_token = full_layers * kv_elems_per_token_layer * elem

    recurrent_elems_per_layer = (
        int(text["linear_num_value_heads"])
        * int(text["linear_key_head_dim"])
        * int(text["linear_value_head_dim"])
    )
    recurrent_bytes = linear_layers * recurrent_elems_per_layer * elem

    qkv_channels = (
        2 * int(text["linear_num_key_heads"]) * int(text["linear_key_head_dim"])
        + int(text["linear_num_value_heads"]) * int(text["linear_value_head_dim"])
    )
    conv_tokens = max(int(text["linear_conv_kernel_dim"]) - 1, 0)
    conv_bytes = linear_layers * qkv_channels * conv_tokens * elem

    rows = []
    for ctx in contexts:
        kv = int(ctx) * kv_bytes_per_token
        total = kv + recurrent_bytes + conv_bytes + q4_cache_bytes + scratch_bytes
        rows.append({
            "context_tokens": int(ctx),
            "full_attention_kv_bytes": kv,
            "hybrid_state_bytes": recurrent_bytes + conv_bytes,
            "q4_expert_cache_bytes": q4_cache_bytes,
            "scratch_bytes": scratch_bytes,
            "estimated_total_bytes": total,
            "estimated_total_mib": math.ceil(total / (1024 * 1024)),
        })

    return {
        "kind": "qwen_runtime_state_estimate",
        "dtype": dtype,
        "full_attention_layers": full_layers,
        "linear_attention_layers": linear_layers,
        "kv_bytes_per_token": kv_bytes_per_token,
        "recurrent_bytes": recurrent_bytes,
        "conv_bytes": conv_bytes,
        "conv_tokens": conv_tokens,
        "q4_expert_cache_bytes": q4_cache_bytes,
        "scratch_bytes": scratch_bytes,
        "contexts": rows,
        "note": "Estimates resident decode state only: full-attention K/V, Gated DeltaNet recurrent/conv state, optional q4 expert cache, and scratch. It excludes checkpoint files and per-layer temporary tensors.",
    }


def parse_contexts(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip()]


def self_test() -> None:
    cfg = {
        "text_config": {
            "layer_types": ["linear_attention", "full_attention"],
            "num_key_value_heads": 2,
            "head_dim": 4,
            "linear_num_value_heads": 3,
            "linear_key_head_dim": 5,
            "linear_value_head_dim": 7,
            "linear_num_key_heads": 2,
            "linear_conv_kernel_dim": 4,
        }
    }
    out = estimate(cfg, [10], "fp16", 100, 20)
    assert out["full_attention_layers"] == 1
    assert out["linear_attention_layers"] == 1
    assert out["kv_bytes_per_token"] == 32
    assert out["recurrent_bytes"] == 210
    assert out["conv_bytes"] == 246
    assert out["contexts"][0]["estimated_total_bytes"] == 896
    assert parse_contexts("1, 2") == [1, 2]
    print("self-test passed")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir")
    p.add_argument("--contexts", default="19,64,512,2048,8192")
    p.add_argument("--dtype", choices=sorted(DTYPE_BYTES), default="fp16")
    p.add_argument("--q4-cache-bytes", type=int, default=0)
    p.add_argument("--scratch-bytes", type=int, default=0)
    p.add_argument("--out")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not args.local_dir:
        p.error("--local-dir is required unless --self-test is used")
    doc = estimate(load_json(os.path.join(args.local_dir, "config.json")), parse_contexts(args.contexts), args.dtype, args.q4_cache_bytes, args.scratch_bytes)
    text = json.dumps(doc, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
