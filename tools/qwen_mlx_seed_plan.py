#!/usr/bin/env python3
"""Build a first-pass expert keep plan from router row norms.

This is a seed plan only. Replace it with prompt-trace saliency once traces
exist.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(__file__))
from qwen_current_status import compression_gate  # noqa: E402


def load_json(path: str) -> dict:
    with open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"))


def tensor_path(local_dir: str, index: dict, name: str) -> str:
    return os.path.join(local_dir, index["weight_map"][name])


def router(local_dir: str, index: dict, layer: int) -> torch.Tensor:
    name = f"language_model.model.layers.{layer}.mlp.gate.weight"
    with safe_open(tensor_path(local_dir, index, name), framework="pt", device="cpu") as f:
        return f.get_tensor(name).float()


def build_plan(local_dir: str, keep: int) -> dict:
    cfg = load_json(os.path.join(local_dir, "config.json"))
    text = cfg.get("text_config", cfg)
    index = load_json(os.path.join(local_dir, "model.safetensors.index.json"))
    layers = text["num_hidden_layers"]
    experts = text["num_experts"]
    hidden = text["hidden_size"]
    inter = text["moe_intermediate_size"]
    group = cfg["quantization"]["group_size"]
    qbits = cfg["quantization"]["bits"]
    weight_bytes = 3 * hidden * inter * qbits // 8
    scale_bias_bytes = 3 * inter * (hidden // group) * 2 * 2
    per_expert_actual = weight_bytes + scale_bias_bytes

    out = {
        "model": "unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit",
        "kind": "router_norm_seed",
        "warning": "Seed only: router row norm is not prompt firing saliency.",
        "keep_per_layer": keep,
        "estimated_routed_bytes": per_expert_actual * keep * layers,
        "layers": {},
    }
    for layer in range(layers):
        norms = torch.linalg.vector_norm(router(local_dir, index, layer), dim=1)
        top = torch.topk(norms, keep)
        kept = sorted(int(x) for x in top.indices.tolist())
        out["layers"][str(layer)] = {
            "keep": kept,
            "max_norm": float(top.values.max()),
            "min_kept_norm": float(top.values.min()),
            "mean_norm": float(norms.mean()),
        }
        assert len(kept) == keep
        assert all(0 <= x < experts for x in kept)
    return out


def self_test() -> None:
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "x.json"
        path.write_text('{"ok": true, "n": 3}', encoding="utf-8")
        assert load_json(str(path)) == {"ok": True, "n": 3}
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir")
    p.add_argument("--keep", type=int, default=32)
    p.add_argument("--allow-untrusted-compression", action="store_true")
    p.add_argument("--golden-dir", default="golden/qwen3.6-official")
    p.add_argument("--source-vs-golden", default="docs/plans/qwen3.6-source-vs-golden.json")
    p.add_argument("--official-cache-parity", default="docs/plans/qwen3.6-official-cache-parity.json")
    p.add_argument("--golden-sanity", default="docs/plans/qwen3.6-golden-sanity.json")
    p.add_argument("--out")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not args.local_dir:
        p.error("--local-dir is required unless --self-test is used")

    gate = compression_gate(args.golden_dir, args.source_vs_golden, args.official_cache_parity, args.golden_sanity, args.local_dir)
    if not args.allow_untrusted_compression and not gate["compression_allowed"]:
        raise SystemExit("router-norm seed compression plan is frozen: " + json.dumps(gate, sort_keys=True))

    plan = build_plan(args.local_dir, args.keep)
    text = json.dumps(plan, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
