#!/usr/bin/env python3
"""Extract a compact routed-expert pack from the Unsloth MLX Qwen3.6 pack.

The output is a custom scaffold for a sparse runner: tensors keep their source
names but expert-major tensors have shape [K, ...] and metadata records the
original expert IDs.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(__file__))
from qwen_current_status import compression_gate  # noqa: E402


PROJS = ("gate_proj", "up_proj", "down_proj")
PARTS = ("weight", "scales", "biases")


def load_json(path: str) -> dict:
    with open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"))


def write_json(path: str, data: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")


def source_path(local_dir: str, index: dict, name: str) -> str:
    return os.path.join(local_dir, index["weight_map"][name])


def read_tensor(local_dir: str, index: dict, name: str) -> torch.Tensor:
    with safe_open(source_path(local_dir, index, name), framework="pt", device="cpu") as f:
        return f.get_tensor(name)


def read_expert_rows(local_dir: str, index: dict, name: str, experts: list[int]) -> torch.Tensor:
    with safe_open(source_path(local_dir, index, name), framework="pt", device="cpu") as f:
        s = f.get_slice(name)
        rows = [s[e] for e in experts]
    return torch.stack(rows, dim=0).contiguous()


def layer_tensors(local_dir: str, index: dict, layer: int, experts: list[int]) -> dict[str, torch.Tensor]:
    out = {}
    router_name = f"language_model.model.layers.{layer}.mlp.gate.weight"
    out[router_name] = read_tensor(local_dir, index, router_name)
    for proj in PROJS:
        for part in PARTS:
            name = f"language_model.model.layers.{layer}.mlp.switch_mlp.{proj}.{part}"
            out[name] = read_expert_rows(local_dir, index, name, experts)
    return out


def tensor_nbytes(tensors: dict[str, torch.Tensor]) -> int:
    return sum(t.numel() * t.element_size() for t in tensors.values())


def extract(local_dir: str, plan_path: str, out_dir: str, overwrite: bool) -> dict:
    plan = load_json(plan_path)
    cfg = load_json(os.path.join(local_dir, "config.json"))
    index = load_json(os.path.join(local_dir, "model.safetensors.index.json"))
    layers = sorted((int(k), v["keep"]) for k, v in plan["layers"].items())

    if os.path.exists(out_dir):
        if not overwrite:
            raise SystemExit(f"output exists: {out_dir}")
        shutil.rmtree(out_dir)
    os.makedirs(out_dir)

    manifest = {
        "source": plan.get("model"),
        "source_local_dir": local_dir,
        "kind": "qwen3_6_mlx_routed_subset",
        "plan": os.path.abspath(plan_path),
        "warning": plan.get("warning"),
        "keep_per_layer": plan["keep_per_layer"],
        "layers": {},
        "shards": {},
    }
    total = 0
    for layer, experts in layers:
        tensors = layer_tensors(local_dir, index, layer, experts)
        shard = f"layer-{layer:02d}.safetensors"
        save_file(tensors, os.path.join(out_dir, shard))
        nbytes = tensor_nbytes(tensors)
        total += nbytes
        manifest["layers"][str(layer)] = {
            "experts": experts,
            "shard": shard,
            "tensor_count": len(tensors),
            "tensor_bytes": nbytes,
        }
        manifest["shards"][shard] = {
            "bytes": os.path.getsize(os.path.join(out_dir, shard)),
            "layer": layer,
        }

    copied = []
    for name in ("config.json", "tokenizer_config.json", "chat_template.jinja", "processor_config.json"):
        src = os.path.join(local_dir, name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(out_dir, name))
            copied.append(name)
    manifest["copied_metadata"] = copied
    manifest["estimated_tensor_payload_bytes"] = total
    manifest["config_text"] = cfg.get("text_config", cfg)
    write_json(os.path.join(out_dir, "routed-pack-manifest.json"), manifest)
    return manifest


def self_test() -> None:
    x = {"a": torch.zeros((2, 3), dtype=torch.uint32), "b": torch.ones((4,), dtype=torch.bfloat16)}
    assert tensor_nbytes(x) == 2 * 3 * 4 + 4 * 2
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir", required=False)
    p.add_argument("--plan", required=False)
    p.add_argument("--out", required=False)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--allow-untrusted-local-mechanics", action="store_true")
    p.add_argument("--golden-dir", default="golden/qwen3.6-official")
    p.add_argument("--source-vs-golden", default="docs/plans/qwen3.6-source-vs-golden.json")
    p.add_argument("--official-cache-parity", default="docs/plans/qwen3.6-official-cache-parity.json")
    p.add_argument("--golden-sanity", default="docs/plans/qwen3.6-golden-sanity.json")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)

    if args.self_test:
        self_test()
        return 0
    for attr in ("local_dir", "plan", "out"):
        if not getattr(args, attr):
            p.error(f"--{attr.replace('_', '-')} is required unless --self-test is used")

    gate = compression_gate(args.golden_dir, args.source_vs_golden, args.official_cache_parity, args.golden_sanity, args.local_dir)
    if not args.allow_untrusted_local_mechanics and not gate["compression_allowed"]:
        raise SystemExit("static pack extraction is frozen: " + json.dumps(gate, sort_keys=True))

    manifest = extract(args.local_dir, args.plan, args.out, args.overwrite)
    print(json.dumps({
        "out": args.out,
        "layers": len(manifest["layers"]),
        "keep_per_layer": manifest["keep_per_layer"],
        "estimated_tensor_payload_bytes": manifest["estimated_tensor_payload_bytes"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
