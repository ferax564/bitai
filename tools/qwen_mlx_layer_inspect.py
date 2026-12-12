#!/usr/bin/env python3
"""Inspect one layer of the Unsloth Qwen3.6 MLX 4-bit pack.

Loads only a router tensor and selected expert slices. This is for local
evidence gathering under a small RAM cap, not full inference.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from safetensors import safe_open


MODEL = "unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit"
PROJS = ("gate_proj", "up_proj", "down_proj")


def load_json(path: str) -> dict:
    with open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"))


def tensor_path(local_dir: str, index: dict, name: str) -> str:
    return os.path.join(local_dir, index["weight_map"][name])


def tensor(local_dir: str, index: dict, name: str) -> torch.Tensor:
    with safe_open(tensor_path(local_dir, index, name), framework="pt", device="cpu") as f:
        return f.get_tensor(name)


def tensor_slice(local_dir: str, index: dict, name: str, expert: int) -> torch.Tensor:
    with safe_open(tensor_path(local_dir, index, name), framework="pt", device="cpu") as f:
        return f.get_slice(name)[expert]


def stats(x: torch.Tensor) -> dict[str, float]:
    y = x.float()
    return {
        "min": float(y.min()),
        "mean": float(y.mean()),
        "std": float(y.std()),
        "max": float(y.max()),
    }


def fmt_stats(s: dict[str, float]) -> str:
    return f"min={s['min']:.6g} mean={s['mean']:.6g} std={s['std']:.6g} max={s['max']:.6g}"


def packed_u32_nibble_hist(x: torch.Tensor) -> np.ndarray:
    arr = x.cpu().numpy().astype(np.uint32, copy=False).reshape(-1)
    shifts = np.arange(0, 32, 4, dtype=np.uint32)
    nibbles = ((arr[:, None] >> shifts) & np.uint32(0xF)).reshape(-1)
    return np.bincount(nibbles, minlength=16)


def print_router(local_dir: str, index: dict, layer: int, top: int) -> None:
    name = f"language_model.model.layers.{layer}.mlp.gate.weight"
    w = tensor(local_dir, index, name).float()
    norms = torch.linalg.vector_norm(w, dim=1)
    print(f"router {name}: shape={tuple(w.shape)} bytes={w.numel() * 2}")
    print(f"  row_norms {fmt_stats(stats(norms))}")
    top_norms = torch.topk(norms, top)
    print("  largest router row norms:")
    for value, expert in zip(top_norms.values.tolist(), top_norms.indices.tolist()):
        print(f"    expert={expert:3d} norm={value:.6g}")

    unit = w / norms[:, None].clamp_min(1e-12)
    cos = unit @ unit.T
    cos.fill_diagonal_(-2)
    flat = torch.topk(cos.reshape(-1), top)
    n = cos.shape[0]
    print("  nearest router rows by cosine:")
    for value, idx in zip(flat.values.tolist(), flat.indices.tolist()):
        a, b = divmod(idx, n)
        if a < b:
            print(f"    experts={a:3d},{b:3d} cosine={value:.6g}")


def print_expert(local_dir: str, index: dict, layer: int, expert: int) -> None:
    print(f"expert layer={layer} expert={expert}")
    for proj in PROJS:
        base = f"language_model.model.layers.{layer}.mlp.switch_mlp.{proj}"
        w = tensor_slice(local_dir, index, base + ".weight", expert)
        scales = tensor_slice(local_dir, index, base + ".scales", expert)
        biases = tensor_slice(local_dir, index, base + ".biases", expert)
        hist = packed_u32_nibble_hist(w)
        total = int(hist.sum())
        entropy = -sum((c / total) * np.log2(c / total) for c in hist if c)
        print(f"  {proj}:")
        print(f"    packed_weight shape={tuple(w.shape)} bytes={w.numel() * 4}")
        print(f"    scales {tuple(scales.shape)} {fmt_stats(stats(scales))}")
        print(f"    biases {tuple(biases.shape)} {fmt_stats(stats(biases))}")
        print(f"    q4_nibble_entropy={entropy:.4f} bits")
        print("    q4_nibble_hist=" + ",".join(str(int(x)) for x in hist))


def self_test() -> None:
    hist = packed_u32_nibble_hist(torch.tensor([0xFEDCBA98, 0x76543210], dtype=torch.uint32))
    assert hist.tolist() == [1] * 16
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir", required=False)
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--expert", type=int, action="append")
    p.add_argument("--top", type=int, default=8)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)

    if args.self_test:
        self_test()
        return 0
    if not args.local_dir:
        p.error("--local-dir is required unless --self-test is used")

    index = load_json(os.path.join(args.local_dir, "model.safetensors.index.json"))
    print(f"model={MODEL}")
    print(f"local_dir={args.local_dir}")
    print_router(args.local_dir, index, args.layer, args.top)
    for expert in args.expert or [0]:
        print_expert(args.local_dir, index, args.layer, expert)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
