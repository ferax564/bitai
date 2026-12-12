#!/usr/bin/env python3
"""Prompt-conditioned router probe for the Unsloth Qwen3.6 MLX pack.

This is a cheap proxy: it routes normalized token embeddings through one layer's
router. It does not run attention or previous layers, so it is not real expert
firing. It validates tokenizer -> quantized embedding -> norm -> router math.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch
from safetensors import safe_open
from tokenizers import Tokenizer


def load_json(path: str) -> dict:
    with open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"))


def tensor_path(local_dir: str, index: dict, name: str) -> str:
    return os.path.join(local_dir, index["weight_map"][name])


def get_tensor(local_dir: str, index: dict, name: str) -> torch.Tensor:
    with safe_open(tensor_path(local_dir, index, name), framework="pt", device="cpu") as f:
        return f.get_tensor(name)


def get_row(local_dir: str, index: dict, name: str, row: int) -> torch.Tensor:
    with safe_open(tensor_path(local_dir, index, name), framework="pt", device="cpu") as f:
        return f.get_slice(name)[row]


def unpack_u32(values: torch.Tensor, bits: int) -> torch.Tensor:
    values = values.to(torch.int64).reshape(-1)
    mask = (1 << bits) - 1
    per_word = 32 // bits
    shifts = torch.arange(0, 32, bits, dtype=torch.int64)
    out = ((values[:, None] >> shifts[:per_word]) & mask).reshape(-1)
    return out.float()


def dequant_row(q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, bits: int, group: int) -> torch.Tensor:
    codes = unpack_u32(q, bits)
    n = scales.numel() * group
    codes = codes[:n].reshape(scales.numel(), group)
    return (codes * scales.float()[:, None] + biases.float()[:, None]).reshape(-1)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(torch.mean(x * x) + eps) * (1.0 + weight.float())


def route(router: torch.Tensor, x: torch.Tensor, topk: int) -> tuple[torch.Tensor, torch.Tensor]:
    logits = router.float() @ x.float()
    top = torch.topk(logits, topk)
    probs = torch.softmax(top.values.float(), dim=0)
    return top.indices, probs


def self_test() -> None:
    packed = torch.tensor([0x76543210], dtype=torch.uint32)
    assert unpack_u32(packed, 4).tolist() == list(range(8))
    q = torch.tensor([0x03020100], dtype=torch.uint32)
    scales = torch.tensor([2.0], dtype=torch.float32)
    biases = torch.tensor([1.0], dtype=torch.float32)
    assert dequant_row(q, scales, biases, 8, 4).tolist() == [1.0, 3.0, 5.0, 7.0]
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir")
    p.add_argument("--pack", default="generated_packs/qwen3.6-k32-router-norm-routed")
    p.add_argument("--prompt")
    p.add_argument("--prompt-file")
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--last-tokens", type=int, default=16)
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)

    if args.self_test:
        self_test()
        return 0
    if not args.local_dir:
        p.error("--local-dir is required unless --self-test is used")
    if not args.prompt and not args.prompt_file:
        p.error("--prompt or --prompt-file is required")

    prompt = args.prompt
    if args.prompt_file:
        with open(args.prompt_file, "r", encoding="utf-8") as f:
            prompt = f.read()

    cfg = load_json(os.path.join(args.local_dir, "config.json"))
    text = cfg.get("text_config", cfg)
    qcfg = cfg["quantization"]["language_model.model.embed_tokens"]
    index = load_json(os.path.join(args.local_dir, "model.safetensors.index.json"))
    manifest = load_json(os.path.join(args.pack, "routed-pack-manifest.json"))
    kept = set(manifest["layers"][str(args.layer)]["experts"])

    tokenizer = Tokenizer.from_file(os.path.join(args.local_dir, "tokenizer.json"))
    enc = tokenizer.encode(prompt)
    token_ids = enc.ids[-args.last_tokens :]
    token_text = enc.tokens[-args.last_tokens :]

    router_name = f"language_model.model.layers.{args.layer}.mlp.gate.weight"
    norm_name = f"language_model.model.layers.{args.layer}.post_attention_layernorm.weight"
    router = get_tensor(args.local_dir, index, router_name)
    norm_weight = get_tensor(args.local_dir, index, norm_name)

    rows = []
    hits = 0
    mass_in_keep = 0.0
    for pos, (tid, piece) in enumerate(zip(token_ids, token_text)):
        q = get_row(args.local_dir, index, "language_model.model.embed_tokens.weight", tid)
        scales = get_row(args.local_dir, index, "language_model.model.embed_tokens.scales", tid)
        biases = get_row(args.local_dir, index, "language_model.model.embed_tokens.biases", tid)
        emb = dequant_row(q, scales, biases, qcfg["bits"], qcfg["group_size"])
        x = rms_norm(emb, norm_weight, text["rms_norm_eps"])
        experts, probs = route(router, x, args.topk)
        experts_l = [int(x) for x in experts.tolist()]
        probs_l = [float(x) for x in probs.tolist()]
        kept_flags = [e in kept for e in experts_l]
        hits += int(kept_flags[0])
        mass_in_keep += sum(p for e, p in zip(experts_l, probs_l) if e in kept)
        rows.append({
            "pos": pos,
            "token_id": int(tid),
            "token": piece,
            "top_experts": experts_l,
            "top_probs": probs_l,
            "top1_in_keep": kept_flags[0],
            "topk_in_keep": sum(kept_flags),
        })

    out = {
        "warning": "Embedding-proxy route only; not real post-attention MoE firing.",
        "layer": args.layer,
        "tokens": len(token_ids),
        "keep_per_layer": manifest["keep_per_layer"],
        "top1_keep_rate": hits / max(1, len(token_ids)),
        "avg_topk_mass_in_keep": mass_in_keep / max(1, len(token_ids)),
        "rows": rows,
    }
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
