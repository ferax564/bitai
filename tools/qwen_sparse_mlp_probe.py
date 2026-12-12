#!/usr/bin/env python3
"""Run prompt-proxy inputs through real K32 quantized routed experts.

This is still not full model inference: inputs are normalized token embeddings,
not true layer hidden states. It does run real packed q4 expert matrices from
the generated routed pack.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
from safetensors import safe_open
from tokenizers import Tokenizer


PROJS = ("gate_proj", "up_proj", "down_proj")


def load_json(path: str) -> dict:
    with open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"))


def source_tensor_path(local_dir: str, index: dict, name: str) -> str:
    return os.path.join(local_dir, index["weight_map"][name])


def source_tensor(local_dir: str, index: dict, name: str) -> torch.Tensor:
    with safe_open(source_tensor_path(local_dir, index, name), framework="pt", device="cpu") as f:
        return f.get_tensor(name)


def source_row(local_dir: str, index: dict, name: str, row: int) -> torch.Tensor:
    with safe_open(source_tensor_path(local_dir, index, name), framework="pt", device="cpu") as f:
        return f.get_slice(name)[row]


def pack_slice(pack_dir: str, shard: str, name: str, row: int) -> torch.Tensor:
    with safe_open(os.path.join(pack_dir, shard), framework="pt", device="cpu") as f:
        return f.get_slice(name)[row]


def unpack_u32(values: torch.Tensor, bits: int) -> torch.Tensor:
    values = values.to(torch.int64).reshape(-1)
    mask = (1 << bits) - 1
    per_word = 32 // bits
    shifts = torch.arange(0, 32, bits, dtype=torch.int64)
    return ((values[:, None] >> shifts[:per_word]) & mask).reshape(-1).float()


def dequant_matrix(q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, bits: int, group: int) -> torch.Tensor:
    rows, groups = scales.shape
    codes = unpack_u32(q, bits)[: rows * groups * group]
    codes = codes.reshape(rows, groups, group)
    return (codes * scales.float()[:, :, None] + biases.float()[:, :, None]).reshape(rows, groups * group)


def dequant_row(q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, bits: int, group: int) -> torch.Tensor:
    return dequant_matrix(q.unsqueeze(0), scales.unsqueeze(0), biases.unsqueeze(0), bits, group).reshape(-1)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(torch.mean(x * x) + eps) * (1.0 + weight.float())


def route(router: torch.Tensor, x: torch.Tensor, topk: int) -> tuple[list[int], list[float], list[float]]:
    logits = router.float() @ x.float()
    top = torch.topk(logits, topk)
    probs = torch.softmax(top.values.float(), dim=0)
    return [int(x) for x in top.indices.tolist()], [float(x) for x in top.values.tolist()], [float(x) for x in probs.tolist()]


def expert_output(pack_dir: str, manifest: dict, layer: int, original_expert: int, x: torch.Tensor, bits: int, group: int) -> torch.Tensor:
    layer_info = manifest["layers"][str(layer)]
    compact = layer_info["experts"].index(original_expert)
    shard = layer_info["shard"]
    base = f"language_model.model.layers.{layer}.mlp.switch_mlp"

    mats = {}
    for proj in PROJS:
        prefix = f"{base}.{proj}"
        q = pack_slice(pack_dir, shard, prefix + ".weight", compact)
        scales = pack_slice(pack_dir, shard, prefix + ".scales", compact)
        biases = pack_slice(pack_dir, shard, prefix + ".biases", compact)
        mats[proj] = dequant_matrix(q, scales, biases, bits, group)

    gate = mats["gate_proj"] @ x.float()
    up = mats["up_proj"] @ x.float()
    hidden = torch.nn.functional.silu(gate) * up
    return mats["down_proj"] @ hidden


def self_test() -> None:
    packed = torch.tensor([[0x76543210]], dtype=torch.uint32)
    scales = torch.ones((1, 1), dtype=torch.float32)
    biases = torch.zeros((1, 1), dtype=torch.float32)
    assert dequant_matrix(packed, scales, biases, 4, 8).reshape(-1).tolist() == list(range(8))
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir")
    p.add_argument("--pack", default="generated_packs/qwen3.6-k32-router-norm-routed")
    p.add_argument("--prompt")
    p.add_argument("--prompt-file")
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--last-tokens", type=int, default=4)
    p.add_argument("--router-topk", type=int, default=8)
    p.add_argument("--max-experts", type=int, default=2)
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
    embed_q = cfg["quantization"]["language_model.model.embed_tokens"]
    expert_q = cfg["quantization"][f"language_model.model.layers.{args.layer}.mlp.switch_mlp.gate_proj"]
    index = load_json(os.path.join(args.local_dir, "model.safetensors.index.json"))
    manifest = load_json(os.path.join(args.pack, "routed-pack-manifest.json"))
    kept = set(manifest["layers"][str(args.layer)]["experts"])

    tokenizer = Tokenizer.from_file(os.path.join(args.local_dir, "tokenizer.json"))
    enc = tokenizer.encode(prompt)
    token_ids = enc.ids[-args.last_tokens :]
    token_text = enc.tokens[-args.last_tokens :]

    router_name = f"language_model.model.layers.{args.layer}.mlp.gate.weight"
    norm_name = f"language_model.model.layers.{args.layer}.post_attention_layernorm.weight"
    router = source_tensor(args.local_dir, index, router_name)
    norm_weight = source_tensor(args.local_dir, index, norm_name)

    rows = []
    for pos, (tid, piece) in enumerate(zip(token_ids, token_text)):
        q = source_row(args.local_dir, index, "language_model.model.embed_tokens.weight", tid)
        scales = source_row(args.local_dir, index, "language_model.model.embed_tokens.scales", tid)
        biases = source_row(args.local_dir, index, "language_model.model.embed_tokens.biases", tid)
        emb = dequant_row(q, scales, biases, embed_q["bits"], embed_q["group_size"])
        x = rms_norm(emb, norm_weight, text["rms_norm_eps"])
        experts, logits, probs = route(router, x, args.router_topk)

        computed = []
        for expert, logit, prob in zip(experts, logits, probs):
            if expert not in kept:
                continue
            y = expert_output(args.pack, manifest, args.layer, expert, x, expert_q["bits"], expert_q["group_size"])
            computed.append({
                "expert": expert,
                "router_logit": logit,
                "router_topk_prob": prob,
                "output_norm": float(torch.linalg.vector_norm(y)),
                "output_mean": float(y.float().mean()),
                "output_std": float(y.float().std()),
            })
            if len(computed) >= args.max_experts:
                break

        rows.append({
            "pos": pos,
            "token_id": int(tid),
            "token": piece,
            "router_top_experts": experts,
            "kept_in_topk": [e for e in experts if e in kept],
            "computed_experts": computed,
        })

    print(json.dumps({
        "warning": "Proxy sparse MLP only; input is normalized embedding, not true layer hidden state.",
        "layer": args.layer,
        "tokens": len(rows),
        "pack": args.pack,
        "rows": rows,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
