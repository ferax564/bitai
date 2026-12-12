#!/usr/bin/env python3
"""Build/evaluate a K-expert plan from prompt-conditioned proxy routes.

Proxy route means token embedding -> layer post-attention RMSNorm -> router.
It is not true hidden-state routing, but it is prompt-conditioned and much
closer to the target than static router row norms.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
from safetensors import safe_open
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(__file__))
from qwen_current_status import compression_gate  # noqa: E402


DEFAULT_PROMPTS = [
    "Write a Python function to parse JSON safely and return useful errors.",
    "You are an agent. Use the file search tool, inspect the repository, then summarize the next action.",
    "Explain why sparse mixture of experts models can reduce compute without reducing total parameters.",
    "Fix a Rust build error caused by a missing module and keep the CLI behavior stable.",
    "Given a failing test, inspect the code path, patch the root cause, and report the verification command.",
]


def load_json(path: str) -> dict:
    with open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"))


def tensor_path(local_dir: str, index: dict, name: str) -> str:
    return os.path.join(local_dir, index["weight_map"][name])


def tensor(local_dir: str, index: dict, name: str) -> torch.Tensor:
    with safe_open(tensor_path(local_dir, index, name), framework="pt", device="cpu") as f:
        return f.get_tensor(name)


def row(local_dir: str, index: dict, name: str, i: int) -> torch.Tensor:
    with safe_open(tensor_path(local_dir, index, name), framework="pt", device="cpu") as f:
        return f.get_slice(name)[i]


def unpack_u32(values: torch.Tensor, bits: int) -> torch.Tensor:
    values = values.to(torch.int64).reshape(-1)
    mask = (1 << bits) - 1
    per_word = 32 // bits
    shifts = torch.arange(0, 32, bits, dtype=torch.int64)
    return ((values[:, None] >> shifts[:per_word]) & mask).reshape(-1).float()


def dequant_row(q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, bits: int, group: int) -> torch.Tensor:
    codes = unpack_u32(q, bits)
    n = scales.numel() * group
    codes = codes[:n].reshape(scales.numel(), group)
    return (codes * scales.float()[:, None] + biases.float()[:, None]).reshape(-1)


def rms_norm_batch(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(torch.mean(x * x, dim=1, keepdim=True) + eps) * (1.0 + weight.float())


def read_prompts(path: str | None) -> list[str]:
    if not path:
        return DEFAULT_PROMPTS
    with open(path, "r", encoding="utf-8") as f:
        if path.endswith(".json"):
            data = json.load(f)
            return data if isinstance(data, list) else data["prompts"]
        return [line.strip() for line in f if line.strip()]


def token_ids(local_dir: str, prompts: list[str], last_tokens: int) -> list[int]:
    tokenizer = Tokenizer.from_file(os.path.join(local_dir, "tokenizer.json"))
    ids = []
    for prompt in prompts:
        ids.extend(tokenizer.encode(prompt).ids[-last_tokens:])
    return ids


def embeddings(local_dir: str, index: dict, cfg: dict, ids: list[int]) -> tuple[torch.Tensor, list[int]]:
    qcfg = cfg["quantization"]["language_model.model.embed_tokens"]
    unique = sorted(set(ids))
    rows = []
    for tid in unique:
        q = row(local_dir, index, "language_model.model.embed_tokens.weight", tid)
        scales = row(local_dir, index, "language_model.model.embed_tokens.scales", tid)
        biases = row(local_dir, index, "language_model.model.embed_tokens.biases", tid)
        rows.append(dequant_row(q, scales, biases, qcfg["bits"], qcfg["group_size"]))
    by_id = {tid: i for i, tid in enumerate(unique)}
    ordered = torch.stack([rows[by_id[tid]] for tid in ids], dim=0)
    return ordered, unique


def plan_bytes(cfg: dict, keep: int) -> int:
    text = cfg.get("text_config", cfg)
    hidden = text["hidden_size"]
    inter = text["moe_intermediate_size"]
    group = cfg["quantization"]["group_size"]
    qbits = cfg["quantization"]["bits"]
    weight_bytes = 3 * hidden * inter * qbits // 8
    scale_bias_bytes = 3 * inter * (hidden // group) * 2 * 2
    return (weight_bytes + scale_bias_bytes) * keep * text["num_hidden_layers"]


def evaluate_keep(experts: torch.Tensor, probs: torch.Tensor, keep: set[int]) -> tuple[int, float]:
    top1_hits = 0
    mass = 0.0
    for row_experts, row_probs in zip(experts.tolist(), probs.tolist()):
        top1_hits += int(row_experts[0] in keep)
        mass += sum(p for e, p in zip(row_experts, row_probs) if e in keep)
    return top1_hits, mass


def build(local_dir: str, prompts: list[str], keep: int, last_tokens: int, topk: int, baseline_plan: str | None) -> dict:
    cfg = load_json(os.path.join(local_dir, "config.json"))
    text = cfg.get("text_config", cfg)
    index = load_json(os.path.join(local_dir, "model.safetensors.index.json"))
    ids = token_ids(local_dir, prompts, last_tokens)
    emb, unique_ids = embeddings(local_dir, index, cfg, ids)
    baseline = load_json(baseline_plan) if baseline_plan else None

    out = {
        "model": "unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit",
        "kind": "prompt_proxy_route_mass",
        "warning": "Proxy only: routes normalized embeddings, not true layer hidden states.",
        "keep_per_layer": keep,
        "router_topk": topk,
        "prompt_count": len(prompts),
        "token_count": len(ids),
        "unique_token_count": len(unique_ids),
        "estimated_routed_bytes": plan_bytes(cfg, keep),
        "layers": {},
        "coverage": {"prompt_proxy": {}, "baseline": {}},
    }
    total_top1 = 0
    total_mass = 0.0
    base_top1 = 0
    base_mass = 0.0
    denom = text["num_hidden_layers"] * len(ids)

    for layer in range(text["num_hidden_layers"]):
        router = tensor(local_dir, index, f"language_model.model.layers.{layer}.mlp.gate.weight").float()
        norm = tensor(local_dir, index, f"language_model.model.layers.{layer}.post_attention_layernorm.weight")
        x = rms_norm_batch(emb, norm, text["rms_norm_eps"])
        logits = x @ router.T
        top = torch.topk(logits, topk, dim=1)
        probs = torch.softmax(top.values.float(), dim=1)

        score = torch.zeros(text["num_experts"], dtype=torch.float64)
        freq = torch.zeros(text["num_experts"], dtype=torch.int64)
        for experts_row, probs_row in zip(top.indices, probs):
            for expert, prob in zip(experts_row.tolist(), probs_row.tolist()):
                score[expert] += prob
                freq[expert] += 1
        kept = sorted(int(x) for x in torch.topk(score, keep).indices.tolist())
        top1, mass = evaluate_keep(top.indices, probs, set(kept))
        total_top1 += top1
        total_mass += mass

        layer_doc = {
            "keep": kept,
            "top1_keep_rate": top1 / len(ids),
            "avg_topk_mass_in_keep": mass / len(ids),
            "top_scored": [
                {"expert": int(i), "score": float(score[i]), "freq": int(freq[i])}
                for i in torch.topk(score, min(8, keep)).indices.tolist()
            ],
        }
        if baseline:
            base_keep = set(baseline["layers"][str(layer)]["keep"])
            b_top1, b_mass = evaluate_keep(top.indices, probs, base_keep)
            base_top1 += b_top1
            base_mass += b_mass
            layer_doc["baseline_top1_keep_rate"] = b_top1 / len(ids)
            layer_doc["baseline_avg_topk_mass_in_keep"] = b_mass / len(ids)
        out["layers"][str(layer)] = layer_doc

    out["coverage"]["prompt_proxy"] = {
        "top1_keep_rate": total_top1 / denom,
        "avg_topk_mass_in_keep": total_mass / denom,
    }
    if baseline:
        out["coverage"]["baseline"] = {
            "plan": baseline_plan,
            "top1_keep_rate": base_top1 / denom,
            "avg_topk_mass_in_keep": base_mass / denom,
        }
    return out


def self_test() -> None:
    packed = torch.tensor([0x76543210], dtype=torch.uint32)
    assert unpack_u32(packed, 4).tolist() == list(range(8))
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir")
    p.add_argument("--prompts")
    p.add_argument("--keep", type=int, default=32)
    p.add_argument("--last-tokens", type=int, default=24)
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--baseline-plan")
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
        raise SystemExit("prompt-proxy compression plan is frozen: " + json.dumps(gate, sort_keys=True))
    prompts = read_prompts(args.prompts)
    plan = build(args.local_dir, prompts, args.keep, args.last_tokens, args.topk, args.baseline_plan)
    text = json.dumps(plan, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
