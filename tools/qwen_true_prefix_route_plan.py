#!/usr/bin/env python3
"""Build a K-expert plan from true Qwen3.6 prefix routes.

This runs the implemented linear-attention prefix layers against the full
Unsloth MLX source pack, including routed expert outputs. It stops before the
first full-attention layer.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(__file__))
import qwen_sparse_prefix_trace as qwen  # noqa: E402
from qwen_current_status import compression_gate  # noqa: E402


DEFAULT_PROMPTS = [
    "Write a Python function to parse JSON safely and return useful errors.",
    "You are an agent. Use the file search tool, inspect the repository, then summarize the next action.",
    "Explain why sparse mixture of experts models can reduce compute without reducing total parameters.",
    "Fix a Rust build error caused by a missing module and keep the CLI behavior stable.",
    "Given a failing test, inspect the code path, patch the root cause, and report the verification command.",
]


def read_prompts(path: str | None, prompt: str | None) -> list[str]:
    if prompt:
        return [prompt]
    if not path:
        return DEFAULT_PROMPTS
    with open(path, "r", encoding="utf-8") as f:
        if path.endswith(".json"):
            data = json.load(f)
            return data if isinstance(data, list) else data["prompts"]
        return [line.strip() for line in f if line.strip()]


def expert_out(local_dir: str, index: dict, cfg: dict, layer: int, expert: int, x: torch.Tensor) -> torch.Tensor:
    mats = {}
    for proj in qwen.PROJS:
        prefix = f"language_model.model.layers.{layer}.mlp.switch_mlp.{proj}"
        qcfg = cfg["quantization"][prefix]
        mats[proj] = qwen.dequant_matrix(
            qwen.row(local_dir, index, prefix + ".weight", expert),
            qwen.row(local_dir, index, prefix + ".scales", expert),
            qwen.row(local_dir, index, prefix + ".biases", expert),
            qcfg["bits"],
            qcfg["group_size"],
        )
    gate = mats["gate_proj"] @ x.float()
    up = mats["up_proj"] @ x.float()
    return mats["down_proj"] @ (F.silu(gate) * up)


def source_moe(local_dir: str, index: dict, cfg: dict, layer: int, x: torch.Tensor, topk: int, stats: dict) -> tuple[torch.Tensor, list[dict]]:
    text = cfg["text_config"]
    prefix = f"language_model.model.layers.{layer}"
    mlp_in = qwen.rms_norm(x, qwen.tensor(local_dir, index, prefix + ".post_attention_layernorm.weight"), text["rms_norm_eps"])
    router = qwen.tensor(local_dir, index, prefix + ".mlp.gate.weight").float()
    full_probs = torch.softmax((mlp_in @ router.T).float(), dim=-1)
    top = torch.topk(full_probs, topk, dim=1)
    weights = top.values / top.values.sum(dim=-1, keepdim=True)

    out = torch.zeros_like(mlp_in)
    rows = []
    for token_i in range(mlp_in.shape[0]):
        token_out = torch.zeros(text["hidden_size"])
        experts = [int(v) for v in top.indices[token_i].tolist()]
        probs = [float(v) for v in weights[token_i].tolist()]
        norms = []
        for expert, prob in zip(experts, probs):
            y = expert_out(local_dir, index, cfg, layer, expert, mlp_in[token_i])
            norm = float(torch.linalg.vector_norm(y))
            stats[layer]["mass"][expert] += prob
            stats[layer]["freq"][expert] += 1
            stats[layer]["weighted_out_norm"][expert] += prob * norm
            token_out += y * prob
            norms.append(norm)
        out[token_i] = token_out
        rows.append({
            "token_index": token_i,
            "top_experts": experts,
            "weights": probs,
            "expert_out_norms": norms,
        })

    shared = qwen.source_mlp(local_dir, index, cfg, prefix + ".mlp.shared_expert", mlp_in)
    shared_gate = torch.sigmoid(mlp_in @ qwen.tensor(local_dir, index, prefix + ".mlp.shared_expert_gate.weight").float().T)
    return x + out + shared_gate * shared, rows


def plan_bytes(cfg: dict, keep: int, layers: int) -> int:
    text = cfg["text_config"]
    group = cfg["quantization"]["group_size"]
    qbits = cfg["quantization"]["bits"]
    hidden = text["hidden_size"]
    inter = text["moe_intermediate_size"]
    weight_bytes = 3 * hidden * inter * qbits // 8
    scale_bias_bytes = 3 * inter * (hidden // group) * 2 * 2
    return (weight_bytes + scale_bias_bytes) * keep * layers


def evaluate(routes: list[dict], keep: set[int]) -> tuple[float, float]:
    top1 = 0
    mass = 0.0
    for row in routes:
        top1 += int(row["top_experts"][0] in keep)
        mass += sum(w for e, w in zip(row["top_experts"], row["weights"]) if e in keep)
    return top1 / len(routes), mass / len(routes)


def route_profile(mass: torch.Tensor, freq: torch.Tensor, routes: list[dict]) -> dict:
    total = float(mass.sum())
    probs = mass / max(total, 1e-12)
    sorted_probs = torch.sort(probs, descending=True).values
    hhi = float((probs * probs).sum())
    entropies = []
    top1_weights = []
    top2_gaps = []
    for row in routes:
        weights = row["weights"]
        entropies.append(-sum(w * math.log(max(w, 1e-12)) for w in weights))
        top1_weights.append(weights[0])
        top2_gaps.append(weights[0] - weights[1] if len(weights) > 1 else weights[0])
    return {
        "active_experts": int((freq > 0).sum()),
        "effective_mass_experts": 1.0 / max(hhi, 1e-12),
        "top1_expert_mass_share": float(sorted_probs[0]) if sorted_probs.numel() else 0.0,
        "top8_expert_mass_share": float(sorted_probs[:8].sum()) if sorted_probs.numel() else 0.0,
        "top16_expert_mass_share": float(sorted_probs[:16].sum()) if sorted_probs.numel() else 0.0,
        "top32_expert_mass_share": float(sorted_probs[:32].sum()) if sorted_probs.numel() else 0.0,
        "avg_token_route_entropy": sum(entropies) / max(len(entropies), 1),
        "avg_token_top1_weight": sum(top1_weights) / max(len(top1_weights), 1),
        "avg_token_top2_gap": sum(top2_gaps) / max(len(top2_gaps), 1),
    }


def prompt_cache_coverage(routes: list[dict], keep_sizes: list[int]) -> dict:
    groups: dict[int, list[dict]] = {}
    for row in routes:
        groups.setdefault(int(row.get("prompt_index", 0)), []).append(row)

    out = {}
    for keep in keep_sizes:
        total_routes = 0
        mass_sum = 0.0
        top1_sum = 0.0
        prompt_masses = []
        prompt_top1 = []
        for rows in groups.values():
            scores: dict[int, float] = {}
            for row in rows:
                for expert, weight in zip(row["top_experts"], row["weights"]):
                    scores[expert] = scores.get(expert, 0.0) + weight
            kept = {expert for expert, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:keep]}
            top1, mass = evaluate(rows, kept)
            n = len(rows)
            total_routes += n
            mass_sum += mass * n
            top1_sum += top1 * n
            prompt_masses.append(mass)
            prompt_top1.append(top1)
        out[str(keep)] = {
            "avg_topk_mass_in_keep": mass_sum / max(total_routes, 1),
            "avg_top1_keep_rate": top1_sum / max(total_routes, 1),
            "min_prompt_topk_mass": min(prompt_masses) if prompt_masses else 0.0,
            "min_prompt_top1_keep_rate": min(prompt_top1) if prompt_top1 else 0.0,
            "prompt_count": len(groups),
        }
    return out


def run(local_dir: str, prompts: list[str], keep: int, last_tokens: int, layers: int, topk: int, baseline_plan: str | None) -> dict:
    cfg = qwen.load_json(os.path.join(local_dir, "config.json"))
    text = cfg["text_config"]
    index = qwen.load_json(os.path.join(local_dir, "model.safetensors.index.json"))
    tokenizer = Tokenizer.from_file(os.path.join(local_dir, "tokenizer.json"))
    baseline = qwen.load_json(baseline_plan) if baseline_plan else None

    for layer in range(layers):
        if text["layer_types"][layer] not in ("linear_attention", "full_attention"):
            raise SystemExit(f"unsupported layer type {text['layer_types'][layer]} at layer {layer}")

    stats = {
        layer: {
            "mass": torch.zeros(text["num_experts"], dtype=torch.float64),
            "freq": torch.zeros(text["num_experts"], dtype=torch.int64),
            "weighted_out_norm": torch.zeros(text["num_experts"], dtype=torch.float64),
            "routes": [],
        }
        for layer in range(layers)
    }

    token_count = 0
    for prompt_i, prompt in enumerate(prompts):
        enc = tokenizer.encode(prompt)
        token_ids = enc.ids[-last_tokens:]
        positions = list(range(len(enc.ids) - len(token_ids), len(enc.ids)))
        token_count += len(token_ids)
        x = qwen.embed(local_dir, index, cfg, token_ids)
        for layer in range(layers):
            if text["layer_types"][layer] == "linear_attention":
                x = qwen.linear_mixer(local_dir, index, cfg, layer, x)
            elif text["layer_types"][layer] == "full_attention":
                x = qwen.full_attention_mixer(local_dir, index, cfg, layer, x, positions)
            else:
                raise SystemExit(f"unsupported layer type {text['layer_types'][layer]} at layer {layer}")
            x, routes = source_moe(local_dir, index, cfg, layer, x, topk, stats)
            for row in routes:
                row["prompt_index"] = prompt_i
            stats[layer]["routes"].extend(routes)

    out = {
        "model": "unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit",
        "kind": "true_prefix_route_mass",
        "warning": "Partial plan: only implemented linear-attention prefix layers; no full-attention layers.",
        "keep_per_layer": keep,
        "router_topk": topk,
        "layers_run": layers,
        "prompt_count": len(prompts),
        "token_count": token_count,
        "estimated_routed_bytes": plan_bytes(cfg, keep, layers),
        "layers": {},
        "coverage": {"true_prefix": {}, "baseline": {}},
    }

    total_top1 = 0.0
    total_mass = 0.0
    base_top1 = 0.0
    base_mass = 0.0
    for layer in range(layers):
        s = stats[layer]
        kept = sorted(int(i) for i in torch.topk(s["mass"], keep).indices.tolist())
        top1, mass = evaluate(s["routes"], set(kept))
        total_top1 += top1
        total_mass += mass

        top_scored = []
        for i in torch.topk(s["mass"], min(8, keep)).indices.tolist():
            expert = int(i)
            m = float(s["mass"][expert])
            top_scored.append({
                "expert": expert,
                "mass_score": m,
                "freq": int(s["freq"][expert]),
                "avg_weighted_out_norm": float(s["weighted_out_norm"][expert] / max(m, 1e-12)),
            })
        doc = {
            "keep": kept,
            "top1_keep_rate": top1,
            "avg_topk_mass_in_keep": mass,
            "route_profile": route_profile(s["mass"], s["freq"], s["routes"]),
            "prompt_cache_coverage": prompt_cache_coverage(s["routes"], [8, 16, 32, 64, 96, 128]),
            "top_scored": top_scored,
            "route_sample": s["routes"][:4],
        }
        if baseline and str(layer) in baseline["layers"]:
            b_keep = set(baseline["layers"][str(layer)]["keep"])
            b_top1, b_mass = evaluate(s["routes"], b_keep)
            base_top1 += b_top1
            base_mass += b_mass
            doc["baseline_top1_keep_rate"] = b_top1
            doc["baseline_avg_topk_mass_in_keep"] = b_mass
        out["layers"][str(layer)] = doc

    out["coverage"]["true_prefix"] = {
        "top1_keep_rate": total_top1 / layers,
        "avg_topk_mass_in_keep": total_mass / layers,
    }
    if baseline:
        out["coverage"]["baseline"] = {
            "plan": baseline_plan,
            "top1_keep_rate": base_top1 / layers,
            "avg_topk_mass_in_keep": base_mass / layers,
        }
    return out


def self_test() -> None:
    routes = [
        {"top_experts": [1, 2], "weights": [0.7, 0.3]},
        {"top_experts": [3, 1], "weights": [0.6, 0.4]},
    ]
    top1, mass = evaluate(routes, {1, 2})
    assert abs(top1 - 0.5) < 1e-9
    assert abs(mass - 0.7) < 1e-9
    profile = route_profile(
        torch.tensor([0.0, 1.1, 0.3, 0.6], dtype=torch.float64),
        torch.tensor([0, 2, 1, 1], dtype=torch.int64),
        routes,
    )
    assert profile["active_experts"] == 3
    assert abs(profile["top1_expert_mass_share"] - 0.55) < 1e-9
    assert abs(profile["avg_token_top1_weight"] - 0.65) < 1e-9
    for row, prompt in zip(routes, [0, 1]):
        row["prompt_index"] = prompt
    caches = prompt_cache_coverage(routes, [1, 2])
    assert abs(caches["1"]["avg_topk_mass_in_keep"] - 0.65) < 1e-9
    assert abs(caches["2"]["avg_topk_mass_in_keep"] - 1.0) < 1e-9
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir")
    p.add_argument("--prompt")
    p.add_argument("--prompts")
    p.add_argument("--keep", type=int, default=32)
    p.add_argument("--last-tokens", type=int, default=4)
    p.add_argument("--layers", type=int, default=3)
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
        raise SystemExit("true-prefix compression plan is frozen: " + json.dumps(gate, sort_keys=True))

    plan = run(
        args.local_dir,
        read_prompts(args.prompts, args.prompt),
        args.keep,
        args.last_tokens,
        args.layers,
        args.topk,
        args.baseline_plan,
    )
    text = json.dumps(plan, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
