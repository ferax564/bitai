#!/usr/bin/env python3
"""Build a K-expert plan from the sparse prefix runner's own routes."""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(__file__))
import qwen_sparse_prefix_trace as qwen  # noqa: E402
import qwen_true_prefix_route_plan as true_plan  # noqa: E402
from qwen_current_status import compression_gate  # noqa: E402


def run(local_dir: str, pack_dir: str, prompts: list[str], keep: int, last_tokens: int, layers: int, topk: int, baseline_plan: str | None) -> dict:
    cfg = qwen.load_json(os.path.join(local_dir, "config.json"))
    text = cfg["text_config"]
    index = qwen.load_json(os.path.join(local_dir, "model.safetensors.index.json"))
    manifest = qwen.load_json(os.path.join(pack_dir, "routed-pack-manifest.json"))
    tokenizer = Tokenizer.from_file(os.path.join(local_dir, "tokenizer.json"))
    baseline = qwen.load_json(baseline_plan) if baseline_plan else None

    stats = {
        layer: {
            "mass": torch.zeros(text["num_experts"], dtype=torch.float64),
            "freq": torch.zeros(text["num_experts"], dtype=torch.int64),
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
            x, routes, _stats = qwen.sparse_moe(local_dir, index, cfg, pack_dir, manifest, layer, x, topk)
            for row in routes:
                row["prompt_index"] = prompt_i
                stats[layer]["routes"].append(row)
                for expert, weight in zip(row["top_experts"], row["weights"]):
                    stats[layer]["mass"][expert] += weight
                    stats[layer]["freq"][expert] += 1

    out = {
        "model": "unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit",
        "kind": "sparse_prefix_route_mass",
        "warning": "Partial sparse-runner plan: only linear-attention prefix layers; routes come from a sparse approximation.",
        "source_pack": pack_dir,
        "keep_per_layer": keep,
        "router_topk": topk,
        "layers_run": layers,
        "prompt_count": len(prompts),
        "token_count": token_count,
        "estimated_routed_bytes": true_plan.plan_bytes(cfg, keep, layers),
        "layers": {},
        "coverage": {"sparse_prefix": {}, "baseline": {}},
    }

    total_top1 = 0.0
    total_mass = 0.0
    base_top1 = 0.0
    base_mass = 0.0
    for layer in range(layers):
        s = stats[layer]
        kept = sorted(int(i) for i in torch.topk(s["mass"], keep).indices.tolist())
        top1, mass = true_plan.evaluate(s["routes"], set(kept))
        total_top1 += top1
        total_mass += mass

        doc = {
            "keep": kept,
            "top1_keep_rate": top1,
            "avg_topk_mass_in_keep": mass,
            "source_pack_top1_keep_rate": sum(int(r["top1_in_keep"]) for r in s["routes"]) / len(s["routes"]),
            "source_pack_avg_topk_mass_in_keep": sum(r["kept_weight_mass"] for r in s["routes"]) / len(s["routes"]),
            "source_pack_zero_kept_routes": sum(1 for r in s["routes"] if not r["kept_experts"]),
            "top_scored": [
                {"expert": int(i), "mass_score": float(s["mass"][i]), "freq": int(s["freq"][i])}
                for i in torch.topk(s["mass"], min(8, keep)).indices.tolist()
            ],
            "route_sample": s["routes"][:4],
        }
        if baseline and str(layer) in baseline["layers"]:
            b_top1, b_mass = true_plan.evaluate(s["routes"], set(baseline["layers"][str(layer)]["keep"]))
            base_top1 += b_top1
            base_mass += b_mass
            doc["baseline_top1_keep_rate"] = b_top1
            doc["baseline_avg_topk_mass_in_keep"] = b_mass
        out["layers"][str(layer)] = doc

    out["coverage"]["sparse_prefix"] = {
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
    routes = [{"top_experts": [2, 3], "weights": [0.4, 0.6]}]
    top1, mass = true_plan.evaluate(routes, {3})
    assert top1 == 0.0
    assert abs(mass - 0.6) < 1e-9
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir")
    p.add_argument("--pack", default="generated_packs/qwen3.6-k64-true-prefix-routed")
    p.add_argument("--prompt")
    p.add_argument("--prompts")
    p.add_argument("--keep", type=int, default=96)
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
        raise SystemExit("sparse-prefix compression plan is frozen: " + json.dumps(gate, sort_keys=True))
    plan = run(
        args.local_dir,
        args.pack,
        true_plan.read_prompts(args.prompts, args.prompt),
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
