#!/usr/bin/env python3
"""Build an exact prompt-local routed-expert plan for Qwen3.6."""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
from tokenizers import Tokenizer
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
import qwen_sparse_prefix_trace as qwen  # noqa: E402
import qwen_true_prefix_route_plan as true_route  # noqa: E402


def build_prompt(local_dir: str, prompt: str, chat_user: str, no_thinking: bool) -> str:
    if not chat_user:
        return prompt
    tok = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=True)
    return tok.apply_chat_template(
        [{"role": "user", "content": chat_user}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=not no_thinking,
    )


def run(local_dir: str, prompt: str, last_tokens: int, layers: int, topk: int, include_routes: bool = False, rmsnorm_mode: str = "hf-offset") -> dict:
    qwen.patch_rms_norm(rmsnorm_mode)
    cfg = qwen.load_json(os.path.join(local_dir, "config.json"))
    text = cfg["text_config"]
    index = qwen.load_json(os.path.join(local_dir, "model.safetensors.index.json"))
    tokenizer = Tokenizer.from_file(os.path.join(local_dir, "tokenizer.json"))
    enc = tokenizer.encode(prompt)
    token_ids = enc.ids[-last_tokens:]
    positions = list(range(len(enc.ids) - len(token_ids), len(enc.ids)))
    x = qwen.embed(local_dir, index, cfg, token_ids)

    layer_docs = {}
    total_experts = 0
    max_keep = 0
    for layer in range(layers):
        if text["layer_types"][layer] == "linear_attention":
            x = qwen.linear_mixer(local_dir, index, cfg, layer, x)
        elif text["layer_types"][layer] == "full_attention":
            x = qwen.full_attention_mixer(local_dir, index, cfg, layer, x, positions)
        else:
            raise SystemExit(f"unsupported layer type {text['layer_types'][layer]} at layer {layer}")
        stats = {
            layer: {
                "mass": torch.zeros(text["num_experts"], dtype=torch.float64),
                "freq": torch.zeros(text["num_experts"], dtype=torch.int64),
                "weighted_out_norm": torch.zeros(text["num_experts"], dtype=torch.float64),
                "routes": [],
            }
        }
        x, routes = true_route.source_moe(local_dir, index, cfg, layer, x, topk, stats)
        keep = sorted({expert for row in routes for expert in row["top_experts"]})
        top1, mass = true_route.evaluate(routes, set(keep))
        total_experts += len(keep)
        max_keep = max(max_keep, len(keep))
        layer_docs[str(layer)] = {
            "keep": keep,
            "top1_keep_rate": top1,
            "avg_topk_mass_in_keep": mass,
            "unique_experts": len(keep),
            "route_sample": routes[:2],
        }
        if include_routes:
            layer_docs[str(layer)]["routes"] = routes

    return {
        "model": "unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit",
        "kind": "prompt_exact_route_plan",
        "warning": "Prompt-specific exact routed expert union. Only valid for this prompt/context.",
        "prompt": prompt,
        "keep_per_layer": "exact_prompt_union",
        "router_topk": topk,
        "rmsnorm_mode": rmsnorm_mode,
        "layers_run": layers,
        "prompt_count": 1,
        "token_count": len(token_ids),
        "include_routes": include_routes,
        "total_kept_experts": total_experts,
        "max_keep_per_layer": max_keep,
        "estimated_routed_bytes": total_experts * true_route.plan_bytes(cfg, 1, 1),
        "layers": layer_docs,
    }


def self_test() -> None:
    assert build_prompt("", "x", "", False) == "x"
    doc = {"routes": [{"top_experts": [1], "weights": [1.0]}]}
    assert doc["routes"][0]["top_experts"] == [1]
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir")
    p.add_argument("--prompt", default="")
    p.add_argument("--chat-user", default="")
    p.add_argument("--no-thinking", action="store_true")
    p.add_argument("--last-tokens", type=int, default=64)
    p.add_argument("--layers", type=int, default=40)
    p.add_argument("--router-topk", type=int, default=8)
    p.add_argument("--rmsnorm-mode", choices=("hf-offset", "plain"), default="hf-offset")
    p.add_argument("--include-routes", action="store_true")
    p.add_argument("--out")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not args.local_dir:
        p.error("--local-dir is required unless --self-test is used")
    prompt = build_prompt(args.local_dir, args.prompt, args.chat_user, args.no_thinking)
    if not prompt:
        p.error("--prompt or --chat-user is required unless --self-test is used")
    doc = run(args.local_dir, prompt, args.last_tokens, args.layers, args.router_topk, args.include_routes, args.rmsnorm_mode)
    text = json.dumps(doc, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
