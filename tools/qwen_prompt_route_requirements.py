#!/usr/bin/env python3
"""Report prompt-local Qwen3.6 routed-expert cache requirements."""

from __future__ import annotations

import argparse
import json
import os
import sys

from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
import qwen_layer3_logits_probe as probe  # noqa: E402
import qwen_true_prefix_route_plan as route_plan  # noqa: E402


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


def run(args) -> dict:
    prompt = build_prompt(args.local_dir, args.prompt, args.chat_user, args.no_thinking)
    cfg, _index, tokens, _hidden, layers, _traces, _norms = probe.source_hidden(
        args.local_dir,
        prompt,
        args.last_tokens,
        args.layers,
        args.router_topk,
    )
    bytes_per_expert = route_plan.plan_bytes(cfg, 1, 1)
    exact_experts = sum(row["prompt_unique_experts"] for row in layers)
    worst = max(layers, key=lambda row: row["prompt_unique_experts"])
    fixed_kmax_gib = route_plan.plan_bytes(cfg, worst["prompt_unique_experts"], args.layers) / (1024**3)
    return {
        "kind": "qwen_prompt_route_requirements",
        "prompt": prompt,
        "context_tokens": len(tokens["ids"]),
        "layers": args.layers,
        "router_topk": args.router_topk,
        "bytes_per_routed_expert": bytes_per_expert,
        "exact_prompt_cache_experts": exact_experts,
        "exact_prompt_cache_gib": exact_experts * bytes_per_expert / (1024**3),
        "fixed_k64_gib": route_plan.plan_bytes(cfg, 64, args.layers) / (1024**3),
        "fixed_k128_gib": route_plan.plan_bytes(cfg, 128, args.layers) / (1024**3),
        "fixed_kmax_gib": fixed_kmax_gib,
        "max_unique_experts_per_layer": worst["prompt_unique_experts"],
        "max_unique_layer": worst["layer"],
        "mean_unique_experts_per_layer": sum(row["prompt_unique_experts"] for row in layers) / len(layers),
        "layers_summary": [
            {
                "layer": row["layer"],
                "unique_experts": row["prompt_unique_experts"],
                "top1_unique_experts": row["prompt_top1_unique_experts"],
                "effective_mass_experts": row["prompt_effective_mass_experts"],
            }
            for row in layers
        ],
    }


def self_test() -> None:
    assert build_prompt("", "x", "", False) == "x"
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
    p.add_argument("--out")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not args.local_dir:
        p.error("--local-dir is required unless --self-test is used")
    if not args.prompt and not args.chat_user:
        p.error("--prompt or --chat-user is required unless --self-test is used")
    doc = run(args)
    text = json.dumps(doc, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
