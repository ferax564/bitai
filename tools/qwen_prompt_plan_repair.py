#!/usr/bin/env python3
"""Repair a prompt-local routed plan using routes observed from a sparse pack."""

from __future__ import annotations

import argparse
import json
import os
import sys

from tokenizers import Tokenizer
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
import qwen_sparse_prefix_trace as qwen  # noqa: E402
import qwen_true_prefix_route_plan as true_route  # noqa: E402
from qwen_current_status import compression_gate  # noqa: E402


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


def run(local_dir: str, pack_dir: str, base_plan_path: str, prompt: str, last_tokens: int, layers: int, topk: int) -> dict:
    cfg = qwen.load_json(os.path.join(local_dir, "config.json"))
    text = cfg["text_config"]
    index = qwen.load_json(os.path.join(local_dir, "model.safetensors.index.json"))
    manifest = qwen.load_json(os.path.join(pack_dir, "routed-pack-manifest.json"))
    base = qwen.load_json(base_plan_path)
    tokenizer = Tokenizer.from_file(os.path.join(local_dir, "tokenizer.json"))
    enc = tokenizer.encode(prompt)
    token_ids = enc.ids[-last_tokens:]
    positions = list(range(len(enc.ids) - len(token_ids), len(enc.ids)))
    x = qwen.embed(local_dir, index, cfg, token_ids)

    layer_docs = {}
    added_total = 0
    for layer in range(layers):
        if text["layer_types"][layer] == "linear_attention":
            x = qwen.linear_mixer(local_dir, index, cfg, layer, x)
        elif text["layer_types"][layer] == "full_attention":
            x = qwen.full_attention_mixer(local_dir, index, cfg, layer, x, positions)
        else:
            raise SystemExit(f"unsupported layer type {text['layer_types'][layer]} at layer {layer}")
        x, routes, _stats = qwen.sparse_moe(local_dir, index, cfg, pack_dir, manifest, layer, x, topk)
        observed = {expert for row in routes for expert in row["top_experts"]}
        base_keep = set(base["layers"][str(layer)]["keep"])
        repaired = sorted(base_keep | observed)
        added = sorted(observed - base_keep)
        added_total += len(added)
        top1, mass = true_route.evaluate(routes, set(repaired))
        layer_docs[str(layer)] = {
            "keep": repaired,
            "base_keep_count": len(base_keep),
            "observed_unique_experts": len(observed),
            "added_experts": added,
            "added_count": len(added),
            "top1_keep_rate": top1,
            "avg_topk_mass_in_keep": mass,
            "route_sample": routes[:2],
        }

    total = sum(len(v["keep"]) for v in layer_docs.values())
    return {
        "model": base.get("model"),
        "kind": "prompt_repaired_route_plan",
        "warning": "Prompt-specific repaired routed expert union. Only valid for this prompt/context.",
        "base_plan": os.path.abspath(base_plan_path),
        "source_pack": pack_dir,
        "prompt": prompt,
        "keep_per_layer": "repaired_prompt_union",
        "router_topk": topk,
        "layers_run": layers,
        "prompt_count": 1,
        "token_count": len(token_ids),
        "total_kept_experts": total,
        "added_experts_total": added_total,
        "max_keep_per_layer": max(len(v["keep"]) for v in layer_docs.values()),
        "estimated_routed_bytes": total * true_route.plan_bytes(cfg, 1, 1),
        "layers": layer_docs,
    }


def self_test() -> None:
    assert build_prompt("", "x", "", False) == "x"
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir")
    p.add_argument("--pack")
    p.add_argument("--base-plan")
    p.add_argument("--prompt", default="")
    p.add_argument("--chat-user", default="")
    p.add_argument("--no-thinking", action="store_true")
    p.add_argument("--last-tokens", type=int, default=64)
    p.add_argument("--layers", type=int, default=40)
    p.add_argument("--router-topk", type=int, default=8)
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
    for attr in ("local_dir", "pack", "base_plan"):
        if not getattr(args, attr):
            p.error(f"--{attr.replace('_', '-')} is required unless --self-test is used")
    gate = compression_gate(args.golden_dir, args.source_vs_golden, args.official_cache_parity, args.golden_sanity, args.local_dir)
    if not args.allow_untrusted_compression and not gate["compression_allowed"]:
        raise SystemExit("prompt repair compression plan is frozen: " + json.dumps(gate, sort_keys=True))
    prompt = build_prompt(args.local_dir, args.prompt, args.chat_user, args.no_thinking)
    if not prompt:
        p.error("--prompt or --chat-user is required unless --self-test is used")
    doc = run(args.local_dir, args.pack, args.base_plan, prompt, args.last_tokens, args.layers, args.router_topk)
    text = json.dumps(doc, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
