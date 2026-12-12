#!/usr/bin/env python3
"""Compare full-prefix local source execution with token-by-token cached decode."""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys

import torch
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(__file__))
import qwen_memory_guard as memguard  # noqa: E402
import qwen_mixer_cache_parity as mixer  # noqa: E402
import qwen_sparse_prefix_trace as qwen  # noqa: E402
import qwen_true_prefix_route_plan as true_route  # noqa: E402


def max_rss_bytes() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def stats(cfg: dict, layers: int) -> dict:
    return {
        layer: {
            "mass": torch.zeros(cfg["text_config"]["num_experts"], dtype=torch.float64),
            "freq": torch.zeros(cfg["text_config"]["num_experts"], dtype=torch.int64),
            "weighted_out_norm": torch.zeros(cfg["text_config"]["num_experts"], dtype=torch.float64),
            "routes": [],
        }
        for layer in range(layers)
    }


def full_source(local_dir: str, index: dict, cfg: dict, token_ids: list[int], positions: list[int], layers: int, topk: int):
    x = qwen.embed(local_dir, index, cfg, token_ids)
    all_routes = []
    s = stats(cfg, layers)
    for layer in range(layers):
        typ = cfg["text_config"]["layer_types"][layer]
        if typ == "linear_attention":
            x = qwen.linear_mixer(local_dir, index, cfg, layer, x)
        elif typ == "full_attention":
            x = qwen.full_attention_mixer(local_dir, index, cfg, layer, x, positions)
        else:
            raise ValueError(f"unsupported layer type {typ}")
        x, routes = true_route.source_moe(local_dir, index, cfg, layer, x, topk, s)
        all_routes.append(routes)
    return x, all_routes


def cached_source(local_dir: str, index: dict, cfg: dict, token_ids: list[int], positions: list[int], layers: int, topk: int):
    states = [None] * layers
    embeds = qwen.embed(local_dir, index, cfg, token_ids)
    rows = []
    all_routes = [[] for _ in range(layers)]
    s = stats(cfg, layers)
    for token_i, position in enumerate(positions):
        x = embeds[token_i : token_i + 1]
        for layer in range(layers):
            typ = cfg["text_config"]["layer_types"][layer]
            if typ == "linear_attention":
                x, states[layer] = mixer.linear_step(local_dir, index, cfg, layer, x, states[layer])
            elif typ == "full_attention":
                x, states[layer] = mixer.attention_step(local_dir, index, cfg, layer, x, position, states[layer])
            else:
                raise ValueError(f"unsupported layer type {typ}")
            x, routes = true_route.source_moe(local_dir, index, cfg, layer, x, topk, s)
            row = dict(routes[0])
            row["token_index"] = token_i
            all_routes[layer].append(row)
        rows.append(x[0])
    return torch.stack(rows, dim=0), all_routes


def route_metrics(full_routes: list[list[dict]], cached_routes: list[list[dict]]) -> dict:
    overlaps = []
    exact = []
    top1 = []
    worst = None
    for layer, (full_layer, cached_layer) in enumerate(zip(full_routes, cached_routes)):
        for token_i, (a, b) in enumerate(zip(full_layer, cached_layer)):
            a_ids = [int(x) for x in a["top_experts"]]
            b_ids = [int(x) for x in b["top_experts"]]
            denom = max(1, min(len(a_ids), len(b_ids)))
            overlap = len(set(a_ids) & set(b_ids)) / denom
            overlaps.append(overlap)
            exact.append(a_ids == b_ids[: len(a_ids)])
            top1.append(a_ids[0] == b_ids[0])
            if worst is None or overlap < worst["overlap"]:
                worst = {"layer": layer, "token_index": token_i, "overlap": overlap, "full": a_ids, "cached": b_ids}
    return {
        "mean_overlap": sum(overlaps) / len(overlaps),
        "min_overlap": min(overlaps),
        "exact_match_rate": sum(exact) / len(exact),
        "top1_match_rate": sum(top1) / len(top1),
        "route_count": len(overlaps),
        "worst": worst,
    }


def run(local_dir: str, prompt: str, last_tokens: int, layers: int, topk: int, rmsnorm_mode: str, tolerance: float) -> dict:
    qwen.patch_rms_norm(rmsnorm_mode)
    cfg = qwen.load_json(os.path.join(local_dir, "config.json"))
    index = qwen.load_json(os.path.join(local_dir, "model.safetensors.index.json"))
    enc = Tokenizer.from_file(os.path.join(local_dir, "tokenizer.json")).encode(prompt)
    token_ids = enc.ids[-last_tokens:]
    positions = list(range(len(enc.ids) - len(token_ids), len(enc.ids)))
    full, full_routes = full_source(local_dir, index, cfg, token_ids, positions, layers, topk)
    cached, cached_routes = cached_source(local_dir, index, cfg, token_ids, positions, layers, topk)
    delta = (full - cached).abs()
    rel = mixer.rel_l2(full, cached)
    routes = route_metrics(full_routes, cached_routes)
    return {
        "kind": "qwen_decode_cache_parity",
        "prompt": prompt,
        "last_tokens": last_tokens,
        "layers": layers,
        "router_topk": topk,
        "rmsnorm_mode": rmsnorm_mode,
        "tolerance": tolerance,
        "final_hidden_rel_l2": rel,
        "final_hidden_max_abs": float(delta.max()),
        "route_metrics": routes,
        "max_rss_bytes": max_rss_bytes(),
        "pass": rel <= tolerance and routes["exact_match_rate"] == 1.0,
    }


def self_test() -> None:
    routes = route_metrics(
        [[{"top_experts": [1, 2, 3]}]],
        [[{"top_experts": [1, 4, 3]}]],
    )
    assert routes["min_overlap"] == 2 / 3
    assert routes["top1_match_rate"] == 1.0
    assert max_rss_bytes() > 0
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir")
    p.add_argument("--prompt", default="The capital of France is")
    p.add_argument("--last-tokens", type=int, default=8)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--router-topk", type=int, default=8)
    p.add_argument("--rmsnorm-mode", choices=("hf-offset", "plain"), default="plain")
    p.add_argument("--tolerance", type=float, default=1e-4)
    p.add_argument("--max-rss-gb", type=float, default=8.0)
    p.add_argument("--out")
    p.add_argument("--enforce", action="store_true")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not args.local_dir:
        p.error("--local-dir is required unless --self-test is used")
    doc = run(args.local_dir, args.prompt, args.last_tokens, args.layers, args.router_topk, args.rmsnorm_mode, args.tolerance)
    memguard.annotate_rss(doc, args.max_rss_gb)
    doc["pass"] = doc["pass"] and doc["max_rss_within_limit"]
    text = json.dumps(doc, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 1 if args.enforce and not doc["pass"] else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
