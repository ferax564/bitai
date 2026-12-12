#!/usr/bin/env python3
"""Compare full-prefix sparse execution with token-by-token cached sparse decode."""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(__file__))
import qwen_decode_cache_parity as source_decode  # noqa: E402
import qwen_memory_guard as memguard  # noqa: E402
import qwen_mixer_cache_parity as mixer  # noqa: E402
import qwen_sparse_prefix_trace as qwen  # noqa: E402
from qwen_current_status import compression_gate  # noqa: E402


def sparse_moe(
    local_dir: str,
    index: dict,
    cfg: dict,
    pack: str,
    manifest: dict,
    layer: int,
    x: torch.Tensor,
    topk: int,
    load_missing: bool,
    direct_q4: bool,
    cache_packed_q4: bool,
    drop_last_token_expert: int = -1,
    drop_last_token_experts: set[int] | None = None,
    extension_pack_dir: str = "",
    extension_manifest: dict | None = None,
):
    return qwen.sparse_moe(
        local_dir,
        index,
        cfg,
        pack,
        manifest,
        layer,
        x,
        topk,
        load_missing=load_missing,
        direct_q4_experts=direct_q4,
        cache_packed_q4=cache_packed_q4,
        drop_last_token_expert=drop_last_token_expert,
        drop_last_token_experts=drop_last_token_experts,
        extension_pack_dir=extension_pack_dir,
        extension_manifest=extension_manifest,
    )


def full_sparse(local_dir: str, index: dict, cfg: dict, pack: str, manifest: dict, token_ids: list[int], positions: list[int], layers: int, topk: int, load_missing: bool, direct_q4: bool, cache_packed_q4: bool):
    x = qwen.embed(local_dir, index, cfg, token_ids)
    routes = []
    for layer in range(layers):
        typ = cfg["text_config"]["layer_types"][layer]
        if typ == "linear_attention":
            x = qwen.linear_mixer(local_dir, index, cfg, layer, x)
        elif typ == "full_attention":
            x = qwen.full_attention_mixer(local_dir, index, cfg, layer, x, positions)
        else:
            raise ValueError(f"unsupported layer type {typ}")
        x, layer_routes, _stats = sparse_moe(local_dir, index, cfg, pack, manifest, layer, x, topk, load_missing, direct_q4, cache_packed_q4)
        routes.append(layer_routes)
    return x, routes


def cached_sparse(local_dir: str, index: dict, cfg: dict, pack: str, manifest: dict, token_ids: list[int], positions: list[int], layers: int, topk: int, load_missing: bool, direct_q4: bool, cache_packed_q4: bool):
    states = [None] * layers
    embeds = qwen.embed(local_dir, index, cfg, token_ids)
    rows = []
    routes = [[] for _ in range(layers)]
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
            x, layer_routes, _stats = sparse_moe(local_dir, index, cfg, pack, manifest, layer, x, topk, load_missing, direct_q4, cache_packed_q4)
            row = dict(layer_routes[0])
            row["token_index"] = token_i
            routes[layer].append(row)
        rows.append(x[0])
    return torch.stack(rows, dim=0), routes


def run(local_dir: str, pack: str, prompt: str, last_tokens: int, layers: int, topk: int, rmsnorm_mode: str, tolerance: float, load_missing: bool, direct_q4: bool, cache_packed_q4: bool) -> dict:
    qwen.patch_rms_norm(rmsnorm_mode)
    cfg = qwen.load_json(os.path.join(local_dir, "config.json"))
    index = qwen.load_json(os.path.join(local_dir, "model.safetensors.index.json"))
    manifest = qwen.load_json(os.path.join(pack, "routed-pack-manifest.json"))
    enc = Tokenizer.from_file(os.path.join(local_dir, "tokenizer.json")).encode(prompt)
    token_ids = enc.ids[-last_tokens:]
    positions = list(range(len(enc.ids) - len(token_ids), len(enc.ids)))
    full, full_routes = full_sparse(local_dir, index, cfg, pack, manifest, token_ids, positions, layers, topk, load_missing, direct_q4, cache_packed_q4)
    cached, cached_routes = cached_sparse(local_dir, index, cfg, pack, manifest, token_ids, positions, layers, topk, load_missing, direct_q4, cache_packed_q4)
    delta = (full - cached).abs()
    rel = mixer.rel_l2(full, cached)
    routes = source_decode.route_metrics(full_routes, cached_routes)
    return {
        "kind": "qwen_sparse_decode_cache_parity",
        "pack": pack,
        "prompt": prompt,
        "last_tokens": last_tokens,
        "layers": layers,
        "router_topk": topk,
        "rmsnorm_mode": rmsnorm_mode,
        "load_missing_experts": load_missing,
        "direct_q4_experts": direct_q4,
        "cache_packed_q4": cache_packed_q4,
        "tolerance": tolerance,
        "final_hidden_rel_l2": rel,
        "final_hidden_max_abs": float(delta.max()),
        "route_metrics": routes,
        "q4_cache": qwen.q4_cache_stats(),
        "max_rss_bytes": source_decode.max_rss_bytes(),
        "pass": rel <= tolerance and routes["exact_match_rate"] == 1.0,
    }


def self_test() -> None:
    routes = source_decode.route_metrics(
        [[{"top_experts": [1, 2]}]],
        [[{"top_experts": [1, 3]}]],
    )
    assert routes["min_overlap"] == 0.5
    assert routes["top1_match_rate"] == 1.0
    class Args:
        load_missing_experts = True
    assert not is_compression_candidate(Args)
    Args.load_missing_experts = False
    assert is_compression_candidate(Args)
    print("self-test passed")


def is_compression_candidate(args) -> bool:
    return not args.load_missing_experts


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir")
    p.add_argument("--pack", default="generated_packs/qwen3.6-k192-rolling-routed")
    p.add_argument("--prompt", default="The capital of France is")
    p.add_argument("--last-tokens", type=int, default=8)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--router-topk", type=int, default=8)
    p.add_argument("--rmsnorm-mode", choices=("hf-offset", "plain"), default="plain")
    p.add_argument("--tolerance", type=float, default=1e-4)
    p.add_argument("--q4-cache-mb", type=int, default=1024)
    p.add_argument("--max-resident-cache-gb", type=float, default=8.0)
    p.add_argument("--max-rss-gb", type=float, default=8.0)
    p.add_argument("--load-missing-experts", action="store_true")
    p.add_argument("--direct-q4-experts", action="store_true")
    p.add_argument("--native-q4-experts", action="store_true")
    p.add_argument("--q4-cache-packed-experts", action="store_true")
    p.add_argument("--allow-untrusted-compression", action="store_true")
    p.add_argument("--golden-dir", default="golden/qwen3.6-official")
    p.add_argument("--source-vs-golden", default="docs/plans/qwen3.6-source-vs-golden.json")
    p.add_argument("--official-cache-parity", default="docs/plans/qwen3.6-official-cache-parity.json")
    p.add_argument("--golden-sanity", default="docs/plans/qwen3.6-golden-sanity.json")
    p.add_argument("--out")
    p.add_argument("--enforce", action="store_true")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not args.local_dir:
        p.error("--local-dir is required unless --self-test is used")
    gate = compression_gate(args.golden_dir, args.source_vs_golden, args.official_cache_parity, args.golden_sanity, args.local_dir)
    if is_compression_candidate(args) and not args.allow_untrusted_compression and not gate["compression_allowed"]:
        raise SystemExit("compression-like sparse decode cache parity is frozen: " + json.dumps(gate, sort_keys=True))
    memguard.enforce_cache_budget(args.max_resident_cache_gb, args.q4_cache_mb)
    qwen.configure_q4_cache(args.q4_cache_mb)
    qwen.configure_native_q4(args.native_q4_experts)
    doc = run(
        args.local_dir,
        args.pack,
        args.prompt,
        args.last_tokens,
        args.layers,
        args.router_topk,
        args.rmsnorm_mode,
        args.tolerance,
        args.load_missing_experts,
        args.direct_q4_experts,
        args.q4_cache_packed_experts,
    )
    doc["compression_gate"] = gate
    doc["compression_candidate"] = is_compression_candidate(args)
    doc["allow_untrusted_compression"] = args.allow_untrusted_compression
    doc["native_q4_experts"] = args.native_q4_experts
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
