#!/usr/bin/env python3
"""Compare Qwen3.6 sparse candidates against source-top8 logits."""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import sys

sys.path.insert(0, os.path.dirname(__file__))
import qwen_layer3_logits_probe as probe  # noqa: E402
import qwen_memory_guard as memguard  # noqa: E402
from qwen_rmsnorm_mode_probe import patch_rms_norm  # noqa: E402
from qwen_compare_source_to_golden import js_divergence, top_overlap  # noqa: E402
from qwen_current_status import compression_gate  # noqa: E402


DEFAULT_CASES = [
    ("The capital of France is", " Paris"),
    ("The quick brown fox", " jumps"),
    ("2 + 2 = ", "4"),
]


def max_rss_bytes() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def parse_case(text: str) -> tuple[str, str]:
    for sep in ("\t", "=>"):
        if sep in text:
            prompt, target = text.split(sep, 1)
            return prompt, target
    raise ValueError("case must be PROMPT<TAB>TARGET or PROMPT=>TARGET")


def target_row(result: dict) -> dict:
    return result["scored_texts"][0]["tokens"][0]


def summarize(result: dict) -> dict:
    row = target_row(result)
    top = result["top_logits"][0]
    summary = {
        "top_token_id": top["token_id"],
        "top_text": top["text"],
        "top_score": top["score"],
        "target_token_id": row["token_id"],
        "target_text": row["text"],
        "target_rank": row["rank"],
        "target_score": row["score"],
    }
    if result["layer_route_summary"]:
        last = result["layer_route_summary"][-1]
        summary["last_layer_retained_mass"] = last.get("avg_kept_weight_mass")
        summary["last_layer_top1_keep_rate"] = last.get("top1_keep_rate")
    if "final_hidden_norm" in result:
        summary["final_hidden_norm"] = result["final_hidden_norm"]
    return summary


def cache_summary(result: dict) -> dict:
    counts = [
        row["kept_expert_count"]
        for row in result["layer_route_summary"]
        if "kept_expert_count" in row
    ]
    layers = result["layer_route_summary"]
    return {
        "total_kept_experts": sum(counts),
        "max_kept_experts_per_layer": max(counts) if counts else 0,
        "mean_kept_experts_per_layer": sum(counts) / len(counts) if counts else 0.0,
        "fallback_expert_uses": sum(row.get("fallback_expert_count", 0) for row in layers),
        "fallback_unique_layer_experts": sum(row.get("fallback_unique_expert_count", 0) for row in layers),
        "fallback_cache_bytes": sum(row.get("fallback_cache_bytes", 0) for row in layers),
        "fallback_source_quant_bytes": sum(row.get("fallback_source_quant_bytes", 0) for row in layers),
        "max_layer_fallback_cache_bytes": max((row.get("fallback_cache_bytes", 0) for row in layers), default=0),
        "packed_q4_cache_bytes": sum(row.get("packed_q4_cache_bytes", 0) for row in layers),
        "packed_q4_cache_entries": sum(row.get("packed_q4_cache_entries", 0) for row in layers),
        "packed_q4_cache_hits": sum(row.get("packed_q4_cache_hits", 0) for row in layers),
        "packed_q4_cache_misses": sum(row.get("packed_q4_cache_misses", 0) for row in layers),
        "max_layer_packed_q4_cache_bytes": max((row.get("packed_q4_cache_bytes", 0) for row in layers), default=0),
        "missing_expert_count": sum(row.get("missing_expert_count", 0) for row in layers),
    }


def rel_l2(a: list[float], b: list[float]) -> float:
    denom = math.sqrt(sum(x * x for x in a)) or 1.0
    return math.sqrt(sum((x - y) * (x - y) for x, y in zip(a, b))) / denom


def route_metrics(source: dict, sparse: dict) -> dict | None:
    overlaps = []
    top1 = []
    exact = []
    worst = None
    sparse_by_layer = {int(row["layer"]): row for row in sparse.get("layer_route_summary", [])}
    for src in source.get("layer_route_summary", []):
        layer = int(src["layer"])
        dst = sparse_by_layer.get(layer)
        if not dst or "last_token_route" not in src or "last_token_route" not in dst:
            continue
        src_ids = [int(x) for x in src["last_token_route"].get("top_experts", [])]
        dst_ids = [int(x) for x in dst["last_token_route"].get("top_experts", [])]
        if not src_ids or not dst_ids:
            continue
        denom = max(1, min(len(src_ids), len(dst_ids)))
        overlap = len(set(src_ids) & set(dst_ids)) / denom
        overlaps.append(overlap)
        top1.append(src_ids[0] == dst_ids[0])
        exact.append(src_ids == dst_ids[: len(src_ids)])
        if worst is None or overlap < worst["overlap"]:
            worst = {"layer": layer, "overlap": overlap, "source": src_ids, "sparse": dst_ids}
    if not overlaps:
        return None
    return {
        "mean_overlap": sum(overlaps) / len(overlaps),
        "min_overlap": min(overlaps),
        "top1_match_rate": sum(top1) / len(top1),
        "exact_match_rate": sum(exact) / len(exact),
        "layer_count": len(overlaps),
        "worst_layer": worst,
    }


def exact_topk_ok(result: dict) -> bool:
    inv = result.get("exact_topk_invariant") or {}
    if not inv or not inv.get("exact_runtime_mode"):
        return True
    return (
        inv.get("passed") is True
        and int(inv.get("missing_expert_slots", 0) or 0) == 0
        and int(inv.get("skipped_expert_slots", 0) or 0) == 0
        and int(inv.get("selected_expert_slots", 0) or 0) == int(inv.get("exact_expert_slots_executed", -1) or -1)
    )


def is_compression_candidate(args) -> bool:
    return (
        args.candidate == "prompt-cache"
        or args.missing_min_weight > 0.0
        or (args.candidate in ("sparse", "route-replay") and not args.load_missing_experts)
    )


def run_case(args, prompt: str, target: str) -> dict:
    common = dict(
        local_dir=args.local_dir,
        pack_dir=args.pack,
        prompt=prompt,
        last_tokens=args.last_tokens,
        layers=args.layers,
        router_topk=args.router_topk,
        logits_topk=max(args.logits_topk, 256),
        chunk_rows=args.chunk_rows,
        source_prompt_cache_k=0,
        source_prompt_cache_layers="",
        trace_logit_lens_layers="",
        trace_logit_lens_stages=False,
        trace_moe_contrib_layer=-1,
        trace_attention_head_layer=-1,
        source_drop_last_token_expert="",
        source_lowrank_last_token_expert="",
        score_texts_arg=[target],
        compare_embed_head=False,
        compare_normalized_head=False,
        load_missing_experts=args.load_missing_experts,
        missing_min_weight=args.missing_min_weight,
        missing_min_layer=args.missing_min_layer,
        direct_q4_experts=args.direct_q4_experts,
        cache_packed_q4=args.q4_cache_packed_experts,
        include_hidden_vector=True,
    )
    source = probe.run(source_top8=True, **common)
    candidate_args = dict(common)
    if args.candidate == "prompt-cache":
        candidate_args["source_prompt_cache_k"] = args.prompt_cache_k
        candidate_args["source_prompt_cache_layers"] = args.prompt_cache_layers
    elif args.candidate == "prompt-exact":
        candidate_args["source_prompt_cache_k"] = -1
        candidate_args["source_prompt_cache_layers"] = args.prompt_cache_layers
    elif args.candidate == "route-replay":
        candidate_args["route_replay_path"] = args.route_replay
    sparse = probe.run(source_top8=False, **candidate_args)
    source_summary = summarize(source)
    sparse_summary = summarize(sparse)
    rank_regression = sparse_summary["target_rank"] - source_summary["target_rank"]
    score_drop = source_summary["target_score"] - sparse_summary["target_score"]
    top20 = top_overlap(source["top_logits"], sparse["top_logits"], 20)
    top256_js = js_divergence(source["top_logits"], sparse["top_logits"], 256)
    hidden_l2 = rel_l2(source["final_hidden"], sparse["final_hidden"])
    routes = route_metrics(source, sparse)
    exact_topk_invariant = sparse.get("exact_topk_invariant") or {}
    passed = (
        rank_regression <= args.max_rank_regression
        and score_drop <= args.max_score_drop
        and top20 >= args.min_top20_overlap
        and top256_js <= args.max_top256_js
        and hidden_l2 <= args.max_hidden_rel_l2
        and exact_topk_ok(sparse)
        and (
            routes is None
            or (
                routes["min_overlap"] >= args.min_route_overlap
                and routes["top1_match_rate"] >= args.min_route_top1_match_rate
            )
        )
        and (args.ignore_top_mismatch or source_summary["top_token_id"] == sparse_summary["top_token_id"])
    )
    return {
        "prompt": prompt,
        "target": target,
        "candidate": args.candidate,
        "source": source_summary,
        "sparse": sparse_summary,
        "rank_regression": rank_regression,
        "score_drop": score_drop,
        "top20_overlap": top20,
        "top256_js": top256_js,
        "final_hidden_rel_l2": hidden_l2,
        "route_metrics": routes,
        "top_match": source_summary["top_token_id"] == sparse_summary["top_token_id"],
        "exact_topk_invariant": exact_topk_invariant,
        "cache": cache_summary(sparse),
        "pass": passed,
    }


def self_test() -> None:
    assert parse_case("a=> b") == ("a", " b")
    assert parse_case("a\tb") == ("a", "b")
    fake = {"scored_texts": [{"tokens": [{"rank": 2, "score": 1.0, "token_id": 7, "text": "x"}]}], "top_logits": [{"token_id": 7, "text": "x", "score": 3.0}], "layer_route_summary": []}
    assert summarize(fake)["target_rank"] == 2
    assert cache_summary({"layer_route_summary": [{"kept_expert_count": 3, "fallback_expert_count": 2}, {"kept_expert_count": 5}]})["total_kept_experts"] == 8
    assert cache_summary({"layer_route_summary": [{"fallback_cache_bytes": 7}, {"fallback_cache_bytes": 11}]})["max_layer_fallback_cache_bytes"] == 11
    assert top_overlap([{"token_id": 1}], [{"token_id": 1}], 1) == 1.0
    assert js_divergence([{"token_id": 1, "score": 1.0}], [{"token_id": 1, "score": 1.0}], 1) == 0.0
    assert rel_l2([1.0, 0.0], [1.0, 0.0]) == 0.0
    assert max_rss_bytes() > 0
    assert exact_topk_ok({"exact_topk_invariant": {"exact_runtime_mode": True, "passed": True, "selected_expert_slots": 8, "exact_expert_slots_executed": 8, "missing_expert_slots": 0, "skipped_expert_slots": 0}})
    assert not exact_topk_ok({"exact_topk_invariant": {"exact_runtime_mode": True, "passed": False, "selected_expert_slots": 8, "exact_expert_slots_executed": 7, "missing_expert_slots": 1, "skipped_expert_slots": 0}})
    assert exact_topk_ok({"exact_topk_invariant": {"exact_runtime_mode": False, "passed": False}})
    probe.qwen.configure_native_q4(False)
    assert probe.qwen.q4_cache_stats()["native_q4"]["enabled"] is False
    class Args:
        candidate = "sparse"
        missing_min_weight = 0.0
        load_missing_experts = True
    assert not is_compression_candidate(Args)
    Args.load_missing_experts = False
    assert is_compression_candidate(Args)
    Args.load_missing_experts = True
    Args.missing_min_weight = 0.01
    assert is_compression_candidate(Args)
    Args.candidate = "prompt-cache"
    Args.missing_min_weight = 0.0
    assert is_compression_candidate(Args)
    routes = route_metrics(
        {"layer_route_summary": [{"layer": 0, "last_token_route": {"top_experts": [1, 2, 3]}}]},
        {"layer_route_summary": [{"layer": 0, "last_token_route": {"top_experts": [1, 4, 3]}}]},
    )
    assert routes is not None and routes["min_overlap"] == 2 / 3
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir")
    p.add_argument("--pack", default="generated_packs/qwen3.6-k192-rolling-routed")
    p.add_argument("--candidate", choices=("sparse", "prompt-cache", "prompt-exact", "route-replay"), default="sparse")
    p.add_argument("--prompt-cache-k", type=int, default=0)
    p.add_argument("--prompt-cache-layers", default="")
    p.add_argument("--route-replay", default="")
    p.add_argument("--route-replay-target", default="")
    p.add_argument("--case", action="append", default=[], help="PROMPT=>TARGET; target leading spaces are preserved")
    p.add_argument("--last-tokens", type=int, default=64)
    p.add_argument("--layers", type=int, default=40)
    p.add_argument("--router-topk", type=int, default=8)
    p.add_argument("--logits-topk", type=int, default=10)
    p.add_argument("--chunk-rows", type=int, default=8192)
    p.add_argument("--max-rank-regression", type=int, default=1000)
    p.add_argument("--max-score-drop", type=float, default=1.0)
    p.add_argument("--min-top20-overlap", type=float, default=0.9)
    p.add_argument("--max-top256-js", type=float, default=0.05)
    p.add_argument("--max-hidden-rel-l2", type=float, default=1e-3)
    p.add_argument("--min-route-overlap", type=float, default=0.95)
    p.add_argument("--min-route-top1-match-rate", type=float, default=0.95)
    p.add_argument("--ignore-top-mismatch", action="store_true")
    p.add_argument("--load-missing-experts", action="store_true")
    p.add_argument("--missing-min-weight", type=float, default=0.0)
    p.add_argument("--missing-min-layer", type=int, default=0)
    p.add_argument("--direct-q4-experts", action="store_true")
    p.add_argument("--native-q4-experts", action="store_true")
    p.add_argument("--q4-cache-mb", type=int, default=0)
    p.add_argument("--max-resident-cache-gb", type=float, default=8.0)
    p.add_argument("--max-rss-gb", type=float, default=8.0)
    p.add_argument("--q4-cache-packed-experts", action="store_true")
    p.add_argument("--q4-prefetch-profile", default="")
    p.add_argument("--q4-prefetch-route-plan", default="")
    p.add_argument("--q4-prefetch-topn", type=int, default=0)
    p.add_argument("--q4-prefetch-budget-mb", type=int, default=0)
    p.add_argument("--rmsnorm-mode", choices=("hf-offset", "plain"), default="hf-offset")
    p.add_argument("--allow-untrusted-compression", action="store_true")
    p.add_argument("--golden-dir", default="golden/qwen3.6-official")
    p.add_argument("--source-vs-golden", default="docs/plans/qwen3.6-source-vs-golden.json")
    p.add_argument("--official-cache-parity", default="docs/plans/qwen3.6-official-cache-parity.json")
    p.add_argument("--golden-sanity", default="docs/plans/qwen3.6-golden-sanity.json")
    p.add_argument("--enforce", action="store_true")
    p.add_argument("--out")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not args.local_dir:
        p.error("--local-dir is required unless --self-test is used")
    if args.candidate == "prompt-cache" and args.prompt_cache_k <= 0:
        p.error("--prompt-cache-k must be positive when --candidate prompt-cache is used")
    if args.candidate == "route-replay" and not args.route_replay:
        p.error("--route-replay is required when --candidate route-replay is used")
    memguard.enforce_cache_budget(args.max_resident_cache_gb, args.q4_cache_mb)
    gate = compression_gate(args.golden_dir, args.source_vs_golden, args.official_cache_parity, args.golden_sanity, args.local_dir)
    if is_compression_candidate(args) and not args.allow_untrusted_compression and not gate["compression_allowed"]:
        raise SystemExit("compression-like sparse fidelity check is frozen: " + json.dumps(gate, sort_keys=True))

    patch_rms_norm(args.rmsnorm_mode)
    probe.qwen.configure_q4_cache(args.q4_cache_mb)
    probe.qwen.configure_native_q4(args.native_q4_experts)
    cfg_for_prefetch = probe.qwen.load_json(os.path.join(args.local_dir, "config.json"))
    index_for_prefetch = probe.qwen.load_json(os.path.join(args.local_dir, "model.safetensors.index.json"))
    profile_prefetch = probe.qwen.prefetch_q4_from_profile(args.local_dir, index_for_prefetch, cfg_for_prefetch, args.q4_prefetch_profile, args.q4_prefetch_topn, args.q4_prefetch_budget_mb)
    route_prefetch = {"enabled": False}
    if args.q4_prefetch_route_plan:
        manifest_for_prefetch = probe.qwen.load_json(os.path.join(args.pack, "routed-pack-manifest.json"))
        route_prefetch = probe.qwen.prefetch_q4_from_route_plan(args.local_dir, index_for_prefetch, cfg_for_prefetch, manifest_for_prefetch, args.q4_prefetch_route_plan, args.q4_prefetch_topn)
    q4_prefetch = {"profile": profile_prefetch, "route_plan": route_prefetch} if args.q4_prefetch_profile and args.q4_prefetch_route_plan else (route_prefetch if args.q4_prefetch_route_plan else profile_prefetch)

    if args.case:
        cases = [parse_case(x) for x in args.case]
    elif args.route_replay and args.route_replay_target:
        cases = [(probe.qwen.load_json(args.route_replay)["prompt"], args.route_replay_target)]
    else:
        cases = DEFAULT_CASES
    rows = [run_case(args, prompt, target) for prompt, target in cases]
    doc = {
        "kind": "qwen_sparse_fidelity_check",
        "candidate": args.candidate,
        "pack": args.pack,
        "prompt_cache_k": "exact" if args.candidate == "prompt-exact" else (args.prompt_cache_k if args.candidate == "prompt-cache" else None),
        "prompt_cache_layers": args.prompt_cache_layers if args.candidate in ("prompt-cache", "prompt-exact") else "",
        "route_replay": args.route_replay if args.candidate == "route-replay" else "",
        "load_missing_experts": args.load_missing_experts,
        "missing_min_weight": args.missing_min_weight,
        "missing_min_layer": args.missing_min_layer,
        "direct_q4_experts": args.direct_q4_experts,
        "native_q4_experts": args.native_q4_experts,
        "q4_cache_packed_experts": args.q4_cache_packed_experts,
        "q4_cache_mb": args.q4_cache_mb,
        "q4_prefetch": q4_prefetch,
        "q4_cache": probe.qwen.q4_cache_stats(),
        "compression_gate": gate,
        "allow_untrusted_compression": args.allow_untrusted_compression,
        "compression_candidate": is_compression_candidate(args),
        "max_rss_bytes": max_rss_bytes(),
        "rmsnorm_mode": args.rmsnorm_mode,
        "layers": args.layers,
        "router_topk": args.router_topk,
        "max_rank_regression": args.max_rank_regression,
        "max_score_drop": args.max_score_drop,
        "min_top20_overlap": args.min_top20_overlap,
        "max_top256_js": args.max_top256_js,
        "max_hidden_rel_l2": args.max_hidden_rel_l2,
        "min_route_overlap": args.min_route_overlap,
        "min_route_top1_match_rate": args.min_route_top1_match_rate,
        "pass": all(row["pass"] for row in rows),
        "cases": rows,
    }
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
