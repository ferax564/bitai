#!/usr/bin/env python3
"""Run multiple known scheduled prompts through one cached sparse Qwen process."""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from typing import Any

sys.path.insert(0, os.path.dirname(__file__))
import qwen_memory_guard as memguard  # noqa: E402
import qwen_schedule_cache_budget as schedule_cache_budget  # noqa: E402
import qwen_sparse_cached_generate as cached_generate  # noqa: E402
import qwen_sparse_prefix_trace as qwen  # noqa: E402
from qwen_current_status import compression_gate  # noqa: E402


def max_rss_bytes() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def load_json(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_names(text: str) -> list[str]:
    return [name.strip() for name in text.split(",") if name.strip()]


def select_rows(summary: dict[str, Any], names: list[str]) -> list[dict[str, Any]]:
    rows = list(summary.get("rows", []))
    if not names:
        return rows
    by_name = {str(row.get("name")): row for row in rows}
    missing = [name for name in names if name not in by_name]
    if missing:
        raise SystemExit("unknown prompt schedule names: " + ", ".join(missing))
    return [by_name[name] for name in names]


def generated_token_ids(doc: dict[str, Any]) -> list[int]:
    return [int(row["token_id"]) for row in doc.get("generated", [])]


def require_lowbit_cache_enabled(doc: dict[str, Any], budget_mib: int) -> None:
    if budget_mib > 0 and not doc.get("q4_cache", {}).get("native_lowbit_linear", {}).get("enabled"):
        raise RuntimeError("low-bit linear cache was configured but native low-bit execution is disabled")


def prompt_summary(name: str, doc: dict[str, Any]) -> dict[str, Any]:
    packed = doc.get("packed_cache_schedule", {})
    source = doc.get("source_cache_schedule", {})
    shared = doc.get("shared_core", {})
    q4 = doc.get("q4_cache", {})
    packed_cache = q4.get("packed_cache", {})
    lowbit_cache = q4.get("lowbit_linear_cache", {})
    return {
        "name": name,
        "text": doc.get("text"),
        "generated_token_ids": generated_token_ids(doc),
        "wall_s": doc.get("wall_s"),
        "max_rss_bytes": doc.get("max_rss_bytes"),
        "shared_core": {
            "enabled": shared.get("enabled"),
            "selected_slots": shared.get("selected_slots"),
            "load_requests": shared.get("load_requests"),
            "load_inserted": shared.get("load_inserted"),
            "load_hits": shared.get("load_hits"),
            "load_skipped": shared.get("load_skipped"),
        },
        "source_schedule": {
            "load_requests": source.get("load_requests"),
            "evict_requests": source.get("evict_requests"),
            "load_protected_skips": source.get("load_protected_skips", 0),
            "evict_protected_skips": source.get("evict_protected_skips", 0),
        },
        "packed_schedule": {
            "load_requests": packed.get("load_requests"),
            "evict_requests": packed.get("evict_requests"),
            "load_protected_skips": packed.get("load_protected_skips", 0),
            "evict_protected_skips": packed.get("evict_protected_skips", 0),
        },
        "final_cache": {
            "source_entries": q4.get("entries"),
            "source_resident_bytes": q4.get("resident_bytes"),
            "packed_entries": packed_cache.get("entries"),
            "packed_resident_bytes": packed_cache.get("resident_bytes"),
            "packed_pinned_entries": packed_cache.get("pinned_entries"),
            "lowbit_linear_entries": lowbit_cache.get("entries"),
            "lowbit_linear_resident_bytes": lowbit_cache.get("resident_bytes"),
        },
    }


def run_suite(args: argparse.Namespace) -> dict[str, Any]:
    summary = load_json(args.schedule_cache_budget_summary)
    rows = select_rows(summary, parse_names(args.prompt_names))
    if not rows:
        raise SystemExit("no prompt schedules selected")
    global_rec = summary.get("global_recommendation", {})
    source_budget_mib = int(args.q4_cache_mb or global_rec.get("source_budget_mib") or 0)
    packed_budget_mib = int(args.packed_q4_cache_mb or global_rec.get("packed_budget_mib") or 0)
    lowbit_linear_mib = int(args.lowbit_linear_cache_mb)
    memguard.enforce_cache_budget(args.max_resident_cache_gb, source_budget_mib, packed_budget_mib, lowbit_linear_mib)

    gate = compression_gate(args.golden_dir, args.source_vs_golden, args.official_cache_parity, args.golden_sanity, args.local_dir)
    qwen.configure_q4_cache(source_budget_mib)
    qwen.configure_packed_q4_cache(packed_budget_mib)
    qwen.configure_lowbit_linear_cache(lowbit_linear_mib)
    qwen.configure_native_q4(True)

    started = time.perf_counter()
    prompt_docs = []
    prompt_summaries = []
    for row in rows:
        name = str(row["name"])
        prompt_started = time.perf_counter()
        doc = cached_generate.run(
            args.local_dir,
            args.pack,
            str(row["prompt"]),
            args.generate,
            args.last_tokens,
            args.layers,
            args.router_topk,
            args.logits_topk,
            args.chunk_rows,
            args.rmsnorm_mode,
            load_missing=True,
            direct_q4=True,
            cache_packed_q4=True,
            profile_timing=args.profile_timing,
            record_route_timeline=args.record_route_timeline,
            source_cache_schedule_path=str(summary["schedule"]),
            source_cache_schedule_name=name,
            source_cache_schedule_pin=True,
            packed_cache_schedule_path=str(summary["schedule"]),
            packed_cache_schedule_name=name,
            packed_cache_schedule_pin=True,
            shared_core_plan_path=args.shared_core_plan,
            shared_core_budget_mb=args.shared_core_budget_mb,
            native_lowbit_linear=True,
            native_lowbit_head=args.native_lowbit_head,
        )
        require_lowbit_cache_enabled(doc, lowbit_linear_mib)
        memguard.annotate_rss(doc, args.max_rss_gb)
        doc["schedule_name"] = name
        doc["suite_prompt_wall_s"] = time.perf_counter() - prompt_started
        prompt_docs.append(doc)
        prompt_summaries.append(prompt_summary(name, doc))

    out = {
        "kind": "qwen_sparse_cached_generate_suite",
        "compression_candidate": False,
        "warning": "Exact local-source sparse suite; this is not compression or official-teacher evidence.",
        "local_dir": args.local_dir,
        "pack": args.pack,
        "schedule_cache_budget_summary": args.schedule_cache_budget_summary,
        "schedule": summary.get("schedule"),
        "selected_prompt_names": [str(row["name"]) for row in rows],
        "generate": args.generate,
        "last_tokens": args.last_tokens,
        "layers": args.layers,
        "router_topk": args.router_topk,
        "logits_topk": args.logits_topk,
        "q4_cache_mb": source_budget_mib,
        "packed_q4_cache_mb": packed_budget_mib,
        "lowbit_linear_cache_mb": lowbit_linear_mib,
        "shared_core_plan": args.shared_core_plan,
        "shared_core_budget_mb": args.shared_core_budget_mb,
        "compression_gate": gate,
        "prompts": prompt_summaries,
        "prompt_docs": prompt_docs if args.include_prompt_docs else [],
        "total_wall_s": time.perf_counter() - started,
        "max_rss_bytes": max_rss_bytes(),
    }
    memguard.annotate_rss(out, args.max_rss_gb)
    return out


def self_test() -> None:
    assert parse_names("a,b, c") == ["a", "b", "c"]
    rows = select_rows({"rows": [{"name": "a"}, {"name": "b"}]}, ["b"])
    assert rows == [{"name": "b"}]
    try:
        select_rows({"rows": [{"name": "a"}]}, ["x"])
    except SystemExit:
        pass
    else:
        raise AssertionError("missing schedule name was not rejected")
    assert generated_token_ids({"generated": [{"token_id": "3"}]}) == [3]
    require_lowbit_cache_enabled({"q4_cache": {"native_lowbit_linear": {"enabled": True}}}, 1)
    try:
        require_lowbit_cache_enabled({}, 1)
    except RuntimeError:
        pass
    else:
        raise AssertionError("disabled low-bit cache path was accepted")
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir")
    p.add_argument("--pack", default="generated_packs/qwen3.6-k192-rolling-routed")
    p.add_argument("--schedule-cache-budget-summary", default="docs/plans/qwen3.6-scheduled-source-packed-cache-budget-recommendations.json")
    p.add_argument("--prompt-names", default="", help="Comma-separated schedule names; default runs all known prompts")
    p.add_argument("--generate", type=int, default=8)
    p.add_argument("--last-tokens", type=int, default=64)
    p.add_argument("--layers", type=int, default=40)
    p.add_argument("--router-topk", type=int, default=8)
    p.add_argument("--logits-topk", type=int, default=20)
    p.add_argument("--chunk-rows", type=int, default=8192)
    p.add_argument("--rmsnorm-mode", choices=("hf-offset", "plain"), default="plain")
    p.add_argument("--q4-cache-mb", type=int, default=0, help="Default uses global source budget from schedule summary")
    p.add_argument("--packed-q4-cache-mb", type=int, default=0, help="Default uses global packed budget from schedule summary")
    p.add_argument("--lowbit-linear-cache-mb", type=int, default=1536)
    p.add_argument("--max-resident-cache-gb", type=float, default=8.0)
    p.add_argument("--max-rss-gb", type=float, default=8.0)
    p.add_argument("--shared-core-plan", default="")
    p.add_argument("--shared-core-budget-mb", type=int, default=0)
    p.add_argument("--native-lowbit-head", action="store_true")
    p.add_argument("--profile-timing", action="store_true")
    p.add_argument("--record-route-timeline", action="store_true")
    p.add_argument("--include-prompt-docs", action="store_true")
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
    doc = run_suite(args)
    text = json.dumps(doc, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0 if doc["max_rss_within_limit"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
