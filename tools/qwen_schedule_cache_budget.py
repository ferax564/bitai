#!/usr/bin/env python3
"""Recommend exact scheduled source/packed q4 cache budgets from route floors."""

from __future__ import annotations

import argparse
import json
import math
from typing import Any


def load_json(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def round_up_mib(value: float, granularity_mib: int) -> int:
    if value <= 0:
        return 0
    return int(math.ceil(float(value) / granularity_mib) * granularity_mib)


def trace_row(schedule_path: str, trace: dict[str, Any], granularity_mib: int) -> dict[str, Any]:
    name = str(trace["name"])
    trace_doc = load_json(trace["trace"]) if trace.get("trace") else {}
    source_mib = round_up_mib(float(trace.get("no_reload_live_cache_floor_mib", 0.0)), granularity_mib)
    packed_mib = round_up_mib(float(trace.get("packed_no_reload_live_cache_floor_mib", 0.0)), granularity_mib)
    cli_args = [
        "--load-missing-experts",
        "--direct-q4-experts",
        "--native-q4-experts",
        "--q4-cache-packed-experts",
        "--q4-cache-mb", str(source_mib),
        "--packed-q4-cache-mb", str(packed_mib),
        "--source-cache-schedule", schedule_path,
        "--source-cache-schedule-name", name,
        "--source-cache-schedule-pin",
        "--packed-cache-schedule", schedule_path,
        "--packed-cache-schedule-name", name,
        "--packed-cache-schedule-pin",
    ]
    return {
        "name": name,
        "trace": trace.get("trace"),
        "prompt": trace_doc.get("prompt"),
        "generated_text": trace_doc.get("text"),
        "route_timeline_rows": trace.get("route_timeline_rows"),
        "source_floor_mib": trace.get("no_reload_live_cache_floor_mib"),
        "packed_floor_mib": trace.get("packed_no_reload_live_cache_floor_mib"),
        "source_budget_mib": source_mib,
        "packed_budget_mib": packed_mib,
        "total_budget_mib": source_mib + packed_mib,
        "source_schedule_entries": len(trace.get("source_fallback_schedule", [])),
        "packed_schedule_entries": len(trace.get("packed_schedule", [])),
        "cli_args": cli_args,
    }


def build(schedule_path: str, granularity_mib: int, max_cache_gb: float) -> dict[str, Any]:
    summary = load_json(schedule_path)
    rows = [trace_row(schedule_path, trace, granularity_mib) for trace in summary.get("traces", [])]
    global_source = max((row["source_budget_mib"] for row in rows), default=0)
    global_packed = max((row["packed_budget_mib"] for row in rows), default=0)
    total = global_source + global_packed
    return {
        "kind": "qwen_schedule_cache_budget",
        "compression_candidate": False,
        "schedule": schedule_path,
        "granularity_mib": granularity_mib,
        "max_cache_gb": max_cache_gb,
        "rows": rows,
        "global_recommendation": {
            "source_budget_mib": global_source,
            "packed_budget_mib": global_packed,
            "total_budget_mib": total,
            "fits_max_cache_budget": total <= int(max_cache_gb * 1024),
            "budget_cli_args": ["--q4-cache-mb", str(global_source), "--packed-q4-cache-mb", str(global_packed)],
            "schedule_name_required": True,
        },
        "interpretation": "Exact route-timeline schedule budgets only. These load all selected top-8 experts and evict after last scheduled use; this is not pruning.",
    }


def select_policy(summary: dict[str, Any], prompt: str) -> dict[str, Any]:
    if summary.get("compression_candidate") is not False:
        raise ValueError("schedule cache policy must be exact-cache only")
    for row in summary.get("rows", []):
        if row.get("prompt") != prompt:
            continue
        return {
            "kind": "qwen_schedule_cache_policy_selection",
            "known_prompt": True,
            "prompt": prompt,
            "trace_name": row["name"],
            "source_budget_mib": int(row["source_budget_mib"]),
            "packed_budget_mib": int(row["packed_budget_mib"]),
            "source_cache_schedule": summary["schedule"],
            "packed_cache_schedule": summary["schedule"],
            "source_cache_schedule_pin": True,
            "packed_cache_schedule_pin": True,
            "cli_args": row["cli_args"],
            "reason": "known prompt exact schedule from route-floor budget recommendations",
        }
    return {
        "kind": "qwen_schedule_cache_policy_selection",
        "known_prompt": False,
        "prompt": prompt,
        "reason": "no route-timeline schedule exists for this prompt; exact auto-schedule is disabled",
    }


def self_test() -> None:
    assert round_up_mib(0, 256) == 0
    assert round_up_mib(197.4, 256) == 256
    doc = {
        "traces": [
            {
                "name": "a",
                "trace": "a.json",
                "route_timeline_rows": 2,
                "no_reload_live_cache_floor_mib": 197.4375,
                "packed_no_reload_live_cache_floor_mib": 784.6875,
                "source_fallback_schedule": [1, 2],
                "packed_schedule": [1, 2, 3],
            },
            {
                "name": "b",
                "trace": "b.json",
                "route_timeline_rows": 3,
                "no_reload_live_cache_floor_mib": 384.75,
                "packed_no_reload_live_cache_floor_mib": 2333.8125,
                "source_fallback_schedule": [1],
                "packed_schedule": [1],
            },
        ]
    }
    import os
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        for name in ("a", "b"):
            with open(os.path.join(d, f"{name}.json"), "w", encoding="utf-8") as f:
                json.dump({"prompt": f"prompt {name}", "text": f"text {name}"}, f)
        doc["traces"][0]["trace"] = os.path.join(d, "a.json")
        doc["traces"][1]["trace"] = os.path.join(d, "b.json")
        schedule_path = os.path.join(d, "schedule.json")
        with open(schedule_path, "w", encoding="utf-8") as f:
            json.dump(doc, f)
        out = build(schedule_path, 256, 8.0)
    assert out["rows"][0]["source_budget_mib"] == 256
    assert out["rows"][0]["packed_budget_mib"] == 1024
    assert out["rows"][1]["source_budget_mib"] == 512
    assert out["rows"][1]["packed_budget_mib"] == 2560
    assert out["global_recommendation"]["total_budget_mib"] == 3072
    assert out["global_recommendation"]["fits_max_cache_budget"] is True
    selected = select_policy(out, "prompt a")
    assert selected["known_prompt"] is True
    assert selected["trace_name"] == "a"
    assert selected["source_budget_mib"] == 256
    assert "--load-missing-experts" in selected["cli_args"]
    assert select_policy(out, "missing")["known_prompt"] is False
    try:
        select_policy({"compression_candidate": True}, "prompt a")
    except ValueError:
        pass
    else:
        raise AssertionError("compression candidates must be rejected")
    print("self-test passed")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--schedule", default="docs/plans/qwen3.6-route-timeline-cache-floor-tool-summary.json")
    p.add_argument("--granularity-mib", type=int, default=256)
    p.add_argument("--max-cache-gb", type=float, default=8.0)
    p.add_argument("--out")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    doc = build(args.schedule, args.granularity_mib, args.max_cache_gb)
    text = json.dumps(doc, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0 if doc["global_recommendation"]["fits_max_cache_budget"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
