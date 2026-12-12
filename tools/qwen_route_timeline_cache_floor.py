#!/usr/bin/env python3
"""Compute exact source-fallback cache floors from Qwen route timelines."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any


DEFAULT_Q4_BYTES_PER_EXPERT = 1_769_472


def load_json(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def manifest_path(pack: str) -> str:
    return os.path.join(pack, "routed-pack-manifest.json") if os.path.isdir(pack) else pack


def resident_slots(pack: str) -> set[tuple[int, int]]:
    manifest = load_json(manifest_path(pack))
    return {
        (int(layer), int(expert))
        for layer, row in manifest.get("layers", {}).items()
        for expert in row.get("experts", [])
    }


def trace_arg(text: str) -> tuple[str, str]:
    if "=" not in text:
        path = Path(text)
        return path.stem, str(path)
    name, path = text.split("=", 1)
    if not name or not path:
        raise ValueError("--trace entries must be PATH or NAME=PATH")
    return name, path


def slot_row(slot: dict[str, Any]) -> dict[str, Any]:
    return {
        "layer": slot["layer"],
        "expert": slot["expert"],
        "uses": slot["uses"],
        "summed_weight": slot["summed_weight"],
        "first_index": slot["first_index"],
        "last_index": slot["last_index"],
        "phases": sorted(slot["phases"]),
        "texts": slot["texts"][:8],
    }


def source_slot_ref(slot: dict[str, Any]) -> dict[str, Any]:
    return {
        "layer": slot["layer"],
        "expert": slot["expert"],
        "source_cache_key": ["source", slot["layer"], slot["expert"]],
    }


def packed_slot_ref(slot: dict[str, Any]) -> dict[str, Any]:
    return {
        "layer": slot["layer"],
        "expert": slot["expert"],
        "packed_cache_key": ["packed", slot["layer"], slot["expert"]],
    }


def estimate(name: str, trace_path: str, resident: set[tuple[int, int]], q4_bytes: int) -> dict[str, Any]:
    trace = load_json(trace_path)
    timeline = trace.get("route_timeline", [])
    if not timeline:
        raise ValueError(f"{trace_path} has no route_timeline; rerun with --record-route-timeline")

    slots: dict[tuple[int, int], dict[str, Any]] = {}
    step_rows = []
    for idx, row in enumerate(timeline, start=1):
        selected: set[tuple[int, int]] = set()
        weights: dict[tuple[int, int], float] = {}
        for route in row["routes"]:
            layer = int(route["layer"])
            for expert, weight in zip(route.get("top_experts", []), route.get("weights", [])):
                key = (layer, int(expert))
                selected.add(key)
                weights[key] = weights.get(key, 0.0) + float(weight)
                slot = slots.setdefault(key, {
                    "layer": layer,
                    "expert": int(expert),
                    "uses": 0,
                    "summed_weight": 0.0,
                    "first_index": idx,
                    "last_index": idx,
                    "phases": set(),
                    "texts": [],
                    "resident": key in resident,
                })
                slot["uses"] += 1
                slot["summed_weight"] += float(weight)
                slot["first_index"] = min(slot["first_index"], idx)
                slot["last_index"] = max(slot["last_index"], idx)
                slot["phases"].add(row["phase"])
                slot["texts"].append(row["text"])
        missing = selected - resident
        step_rows.append({
            "index": idx,
            "phase": row["phase"],
            "step": row["step"],
            "token_id": row["token_id"],
            "text": row["text"],
            "selected_slots": len(selected),
            "missing_slots": len(missing),
            "missing_q4_bytes": len(missing) * q4_bytes,
            "missing_weight_sum": sum(weights.get(key, 0.0) for key in missing),
        })

    missing_slots = {key: slot for key, slot in slots.items() if not slot["resident"]}
    packed_slots = {key: slot for key, slot in slots.items() if slot["resident"]}
    live_rows = []
    schedule_rows = []
    for row in step_rows:
        idx = row["index"]
        live = [slot for slot in missing_slots.values() if slot["first_index"] <= idx <= slot["last_index"]]
        load_before = [slot for slot in missing_slots.values() if slot["first_index"] == idx]
        evict_after = [slot for slot in missing_slots.values() if slot["last_index"] == idx]
        live_after_evict = [slot for slot in live if slot["last_index"] > idx]
        packed_live = [slot for slot in packed_slots.values() if slot["first_index"] <= idx <= slot["last_index"]]
        packed_load_before = [slot for slot in packed_slots.values() if slot["first_index"] == idx]
        packed_evict_after = [slot for slot in packed_slots.values() if slot["last_index"] == idx]
        packed_live_after_evict = [slot for slot in packed_live if slot["last_index"] > idx]
        live_rows.append({
            **row,
            "live_missing_slots_no_reload": len(live),
            "live_missing_q4_bytes_no_reload": len(live) * q4_bytes,
            "live_packed_slots_no_reload": len(packed_live),
            "live_packed_q4_bytes_no_reload": len(packed_live) * q4_bytes,
        })
        schedule_rows.append({
            "index": idx,
            "phase": row["phase"],
            "step": row["step"],
            "token_id": row["token_id"],
            "text": row["text"],
            "load_before_slots": [source_slot_ref(slot) for slot in sorted(load_before, key=lambda s: (s["layer"], s["expert"]))],
            "evict_after_slots": [source_slot_ref(slot) for slot in sorted(evict_after, key=lambda s: (s["layer"], s["expert"]))],
            "load_before_count": len(load_before),
            "evict_after_count": len(evict_after),
            "live_during_count": len(live),
            "live_after_evict_count": len(live_after_evict),
            "live_during_q4_bytes": len(live) * q4_bytes,
            "live_after_evict_q4_bytes": len(live_after_evict) * q4_bytes,
            "packed_load_before_slots": [packed_slot_ref(slot) for slot in sorted(packed_load_before, key=lambda s: (s["layer"], s["expert"]))],
            "packed_evict_after_slots": [packed_slot_ref(slot) for slot in sorted(packed_evict_after, key=lambda s: (s["layer"], s["expert"]))],
            "packed_load_before_count": len(packed_load_before),
            "packed_evict_after_count": len(packed_evict_after),
            "packed_live_during_count": len(packed_live),
            "packed_live_after_evict_count": len(packed_live_after_evict),
            "packed_live_during_q4_bytes": len(packed_live) * q4_bytes,
            "packed_live_after_evict_q4_bytes": len(packed_live_after_evict) * q4_bytes,
        })

    reused = [slot for slot in missing_slots.values() if slot["uses"] > 1]
    single = [slot for slot in missing_slots.values() if slot["uses"] == 1]
    peak_live = max((row["live_missing_slots_no_reload"] for row in live_rows), default=0)
    peak_packed_live = max((row["live_packed_slots_no_reload"] for row in live_rows), default=0)
    max_per_token = max((row["missing_slots"] for row in step_rows), default=0)

    return {
        "name": name,
        "trace": trace_path,
        "text": trace.get("text"),
        "generated_token_texts": [row.get("text") for row in trace.get("generated", [])],
        "route_timeline_rows": len(timeline),
        "prefill_rows": sum(1 for row in timeline if row["phase"] == "prefill"),
        "generated_feedback_rows": sum(1 for row in timeline if row["phase"] == "generated_feedback"),
        "selected_calls": len(timeline) * int(trace.get("layers", 0)) * int(trace.get("router_topk", 0)),
        "unique_selected_slots": len(slots),
        "resident_slots_selected": sum(1 for slot in slots.values() if slot["resident"]),
        "unique_packed_slots": len(packed_slots),
        "packed_q4_bytes_if_no_eviction": len(packed_slots) * q4_bytes,
        "packed_q4_mib_if_no_eviction": len(packed_slots) * q4_bytes / (1024 * 1024),
        "packed_no_reload_live_cache_floor_slots": peak_packed_live,
        "packed_no_reload_live_cache_floor_q4_bytes": peak_packed_live * q4_bytes,
        "packed_no_reload_live_cache_floor_mib": peak_packed_live * q4_bytes / (1024 * 1024),
        "unique_source_fallback_slots": len(missing_slots),
        "source_fallback_q4_bytes_if_no_eviction": len(missing_slots) * q4_bytes,
        "source_fallback_q4_mib_if_no_eviction": len(missing_slots) * q4_bytes / (1024 * 1024),
        "max_per_token_source_fallback_slots": max_per_token,
        "max_per_token_source_fallback_q4_bytes": max_per_token * q4_bytes,
        "max_per_token_source_fallback_mib": max_per_token * q4_bytes / (1024 * 1024),
        "no_reload_live_cache_floor_slots": peak_live,
        "no_reload_live_cache_floor_q4_bytes": peak_live * q4_bytes,
        "no_reload_live_cache_floor_mib": peak_live * q4_bytes / (1024 * 1024),
        "single_use_source_fallback_slots": len(single),
        "reused_source_fallback_slots": len(reused),
        "source_fallback_schedule": [
            {
                **source_slot_ref(slot),
                "load_before_index": slot["first_index"],
                "evict_after_index": slot["last_index"],
                "uses": slot["uses"],
                "summed_weight": slot["summed_weight"],
                "q4_bytes": q4_bytes,
            }
            for slot in sorted(missing_slots.values(), key=lambda s: (s["first_index"], s["last_index"], s["layer"], s["expert"]))
        ],
        "packed_schedule": [
            {
                **packed_slot_ref(slot),
                "load_before_index": slot["first_index"],
                "evict_after_index": slot["last_index"],
                "uses": slot["uses"],
                "summed_weight": slot["summed_weight"],
                "q4_bytes": q4_bytes,
            }
            for slot in sorted(packed_slots.values(), key=lambda s: (s["first_index"], s["last_index"], s["layer"], s["expert"]))
        ],
        "schedule_rows": schedule_rows,
        "peak_live_rows": [row for row in live_rows if row["live_missing_slots_no_reload"] == peak_live],
        "top_reused_source_fallback_slots_by_uses": [
            slot_row(slot)
            for slot in sorted(reused, key=lambda s: (-s["uses"], -s["summed_weight"], s["layer"], s["expert"]))[:16]
        ],
        "top_source_fallback_slots_by_weight": [
            slot_row(slot)
            for slot in sorted(missing_slots.values(), key=lambda s: (-s["summed_weight"], -s["uses"], s["layer"], s["expert"]))[:16]
        ],
        "q4_cache_actual": {
            key: trace.get("q4_cache", {}).get(key)
            for key in ("budget_bytes", "entries", "resident_bytes", "hits", "misses", "evictions", "loaded_bytes", "loaded_entries")
        },
        "max_rss_bytes": trace.get("max_rss_bytes"),
        "max_rss_within_limit": trace.get("max_rss_within_limit"),
    }


def build(pack: str, traces: list[tuple[str, str]], q4_bytes: int) -> dict[str, Any]:
    resident = resident_slots(pack)
    rows = [estimate(name, path, resident, q4_bytes) for name, path in traces]
    return {
        "kind": "qwen_route_timeline_cache_floor",
        "pack": pack,
        "q4_bytes_per_expert_slot": q4_bytes,
        "traces": rows,
        "summary": {
            "trace_count": len(rows),
            "max_no_reload_live_cache_floor_mib": max((row["no_reload_live_cache_floor_mib"] for row in rows), default=0.0),
            "max_packed_no_reload_live_cache_floor_mib": max((row["packed_no_reload_live_cache_floor_mib"] for row in rows), default=0.0),
            "max_per_token_source_fallback_mib": max((row["max_per_token_source_fallback_mib"] for row in rows), default=0.0),
            "max_source_fallback_mib_if_no_eviction": max((row["source_fallback_q4_mib_if_no_eviction"] for row in rows), default=0.0),
            "max_packed_mib_if_no_eviction": max((row["packed_q4_mib_if_no_eviction"] for row in rows), default=0.0),
            "all_within_rss_limit": all(row.get("max_rss_within_limit") for row in rows),
        },
        "interpretation": "Exact source-fallback and packed-resident cache-floor analysis from route timelines. Load every selected top-8 expert; reduce memory only by scheduling exact cache residency and evicting after last use. This is not pruning.",
    }


def self_test() -> None:
    manifest = {"layers": {"0": {"experts": [1]}, "1": {"experts": [2]}}}
    trace = {
        "layers": 2,
        "router_topk": 2,
        "route_timeline": [
            {"phase": "prefill", "step": 1, "token_id": 10, "text": "a", "routes": [
                {"layer": 0, "top_experts": [1, 3], "weights": [0.7, 0.3]},
                {"layer": 1, "top_experts": [2, 4], "weights": [0.8, 0.2]},
            ]},
            {"phase": "generated_feedback", "step": 1, "token_id": 11, "text": "b", "routes": [
                {"layer": 0, "top_experts": [3, 5], "weights": [0.4, 0.6]},
                {"layer": 1, "top_experts": [2, 4], "weights": [0.9, 0.1]},
            ]},
        ],
        "generated": [{"text": "b"}],
        "q4_cache": {"budget_bytes": 100, "entries": 2, "evictions": 1},
        "max_rss_within_limit": True,
    }
    with tempfile.TemporaryDirectory() as tmp:
        manifest_path_ = Path(tmp) / "manifest.json"
        trace_path_ = Path(tmp) / "trace.json"
        manifest_path_.write_text(json.dumps(manifest), encoding="utf-8")
        trace_path_.write_text(json.dumps(trace), encoding="utf-8")
        doc = build(str(manifest_path_), [("tiny", str(trace_path_))], 10)
    row = doc["traces"][0]
    assert row["route_timeline_rows"] == 2
    assert row["unique_packed_slots"] == 2
    assert row["packed_q4_bytes_if_no_eviction"] == 20
    assert row["packed_no_reload_live_cache_floor_slots"] == 2
    assert row["unique_source_fallback_slots"] == 3
    assert row["source_fallback_q4_bytes_if_no_eviction"] == 30
    assert row["no_reload_live_cache_floor_slots"] == 3
    assert row["max_per_token_source_fallback_slots"] == 3
    assert row["single_use_source_fallback_slots"] == 1
    assert row["reused_source_fallback_slots"] == 2
    assert len(row["source_fallback_schedule"]) == 3
    assert row["source_fallback_schedule"][0]["source_cache_key"] == ["source", 0, 3]
    assert len(row["packed_schedule"]) == 2
    assert row["packed_schedule"][0]["packed_cache_key"] == ["packed", 0, 1]
    assert row["schedule_rows"][0]["load_before_count"] == 2
    assert row["schedule_rows"][0]["packed_load_before_count"] == 2
    assert row["schedule_rows"][1]["load_before_count"] == 1
    assert row["schedule_rows"][1]["packed_load_before_count"] == 0
    assert row["schedule_rows"][1]["evict_after_count"] == 3
    assert row["schedule_rows"][1]["packed_evict_after_count"] == 1
    assert doc["summary"]["max_no_reload_live_cache_floor_mib"] == 30 / (1024 * 1024)
    assert doc["summary"]["max_packed_no_reload_live_cache_floor_mib"] == 20 / (1024 * 1024)
    print("self-test passed")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", default="generated_packs/qwen3.6-k192-rolling-routed")
    parser.add_argument("--trace", action="append", default=[], help="PATH or NAME=PATH; requires route_timeline")
    parser.add_argument("--q4-bytes-per-expert", type=int, default=DEFAULT_Q4_BYTES_PER_EXPERT)
    parser.add_argument("--out")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not args.trace:
        parser.error("--trace is required unless --self-test is used")
    doc = build(args.pack, [trace_arg(text) for text in args.trace], args.q4_bytes_per_expert)
    text = json.dumps(doc, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
