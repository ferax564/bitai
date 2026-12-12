#!/usr/bin/env python3
"""Summarize repeated and low-use MoE routes from cached generation traces."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from typing import Any


DEFAULT_Q4_BYTES_PER_EXPERT = 1_769_472
DEFAULT_BUDGET_MIB = (16, 32, 64, 128, 256, 512, 640)


def load_json(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def manifest_path(pack: str) -> str:
    return os.path.join(pack, "routed-pack-manifest.json") if os.path.isdir(pack) else pack


def resident_slots(pack: str | None) -> set[tuple[int, int]]:
    if not pack:
        return set()
    manifest = load_json(manifest_path(pack))
    return {
        (int(layer), int(expert))
        for layer, row in manifest.get("layers", {}).items()
        for expert in row.get("experts", [])
    }


def slot_row(row: dict[str, Any]) -> dict[str, Any]:
    uses = int(row["uses"])
    return {
        "layer": int(row["layer"]),
        "expert": int(row["expert"]),
        "uses": uses,
        "summed_weight": float(row["summed_weight"]),
        "avg_weight": float(row["summed_weight"]) / max(uses, 1),
        "max_weight": float(row["max_weight"]),
        "first_step": int(row["first_step"]),
        "last_step": int(row["last_step"]),
        "top1_uses": int(row["top1_uses"]),
        "tokens": row["tokens"],
    }


def compact_slot_row(row: dict[str, Any]) -> dict[str, Any]:
    out = {
        "layer": int(row["layer"]),
        "expert": int(row["expert"]),
        "uses": int(row["uses"]),
        "summed_weight": float(row["summed_weight"]),
        "max_weight": float(row["max_weight"]),
        "first_step": int(row["first_step"]),
        "last_step": int(row["last_step"]),
    }
    if "resident" in row:
        out["resident"] = bool(row["resident"])
    return out


def annotate_resident(slots: list[dict[str, Any]], resident: set[tuple[int, int]]) -> list[dict[str, Any]]:
    if not resident:
        return slots
    out = []
    for slot in slots:
        row = dict(slot)
        row["resident"] = (int(slot["layer"]), int(slot["expert"])) in resident
        out.append(row)
    return out


def coverage(slots: list[dict[str, Any]], resident: set[tuple[int, int]], q4_bytes_per_expert: int) -> dict[str, Any] | None:
    if not resident:
        return None
    missing = [s for s in slots if (int(s["layer"]), int(s["expert"])) not in resident]
    resident_hit = len(slots) - len(missing)
    return {
        "resident_slots": resident_hit,
        "missing_slots": len(missing),
        "resident_slot_fraction": resident_hit / max(len(slots), 1),
        "missing_q4_bytes": len(missing) * q4_bytes_per_expert,
        "missing_q4_mib": len(missing) * q4_bytes_per_expert / (1024 * 1024),
    }


def missing_budget_ladder(missing_slots: list[dict[str, Any]], q4_bytes_per_expert: int) -> dict[str, Any]:
    ordered = sorted(
        missing_slots,
        key=lambda s: (-float(s["summed_weight"]), -int(s["uses"]), int(s["layer"]), int(s["expert"])),
    )
    total_mass = sum(float(s["summed_weight"]) for s in ordered)
    total_uses = sum(int(s["uses"]) for s in ordered)
    total_top1 = sum(int(s["top1_uses"]) for s in ordered)
    rows = []
    for mib in DEFAULT_BUDGET_MIB:
        slots_fit = min(len(ordered), (mib * 1024 * 1024) // q4_bytes_per_expert)
        chosen = ordered[:slots_fit]
        mass = sum(float(s["summed_weight"]) for s in chosen)
        uses = sum(int(s["uses"]) for s in chosen)
        top1 = sum(int(s["top1_uses"]) for s in chosen)
        rows.append({
            "budget_mib": mib,
            "slots": slots_fit,
            "q4_bytes": slots_fit * q4_bytes_per_expert,
            "missing_mass_covered": mass,
            "missing_mass_fraction": mass / total_mass if total_mass else 0.0,
            "missing_route_uses_covered": uses,
            "missing_route_use_fraction": uses / total_uses if total_uses else 0.0,
            "missing_top1_uses_covered": top1,
            "missing_top1_use_fraction": top1 / total_top1 if total_top1 else 0.0,
        })
    all_bytes = len(ordered) * q4_bytes_per_expert
    return {
        "order": "missing slots sorted by summed route weight",
        "missing_slots": len(ordered),
        "all_missing_q4_bytes": all_bytes,
        "all_missing_q4_mib_ceil": (all_bytes + 1024 * 1024 - 1) // (1024 * 1024),
        "missing_route_uses": total_uses,
        "missing_top1_uses": total_top1,
        "missing_summed_weight": total_mass,
        "budgets": rows,
    }


def prefetch_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "layer": int(row["layer"]),
            "expert": int(row["expert"]),
            "mass": float(row["summed_weight"]),
            "freq": int(row["uses"]),
            "top1_count": int(row.get("top1_uses", 0)),
            "traces": int(row.get("trace_count", 1)),
        }
        for row in rows
    ]


def shared_first_rows(shared_rows: list[dict[str, Any]], global_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[int, int]] = set()
    out = []
    for row in [*shared_rows, *global_rows]:
        key = (int(row["layer"]), int(row["expert"]))
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def route_rows(trace: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for step_i, gen in enumerate(trace.get("generated", []), start=1):
        token_text = gen.get("text", "")
        for route in gen.get("last_token_routes", []):
            layer = int(route["layer"])
            experts = [int(e) for e in route.get("top_experts", [])]
            weights = [float(w) for w in route.get("weights", [])]
            for rank, (expert, weight) in enumerate(zip(experts, weights)):
                rows.append({
                    "step": step_i,
                    "text": token_text,
                    "layer": layer,
                    "expert": expert,
                    "weight": weight,
                    "top1": rank == 0,
                })
    return rows


def build_slot_stats(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    slots: dict[tuple[int, int], dict[str, Any]] = {}
    for row in rows:
        key = (row["layer"], row["expert"])
        slot = slots.setdefault(key, {
            "layer": row["layer"],
            "expert": row["expert"],
            "uses": 0,
            "summed_weight": 0.0,
            "max_weight": 0.0,
            "first_step": row["step"],
            "last_step": row["step"],
            "top1_uses": 0,
            "tokens": [],
        })
        slot["uses"] += 1
        slot["summed_weight"] += row["weight"]
        slot["max_weight"] = max(slot["max_weight"], row["weight"])
        slot["first_step"] = min(slot["first_step"], row["step"])
        slot["last_step"] = max(slot["last_step"], row["step"])
        slot["top1_uses"] += 1 if row["top1"] else 0
        slot["tokens"].append(row["text"])
    return [slot_row(row) for row in slots.values()]


def mass_share(values: list[float], n: int) -> float:
    total = sum(values)
    return 0.0 if total == 0.0 else sum(sorted(values, reverse=True)[:n]) / total


def layer_stats(slots: list[dict[str, Any]], topn: int) -> list[dict[str, Any]]:
    by_layer: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for slot in slots:
        by_layer[int(slot["layer"])].append(slot)

    out = []
    for layer in sorted(by_layer):
        layer_slots = by_layer[layer]
        weights = [float(s["summed_weight"]) for s in layer_slots]
        total = sum(weights)
        hhi = sum((w / total) ** 2 for w in weights) if total else 0.0
        top = sorted(layer_slots, key=lambda s: (-float(s["summed_weight"]), int(s["expert"])))[:topn]
        out.append({
            "layer": layer,
            "uses": sum(int(s["uses"]) for s in layer_slots),
            "unique_slots": len(layer_slots),
            "summed_weight": total,
            "effective_mass_experts": 1.0 / hhi if hhi else 0.0,
            "top1_count": sum(int(s["top1_uses"]) for s in layer_slots),
            "top1_mass": sum(float(s["summed_weight"]) for s in layer_slots if int(s["top1_uses"]) > 0),
            "top8_mass_share": mass_share(weights, 8),
            "top16_mass_share": mass_share(weights, 16),
            "top_slots_by_mass": [compact_slot_row(s) for s in top],
        })
    return out


def step_mass(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_step: dict[int, dict[str, Any]] = {}
    for row in rows:
        step = int(row["step"])
        item = by_step.setdefault(step, {"step": step, "text": row["text"], "summed_route_weight": 0.0})
        item["summed_route_weight"] += float(row["weight"])
    return [by_step[step] for step in sorted(by_step)]


def build(trace_path: str, low_weight: float, late_min_layer: int, topn: int, resident: set[tuple[int, int]] | None = None, q4_bytes_per_expert: int = DEFAULT_Q4_BYTES_PER_EXPERT) -> dict[str, Any]:
    resident = resident or set()
    trace = load_json(trace_path)
    rows = route_rows(trace)
    slots = annotate_resident(build_slot_stats(rows), resident)
    layers = layer_stats(slots, topn)
    single = [s for s in slots if int(s["uses"]) == 1]
    low_single = [s for s in single if float(s["summed_weight"]) < low_weight]
    late_low_single = [s for s in low_single if int(s["layer"]) >= late_min_layer]

    generated = [
        {"step": i, "text": row.get("text", ""), "token_id": row.get("token_id")}
        for i, row in enumerate(trace.get("generated", []), start=1)
    ]
    totals = {
        "generated_count": len(generated),
        "route_uses": len(rows),
        "unique_layer_expert_slots": len(slots),
        "single_use_slots": len(single),
        "reused_slots": len(slots) - len(single),
        "single_use_low_weight_lt": low_weight,
        "single_use_low_weight_count": len(low_single),
        "late_min_layer": late_min_layer,
        "late_single_use_low_weight_count": len(late_low_single),
        "max_reuse_count": max((int(s["uses"]) for s in slots), default=0),
        "max_summed_weight": max((float(s["summed_weight"]) for s in slots), default=0.0),
    }
    if low_weight == 0.10 and late_min_layer == 24:
        totals["single_use_low_weight_lt_0_10"] = len(low_single)
        totals["late_single_use_low_weight_lt_0_10_layers_24_39"] = len(late_low_single)
    cov = coverage(slots, resident, q4_bytes_per_expert)
    missing_slots = [s for s in slots if s.get("resident") is False]
    if cov:
        totals["pack_coverage"] = cov

    doc = {
        "kind": "qwen_route_hotspots",
        "trace": trace_path,
        "generated_suffix": "".join(row["text"] for row in generated),
        "generated_tokens": generated,
        "totals": totals,
        "top_slots_by_uses": sorted(slots, key=lambda s: (-int(s["uses"]), -float(s["summed_weight"]), int(s["layer"]), int(s["expert"])))[:topn],
        "top_slots_by_summed_weight": sorted(slots, key=lambda s: (-float(s["summed_weight"]), -int(s["uses"]), int(s["layer"]), int(s["expert"])))[:topn],
        "top_layers_by_unique_slots": sorted(layers, key=lambda r: (-int(r["unique_slots"]), int(r["layer"])))[:topn],
        "top_layers_by_effective_mass_experts": sorted(layers, key=lambda r: (-float(r["effective_mass_experts"]), int(r["layer"])))[:topn],
        "layers": layers,
        "step_mass": step_mass(rows),
        "single_use_low_weight_examples": sorted(low_single, key=lambda s: (float(s["summed_weight"]), int(s["layer"]), int(s["expert"])))[:topn],
        "late_single_use_low_weight_examples": sorted(late_low_single, key=lambda s: (float(s["summed_weight"]), int(s["layer"]), int(s["expert"])))[:topn],
        "interpretation": "Route-use analysis for generated-token feedback only. Repeated/high-mass slots are exact-cache or prefetch candidates; low-weight single-use slots are post-use eviction candidates, not safe pre-use pruning without a fidelity rerun.",
    }
    if cov:
        missing_by_mass = sorted(
            missing_slots,
            key=lambda s: (-float(s["summed_weight"]), -int(s["uses"]), int(s["layer"]), int(s["expert"])),
        )
        doc["top_missing_slots_by_summed_weight"] = missing_by_mass[:topn]
        doc["top_missing_slots_by_uses"] = sorted(
            missing_slots,
            key=lambda s: (-int(s["uses"]), -float(s["summed_weight"]), int(s["layer"]), int(s["expert"])),
        )[:topn]
        doc["global_top_missing_slots_by_mass"] = prefetch_rows(missing_by_mass)
        doc["global_top_missing_slots_policy"] = "single-trace missing slots sorted by summed route weight; consumable by q4-prefetch-profile"
        doc["source_fallback_budget_ladder"] = missing_budget_ladder(missing_slots, q4_bytes_per_expert)
    return doc


def compact_trace(doc: dict[str, Any], topn: int) -> dict[str, Any]:
    return {
        "trace": doc["trace"],
        "generated_suffix": doc["generated_suffix"],
        "totals": doc["totals"],
        "top_slots_by_uses": doc["top_slots_by_uses"][:topn],
        "top_slots_by_summed_weight": doc["top_slots_by_summed_weight"][:topn],
    }


def build_many(trace_paths: list[str], low_weight: float, late_min_layer: int, topn: int, pack: str | None = None, q4_bytes_per_expert: int = DEFAULT_Q4_BYTES_PER_EXPERT) -> dict[str, Any]:
    resident = resident_slots(pack)
    if len(trace_paths) == 1:
        doc = build(trace_paths[0], low_weight, late_min_layer, topn, resident, q4_bytes_per_expert)
        if pack:
            doc["pack"] = pack
            doc["q4_bytes_per_expert"] = q4_bytes_per_expert
        return doc

    docs = [build(path, low_weight, late_min_layer, topn, resident, q4_bytes_per_expert) for path in trace_paths]
    merged: dict[tuple[int, int], dict[str, Any]] = {}
    for doc in docs:
        trace_name = doc["trace"]
        trace = load_json(trace_name)
        for slot in annotate_resident(build_slot_stats(route_rows(trace)), resident):
            key = (int(slot["layer"]), int(slot["expert"]))
            row = merged.setdefault(key, {
                "layer": key[0],
                "expert": key[1],
                "uses": 0,
                "summed_weight": 0.0,
                "max_weight": 0.0,
                "top1_uses": 0,
                "trace_count": 0,
                "traces": [],
            })
            row["uses"] += int(slot["uses"])
            row["summed_weight"] += float(slot["summed_weight"])
            row["max_weight"] = max(float(row["max_weight"]), float(slot["max_weight"]))
            row["top1_uses"] += int(slot["top1_uses"])
            row["trace_count"] += 1
            row["traces"].append(trace_name)
            if "resident" in slot:
                row["resident"] = bool(slot["resident"])

    slots = list(merged.values())
    shared = [s for s in slots if int(s["trace_count"]) == len(trace_paths)]
    missing_slots = [s for s in slots if s.get("resident") is False]
    missing_shared = [s for s in shared if s.get("resident") is False]
    missing_shared_by_mass = sorted(
        missing_shared,
        key=lambda s: (-float(s["summed_weight"]), -int(s["uses"]), int(s["layer"]), int(s["expert"])),
    )
    missing_global_by_mass = sorted(
        missing_slots,
        key=lambda s: (-float(s["summed_weight"]), -int(s["trace_count"]), int(s["layer"]), int(s["expert"])),
    )
    by_layer: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for slot in shared:
        by_layer[int(slot["layer"])].append(slot)

    cov_union = coverage(slots, resident, q4_bytes_per_expert)
    cov_shared = coverage(shared, resident, q4_bytes_per_expert)
    totals = {
        "trace_count": len(trace_paths),
        "route_uses": sum(int(doc["totals"]["route_uses"]) for doc in docs),
        "generated_count": sum(int(doc["totals"]["generated_count"]) for doc in docs),
        "unique_layer_expert_slots_union": len(slots),
        "shared_slots_all_traces": len(shared),
        "shared_slots_low_weight_lt": low_weight,
        "shared_slots_late_min_layer": late_min_layer,
    }
    if cov_union:
        totals["pack_coverage_union"] = cov_union
        totals["pack_coverage_shared"] = cov_shared

    doc = {
        "kind": "qwen_route_hotspots_cross_trace",
        "pack": pack,
        "q4_bytes_per_expert": q4_bytes_per_expert,
        "traces": [compact_trace(doc, topn) for doc in docs],
        "totals": totals,
        "top_shared_slots_by_summed_weight": sorted(
            shared,
            key=lambda s: (-float(s["summed_weight"]), -int(s["uses"]), int(s["layer"]), int(s["expert"])),
        )[:topn],
        "top_missing_shared_slots_by_summed_weight": missing_shared_by_mass[:topn],
        "top_global_slots_by_summed_weight": sorted(
            slots,
            key=lambda s: (-float(s["summed_weight"]), -int(s["trace_count"]), int(s["layer"]), int(s["expert"])),
        )[:topn],
        "top_missing_global_slots_by_summed_weight": missing_global_by_mass[:topn],
        "global_top_missing_slots_by_mass": prefetch_rows(shared_first_rows(missing_shared_by_mass, missing_global_by_mass)),
        "global_top_missing_slots_policy": "shared-missing-first, then remaining union misses; consumable by q4-prefetch-profile",
        "top_global_slots_by_uses": sorted(
            slots,
            key=lambda s: (-int(s["uses"]), -float(s["summed_weight"]), int(s["layer"]), int(s["expert"])),
        )[:topn],
        "top_layers_by_shared_slots": sorted(
            (
                {
                    "layer": layer,
                    "shared_slots": len(layer_slots),
                    "summed_weight": sum(float(s["summed_weight"]) for s in layer_slots),
                }
                for layer, layer_slots in by_layer.items()
            ),
            key=lambda r: (-int(r["shared_slots"]), int(r["layer"])),
        )[:topn],
        "interpretation": "Cross-trace route-use analysis only. Slots shared across traces are better cache/prefetch candidates than single-trace hotspots, but still not pruning candidates without sparse-fidelity reruns.",
    }
    if cov_union:
        doc["source_fallback_budget_ladder_union"] = missing_budget_ladder(missing_slots, q4_bytes_per_expert)
        doc["source_fallback_budget_ladder_shared"] = missing_budget_ladder(missing_shared, q4_bytes_per_expert)
    return doc


def build_benchmark_last_token(path: str, topn: int, pack: str | None = None, q4_bytes_per_expert: int = DEFAULT_Q4_BYTES_PER_EXPERT) -> dict[str, Any]:
    bench = load_json(path)
    resident = resident_slots(pack)
    per_case = []
    merged: dict[tuple[int, int], dict[str, Any]] = {}
    case_slots: dict[str, set[tuple[int, int]]] = {}
    for row in bench.get("rows", []):
        name = row.get("name") or row.get("case") or row.get("prompt", "")
        weights = (row.get("last_token_route_summary") or {}).get("layer_expert_weights") or []
        slots = set()
        for item in weights:
            key = (int(item["layer"]), int(item["expert"]))
            slots.add(key)
            slot = merged.setdefault(key, {
                "layer": key[0],
                "expert": key[1],
                "uses": 0,
                "summed_weight": 0.0,
                "max_weight": 0.0,
                "trace_count": 0,
                "traces": [],
                "resident": key in resident if resident else None,
            })
            slot["uses"] += 1
            slot["summed_weight"] += float(item.get("weight", 0.0))
            slot["max_weight"] = max(float(slot["max_weight"]), float(item.get("weight", 0.0)))
            slot["trace_count"] += 1
            slot["traces"].append(name)
        case_slots[name] = slots
        per_case.append({
            "case": name,
            "prompt": row.get("prompt"),
            "generated_count": row.get("generated_count"),
            "generated_suffix": row.get("generated_suffix"),
            "unique_last_token_slots": len(slots),
            "extension_pack": row.get("extension_pack"),
            "max_rss_bytes": row.get("max_rss_bytes"),
        })

    slots = list(merged.values())
    shared = [s for s in slots if int(s["trace_count"]) == len(case_slots)]
    missing = [s for s in slots if s.get("resident") is False]
    pairwise = []
    names = list(case_slots)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            left, right = case_slots[a], case_slots[b]
            both = len(left & right)
            pairwise.append({
                "a": a,
                "b": b,
                "intersection": both,
                "union": len(left | right),
                "jaccard": both / max(len(left | right), 1),
            })
    totals = {
        "case_count": len(case_slots),
        "last_token_slots_per_case": 320,
        "unique_layer_expert_slots_union": len(slots),
        "shared_slots_all_cases": len(shared),
        "union_q4_bytes": len(slots) * q4_bytes_per_expert,
        "union_q4_mib": len(slots) * q4_bytes_per_expert / (1024 * 1024),
    }
    cov = coverage(slots, resident, q4_bytes_per_expert)
    if cov:
        totals["pack_coverage_union"] = cov
    return {
        "kind": "qwen_benchmark_last_token_route_overlap",
        "benchmark": path,
        "pack": pack,
        "q4_bytes_per_expert": q4_bytes_per_expert,
        "totals": totals,
        "cases": per_case,
        "top_global_slots_by_trace_count": sorted(slots, key=lambda s: (-int(s["trace_count"]), -float(s["summed_weight"]), int(s["layer"]), int(s["expert"])))[:topn],
        "top_global_slots_by_summed_weight": sorted(slots, key=lambda s: (-float(s["summed_weight"]), -int(s["trace_count"]), int(s["layer"]), int(s["expert"])))[:topn],
        "top_shared_slots_by_summed_weight": sorted(shared, key=lambda s: (-float(s["summed_weight"]), int(s["layer"]), int(s["expert"])))[:topn],
        "top_missing_slots_by_summed_weight": sorted(missing, key=lambda s: (-float(s["summed_weight"]), -int(s["trace_count"]), int(s["layer"]), int(s["expert"])))[:topn],
        "pairwise_overlaps": sorted(pairwise, key=lambda r: (-float(r["jaccard"]), r["a"], r["b"])),
        "interpretation": "Last generated-token route overlap only. Useful for cache anchors and prompt-sensitivity inspection; not full trace coverage and not pruning/compression evidence.",
    }


def self_test() -> None:
    trace = {
        "generated": [
            {"text": "a", "token_id": 1, "last_token_routes": [{"layer": 0, "top_experts": [1, 2], "weights": [0.75, 0.25]}]},
            {"text": "b", "token_id": 2, "last_token_routes": [{"layer": 0, "top_experts": [1, 3], "weights": [0.5, 0.5]}]},
        ]
    }
    rows = route_rows(trace)
    slots = build_slot_stats(rows)
    layers = layer_stats(slots, 3)
    assert len(rows) == 4
    assert len(slots) == 3
    assert layers[0]["unique_slots"] == 3
    assert layers[0]["top_slots_by_mass"][0]["expert"] == 1
    assert step_mass(rows)[0]["summed_route_weight"] == 1.0
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        trace_path = os.path.join(d, "trace.json")
        pack_path = os.path.join(d, "manifest.json")
        with open(trace_path, "w", encoding="utf-8") as f:
            json.dump(trace, f)
        with open(pack_path, "w", encoding="utf-8") as f:
            json.dump({"layers": {"0": {"experts": [1]}}}, f)
        bench_path = os.path.join(d, "bench.json")
        with open(bench_path, "w", encoding="utf-8") as f:
            json.dump({"rows": [
                {"name": "a", "prompt": "a", "generated_count": 1, "last_token_route_summary": {"layer_expert_weights": [{"layer": 0, "expert": 1, "weight": 0.7}, {"layer": 0, "expert": 2, "weight": 0.3}]}},
                {"name": "b", "prompt": "b", "generated_count": 1, "last_token_route_summary": {"layer_expert_weights": [{"layer": 0, "expert": 1, "weight": 0.6}, {"layer": 1, "expert": 3, "weight": 0.4}]}},
            ]}, f)
        out = build(trace_path, 0.3, 0, 5)
        one = build_many([trace_path], 0.3, 0, 5, pack_path, q4_bytes_per_expert=10)
        both = build_many([trace_path, trace_path], 0.3, 0, 5)
        covered = build_many([trace_path, trace_path], 0.3, 0, 5, pack_path, q4_bytes_per_expert=10)
        bench = build_benchmark_last_token(bench_path, 5, pack_path, q4_bytes_per_expert=10)
    assert out["totals"]["single_use_slots"] == 2
    assert out["totals"]["single_use_low_weight_count"] == 1
    assert out["top_slots_by_uses"][0]["expert"] == 1
    assert one["totals"]["pack_coverage"]["missing_slots"] == 2
    assert one["source_fallback_budget_ladder"]["missing_route_uses"] == 2
    assert one["source_fallback_budget_ladder"]["budgets"][0]["slots"] == 2
    assert one["top_missing_slots_by_summed_weight"][0]["expert"] == 3
    assert one["global_top_missing_slots_policy"].startswith("single-trace")
    assert one["global_top_missing_slots_by_mass"][0]["expert"] == 3
    assert both["totals"]["trace_count"] == 2
    assert both["totals"]["shared_slots_all_traces"] == 3
    assert both["top_shared_slots_by_summed_weight"][0]["expert"] == 1
    assert covered["totals"]["pack_coverage_union"]["resident_slots"] == 1
    assert covered["totals"]["pack_coverage_union"]["missing_q4_bytes"] == 20
    assert covered["source_fallback_budget_ladder_union"]["missing_slots"] == 2
    assert covered["source_fallback_budget_ladder_shared"]["missing_slots"] == 2
    assert covered["global_top_missing_slots_policy"].startswith("shared-missing-first")
    assert len(covered["global_top_missing_slots_by_mass"]) == 2
    assert covered["global_top_missing_slots_by_mass"][0]["expert"] == 3
    assert covered["global_top_missing_slots_by_mass"][0]["mass"] == 1.0
    assert bench["totals"]["unique_layer_expert_slots_union"] == 3
    assert bench["totals"]["shared_slots_all_cases"] == 1
    assert bench["totals"]["pack_coverage_union"]["missing_slots"] == 2
    assert bench["pairwise_overlaps"][0]["intersection"] == 1
    print("self-test passed")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--trace", action="append", default=[])
    p.add_argument("--benchmark-last-token", default="")
    p.add_argument("--pack")
    p.add_argument("--q4-bytes-per-expert", type=int, default=DEFAULT_Q4_BYTES_PER_EXPERT)
    p.add_argument("--out")
    p.add_argument("--topn", type=int, default=10)
    p.add_argument("--low-weight", type=float, default=0.10)
    p.add_argument("--late-min-layer", type=int, default=24)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if args.benchmark_last_token:
        doc = build_benchmark_last_token(args.benchmark_last_token, args.topn, args.pack, args.q4_bytes_per_expert)
    else:
        if not args.trace:
            p.error("--trace or --benchmark-last-token is required unless --self-test is used")
        doc = build_many(args.trace, args.low_weight, args.late_min_layer, args.topn, args.pack, args.q4_bytes_per_expert)
    text = json.dumps(doc, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
