#!/usr/bin/env python3
"""Estimate exact decode expert-cache growth from generation route traces."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

from qwen_current_status import compression_gate


DEFAULT_Q4_BYTES_PER_EXPERT = 1_769_472


def load_json(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def manifest_path(pack: str) -> str:
    return os.path.join(pack, "routed-pack-manifest.json") if os.path.isdir(pack) else pack


def resident_slots(manifest: dict[str, Any]) -> set[tuple[int, int]]:
    return {
        (int(layer), int(expert))
        for layer, doc in manifest.get("layers", {}).items()
        for expert in doc.get("experts", [])
    }


def route_slots(row: dict[str, Any]) -> set[tuple[int, int]]:
    return {
        (int(route["layer"]), int(expert))
        for route in row.get("last_token_routes", [])
        for expert in route.get("top_experts", [])
    }


def route_weight_map(row: dict[str, Any]) -> dict[tuple[int, int], float]:
    weights: dict[tuple[int, int], float] = {}
    for route in row.get("last_token_routes", []):
        layer = int(route["layer"])
        experts = route.get("top_experts", [])
        route_weights = route.get("weights", [0.0] * len(experts))
        for expert, weight in zip(experts, route_weights):
            slot = (layer, int(expert))
            weights[slot] = weights.get(slot, 0.0) + float(weight)
    return weights


def layer_rows(
    slots: set[tuple[int, int]],
    missing: set[tuple[int, int]],
    q4_bytes_per_expert: int,
    weight_by_slot: dict[tuple[int, int], float],
) -> list[dict[str, Any]]:
    layers = sorted({layer for layer, _expert in slots} | {layer for layer, _expert in missing})
    rows = []
    for layer in layers:
        selected = sorted(expert for slot_layer, expert in slots if slot_layer == layer)
        layer_missing = sorted(expert for slot_layer, expert in missing if slot_layer == layer)
        selected_weight_sum = sum(weight_by_slot.get((layer, expert), 0.0) for expert in selected)
        missing_weight_sum = sum(weight_by_slot.get((layer, expert), 0.0) for expert in layer_missing)
        rows.append({
            "layer": layer,
            "selected_slots": len(selected),
            "missing_slots": len(layer_missing),
            "missing_q4_bytes": len(layer_missing) * q4_bytes_per_expert,
            "selected_weight_sum": selected_weight_sum,
            "missing_weight_sum": missing_weight_sum,
            "selected_experts": selected,
            "missing_experts": layer_missing,
        })
    return rows


def skippable_slots(missing: set[tuple[int, int]], weights: dict[tuple[int, int], float], min_weight: float, min_layer: int) -> set[tuple[int, int]]:
    if min_weight <= 0.0:
        return set()
    return {slot for slot in missing if slot[0] >= min_layer and weights.get(slot, 0.0) < min_weight}


def estimate_trace(trace_path: str, manifest: dict[str, Any], q4_bytes_per_expert: int, missing_min_weight: float = 0.0, missing_min_layer: int = 0) -> dict[str, Any]:
    trace = load_json(trace_path)
    resident = resident_slots(manifest)
    cumulative_selected: set[tuple[int, int]] = set()
    cumulative_missing: set[tuple[int, int]] = set()
    cumulative_required_missing: set[tuple[int, int]] = set()
    cumulative_skipped_missing: set[tuple[int, int]] = set()
    cumulative_weight_by_slot: dict[tuple[int, int], float] = {}
    previous_selected: set[tuple[int, int]] = set()
    previous_missing: set[tuple[int, int]] = set()
    steps = []

    for step_i, row in enumerate(trace.get("generated", []), start=1):
        weights = route_weight_map(row)
        selected = set(weights) or route_slots(row)
        missing = selected - resident
        skipped_missing = skippable_slots(missing, weights, missing_min_weight, missing_min_layer)
        required_missing = missing - skipped_missing
        new_selected = selected - cumulative_selected
        new_missing = missing - cumulative_missing
        new_required_missing = required_missing - cumulative_required_missing
        selected_union = selected | previous_selected
        missing_union = missing | previous_missing
        cumulative_selected |= selected
        cumulative_missing |= missing
        cumulative_required_missing |= required_missing
        cumulative_skipped_missing |= skipped_missing
        for slot, weight in weights.items():
            cumulative_weight_by_slot[slot] = cumulative_weight_by_slot.get(slot, 0.0) + weight
        steps.append({
            "step": step_i,
            "token_text": row.get("text"),
            "selected_slots": len(selected),
            "new_selected_slots": len(new_selected),
            "cumulative_selected_slots": len(cumulative_selected),
            "missing_slots": len(missing),
            "new_missing_slots": len(new_missing),
            "cumulative_missing_slots": len(cumulative_missing),
            "cumulative_q4_bytes": len(cumulative_missing) * q4_bytes_per_expert,
            "skipped_missing_slots": len(skipped_missing),
            "required_missing_slots": len(required_missing),
            "new_required_missing_slots": len(new_required_missing),
            "cumulative_required_missing_slots": len(cumulative_required_missing),
            "cumulative_required_q4_bytes": len(cumulative_required_missing) * q4_bytes_per_expert,
            "missing_weight_sum": sum(weights.get(slot, 0.0) for slot in missing),
            "new_missing_weight_sum": sum(weights.get(slot, 0.0) for slot in new_missing),
            "skipped_missing_weight_sum": sum(weights.get(slot, 0.0) for slot in skipped_missing),
            "required_missing_weight_sum": sum(weights.get(slot, 0.0) for slot in required_missing),
            "cumulative_missing_weight_sum": sum(cumulative_weight_by_slot.get(slot, 0.0) for slot in cumulative_missing),
            "selected_jaccard_vs_previous": None if step_i == 1 else len(selected & previous_selected) / max(len(selected_union), 1),
            "missing_jaccard_vs_previous": None if step_i == 1 else len(missing & previous_missing) / max(len(missing_union), 1),
        })
        previous_selected = selected
        previous_missing = missing

    return {
        "trace": trace_path,
        "prompt": trace.get("prompt"),
        "text": trace.get("text"),
        "rmsnorm_mode": trace.get("rmsnorm_mode"),
        "load_missing_experts": trace.get("load_missing_experts"),
        "steps": steps,
        "layers": layer_rows(cumulative_selected, cumulative_missing, q4_bytes_per_expert, cumulative_weight_by_slot),
        "top_missing_layers": sorted(
            (
                {
                    "layer": row["layer"],
                    "missing_slots": row["missing_slots"],
                    "missing_q4_bytes": row["missing_q4_bytes"],
                    "missing_weight_sum": row["missing_weight_sum"],
                }
                for row in layer_rows(cumulative_selected, cumulative_missing, q4_bytes_per_expert, cumulative_weight_by_slot)
                if row["missing_slots"]
            ),
            key=lambda row: (-row["missing_slots"], row["layer"]),
        )[:10],
        "top_missing_weight_layers": sorted(
            (
                {
                    "layer": row["layer"],
                    "missing_slots": row["missing_slots"],
                    "missing_q4_bytes": row["missing_q4_bytes"],
                    "missing_weight_sum": row["missing_weight_sum"],
                }
                for row in layer_rows(cumulative_selected, cumulative_missing, q4_bytes_per_expert, cumulative_weight_by_slot)
                if row["missing_slots"]
            ),
            key=lambda row: (-row["missing_weight_sum"], row["layer"]),
        )[:10],
        "totals": {
            "generated_tokens": len(steps),
            "cumulative_selected_slots": len(cumulative_selected),
            "cumulative_missing_slots": len(cumulative_missing),
            "cumulative_q4_bytes": len(cumulative_missing) * q4_bytes_per_expert,
            "cumulative_required_missing_slots": len(cumulative_required_missing),
            "cumulative_required_q4_bytes": len(cumulative_required_missing) * q4_bytes_per_expert,
            "cumulative_skipped_missing_slots": len(cumulative_skipped_missing),
            "cumulative_skipped_q4_bytes": len(cumulative_skipped_missing) * q4_bytes_per_expert,
            "cumulative_missing_weight_sum": sum(cumulative_weight_by_slot.get(slot, 0.0) for slot in cumulative_missing),
        },
    }


def build(pack: str, traces: list[str], q4_bytes_per_expert: int, missing_min_weight: float = 0.0, missing_min_layer: int = 0) -> dict[str, Any]:
    manifest_file = manifest_path(pack)
    manifest = load_json(manifest_file)
    return {
        "kind": "qwen_decode_cache_estimate",
        "pack": pack,
        "pack_manifest": manifest_file,
        "q4_bytes_per_expert": q4_bytes_per_expert,
        "missing_min_weight": missing_min_weight,
        "missing_min_layer": missing_min_layer,
        "traces": [estimate_trace(trace, manifest, q4_bytes_per_expert, missing_min_weight, missing_min_layer) for trace in traces],
    }


def is_compression_candidate(args) -> bool:
    return args.missing_min_weight > 0.0


def self_test() -> None:
    manifest = {"layers": {"0": {"experts": [1]}, "1": {"experts": [2]}}}
    trace = {
        "generated": [
            {"text": "a", "last_token_routes": [{"layer": 0, "top_experts": [1, 3], "weights": [0.7, 0.3]}, {"layer": 1, "top_experts": [2, 4], "weights": [0.8, 0.2]}]},
            {"text": "b", "last_token_routes": [{"layer": 0, "top_experts": [3, 5], "weights": [0.4, 0.6]}, {"layer": 1, "top_experts": [2, 4], "weights": [0.9, 0.1]}]},
        ]
    }
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        mp = os.path.join(d, "manifest.json")
        tp = os.path.join(d, "trace.json")
        with open(mp, "w", encoding="utf-8") as f:
            json.dump(manifest, f)
        with open(tp, "w", encoding="utf-8") as f:
            json.dump(trace, f)
        out = build(mp, [tp], 10)
        skipped = build(mp, [tp], 10, 0.25, 0)
    steps = out["traces"][0]["steps"]
    assert steps[0]["missing_slots"] == 2
    assert steps[1]["new_missing_slots"] == 1
    assert out["traces"][0]["totals"]["cumulative_q4_bytes"] == 30
    assert abs(out["traces"][0]["totals"]["cumulative_missing_weight_sum"] - 1.6) < 1e-6
    assert out["traces"][0]["top_missing_layers"][0]["missing_slots"] == 2
    assert out["traces"][0]["top_missing_weight_layers"][0]["layer"] == 0
    assert out["traces"][0]["layers"][0]["selected_slots"] == 3
    assert skipped["traces"][0]["steps"][0]["skipped_missing_slots"] == 1
    assert skipped["traces"][0]["totals"]["cumulative_required_missing_slots"] == 2
    class Args:
        missing_min_weight = 0.0
    assert not is_compression_candidate(Args)
    Args.missing_min_weight = 0.1
    assert is_compression_candidate(Args)
    print("self-test passed")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--pack", required=False)
    p.add_argument("--trace", action="append", default=[])
    p.add_argument("--q4-bytes-per-expert", type=int, default=DEFAULT_Q4_BYTES_PER_EXPERT)
    p.add_argument("--missing-min-weight", type=float, default=0.0)
    p.add_argument("--missing-min-layer", type=int, default=0)
    p.add_argument("--allow-untrusted-compression", action="store_true")
    p.add_argument("--local-dir", default="", help="Only needed to gate --missing-min-weight skip estimates.")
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
    if not args.pack or not args.trace:
        p.error("--pack and at least one --trace are required unless --self-test is used")
    gate = None
    if is_compression_candidate(args) and not args.allow_untrusted_compression:
        if not args.local_dir:
            p.error("--local-dir is required for --missing-min-weight unless --allow-untrusted-compression is used")
        gate = compression_gate(args.golden_dir, args.source_vs_golden, args.official_cache_parity, args.golden_sanity, args.local_dir)
        if not gate["compression_allowed"]:
            raise SystemExit("compression-like decode cache estimate is frozen: " + json.dumps(gate, sort_keys=True))
    doc = build(args.pack, args.trace, args.q4_bytes_per_expert, args.missing_min_weight, args.missing_min_layer)
    doc["compression_candidate"] = is_compression_candidate(args)
    doc["allow_untrusted_compression"] = args.allow_untrusted_compression
    if gate is not None:
        doc["compression_gate"] = gate
    text = json.dumps(doc, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
