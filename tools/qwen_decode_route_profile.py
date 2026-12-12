#!/usr/bin/env python3
"""Summarize routed experts from greedy decode route traces."""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Any


def load_json(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def manifest_path(pack: str) -> str:
    return os.path.join(pack, "routed-pack-manifest.json") if os.path.isdir(pack) else pack


def resident_by_layer(pack: str | None) -> dict[int, set[int]]:
    if not pack:
        return {}
    manifest = load_json(manifest_path(pack))
    return {
        int(layer): {int(e) for e in row.get("experts", [])}
        for layer, row in manifest.get("layers", {}).items()
    }


def entropy(weights: list[float]) -> float:
    return -sum(w * math.log(max(w, 1e-30)) for w in weights)


def coverage_counts(mass: dict[int, float], thresholds: tuple[float, ...] = (0.9, 0.95, 0.99)) -> dict[str, int]:
    total = sum(mass.values()) or 1.0
    running = 0.0
    out = {}
    items = sorted(mass.items(), key=lambda kv: (-kv[1], kv[0]))
    for threshold in thresholds:
        running = 0.0
        count = 0
        for _expert, value in items:
            running += value
            count += 1
            if running / total >= threshold:
                break
        out[f"top_mass_{int(threshold * 100)}_expert_count"] = count
    return out


def coverage_experts(mass: dict[int, float], threshold: float) -> list[int]:
    total = sum(mass.values()) or 1.0
    running = 0.0
    out = []
    for expert, value in sorted(mass.items(), key=lambda kv: (-kv[1], kv[0])):
        running += value
        out.append(expert)
        if running / total >= threshold:
            break
    return out


def route_rows(trace: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for step, gen in enumerate(trace.get("generated", []), start=1):
        for route in gen.get("last_token_routes", []):
            experts = [int(e) for e in route.get("top_experts", [])]
            weights = [float(w) for w in route.get("weights", [])]
            if experts and weights:
                rows.append({
                    "step": step,
                    "token_text": gen.get("text", ""),
                    "layer": int(route["layer"]),
                    "experts": experts,
                    "weights": weights,
                })
    return rows


def layer_profile(rows: list[dict[str, Any]], resident: dict[int, set[int]], topn: int) -> list[dict[str, Any]]:
    by_layer: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        by_layer.setdefault(row["layer"], []).append(row)

    out = []
    for layer in sorted(by_layer):
        routes = by_layer[layer]
        freq: dict[int, int] = {}
        mass: dict[int, float] = {}
        top1: dict[int, int] = {}
        previous: set[int] | None = None
        jaccards = []
        for route in routes:
            current = set(route["experts"])
            if previous is not None:
                jaccards.append(len(current & previous) / max(len(current | previous), 1))
            previous = current
            if route["experts"]:
                top1[route["experts"][0]] = top1.get(route["experts"][0], 0) + 1
            for expert, weight in zip(route["experts"], route["weights"]):
                freq[expert] = freq.get(expert, 0) + 1
                mass[expert] = mass.get(expert, 0.0) + weight
        total_mass = sum(mass.values()) or 1.0
        probs = [m / total_mass for m in mass.values()]
        hhi = sum(p * p for p in probs)
        resident_set = resident.get(layer, set())
        missing = set(mass) - resident_set if resident_set else set()
        row = {
            "layer": layer,
            "tokens": len(routes),
            "calls": sum(freq.values()),
            "unique_experts": len(freq),
            "effective_mass_experts": 1.0 / max(hhi, 1e-12),
            "avg_route_entropy": sum(entropy(r["weights"]) for r in routes) / len(routes),
            "avg_jaccard_vs_previous_token": sum(jaccards) / len(jaccards) if jaccards else None,
            "resident_unique_experts": len(set(mass) & resident_set) if resident_set else None,
            "missing_unique_experts": len(missing) if resident_set else None,
            "missing_mass": sum(mass[e] for e in missing) if resident_set else None,
            "top_by_mass": [
                {"expert": e, "mass": mass[e], "freq": freq[e], "top1_count": top1.get(e, 0)}
                for e in sorted(mass, key=lambda k: (-mass[k], k))[:topn]
            ],
            "keep_top_mass_90": coverage_experts(mass, 0.90),
            "keep_top_mass_95": coverage_experts(mass, 0.95),
            "keep_top_mass_99": coverage_experts(mass, 0.99),
        }
        row.update(coverage_counts(mass))
        if resident_set:
            missing_mass = {e: mass[e] for e in missing}
            row.update({f"missing_{k}": v for k, v in coverage_counts(missing_mass).items()})
            row["top_missing_by_mass"] = [
                {"expert": e, "mass": missing_mass[e], "freq": freq[e], "top1_count": top1.get(e, 0)}
                for e in sorted(missing_mass, key=lambda k: (-missing_mass[k], k))[:topn]
            ]
        out.append(row)
    return out


def top_missing_slots(layers: list[dict[str, Any]], topn: int) -> list[dict[str, Any]]:
    slots = []
    for row in layers:
        layer = int(row["layer"])
        for item in row.get("top_missing_by_mass", []):
            slots.append({
                "layer": layer,
                "expert": int(item["expert"]),
                "mass": float(item["mass"]),
                "freq": int(item["freq"]),
                "top1_count": int(item.get("top1_count", 0)),
            })
    return sorted(slots, key=lambda r: (-r["mass"], r["layer"], r["expert"]))[:topn]


def merge_missing_slots(docs: list[dict[str, Any]], topn: int) -> list[dict[str, Any]]:
    merged: dict[tuple[int, int], dict[str, Any]] = {}
    for doc in docs:
        for row in doc.get("top_missing_slots_by_mass", []):
            key = (int(row["layer"]), int(row["expert"]))
            slot = merged.setdefault(key, {"layer": key[0], "expert": key[1], "mass": 0.0, "freq": 0, "top1_count": 0, "traces": 0})
            slot["mass"] += float(row["mass"])
            slot["freq"] += int(row["freq"])
            slot["top1_count"] += int(row.get("top1_count", 0))
            slot["traces"] += 1
    return sorted(merged.values(), key=lambda r: (-r["mass"], -r["traces"], r["layer"], r["expert"]))[:topn]


def build(traces: list[str], pack: str | None, topn: int) -> dict[str, Any]:
    resident = resident_by_layer(pack)
    docs = []
    for path in traces:
        trace = load_json(path)
        rows = route_rows(trace)
        layers = layer_profile(rows, resident, topn)
        doc = {
            "trace": path,
            "prompt": trace.get("prompt", ""),
            "text": trace.get("text", ""),
            "generated_tokens": len(trace.get("generated", [])),
            "route_rows": len(rows),
            "mean_unique_experts_per_layer": sum(r["unique_experts"] for r in layers) / max(len(layers), 1),
            "mean_effective_mass_experts_per_layer": sum(r["effective_mass_experts"] for r in layers) / max(len(layers), 1),
            "mean_route_entropy": sum(r["avg_route_entropy"] for r in layers) / max(len(layers), 1),
            "mean_top_mass_90_expert_count": sum(r["top_mass_90_expert_count"] for r in layers) / max(len(layers), 1),
            "mean_top_mass_95_expert_count": sum(r["top_mass_95_expert_count"] for r in layers) / max(len(layers), 1),
            "mean_top_mass_99_expert_count": sum(r["top_mass_99_expert_count"] for r in layers) / max(len(layers), 1),
            "layers": layers,
            "top_layers_by_unique_experts": sorted(
                ({"layer": r["layer"], "unique_experts": r["unique_experts"], "effective_mass_experts": r["effective_mass_experts"]} for r in layers),
                key=lambda r: (-r["unique_experts"], r["layer"]),
            )[:10],
            "top_layers_by_missing_mass": sorted(
                ({"layer": r["layer"], "missing_mass": r["missing_mass"], "missing_unique_experts": r["missing_unique_experts"]} for r in layers if r["missing_mass"] is not None),
                key=lambda r: (-r["missing_mass"], r["layer"]),
            )[:10],
        }
        doc["top_missing_slots_by_mass"] = top_missing_slots(layers, topn)
        docs.append(doc)
    return {
        "kind": "qwen_decode_route_profile",
        "pack": pack,
        "topn": topn,
        "traces": docs,
        "global_top_missing_slots_by_mass": merge_missing_slots(docs, topn),
    }


def self_test() -> None:
    trace = {
        "generated": [
            {"text": "a", "last_token_routes": [{"layer": 0, "top_experts": [1, 2], "weights": [0.75, 0.25]}]},
            {"text": "b", "last_token_routes": [{"layer": 0, "top_experts": [1, 3], "weights": [0.5, 0.5]}]},
        ]
    }
    rows = route_rows(trace)
    assert len(rows) == 2
    layers = layer_profile(rows, {0: {1}}, 2)
    assert layers[0]["unique_experts"] == 3
    assert layers[0]["resident_unique_experts"] == 1
    assert layers[0]["missing_unique_experts"] == 2
    assert layers[0]["top_by_mass"][0]["expert"] == 1
    assert layers[0]["top_mass_90_expert_count"] == 3
    assert layers[0]["missing_top_mass_90_expert_count"] == 2
    assert layers[0]["keep_top_mass_90"] == [1, 3, 2]
    assert layers[0]["top_missing_by_mass"][0]["expert"] == 3
    assert top_missing_slots(layers, 1)[0]["expert"] == 3
    docs = [{"top_missing_slots_by_mass": top_missing_slots(layers, 2)}, {"top_missing_slots_by_mass": top_missing_slots(layers, 1)}]
    assert merge_missing_slots(docs, 1)[0]["expert"] == 3
    print("self-test passed")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--trace", action="append", default=[])
    p.add_argument("--pack", default="")
    p.add_argument("--topn", type=int, default=8)
    p.add_argument("--out")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not args.trace:
        p.error("--trace is required unless --self-test is used")
    doc = build(args.trace, args.pack or None, args.topn)
    text = json.dumps(doc, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
