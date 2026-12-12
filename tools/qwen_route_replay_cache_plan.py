#!/usr/bin/env python3
"""Estimate exact source cache needed for a Qwen3.6 route-replay plan.

This is a planning tool only: it does not run model layers.  It answers how
many routed experts from an exact replay plan are already present in a sparse
pack, and how many exact source expert payload bytes would be needed to close
the gap without dropping top-8 routes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any

sys.path.insert(0, os.path.dirname(__file__))
import qwen_sparse_prefix_trace as qwen  # noqa: E402


GIB = 1024 ** 3


def load_json(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def manifest_path(pack: str | None) -> str | None:
    if not pack:
        return None
    if os.path.isdir(pack):
        return os.path.join(pack, "routed-pack-manifest.json")
    return pack


def layer_sort_key(key: str) -> int:
    try:
        return int(key)
    except ValueError:
        return 1 << 30


def selected_experts(layer_doc: dict[str, Any]) -> set[int]:
    routes = layer_doc.get("routes") or []
    if routes:
        out: set[int] = set()
        for row in routes:
            out.update(int(e) for e in row.get("top_experts", []))
        return out
    return {int(e) for e in layer_doc.get("keep", [])}


def resident_experts(manifest: dict[str, Any] | None, layer: int) -> set[int]:
    if not manifest:
        return set()
    layer_doc = (manifest.get("layers") or {}).get(str(layer)) or {}
    return {int(e) for e in layer_doc.get("experts", [])}


def source_expert_bytes(local_dir: str, index: dict[str, Any], cfg: dict[str, Any], layer: int, expert: int) -> tuple[int, int, dict[str, list[int]]]:
    qbytes = 0
    dense_bytes = 0
    shapes: dict[str, list[int]] = {}
    for proj in qwen.PROJS:
        prefix = f"language_model.model.layers.{layer}.mlp.switch_mlp.{proj}"
        qcfg = cfg["quantization"][prefix]
        q = qwen.row(local_dir, index, prefix + ".weight", expert)
        scales = qwen.row(local_dir, index, prefix + ".scales", expert)
        biases = qwen.row(local_dir, index, prefix + ".biases", expert)
        qbytes += qwen.tensor_nbytes(q) + qwen.tensor_nbytes(scales) + qwen.tensor_nbytes(biases)
        rows, groups = scales.shape
        cols = int(groups) * int(qcfg["group_size"])
        dense_bytes += int(rows) * cols * 4
        shapes[proj] = [int(rows), cols]
    return qbytes, dense_bytes, shapes


def summarize(
    route_replay: dict[str, Any],
    manifest: dict[str, Any] | None,
    bytes_by_layer: dict[int, tuple[int, int]],
) -> dict[str, Any]:
    layer_rows = []
    totals = {
        "selected_expert_slots": 0,
        "resident_hit_slots": 0,
        "missing_slots": 0,
        "missing_q4_source_bytes": 0,
        "missing_dense_dequant_bytes": 0,
    }

    for layer_key in sorted(route_replay.get("layers", {}), key=layer_sort_key):
        layer = int(layer_key)
        selected = selected_experts(route_replay["layers"][layer_key])
        resident = resident_experts(manifest, layer)
        hits = selected & resident
        missing = selected - resident
        per_q4, per_dense = bytes_by_layer.get(layer, (0, 0))
        row = {
            "layer": layer,
            "selected_experts": len(selected),
            "resident_hits": len(hits),
            "missing_experts": len(missing),
            "missing": sorted(missing),
            "bytes_per_expert_q4_source": per_q4,
            "bytes_per_expert_dense_dequant": per_dense,
            "missing_q4_source_bytes": len(missing) * per_q4,
            "missing_dense_dequant_bytes": len(missing) * per_dense,
        }
        layer_rows.append(row)
        totals["selected_expert_slots"] += len(selected)
        totals["resident_hit_slots"] += len(hits)
        totals["missing_slots"] += len(missing)
        totals["missing_q4_source_bytes"] += row["missing_q4_source_bytes"]
        totals["missing_dense_dequant_bytes"] += row["missing_dense_dequant_bytes"]

    max_q4 = max(layer_rows, key=lambda r: r["missing_q4_source_bytes"], default=None)
    max_dense = max(layer_rows, key=lambda r: r["missing_dense_dequant_bytes"], default=None)
    return {
        "kind": "qwen3.6-route-replay-cache-plan",
        "layers": layer_rows,
        "totals": totals,
        "max_layer_missing_q4": max_q4,
        "max_layer_missing_dense_dequant": max_dense,
    }


def missing_slots_from_layers(layers: list[dict[str, Any]]) -> set[tuple[int, int]]:
    return {
        (int(row["layer"]), int(expert))
        for row in layers
        for expert in row.get("missing", [])
    }


def trace_selected_slots(trace: dict[str, Any], manifest: dict[str, Any] | None) -> tuple[set[tuple[int, int]], list[dict[str, Any]]]:
    all_missing: set[tuple[int, int]] = set()
    seen: set[tuple[int, int]] = set()
    steps = []
    for step_i, row in enumerate(trace.get("generated", []), start=1):
        missing: set[tuple[int, int]] = set()
        for route in row.get("last_token_routes", []):
            layer = int(route["layer"])
            resident = resident_experts(manifest, layer)
            for expert in route.get("top_experts", []):
                slot = (layer, int(expert))
                if slot[1] not in resident:
                    missing.add(slot)
        new = missing - seen
        seen |= missing
        all_missing |= missing
        steps.append({
            "step": step_i,
            "token_text": row.get("text"),
            "missing_slots": len(missing),
            "new_missing_slots": len(new),
        })
    return all_missing, steps


def q4_bytes_for_slots(slots: set[tuple[int, int]], bytes_by_layer: dict[int, tuple[int, int]]) -> int:
    return sum(bytes_by_layer.get(layer, (0, 0))[0] for layer, _expert in slots)


def trace_cache_requirements(
    trace_paths: list[str],
    manifest: dict[str, Any] | None,
    bytes_by_layer: dict[int, tuple[int, int]],
    prompt_missing: set[tuple[int, int]],
) -> list[dict[str, Any]]:
    rows = []
    for path in trace_paths:
        trace = load_json(path)
        trace_missing, steps = trace_selected_slots(trace, manifest)
        combined = prompt_missing | trace_missing
        rows.append({
            "trace": path,
            "generated_tokens": [row.get("text") for row in trace.get("generated", [])],
            "prompt_missing_slots": len(prompt_missing),
            "trace_missing_slots": len(trace_missing),
            "trace_new_slots_outside_prompt": len(trace_missing - prompt_missing),
            "combined_missing_slots": len(combined),
            "combined_q4_source_bytes": q4_bytes_for_slots(combined, bytes_by_layer),
            "combined_min_cache_mb": math.ceil(q4_bytes_for_slots(combined, bytes_by_layer) / (1024 * 1024)),
            "steps": steps,
        })
    return rows


def build_plan(local_dir: str, pack: str | None, route_replay_path: str, budget_gb: float, traces: list[str] | None = None) -> dict[str, Any]:
    route_replay = load_json(route_replay_path)
    manifest_file = manifest_path(pack)
    manifest = load_json(manifest_file) if manifest_file else None
    cfg = qwen.load_json(os.path.join(local_dir, "config.json"))
    index = qwen.load_json(os.path.join(local_dir, "model.safetensors.index.json"))

    bytes_by_layer: dict[int, tuple[int, int]] = {}
    sample_shapes: dict[str, dict[str, list[int]]] = {}
    for layer_key in sorted(route_replay.get("layers", {}), key=layer_sort_key):
        layer = int(layer_key)
        selected = selected_experts(route_replay["layers"][layer_key])
        if not selected:
            bytes_by_layer[layer] = (0, 0)
            continue
        q4_bytes, dense_bytes, shapes = source_expert_bytes(local_dir, index, cfg, layer, min(selected))
        bytes_by_layer[layer] = (q4_bytes, dense_bytes)
        sample_shapes[str(layer)] = shapes

    out = summarize(route_replay, manifest, bytes_by_layer)
    prompt_missing = missing_slots_from_layers(out["layers"])
    out.update({
        "route_replay": route_replay_path,
        "pack": pack,
        "pack_manifest": manifest_file,
        "local_dir": local_dir,
        "budget_gb": budget_gb,
        "fits_budget_q4_missing_only": out["totals"]["missing_q4_source_bytes"] <= int(budget_gb * GIB),
        "fits_budget_dense_missing_only": out["totals"]["missing_dense_dequant_bytes"] <= int(budget_gb * GIB),
        "sample_expert_shapes": sample_shapes,
        "note": "q4 bytes are exact source tensor payload bytes for missing replay experts; dense bytes are the fp32 dequantized size if those experts were all materialized at once.",
    })
    if traces:
        out["trace_cache_requirements"] = trace_cache_requirements(traces, manifest, bytes_by_layer, prompt_missing)
    return out


def self_test() -> None:
    route = {
        "layers": {
            "1": {"routes": [{"top_experts": [1, 2, 3]}, {"top_experts": [3, 4]}]},
            "0": {"keep": [8, 9]},
        }
    }
    manifest = {"layers": {"0": {"experts": [8]}, "1": {"experts": [2, 7]}}}
    out = summarize(route, manifest, {0: (10, 100), 1: (20, 200)})
    assert out["totals"]["selected_expert_slots"] == 6
    assert out["totals"]["resident_hit_slots"] == 2
    assert out["totals"]["missing_slots"] == 4
    assert out["totals"]["missing_q4_source_bytes"] == 10 + 3 * 20
    assert out["layers"][0]["layer"] == 0
    assert out["layers"][1]["missing"] == [1, 3, 4]
    trace = {"generated": [{"text": "x", "last_token_routes": [{"layer": 1, "top_experts": [2, 4, 5]}]}]}
    missing, steps = trace_selected_slots(trace, manifest)
    assert missing == {(1, 4), (1, 5)}
    assert steps[0]["new_missing_slots"] == 2
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        trace_path = os.path.join(d, "trace.json")
        with open(trace_path, "w", encoding="utf-8") as f:
            json.dump(trace, f)
        req = trace_cache_requirements([trace_path], manifest, {0: (10, 100), 1: (20, 200)}, {(1, 1), (1, 3)})
    assert req[0]["combined_missing_slots"] == 4
    assert req[0]["combined_q4_source_bytes"] == 80
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir")
    p.add_argument("--pack")
    p.add_argument("--route-replay")
    p.add_argument("--trace", action="append", default=[])
    p.add_argument("--budget-gb", type=float, default=8.0)
    p.add_argument("--out")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not args.local_dir or not args.route_replay:
        p.error("--local-dir and --route-replay are required unless --self-test is used")
    out = build_plan(args.local_dir, args.pack, args.route_replay, args.budget_gb, args.trace)
    text = json.dumps(out, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
