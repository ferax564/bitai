#!/usr/bin/env python3
"""Build an exact merged routed-pack plan from hotspot source-fallback slots."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from typing import Any


DEFAULT_Q4_BYTES_PER_EXPERT = 1_769_472


def load_json(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, data: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")


def manifest_path(pack: str) -> str:
    return os.path.join(pack, "routed-pack-manifest.json") if os.path.isdir(pack) else pack


def selected_slots(profile: dict[str, Any], budget_mb: int) -> tuple[list[dict[str, Any]], int]:
    q4_bytes = int(profile.get("q4_bytes_per_expert") or DEFAULT_Q4_BYTES_PER_EXPERT)
    budget_bytes = int(budget_mb) * 1024 * 1024
    rows = profile.get("global_top_missing_slots_by_mass", [])
    if not isinstance(rows, list):
        raise ValueError("profile missing global_top_missing_slots_by_mass list")
    limit = min(len(rows), budget_bytes // max(q4_bytes, 1))
    if limit <= 0:
        return [], q4_bytes
    out = []
    seen: set[tuple[int, int]] = set()
    for row in rows:
        key = (int(row["layer"]), int(row["expert"]))
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "layer": key[0],
            "expert": key[1],
            "mass": float(row.get("mass", row.get("summed_weight", 0.0))),
            "freq": int(row.get("freq", row.get("uses", 0))),
            "top1_count": int(row.get("top1_count", row.get("top1_uses", 0))),
            "traces": int(row.get("traces", row.get("trace_count", 1))),
        })
        if len(out) >= limit:
            break
    return out, q4_bytes


def build(base_pack: str, profile_path: str, budget_mb: int, extension_only: bool = False) -> dict[str, Any]:
    manifest = load_json(manifest_path(base_pack))
    profile = load_json(profile_path)
    slots, q4_bytes = selected_slots(profile, budget_mb)
    additions: dict[int, set[int]] = {}
    for row in slots:
        additions.setdefault(int(row["layer"]), set()).add(int(row["expert"]))

    layers: dict[str, dict[str, Any]] = {}
    base_total = 0
    added_total = 0
    for layer_s, layer in sorted(manifest["layers"].items(), key=lambda kv: int(kv[0])):
        layer_i = int(layer_s)
        base = {int(expert) for expert in layer.get("experts", [])}
        add = additions.get(layer_i, set()) - base
        keep = sorted(add if extension_only else base | add)
        base_total += len(base)
        if extension_only and not keep:
            continue
        layers[layer_s] = {
            "keep": keep,
            "base_count": len(base),
            "added_hot_missing_count": len(add),
        }
        added_total += len(add)

    return {
        "kind": "qwen3_6_exact_hot_missing_extension_pack_plan" if extension_only else "qwen3_6_exact_hot_missing_merged_pack_plan",
        "base_pack": base_pack,
        "base_manifest": manifest_path(base_pack),
        "hotspot_profile": profile_path,
        "budget_mb": int(budget_mb),
        "q4_bytes_per_expert": q4_bytes,
        "model": manifest.get("source") or manifest.get("source_local_dir"),
        "keep_per_layer": max((len(row["keep"]) for row in layers.values()), default=0),
        "layers": layers,
        "selected_hot_missing_slots": slots,
        "selected_hot_missing_count": len(slots),
        "added_hot_missing_count": added_total,
        "base_expert_slots": base_total,
        "merged_expert_slots": base_total + added_total,
        "extension_only": bool(extension_only),
        "added_q4_bytes": added_total * q4_bytes,
        "added_q4_mib": added_total * q4_bytes / (1024 * 1024),
        "compression_approved": False,
        "warning": "Exact cache-extension pack plan only. It adds exact q4 source-fallback experts to the resident scaffold; it is not pruning, compression, or teacher approval.",
    }


def self_test() -> None:
    profile = {"q4_bytes_per_expert": 10, "global_top_missing_slots_by_mass": [{"layer": 0, "expert": 2}, {"layer": 0, "expert": 3}]}
    rows, q4_bytes = selected_slots(profile, 1)
    assert q4_bytes == 10 and [r["expert"] for r in rows] == [2, 3]
    rows, _ = selected_slots(profile, 0)
    assert rows == []
    with tempfile.TemporaryDirectory() as d:
        pack = os.path.join(d, "pack")
        os.mkdir(pack)
        write_json(os.path.join(pack, "routed-pack-manifest.json"), {"layers": {"0": {"experts": [1, 2]}}})
        profile_path = os.path.join(d, "profile.json")
        write_json(profile_path, {"q4_bytes_per_expert": 10, "global_top_missing_slots_by_mass": [{"layer": 0, "expert": 2}]})
        plan = build(pack, profile_path, 1, extension_only=True)
        assert plan["base_expert_slots"] == 2
        assert plan["selected_hot_missing_count"] == 1
        assert plan["added_hot_missing_count"] == 0
        assert plan["keep_per_layer"] == 0
        assert plan["layers"] == {}
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base-pack", default="generated_packs/qwen3.6-k192-rolling-routed")
    p.add_argument("--hotspot-profile", required=False)
    p.add_argument("--budget-mb", type=int, default=256)
    p.add_argument("--extension-only", action="store_true", help="Write a plan containing only added hot-missing slots, for a small extension pack")
    p.add_argument("--out", required=False)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not args.hotspot_profile or not args.out:
        p.error("--hotspot-profile and --out are required unless --self-test is used")
    plan = build(args.base_pack, args.hotspot_profile, args.budget_mb, args.extension_only)
    write_json(args.out, plan)
    print(json.dumps({
        "out": args.out,
        "base_expert_slots": plan["base_expert_slots"],
        "added_hot_missing_count": plan["added_hot_missing_count"],
        "merged_expert_slots": plan["merged_expert_slots"],
        "added_q4_mib": plan["added_q4_mib"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
