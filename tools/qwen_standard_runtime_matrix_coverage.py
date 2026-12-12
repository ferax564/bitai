#!/usr/bin/env python3
"""Summarize which standard Qwen runtime-policy benchmark cells exist."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any


POLICIES = [
    "no_source_cache_32tok",
    "exact_lru_256_32tok",
    "exact_lru_512_32tok",
    "auto_profile_extension_32tok",
    "profile_gated_prefetch512_32tok",
]
GENERIC_POLICIES = {"no_source_cache_32tok", "exact_lru_256_32tok", "exact_lru_512_32tok"}

COMPARE_ARTIFACTS = {
    "raw_france": [
        "docs/plans/qwen3.6-raw-france-32tok-cache-policy-compare.json",
        "docs/plans/qwen3.6-raw-france-32tok-q4prefetch512-compare.json",
    ],
    "raw_fox": [
        "docs/plans/qwen3.6-raw-fox-32tok-cache-policy-compare.json",
        "docs/plans/qwen3.6-raw-fox-32tok-q4prefetch512-compare.json",
    ],
    "raw_arithmetic": [
        "docs/plans/qwen3.6-raw-arithmetic-32tok-cache-policy-compare.json",
        "docs/plans/qwen3.6-raw-arithmetic-32tok-q4prefetch512-compare.json",
    ],
    "tool_json_no_thinking": [
        "docs/plans/qwen3.6-tool-json-32tok-cache-policy-compare.json",
        "docs/plans/qwen3.6-tool-json-32tok-q4prefetch512-compare.json",
    ],
    "chat_france_no_thinking": ["docs/plans/qwen3.6-chat-france-no-thinking-32tok-cache-policy-compare.json"],
    "coding_completion": ["docs/plans/qwen3.6-coding-completion-32tok-cache-policy-compare.json"],
    "unknown_prose": ["docs/plans/qwen3.6-unknown-prose-32tok-cache-policy-compare.json"],
}


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_prompts(path: Path) -> list[str]:
    names = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                names.append(str(json.loads(line)["name"]))
    return names


def compare_rows(root: Path, case: str) -> dict[str, dict[str, Any]]:
    rows = {}
    for artifact in COMPARE_ARTIFACTS.get(case, []):
        path = root / artifact
        if not path.is_file():
            continue
        rows.update({str(row.get("name")): {**row, "artifact": artifact} for row in load_json(path).get("rows", [])})
    return rows


def auto_rows(root: Path, path: Path) -> dict[str, dict[str, Any]]:
    full = root / path
    if not full.is_file():
        return {}
    return {str(row.get("name")): {**row, "artifact": str(path)} for row in load_json(full).get("rows", [])}


def pass_compare_row(row: dict[str, Any]) -> bool:
    return bool(row and row.get("tokens_match_baseline") and (row.get("max_rss_bytes") or 10**18) <= 8 * 1024**3)


def pass_auto_row(row: dict[str, Any]) -> bool:
    stats = row.get("sparse_moe_stats") or {}
    return bool(
        row
        and row.get("compression_candidate") is not True
        and (row.get("generated_count") or 0) > 0
        and (row.get("max_rss_bytes") or 10**18) <= 8 * 1024**3
        and (stats.get("missing_expert_slots") or 0) == 0
        and (stats.get("skipped_expert_slots") or 0) == 0
    )


def cell(root: Path, case: str, policy: str, auto: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = compare_rows(root, case)
    if policy == "no_source_cache_32tok":
        row = rows.get("no_source_cache", {})
        return {"status": "covered" if pass_compare_row(row) else "missing", "artifact": row.get("artifact"), "wall_s": row.get("wall_s")}
    if policy == "profile_gated_prefetch512_32tok":
        row = rows.get("q4prefetch512", {})
        return {"status": "covered" if pass_compare_row(row) else "missing", "artifact": row.get("artifact"), "wall_s": row.get("wall_s")}
    if policy == "exact_lru_256_32tok":
        row = rows.get("exact_lru256", {})
        return {"status": "covered" if pass_compare_row(row) else "missing", "artifact": row.get("artifact"), "wall_s": row.get("wall_s")}
    if policy == "exact_lru_512_32tok":
        row = rows.get("exact_lru512", {})
        return {"status": "covered" if pass_compare_row(row) else "missing", "artifact": row.get("artifact"), "wall_s": row.get("wall_s")}
    if policy == "auto_profile_extension_32tok":
        row = auto.get(case, {})
        return {"status": "covered_single_run" if pass_auto_row(row) else "missing", "artifact": row.get("artifact"), "wall_s": row.get("wall_s")}
    return {"status": "missing", "artifact": None, "wall_s": None}


def build(root: Path, prompts: Path, auto_benchmark: Path) -> dict[str, Any]:
    cases = load_prompts(root / prompts)
    auto = auto_rows(root, auto_benchmark)
    rows = []
    missing = []
    covered = 0
    totals = {policy: {"covered_cases": 0, "wall_s": 0.0} for policy in POLICIES}
    fastest = []
    for case in cases:
        cells = {policy: cell(root, case, policy, auto) for policy in POLICIES}
        for policy, value in cells.items():
            if str(value["status"]).startswith("covered"):
                covered += 1
                totals[policy]["covered_cases"] += 1
                totals[policy]["wall_s"] += float(value.get("wall_s") or 0.0)
            else:
                missing.append({"case": case, "policy": policy})
        covered_cells = [
            (policy, value)
            for policy, value in cells.items()
            if str(value["status"]).startswith("covered") and value.get("wall_s") is not None
        ]
        if covered_cells:
            policy, value = min(covered_cells, key=lambda item: float(item[1]["wall_s"]))
            baseline = cells.get("no_source_cache_32tok", {}).get("wall_s")
            fastest.append({
                "case": case,
                "policy": policy,
                "wall_s": value.get("wall_s"),
                "speedup_vs_no_source": (float(baseline) / float(value["wall_s"])) if baseline and value.get("wall_s") else None,
                "artifact": value.get("artifact"),
            })
        rows.append({"case": case, "cells": cells})
    aggregate = [
        {
            "policy": policy,
            "covered_cases": item["covered_cases"],
            "wall_s": item["wall_s"],
        }
        for policy, item in totals.items()
    ]
    complete_totals = [item for item in aggregate if item["covered_cases"] == len(cases)]
    best_aggregate = min(complete_totals, key=lambda item: item["wall_s"]) if complete_totals else None
    generic_totals = [item for item in complete_totals if item["policy"] in GENERIC_POLICIES]
    default_generic = min(generic_totals, key=lambda item: item["wall_s"]) if generic_totals else None
    return {
        "kind": "qwen_standard_runtime_matrix_coverage",
        "scope": "Existing exact local-source sparse runtime artifacts only; no model run was performed.",
        "compression_approved": False,
        "teacher_gate_required_for_compression": True,
        "recommendation_scope": "Exact local-source cache policy only; prompt-specific rows are not compression and not unknown-prompt defaults.",
        "prompt_file": str(prompts),
        "auto_benchmark": str(auto_benchmark),
        "policies": POLICIES,
        "case_count": len(cases),
        "total_cells": len(cases) * len(POLICIES),
        "covered_cells": covered,
        "missing_cells": missing,
        "next_minimal_gap": missing[:6],
        "fastest_policy_by_case": fastest,
        "aggregate_policy_totals": aggregate,
        "best_aggregate_policy": best_aggregate,
        "recommended_known_prompt_policy_table": {item["case"]: item["policy"] for item in fastest},
        "recommended_unknown_prompt_default": default_generic["policy"] if default_generic else None,
        "rows": rows,
    }


def self_test() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "docs/plans").mkdir(parents=True)
        prompts = root / "docs/plans/prompts.jsonl"
        prompts.write_text('{"name":"raw_france"}\n{"name":"unknown_prose"}\n', encoding="utf-8")
        (root / COMPARE_ARTIFACTS["raw_france"][0]).write_text(
            json.dumps({"rows": [{"name": "no_source_cache", "tokens_match_baseline": True, "max_rss_bytes": 1, "wall_s": 2.0}, {"name": "exact_lru256", "tokens_match_baseline": True, "max_rss_bytes": 1, "wall_s": 1.5}]}),
            encoding="utf-8",
        )
        (root / COMPARE_ARTIFACTS["unknown_prose"][0]).write_text(
            json.dumps({"rows": [{"name": "no_source_cache", "tokens_match_baseline": True, "max_rss_bytes": 1, "wall_s": 3.0}, {"name": "exact_lru256", "tokens_match_baseline": True, "max_rss_bytes": 1, "wall_s": 2.9}]}),
            encoding="utf-8",
        )
        auto = root / "docs/plans/auto.json"
        auto.write_text(json.dumps({"rows": [{"name": "unknown_prose", "generated_count": 1, "max_rss_bytes": 1, "sparse_moe_stats": {}}]}), encoding="utf-8")
        doc = build(root, Path("docs/plans/prompts.jsonl"), Path("docs/plans/auto.json"))
    assert doc["case_count"] == 2
    assert doc["covered_cells"] == 5
    assert {"case": "raw_france", "policy": "exact_lru_512_32tok"} in doc["missing_cells"]
    assert doc["recommended_known_prompt_policy_table"]["raw_france"] == "exact_lru_256_32tok"
    assert doc["recommended_unknown_prompt_default"] == "exact_lru_256_32tok"
    print("self-test passed")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--prompts", default="docs/plans/qwen3.6-runtime-benchmark-prompts.jsonl")
    p.add_argument("--auto-benchmark", default="docs/plans/qwen3.6-runtime-benchmark-7prompt-32tok-autoextension-lowbitlinear1428.json")
    p.add_argument("--out", default="docs/plans/qwen3.6-standard-runtime-matrix-coverage.json")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    doc = build(Path("."), Path(args.prompts), Path(args.auto_benchmark))
    Path(args.out).write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
