#!/usr/bin/env python3
"""Check matrix cache-policy winners against extension-gate decisions."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any


AUTO_EXTENSION_POLICY = "auto_profile_extension_32tok"
Q4_ONLY_POLICIES = {
    "no_source_cache_32tok",
    "exact_lru_256_32tok",
    "exact_lru_512_32tok",
    "profile_gated_prefetch512_32tok",
}


def load_json(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: str) -> list[dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: str, doc: dict[str, Any]) -> None:
    Path(path).write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def case_prompts(matrix: dict[str, Any], matrix_path: str) -> dict[str, str]:
    prompt_file = matrix.get("prompt_file")
    if not prompt_file:
        return {}
    prompt_path = Path(str(prompt_file))
    if not prompt_path.is_file():
        prompt_path = Path(matrix_path).resolve().parent / str(prompt_file)
    return {str(row.get("name")): str(row.get("prompt")) for row in load_jsonl(str(prompt_path))}


def index_by(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    return {str(row.get(key)): row for row in rows if row.get(key) is not None}


def build(matrix_path: str, selector_path: str, extension_gate_path: str, auto_benchmark_path: str) -> dict[str, Any]:
    matrix = load_json(matrix_path)
    selector = load_json(selector_path)
    gate = load_json(extension_gate_path)
    auto = load_json(auto_benchmark_path)

    prompts = case_prompts(matrix, matrix_path)
    selector_by_name = index_by(selector.get("selections") or [], "name")
    gate_by_prompt = index_by(gate.get("rows") or [], "prompt")
    auto_by_name = index_by(auto.get("rows") or [], "name")
    fastest_by_case = index_by(matrix.get("fastest_policy_by_case") or [], "case")
    table = matrix.get("recommended_known_prompt_policy_table") or {}

    rows = []
    for case, matrix_policy in table.items():
        prompt = prompts.get(case, "")
        selection = selector_by_name.get(case, {})
        gate_row = gate_by_prompt.get(prompt, {})
        auto_row = auto_by_name.get(case, {})
        fastest = fastest_by_case.get(case, {})
        selector_policy = selection.get("policy")
        selector_matrix_policy = selection.get("matrix_case_policy")
        q4_only_selector_fallback = (
            matrix_policy == AUTO_EXTENSION_POLICY
            and selector_matrix_policy == AUTO_EXTENSION_POLICY
            and selector_policy in Q4_ONLY_POLICIES
        )
        q4_only_policy_match = selector_policy == matrix_policy if matrix_policy in Q4_ONLY_POLICIES else q4_only_selector_fallback
        gate_decision = gate_row.get("decision") or ""
        auto_extension_enabled = bool(auto_row.get("extension_pack"))
        gate_auto_consistent = True
        if gate_decision == "enable_extension_pack":
            gate_auto_consistent = auto_extension_enabled
        elif gate_decision == "disable_extension_pack":
            gate_auto_consistent = not auto_extension_enabled
        row_pass = bool(selection) and q4_only_policy_match and gate_auto_consistent
        rows.append({
            "case": case,
            "prompt": prompt,
            "matrix_policy": matrix_policy,
            "matrix_fastest_wall_s": fastest.get("wall_s"),
            "selector_policy": selector_policy,
            "selector_matrix_case_policy": selector_matrix_policy,
            "selector_reason": selection.get("reason"),
            "q4_only_selector_fallback": q4_only_selector_fallback,
            "gate_case": gate_row.get("case"),
            "gate_decision": gate_decision,
            "auto_benchmark_extension_enabled": auto_extension_enabled,
            "auto_benchmark_wall_s": auto_row.get("wall_s"),
            "auto_benchmark_extension_pack": auto_row.get("extension_pack", ""),
            "pass": row_pass,
            "interpretation": (
                "auto-extension wrapper measured; q4-only selector intentionally falls back"
                if q4_only_selector_fallback
                else "q4-only selector follows the matrix policy"
            ),
        })

    compression_closed = (
        matrix.get("compression_approved") is False
        and selector.get("compression_approved") is False
        and gate.get("compression_approved") is False
        and auto.get("compression_candidate") is False
    )
    teacher_gate_required = (
        matrix.get("teacher_gate_required_for_compression") is True
        and selector.get("teacher_gate_required_for_compression") is True
    )
    q4_only_fallbacks = [row["case"] for row in rows if row["q4_only_selector_fallback"]]
    auto_wrapper_cases = [row["case"] for row in rows if row["matrix_policy"] == AUTO_EXTENSION_POLICY]
    doc = {
        "kind": "qwen_matrix_extension_policy_consistency",
        "matrix": matrix_path,
        "selector": selector_path,
        "extension_gate": extension_gate_path,
        "auto_benchmark": auto_benchmark_path,
        "compression_approved": False,
        "teacher_gate_required_for_compression": True,
        "auto_extension_policy": AUTO_EXTENSION_POLICY,
        "auto_extension_policy_is_wrapper": True,
        "q4_only_selector": True,
        "compression_closed": compression_closed,
        "teacher_gate_required": teacher_gate_required,
        "case_count": len(rows),
        "auto_wrapper_cases": auto_wrapper_cases,
        "q4_only_fallback_cases": q4_only_fallbacks,
        "q4_only_fallback_count": len(q4_only_fallbacks),
        "rows": rows,
        "pass": compression_closed and teacher_gate_required and bool(rows) and all(row["pass"] for row in rows),
        "warning": "Exact runtime-policy consistency check only. The auto-extension cell is a measured wrapper over exact extension-gate behavior; the cache-policy selector emits q4-only cache args and never approves compression.",
    }
    return doc


def self_test() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        prompts = root / "prompts.jsonl"
        prompts.write_text(
            "\n".join([
                json.dumps({"name": "raw_france", "prompt": "a"}),
                json.dumps({"name": "raw_fox", "prompt": "b"}),
            ])
            + "\n",
            encoding="utf-8",
        )
        matrix = root / "matrix.json"
        matrix.write_text(json.dumps({
            "compression_approved": False,
            "teacher_gate_required_for_compression": True,
            "prompt_file": str(prompts),
            "recommended_known_prompt_policy_table": {
                "raw_france": "profile_gated_prefetch512_32tok",
                "raw_fox": AUTO_EXTENSION_POLICY,
            },
            "fastest_policy_by_case": [
                {"case": "raw_france", "policy": "profile_gated_prefetch512_32tok", "wall_s": 1.0},
                {"case": "raw_fox", "policy": AUTO_EXTENSION_POLICY, "wall_s": 2.0},
            ],
        }), encoding="utf-8")
        selector = root / "selector.json"
        selector.write_text(json.dumps({
            "compression_approved": False,
            "teacher_gate_required_for_compression": True,
            "selections": [
                {"name": "raw_france", "policy": "profile_gated_prefetch512_32tok", "matrix_case_policy": "profile_gated_prefetch512_32tok", "reason": "matrix"},
                {"name": "raw_fox", "policy": "exact_lru_512_32tok", "matrix_case_policy": AUTO_EXTENSION_POLICY, "reason": "q4-only selector fallback"},
            ],
        }), encoding="utf-8")
        gate = root / "gate.json"
        gate.write_text(json.dumps({
            "compression_approved": False,
            "rows": [
                {"prompt": "a", "case": "raw-france", "decision": "enable_extension_pack"},
                {"prompt": "b", "case": "raw-fox", "decision": "disable_extension_pack"},
            ],
        }), encoding="utf-8")
        auto = root / "auto.json"
        auto.write_text(json.dumps({
            "compression_candidate": False,
            "rows": [
                {"name": "raw_france", "extension_pack": "ext", "wall_s": 1.1},
                {"name": "raw_fox", "extension_pack": "", "wall_s": 2.0},
            ],
        }), encoding="utf-8")
        doc = build(str(matrix), str(selector), str(gate), str(auto))
        assert doc["pass"] is True
        assert doc["q4_only_fallback_cases"] == ["raw_fox"]
        assert doc["rows"][1]["q4_only_selector_fallback"] is True
        bad = json.loads(auto.read_text(encoding="utf-8"))
        bad["rows"][1]["extension_pack"] = "unexpected"
        auto.write_text(json.dumps(bad), encoding="utf-8")
        assert build(str(matrix), str(selector), str(gate), str(auto))["pass"] is False
    print("self-test passed")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--matrix", default="docs/plans/qwen3.6-standard-runtime-matrix-coverage.json")
    p.add_argument("--selector", default="docs/plans/qwen3.6-standard-runtime-cache-policy-selector-smoke.json")
    p.add_argument("--extension-gate", default="docs/plans/qwen3.6-extension-pack-profile-gate.json")
    p.add_argument("--auto-benchmark", default="docs/plans/qwen3.6-runtime-benchmark-7prompt-32tok-autoextension-lowbitlinear1428.json")
    p.add_argument("--out", default="docs/plans/qwen3.6-matrix-extension-policy-consistency.json")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    write_json(args.out, build(args.matrix, args.selector, args.extension_gate, args.auto_benchmark))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
