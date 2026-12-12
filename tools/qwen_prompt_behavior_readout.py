#!/usr/bin/env python3
"""Render a compact prompt-behavior readout from existing Qwen artifacts."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path


DEFAULT_BENCHMARK = "docs/plans/qwen3.6-runtime-benchmark-7prompt-32tok-autoextension-lowbitlinear1428.json"
DEFAULT_OVERLAP = "docs/plans/qwen3.6-runtime-benchmark-7prompt-last-token-route-overlap.json"
DEFAULT_LEDGER = "docs/plans/qwen3.6-current-circuit-ledger.json"
DEFAULT_SHARED_MATRIX = "docs/plans/qwen3.6-last-token-sharedish-top5-matrix-summary.json"
DEFAULT_MISSING_MATRIX = "docs/plans/qwen3.6-last-token-missing-top5-matrix-summary.json"
DEFAULT_OUT = "docs/plans/qwen3.6-prompt-behavior-current.md"
DEFAULT_JSON_OUT = "docs/plans/qwen3.6-prompt-behavior-current.json"

OUTPUT_SIGNALS = {
    "raw_france": "`Paris, a city renowned...`",
    "raw_fox": "repeats fox/dog sentence",
    "raw_arithmetic": "preserves weak local `5` answer",
    "tool_json_no_thinking": "enters `<think>` text, not valid JSON",
    "chat_france_no_thinking": "reaches `Paris` then EOS",
    "coding_completion": "completes add/subtract/multiply/divide pattern",
    "unknown_prose": "continues story prose",
}


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fmt2(value: float) -> str:
    return f"{value:.2f}"


def gib(n: int | float) -> float:
    return float(n) / (1024**3)


def merge_range(a: list[float], b: list[float]) -> tuple[float, float]:
    return min(a[0], b[0]), max(a[1], b[1])


def summary(benchmark_path: str, overlap_path: str, ledger_path: str, shared_matrix_path: str, missing_matrix_path: str) -> dict:
    benchmark = load(benchmark_path)
    overlap = load(overlap_path)
    ledger = load(ledger_path)
    shared = load(shared_matrix_path)
    missing = load(missing_matrix_path)

    totals = benchmark["totals"]
    overlap_totals = overlap["totals"]
    coverage = overlap_totals["pack_coverage_union"]
    top_shared = overlap["top_global_slots_by_trace_count"][0]
    matrix_ranges = {
        key: merge_range(shared["ranges"][key], missing["ranges"][key])
        for key in ("zero_code_fraction", "q_code_entropy_bits", "rank128_energy_fraction", "rank256_energy_fraction")
    }
    return {
        "kind": "qwen_prompt_behavior_readout",
        "compression_approved": False,
        "scope": "local_untrusted_mlx_q4_exact_sparse",
        "inputs": {
            "benchmark": benchmark_path,
            "overlap": overlap_path,
            "ledger": ledger_path,
            "shared_matrix": shared_matrix_path,
            "missing_matrix": missing_matrix_path,
        },
        "runtime": {
            "case_count": int(benchmark.get("case_count", len(benchmark["rows"]))),
            "generated_tokens": int(totals["generated_count"]),
            "wall_s": float(totals["wall_s"]),
            "max_rss_bytes": int(totals["max_rss_bytes"]),
            "max_rss_gib": gib(totals["max_rss_bytes"]),
        },
        "cases": [
            {
                "name": row["name"],
                "generated_count": int(row["generated_count"]),
                "wall_s": float(row["wall_s"]),
                "max_rss_bytes": int(row["max_rss_bytes"]),
                "max_rss_gib": gib(row["max_rss_bytes"]),
                "output_signal": OUTPUT_SIGNALS.get(row["name"], "see generated suffix"),
                "extension_pack_enabled": bool(row.get("extension_pack")),
            }
            for row in benchmark["rows"]
        ],
        "route_overlap": {
            "last_token_slots_per_case": int(overlap_totals["last_token_slots_per_case"]),
            "unique_layer_expert_slots_union": int(overlap_totals["unique_layer_expert_slots_union"]),
            "shared_slots_all_cases": int(overlap_totals["shared_slots_all_cases"]),
            "resident_slots": int(coverage["resident_slots"]),
            "resident_slot_fraction": float(coverage["resident_slot_fraction"]),
            "missing_slots": int(coverage["missing_slots"]),
            "missing_q4_mib": float(coverage["missing_q4_mib"]),
            "union_q4_mib": float(overlap_totals["union_q4_mib"]),
            "top_shared_anchor": {
                "slot": f"{top_shared['layer']}:{top_shared['expert']}",
                "trace_count": int(top_shared["trace_count"]),
                "summed_weight": float(top_shared["summed_weight"]),
                "resident": bool(top_shared["resident"]),
            },
            "top_missing_slots": [
                f"{row['layer']}:{row['expert']}"
                for row in overlap["top_missing_slots_by_summed_weight"][:5]
            ],
            "block_sparse_probe_leads_after_teacher": missing.get("block_sparse_probe_leads_after_teacher", []),
        },
        "matrix_ranges": {
            key: {"min": float(value[0]), "max": float(value[1])}
            for key, value in matrix_ranges.items()
        },
        "circuit_names": [row.get("name", "") for row in ledger.get("circuits", [])],
        "current_decision": ledger.get("current_decision", ""),
    }


def render(benchmark_path: str, overlap_path: str, ledger_path: str, shared_matrix_path: str, missing_matrix_path: str) -> str:
    benchmark = load(benchmark_path)
    overlap = load(overlap_path)
    ledger = load(ledger_path)
    shared = load(shared_matrix_path)
    missing = load(missing_matrix_path)

    totals = benchmark["totals"]
    overlap_totals = overlap["totals"]
    coverage = overlap_totals["pack_coverage_union"]
    top_shared = overlap["top_global_slots_by_trace_count"][0]
    missing_slots = [f"{row['layer']}:{row['expert']}" for row in overlap["top_missing_slots_by_summed_weight"][:5]]
    matrix_ranges = {
        key: merge_range(shared["ranges"][key], missing["ranges"][key])
        for key in ("zero_code_fraction", "q_code_entropy_bits", "rank128_energy_fraction", "rank256_energy_fraction")
    }
    circuit_names = [row.get("name", "") for row in ledger.get("circuits", [])]

    lines = [
        "# Qwen3.6 Prompt Behavior Readout",
        "",
        "Date: 2026-07-03",
        "",
        "Scope: local Unsloth MLX 4-bit source/sparse runtime only. This is not an",
        "official-teacher result and not compression approval.",
        "",
        "## Runtime Evidence",
        "",
        "Source artifacts:",
        "",
        "- benchmark:",
        f"  `{benchmark_path}`",
        "- last-token route overlap:",
        f"  `{overlap_path}`",
        "- current circuit ledger:",
        f"  `{ledger_path}`",
        "- shared-ish matrix summary:",
        f"  `{shared_matrix_path}`",
        "- K192-missing matrix summary:",
        f"  `{missing_matrix_path}`",
        "",
        f"Seven prompt families ran through the exact local sparse path under the 8 GiB",
        f"guard. Peak RSS was about {fmt2(gib(totals['max_rss_bytes']))} GiB and total wall time was about {fmt2(totals['wall_s'])} s for",
        f"{totals['generated_count']} generated tokens.",
        "",
        "| Case | Generated tokens | Wall s | Peak RSS GiB | Output signal |",
        "|---|---:|---:|---:|---|",
    ]
    for row in benchmark["rows"]:
        name = row["name"]
        lines.append(
            f"| `{name}` | {row['generated_count']} | {fmt2(row['wall_s'])} | "
            f"{fmt2(gib(row['max_rss_bytes']))} | {OUTPUT_SIGNALS.get(name, 'see generated suffix')} |"
        )

    lines += [
        "",
        "## Routing Shape",
        "",
        "Each final generated token selects 320 routed expert slots",
        "`40 layers * 8 routed experts`.",
        "",
        "Across the seven last-token traces:",
        "",
        f"- union: {overlap_totals['unique_layer_expert_slots_union']:,} unique layer/expert slots",
        f"- shared by all seven prompts: {overlap_totals['shared_slots_all_cases']} slots",
        f"- K192 resident coverage of union: {coverage['resident_slots']:,} slots, about {coverage['resident_slot_fraction'] * 100:.1f}%",
        f"- K192-missing union: {coverage['missing_slots']:,} slots, about {coverage['missing_q4_mib']:.1f} MiB q4",
        f"- full final-token union payload: about {overlap_totals['union_q4_mib'] / 1024:.2f} GiB q4",
        "",
        f"The strongest shared-ish anchor is `{top_shared['layer']}:{top_shared['expert']}`: it appears in {top_shared['trace_count']} of 7 prompt",
        "families, is already resident in K192, and has summed final-token route weight",
        f"about {top_shared['summed_weight']:.3f}. It is an exact cache/protection anchor, not a pruning target.",
        "",
        "The highest summed K192-missing final-token slots are:",
        "",
    ]
    lines += [f"- `{slot}`" for slot in missing_slots]
    lines += [
        "",
        "`14:104` and `6:187` are the only current block-sparse probe leads, and only",
        "after a trusted teacher opens the gate.",
        "",
        "## Matrix Readout",
        "",
        "The top shared-ish and K192-missing matrices are dense-looking:",
        "",
        f"- zero-code fraction is about {matrix_ranges['zero_code_fraction'][0] * 100:.2f}% to {matrix_ranges['zero_code_fraction'][1] * 100:.2f}%",
        f"- q4 code entropy is about {matrix_ranges['q_code_entropy_bits'][0]:.2f} to {matrix_ranges['q_code_entropy_bits'][1]:.2f} bits",
        f"- rank-128 energy is only about {matrix_ranges['rank128_energy_fraction'][0]:.2f} to {matrix_ranges['rank128_energy_fraction'][1]:.2f}",
        f"- rank-256 energy is only about {matrix_ranges['rank256_energy_fraction'][0]:.2f} to {matrix_ranges['rank256_energy_fraction'][1]:.2f}",
        "",
        "That means route reuse is useful for exact cache planning, but weak as evidence",
        "for low-rank replacement or block-sparse replacement.",
        "",
        "## Circuit Notes",
        "",
        "The current ledger has three prompt-local circuit rows:",
        "",
        "- `raw_france_adjective_iconic_vs_rich`: layer-22 expert 181 supports the",
        "  `iconic` continuation, while layer-31 expert 8 is a counter-feature; protect",
        "  both exact when selected on that circuit.",
        "- `tool_json_cache_hotspots`: repeated tool-JSON slots are cache/prefetch",
        "  signals only; ablations move logits enough to block pruning.",
        "- `late_lowweight_batch_pruning_probe`: late low-weight skipping has prompt",
        "  counterexamples and remains rejected as a general policy.",
        "",
        f"Ledger rows: {', '.join(f'`{name}`' for name in circuit_names)}.",
        "",
        "This is the current Anthropic-style lesson from the local evidence: behavior is",
        "prompt-local, circuits can be traced through routed experts, but reusable route",
        "mass is not a compression gate.",
        "",
        "## Current Decision",
        "",
        ledger.get("current_decision", "Continue exact sparse execution until the teacher gate passes."),
    ]
    return "\n".join(lines) + "\n"


def self_test() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        bench = root / "bench.json"
        overlap = root / "overlap.json"
        ledger = root / "ledger.json"
        shared = root / "shared.json"
        missing = root / "missing.json"
        bench.write_text(json.dumps({
            "rows": [{"name": "raw_france", "generated_count": 1, "wall_s": 2.0, "max_rss_bytes": 1024**3}],
            "totals": {"max_rss_bytes": 1024**3, "wall_s": 2.0, "generated_count": 1},
        }), encoding="utf-8")
        overlap.write_text(json.dumps({
            "totals": {
                "unique_layer_expert_slots_union": 3,
                "last_token_slots_per_case": 320,
                "shared_slots_all_cases": 0,
                "union_q4_mib": 6.0,
                "pack_coverage_union": {"resident_slots": 2, "resident_slot_fraction": 2 / 3, "missing_slots": 1, "missing_q4_mib": 2.0},
            },
            "top_global_slots_by_trace_count": [{"layer": 1, "expert": 2, "trace_count": 1, "summed_weight": 0.5, "resident": True}],
            "top_missing_slots_by_summed_weight": [{"layer": 3, "expert": 4}],
        }), encoding="utf-8")
        ledger.write_text(json.dumps({"circuits": [{"name": "a"}], "current_decision": "stop"}), encoding="utf-8")
        matrix = {"ranges": {"zero_code_fraction": [0.01, 0.02], "q_code_entropy_bits": [3.0, 3.5], "rank128_energy_fraction": [0.4, 0.5], "rank256_energy_fraction": [0.7, 0.8]}}
        shared.write_text(json.dumps(matrix), encoding="utf-8")
        missing.write_text(json.dumps(matrix), encoding="utf-8")
        text = render(str(bench), str(overlap), str(ledger), str(shared), str(missing))
        assert "raw_france" in text
        assert "union: 3 unique layer/expert slots" in text
        assert "`3:4`" in text
        doc = summary(str(bench), str(overlap), str(ledger), str(shared), str(missing))
        assert doc["runtime"]["generated_tokens"] == 1
        assert doc["route_overlap"]["top_missing_slots"] == ["3:4"]
        assert doc["compression_approved"] is False
    print("self-test passed")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark", default=DEFAULT_BENCHMARK)
    p.add_argument("--overlap", default=DEFAULT_OVERLAP)
    p.add_argument("--ledger", default=DEFAULT_LEDGER)
    p.add_argument("--shared-matrix", default=DEFAULT_SHARED_MATRIX)
    p.add_argument("--missing-matrix", default=DEFAULT_MISSING_MATRIX)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--json-out", default="", help=f"Optional machine-readable summary path, e.g. {DEFAULT_JSON_OUT}")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
        return 0
    text = render(args.benchmark, args.overlap, args.ledger, args.shared_matrix, args.missing_matrix)
    Path(args.out).write_text(text, encoding="utf-8")
    if args.json_out:
        doc = summary(args.benchmark, args.overlap, args.ledger, args.shared_matrix, args.missing_matrix)
        Path(args.json_out).write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
