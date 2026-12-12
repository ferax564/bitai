#!/usr/bin/env python3
"""Build the compact current Qwen circuit ledger from existing artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


DEFAULTS = {
    "status": "docs/plans/qwen3.6-current-plain-status.json",
    "action_gate": "docs/plans/qwen3.6-current-candidate-action-gate.json",
    "feedback_top4": "docs/plans/qwen3.6-feedback-top4-ablation-drift-summary.json",
    "protected_circuit": "docs/plans/qwen3.6-protected-expert-circuit-card.json",
    "margin_ledger": "docs/plans/qwen3.6-france-e181-margin-propagation-ledger.json",
    "layer26": "docs/plans/qwen3.6-france-e181-layer26-amplifier-summary.json",
    "attention27": "docs/plans/qwen3.6-france-e181-layer27-attn-head-summary.json",
    "rescue31": "docs/plans/qwen3.6-france-layer31-e8-rescue-ablation-summary.json",
    "hot_policy": "docs/plans/qwen3.6-current-hot-missing-policy-check.json",
    "lowweight_gate": "docs/plans/qwen3.6-late-lowweight100-ablation-gate.json",
    "protected_matrix": "docs/plans/qwen3.6-protected-expert-matrix-card.json",
    "gated_matrix": "docs/plans/qwen3.6-gated-candidate-expert-matrix-card.json",
    "hot_matrix": "docs/plans/qwen3.6-current-hot-missing-matrix-card.json",
    "last_token_shared_matrix": "docs/plans/qwen3.6-last-token-sharedish-top5-matrix-summary.json",
    "last_token_missing_matrix": "docs/plans/qwen3.6-last-token-missing-top5-matrix-summary.json",
    "block_sparse_probe_plan": "docs/plans/qwen3.6-block-sparse-probe-plan.json",
    "block_sparse_dryrun_estimate": "docs/plans/qwen3.6-block-sparse-dryrun-estimate.json",
}


def load(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def slot_id(row: dict[str, Any]) -> str:
    return row.get("slot") or f"{row.get('layer')}:{row.get('expert')}"


def lowrank_range(card: dict[str, Any], rank: int) -> list[float] | None:
    vals = []
    for slot in card.get("slots", []):
        for proj in (slot.get("projections") or {}).values():
            for item in proj.get("lowrank", []):
                if item.get("rank") == rank:
                    vals.append(float(item["energy_fraction"]))
    return [min(vals), max(vals)] if vals else None


def q_code_range(card: dict[str, Any], key: str) -> list[float] | None:
    vals = []
    for slot in card.get("slots", []):
        for proj in (slot.get("projections") or {}).values():
            q = proj.get("q_code") or {}
            if key in q:
                vals.append(float(q[key]))
    return [min(vals), max(vals)] if vals else None


def run_by_name(doc: dict[str, Any], name: str) -> dict[str, Any]:
    return next(row for row in doc.get("runs", []) if row.get("name") == name)


def compare_for(row: dict[str, Any]) -> dict[str, Any]:
    path = next((p for p in row.get("evidence", []) if p.endswith("-decode-ablation-compare.json")), "")
    return load(path) if path and Path(path).is_file() else {}


def hot_slots(policy: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for row in policy.get("rows", []):
        compare_path = next((p for p in row.get("evidence", []) if p.endswith("-decode-ablation-compare.json")), "")
        compare = compare_for(row)
        rows.append({
            "slot": row["slot"],
            "decision": row.get("decision"),
            "policy": row.get("policy"),
            "compare_artifact": compare_path,
            "token_ids_match": compare.get("token_ids_match"),
            "skipped_count": compare.get("skipped_count"),
            "skipped_weight_sum": compare.get("skipped_weight_sum"),
            "max_abs_selected_token_score_delta": compare.get("max_abs_selected_token_score_delta"),
            "role": "exact_cache_prefetch_only",
        })
    return rows


def matrix_readout(card: dict[str, Any], artifact: str, policy: str) -> dict[str, Any]:
    return {
        "artifact": artifact,
        "slots": [slot_id(row) for row in card.get("slots", [])],
        "q4_entropy_bits_range": q_code_range(card, "entropy_bits"),
        "zero_code_fraction_range": q_code_range(card, "zero_code_fraction"),
        "rank128_energy_range": lowrank_range(card, 128),
        "rank256_energy_range": lowrank_range(card, 256),
        "policy": policy,
    }


def matrix_summary_readout(summary: dict[str, Any], artifact: str) -> dict[str, Any]:
    return {
        "artifact": artifact,
        "kind": summary.get("kind"),
        "slots": [row.get("slot") for row in summary.get("slots", [])],
        "ranges": summary.get("ranges"),
        "block_sparse_probe_leads_after_teacher": summary.get("block_sparse_probe_leads_after_teacher") or [],
        "compression_approved": bool(summary.get("compression_approved")),
        "policy": summary.get("policy"),
    }


def block_sparse_probe_readout(plan: dict[str, Any], artifact: str) -> dict[str, Any]:
    gate = plan.get("compression_gate") or {}
    high = []
    for row in plan.get("rows", []):
        for proj in row.get("projection_candidates") or []:
            if proj.get("probe_priority") == "high":
                high.append({
                    "slot": row.get("slot"),
                    "projection": proj.get("projection"),
                    "block16x64_low_rms_lt_1e_2_fraction": proj.get("block16x64_low_rms_lt_1e_2_fraction"),
                })
    return {
        "artifact": artifact,
        "kind": plan.get("kind"),
        "slots": [row.get("slot") for row in plan.get("rows", [])],
        "high_priority_projection_probes": high,
        "compression_gate_status": gate.get("status"),
        "compression_allowed": bool(gate.get("compression_allowed")),
        "compression_approved": bool(plan.get("compression_approved")),
        "accepted_block_sparse_replacement_allowed": False,
        "policy": "future teacher-gated probes only; exact runtime now",
    }


def block_sparse_dryrun_readout(est: dict[str, Any], artifact: str) -> dict[str, Any]:
    high = est.get("high_priority_totals") or {}
    totals = est.get("totals") or {}
    return {
        "artifact": artifact,
        "kind": est.get("kind"),
        "compression_approved": bool(est.get("compression_approved")),
        "accepted_block_sparse_replacement_allowed": bool(est.get("accepted_block_sparse_replacement_allowed")),
        "exact_runtime_only_now": bool(est.get("exact_runtime_only_now")),
        "high_priority_payload_ratio_vs_dense": high.get("estimated_payload_ratio_vs_dense_projection"),
        "all_payload_ratio_vs_dense": totals.get("estimated_payload_ratio_vs_dense_projection"),
        "candidate_count": totals.get("candidate_count"),
        "policy": "storage sizing only; exact runtime now",
    }


def build(paths: dict[str, str]) -> dict[str, Any]:
    status = load(paths["status"])
    feedback_top4 = load(paths["feedback_top4"])
    protected_circuit = load(paths["protected_circuit"])
    margin_ledger = load(paths["margin_ledger"])
    layer26 = load(paths["layer26"])
    attention27 = load(paths["attention27"])
    rescue31 = load(paths["rescue31"])
    hot_policy = load(paths["hot_policy"])
    lowweight_gate = load(paths["lowweight_gate"])
    protected_matrix = load(paths["protected_matrix"])
    gated_matrix = load(paths["gated_matrix"])
    hot_matrix = load(paths["hot_matrix"])
    last_token_shared_matrix = load(paths["last_token_shared_matrix"])
    last_token_missing_matrix = load(paths["last_token_missing_matrix"])
    block_sparse_probe_plan = load(paths["block_sparse_probe_plan"])
    block_sparse_dryrun_estimate = load(paths["block_sparse_dryrun_estimate"])

    france = next(row for row in feedback_top4["rows"] if row["prompt_name"] == "raw_france_8tok")
    step8 = next(row for row in france["rows"] if row["step"] == 8)
    cards = {slot_id(card): card for card in protected_circuit.get("cards", [])}
    upstream = cards["22:181"]
    rescue_runs = {row["name"]: row for row in rescue31.get("runs", [])}
    failed_lowweight = [row for row in lowweight_gate.get("rows", []) if not row.get("pass")]

    return {
        "kind": "qwen_current_circuit_ledger",
        "scope": "Local Unsloth MLX q4 source/sparse evidence only; not official teacher evidence.",
        "compression_gate": {
            "status": status.get("compression_gate", {}).get("status"),
            "compression_allowed": status.get("compression_gate", {}).get("compression_allowed"),
            "action_gate_rows": status.get("candidate_action_gate", {}).get("row_count"),
            "action_gate_approved": status.get("candidate_action_gate", {}).get("approved_row_count"),
            "next_gate": status.get("next_gate"),
        },
        "runtime_status": {
            "source_status": status.get("source_status"),
            "sparse_status": status.get("sparse_status"),
            "source_top_text": (status.get("source") or {}).get("top_text"),
            "source_target_rank": (status.get("source") or {}).get("target_rank"),
            "max_rss_note": "All referenced ablation/runtime artifacts recorded max_rss_within_limit=true under 8 GiB unless noted per row.",
        },
        "circuits": [
            {
                "name": "raw_france_adjective_iconic_vs_rich",
                "prompt_context": "The capital of France is Paris, a city renowned for its",
                "baseline_text": france.get("baseline_text"),
                "ablation_text": france.get("ablated_text"),
                "first_token_diff_step": france.get("first_token_diff_step"),
                "dropped_feedback_layer_experts": france.get("dropped_layer_experts"),
                "skipped_feedback_count": france.get("skipped_feedback_count"),
                "skipped_feedback_mass": france.get("skipped_feedback_mass"),
                "max_hidden_rel_l2_before_or_at_flip": france.get("max_hidden_rel_l2"),
                "max_top256_js": france.get("max_top256_js"),
                "step8": {
                    "baseline_text": step8.get("baseline_text"),
                    "ablated_text": step8.get("ablated_text"),
                    "baseline_token_score_under_ablation_delta": step8.get("baseline_token_score_delta"),
                    "hidden_rel_l2": step8.get("hidden_rel_l2"),
                    "top20_overlap": step8.get("top20_overlap"),
                    "top256_js": step8.get("top256_js"),
                },
                "upstream_feature": {
                    "slot": "22:181",
                    "role": upstream.get("role"),
                    "route_weight": (upstream.get("route") or {}).get("weight"),
                    "route_rank": (upstream.get("route") or {}).get("rank"),
                    "direct_iconic_minus_rich": (upstream.get("direct_contribution_projection") or {}).get("iconic_minus_rich"),
                    "drop_first_diff_step": (upstream.get("drop_effect") or {}).get("closed_loop_effect", {}).get("first_token_diff_step"),
                    "drop_top1": (upstream.get("drop_effect") or {}).get("top1_when_dropped", {}).get("text"),
                    "drop_margin_delta_vs_baseline": (upstream.get("drop_effect") or {}).get("margin_delta_vs_baseline"),
                },
                "margin_propagation": {
                    "largest_damaging_transforms": margin_ledger.get("largest_damaging_transform_deltas", [])[:3],
                    "largest_compensating_transforms": margin_ledger.get("largest_compensating_transform_deltas", [])[:3],
                    "final_delta_at_layer39_post_layer": margin_ledger.get("final_delta_at_layer39_post_layer"),
                    "interpretation": margin_ledger.get("interpretation"),
                },
                "phase_and_component_notes": {
                    "layer26_route_overlap": layer26.get("route_overlap"),
                    "layer26_replaced_experts": layer26.get("replaced_experts"),
                    "layer26_interpretation": layer26.get("interpretation"),
                    "layer27_attention_interpretation": attention27.get("interpretation"),
                },
                "counter_feature": {
                    "slot": "31:8",
                    "drop_31_8_margin_delta_vs_baseline": run_by_name(rescue31, "drop_31_8").get("margin_delta_vs_baseline"),
                    "combined_drop_top1": run_by_name(rescue31, "drop_22_181_plus_31_8").get("top1", {}).get("text"),
                    "combined_drop_margin": run_by_name(rescue31, "drop_22_181_plus_31_8").get("iconic_minus_rich"),
                    "interpretation": rescue31.get("interpretation"),
                },
                "evidence": [
                    paths["feedback_top4"],
                    paths["protected_circuit"],
                    paths["margin_ledger"],
                    paths["layer26"],
                    paths["attention27"],
                    paths["rescue31"],
                ],
                "policy": "Protect 22:181 and 31:8 exact when selected on this prompt-local circuit; this is not a pruning rule.",
            },
            {
                "name": "tool_json_cache_hotspots",
                "prompt_context": "No-thinking tool JSON weather prompt",
                "hot_slots": hot_slots(hot_policy),
                "policy": "Route mass/reuse are exact cache and prefetch signals only. They are not compression gates.",
                "evidence": [
                    paths["hot_policy"],
                    paths["action_gate"],
                    "docs/plans/qwen3.6-tool-json-route-signal-ablation-summary.json",
                ],
            },
            {
                "name": "late_lowweight_batch_pruning_probe",
                "case_count": lowweight_gate.get("case_count"),
                "pass_count": lowweight_gate.get("pass_count"),
                "pass": lowweight_gate.get("pass"),
                "policy": lowweight_gate.get("policy"),
                "failed_cases": [
                    {
                        "artifact": row.get("artifact"),
                        "first_diff_step": row.get("first_diff_step"),
                        "baseline_text": row.get("baseline_text"),
                        "ablation_text": row.get("ablation_text"),
                        "max_abs_selected_token_score_delta": row.get("max_abs_selected_token_score_delta"),
                        "skipped_weight_sum": row.get("skipped_weight_sum"),
                    }
                    for row in failed_lowweight
                ],
                "evidence": [paths["lowweight_gate"]],
            },
        ],
        "matrix_compression_readout": {
            "protected_slots": matrix_readout(protected_matrix, paths["protected_matrix"], "dense-looking q4; exact protection only"),
            "gated_candidates": matrix_readout(gated_matrix, paths["gated_matrix"], "candidate triage only; no accepted replacement"),
            "hot_missing_cache_slots": matrix_readout(hot_matrix, paths["hot_matrix"], "exact fallback/cache targets only"),
            "last_token_sharedish_top5": matrix_summary_readout(last_token_shared_matrix, paths["last_token_shared_matrix"]),
            "last_token_missing_top5": matrix_summary_readout(last_token_missing_matrix, paths["last_token_missing_matrix"]),
            "block_sparse_probe_plan": block_sparse_probe_readout(block_sparse_probe_plan, paths["block_sparse_probe_plan"]),
            "block_sparse_dryrun_estimate": block_sparse_dryrun_readout(block_sparse_dryrun_estimate, paths["block_sparse_dryrun_estimate"]),
        },
        "current_decision": "Continue exact sparse MLX q4 execution and circuit tracing under 8 GiB. Do not approve pruning, low-rank replacement, or static packs until a trusted teacher and fidelity gate pass.",
        "inputs": {
            "status": paths["status"],
            "action_gate": paths["action_gate"],
        },
    }


def self_test() -> None:
    card = {
        "slots": [{
            "slot": "1:2",
            "projections": {
                "a": {"q_code": {"entropy_bits": 3.0, "zero_code_fraction": 0.1}, "lowrank": [{"rank": 128, "energy_fraction": 0.5}, {"rank": 256, "energy_fraction": 0.8}]},
                "b": {"q_code": {"entropy_bits": 3.5, "zero_code_fraction": 0.2}, "lowrank": [{"rank": 128, "energy_fraction": 0.6}, {"rank": 256, "energy_fraction": 0.9}]},
            },
        }],
    }
    assert slot_id({"layer": 1, "expert": 2}) == "1:2"
    assert lowrank_range(card, 128) == [0.5, 0.6]
    assert q_code_range(card, "entropy_bits") == [3.0, 3.5]
    assert matrix_readout(card, "x.json", "exact")["slots"] == ["1:2"]
    summary = {"kind": "x", "slots": [{"slot": "1:2"}], "compression_approved": False, "policy": "exact"}
    assert matrix_summary_readout(summary, "s.json")["slots"] == ["1:2"]
    assert matrix_summary_readout(summary, "s.json")["compression_approved"] is False
    plan = {
        "kind": "probe",
        "compression_gate": {"status": "WAITING_FOR_GOLDEN_TEACHER", "compression_allowed": False},
        "compression_approved": False,
        "rows": [{"slot": "3:4", "projection_candidates": [{"projection": "down_proj", "probe_priority": "high", "block16x64_low_rms_lt_1e_2_fraction": 0.75}]}],
    }
    readout = block_sparse_probe_readout(plan, "p.json")
    assert readout["slots"] == ["3:4"]
    assert readout["high_priority_projection_probes"][0]["projection"] == "down_proj"
    assert readout["accepted_block_sparse_replacement_allowed"] is False
    est = {
        "kind": "dryrun",
        "compression_approved": False,
        "accepted_block_sparse_replacement_allowed": False,
        "exact_runtime_only_now": True,
        "high_priority_totals": {"estimated_payload_ratio_vs_dense_projection": 0.2},
        "totals": {"candidate_count": 2, "estimated_payload_ratio_vs_dense_projection": 0.5},
    }
    dry = block_sparse_dryrun_readout(est, "d.json")
    assert dry["candidate_count"] == 2
    assert dry["high_priority_payload_ratio_vs_dense"] == 0.2
    assert dry["accepted_block_sparse_replacement_allowed"] is False
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    for key, default in DEFAULTS.items():
        p.add_argument(f"--{key.replace('_', '-')}", default=default)
    p.add_argument("--out", default="")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    paths = {key: getattr(args, key) for key in DEFAULTS}
    text = json.dumps(build(paths), indent=2, sort_keys=True) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
