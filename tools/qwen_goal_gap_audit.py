#!/usr/bin/env python3
"""Summarize current Qwen goal progress from status artifacts."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path


DEFAULT_STATUS = "docs/plans/qwen3.6-current-plain-status.json"
DEFAULT_PROMPT_BEHAVIOR = "docs/plans/qwen3.6-prompt-behavior-current.json"
DEFAULT_READINESS = "docs/plans/qwen3.6-golden-teacher-readiness.json"
DEFAULT_THINKING_MAP = "docs/plans/qwen3.6-thinking-map-current.md"
DEFAULT_STALE_ABLATION_AUDIT = "docs/plans/qwen3.6-stale-ablation-metadata-audit.json"
DEFAULT_OUT = "docs/plans/qwen3.6-goal-gap-audit.json"


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def item(name: str, status: str, evidence: list[str], note: str) -> dict:
    return {"name": name, "status": status, "evidence": evidence, "note": note}


def requirement(name: str, status: str, evidence: list[str], proof: str) -> dict:
    return {"name": name, "status": status, "evidence": evidence, "proof": proof}


def audit(
    status_path: str,
    prompt_behavior_path: str,
    readiness_path: str,
    thinking_map_path: str,
    stale_ablation_audit_path: str,
) -> dict:
    status = load(status_path)
    prompt = load(prompt_behavior_path)
    readiness = load(readiness_path)
    thinking_map_present = Path(thinking_map_path).is_file()
    stale_ablation_audit_present = Path(stale_ablation_audit_path).is_file()
    stale_ablation_audit = load(stale_ablation_audit_path) if stale_ablation_audit_present else {}
    gate = status.get("compression_gate") or {}
    returned_archive = gate.get("returned_archive") or {}
    behavior = status.get("prompt_behavior_readout") or {}
    under_8gb = float((prompt.get("runtime") or {}).get("max_rss_bytes", 10**18)) < 8 * 1024**3
    sparse_ok = status.get("sparse_status") == "SPARSE_OK_AGAINST_LOCAL_SOURCE" and status.get("sparse_fidelity_exact_topk_ok") is True
    teacher_ok = gate.get("status") == "SOURCE_TEACHER_TRUSTED" and gate.get("compression_allowed") is True
    compression_allowed = bool(gate.get("compression_allowed"))
    extension_gate = status.get("extension_profile_gate") or {}
    benchmark = status.get("runtime_benchmark_matrix") or {}
    standard_runtime_matrix = status.get("standard_runtime_matrix_coverage") or {}
    standard_cache_selector = status.get("standard_runtime_cache_policy_selector") or {}
    matrix_auto_runtime = status.get("matrix_auto_cache_policy_runtime_smoke") or {}
    matrix_extension_policy = status.get("matrix_extension_policy_consistency") or {}
    combined_auto_runtime = status.get("combined_auto_cache_extension_runtime_smoke") or {}
    exact_runtime = status.get("exact_runtime_invariant_smoke") or {}
    lowbit_linear_cache = status.get("lowbit_linear_cache_summary") or {}
    q4_probe = status.get("q4_native_stage_probe") or {}
    native_moe_gate = status.get("native_moe_layer_gate") or {}
    action_gate = status.get("candidate_action_gate") or {}
    block_plan = status.get("block_sparse_probe_plan") or {}
    compression_queue_prepared = (
        int(action_gate.get("row_count") or 0) > 0
        and int(action_gate.get("approved_row_count") or 0) == 0
        and action_gate.get("accepted_compression_action_allowed") is False
        and block_plan.get("compression_approved") is False
        and block_plan.get("exact_runtime_only_now") is True
    )
    exact_runtime_ok = (
        exact_runtime.get("pass") is True
        and int(exact_runtime.get("selected_expert_slots") or 0) > 0
        and exact_runtime.get("selected_expert_slots") == exact_runtime.get("exact_expert_slots_executed")
        and int(exact_runtime.get("missing_expert_slots") or 0) == 0
        and int(exact_runtime.get("skipped_expert_slots") or 0) == 0
        and int(exact_runtime.get("max_rss_bytes") or 10**18) < 8 * 1024**3
    )
    local_dir = status.get("local_dir") or ""
    local_snapshot = status.get("local_mlx_snapshot") or {}
    uses_unsloth_mlx_4bit = (
        status.get("local_dir_present") is True
        and "models--unsloth--Qwen3.6-35B-A3B-UD-MLX-4bit" in local_dir
        and local_snapshot.get("pass") is True
    )
    items = [
        item(
            "start_from_unsloth_mlx_4bit",
            "achieved_local" if uses_unsloth_mlx_4bit else "missing",
            [status_path],
            f"Current status verifies local MLX q4 snapshot pass={local_snapshot.get('pass')} local_dir={local_dir}.",
        ),
        item(
            "run_exact_sparse_under_8gb",
            "achieved_local" if under_8gb and exact_runtime_ok else "not_achieved",
            [prompt_behavior_path, status_path],
            f"Seven-prompt exact sparse readout peak RSS is {(prompt.get('runtime') or {}).get('max_rss_gib')} GiB, and exact top-8 invariant smoke executes all selected experts.",
        ),
        item(
            "preserve_exact_sparse_source",
            "achieved_local" if sparse_ok else "not_achieved",
            [status_path],
            "Sparse fidelity has exact top-k invariant against the local source.",
        ),
        item(
            "native_q4_exact_runtime",
            "achieved_local" if q4_probe.get("pass") else "partial",
            [status_path],
            "Native q4 expert/matrix probes are wired as exact runtime evidence only.",
        ),
        item(
            "native_moe_layer_default_guard",
            "achieved_local"
            if native_moe_gate.get("pass")
            and native_moe_gate.get("default_enabled") is False
            and native_moe_gate.get("compression_approved") is False
            else "partial",
            [status_path],
            "Native MoE-layer fused path is exact but remains experimental/off by default until it beats per-expert native q4 on broader traces.",
        ),
        item(
            "standard_runtime_benchmark_under_8gb",
            "achieved_local" if benchmark.get("pass") else "partial",
            [status_path],
            "Seven-prompt runtime benchmark is exact, under 8 GiB, and not a compression claim.",
        ),
        item(
            "standard_runtime_policy_matrix_complete",
            "achieved_local" if standard_runtime_matrix.get("pass") else "partial",
            [status_path],
            f"Standard exact cache-policy matrix coverage is {standard_runtime_matrix.get('covered_cells', 0)}/{standard_runtime_matrix.get('total_cells', 0)} cells and remains non-compression evidence.",
        ),
        item(
            "standard_runtime_auto_cache_selector",
            "achieved_local" if standard_cache_selector.get("pass") else "partial",
            [status_path],
            f"Matrix-backed auto-cache selector passes {standard_cache_selector.get('check_count', 0)} parser checks and defaults unknown prompts to {standard_cache_selector.get('unknown_prompt_policy')}.",
        ),
        item(
            "matrix_auto_cache_runtime_smoke",
            "achieved_local" if matrix_auto_runtime.get("pass") else "partial",
            [status_path],
            f"Matrix-backed auto-cache runtime smoke covers {matrix_auto_runtime.get('row_count', 0)} exact runs, max RSS {matrix_auto_runtime.get('max_rss_bytes')}, and executes {matrix_auto_runtime.get('total_exact_expert_slots_executed', 0)} selected experts.",
        ),
        item(
            "matrix_extension_policy_consistency",
            "achieved_local" if matrix_extension_policy.get("pass") else "partial",
            [status_path],
            f"Auto-extension matrix wrapper cases fall back through the q4-only selector for {matrix_extension_policy.get('q4_only_fallback_count', 0)} cases while compression stays closed.",
        ),
        item(
            "combined_auto_cache_extension_runtime_smoke",
            "achieved_local" if combined_auto_runtime.get("pass") else "partial",
            [status_path],
            f"Combined auto-cache plus auto-extension exact smoke covers {combined_auto_runtime.get('row_count', 0)} branches, max RSS {combined_auto_runtime.get('max_rss_bytes')}, and executes {combined_auto_runtime.get('total_exact_expert_slots_executed', 0)} selected experts.",
        ),
        item(
            "lowbit_linear_cache_exact_runtime",
            "achieved_local" if lowbit_linear_cache.get("pass") else "partial",
            [status_path],
            f"Lowbit qlinear cache preserves token and route IDs across {lowbit_linear_cache.get('case_count', 0)} exact local-source cases, max RSS {lowbit_linear_cache.get('max_rss_bytes')}.",
        ),
        item(
            "exact_hot_missing_extension_cache",
            "achieved_local" if extension_gate.get("pass") and extension_gate.get("compression_approved") is False else "partial",
            [status_path],
            "Profile-gated extension pack reduces exact source fallback for measured prompts without pruning or approximation.",
        ),
        item(
            "ds4_style_sparse_runner_shape",
            "achieved_local" if sparse_ok and exact_runtime_ok and extension_gate.get("pass") and thinking_map_present else "partial",
            [status_path, thinking_map_path],
            "Current path has the DS4-style narrow exact runner/cache/fixture shape, but not accepted compression.",
        ),
        item(
            "matrix_interpretability_readout",
            "achieved_local" if q4_probe.get("pass") and behavior.get("pass") and thinking_map_present else "partial",
            [status_path, prompt_behavior_path, thinking_map_path],
            "Parsed prompt-behavior and thinking-map evidence record q4 entropy, zero-code fraction, rank energy, and block hints.",
        ),
        item(
            "teacher_gated_compression_queue_prepared",
            "achieved_local" if compression_queue_prepared else "partial",
            [status_path, thinking_map_path],
            "Candidate action gate and block-sparse probe queue are prepared, with zero accepted compression actions.",
        ),
        item(
            "legacy_ablation_metadata_quarantined",
            "achieved_local"
            if stale_ablation_audit_present
            and stale_ablation_audit.get("compression_approved") is False
            and stale_ablation_audit.get("decision")
            == "legacy_false_compression_candidate_ablation_artifacts_are_interpretability_only_not_exact_runtime_evidence"
            else "missing",
            [stale_ablation_audit_path],
            f"Legacy ablation audit marks {stale_ablation_audit.get('stale_false_compression_candidate_count', 0)} old ablation artifacts as interpretability-only evidence.",
        ),
        item(
            "study_prompt_routing_and_circuits",
            "achieved_local" if behavior.get("pass") and thinking_map_present else "partial",
            [prompt_behavior_path, thinking_map_path, status_path],
            "Prompt behavior readout and thinking map record route overlap, matrix ranges, and circuit names.",
        ),
        item(
            "trusted_teacher",
            "missing",
            [readiness_path, status_path],
            f"Teacher gate is {gate.get('status')}; readiness is {readiness.get('status')}; returned archive present is {bool(returned_archive.get('present'))}.",
        ),
        item(
            "accepted_compression_or_pruning",
            "blocked",
            [status_path],
            "Compression remains closed until the trusted teacher and fidelity gates pass.",
        ),
        item(
            "final_goal_complete",
            "not_complete",
            [status_path, prompt_behavior_path, readiness_path],
            "Local exact sparse mechanics work, but trusted teacher and accepted compression are still missing.",
        ),
    ]
    objective_requirements = [
        requirement(
            "start_from_unsloth_quantized_mlx",
            "achieved_local" if uses_unsloth_mlx_4bit else "missing",
            [status_path],
            "Local status verifies an Unsloth Qwen3.6 35B A3B UD MLX 4-bit snapshot with config, tokenizer, safetensors index, q4 quantization, and MoE shape.",
        ),
        requirement(
            "run_within_8gb_ram",
            "achieved_local" if under_8gb and exact_runtime_ok and benchmark.get("pass") and standard_runtime_matrix.get("pass") and standard_cache_selector.get("pass") and matrix_auto_runtime.get("pass") and matrix_extension_policy.get("pass") and combined_auto_runtime.get("pass") else "partial",
            [prompt_behavior_path, status_path],
            "Exact sparse runtime evidence stays below the 8 GiB guard, including the standardized cache-policy matrix, selector, extension-wrapper consistency, combined selector smoke, and runtime-smoke coverage.",
        ),
        requirement(
            "study_prompt_expert_firing",
            "achieved_local" if behavior.get("pass") and thinking_map_present else "partial",
            [prompt_behavior_path, thinking_map_path],
            "Prompt behavior readout and thinking map summarize routed expert firing across seven prompt families.",
        ),
        requirement(
            "understand_matrix_meaning",
            "achieved_local" if q4_probe.get("pass") and behavior.get("pass") and thinking_map_present else "partial",
            [prompt_behavior_path, thinking_map_path, status_path],
            "Parsed matrix readout interprets q4 code occupancy, entropy, low-rank energy, and block hints.",
        ),
        requirement(
            "apply_ds4_sparse_runtime_concepts",
            "achieved_local" if sparse_ok and exact_runtime_ok and extension_gate.get("pass") else "partial",
            [thinking_map_path, status_path],
            "Current path has exact sparse runner/cache/fallback/fixture shape, without claiming compression.",
        ),
        requirement(
            "experiment_with_pruning_or_compression",
            "prepared_but_blocked" if compression_queue_prepared else "partial",
            [status_path, thinking_map_path],
            "Candidate queue exists, but accepted pruning/compression is blocked until trusted teacher parity.",
        ),
        requirement(
            "trusted_teacher_fidelity",
            "missing",
            [readiness_path, status_path],
            "No official/native teacher return is present locally.",
        ),
        requirement(
            "accepted_compressed_runtime",
            "not_achieved",
            [status_path],
            "Compression gate is still closed, so no compressed runtime is accepted.",
        ),
    ]
    return {
        "kind": "qwen_goal_gap_audit",
        "status": "in_progress",
        "final_goal_complete": False,
        "compression_allowed": compression_allowed,
        "trusted_teacher": teacher_ok,
        "local_dir": local_dir,
        "local_dir_present": bool(status.get("local_dir_present")),
        "uses_unsloth_mlx_4bit": uses_unsloth_mlx_4bit,
        "official_golden_present_locally": bool(readiness.get("official_golden_present_locally") or gate.get("golden_present")),
        "returned_archive_present": bool(returned_archive.get("present")),
        "returned_archive_candidate_count": int(returned_archive.get("candidate_count") or 0),
        "returned_archive_candidates": returned_archive.get("candidates") or [],
        "thinking_map_present": thinking_map_present,
        "thinking_map": thinking_map_path,
        "stale_ablation_audit_present": stale_ablation_audit_present,
        "stale_ablation_audit": stale_ablation_audit_path,
        "stale_ablation_artifacts": stale_ablation_audit.get("stale_false_compression_candidate_count", 0),
        "items": items,
        "objective_requirements": objective_requirements,
        "next_step": "import_official_or_native_golden_teacher" if not teacher_ok else "run_teacher_gated_compression_experiments",
    }


def self_test() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        status = root / "status.json"
        prompt = root / "prompt.json"
        ready = root / "ready.json"
        thinking = root / "thinking.md"
        stale_ablation_audit = root / "stale_ablation_audit.json"
        status.write_text(json.dumps({
            "compression_gate": {"status": "WAITING_FOR_GOLDEN_TEACHER", "compression_allowed": False},
            "local_dir": "/tmp/models--unsloth--Qwen3.6-35B-A3B-UD-MLX-4bit/snapshots/test",
            "local_dir_present": True,
            "local_mlx_snapshot": {"pass": True},
            "sparse_status": "SPARSE_OK_AGAINST_LOCAL_SOURCE",
            "sparse_fidelity_exact_topk_ok": True,
            "prompt_behavior_readout": {"pass": True},
            "extension_profile_gate": {"pass": True, "compression_approved": False},
            "runtime_benchmark_matrix": {"pass": True},
            "standard_runtime_matrix_coverage": {
                "pass": True,
                "covered_cells": 35,
                "total_cells": 35,
                "compression_approved": False,
                "teacher_gate_required_for_compression": True,
            },
            "standard_runtime_cache_policy_selector": {
                "pass": True,
                "check_count": 8,
                "unknown_prompt_policy": "exact_lru_512_32tok",
            },
            "matrix_auto_cache_policy_runtime_smoke": {
                "pass": True,
                "row_count": 2,
                "max_rss_bytes": 3,
                "total_exact_expert_slots_executed": 24,
            },
            "matrix_extension_policy_consistency": {
                "pass": True,
                "q4_only_fallback_count": 1,
            },
            "combined_auto_cache_extension_runtime_smoke": {
                "pass": True,
                "row_count": 3,
                "max_rss_bytes": 3,
                "total_exact_expert_slots_executed": 48,
            },
            "exact_runtime_invariant_smoke": {
                "pass": True,
                "selected_expert_slots": 16,
                "exact_expert_slots_executed": 16,
                "missing_expert_slots": 0,
                "skipped_expert_slots": 0,
                "max_rss_bytes": 3,
            },
            "lowbit_linear_cache_summary": {"pass": True, "case_count": 4, "max_rss_bytes": 3},
            "q4_native_stage_probe": {"pass": True},
            "native_moe_layer_gate": {"pass": True, "default_enabled": False, "compression_approved": False},
            "candidate_action_gate": {
                "row_count": 1,
                "approved_row_count": 0,
                "accepted_compression_action_allowed": False,
            },
            "block_sparse_probe_plan": {"compression_approved": False, "exact_runtime_only_now": True},
        }), encoding="utf-8")
        prompt.write_text(json.dumps({"runtime": {"max_rss_bytes": 3, "max_rss_gib": 1.0}}), encoding="utf-8")
        ready.write_text(json.dumps({"status": "READY_FOR_EXTERNAL_OFFICIAL_DUMP"}), encoding="utf-8")
        thinking.write_text("# Thinking map\n", encoding="utf-8")
        stale_ablation_audit.write_text(json.dumps({
            "kind": "qwen_stale_ablation_metadata_audit",
            "compression_approved": False,
            "decision": "legacy_false_compression_candidate_ablation_artifacts_are_interpretability_only_not_exact_runtime_evidence",
            "stale_false_compression_candidate_count": 1,
        }), encoding="utf-8")
        doc = audit(str(status), str(prompt), str(ready), str(thinking), str(stale_ablation_audit))
        assert doc["status"] == "in_progress"
        assert doc["final_goal_complete"] is False
        assert doc["compression_allowed"] is False
        assert doc["uses_unsloth_mlx_4bit"] is True
        assert doc["returned_archive_present"] is False
        assert doc["thinking_map_present"] is True
        assert doc["stale_ablation_audit_present"] is True
        assert doc["stale_ablation_artifacts"] == 1
        assert [row["status"] for row in doc["items"] if row["name"] == "trusted_teacher"] == ["missing"]
        assert [row["status"] for row in doc["items"] if row["name"] == "start_from_unsloth_mlx_4bit"] == ["achieved_local"]
        assert [row["status"] for row in doc["items"] if row["name"] == "legacy_ablation_metadata_quarantined"] == ["achieved_local"]
        assert [row["status"] for row in doc["items"] if row["name"] == "exact_hot_missing_extension_cache"] == ["achieved_local"]
        assert [row["status"] for row in doc["items"] if row["name"] == "native_moe_layer_default_guard"] == ["achieved_local"]
        assert [row["status"] for row in doc["items"] if row["name"] == "standard_runtime_policy_matrix_complete"] == ["achieved_local"]
        assert [row["status"] for row in doc["items"] if row["name"] == "standard_runtime_auto_cache_selector"] == ["achieved_local"]
        assert [row["status"] for row in doc["items"] if row["name"] == "matrix_auto_cache_runtime_smoke"] == ["achieved_local"]
        assert [row["status"] for row in doc["items"] if row["name"] == "matrix_extension_policy_consistency"] == ["achieved_local"]
        assert [row["status"] for row in doc["items"] if row["name"] == "combined_auto_cache_extension_runtime_smoke"] == ["achieved_local"]
        assert [row["status"] for row in doc["items"] if row["name"] == "lowbit_linear_cache_exact_runtime"] == ["achieved_local"]
        assert [row["status"] for row in doc["items"] if row["name"] == "ds4_style_sparse_runner_shape"] == ["achieved_local"]
        assert [row["status"] for row in doc["items"] if row["name"] == "matrix_interpretability_readout"] == ["achieved_local"]
        assert [row["status"] for row in doc["items"] if row["name"] == "teacher_gated_compression_queue_prepared"] == ["achieved_local"]
        reqs = {row["name"]: row["status"] for row in doc["objective_requirements"]}
        assert reqs["start_from_unsloth_quantized_mlx"] == "achieved_local"
        assert reqs["run_within_8gb_ram"] == "achieved_local"
        assert reqs["accepted_compressed_runtime"] == "not_achieved"
        stale_status = load(str(status))
        stale_status["prompt_behavior_readout"] = {"pass": False}
        status.write_text(json.dumps(stale_status), encoding="utf-8")
        stale_doc = audit(str(status), str(prompt), str(ready), str(thinking), str(stale_ablation_audit))
        assert [row["status"] for row in stale_doc["items"] if row["name"] == "matrix_interpretability_readout"] == ["partial"]
        stale_reqs = {row["name"]: row["status"] for row in stale_doc["objective_requirements"]}
        assert stale_reqs["understand_matrix_meaning"] == "partial"
        stale_status = load(str(status))
        stale_status["prompt_behavior_readout"] = {"pass": True}
        stale_status["exact_runtime_invariant_smoke"] = {
            "pass": False,
            "selected_expert_slots": 16,
            "exact_expert_slots_executed": 15,
            "missing_expert_slots": 1,
            "skipped_expert_slots": 0,
            "max_rss_bytes": 3,
        }
        status.write_text(json.dumps(stale_status), encoding="utf-8")
        stale_doc = audit(str(status), str(prompt), str(ready), str(thinking), str(stale_ablation_audit))
        assert [row["status"] for row in stale_doc["items"] if row["name"] == "run_exact_sparse_under_8gb"] == ["not_achieved"]
        assert [row["status"] for row in stale_doc["items"] if row["name"] == "ds4_style_sparse_runner_shape"] == ["partial"]
        stale_reqs = {row["name"]: row["status"] for row in stale_doc["objective_requirements"]}
        assert stale_reqs["run_within_8gb_ram"] == "partial"
        assert stale_reqs["apply_ds4_sparse_runtime_concepts"] == "partial"
        stale_status = load(str(status))
        stale_status["prompt_behavior_readout"] = {"pass": True}
        stale_status["exact_runtime_invariant_smoke"] = {
            "pass": True,
            "selected_expert_slots": 16,
            "exact_expert_slots_executed": 16,
            "missing_expert_slots": 0,
            "skipped_expert_slots": 0,
            "max_rss_bytes": 3,
        }
        stale_status["block_sparse_probe_plan"] = {"compression_approved": False, "exact_runtime_only_now": False}
        status.write_text(json.dumps(stale_status), encoding="utf-8")
        stale_doc = audit(str(status), str(prompt), str(ready), str(thinking), str(stale_ablation_audit))
        assert [row["status"] for row in stale_doc["items"] if row["name"] == "teacher_gated_compression_queue_prepared"] == ["partial"]
        stale_reqs = {row["name"]: row["status"] for row in stale_doc["objective_requirements"]}
        assert stale_reqs["experiment_with_pruning_or_compression"] == "partial"
        stale_status = load(str(status))
        stale_status["local_mlx_snapshot"] = {"pass": False}
        stale_status["block_sparse_probe_plan"] = {"compression_approved": False, "exact_runtime_only_now": True}
        status.write_text(json.dumps(stale_status), encoding="utf-8")
        stale_doc = audit(str(status), str(prompt), str(ready), str(thinking), str(stale_ablation_audit))
        assert stale_doc["uses_unsloth_mlx_4bit"] is False
        assert [row["status"] for row in stale_doc["items"] if row["name"] == "start_from_unsloth_mlx_4bit"] == ["missing"]
        stale_reqs = {row["name"]: row["status"] for row in stale_doc["objective_requirements"]}
        assert stale_reqs["start_from_unsloth_quantized_mlx"] == "missing"
    print("self-test passed")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--status", default=DEFAULT_STATUS)
    p.add_argument("--prompt-behavior", default=DEFAULT_PROMPT_BEHAVIOR)
    p.add_argument("--readiness", default=DEFAULT_READINESS)
    p.add_argument("--thinking-map", default=DEFAULT_THINKING_MAP)
    p.add_argument("--stale-ablation-audit", default=DEFAULT_STALE_ABLATION_AUDIT)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
        return 0
    doc = audit(args.status, args.prompt_behavior, args.readiness, args.thinking_map, args.stale_ablation_audit)
    Path(args.out).write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
