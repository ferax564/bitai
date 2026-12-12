#!/usr/bin/env python3
"""Summarize current Qwen source/sparse status from existing artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tarfile
import tempfile
from pathlib import Path


DEFAULT_LOCAL_DIR = str(Path.home() / ".cache/huggingface/hub/models--unsloth--Qwen3.6-35B-A3B-UD-MLX-4bit/snapshots/6700c3e5bdeb050a379c8d2a4133f43f3647f20f")
DEFAULT_FIDELITY = "docs/plans/qwen3.6-rmsnorm-plain-k192-load-missing-fidelity.json"
DEFAULT_CANDIDATE_ACTION_GATE = "docs/plans/qwen3.6-current-candidate-action-gate.json"
DEFAULT_BLOCK_SPARSE_PROBE_PLAN = "docs/plans/qwen3.6-block-sparse-probe-plan.json"
DEFAULT_BLOCK_SPARSE_DRYRUN_ESTIMATE = "docs/plans/qwen3.6-block-sparse-dryrun-estimate.json"
DEFAULT_Q4_NATIVE_STAGE_PROBE = "docs/plans/qwen3.6-q4-native-stage-probe-summary.json"
DEFAULT_CIRCUIT_LEDGER = "docs/plans/qwen3.6-current-circuit-ledger.json"
DEFAULT_PROMPT_BEHAVIOR = "docs/plans/qwen3.6-prompt-behavior-current.json"
DEFAULT_ARITHMETIC_SOURCE_QUALITY = "docs/plans/qwen3.6-arithmetic-source-failure-current-summary.json"
DEFAULT_EXTENSION_PROFILE_GATE = "docs/plans/qwen3.6-extension-pack-profile-gate.json"
DEFAULT_BENCHMARK_PROMPTS = "docs/plans/qwen3.6-runtime-benchmark-prompts.jsonl"
DEFAULT_BENCHMARK_SUMMARY = "docs/plans/qwen3.6-runtime-benchmark-7prompt-32tok-autoextension-lowbitlinear1428.json"
DEFAULT_ROUTE_OVERLAP = "docs/plans/qwen3.6-runtime-benchmark-7prompt-last-token-route-overlap.json"
DEFAULT_EXACT_RUNTIME_INVARIANT = "docs/plans/qwen3.6-runtime-benchmark-smoke-current-invariant.json"
DEFAULT_NATIVE_MOE_LAYER_GATE = "docs/plans/qwen3.6-runtime-raw-france-8tok-native-q4-vs-moe-layer-accumdown-compare.json"
DEFAULT_STANDARD_RUNTIME_MATRIX_COVERAGE = "docs/plans/qwen3.6-standard-runtime-matrix-coverage.json"
DEFAULT_STANDARD_RUNTIME_CACHE_POLICY_SELECTOR = "docs/plans/qwen3.6-standard-runtime-cache-policy-selector-smoke.json"
DEFAULT_MATRIX_AUTO_CACHE_POLICY_RUNTIME_SMOKE = "docs/plans/qwen3.6-matrix-auto-cache-policy-runtime-smoke-summary.json"
DEFAULT_MATRIX_EXTENSION_POLICY_CONSISTENCY = "docs/plans/qwen3.6-matrix-extension-policy-consistency.json"
DEFAULT_COMBINED_AUTO_CACHE_EXTENSION_RUNTIME_SMOKE = "docs/plans/qwen3.6-combined-auto-cache-extension-runtime-smoke-summary.json"
DEFAULT_LOWBIT_LINEAR_CACHE_SUMMARY = "docs/plans/qwen3.6-auto-schedule-cache-policy-lowbit-linear-cache1536-summary.json"
DEFAULT_STALE_ABLATION_AUDIT = "docs/plans/qwen3.6-stale-ablation-metadata-audit.json"

REQUIRED_HANDOFF_MEMBERS = [
    "docs/plans/qwen3.6-golden-prompt-ids/input_ids.npy",
    "docs/plans/qwen3.6-golden-prompt-ids/attention_mask.npy",
    "docs/plans/qwen3.6-golden-prompt-ids/cache_position.npy",
    "docs/plans/qwen3.6-golden-prompt-ids/lengths.npy",
    "docs/plans/qwen3.6-golden-prompt-ids/prompts.jsonl",
    "docs/plans/qwen3.6-golden-prompt-ids/prompt_tokens.json",
    "docs/plans/qwen3.6-golden-prompt-ids/manifest.json",
    "docs/plans/qwen3.6-golden-prompts.jsonl",
    "docs/plans/qwen3.6-golden-teacher-handoff.md",
    "docs/plans/qwen3.6-project-status.md",
    "docs/plans/qwen3.6-runtime-benchmark-prompts.jsonl",
    "docs/plans/qwen3.6-runtime-benchmark-7prompt-32tok-autoextension-lowbitlinear1428.json",
    "docs/plans/qwen3.6-current-candidate-action-gate.json",
    "docs/plans/qwen3.6-extension-pack-profile-gate.json",
    "docs/plans/qwen3.6-runtime-raw-france-8tok-native-q4-vs-moe-layer-accumdown-compare.json",
    "docs/plans/qwen3.6-prompt-behavior-current.json",
    "docs/plans/qwen3.6-q4-native-stage-probe-summary.json",
    "docs/plans/qwen3.6-runtime-benchmark-7prompt-last-token-route-overlap.json",
    "docs/plans/qwen3.6-auto-schedule-cache-policy-lowbit-linear-cache1536-summary.json",
    "tools/qwen_dump_prompt_ids.py",
    "tools/qwen_dump_golden_teacher.py",
    "tools/qwen_inspect_wrapper.py",
    "tools/qwen_cache_parity.py",
    "tools/qwen_check_golden_sanity.py",
    "tools/qwen_compare_source_to_golden.py",
    "tools/qwen_current_status.py",
    "tools/qwen_import_golden_return.py",
    "tools/qwen_sparse_cached_generate.py",
]


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def local_mlx_snapshot_status(local_dir: str) -> dict:
    row = {"path": local_dir, "present": False, "pass": False}
    if not local_dir:
        return row
    root = Path(local_dir)
    required = ("config.json", "tokenizer.json", "model.safetensors.index.json")
    files = {name: (root / name).is_file() for name in required}
    row.update({
        "present": root.is_dir(),
        "repo_id_ok": "models--unsloth--Qwen3.6-35B-A3B-UD-MLX-4bit" in local_dir,
        "required_files": files,
        "required_files_present": all(files.values()),
        "safetensors_shard_count": len(list(root.glob("*.safetensors"))) if root.is_dir() else 0,
    })
    if not row["required_files_present"]:
        return row
    try:
        config = load_json(str(root / "config.json"))
        index = load_json(str(root / "model.safetensors.index.json"))
    except Exception as exc:  # ponytail: status reporter only, surface parse failures.
        row["error"] = str(exc)
        return row
    text = config.get("text_config") or {}
    quant = config.get("quantization_config") or {}
    quant_entries = [value for value in quant.values() if isinstance(value, dict)]
    weight_map = index.get("weight_map") or {}
    metadata = index.get("metadata") or {}
    row.update({
        "model_type": config.get("model_type"),
        "model_type_ok": config.get("model_type") == "qwen3_5_moe",
        "architectures": config.get("architectures") or [],
        "architecture_ok": "Qwen3_5MoeForConditionalGeneration" in (config.get("architectures") or []),
        "tie_word_embeddings": config.get("tie_word_embeddings"),
        "tie_word_embeddings_ok": config.get("tie_word_embeddings") is False,
        "hidden_size": text.get("hidden_size"),
        "num_hidden_layers": text.get("num_hidden_layers"),
        "num_experts": text.get("num_experts"),
        "num_experts_per_tok": text.get("num_experts_per_tok"),
        "vocab_size": text.get("vocab_size"),
        "moe_shape_ok": (
            text.get("hidden_size") == 2048
            and text.get("num_hidden_layers") == 40
            and text.get("num_experts") == 256
            and text.get("num_experts_per_tok") == 8
            and text.get("vocab_size") == 248320
        ),
        "quantization_bits": quant.get("bits"),
        "quantization_group_size": quant.get("group_size"),
        "quantization_mode": quant.get("mode"),
        "quantized_linear_entry_count": len(quant_entries),
        "q4_entry_count": sum(1 for value in quant_entries if value.get("bits") == 4),
        "q8_entry_count": sum(1 for value in quant_entries if value.get("bits") == 8),
        "weight_map_count": len(weight_map),
        "total_size_bytes": metadata.get("total_size"),
    })
    row["quantization_ok"] = (
        row["quantization_bits"] == 4
        and row["quantization_group_size"] == 64
        and row["quantization_mode"] == "affine"
        and row["q4_entry_count"] > 0
    )
    row["pass"] = (
        row["present"]
        and row["repo_id_ok"]
        and row["required_files_present"]
        and row["safetensors_shard_count"] > 0
        and row["model_type_ok"]
        and row["architecture_ok"]
        and row["tie_word_embeddings_ok"]
        and row["moe_shape_ok"]
        and row["quantization_ok"]
        and row["weight_map_count"] > 0
        and int(row["total_size_bytes"] or 0) > 10 * 1024**3
    )
    return row


def cache_plan_summary(cache_plan: dict | None) -> dict | None:
    if not cache_plan:
        return None
    totals = cache_plan["totals"]
    return {
        "artifact": cache_plan.get("artifact"),
        "kind": cache_plan.get("kind"),
        "selected_expert_slots": totals["selected_expert_slots"],
        "resident_hit_slots": totals["resident_hit_slots"],
        "missing_slots": totals["missing_slots"],
        "missing_q4_source_bytes": totals["missing_q4_source_bytes"],
        "missing_dense_dequant_bytes": totals["missing_dense_dequant_bytes"],
        "fits_budget_q4_missing_only": cache_plan.get("fits_budget_q4_missing_only"),
        "fits_budget_dense_missing_only": cache_plan.get("fits_budget_dense_missing_only"),
        "max_layer_missing_dense_dequant_bytes": (cache_plan.get("max_layer_missing_dense_dequant") or {}).get("missing_dense_dequant_bytes"),
    }


def mlx_runtime_smoke_status(path: str) -> dict:
    if not path:
        return {"artifact": "", "present": False, "pass": False}
    smoke_path = Path(path)
    row = {"artifact": path, "present": smoke_path.is_file(), "pass": False}
    if not smoke_path.is_file():
        return row
    try:
        smoke = load_json(str(smoke_path))
    except Exception as exc:  # ponytail: status reporter only, keep parse errors visible.
        row["error"] = str(exc)
        return row
    row.update({
        "kind": smoke.get("kind"),
        "status": smoke.get("status"),
        "modules": smoke.get("modules"),
        "max_rss_bytes": smoke.get("max_rss_bytes"),
        "max_rss_limit_bytes": smoke.get("max_rss_limit_bytes"),
        "max_rss_within_limit": smoke.get("max_rss_within_limit"),
        "wall_s": smoke.get("wall_s"),
        "returncode": smoke.get("returncode"),
        "pass": bool(smoke.get("pass")),
    })
    return row


def prompted_q4_smoke_status(path: str) -> dict:
    if not path:
        return {"artifact": "", "present": False, "pass": False}
    smoke_path = Path(path)
    row = {"artifact": path, "present": smoke_path.is_file(), "pass": False}
    if not smoke_path.is_file():
        return row
    try:
        smoke = load_json(str(smoke_path))
    except Exception as exc:  # ponytail: status reporter only, keep parse errors visible.
        row["error"] = str(exc)
        return row
    stats = smoke.get("stats") or {}
    top_logits = smoke.get("top_logits") or []
    steps = smoke.get("steps") or []
    if not top_logits and steps:
        top_logits = steps[-1].get("top_logits") or []
    top_token = top_logits[0] if top_logits else None
    forward_source_q4 = [int(step.get("forward_source_q4_bytes", 0)) for step in steps]
    row.update({
        "kind": smoke.get("kind"),
        "input_mode": smoke.get("input_mode"),
        "rmsnorm_mode": smoke.get("rmsnorm_mode"),
        "layer": smoke.get("layer"),
        "layers_run": smoke.get("layers_run"),
        "steps_requested": smoke.get("steps_requested"),
        "generated_text": smoke.get("generated_text"),
        "final_text": smoke.get("final_text"),
        "topk": smoke.get("topk"),
        "top_logits_count": len(top_logits),
        "top_token": top_token,
        "all_topk_loaded_from_source_q4": smoke.get("all_topk_loaded_from_source_q4"),
        "fallback_source_quant_bytes": stats.get("fallback_source_quant_bytes") if stats else (max(forward_source_q4) if forward_source_q4 else None),
        "max_forward_source_q4_bytes": max(forward_source_q4) if forward_source_q4 else None,
        "total_forward_source_q4_bytes": sum(forward_source_q4) if forward_source_q4 else None,
        "max_rss_bytes": smoke.get("max_rss_bytes"),
        "max_rss_limit_bytes": smoke.get("max_rss_limit_bytes"),
        "max_rss_within_limit": smoke.get("max_rss_within_limit"),
        "wall_s": smoke.get("wall_s"),
        "pass": bool(smoke.get("pass")),
    })
    return row


def cached_decode_compare_status(path: str) -> dict:
    if not path:
        return {"artifact": "", "present": False, "pass": False}
    compare_path = Path(path)
    row = {"artifact": path, "present": compare_path.is_file(), "pass": False}
    if not compare_path.is_file():
        return row
    try:
        compare = load_json(str(compare_path))
    except Exception as exc:  # ponytail: status reporter only, keep parse errors visible.
        row["error"] = str(exc)
        return row
    row.update({
        "kind": compare.get("kind"),
        "cached_text": compare.get("cached_text"),
        "cached_tokens": compare.get("cached_tokens"),
        "recompute3_prefix_match": bool(compare.get("recompute3_prefix_match")),
        "historical8_match": bool(compare.get("historical8_match")),
        "cached_wall_s": compare.get("cached_wall_s"),
        "cached_max_rss_bytes": compare.get("cached_max_rss_bytes"),
        "cached_max_rss_within_limit": compare.get("cached_max_rss_within_limit"),
        "cached_q4_cache_enabled": compare.get("cached_q4_cache_enabled"),
        "compression_candidate": compare.get("compression_candidate"),
    })
    row["pass"] = bool(row["recompute3_prefix_match"] and row["cached_max_rss_within_limit"])
    return row


def arithmetic_source_quality_status(path: str) -> dict:
    if not path:
        return {"artifact": "", "present": False, "pass": False}
    summary_path = Path(path)
    row = {"artifact": path, "present": summary_path.is_file(), "pass": False}
    if not summary_path.is_file():
        return row
    try:
        summary = load_json(str(summary_path))
    except Exception as exc:  # ponytail: status reporter only, keep parse errors visible.
        row["error"] = str(exc)
        return row
    no_cache = summary.get("no_cache_first_token") or {}
    top_5 = no_cache.get("top_5") or {}
    target_4 = no_cache.get("target_4") or {}
    no_prefetch = summary.get("sparse_cached_8tok_no_prefetch") or {}
    pinned = summary.get("sparse_cached_8tok_pinned192") or {}
    row.update({
        "kind": summary.get("kind"),
        "local_source_status": summary.get("local_source_status"),
        "exact_sparse_status": summary.get("exact_sparse_status"),
        "compression_gate": summary.get("compression_gate"),
        "compression_candidate": summary.get("compression_candidate"),
        "prompt": no_cache.get("prompt"),
        "top_5_rank": top_5.get("rank"),
        "target_4_rank": target_4.get("rank"),
        "score_margin_5_minus_4": no_cache.get("score_margin_5_minus_4"),
        "no_cache_max_rss_bytes": no_cache.get("max_rss_bytes"),
        "no_prefetch_text": no_prefetch.get("generated_text"),
        "no_prefetch_max_rss_within_limit": no_prefetch.get("max_rss_within_limit"),
        "pinned192_text": pinned.get("generated_text"),
        "pinned192_max_rss_within_limit": pinned.get("max_rss_within_limit"),
        "recommended_policy": (summary.get("runtime_cache_policy_decision") or {}).get("recommended_policy"),
    })
    row["pass"] = (
        summary.get("kind") == "qwen_arithmetic_source_failure_current_summary"
        and summary.get("compression_candidate") is False
        and summary.get("compression_gate") == "WAITING_FOR_GOLDEN_TEACHER"
        and top_5.get("rank") == 1
        and target_4.get("rank") == 2
        and no_cache.get("score_margin_5_minus_4", 0) > 0
        and no_prefetch.get("generated_text") == pinned.get("generated_text")
        and no_prefetch.get("max_rss_within_limit") is True
        and pinned.get("max_rss_within_limit") is True
    )
    return row


def ablation_gate_status(path: str) -> dict:
    if not path:
        return {"artifact": "", "present": False, "pass": False, "general_policy": False}
    gate_path = Path(path)
    row = {"artifact": path, "present": gate_path.is_file(), "pass": False, "general_policy": False}
    if not gate_path.is_file():
        return row
    try:
        gate = load_json(str(gate_path))
    except Exception as exc:  # ponytail: status reporter only, keep parse errors visible.
        row["error"] = str(exc)
        return row
    failed = [
        {
            "artifact": item.get("artifact"),
            "kind": item.get("kind"),
            "first_diff_step": item.get("first_diff_step"),
            "max_abs_selected_token_score_delta": item.get("max_abs_selected_token_score_delta"),
        }
        for item in gate.get("rows", [])
        if not item.get("pass")
    ]
    row.update({
        "kind": gate.get("kind"),
        "label": gate.get("label"),
        "max_score_delta": gate.get("max_score_delta"),
        "case_count": gate.get("case_count"),
        "pass_count": gate.get("pass_count"),
        "policy": gate.get("policy"),
        "pass": bool(gate.get("pass")),
        "general_policy": bool(gate.get("general_policy")),
        "prompt_gated_only": gate.get("pass") is False and bool(gate.get("pass_count")),
        "failed_cases": failed,
    })
    return row


def stale_ablation_metadata_audit_status(path: str) -> dict:
    if not path:
        return {"artifact": "", "present": False, "pass": False, "compression_approved": False}
    audit_path = Path(path)
    row = {"artifact": path, "present": audit_path.is_file(), "pass": False, "compression_approved": False}
    if not audit_path.is_file():
        return row
    try:
        audit = load_json(str(audit_path))
    except Exception as exc:  # ponytail: status reporter only, keep parse errors visible.
        row["error"] = str(exc)
        return row
    decision = audit.get("decision")
    row.update({
        "kind": audit.get("kind"),
        "kind_ok": audit.get("kind") == "qwen_stale_ablation_metadata_audit",
        "scope": audit.get("scope"),
        "compression_allowed": bool(audit.get("compression_allowed")),
        "compression_approved": bool(audit.get("compression_approved")),
        "decision": decision,
        "stale_false_compression_candidate_count": int(audit.get("stale_false_compression_candidate_count", 0) or 0),
        "fixed_compression_candidate_count": int(audit.get("fixed_compression_candidate_count", 0) or 0),
        "ablation_artifact_count": int(audit.get("ablation_artifact_count", 0) or 0),
        "parse_error_count": int(audit.get("parse_error_count", 0) or 0),
        "current_runtime_tool_fixed": bool(audit.get("current_runtime_tool_fixed")),
        "current_status_gate_fixed": bool(audit.get("current_status_gate_fixed")),
    })
    row["quarantine_active"] = (
        row["kind_ok"]
        and not row["compression_allowed"]
        and not row["compression_approved"]
        and row["parse_error_count"] == 0
        and decision == "legacy_false_compression_candidate_ablation_artifacts_are_interpretability_only_not_exact_runtime_evidence"
    )
    row["legacy_stale_files_present"] = row["stale_false_compression_candidate_count"] > 0
    row["pass"] = bool(audit.get("pass")) and row["quarantine_active"]
    return row


def candidate_card_status(path: str) -> dict:
    card_path = Path(path)
    row = {"artifact": path, "present": card_path.is_file(), "compression_approved": False}
    if not card_path.is_file():
        return row
    try:
        card = load_json(str(card_path))
    except Exception as exc:  # ponytail: status reporter only, keep parse errors visible.
        row["error"] = str(exc)
        return row
    decision = card.get("current_decision") or {}
    layer = card.get("layer")
    expert = card.get("expert")
    row.update({
        "kind": card.get("kind"),
        "slot": card.get("slot") or (f"{layer}:{expert}" if layer is not None and expert is not None else None),
        "layer": layer,
        "expert": expert,
        "policy": card.get("policy") or decision.get("policy"),
        "compression_approved": bool(card.get("compression_approved") or decision.get("compression_approved")),
        "compression_gate_status": decision.get("compression_gate_status"),
        "rank_ladder_count": len(card.get("rank_ladder") or []),
        "decode_token_ids_match": (card.get("decode_ablation") or {}).get("token_ids_match"),
        "max_abs_selected_token_score_delta": (card.get("decode_ablation") or {}).get("max_abs_selected_token_score_delta"),
    })
    return row


def candidate_action_gate_status(path: str) -> dict:
    if not path:
        return {"artifact": "", "present": False, "compression_approved": False}
    gate_path = Path(path)
    row = {"artifact": path, "present": gate_path.is_file(), "compression_approved": False}
    if not gate_path.is_file():
        return row
    try:
        gate = load_json(str(gate_path))
    except Exception as exc:  # ponytail: status reporter only, keep parse errors visible.
        row["error"] = str(exc)
        return row
    rows = gate.get("rows") or []
    row.update({
        "kind": gate.get("kind"),
        "scope": gate.get("scope"),
        "compression_gate_status": (gate.get("compression_gate") or {}).get("status"),
        "compression_allowed": bool((gate.get("compression_gate") or {}).get("compression_allowed")),
        "accepted_compression_action_allowed": bool((gate.get("compression_gate") or {}).get("accepted_compression_action_allowed")),
        "row_count": len(rows),
        "approved_row_count": sum(1 for item in rows if item.get("compression_approved")),
        "current_decision": gate.get("current_decision"),
        "rows": [
            {
                "slot": item.get("slot"),
                "policy_decision": item.get("policy_decision"),
                "ledger_policy": item.get("ledger_policy"),
                "runtime_role": item.get("runtime_role"),
                "compression_approved": bool(item.get("compression_approved")),
                "allowed_now": item.get("allowed_now") or [],
                "blocked_now": item.get("blocked_now") or [],
            }
            for item in rows
        ],
    })
    return row


def block_sparse_probe_plan_status(path: str) -> dict:
    if not path:
        return {"artifact": "", "present": False, "compression_approved": False}
    plan_path = Path(path)
    row = {"artifact": path, "present": plan_path.is_file(), "compression_approved": False}
    if not plan_path.is_file():
        return row
    try:
        plan = load_json(str(plan_path))
    except Exception as exc:  # ponytail: status reporter only, keep parse errors visible.
        row["error"] = str(exc)
        return row
    rows = plan.get("rows") or []
    high = []
    for item in rows:
        for proj in item.get("projection_candidates") or []:
            if proj.get("probe_priority") == "high":
                high.append({
                    "slot": item.get("slot"),
                    "projection": proj.get("projection"),
                    "block16x64_low_rms_lt_1e_2_fraction": proj.get("block16x64_low_rms_lt_1e_2_fraction"),
                })
    gate = plan.get("compression_gate") or {}
    blocked_now = sorted({x for item in rows for x in (item.get("blocked_now") or [])})
    compression_allowed = bool(gate.get("compression_allowed"))
    compression_approved = bool(plan.get("compression_approved"))
    replacement_allowed = (
        compression_allowed
        and compression_approved
        and "accepted_block_sparse_replacement" not in blocked_now
    )
    row.update({
        "kind": plan.get("kind"),
        "scope": plan.get("scope"),
        "compression_gate_status": gate.get("status"),
        "compression_allowed": compression_allowed,
        "compression_approved": compression_approved,
        "accepted_block_sparse_replacement_allowed": replacement_allowed,
        "exact_runtime_only_now": not replacement_allowed,
        "slot_count": len(rows),
        "slots": [item.get("slot") for item in rows],
        "high_priority_projection_probes": high,
        "current_decision": plan.get("current_decision"),
        "blocked_now": blocked_now,
    })
    return row


def block_sparse_dryrun_estimate_status(path: str) -> dict:
    if not path:
        return {"artifact": "", "present": False, "compression_approved": False}
    estimate_path = Path(path)
    row = {"artifact": path, "present": estimate_path.is_file(), "compression_approved": False}
    if not estimate_path.is_file():
        return row
    try:
        est = load_json(str(estimate_path))
    except Exception as exc:  # ponytail: status reporter only, keep parse errors visible.
        row["error"] = str(exc)
        return row
    high = est.get("high_priority_totals") or {}
    totals = est.get("totals") or {}
    row.update({
        "kind": est.get("kind"),
        "scope": est.get("scope"),
        "compression_approved": bool(est.get("compression_approved")),
        "accepted_block_sparse_replacement_allowed": bool(est.get("accepted_block_sparse_replacement_allowed")),
        "exact_runtime_only_now": bool(est.get("exact_runtime_only_now")),
        "candidate_count": totals.get("candidate_count"),
        "high_priority_count": high.get("candidate_count"),
        "high_priority_payload_ratio_vs_dense": high.get("estimated_payload_ratio_vs_dense_projection"),
        "all_payload_ratio_vs_dense": totals.get("estimated_payload_ratio_vs_dense_projection"),
        "current_decision": est.get("current_decision"),
    })
    return row


def q4_native_stage_probe_status(path: str) -> dict:
    if not path:
        return {"artifact": "", "present": False, "pass": False, "compression_approved": False}
    probe_path = Path(path)
    row = {"artifact": path, "present": probe_path.is_file(), "pass": False, "compression_approved": False}
    if not probe_path.is_file():
        return row
    try:
        probe = load_json(str(probe_path))
    except Exception as exc:  # ponytail: status reporter only, keep parse errors visible.
        row["error"] = str(exc)
        return row
    rows = probe.get("rows") or []
    row.update({
        "kind": probe.get("kind"),
        "scope": probe.get("scope"),
        "compression_approved": bool(probe.get("compression_approved")),
        "accepted_block_sparse_replacement_allowed": bool(probe.get("accepted_block_sparse_replacement_allowed")),
        "slot_count": len(rows),
        "slots": [item.get("slot") for item in rows],
        "q4_to_dense_ratios": sorted({item.get("q4_to_dense_ratio") for item in rows if item.get("q4_to_dense_ratio") is not None}),
        "max_native_rel_l2": max((float(item.get("native_rel_l2", 0.0) or 0.0) for item in rows), default=None),
        "max_direct_rel_l2_vs_dequant": max((float(item.get("direct_rel_l2_vs_dequant", 0.0) or 0.0) for item in rows), default=None),
        "max_rss_bytes": max((int(item.get("max_rss_bytes", 0) or 0) for item in rows), default=None),
        "dominant_native_stages": {item.get("slot"): item.get("dominant_native_stage") for item in rows},
        "interpretation": probe.get("interpretation"),
    })
    row["pass"] = (
        probe.get("kind") == "qwen_q4_native_stage_probe_summary"
        and bool(rows)
        and not row["compression_approved"]
        and not row["accepted_block_sparse_replacement_allowed"]
        and row["max_native_rel_l2"] is not None
        and row["max_native_rel_l2"] < 1e-5
        and row["max_rss_bytes"] is not None
        and row["max_rss_bytes"] < 8 * 1024**3
    )
    return row


def circuit_ledger_status(path: str) -> dict:
    if not path:
        return {"artifact": "", "present": False, "compression_allowed": False}
    ledger_path = Path(path)
    row = {"artifact": path, "present": ledger_path.is_file(), "compression_allowed": False}
    if not ledger_path.is_file():
        return row
    try:
        ledger = load_json(str(ledger_path))
    except Exception as exc:  # ponytail: status reporter only, keep parse errors visible.
        row["error"] = str(exc)
        return row
    gate = ledger.get("compression_gate") or {}
    circuits = ledger.get("circuits") or []
    hot = next((item for item in circuits if item.get("name") == "tool_json_cache_hotspots"), {})
    matrix = ledger.get("matrix_compression_readout") or {}
    last_shared = matrix.get("last_token_sharedish_top5") or {}
    last_missing = matrix.get("last_token_missing_top5") or {}
    block_dryrun = matrix.get("block_sparse_dryrun_estimate") or {}
    row.update({
        "kind": ledger.get("kind"),
        "scope": ledger.get("scope"),
        "compression_gate_status": gate.get("status"),
        "compression_allowed": bool(gate.get("compression_allowed")),
        "circuit_count": len(circuits),
        "circuit_names": [item.get("name") for item in circuits],
        "hot_slot_count": len(hot.get("hot_slots") or []),
        "last_token_sharedish_top5_slots": last_shared.get("slots") or [],
        "last_token_missing_top5_slots": last_missing.get("slots") or [],
        "last_token_block_sparse_probe_leads_after_teacher": last_missing.get("block_sparse_probe_leads_after_teacher") or [],
        "block_sparse_dryrun_high_priority_payload_ratio_vs_dense": block_dryrun.get("high_priority_payload_ratio_vs_dense"),
        "block_sparse_dryrun_replacement_allowed": bool(block_dryrun.get("accepted_block_sparse_replacement_allowed")),
        "current_decision": ledger.get("current_decision"),
    })
    return row


def prompt_behavior_readout_status(path: str) -> dict:
    if not path:
        return {"artifact": "", "present": False, "pass": False, "compression_approved": False}
    readout_path = Path(path)
    row = {"artifact": path, "present": readout_path.is_file(), "pass": False, "compression_approved": False}
    if not readout_path.is_file():
        return row
    try:
        readout = load_json(str(readout_path))
    except Exception as exc:  # ponytail: status reporter only, keep parse errors visible.
        row["error"] = str(exc)
        return row
    runtime = readout.get("runtime") or {}
    route = readout.get("route_overlap") or {}
    top_anchor = route.get("top_shared_anchor") or {}
    matrix = readout.get("matrix_ranges") or {}
    row.update({
        "kind": readout.get("kind"),
        "scope": readout.get("scope"),
        "compression_approved": bool(readout.get("compression_approved")),
        "case_count": runtime.get("case_count"),
        "generated_tokens": runtime.get("generated_tokens"),
        "max_rss_bytes": runtime.get("max_rss_bytes"),
        "max_rss_gib": runtime.get("max_rss_gib"),
        "wall_s": runtime.get("wall_s"),
        "unique_layer_expert_slots_union": route.get("unique_layer_expert_slots_union"),
        "shared_slots_all_cases": route.get("shared_slots_all_cases"),
        "resident_slots": route.get("resident_slots"),
        "missing_slots": route.get("missing_slots"),
        "top_shared_anchor": top_anchor.get("slot"),
        "top_missing_slots": route.get("top_missing_slots") or [],
        "block_sparse_probe_leads_after_teacher": route.get("block_sparse_probe_leads_after_teacher") or [],
        "q_code_entropy_bits": matrix.get("q_code_entropy_bits"),
        "rank128_energy_fraction": matrix.get("rank128_energy_fraction"),
        "rank256_energy_fraction": matrix.get("rank256_energy_fraction"),
        "circuit_names": readout.get("circuit_names") or [],
    })
    row["pass"] = (
        readout.get("kind") == "qwen_prompt_behavior_readout"
        and not row["compression_approved"]
        and row["case_count"] == 7
        and row["generated_tokens"] == 199
        and row["max_rss_bytes"] is not None
        and int(row["max_rss_bytes"]) < 8 * 1024**3
        and row["unique_layer_expert_slots_union"] == 1920
        and row["shared_slots_all_cases"] == 0
        and row["resident_slots"] == 1570
        and row["missing_slots"] == 350
    )
    return row


def extension_pack_manifest_status(extension_pack: str, extension_plan: str = "") -> dict:
    row = {
        "pack": extension_pack or "",
        "plan": extension_plan or "",
        "present": False,
        "pass": False,
        "compression_approved": False,
    }
    if not extension_pack:
        return row
    pack_path = Path(extension_pack)
    manifest_path = pack_path / "routed-pack-manifest.json"
    row.update({
        "pack_present": pack_path.is_dir(),
        "manifest": str(manifest_path),
        "manifest_present": manifest_path.is_file(),
        "present": pack_path.is_dir() and manifest_path.is_file(),
    })
    if not manifest_path.is_file():
        return row
    try:
        manifest = load_json(str(manifest_path))
    except Exception as exc:  # ponytail: status reporter only, keep parse errors visible.
        row["error"] = str(exc)
        return row

    manifest_plan = manifest.get("plan") or ""
    plan_candidates = [Path(p) for p in (extension_plan, manifest_plan) if p]
    plan_path = next((p for p in plan_candidates if p.is_file()), None)
    plan = None
    if plan_path:
        try:
            plan = load_json(str(plan_path))
        except Exception as exc:  # ponytail: status reporter only, keep parse errors visible.
            row["plan_error"] = str(exc)

    layers = manifest.get("layers") or {}
    slot_count = sum(len(layer.get("experts") or []) for layer in layers.values())
    manifest_plan_matches_gate = True
    if extension_plan and manifest_plan:
        manifest_plan_matches_gate = Path(manifest_plan).expanduser().resolve() == Path(extension_plan).expanduser().resolve()

    warning = str(manifest.get("warning") or "").lower()
    plan_kind_ok = plan is not None and plan.get("kind") == "qwen3_6_exact_hot_missing_extension_pack_plan"
    plan_extension_only = plan is not None and plan.get("extension_only") is True
    plan_compression_approved = bool((plan or {}).get("compression_approved"))
    plan_slot_count = int((plan or {}).get("added_hot_missing_count", -1) or -1)
    selected_slot_count = int((plan or {}).get("selected_hot_missing_count", -1) or -1)
    manifest_slot_count_matches_plan = plan is not None and slot_count == plan_slot_count == selected_slot_count

    row.update({
        "kind": manifest.get("kind"),
        "kind_ok": manifest.get("kind") == "qwen3_6_mlx_routed_subset",
        "source": manifest.get("source"),
        "source_local_dir": manifest.get("source_local_dir"),
        "manifest_plan": manifest_plan,
        "manifest_plan_matches_gate": manifest_plan_matches_gate,
        "plan_present": plan_path is not None,
        "plan_kind": (plan or {}).get("kind"),
        "plan_kind_ok": plan_kind_ok,
        "plan_extension_only": plan_extension_only,
        "plan_compression_approved": plan_compression_approved,
        "layer_count": len(layers),
        "expert_slot_count": slot_count,
        "plan_added_hot_missing_count": plan_slot_count if plan is not None else None,
        "estimated_tensor_payload_bytes": manifest.get("estimated_tensor_payload_bytes"),
        "exact_runtime_cache_artifact": (
            "exact" in warning
            and "not pruning" in warning
            and "compression" in warning
            and "teacher approval" in warning
        ),
        "compression_approved": plan_compression_approved,
    })
    row["pass"] = (
        row["pack_present"]
        and row["manifest_present"]
        and row["kind_ok"]
        and row["manifest_plan_matches_gate"]
        and row["plan_present"]
        and row["plan_kind_ok"]
        and row["plan_extension_only"]
        and not row["plan_compression_approved"]
        and row["exact_runtime_cache_artifact"]
        and manifest_slot_count_matches_plan
    )
    return row


def extension_profile_gate_status(path: str) -> dict:
    if not path:
        return {"artifact": "", "present": False, "pass": False, "compression_approved": False}
    gate_path = Path(path)
    row = {"artifact": path, "present": gate_path.is_file(), "pass": False, "compression_approved": False}
    if not gate_path.is_file():
        return row
    try:
        gate = load_json(str(gate_path))
    except Exception as exc:  # ponytail: status reporter only, keep parse errors visible.
        row["error"] = str(exc)
        return row
    rows = gate.get("rows") or []
    selected_from_rows = [item.get("case") for item in rows if item.get("decision") == "enable_extension_pack"]
    disabled_from_rows = [item.get("case") for item in rows if item.get("decision") == "disable_extension_pack"]
    selected_cases = gate.get("selected_cases") or selected_from_rows
    disabled_cases = gate.get("disabled_cases") or disabled_from_rows
    thresholds = sorted({
        item.get("threshold_extension_hit_rate_of_baseline_fallback")
        for item in rows
        if item.get("threshold_extension_hit_rate_of_baseline_fallback") is not None
    })
    no_missing_or_skipped = all(
        int(item.get("missing_expert_slots", 0)) == 0
        and int(item.get("skipped_expert_slots", 0)) == 0
        for item in rows
    )
    exact_tokens = bool(rows) and all(item.get("same_token_ids") is True for item in rows)
    selected_match = selected_cases == selected_from_rows
    disabled_match = disabled_cases == disabled_from_rows
    unknown_disables = gate.get("default_for_unknown_prompt") == "disable_extension_pack"
    compression_approved = bool(gate.get("compression_approved"))
    pack_status = extension_pack_manifest_status(gate.get("extension_pack") or "", gate.get("extension_plan") or "")
    row.update({
        "kind": gate.get("kind"),
        "kind_ok": gate.get("kind") == "qwen3_6_exact_extension_pack_profile_gate",
        "extension_pack": gate.get("extension_pack"),
        "extension_plan": gate.get("extension_plan"),
        "extension_pack_manifest": pack_status,
        "compression_approved": compression_approved,
        "default_for_unknown_prompt": gate.get("default_for_unknown_prompt"),
        "unknown_prompt_disables": unknown_disables,
        "gate_metric": "extension_hit_rate_of_baseline_fallback",
        "threshold_extension_hit_rate_of_baseline_fallback": thresholds[0] if len(thresholds) == 1 else None,
        "case_count": len(rows),
        "selected_cases": selected_cases,
        "disabled_cases": disabled_cases,
        "selected_cases_match_rows": selected_match,
        "disabled_cases_match_rows": disabled_match,
        "exact_tokens_all_cases": exact_tokens,
        "no_missing_or_skipped_experts": no_missing_or_skipped,
        "rows": [
            {
                "case": item.get("case"),
                "prompt": item.get("prompt"),
                "decision": item.get("decision"),
                "extension_hit_rate_of_baseline_fallback": item.get("extension_hit_rate_of_baseline_fallback"),
                "wall_speedup": item.get("wall_speedup"),
                "same_token_ids": item.get("same_token_ids"),
                "missing_expert_slots": item.get("missing_expert_slots"),
                "skipped_expert_slots": item.get("skipped_expert_slots"),
            }
            for item in rows
        ],
    })
    row["pass"] = (
        row["kind_ok"]
        and bool(row["extension_pack"])
        and pack_status["pass"]
        and unknown_disables
        and not compression_approved
        and bool(rows)
        and exact_tokens
        and no_missing_or_skipped
        and selected_match
        and disabled_match
        and len(thresholds) == 1
        and len(selected_cases) + len(disabled_cases) == len(rows)
    )
    return row


def runtime_benchmark_matrix_status(prompt_file: str, auto_gate_summary: str) -> dict:
    if not prompt_file and not auto_gate_summary:
        return {"prompt_file": "", "artifact": "", "present": False, "pass": False}
    row = {
        "prompt_file": prompt_file,
        "artifact": auto_gate_summary,
        "present": bool(prompt_file and Path(prompt_file).is_file() and auto_gate_summary and Path(auto_gate_summary).is_file()),
        "pass": False,
        "compression_approved": False,
    }
    if prompt_file and not Path(prompt_file).is_file():
        row["prompt_file_missing"] = True
        return row
    if auto_gate_summary and not Path(auto_gate_summary).is_file():
        row["artifact_missing"] = True
        return row
    if not row["present"]:
        return row
    try:
        prompts = load_jsonl(prompt_file)
        summary = load_json(auto_gate_summary)
    except Exception as exc:  # ponytail: status reporter only, keep parse errors visible.
        row["error"] = str(exc)
        return row
    rows = summary.get("rows") or []
    is_benchmark = summary.get("kind") == "qwen_sparse_cached_generate_benchmark"
    measured_prompts = {item.get("prompt") for item in rows}
    missing = [item.get("name") for item in prompts if item.get("prompt") not in measured_prompts]
    totals = summary.get("totals") or {}
    if is_benchmark:
        exact_rows = bool(rows) and all(
            int((item.get("native_breakdown") or {}).get("missing_expert_slots", 0)) == 0
            and int((item.get("native_breakdown") or {}).get("skipped_expert_slots", 0)) == 0
            and bool(item.get("max_rss_within_limit"))
            and int(item.get("generated_count", 0)) > 0
            for item in rows
        )
        all_exact = exact_rows
        all_same_tokens = None
        max_rss = totals.get("max_rss_bytes")
        wall_s = totals.get("wall_s")
        baseline_wall_s = None
        wall_speedup = None
    else:
        exact_rows = bool(rows) and all(
            item.get("same_token_ids_as_baseline") is True
            and int(item.get("missing_expert_slots", 0)) == 0
            and int(item.get("skipped_expert_slots", 0)) == 0
            and int(item.get("generated_count", 0)) == 32
            for item in rows
        )
        all_exact = bool(totals.get("all_exact_no_missing_or_skipped"))
        all_same_tokens = bool(totals.get("all_same_token_ids_as_baseline"))
        max_rss = totals.get("max_rss_bytes")
        wall_s = totals.get("wall_s")
        baseline_wall_s = totals.get("baseline_wall_s")
        wall_speedup = totals.get("wall_speedup_vs_baseline")
    row.update({
        "kind": summary.get("kind"),
        "compression_candidate": bool(summary.get("compression_candidate")),
        "prompt_count": len(prompts),
        "measured_case_count": len(rows),
        "measured_32tok_count": len(rows),
        "missing_32tok_cases": missing,
        "full_standard_matrix_complete": not missing and len(rows) == len(prompts),
        "profile_gate": summary.get("profile_gate"),
        "extension_pack": summary.get("extension_pack"),
        "all_exact_no_missing_or_skipped": all_exact,
        "all_same_token_ids_as_baseline": all_same_tokens,
        "max_rss_bytes": max_rss,
        "max_rss_within_8gb": max_rss <= 8 * 1024**3 if max_rss is not None else False,
        "baseline_wall_s": baseline_wall_s,
        "wall_s": wall_s,
        "wall_speedup_vs_baseline": wall_speedup,
        "short_generated_cases": [
            item.get("name") or item.get("case")
            for item in rows
            if int(item.get("generated_count", 0)) < 32
        ],
        "rows_exact": exact_rows,
        "rows": [
            {
                "case": item.get("case") or item.get("name"),
                "auto_gate_decision": item.get("auto_gate_decision") or ("enable_extension_pack" if item.get("extension_pack") else "disable_extension_pack"),
                "generated_count": item.get("generated_count"),
                "same_token_ids_as_baseline": item.get("same_token_ids_as_baseline"),
                "compression_candidate": item.get("compression_candidate"),
                "missing_expert_slots": item.get("missing_expert_slots", (item.get("native_breakdown") or {}).get("missing_expert_slots")),
                "skipped_expert_slots": item.get("skipped_expert_slots", (item.get("native_breakdown") or {}).get("skipped_expert_slots")),
                "wall_s": item.get("wall_s"),
                "max_rss_bytes": item.get("max_rss_bytes"),
            }
            for item in rows
        ],
    })
    row["pass"] = (
        summary.get("kind") in {"qwen3_6_exact_extension_pack_auto_profile_gate_expected_summary", "qwen_sparse_cached_generate_benchmark"}
        and exact_rows
        and row["all_exact_no_missing_or_skipped"]
        and (row["all_same_token_ids_as_baseline"] is not False)
        and row["max_rss_within_8gb"]
        and not row["compression_candidate"]
    )
    return row


def lowbit_linear_cache_summary_status(path: str) -> dict:
    if not path:
        return {"artifact": "", "present": False, "pass": False, "compression_approved": False}
    summary_path = Path(path)
    row = {"artifact": path, "present": summary_path.is_file(), "pass": False, "compression_approved": False}
    if not summary_path.is_file():
        return row
    try:
        doc = load_json(str(summary_path))
    except Exception as exc:  # ponytail: status reporter only, keep parse errors visible.
        row["error"] = str(exc)
        return row
    rows = doc.get("rows") or []
    caches = [item.get("linear_cache") or {} for item in rows]
    all_cache_exact = bool(rows) and all(
        item.get("token_ids_match") is True
        and item.get("route_ids_match") is True
        and (item.get("linear_cache") or {}).get("enabled") is True
        and int((item.get("linear_cache") or {}).get("evictions", -1)) == 0
        and int((item.get("linear_cache") or {}).get("resident_bytes", 0))
        <= int((item.get("linear_cache") or {}).get("budget_bytes", -1))
        for item in rows
    )
    row.update({
        "kind": doc.get("kind"),
        "status": doc.get("status"),
        "compression_candidate": bool(doc.get("compression_candidate")),
        "compression_approved": False,
        "case_count": len(rows),
        "cases": [item.get("case") for item in rows],
        "all_token_ids_match": bool(doc.get("all_token_ids_match")),
        "all_route_ids_match": bool(doc.get("all_route_ids_match")),
        "all_within_8gb": bool(doc.get("all_within_8gb")),
        "max_rss_bytes": doc.get("max_rss_bytes"),
        "max_rss_limit_bytes": doc.get("max_rss_limit_bytes"),
        "max_resident_linear_cache_bytes": max((int(cache.get("resident_bytes", 0) or 0) for cache in caches), default=0),
        "max_linear_cache_budget_bytes": max((int(cache.get("budget_bytes", 0) or 0) for cache in caches), default=0),
        "total_wall_delta_s": sum(float(item.get("wall_delta_s", 0.0) or 0.0) for item in rows),
        "all_cache_exact_no_eviction": all_cache_exact,
        "rows": [
            {
                "case": item.get("case"),
                "schedule": item.get("schedule"),
                "token_ids_match": item.get("token_ids_match"),
                "route_ids_match": item.get("route_ids_match"),
                "wall_baseline": item.get("wall_baseline"),
                "wall_cache": item.get("wall_cache"),
                "wall_delta_s": item.get("wall_delta_s"),
                "rss_cache": item.get("rss_cache"),
                "linear_cache_hits": (item.get("linear_cache") or {}).get("hits"),
                "linear_cache_evictions": (item.get("linear_cache") or {}).get("evictions"),
            }
            for item in rows
        ],
    })
    row["pass"] = (
        row["kind"] == "qwen3.6_lowbit_linear_cache1536_summary"
        and row["status"] == "accepted_exact_local_runtime_candidate"
        and not row["compression_candidate"]
        and row["all_token_ids_match"]
        and row["all_route_ids_match"]
        and row["all_within_8gb"]
        and row["max_rss_bytes"] is not None
        and int(row["max_rss_bytes"]) <= int(row["max_rss_limit_bytes"] or 0)
        and all_cache_exact
    )
    return row


def standard_runtime_matrix_coverage_status(path: str) -> dict:
    if not path:
        return {"artifact": "", "present": False, "pass": False, "compression_approved": False}
    coverage_path = Path(path)
    row = {"artifact": path, "present": coverage_path.is_file(), "pass": False, "compression_approved": False}
    if not coverage_path.is_file():
        return row
    try:
        doc = load_json(str(coverage_path))
    except Exception as exc:  # ponytail: status reporter only, keep parse errors visible.
        row["error"] = str(exc)
        return row
    rows = doc.get("rows") or []
    policies = doc.get("policies") or []
    missing = doc.get("missing_cells") or []
    total = int(doc.get("total_cells", 0) or 0)
    covered = int(doc.get("covered_cells", 0) or 0)
    compression_approved = bool(doc.get("compression_approved"))
    teacher_gate_required = bool(doc.get("teacher_gate_required_for_compression"))
    row.update({
        "kind": doc.get("kind"),
        "kind_ok": doc.get("kind") == "qwen_standard_runtime_matrix_coverage",
        "scope": doc.get("scope"),
        "compression_approved": compression_approved,
        "teacher_gate_required_for_compression": teacher_gate_required,
        "prompt_file": doc.get("prompt_file"),
        "auto_benchmark": doc.get("auto_benchmark"),
        "policy_count": len(policies),
        "policies": policies,
        "case_count": doc.get("case_count"),
        "total_cells": total,
        "covered_cells": covered,
        "missing_count": len(missing),
        "missing_cells": missing,
        "next_minimal_gap": doc.get("next_minimal_gap") or [],
        "complete": total > 0 and covered == total and not missing,
        "recommendation_scope": doc.get("recommendation_scope"),
        "fastest_policy_by_case": doc.get("fastest_policy_by_case") or [],
        "aggregate_policy_totals": doc.get("aggregate_policy_totals") or [],
        "best_aggregate_policy": doc.get("best_aggregate_policy"),
        "recommended_known_prompt_policy_table": doc.get("recommended_known_prompt_policy_table") or {},
        "recommended_unknown_prompt_default": doc.get("recommended_unknown_prompt_default"),
        "rows": [
            {
                "case": item.get("case"),
                "covered_cells": sum(
                    1
                    for cell in (item.get("cells") or {}).values()
                    if str(cell.get("status", "")).startswith("covered")
                ),
                "missing_policies": [
                    policy
                    for policy, cell in (item.get("cells") or {}).items()
                    if not str(cell.get("status", "")).startswith("covered")
                ],
            }
            for item in rows
        ],
    })
    row["pass"] = (
        row["kind_ok"]
        and row["complete"]
        and not compression_approved
        and teacher_gate_required
    )
    return row


def standard_runtime_cache_policy_selector_status(path: str) -> dict:
    if not path:
        return {"artifact": "", "present": False, "pass": False, "compression_approved": False}
    selector_path = Path(path)
    row = {"artifact": path, "present": selector_path.is_file(), "pass": False, "compression_approved": False}
    if not selector_path.is_file():
        return row
    try:
        doc = load_json(str(selector_path))
    except Exception as exc:  # ponytail: status reporter only, keep parse errors visible.
        row["error"] = str(exc)
        return row
    selections = doc.get("selections") or []
    checks = doc.get("checks") or []
    extension_fallbacks = [
        item
        for item in selections
        if item.get("matrix_case_policy") == "auto_profile_extension_32tok"
        and item.get("policy") == "exact_lru_512_32tok"
    ]
    unknown = next((item for item in selections if item.get("name") == "unknown_prompt"), {})
    row.update({
        "kind": doc.get("kind"),
        "kind_ok": doc.get("kind") == "qwen_standard_runtime_cache_policy_selector_smoke",
        "summary": doc.get("summary"),
        "selector": doc.get("selector"),
        "generator": doc.get("generator"),
        "compression_approved": bool(doc.get("compression_approved")),
        "teacher_gate_required_for_compression": bool(doc.get("teacher_gate_required_for_compression")),
        "default_summary_used_by_generator": bool(doc.get("default_summary_used_by_generator")),
        "selection_count": len(selections),
        "check_count": len(checks),
        "checks_pass": bool(checks) and all(item.get("pass") is True for item in checks),
        "unknown_prompt_policy": unknown.get("policy"),
        "extension_fallback_count": len(extension_fallbacks),
        "policies_by_case": {item.get("name"): item.get("policy") for item in selections},
    })
    row["pass"] = (
        bool(doc.get("pass"))
        and row["kind_ok"]
        and not row["compression_approved"]
        and row["teacher_gate_required_for_compression"]
        and row["default_summary_used_by_generator"]
        and row["selection_count"] >= 8
        and row["check_count"] == row["selection_count"]
        and row["checks_pass"]
        and row["unknown_prompt_policy"] == "exact_lru_512_32tok"
    )
    return row


def matrix_auto_cache_policy_runtime_smoke_status(path: str) -> dict:
    if not path:
        return {"artifact": "", "present": False, "pass": False, "compression_approved": False}
    smoke_path = Path(path)
    row = {"artifact": path, "present": smoke_path.is_file(), "pass": False, "compression_approved": False}
    if not smoke_path.is_file():
        return row
    try:
        doc = load_json(str(smoke_path))
    except Exception as exc:  # ponytail: status reporter only, keep parse errors visible.
        row["error"] = str(exc)
        return row
    rows = doc.get("rows") or []
    known_prefetch = [
        item for item in rows if item.get("known_prompt") is True and item.get("q4_prefetch_enabled") is True
    ]
    unknown_lru = [
        item for item in rows if item.get("known_prompt") is False and item.get("policy") == "exact_lru_512_32tok"
    ]
    rows_exact = bool(rows) and all(
        item.get("max_rss_within_limit") is True
        and item.get("compression_candidate") is False
        and item.get("compression_allowed") is False
        and item.get("compression_gate_status") == "WAITING_FOR_GOLDEN_TEACHER"
        and item.get("exact_top8_passed") is True
        and int(item.get("selected_expert_slots", 0) or 0) == int(item.get("exact_expert_slots_executed", -1) or -1)
        and int(item.get("missing_expert_slots", 0) or 0) == 0
        and int(item.get("skipped_expert_slots", 0) or 0) == 0
        for item in rows
    )
    row.update({
        "kind": doc.get("kind"),
        "kind_ok": doc.get("kind") == "qwen_matrix_auto_cache_policy_runtime_smoke_summary",
        "scope": doc.get("scope"),
        "compression_approved": bool(doc.get("compression_approved")),
        "teacher_gate_required_for_compression": bool(doc.get("teacher_gate_required_for_compression")),
        "row_count": int(doc.get("row_count", len(rows)) or 0),
        "max_rss_bytes": doc.get("max_rss_bytes"),
        "max_rss_within_8gb": int(doc.get("max_rss_bytes", 10**18) or 10**18) < 8 * 1024**3,
        "total_selected_expert_slots": int(doc.get("total_selected_expert_slots", 0) or 0),
        "total_exact_expert_slots_executed": int(doc.get("total_exact_expert_slots_executed", 0) or 0),
        "rows_exact": rows_exact,
        "known_prefetch_count": len(known_prefetch),
        "unknown_lru512_count": len(unknown_lru),
        "policies": {item.get("name"): item.get("policy") for item in rows},
        "rows": [
            {
                "name": item.get("name"),
                "policy": item.get("policy"),
                "known_prompt": item.get("known_prompt"),
                "q4_prefetch_enabled": item.get("q4_prefetch_enabled"),
                "selected_expert_slots": item.get("selected_expert_slots"),
                "max_rss_bytes": item.get("max_rss_bytes"),
            }
            for item in rows
        ],
    })
    row["pass"] = (
        bool(doc.get("pass"))
        and row["kind_ok"]
        and not row["compression_approved"]
        and row["teacher_gate_required_for_compression"]
        and row["row_count"] >= 2
        and row["max_rss_within_8gb"]
        and row["total_selected_expert_slots"] > 0
        and row["total_selected_expert_slots"] == row["total_exact_expert_slots_executed"]
        and rows_exact
        and row["known_prefetch_count"] >= 1
        and row["unknown_lru512_count"] >= 1
    )
    return row


def combined_auto_cache_extension_runtime_smoke_status(path: str) -> dict:
    if not path:
        return {"artifact": "", "present": False, "pass": False, "compression_approved": False}
    smoke_path = Path(path)
    row = {"artifact": path, "present": smoke_path.is_file(), "pass": False, "compression_approved": False}
    if not smoke_path.is_file():
        return row
    try:
        doc = load_json(str(smoke_path))
    except Exception as exc:  # ponytail: status reporter only, keep parse errors visible.
        row["error"] = str(exc)
        return row
    rows = doc.get("rows") or []
    benchmark_mode = doc.get("benchmark_mode_smoke") or {}
    rows_exact = bool(rows) and all(
        item.get("max_rss_within_limit") is True
        and item.get("compression_candidate") is False
        and item.get("compression_allowed") is False
        and item.get("compression_gate_status") == "WAITING_FOR_GOLDEN_TEACHER"
        and item.get("exact_top8_passed") is True
        and int(item.get("selected_expert_slots", 0) or 0) == int(item.get("exact_expert_slots_executed", -1) or -1)
        and int(item.get("missing_expert_slots", 0) or 0) == 0
        and int(item.get("skipped_expert_slots", 0) or 0) == 0
        for item in rows
    )
    row.update({
        "kind": doc.get("kind"),
        "kind_ok": doc.get("kind") == "qwen_combined_auto_cache_extension_runtime_smoke_summary",
        "scope": doc.get("scope"),
        "compression_approved": bool(doc.get("compression_approved")),
        "teacher_gate_required_for_compression": bool(doc.get("teacher_gate_required_for_compression")),
        "row_count": int(doc.get("row_count", len(rows)) or 0),
        "known_prompt_count": int(doc.get("known_prompt_count", 0) or 0),
        "unknown_prompt_count": int(doc.get("unknown_prompt_count", 0) or 0),
        "enabled_extension_count": int(doc.get("enabled_extension_count", 0) or 0),
        "disabled_extension_count": int(doc.get("disabled_extension_count", 0) or 0),
        "q4_prefetch_count": int(doc.get("q4_prefetch_count", 0) or 0),
        "benchmark_mode_pass": benchmark_mode.get("pass"),
        "benchmark_mode_max_rss_bytes": benchmark_mode.get("max_rss_bytes"),
        "benchmark_mode_artifact": benchmark_mode.get("artifact"),
        "max_rss_bytes": doc.get("max_rss_bytes"),
        "max_rss_within_8gb": int(doc.get("max_rss_bytes", 10**18) or 10**18) < 8 * 1024**3,
        "total_selected_expert_slots": int(doc.get("total_selected_expert_slots", 0) or 0),
        "total_exact_expert_slots_executed": int(doc.get("total_exact_expert_slots_executed", 0) or 0),
        "rows_exact": rows_exact,
        "policies": {item.get("name"): item.get("policy") for item in rows},
        "extension_enabled": {item.get("name"): bool(item.get("extension_gate_enabled")) for item in rows},
    })
    row["pass"] = (
        bool(doc.get("pass"))
        and row["kind_ok"]
        and not row["compression_approved"]
        and row["teacher_gate_required_for_compression"]
        and row["row_count"] >= 3
        and row["known_prompt_count"] >= 2
        and row["unknown_prompt_count"] >= 1
        and row["enabled_extension_count"] >= 1
        and row["disabled_extension_count"] >= 2
        and row["q4_prefetch_count"] >= 1
        and row["max_rss_within_8gb"]
        and row["total_selected_expert_slots"] > 0
        and row["total_selected_expert_slots"] == row["total_exact_expert_slots_executed"]
        and rows_exact
    )
    return row


def matrix_extension_policy_consistency_status(path: str) -> dict:
    if not path:
        return {"artifact": "", "present": False, "pass": False, "compression_approved": False}
    artifact = Path(path)
    row = {"artifact": path, "present": artifact.is_file(), "pass": False, "compression_approved": False}
    if not artifact.is_file():
        return row
    try:
        doc = load_json(str(artifact))
    except Exception as exc:  # ponytail: status reporter only, keep parse errors visible.
        row["error"] = str(exc)
        return row
    rows = doc.get("rows") or []
    row.update({
        "kind": doc.get("kind"),
        "kind_ok": doc.get("kind") == "qwen_matrix_extension_policy_consistency",
        "matrix": doc.get("matrix"),
        "selector": doc.get("selector"),
        "extension_gate": doc.get("extension_gate"),
        "auto_benchmark": doc.get("auto_benchmark"),
        "compression_approved": bool(doc.get("compression_approved")),
        "teacher_gate_required_for_compression": bool(doc.get("teacher_gate_required_for_compression")),
        "compression_closed": bool(doc.get("compression_closed")),
        "teacher_gate_required": bool(doc.get("teacher_gate_required")),
        "auto_extension_policy_is_wrapper": bool(doc.get("auto_extension_policy_is_wrapper")),
        "q4_only_selector": bool(doc.get("q4_only_selector")),
        "case_count": int(doc.get("case_count", len(rows)) or 0),
        "q4_only_fallback_count": int(doc.get("q4_only_fallback_count", 0) or 0),
        "q4_only_fallback_cases": doc.get("q4_only_fallback_cases") or [],
        "auto_wrapper_cases": doc.get("auto_wrapper_cases") or [],
        "rows_pass": bool(rows) and all(item.get("pass") is True for item in rows),
        "policies": {item.get("case"): item.get("selector_policy") for item in rows},
    })
    row["pass"] = (
        bool(doc.get("pass"))
        and row["kind_ok"]
        and not row["compression_approved"]
        and row["teacher_gate_required_for_compression"]
        and row["compression_closed"]
        and row["teacher_gate_required"]
        and row["auto_extension_policy_is_wrapper"]
        and row["q4_only_selector"]
        and row["case_count"] >= 7
        and row["rows_pass"]
    )
    return row


def route_overlap_status(path: str) -> dict:
    if not path:
        return {"artifact": "", "present": False, "pass": False, "compression_approved": False}
    overlap_path = Path(path)
    row = {"artifact": path, "present": overlap_path.is_file(), "pass": False, "compression_approved": False}
    if not overlap_path.is_file():
        return row
    try:
        overlap = load_json(str(overlap_path))
    except Exception as exc:  # ponytail: status reporter only, keep parse errors visible.
        row["error"] = str(exc)
        return row
    totals = overlap.get("totals") or {}
    coverage = totals.get("pack_coverage_union") or {}
    top = (overlap.get("top_global_slots_by_trace_count") or [{}])[0]
    pairwise = overlap.get("pairwise_overlaps") or []
    row.update({
        "kind": overlap.get("kind"),
        "benchmark": overlap.get("benchmark"),
        "pack": overlap.get("pack"),
        "case_count": totals.get("case_count"),
        "last_token_slots_per_case": totals.get("last_token_slots_per_case"),
        "unique_layer_expert_slots_union": totals.get("unique_layer_expert_slots_union"),
        "shared_slots_all_cases": totals.get("shared_slots_all_cases"),
        "union_q4_mib": totals.get("union_q4_mib"),
        "resident_slots": coverage.get("resident_slots"),
        "missing_slots": coverage.get("missing_slots"),
        "resident_slot_fraction": coverage.get("resident_slot_fraction"),
        "missing_q4_mib": coverage.get("missing_q4_mib"),
        "top_trace_count_slot": {
            "slot": f"{top.get('layer')}:{top.get('expert')}" if top.get("layer") is not None and top.get("expert") is not None else None,
            "trace_count": top.get("trace_count"),
            "resident": top.get("resident"),
        },
        "max_pairwise_jaccard": pairwise[0].get("jaccard") if pairwise else None,
        "interpretation": overlap.get("interpretation"),
    })
    row["pass"] = (
        overlap.get("kind") == "qwen_benchmark_last_token_route_overlap"
        and totals.get("case_count") == 7
        and totals.get("last_token_slots_per_case") == 320
        and totals.get("unique_layer_expert_slots_union", 0) > 0
        and coverage.get("resident_slots", 0) + coverage.get("missing_slots", 0) == totals.get("unique_layer_expert_slots_union")
        and not row["compression_approved"]
    )
    return row


def exact_runtime_invariant_status(path: str) -> dict:
    if not path:
        return {"artifact": "", "present": False, "pass": False}
    artifact = Path(path)
    row = {"artifact": path, "present": artifact.is_file(), "pass": False, "compression_approved": False}
    if not artifact.is_file():
        return row
    try:
        doc = load_json(str(artifact))
    except Exception as exc:  # ponytail: status reporter only, keep parse errors visible.
        row["error"] = str(exc)
        return row
    rows = doc.get("rows") if doc.get("kind") == "qwen_sparse_cached_generate_benchmark" else [doc]
    invs = [item.get("exact_top8_invariant") or {} for item in rows]
    row.update({
        "kind": doc.get("kind"),
        "case_count": len(rows),
        "measured_count": sum(1 for inv in invs if inv.get("measured")),
        "exact_runtime_mode_count": sum(1 for inv in invs if inv.get("exact_runtime_mode")),
        "passed_count": sum(1 for inv in invs if inv.get("passed") is True),
        "selected_expert_slots": sum(int(inv.get("selected_expert_slots", 0) or 0) for inv in invs),
        "exact_expert_slots_executed": sum(int(inv.get("exact_expert_slots_executed", 0) or 0) for inv in invs),
        "missing_expert_slots": sum(int(inv.get("missing_expert_slots", 0) or 0) for inv in invs),
        "skipped_expert_slots": sum(int(inv.get("skipped_expert_slots", 0) or 0) for inv in invs),
        "max_rss_bytes": (doc.get("totals") or {}).get("max_rss_bytes", doc.get("max_rss_bytes")),
        "compression_allowed": bool((doc.get("compression_gate") or {}).get("compression_allowed")),
        "compression_candidate": bool(doc.get("compression_candidate")),
        "rows": [
            {
                "case": item.get("name") or item.get("case"),
                "status": inv.get("status"),
                "passed": inv.get("passed"),
                "selected_expert_slots": inv.get("selected_expert_slots"),
                "exact_expert_slots_executed": inv.get("exact_expert_slots_executed"),
            }
            for item, inv in zip(rows, invs)
        ],
    })
    row["pass"] = (
        bool(rows)
        and row["measured_count"] == len(rows)
        and row["exact_runtime_mode_count"] == len(rows)
        and row["passed_count"] == len(rows)
        and row["selected_expert_slots"] == row["exact_expert_slots_executed"]
        and row["missing_expert_slots"] == 0
        and row["skipped_expert_slots"] == 0
        and not row["compression_allowed"]
        and not row["compression_candidate"]
    )
    return row


def native_moe_layer_gate_status(path: str) -> dict:
    if not path:
        return {"artifact": "", "present": False, "pass": False, "compression_approved": False}
    gate_path = Path(path)
    row = {"artifact": path, "present": gate_path.is_file(), "pass": False, "compression_approved": False}
    if not gate_path.is_file():
        return row
    try:
        doc = load_json(str(gate_path))
    except Exception as exc:  # ponytail: status reporter only, keep parse errors visible.
        row["error"] = str(exc)
        return row
    wall_speedup = doc.get("wall_speedup_moe_vs_per_expert")
    kernel_speedup = doc.get("kernel_speedup_moe_vs_per_expert")
    fused_faster = wall_speedup is not None and float(wall_speedup) > 1.0
    exact = (
        bool(doc.get("same_token_ids", doc.get("same_text")))
        and bool(doc.get("exact_top8_invariant_passed"))
        and int(doc.get("missing_expert_slots", 0) or 0) == 0
        and int(doc.get("skipped_expert_slots", 0) or 0) == 0
    )
    row.update({
        "kind": doc.get("kind"),
        "decision": doc.get("decision"),
        "interpretation": doc.get("interpretation"),
        "exact_top8_invariant_passed": bool(doc.get("exact_top8_invariant_passed")),
        "same_token_ids": doc.get("same_token_ids"),
        "same_text": doc.get("same_text"),
        "selected_expert_slots": doc.get("selected_expert_slots"),
        "missing_expert_slots": int(doc.get("missing_expert_slots", 0) or 0),
        "skipped_expert_slots": int(doc.get("skipped_expert_slots", 0) or 0),
        "wall_speedup_moe_vs_per_expert": wall_speedup,
        "kernel_speedup_moe_vs_per_expert": kernel_speedup,
        "fused_faster_than_per_expert": fused_faster,
        "default_enabled": bool(exact and fused_faster),
        "recommendation": "enable_after_cross_prompt_confirmation" if exact and fused_faster else "keep_experimental_off_by_default",
        "pass": exact,
    })
    return row


def case_summaries(fidelity: dict) -> list[dict]:
    rows = []
    for case in fidelity["cases"]:
        source = case["source"]
        sparse = case.get("sparse", source)
        exact_topk = case.get("exact_topk_invariant") or {}
        rows.append({
            "prompt": case.get("prompt", ""),
            "target": case.get("target", source.get("target_text", "")),
            "pass": case["pass"],
            "source_top_text": source["top_text"],
            "source_target_rank": source["target_rank"],
            "sparse_top_text": sparse["top_text"],
            "sparse_target_rank": sparse["target_rank"],
            "top20_overlap": case["top20_overlap"],
            "top256_js": case["top256_js"],
            "final_hidden_rel_l2": case.get("final_hidden_rel_l2"),
            "exact_topk_invariant": exact_topk,
        })
    return rows


def fidelity_exact_topk_ok(fidelity: dict) -> bool:
    cases = fidelity.get("cases") or []
    if not cases:
        return False
    for case in cases:
        inv = case.get("exact_topk_invariant") or {}
        if not (
            inv.get("exact_runtime_mode") is True
            and inv.get("passed") is True
            and int(inv.get("selected_expert_slots", 0) or 0) == int(inv.get("exact_expert_slots_executed", -1) or -1)
            and int(inv.get("missing_expert_slots", 0) or 0) == 0
            and int(inv.get("skipped_expert_slots", 0) or 0) == 0
        ):
            return False
    return True


REQUIRED_CACHE_MODES = {"full", "chunked", "decode"}
REQUIRED_CACHE_CHECKS = {"hidden", "last_logits", "routes"}
REQUIRED_CACHE_KIND = "qwen_cache_parity"
REQUIRED_CACHE_MODEL = "Qwen/Qwen3.6-35B-A3B"
REQUIRED_CACHE_PROMPT_IDS_DIR = "docs/plans/qwen3.6-golden-prompt-ids"
REQUIRED_CACHE_CASE_INDEX = "all"
REQUIRED_CACHE_CASE_COUNT = 10
REQUIRED_SOURCE_COMPARE_KIND = "qwen_source_to_golden_compare"
REQUIRED_GOLDEN_SANITY_KIND = "qwen_golden_sanity"
REQUIRED_GOLDEN_CASE_COUNT = 10
DEFAULT_RETURN_ARCHIVE = "qwen3.6-official-golden-return.tar.gz"
NEXT_GATE_TEXT = {
    "import_official_golden": "Import a sane official golden teacher dump.",
    "run_golden_sanity": "Run golden teacher sanity check.",
    "fix_golden_teacher": "Fix the official golden teacher dump.",
    "run_source_to_golden_compare": "Run source-to-golden comparison.",
    "run_official_cache_parity": "Run official full/chunked/decode cache parity.",
    "fix_official_cache_state_or_runtime": "Fix official cache-state parity before compression.",
    "fix_local_source_path": "Fix local source wrapper or tensor path.",
    "fix_exact_sparse_fidelity": "Fix exact sparse fidelity before compression.",
    "run_exact_sparse_then_compression_gates": "Run exact sparse fidelity, then compression gates.",
}


def returned_archive_status(root: Path | None = None, home: Path | None = None) -> dict:
    root = (root or Path.cwd()).resolve()
    home = (home or Path.home()).resolve()
    candidates = [root / DEFAULT_RETURN_ARCHIVE, home / "Downloads" / DEFAULT_RETURN_ARCHIVE, home / "Desktop" / DEFAULT_RETURN_ARCHIVE]
    rows = [{"path": str(path), "present": path.is_file()} for path in candidates]
    hits = []
    seen = set()
    for path in candidates:
        if not path.is_file():
            continue
        key = str(path.resolve())
        if key not in seen:
            seen.add(key)
            hits.append(path)
    return {
        "filename": DEFAULT_RETURN_ARCHIVE,
        "present": bool(hits),
        "candidate_count": len(hits),
        "ambiguous": len(hits) > 1,
        "selected": str(hits[0]) if len(hits) == 1 else None,
        "candidates": rows,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tar_members(path: Path) -> set[str]:
    with tarfile.open(path, "r:gz") as tar:
        return {member.name.rstrip("/") for member in tar.getmembers()}


def appledouble_members(members: set[str]) -> list[str]:
    return sorted(member for member in members if Path(member).name.startswith("._"))


def validated_tool_members(readiness: dict) -> list[str]:
    tools = []
    for cmd in readiness.get("validated_locally_without_loading_35b") or []:
        tools.extend(re.findall(r"tools/qwen_[A-Za-z0-9_]+\.py", str(cmd)))
    return sorted(set(tools))


def golden_teacher_readiness_status(path: str) -> dict:
    if not path:
        return {"artifact": "", "present": False, "pass": False}
    readiness_path = Path(path)
    row = {"artifact": path, "present": readiness_path.is_file(), "pass": False}
    if not readiness_path.is_file():
        return row
    try:
        readiness = load_json(str(readiness_path))
    except Exception as exc:  # ponytail: status reporter only, keep parse errors visible.
        row["error"] = str(exc)
        return row
    bundle = readiness.get("handoff_bundle") or {}
    bundle_path = bundle.get("path") or ""
    bundle_file = Path(bundle_path)
    expected_bytes = bundle.get("bytes")
    expected_sha = bundle.get("sha256")
    actual_bytes = bundle_file.stat().st_size if bundle_file.is_file() else None
    actual_sha = sha256_file(bundle_file) if bundle_file.is_file() else None
    validated_tools = validated_tool_members(readiness)
    required_members = sorted(set(REQUIRED_HANDOFF_MEMBERS) | set(validated_tools))
    missing_members = required_members
    appledouble = []
    if bundle_file.is_file():
        try:
            members = tar_members(bundle_file)
            missing_members = [name for name in required_members if name not in members]
            appledouble = appledouble_members(members)
        except Exception as exc:  # ponytail: verifier should fail visibly on unreadable bundles.
            row["handoff_bundle_member_error"] = str(exc)
    row.update({
        "kind": readiness.get("kind"),
        "kind_ok": readiness.get("kind") == "qwen_golden_teacher_readiness",
        "status": readiness.get("status"),
        "official_golden_present_locally": bool(readiness.get("official_golden_present_locally")),
        "handoff_bundle_path": bundle_path,
        "handoff_bundle_present": bundle_file.is_file(),
        "handoff_bundle_expected_bytes": expected_bytes,
        "handoff_bundle_actual_bytes": actual_bytes,
        "handoff_bundle_bytes_match": actual_bytes == expected_bytes,
        "handoff_bundle_expected_sha256": expected_sha,
        "handoff_bundle_actual_sha256": actual_sha,
        "handoff_bundle_sha256_match": actual_sha == expected_sha,
        "handoff_bundle_required_member_count": len(required_members),
        "handoff_bundle_validated_tool_count": len(validated_tools),
        "handoff_bundle_missing_required_members": missing_members,
        "handoff_bundle_required_members_present": not missing_members,
        "handoff_bundle_appledouble_members": appledouble,
        "handoff_bundle_appledouble_free": not appledouble,
    })
    row["pass"] = (
        row["kind_ok"]
        and row["status"] == "READY_FOR_EXTERNAL_OFFICIAL_DUMP"
        and row["handoff_bundle_present"]
        and row["handoff_bundle_bytes_match"]
        and row["handoff_bundle_sha256_match"]
        and row["handoff_bundle_required_members_present"]
        and row["handoff_bundle_appledouble_free"]
    )
    return row


def cache_parity_status(path: str) -> dict:
    parity_path = Path(path)
    row = {
        "artifact": path,
        "present": parity_path.is_file(),
        "pass": False,
    }
    if not parity_path.is_file():
        return row
    try:
        parity = load_json(str(parity_path))
    except Exception as exc:  # ponytail: status reporter only, keep parse errors visible.
        row["error"] = str(exc)
        return row
    modes = set(parity.get("modes") or [])
    checks = set(parity.get("checks") or [])
    cases = parity.get("cases") or []
    case_indices = [case.get("case_index") for case in cases if isinstance(case, dict)]
    row.update({
        "kind": parity.get("kind"),
        "kind_ok": parity.get("kind") == REQUIRED_CACHE_KIND,
        "model": parity.get("model"),
        "model_ok": parity.get("model") == REQUIRED_CACHE_MODEL,
        "prompt_ids_dir": parity.get("prompt_ids_dir"),
        "prompt_ids_dir_ok": parity.get("prompt_ids_dir") == REQUIRED_CACHE_PROMPT_IDS_DIR,
        "case_index": parity.get("case_index"),
        "case_index_ok": parity.get("case_index") == REQUIRED_CACHE_CASE_INDEX,
        "case_count": parity.get("case_count"),
        "case_count_ok": parity.get("case_count") == REQUIRED_CACHE_CASE_COUNT,
        "case_rows": len(cases),
        "case_rows_ok": len(cases) == REQUIRED_CACHE_CASE_COUNT,
        "case_indices": case_indices,
        "case_indices_ok": case_indices == list(range(REQUIRED_CACHE_CASE_COUNT)),
        "case_rows_pass": bool(cases) and all(isinstance(case, dict) and bool(case.get("pass")) for case in cases),
        "require_hybrid_cache": bool(parity.get("require_hybrid_cache")),
        "cache_pass": bool(parity.get("cache_pass")),
        "modes": sorted(modes),
        "checks": sorted(checks),
        "missing_modes": sorted(REQUIRED_CACHE_MODES - modes),
        "missing_checks": sorted(REQUIRED_CACHE_CHECKS - checks),
    })
    row["pass"] = (
        bool(parity.get("pass"))
        and row["kind_ok"]
        and row["model_ok"]
        and row["prompt_ids_dir_ok"]
        and row["case_index_ok"]
        and row["case_count_ok"]
        and row["case_rows_ok"]
        and row["case_indices_ok"]
        and row["case_rows_pass"]
        and row["require_hybrid_cache"]
        and row["cache_pass"]
        and not row["missing_modes"]
        and not row["missing_checks"]
    )
    return row


def same_path(a: str | None, b: str) -> bool:
    if not a:
        return False
    try:
        return Path(a).expanduser().resolve() == Path(b).expanduser().resolve()
    except OSError:
        return str(a) == str(b)


def golden_sanity_status(path: str, golden_dir: str, local_dir: str = "") -> dict:
    sanity_path = Path(path)
    row = {
        "artifact": path,
        "present": sanity_path.is_file(),
        "pass": False,
    }
    if not sanity_path.is_file():
        return row
    try:
        sanity = load_json(str(sanity_path))
    except Exception as exc:  # ponytail: status reporter only, keep parse errors visible.
        row["error"] = str(exc)
        return row
    row.update({
        "kind": sanity.get("kind"),
        "kind_ok": sanity.get("kind") == REQUIRED_GOLDEN_SANITY_KIND,
        "golden_dir": sanity.get("golden_dir"),
        "golden_dir_ok": same_path(sanity.get("golden_dir"), golden_dir),
        "local_dir": sanity.get("local_dir"),
        "local_dir_ok": True if not local_dir else same_path(sanity.get("local_dir"), local_dir),
        "require_traces": bool(sanity.get("require_traces")),
        "case_count": sanity.get("case_count"),
        "case_count_ok": sanity.get("case_count") == REQUIRED_GOLDEN_CASE_COUNT,
    })
    row["pass"] = (
        bool(sanity.get("pass"))
        and row["kind_ok"]
        and row["golden_dir_ok"]
        and row["local_dir_ok"]
        and row["require_traces"]
        and row["case_count_ok"]
    )
    return row


def compression_gate(
    golden_dir: str,
    source_vs_golden: str,
    official_cache_parity: str = "docs/plans/qwen3.6-official-cache-parity.json",
    golden_sanity: str = "docs/plans/qwen3.6-golden-sanity.json",
    local_dir: str = "",
) -> dict:
    compare_path = Path(source_vs_golden)
    compare_pass = False
    compare_error = None
    compare_kind = None
    compare_kind_ok = False
    compare_golden_dir = None
    compare_golden_dir_ok = False
    compare_local_dir = None
    compare_local_dir_ok = False
    compare_manifest_model_ok = False
    compare_allow_incomplete = None
    compare_case_count = None
    compare_case_count_ok = False
    if compare_path.is_file():
        try:
            compare = load_json(str(compare_path))
            compare_kind = compare.get("kind")
            compare_kind_ok = compare_kind == REQUIRED_SOURCE_COMPARE_KIND
            compare_golden_dir = compare.get("golden_dir")
            compare_golden_dir_ok = same_path(compare_golden_dir, golden_dir)
            compare_local_dir = compare.get("local_dir")
            compare_local_dir_ok = True if not local_dir else same_path(compare_local_dir, local_dir)
            compare_manifest_model_ok = bool(compare.get("golden_manifest_model_ok"))
            compare_allow_incomplete = bool(compare.get("allow_incomplete_golden"))
            compare_case_count = compare.get("case_count")
            compare_case_count_ok = compare_case_count == REQUIRED_GOLDEN_CASE_COUNT
            compare_pass = (
                bool(compare.get("pass"))
                and compare_kind_ok
                and compare_golden_dir_ok
                and compare_local_dir_ok
                and compare_manifest_model_ok
                and not compare_allow_incomplete
                and compare_case_count_ok
                and not compare.get("missing_required_evidence")
            )
        except Exception as exc:  # ponytail: status reporter only, surface parse failures without custom error plumbing.
            compare_error = str(exc)

    golden_present = Path(golden_dir).is_dir()
    sanity = golden_sanity_status(golden_sanity, golden_dir, local_dir)
    parity = cache_parity_status(official_cache_parity)

    if not golden_present:
        status = "WAITING_FOR_GOLDEN_TEACHER"
        step = "import_official_golden"
    elif not sanity["present"]:
        status = "WAITING_FOR_GOLDEN_SANITY"
        step = "run_golden_sanity"
    elif not sanity["pass"]:
        status = "GOLDEN_SANITY_FAILED"
        step = "fix_golden_teacher"
    elif not compare_path.is_file():
        status = "WAITING_FOR_SOURCE_TO_GOLDEN_COMPARE"
        step = "run_source_to_golden_compare"
    elif compare_pass and not parity["present"]:
        status = "WAITING_FOR_OFFICIAL_CACHE_PARITY"
        step = "run_official_cache_parity"
    elif compare_pass and not parity["pass"]:
        status = "OFFICIAL_CACHE_PARITY_FAILED"
        step = "fix_official_cache_state_or_runtime"
    elif compare_pass:
        status = "SOURCE_TEACHER_TRUSTED"
        step = "run_exact_sparse_then_compression_gates"
    else:
        status = "SOURCE_TO_GOLDEN_FAILED"
        step = "fix_local_source_path"

    allowed = status == "SOURCE_TEACHER_TRUSTED"
    row = {
        "status": status,
        "compression_allowed": allowed,
        "static_pack_generation": "frozen" if not allowed else "allowed_after_explicit_fidelity_gate",
        "golden_dir": golden_dir,
        "golden_present": golden_present,
        "returned_archive": returned_archive_status(),
        "golden_sanity": sanity,
        "source_vs_golden": source_vs_golden,
        "source_vs_golden_present": compare_path.is_file(),
        "source_vs_golden_kind": compare_kind,
        "source_vs_golden_kind_ok": compare_kind_ok,
        "source_vs_golden_golden_dir": compare_golden_dir,
        "source_vs_golden_golden_dir_ok": compare_golden_dir_ok,
        "source_vs_golden_local_dir": compare_local_dir,
        "source_vs_golden_local_dir_ok": compare_local_dir_ok,
        "source_vs_golden_manifest_model_ok": compare_manifest_model_ok,
        "source_vs_golden_allow_incomplete": compare_allow_incomplete,
        "source_vs_golden_case_count": compare_case_count,
        "source_vs_golden_case_count_ok": compare_case_count_ok,
        "source_vs_golden_pass": compare_pass,
        "official_cache_parity": parity,
        "next_step": step,
    }
    if compare_error:
        row["source_vs_golden_error"] = compare_error
    return row


def summarize(
    fidelity: dict,
    policy: dict | None,
    max_good_rank: int,
    cache_plan: dict | None = None,
    local_source_untrusted: bool = False,
    golden_dir: str = "golden/qwen3.6-official",
    source_vs_golden: str = "docs/plans/qwen3.6-source-vs-golden.json",
    official_cache_parity: str = "docs/plans/qwen3.6-official-cache-parity.json",
    golden_sanity: str = "docs/plans/qwen3.6-golden-sanity.json",
    local_dir: str = "",
    mlx_runtime_smoke: str = "",
    prompted_q4_smoke: str = "",
    cached_decode_compare: str = "",
    arithmetic_source_quality: str = "",
    ablation_gate: str = "",
    candidate_cards: list[str] | None = None,
    candidate_action_gate: str = "",
    block_sparse_probe_plan: str = "",
    block_sparse_dryrun_estimate: str = "",
    q4_native_stage_probe: str = "",
    circuit_ledger: str = "",
    prompt_behavior_readout: str = "",
    extension_profile_gate: str = "",
    benchmark_prompts: str = "",
    benchmark_auto_gate_summary: str = "",
    route_overlap: str = "",
    exact_runtime_invariant_smoke: str = "",
    native_moe_layer_gate: str = "",
    standard_runtime_matrix_coverage: str = "",
    standard_runtime_cache_policy_selector: str = "",
    matrix_auto_cache_policy_runtime_smoke: str = "",
    matrix_extension_policy_consistency: str = "",
    combined_auto_cache_extension_runtime_smoke: str = "",
    lowbit_linear_cache_summary: str = "",
    stale_ablation_audit: str = "",
    golden_teacher_readiness: str = "",
) -> dict:
    case = fidelity["cases"][0]
    source = case["source"]
    routes = case.get("route_metrics") or {}
    gate = compression_gate(golden_dir, source_vs_golden, official_cache_parity, golden_sanity, local_dir)
    sparse_fidelity_exact_topk_ok = fidelity_exact_topk_ok(fidelity)
    if gate["compression_allowed"] and (not all(row.get("pass") for row in fidelity["cases"]) or not sparse_fidelity_exact_topk_ok):
        gate = dict(gate)
        gate.update({
            "status": "SOURCE_OK_SPARSE_FAIL",
            "compression_allowed": False,
            "static_pack_generation": "frozen",
            "next_step": "fix_exact_sparse_fidelity",
        })
    source_ok = source["target_rank"] <= max_good_rank
    source_status = (
        "SOURCE_OK_TRUSTED"
        if source_ok and gate["compression_allowed"]
        else "LOCAL_SOURCE_OK_UNTRUSTED"
        if source_ok and local_source_untrusted
        else "SOURCE_OK"
        if source_ok
        else "BROKEN_SOURCE"
    )
    sparse_status = (
        "SPARSE_OK_BUT_SOURCE_BAD"
        if case["pass"] and not source_ok
        else "SPARSE_OK_AGAINST_LOCAL_SOURCE"
        if case["pass"] and local_source_untrusted
        else "SPARSE_OK"
        if case["pass"]
        else "SPARSE_FAIL"
    )
    gate = dict(gate)
    gate.update({
        "source_status": source_status,
        "sparse_status": sparse_status,
        "sparse_fidelity_exact_topk_ok": sparse_fidelity_exact_topk_ok,
    })
    row = {
        "kind": "qwen_current_source_status",
        "fidelity_kind": fidelity.get("kind"),
        "local_dir": local_dir,
        "local_dir_present": bool(local_dir and Path(local_dir).is_dir()),
        "local_mlx_snapshot": local_mlx_snapshot_status(local_dir),
        "rmsnorm_mode": fidelity.get("rmsnorm_mode", "hf-offset"),
        "load_missing_experts": fidelity.get("load_missing_experts"),
        "sparse_fidelity_exact_topk_ok": sparse_fidelity_exact_topk_ok,
        "source_status": source_status,
        "sparse_status": sparse_status,
        "max_good_target_rank": max_good_rank,
        "source": {
            "top_text": source["top_text"],
            "top_token_id": source["top_token_id"],
            "target_text": source["target_text"],
            "target_rank": source["target_rank"],
            "target_score": source["target_score"],
            "final_hidden_norm": source.get("final_hidden_norm"),
        },
        "sparse_fidelity": {
            "candidate": case["candidate"],
            "pass": case["pass"],
            "top_match": case["top_match"],
            "top20_overlap": case["top20_overlap"],
            "top256_js": case["top256_js"],
            "final_hidden_rel_l2": case.get("final_hidden_rel_l2"),
            "exact_topk_invariant": case.get("exact_topk_invariant") or {},
            "route_exact_match_rate": routes.get("exact_match_rate"),
            "route_min_overlap": routes.get("min_overlap"),
        },
        "cases": case_summaries(fidelity),
        "next_gate": NEXT_GATE_TEXT.get(gate["next_step"], gate["next_step"]),
        "compression_gate": gate,
        "mlx_runtime_smoke": mlx_runtime_smoke_status(mlx_runtime_smoke),
        "prompted_q4_smoke": prompted_q4_smoke_status(prompted_q4_smoke),
        "cached_decode_compare": cached_decode_compare_status(cached_decode_compare),
        "arithmetic_source_quality": arithmetic_source_quality_status(arithmetic_source_quality),
        "ablation_gate": ablation_gate_status(ablation_gate),
        "stale_ablation_metadata_audit": stale_ablation_metadata_audit_status(stale_ablation_audit),
        "candidate_cards": [candidate_card_status(path) for path in candidate_cards or []],
        "candidate_action_gate": candidate_action_gate_status(candidate_action_gate),
        "block_sparse_probe_plan": block_sparse_probe_plan_status(block_sparse_probe_plan),
        "block_sparse_dryrun_estimate": block_sparse_dryrun_estimate_status(block_sparse_dryrun_estimate),
        "q4_native_stage_probe": q4_native_stage_probe_status(q4_native_stage_probe),
        "circuit_ledger": circuit_ledger_status(circuit_ledger),
        "prompt_behavior_readout": prompt_behavior_readout_status(prompt_behavior_readout),
        "extension_profile_gate": extension_profile_gate_status(extension_profile_gate),
        "runtime_benchmark_matrix": runtime_benchmark_matrix_status(benchmark_prompts, benchmark_auto_gate_summary),
        "standard_runtime_matrix_coverage": standard_runtime_matrix_coverage_status(standard_runtime_matrix_coverage),
        "standard_runtime_cache_policy_selector": standard_runtime_cache_policy_selector_status(standard_runtime_cache_policy_selector),
        "matrix_auto_cache_policy_runtime_smoke": matrix_auto_cache_policy_runtime_smoke_status(matrix_auto_cache_policy_runtime_smoke),
        "matrix_extension_policy_consistency": matrix_extension_policy_consistency_status(matrix_extension_policy_consistency),
        "combined_auto_cache_extension_runtime_smoke": combined_auto_cache_extension_runtime_smoke_status(combined_auto_cache_extension_runtime_smoke),
        "lowbit_linear_cache_summary": lowbit_linear_cache_summary_status(lowbit_linear_cache_summary),
        "route_overlap": route_overlap_status(route_overlap),
        "exact_runtime_invariant_smoke": exact_runtime_invariant_status(exact_runtime_invariant_smoke),
        "native_moe_layer_gate": native_moe_layer_gate_status(native_moe_layer_gate),
    }
    if golden_teacher_readiness:
        row["golden_teacher_readiness"] = golden_teacher_readiness_status(golden_teacher_readiness)
    if policy:
        top = policy["rows"][0]
        row["output_policy"] = {
            "top_text": top["text"],
            "top_token_id": top["token_id"],
            "top_is_special": top["is_special"],
            "top_is_control_token": top["is_control_token"],
            "special_in_topk": policy["special_in_topk"],
            "control_in_topk": policy["control_in_topk"],
        }
    cache_summary = cache_plan_summary(cache_plan)
    if cache_summary:
        row["exact_sparse_runtime_plan"] = cache_summary
    return row


def self_test() -> None:
    fidelity = {
        "cases": [{
            "candidate": "route-replay",
            "pass": True,
            "top_match": True,
            "top20_overlap": 1.0,
            "top256_js": 0.0,
            "final_hidden_rel_l2": 0.0,
            "route_metrics": {"exact_match_rate": 1.0, "min_overlap": 1.0},
            "exact_topk_invariant": {"measured": True, "exact_runtime_mode": True, "passed": True, "selected_expert_slots": 8, "exact_expert_slots_executed": 8, "missing_expert_slots": 0, "skipped_expert_slots": 0},
            "source": {
                "top_text": ".",
                "top_token_id": 13,
                "target_text": " Paris",
                "target_rank": 100,
                "target_score": -1.0,
                "final_hidden_norm": 2.0,
            },
        }]
    }
    policy = {
        "special_in_topk": 0,
        "control_in_topk": 0,
        "rows": [{"text": ".", "token_id": 13, "is_special": False, "is_control_token": False}],
    }
    cache_plan = {
        "kind": "qwen3.6-route-replay-cache-plan",
        "artifact": "cache-plan.json",
        "totals": {
            "selected_expert_slots": 6,
            "resident_hit_slots": 2,
            "missing_slots": 4,
            "missing_q4_source_bytes": 70,
            "missing_dense_dequant_bytes": 700,
        },
        "fits_budget_q4_missing_only": True,
        "fits_budget_dense_missing_only": True,
        "max_layer_missing_dense_dequant": {"missing_dense_dequant_bytes": 500},
    }
    with tempfile.TemporaryDirectory() as d:
        snap = Path(d) / "models--unsloth--Qwen3.6-35B-A3B-UD-MLX-4bit" / "snapshots" / "x"
        snap.mkdir(parents=True)
        (snap / "tokenizer.json").write_text("{}", encoding="utf-8")
        (snap / "model-00001-of-00001.safetensors").write_text("x", encoding="utf-8")
        (snap / "model.safetensors.index.json").write_text(json.dumps({
            "metadata": {"total_size": 11 * 1024**3},
            "weight_map": {"a": "model-00001-of-00001.safetensors"},
        }), encoding="utf-8")
        (snap / "config.json").write_text(json.dumps({
            "model_type": "qwen3_5_moe",
            "architectures": ["Qwen3_5MoeForConditionalGeneration"],
            "tie_word_embeddings": False,
            "text_config": {
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "vocab_size": 248320,
            },
            "quantization_config": {
                "bits": 4,
                "group_size": 64,
                "mode": "affine",
                "language_model.model.layers.0.mlp.switch_mlp.gate_proj": {"bits": 4},
            },
        }), encoding="utf-8")
        snapshot_row = local_mlx_snapshot_status(str(snap))
        assert snapshot_row["pass"] is True
        (snap / "config.json").write_text(json.dumps({"model_type": "wrong"}), encoding="utf-8")
        assert local_mlx_snapshot_status(str(snap))["pass"] is False
    with tempfile.TemporaryDirectory() as d:
        missing_golden = str(Path(d) / "missing-golden")
        local_source = str(Path(d) / "local-source")
        sanity_path = str(Path(d) / "golden-sanity.json")
        compare_path = str(Path(d) / "source-vs-golden.json")
        parity_path = str(Path(d) / "official-cache-parity.json")
        smoke_path = str(Path(d) / "mlx-smoke.json")
        q4_smoke_path = str(Path(d) / "q4-smoke.json")
        cached_compare_path = str(Path(d) / "cached-compare.json")
        arithmetic_path = str(Path(d) / "arithmetic.json")
        ablation_gate_path = str(Path(d) / "ablation-gate.json")
        candidate_card_path = str(Path(d) / "candidate-card.json")
        candidate_action_gate_path = str(Path(d) / "candidate-action-gate.json")
        block_sparse_probe_plan_path = str(Path(d) / "block-sparse-probe-plan.json")
        block_sparse_dryrun_estimate_path = str(Path(d) / "block-sparse-dryrun-estimate.json")
        q4_stage_probe_path = str(Path(d) / "q4-stage-probe.json")
        circuit_ledger_path = str(Path(d) / "circuit-ledger.json")
        prompt_behavior_path = str(Path(d) / "prompt-behavior.json")
        extension_profile_gate_path = str(Path(d) / "extension-profile-gate.json")
        extension_plan_path = str(Path(d) / "extension-plan.json")
        extension_pack_path = str(Path(d) / "test-extension-routed")
        benchmark_prompts_path = str(Path(d) / "benchmark-prompts.jsonl")
        benchmark_summary_path = str(Path(d) / "benchmark-summary.json")
        route_overlap_path = str(Path(d) / "route-overlap.json")
        exact_invariant_path = str(Path(d) / "exact-invariant.json")
        native_moe_gate_path = str(Path(d) / "native-moe-gate.json")
        standard_matrix_coverage_path = str(Path(d) / "standard-matrix-coverage.json")
        standard_selector_path = str(Path(d) / "standard-selector.json")
        matrix_runtime_smoke_path = str(Path(d) / "matrix-runtime-smoke.json")
        matrix_extension_policy_path = str(Path(d) / "matrix-extension-policy.json")
        combined_runtime_smoke_path = str(Path(d) / "combined-runtime-smoke.json")
        lowbit_linear_cache_summary_path = str(Path(d) / "lowbit-linear-cache-summary.json")
        stale_ablation_audit_path = str(Path(d) / "stale-ablation-audit.json")
        readiness_path = str(Path(d) / "readiness.json")
        handoff_path = str(Path(d) / "handoff.tar.gz")
        handoff_src = Path(d) / "handoff-src"
        self_test_members = sorted(set(REQUIRED_HANDOFF_MEMBERS) | {"tools/qwen_goal_gap_audit.py"})
        for member in self_test_members:
            path = handoff_src / member
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("x", encoding="utf-8")
        with tarfile.open(handoff_path, "w:gz") as tar:
            for member in self_test_members:
                tar.add(handoff_src / member, arcname=member)
        handoff_sha = sha256_file(Path(handoff_path))
        Path(readiness_path).write_text(json.dumps({
            "kind": "qwen_golden_teacher_readiness",
            "status": "READY_FOR_EXTERNAL_OFFICIAL_DUMP",
            "official_golden_present_locally": False,
            "validated_locally_without_loading_35b": [
                "python3 tools/qwen_goal_gap_audit.py --self-test"
            ],
            "handoff_bundle": {
                "path": handoff_path,
                "bytes": Path(handoff_path).stat().st_size,
                "sha256": handoff_sha,
            },
        }), encoding="utf-8")
        Path(smoke_path).write_text(json.dumps({"kind": "qwen_mlx_runtime_smoke", "status": "RSS_LIMIT", "pass": False, "max_rss_bytes": 9, "max_rss_limit_bytes": 8}), encoding="utf-8")
        Path(q4_smoke_path).write_text(json.dumps({"kind": "qwen_prompted_q4_generate", "input_mode": "layers0_3_post_mixer", "rmsnorm_mode": "plain", "layer": 0, "layers_run": 4, "topk": 8, "steps_requested": 1, "generated_text": "x", "final_text": "ax", "steps": [{"text": "x", "forward_source_q4_bytes": 80, "top_logits": [{"token_id": 1, "text": "x", "score": 2.0}]}], "pass": True, "all_topk_loaded_from_source_q4": True, "max_rss_bytes": 7, "max_rss_limit_bytes": 8}), encoding="utf-8")
        Path(cached_compare_path).write_text(json.dumps({"kind": "qwen_cached_decode_current_compare", "cached_text": "ax", "cached_tokens": ["x"], "recompute3_prefix_match": True, "historical8_match": False, "cached_wall_s": 1.5, "cached_max_rss_bytes": 7, "cached_max_rss_within_limit": True, "cached_q4_cache_enabled": False, "compression_candidate": False}), encoding="utf-8")
        Path(arithmetic_path).write_text(json.dumps({
            "kind": "qwen_arithmetic_source_failure_current_summary",
            "local_source_status": "LOCAL_SOURCE_OK_UNTRUSTED",
            "exact_sparse_status": "SPARSE_OK_AGAINST_LOCAL_SOURCE",
            "compression_candidate": False,
            "compression_gate": "WAITING_FOR_GOLDEN_TEACHER",
            "no_cache_first_token": {
                "prompt": "2 + 2 = ",
                "score_margin_5_minus_4": 0.25,
                "max_rss_bytes": 7,
                "top_5": {"rank": 1},
                "target_4": {"rank": 2},
            },
            "sparse_cached_8tok_no_prefetch": {"generated_text": "2 + 2 = 5", "max_rss_within_limit": True},
            "sparse_cached_8tok_pinned192": {"generated_text": "2 + 2 = 5", "max_rss_within_limit": True},
            "runtime_cache_policy_decision": {"recommended_policy": "arithmetic_no_prefetch"},
        }), encoding="utf-8")
        Path(ablation_gate_path).write_text(json.dumps({
            "kind": "qwen_ablation_gate",
            "label": "late_lowweight100_cross_prompt",
            "max_score_delta": 1.0,
            "case_count": 2,
            "pass_count": 1,
            "pass": False,
            "general_policy": False,
            "policy": "rejected as a general policy; use per-prompt gates only",
            "rows": [
                {"artifact": "ok.json", "kind": "ok", "pass": True},
                {"artifact": "bad.json", "kind": "bad", "pass": False, "first_diff_step": 2, "max_abs_selected_token_score_delta": 2.0},
            ],
        }), encoding="utf-8")
        Path(stale_ablation_audit_path).write_text(json.dumps({
            "kind": "qwen_stale_ablation_metadata_audit",
            "pass": False,
            "compression_allowed": False,
            "compression_approved": False,
            "decision": "legacy_false_compression_candidate_ablation_artifacts_are_interpretability_only_not_exact_runtime_evidence",
            "stale_false_compression_candidate_count": 3,
            "fixed_compression_candidate_count": 2,
            "ablation_artifact_count": 5,
            "parse_error_count": 0,
            "current_runtime_tool_fixed": True,
            "current_status_gate_fixed": True,
        }), encoding="utf-8")
        Path(candidate_card_path).write_text(json.dumps({
            "kind": "qwen_candidate_expert_card",
            "layer": 1,
            "expert": 2,
            "policy": "post_use_eviction_hint",
            "compression_approved": False,
            "decode_ablation": {"token_ids_match": True, "max_abs_selected_token_score_delta": 0.1},
            "current_decision": {"compression_gate_status": "WAITING_FOR_GOLDEN_TEACHER"},
        }), encoding="utf-8")
        Path(candidate_action_gate_path).write_text(json.dumps({
            "kind": "qwen_current_candidate_action_gate",
            "scope": "test",
            "compression_gate": {"status": "WAITING_FOR_GOLDEN_TEACHER", "compression_allowed": False, "accepted_compression_action_allowed": False},
            "current_decision": "none approved",
            "rows": [
                {
                    "slot": "1:2",
                    "policy_decision": "prompt_or_teacher_gated_only",
                    "ledger_policy": "post_use_eviction_hint",
                    "runtime_role": "cache hint",
                    "compression_approved": False,
                    "allowed_now": ["exact_top8_execution"],
                    "blocked_now": ["accepted_pruning"],
                }
            ],
        }), encoding="utf-8")
        Path(block_sparse_probe_plan_path).write_text(json.dumps({
            "kind": "qwen_block_sparse_probe_plan",
            "scope": "test",
            "compression_gate": {"status": "WAITING_FOR_GOLDEN_TEACHER", "compression_allowed": False},
            "compression_approved": False,
            "current_decision": "future probes only",
            "rows": [
                {
                    "slot": "3:4",
                    "blocked_now": ["accepted_block_sparse_replacement", "accepted_pruning"],
                    "projection_candidates": [
                        {"projection": "down_proj", "probe_priority": "high", "block16x64_low_rms_lt_1e_2_fraction": 0.75},
                        {"projection": "up_proj", "probe_priority": "medium", "block16x64_low_rms_lt_1e_2_fraction": 0.25},
                    ],
                }
            ],
        }), encoding="utf-8")
        Path(block_sparse_dryrun_estimate_path).write_text(json.dumps({
            "kind": "qwen_block_sparse_dryrun_estimate",
            "compression_approved": False,
            "accepted_block_sparse_replacement_allowed": False,
            "exact_runtime_only_now": True,
            "scope": "test",
            "current_decision": "exact only",
            "high_priority_totals": {"candidate_count": 1, "estimated_payload_ratio_vs_dense_projection": 0.2},
            "totals": {"candidate_count": 2, "estimated_payload_ratio_vs_dense_projection": 0.5},
        }), encoding="utf-8")
        Path(q4_stage_probe_path).write_text(json.dumps({
            "kind": "qwen_q4_native_stage_probe_summary",
            "compression_approved": False,
            "accepted_block_sparse_replacement_allowed": False,
            "scope": "test",
            "interpretation": "test",
            "rows": [{
                "slot": "1:2",
                "q4_to_dense_ratio": 0.140625,
                "native_rel_l2": 1e-6,
                "direct_rel_l2_vs_dequant": 2e-6,
                "max_rss_bytes": 7,
                "dominant_native_stage": "down_proj",
            }],
        }), encoding="utf-8")
        Path(circuit_ledger_path).write_text(json.dumps({
            "kind": "qwen_current_circuit_ledger",
            "scope": "test",
            "compression_gate": {"status": "WAITING_FOR_GOLDEN_TEACHER", "compression_allowed": False},
            "current_decision": "exact only",
            "circuits": [
                {"name": "tool_json_cache_hotspots", "hot_slots": [{"slot": "1:2"}]},
            ],
            "matrix_compression_readout": {
                "last_token_sharedish_top5": {"slots": ["1:2"]},
                "last_token_missing_top5": {"slots": ["3:4"], "block_sparse_probe_leads_after_teacher": ["3:4"]},
                "block_sparse_dryrun_estimate": {"high_priority_payload_ratio_vs_dense": 0.2, "accepted_block_sparse_replacement_allowed": False},
            },
        }), encoding="utf-8")
        Path(prompt_behavior_path).write_text(json.dumps({
            "kind": "qwen_prompt_behavior_readout",
            "scope": "local_untrusted_mlx_q4_exact_sparse",
            "compression_approved": False,
            "runtime": {"case_count": 7, "generated_tokens": 199, "max_rss_bytes": 7, "max_rss_gib": 1.0, "wall_s": 2.0},
            "route_overlap": {
                "last_token_slots_per_case": 320,
                "unique_layer_expert_slots_union": 1920,
                "shared_slots_all_cases": 0,
                "resident_slots": 1570,
                "missing_slots": 350,
                "top_shared_anchor": {"slot": "16:130"},
                "top_missing_slots": ["16:231"],
                "block_sparse_probe_leads_after_teacher": ["14:104", "6:187"],
            },
            "matrix_ranges": {
                "q_code_entropy_bits": {"min": 3.6, "max": 3.8},
                "rank128_energy_fraction": {"min": 0.4, "max": 0.6},
                "rank256_energy_fraction": {"min": 0.7, "max": 0.8},
            },
            "circuit_names": ["raw_france_adjective_iconic_vs_rich"],
        }), encoding="utf-8")
        Path(extension_pack_path).mkdir()
        Path(extension_plan_path).write_text(json.dumps({
            "kind": "qwen3_6_exact_hot_missing_extension_pack_plan",
            "extension_only": True,
            "compression_approved": False,
            "added_hot_missing_count": 1,
            "selected_hot_missing_count": 1,
        }), encoding="utf-8")
        Path(extension_pack_path, "routed-pack-manifest.json").write_text(json.dumps({
            "kind": "qwen3_6_mlx_routed_subset",
            "plan": extension_plan_path,
            "warning": "Exact cache-extension pack plan only. It adds exact q4 source-fallback experts to the resident scaffold; it is not pruning, compression, or teacher approval.",
            "layers": {"0": {"experts": [2]}},
            "estimated_tensor_payload_bytes": 10,
        }), encoding="utf-8")
        Path(extension_profile_gate_path).write_text(json.dumps({
            "kind": "qwen3_6_exact_extension_pack_profile_gate",
            "extension_pack": extension_pack_path,
            "extension_plan": extension_plan_path,
            "compression_approved": False,
            "default_for_unknown_prompt": "disable_extension_pack",
            "selected_cases": ["raw-france"],
            "disabled_cases": ["raw-fox"],
            "rows": [
                {
                    "case": "raw-france",
                    "prompt": "The capital of France is",
                    "decision": "enable_extension_pack",
                    "extension_hit_rate_of_baseline_fallback": 0.5,
                    "threshold_extension_hit_rate_of_baseline_fallback": 0.3,
                    "wall_speedup": 1.2,
                    "same_token_ids": True,
                    "missing_expert_slots": 0,
                    "skipped_expert_slots": 0,
                },
                {
                    "case": "raw-fox",
                    "prompt": "The quick brown fox",
                    "decision": "disable_extension_pack",
                    "extension_hit_rate_of_baseline_fallback": 0.1,
                    "threshold_extension_hit_rate_of_baseline_fallback": 0.3,
                    "wall_speedup": 0.9,
                    "same_token_ids": True,
                    "missing_expert_slots": 0,
                    "skipped_expert_slots": 0,
                },
            ],
        }), encoding="utf-8")
        Path(benchmark_prompts_path).write_text(
            "\n".join([
                json.dumps({"name": "raw_france", "prompt": "The capital of France is", "generate": 32}),
                json.dumps({"name": "coding_completion", "prompt": "def add(a, b):\n    return", "generate": 32}),
            ]) + "\n",
            encoding="utf-8",
        )
        Path(benchmark_summary_path).write_text(json.dumps({
            "kind": "qwen3_6_exact_extension_pack_auto_profile_gate_expected_summary",
            "profile_gate": "extension-profile-gate.json",
            "extension_pack": "generated_packs/test-extension-routed",
            "rows": [
                {
                    "case": "raw-france",
                    "prompt": "The capital of France is",
                    "auto_gate_decision": "enable_extension_pack",
                    "generated_count": 32,
                    "same_token_ids_as_baseline": True,
                    "missing_expert_slots": 0,
                    "skipped_expert_slots": 0,
                    "wall_s": 10.0,
                    "max_rss_bytes": 3,
                },
            ],
            "totals": {
                "case_count": 1,
                "all_exact_no_missing_or_skipped": True,
                "all_same_token_ids_as_baseline": True,
                "max_rss_bytes": 3,
                "baseline_wall_s": 12.0,
                "wall_s": 10.0,
                "wall_speedup_vs_baseline": 1.2,
            },
        }), encoding="utf-8")
        Path(route_overlap_path).write_text(json.dumps({
            "kind": "qwen_benchmark_last_token_route_overlap",
            "benchmark": "benchmark.json",
            "pack": "pack",
            "totals": {
                "case_count": 7,
                "last_token_slots_per_case": 320,
                "unique_layer_expert_slots_union": 3,
                "shared_slots_all_cases": 0,
                "union_q4_mib": 5.0,
                "pack_coverage_union": {
                    "resident_slots": 1,
                    "missing_slots": 2,
                    "resident_slot_fraction": 1 / 3,
                    "missing_q4_mib": 2.0,
                },
            },
            "top_global_slots_by_trace_count": [{"layer": 1, "expert": 2, "trace_count": 6, "resident": True}],
            "pairwise_overlaps": [{"a": "a", "b": "b", "jaccard": 0.1}],
            "interpretation": "test",
        }), encoding="utf-8")
        Path(exact_invariant_path).write_text(json.dumps({
            "kind": "qwen_sparse_cached_generate_benchmark",
            "compression_candidate": False,
            "compression_gate": {"compression_allowed": False},
            "rows": [
                {"name": "a", "exact_top8_invariant": {"measured": True, "exact_runtime_mode": True, "passed": True, "selected_expert_slots": 8, "exact_expert_slots_executed": 8, "missing_expert_slots": 0, "skipped_expert_slots": 0}},
            ],
            "totals": {"max_rss_bytes": 7},
        }), encoding="utf-8")
        Path(native_moe_gate_path).write_text(json.dumps({
            "kind": "qwen_native_q4_perexpert_vs_moe_layer_accumdown_8tok_compare",
            "decision": "keep_native_moe_layer_experimental_until_cross_prompt_32tok_confirms",
            "interpretation": "slower than per-expert native q4",
            "same_token_ids": True,
            "exact_top8_invariant_passed": True,
            "selected_expert_slots": 8,
            "missing_expert_slots": 0,
            "skipped_expert_slots": 0,
            "wall_speedup_moe_vs_per_expert": 0.9,
            "kernel_speedup_moe_vs_per_expert": 0.8,
        }), encoding="utf-8")
        Path(standard_matrix_coverage_path).write_text(json.dumps({
            "kind": "qwen_standard_runtime_matrix_coverage",
            "scope": "Existing exact local-source sparse runtime artifacts only; no model run was performed.",
            "compression_approved": False,
            "teacher_gate_required_for_compression": True,
            "prompt_file": "prompts.jsonl",
            "auto_benchmark": "auto.json",
            "policies": ["no_source_cache_32tok", "exact_lru_256_32tok"],
            "case_count": 2,
            "total_cells": 4,
            "covered_cells": 4,
            "missing_cells": [],
            "next_minimal_gap": [],
            "recommendation_scope": "Exact local-source cache policy only.",
            "fastest_policy_by_case": [
                {"case": "raw_france", "policy": "exact_lru_256_32tok", "wall_s": 0.9},
                {"case": "coding_completion", "policy": "exact_lru_256_32tok", "wall_s": 1.0},
            ],
            "aggregate_policy_totals": [
                {"policy": "no_source_cache_32tok", "covered_cases": 2, "wall_s": 2.1},
                {"policy": "exact_lru_256_32tok", "covered_cases": 2, "wall_s": 1.9},
            ],
            "best_aggregate_policy": {"policy": "exact_lru_256_32tok", "covered_cases": 2, "wall_s": 1.9},
            "recommended_known_prompt_policy_table": {
                "raw_france": "exact_lru_256_32tok",
                "coding_completion": "exact_lru_256_32tok",
            },
            "recommended_unknown_prompt_default": "exact_lru_256_32tok",
            "rows": [
                {
                    "case": "raw_france",
                    "cells": {
                        "no_source_cache_32tok": {"status": "covered", "wall_s": 1.0},
                        "exact_lru_256_32tok": {"status": "covered", "wall_s": 0.9},
                    },
                },
                {
                    "case": "coding_completion",
                    "cells": {
                        "no_source_cache_32tok": {"status": "covered", "wall_s": 1.1},
                        "exact_lru_256_32tok": {"status": "covered_single_run", "wall_s": 1.0},
                    },
                },
            ],
        }), encoding="utf-8")
        Path(standard_selector_path).write_text(json.dumps({
            "kind": "qwen_standard_runtime_cache_policy_selector_smoke",
            "summary": "standard-matrix-coverage.json",
            "selector": "tools/qwen_cache_policy_select.py",
            "generator": "tools/qwen_sparse_cached_generate.py --auto-cache-policy",
            "compression_approved": False,
            "teacher_gate_required_for_compression": True,
            "default_summary_used_by_generator": True,
            "pass": True,
            "selections": [
                {"name": "raw_france", "policy": "profile_gated_prefetch512_32tok", "matrix_case_policy": "profile_gated_prefetch512_32tok"},
                {"name": "raw_fox", "policy": "exact_lru_512_32tok", "matrix_case_policy": "auto_profile_extension_32tok"},
                {"name": "unknown_prompt", "policy": "exact_lru_512_32tok", "matrix_case_policy": "exact_lru_512_32tok"},
                {"name": "a", "policy": "exact_lru_512_32tok", "matrix_case_policy": "exact_lru_512_32tok"},
                {"name": "b", "policy": "exact_lru_512_32tok", "matrix_case_policy": "exact_lru_512_32tok"},
                {"name": "c", "policy": "exact_lru_512_32tok", "matrix_case_policy": "exact_lru_512_32tok"},
                {"name": "d", "policy": "exact_lru_512_32tok", "matrix_case_policy": "exact_lru_512_32tok"},
                {"name": "e", "policy": "exact_lru_512_32tok", "matrix_case_policy": "exact_lru_512_32tok"},
            ],
            "checks": [{"pass": True} for _ in range(8)],
        }), encoding="utf-8")
        Path(matrix_runtime_smoke_path).write_text(json.dumps({
            "kind": "qwen_matrix_auto_cache_policy_runtime_smoke_summary",
            "compression_approved": False,
            "teacher_gate_required_for_compression": True,
            "pass": True,
            "row_count": 2,
            "max_rss_bytes": 8,
            "total_selected_expert_slots": 24,
            "total_exact_expert_slots_executed": 24,
            "rows": [
                {
                    "name": "known",
                    "known_prompt": True,
                    "policy": "profile_gated_prefetch512_32tok",
                    "q4_prefetch_enabled": True,
                    "max_rss_within_limit": True,
                    "compression_candidate": False,
                    "compression_allowed": False,
                    "compression_gate_status": "WAITING_FOR_GOLDEN_TEACHER",
                    "exact_top8_passed": True,
                    "selected_expert_slots": 16,
                    "exact_expert_slots_executed": 16,
                    "missing_expert_slots": 0,
                    "skipped_expert_slots": 0,
                    "max_rss_bytes": 7,
                },
                {
                    "name": "unknown",
                    "known_prompt": False,
                    "policy": "exact_lru_512_32tok",
                    "q4_prefetch_enabled": False,
                    "max_rss_within_limit": True,
                    "compression_candidate": False,
                    "compression_allowed": False,
                    "compression_gate_status": "WAITING_FOR_GOLDEN_TEACHER",
                    "exact_top8_passed": True,
                    "selected_expert_slots": 8,
                    "exact_expert_slots_executed": 8,
                    "missing_expert_slots": 0,
                    "skipped_expert_slots": 0,
                    "max_rss_bytes": 8,
                },
            ],
        }), encoding="utf-8")
        Path(matrix_extension_policy_path).write_text(json.dumps({
            "kind": "qwen_matrix_extension_policy_consistency",
            "matrix": "standard-matrix-coverage.json",
            "selector": "standard-selector.json",
            "extension_gate": "extension-profile-gate.json",
            "auto_benchmark": "auto.json",
            "compression_approved": False,
            "teacher_gate_required_for_compression": True,
            "compression_closed": True,
            "teacher_gate_required": True,
            "auto_extension_policy_is_wrapper": True,
            "q4_only_selector": True,
            "case_count": 7,
            "auto_wrapper_cases": ["raw_fox"],
            "q4_only_fallback_cases": ["raw_fox"],
            "q4_only_fallback_count": 1,
            "pass": True,
            "rows": [
                {"case": "raw_france", "selector_policy": "profile_gated_prefetch512_32tok", "pass": True},
                {"case": "raw_fox", "selector_policy": "exact_lru_512_32tok", "pass": True},
                {"case": "raw_arithmetic", "selector_policy": "exact_lru_512_32tok", "pass": True},
                {"case": "tool_json_no_thinking", "selector_policy": "exact_lru_512_32tok", "pass": True},
                {"case": "chat_france_no_thinking", "selector_policy": "exact_lru_512_32tok", "pass": True},
                {"case": "coding_completion", "selector_policy": "exact_lru_512_32tok", "pass": True},
                {"case": "unknown_prose", "selector_policy": "exact_lru_256_32tok", "pass": True},
            ],
        }), encoding="utf-8")
        Path(combined_runtime_smoke_path).write_text(json.dumps({
            "kind": "qwen_combined_auto_cache_extension_runtime_smoke_summary",
            "compression_approved": False,
            "teacher_gate_required_for_compression": True,
            "pass": True,
            "row_count": 3,
            "known_prompt_count": 2,
            "unknown_prompt_count": 1,
            "enabled_extension_count": 1,
            "disabled_extension_count": 2,
            "q4_prefetch_count": 1,
            "max_rss_bytes": 8,
            "total_selected_expert_slots": 48,
            "total_exact_expert_slots_executed": 48,
            "rows": [
                {
                    "name": "enabled",
                    "known_prompt": True,
                    "policy": "profile_gated_prefetch512_32tok",
                    "extension_gate_enabled": True,
                    "q4_prefetch_enabled": True,
                    "max_rss_within_limit": True,
                    "compression_candidate": False,
                    "compression_allowed": False,
                    "compression_gate_status": "WAITING_FOR_GOLDEN_TEACHER",
                    "exact_top8_passed": True,
                    "selected_expert_slots": 16,
                    "exact_expert_slots_executed": 16,
                    "missing_expert_slots": 0,
                    "skipped_expert_slots": 0,
                },
                {
                    "name": "disabled",
                    "known_prompt": True,
                    "policy": "exact_lru_512_32tok",
                    "extension_gate_enabled": False,
                    "q4_prefetch_enabled": False,
                    "max_rss_within_limit": True,
                    "compression_candidate": False,
                    "compression_allowed": False,
                    "compression_gate_status": "WAITING_FOR_GOLDEN_TEACHER",
                    "exact_top8_passed": True,
                    "selected_expert_slots": 16,
                    "exact_expert_slots_executed": 16,
                    "missing_expert_slots": 0,
                    "skipped_expert_slots": 0,
                },
                {
                    "name": "unknown",
                    "known_prompt": False,
                    "policy": "exact_lru_512_32tok",
                    "extension_gate_enabled": False,
                    "q4_prefetch_enabled": False,
                    "max_rss_within_limit": True,
                    "compression_candidate": False,
                    "compression_allowed": False,
                    "compression_gate_status": "WAITING_FOR_GOLDEN_TEACHER",
                    "exact_top8_passed": True,
                    "selected_expert_slots": 16,
                    "exact_expert_slots_executed": 16,
                    "missing_expert_slots": 0,
                    "skipped_expert_slots": 0,
                },
            ],
        }), encoding="utf-8")
        Path(lowbit_linear_cache_summary_path).write_text(json.dumps({
            "kind": "qwen3.6_lowbit_linear_cache1536_summary",
            "status": "accepted_exact_local_runtime_candidate",
            "compression_candidate": False,
            "all_token_ids_match": True,
            "all_route_ids_match": True,
            "all_within_8gb": True,
            "max_rss_bytes": 7,
            "max_rss_limit_bytes": 8,
            "rows": [{
                "case": "raw_france",
                "schedule": "raw_france_8tok",
                "token_ids_match": True,
                "route_ids_match": True,
                "wall_baseline": 2.0,
                "wall_cache": 1.0,
                "wall_delta_s": -1.0,
                "rss_cache": 7,
                "linear_cache": {
                    "enabled": True,
                    "budget_bytes": 10,
                    "resident_bytes": 9,
                    "hits": 3,
                    "evictions": 0,
                },
            }],
        }), encoding="utf-8")
        row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source)
        assert row["compression_gate"]["status"] == "WAITING_FOR_GOLDEN_TEACHER"
        assert row["sparse_fidelity"]["exact_topk_invariant"]["passed"] is True
        assert row["cases"][0]["exact_topk_invariant"]["selected_expert_slots"] == 8
        readiness_row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source, golden_teacher_readiness=readiness_path)["golden_teacher_readiness"]
        assert readiness_row["present"] is True and readiness_row["pass"] is True
        assert readiness_row["handoff_bundle_sha256_match"] is True
        assert readiness_row["handoff_bundle_required_members_present"] is True
        assert readiness_row["handoff_bundle_validated_tool_count"] == 1
        assert readiness_row["handoff_bundle_appledouble_free"] is True
        assert appledouble_members({"docs/a.json", "docs/._a.json"}) == ["docs/._a.json"]
        smoke_row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source, mlx_runtime_smoke=smoke_path)["mlx_runtime_smoke"]
        assert smoke_row["present"] is True and smoke_row["status"] == "RSS_LIMIT" and smoke_row["pass"] is False
        q4_smoke_row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source, prompted_q4_smoke=q4_smoke_path)["prompted_q4_smoke"]
        assert q4_smoke_row["present"] is True and q4_smoke_row["pass"] is True and q4_smoke_row["fallback_source_quant_bytes"] == 80
        assert q4_smoke_row["input_mode"] == "layers0_3_post_mixer" and q4_smoke_row["layers_run"] == 4
        assert q4_smoke_row["rmsnorm_mode"] == "plain"
        assert q4_smoke_row["top_logits_count"] == 1 and q4_smoke_row["top_token"]["text"] == "x"
        assert q4_smoke_row["generated_text"] == "x" and q4_smoke_row["max_forward_source_q4_bytes"] == 80
        cached_row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source, cached_decode_compare=cached_compare_path)["cached_decode_compare"]
        assert cached_row["present"] is True and cached_row["pass"] is True and cached_row["cached_text"] == "ax"
        arithmetic_row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source, arithmetic_source_quality=arithmetic_path)["arithmetic_source_quality"]
        assert arithmetic_row["present"] is True and arithmetic_row["pass"] is True
        assert arithmetic_row["top_5_rank"] == 1 and arithmetic_row["target_4_rank"] == 2
        assert arithmetic_row["recommended_policy"] == "arithmetic_no_prefetch"
        ablation_row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source, ablation_gate=ablation_gate_path)["ablation_gate"]
        assert ablation_row["present"] is True and ablation_row["pass"] is False
        assert ablation_row["general_policy"] is False and ablation_row["prompt_gated_only"] is True
        assert ablation_row["failed_cases"][0]["first_diff_step"] == 2
        stale_ablation_row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source, stale_ablation_audit=stale_ablation_audit_path)["stale_ablation_metadata_audit"]
        assert stale_ablation_row["present"] is True and stale_ablation_row["pass"] is False
        assert stale_ablation_row["quarantine_active"] is True
        assert stale_ablation_row["legacy_stale_files_present"] is True
        assert stale_ablation_row["stale_false_compression_candidate_count"] == 3
        assert stale_ablation_row["compression_approved"] is False
        candidate_rows = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source, candidate_cards=[candidate_card_path])["candidate_cards"]
        assert candidate_rows[0]["slot"] == "1:2" and candidate_rows[0]["compression_approved"] is False
        assert candidate_rows[0]["decode_token_ids_match"] is True
        action_gate_row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source, candidate_action_gate=candidate_action_gate_path)["candidate_action_gate"]
        assert action_gate_row["present"] is True and action_gate_row["compression_allowed"] is False
        assert action_gate_row["row_count"] == 1 and action_gate_row["rows"][0]["slot"] == "1:2"
        probe_row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source, block_sparse_probe_plan=block_sparse_probe_plan_path)["block_sparse_probe_plan"]
        assert probe_row["present"] is True and probe_row["compression_allowed"] is False
        assert probe_row["compression_approved"] is False and probe_row["slots"] == ["3:4"]
        assert probe_row["accepted_block_sparse_replacement_allowed"] is False
        assert probe_row["exact_runtime_only_now"] is True
        assert probe_row["high_priority_projection_probes"][0]["projection"] == "down_proj"
        assert "accepted_block_sparse_replacement" in probe_row["blocked_now"]
        dryrun_row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source, block_sparse_dryrun_estimate=block_sparse_dryrun_estimate_path)["block_sparse_dryrun_estimate"]
        assert dryrun_row["present"] is True
        assert dryrun_row["accepted_block_sparse_replacement_allowed"] is False
        assert dryrun_row["exact_runtime_only_now"] is True
        assert dryrun_row["high_priority_payload_ratio_vs_dense"] == 0.2
        q4_stage_row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source, q4_native_stage_probe=q4_stage_probe_path)["q4_native_stage_probe"]
        assert q4_stage_row["present"] is True and q4_stage_row["pass"] is True
        assert q4_stage_row["compression_approved"] is False
        assert q4_stage_row["accepted_block_sparse_replacement_allowed"] is False
        assert q4_stage_row["slots"] == ["1:2"]
        assert q4_stage_row["q4_to_dense_ratios"] == [0.140625]
        assert q4_stage_row["dominant_native_stages"]["1:2"] == "down_proj"
        circuit_row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source, circuit_ledger=circuit_ledger_path)["circuit_ledger"]
        assert circuit_row["present"] is True and circuit_row["compression_allowed"] is False
        assert circuit_row["circuit_count"] == 1 and circuit_row["hot_slot_count"] == 1
        assert circuit_row["last_token_sharedish_top5_slots"] == ["1:2"]
        assert circuit_row["last_token_block_sparse_probe_leads_after_teacher"] == ["3:4"]
        assert circuit_row["block_sparse_dryrun_high_priority_payload_ratio_vs_dense"] == 0.2
        assert circuit_row["block_sparse_dryrun_replacement_allowed"] is False
        prompt_row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source, prompt_behavior_readout=prompt_behavior_path)["prompt_behavior_readout"]
        assert prompt_row["present"] is True and prompt_row["pass"] is True
        assert prompt_row["compression_approved"] is False
        assert prompt_row["top_shared_anchor"] == "16:130"
        assert prompt_row["block_sparse_probe_leads_after_teacher"] == ["14:104", "6:187"]
        extension_gate_row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source, extension_profile_gate=extension_profile_gate_path)["extension_profile_gate"]
        assert extension_gate_row["present"] is True and extension_gate_row["pass"] is True
        assert extension_gate_row["compression_approved"] is False
        assert extension_gate_row["unknown_prompt_disables"] is True
        assert extension_gate_row["selected_cases"] == ["raw-france"] and extension_gate_row["disabled_cases"] == ["raw-fox"]
        benchmark_row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source, benchmark_prompts=benchmark_prompts_path, benchmark_auto_gate_summary=benchmark_summary_path)["runtime_benchmark_matrix"]
        assert benchmark_row["present"] is True and benchmark_row["pass"] is True
        assert benchmark_row["prompt_count"] == 2 and benchmark_row["measured_32tok_count"] == 1
        assert benchmark_row["missing_32tok_cases"] == ["coding_completion"]
        assert benchmark_row["full_standard_matrix_complete"] is False
        Path(benchmark_summary_path).write_text(json.dumps({
            "kind": "qwen_sparse_cached_generate_benchmark",
            "rows": [
                {
                    "name": "raw_france",
                    "prompt": "The capital of France is",
                    "generated_count": 32,
                    "max_rss_bytes": 3,
                    "max_rss_within_limit": True,
                    "native_breakdown": {"missing_expert_slots": 0, "skipped_expert_slots": 0},
                },
                {
                    "name": "coding_completion",
                    "prompt": "def add(a, b):\n    return",
                    "generated_count": 7,
                    "max_rss_bytes": 4,
                    "max_rss_within_limit": True,
                    "native_breakdown": {"missing_expert_slots": 0, "skipped_expert_slots": 0},
                },
            ],
            "totals": {"all_rss_within_limit": True, "generated_count": 39, "max_rss_bytes": 4, "wall_s": 2.0},
        }), encoding="utf-8")
        benchmark_row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source, benchmark_prompts=benchmark_prompts_path, benchmark_auto_gate_summary=benchmark_summary_path)["runtime_benchmark_matrix"]
        assert benchmark_row["pass"] is True and benchmark_row["full_standard_matrix_complete"] is True
        assert benchmark_row["short_generated_cases"] == ["coding_completion"]
        bench_doc = load_json(benchmark_summary_path)
        bench_doc["compression_candidate"] = True
        Path(benchmark_summary_path).write_text(json.dumps(bench_doc), encoding="utf-8")
        benchmark_row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source, benchmark_prompts=benchmark_prompts_path, benchmark_auto_gate_summary=benchmark_summary_path)["runtime_benchmark_matrix"]
        assert benchmark_row["compression_candidate"] is True and benchmark_row["pass"] is False
        route_row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source, route_overlap=route_overlap_path)["route_overlap"]
        assert route_row["present"] is True and route_row["pass"] is True
        assert route_row["top_trace_count_slot"]["slot"] == "1:2"
        assert route_row["compression_approved"] is False
        invariant_row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source, exact_runtime_invariant_smoke=exact_invariant_path)["exact_runtime_invariant_smoke"]
        assert invariant_row["present"] is True and invariant_row["pass"] is True
        assert invariant_row["selected_expert_slots"] == invariant_row["exact_expert_slots_executed"] == 8
        native_moe_row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source, native_moe_layer_gate=native_moe_gate_path)["native_moe_layer_gate"]
        assert native_moe_row["present"] is True and native_moe_row["pass"] is True
        assert native_moe_row["default_enabled"] is False
        assert native_moe_row["recommendation"] == "keep_experimental_off_by_default"
        standard_matrix_row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source, standard_runtime_matrix_coverage=standard_matrix_coverage_path)["standard_runtime_matrix_coverage"]
        assert standard_matrix_row["present"] is True and standard_matrix_row["pass"] is True
        assert standard_matrix_row["covered_cells"] == standard_matrix_row["total_cells"] == 4
        assert standard_matrix_row["compression_approved"] is False
        assert standard_matrix_row["teacher_gate_required_for_compression"] is True
        assert standard_matrix_row["recommended_unknown_prompt_default"] == "exact_lru_256_32tok"
        assert standard_matrix_row["best_aggregate_policy"]["policy"] == "exact_lru_256_32tok"
        assert standard_matrix_row["rows"][0]["missing_policies"] == []
        selector_row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source, standard_runtime_cache_policy_selector=standard_selector_path)["standard_runtime_cache_policy_selector"]
        assert selector_row["present"] is True and selector_row["pass"] is True
        assert selector_row["unknown_prompt_policy"] == "exact_lru_512_32tok"
        assert selector_row["extension_fallback_count"] == 1
        runtime_smoke_row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source, matrix_auto_cache_policy_runtime_smoke=matrix_runtime_smoke_path)["matrix_auto_cache_policy_runtime_smoke"]
        assert runtime_smoke_row["present"] is True and runtime_smoke_row["pass"] is True
        assert runtime_smoke_row["known_prefetch_count"] == 1 and runtime_smoke_row["unknown_lru512_count"] == 1
        matrix_extension_row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source, matrix_extension_policy_consistency=matrix_extension_policy_path)["matrix_extension_policy_consistency"]
        assert matrix_extension_row["present"] is True and matrix_extension_row["pass"] is True
        assert matrix_extension_row["q4_only_fallback_cases"] == ["raw_fox"]
        combined_runtime_row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source, combined_auto_cache_extension_runtime_smoke=combined_runtime_smoke_path)["combined_auto_cache_extension_runtime_smoke"]
        assert combined_runtime_row["present"] is True and combined_runtime_row["pass"] is True
        assert combined_runtime_row["enabled_extension_count"] == 1 and combined_runtime_row["unknown_prompt_count"] == 1
        lowbit_linear_row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source, lowbit_linear_cache_summary=lowbit_linear_cache_summary_path)["lowbit_linear_cache_summary"]
        assert lowbit_linear_row["present"] is True and lowbit_linear_row["pass"] is True
        assert lowbit_linear_row["all_cache_exact_no_eviction"] is True
        assert "returned_archive" in row["compression_gate"]
        assert row["next_gate"] == "Import a sane official golden teacher dump."
        archive_probe = returned_archive_status(Path(d) / "repo", Path(d) / "home")
        assert archive_probe["present"] is False
        (Path(d) / "home/Downloads").mkdir(parents=True)
        (Path(d) / "home/Downloads" / DEFAULT_RETURN_ARCHIVE).write_text("x", encoding="utf-8")
        archive_probe = returned_archive_status(Path(d) / "repo", Path(d) / "home")
        assert archive_probe["present"] is True
        assert archive_probe["candidate_count"] == 1
        assert archive_probe["ambiguous"] is False
        (Path(d) / "home/Desktop").mkdir()
        (Path(d) / "home/Desktop" / DEFAULT_RETURN_ARCHIVE).write_text("x", encoding="utf-8")
        archive_probe = returned_archive_status(Path(d) / "repo", Path(d) / "home")
        assert archive_probe["candidate_count"] == 2
        assert archive_probe["ambiguous"] is True
        Path(missing_golden).mkdir()
        Path(local_source).mkdir()
        row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source)
        assert row["compression_gate"]["status"] == "WAITING_FOR_GOLDEN_SANITY"
        Path(sanity_path).write_text(json.dumps({"kind": "qwen_golden_sanity", "golden_dir": "wrong", "pass": True, "require_traces": True}), encoding="utf-8")
        row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source)
        assert row["compression_gate"]["status"] == "GOLDEN_SANITY_FAILED"
        Path(sanity_path).write_text(json.dumps({"kind": "qwen_golden_sanity", "golden_dir": missing_golden, "pass": True, "require_traces": False}), encoding="utf-8")
        row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source)
        assert row["compression_gate"]["status"] == "GOLDEN_SANITY_FAILED"
        Path(sanity_path).write_text(json.dumps({"kind": "qwen_golden_sanity", "golden_dir": missing_golden, "local_dir": "wrong", "pass": True, "require_traces": True}), encoding="utf-8")
        row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source)
        assert row["compression_gate"]["status"] == "GOLDEN_SANITY_FAILED"
        Path(sanity_path).write_text(json.dumps({"kind": "qwen_golden_sanity", "golden_dir": missing_golden, "local_dir": local_source, "pass": True, "require_traces": True, "case_count": 9}), encoding="utf-8")
        row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source)
        assert row["compression_gate"]["status"] == "GOLDEN_SANITY_FAILED"
        Path(sanity_path).write_text(json.dumps({"kind": "qwen_golden_sanity", "golden_dir": missing_golden, "local_dir": local_source, "pass": True, "require_traces": True, "case_count": 10}), encoding="utf-8")
        row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source)
        assert row["compression_gate"]["status"] == "WAITING_FOR_SOURCE_TO_GOLDEN_COMPARE"
        Path(compare_path).write_text(json.dumps({"pass": True, "missing_required_evidence": []}), encoding="utf-8")
        row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source)
        assert row["compression_gate"]["status"] == "SOURCE_TO_GOLDEN_FAILED"
        Path(compare_path).write_text(json.dumps({"kind": "qwen_source_to_golden_compare", "golden_dir": "wrong", "pass": True, "missing_required_evidence": []}), encoding="utf-8")
        row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source)
        assert row["compression_gate"]["status"] == "SOURCE_TO_GOLDEN_FAILED"
        Path(compare_path).write_text(json.dumps({"kind": "qwen_source_to_golden_compare", "golden_dir": missing_golden, "local_dir": "wrong", "pass": True, "missing_required_evidence": []}), encoding="utf-8")
        row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source)
        assert row["compression_gate"]["status"] == "SOURCE_TO_GOLDEN_FAILED"
        Path(compare_path).write_text(json.dumps({"kind": "qwen_source_to_golden_compare", "golden_dir": missing_golden, "local_dir": local_source, "allow_incomplete_golden": True, "pass": True, "missing_required_evidence": []}), encoding="utf-8")
        row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source)
        assert row["compression_gate"]["status"] == "SOURCE_TO_GOLDEN_FAILED"
        Path(compare_path).write_text(json.dumps({"kind": "qwen_source_to_golden_compare", "golden_dir": missing_golden, "local_dir": local_source, "allow_incomplete_golden": False, "pass": True, "missing_required_evidence": []}), encoding="utf-8")
        row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source)
        assert row["compression_gate"]["status"] == "SOURCE_TO_GOLDEN_FAILED"
        Path(compare_path).write_text(json.dumps({"kind": "qwen_source_to_golden_compare", "golden_dir": missing_golden, "local_dir": local_source, "golden_manifest_model_ok": True, "allow_incomplete_golden": False, "pass": True, "missing_required_evidence": []}), encoding="utf-8")
        row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source)
        assert row["compression_gate"]["status"] == "SOURCE_TO_GOLDEN_FAILED"
        Path(compare_path).write_text(json.dumps({"kind": "qwen_source_to_golden_compare", "golden_dir": missing_golden, "local_dir": local_source, "golden_manifest_model_ok": True, "allow_incomplete_golden": False, "case_count": 10, "pass": True, "missing_required_evidence": []}), encoding="utf-8")
        row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source)
        assert row["compression_gate"]["status"] == "WAITING_FOR_OFFICIAL_CACHE_PARITY"
        Path(parity_path).write_text(json.dumps({"pass": False, "cache_pass": False, "modes": ["full"], "checks": ["hidden"]}), encoding="utf-8")
        row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source)
        assert row["compression_gate"]["status"] == "OFFICIAL_CACHE_PARITY_FAILED"
        Path(parity_path).write_text(json.dumps({"pass": True, "cache_pass": True, "modes": ["full", "chunked", "decode"], "checks": ["hidden", "last_logits", "routes"]}), encoding="utf-8")
        row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source)
        assert row["compression_gate"]["status"] == "OFFICIAL_CACHE_PARITY_FAILED"
        Path(parity_path).write_text(json.dumps({"kind": "qwen_cache_parity", "pass": True, "cache_pass": True, "require_hybrid_cache": False, "modes": ["full", "chunked", "decode"], "checks": ["hidden", "last_logits", "routes"]}), encoding="utf-8")
        row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source)
        assert row["compression_gate"]["status"] == "OFFICIAL_CACHE_PARITY_FAILED"
        Path(parity_path).write_text(json.dumps({"kind": "qwen_cache_parity", "model": "wrong", "pass": True, "cache_pass": True, "require_hybrid_cache": True, "modes": ["full", "chunked", "decode"], "checks": ["hidden", "last_logits", "routes"]}), encoding="utf-8")
        row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source)
        assert row["compression_gate"]["status"] == "OFFICIAL_CACHE_PARITY_FAILED"
        Path(parity_path).write_text(json.dumps({"kind": "qwen_cache_parity", "model": "Qwen/Qwen3.6-35B-A3B", "pass": True, "cache_pass": True, "require_hybrid_cache": True, "modes": ["full", "chunked", "decode"], "checks": ["hidden", "last_logits", "routes"]}), encoding="utf-8")
        row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source)
        assert row["compression_gate"]["status"] == "OFFICIAL_CACHE_PARITY_FAILED"
        Path(parity_path).write_text(json.dumps({"kind": "qwen_cache_parity", "model": "Qwen/Qwen3.6-35B-A3B", "prompt_ids_dir": "wrong", "case_index": 0, "pass": True, "cache_pass": True, "require_hybrid_cache": True, "modes": ["full", "chunked", "decode"], "checks": ["hidden", "last_logits", "routes"]}), encoding="utf-8")
        row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source)
        assert row["compression_gate"]["status"] == "OFFICIAL_CACHE_PARITY_FAILED"
        Path(parity_path).write_text(json.dumps({"kind": "qwen_cache_parity", "model": "Qwen/Qwen3.6-35B-A3B", "prompt_ids_dir": "docs/plans/qwen3.6-golden-prompt-ids", "case_index": 1, "case_count": 10, "pass": True, "cache_pass": True, "require_hybrid_cache": True, "modes": ["full", "chunked", "decode"], "checks": ["hidden", "last_logits", "routes"]}), encoding="utf-8")
        row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source)
        assert row["compression_gate"]["status"] == "OFFICIAL_CACHE_PARITY_FAILED"
        Path(parity_path).write_text(json.dumps({"kind": "qwen_cache_parity", "model": "Qwen/Qwen3.6-35B-A3B", "prompt_ids_dir": "docs/plans/qwen3.6-golden-prompt-ids", "case_index": "all", "case_count": 9, "pass": True, "cache_pass": True, "require_hybrid_cache": True, "modes": ["full", "chunked", "decode"], "checks": ["hidden", "last_logits", "routes"]}), encoding="utf-8")
        row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source)
        assert row["compression_gate"]["status"] == "OFFICIAL_CACHE_PARITY_FAILED"
        Path(parity_path).write_text(json.dumps({"kind": "qwen_cache_parity", "model": "Qwen/Qwen3.6-35B-A3B", "prompt_ids_dir": "docs/plans/qwen3.6-golden-prompt-ids", "case_index": "all", "case_count": 10, "pass": True, "cache_pass": True, "require_hybrid_cache": True, "modes": ["full", "chunked", "decode"], "checks": ["hidden", "last_logits", "routes"]}), encoding="utf-8")
        row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source)
        assert row["compression_gate"]["status"] == "OFFICIAL_CACHE_PARITY_FAILED"
        Path(parity_path).write_text(json.dumps({"kind": "qwen_cache_parity", "model": "Qwen/Qwen3.6-35B-A3B", "prompt_ids_dir": "docs/plans/qwen3.6-golden-prompt-ids", "case_index": "all", "case_count": 10, "pass": True, "cache_pass": True, "require_hybrid_cache": True, "modes": ["full", "chunked", "decode"], "checks": ["hidden", "last_logits", "routes"], "cases": [{"pass": True}] * 9}), encoding="utf-8")
        row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source)
        assert row["compression_gate"]["status"] == "OFFICIAL_CACHE_PARITY_FAILED"
        Path(parity_path).write_text(json.dumps({"kind": "qwen_cache_parity", "model": "Qwen/Qwen3.6-35B-A3B", "prompt_ids_dir": "docs/plans/qwen3.6-golden-prompt-ids", "case_index": "all", "case_count": 10, "pass": True, "cache_pass": True, "require_hybrid_cache": True, "modes": ["full", "chunked", "decode"], "checks": ["hidden", "last_logits", "routes"], "cases": [{"pass": True}] * 9 + [{"pass": False}]}), encoding="utf-8")
        row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source)
        assert row["compression_gate"]["status"] == "OFFICIAL_CACHE_PARITY_FAILED"
        Path(parity_path).write_text(json.dumps({"kind": "qwen_cache_parity", "model": "Qwen/Qwen3.6-35B-A3B", "prompt_ids_dir": "docs/plans/qwen3.6-golden-prompt-ids", "case_index": "all", "case_count": 10, "pass": True, "cache_pass": True, "require_hybrid_cache": True, "modes": ["full", "chunked", "decode"], "checks": ["hidden", "last_logits", "routes"], "cases": [{"case_index": 0, "pass": True}] * 10}), encoding="utf-8")
        row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source)
        assert row["compression_gate"]["status"] == "OFFICIAL_CACHE_PARITY_FAILED"
        Path(parity_path).write_text(json.dumps({"kind": "qwen_cache_parity", "model": "Qwen/Qwen3.6-35B-A3B", "prompt_ids_dir": "docs/plans/qwen3.6-golden-prompt-ids", "case_index": "all", "case_count": 10, "pass": True, "cache_pass": True, "require_hybrid_cache": True, "modes": ["full", "chunked", "decode"], "checks": ["hidden", "last_logits", "routes"], "cases": [{"case_index": i, "pass": True} for i in range(10)]}), encoding="utf-8")
        row = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source)
        assert row["compression_gate"]["compression_allowed"] is True, row["compression_gate"]
        stale_fidelity = json.loads(json.dumps(fidelity))
        stale_fidelity["cases"][0].pop("exact_topk_invariant")
        stale = summarize(stale_fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source)
        assert stale["compression_gate"]["status"] == "SOURCE_OK_SPARSE_FAIL"
        assert stale["sparse_fidelity_exact_topk_ok"] is False
        assert stale["compression_gate"]["sparse_fidelity_exact_topk_ok"] is False
        fidelity["cases"][0]["pass"] = False
        failed_sparse = summarize(fidelity, policy, 50, cache_plan, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source)
        assert failed_sparse["compression_gate"]["status"] == "SOURCE_OK_SPARSE_FAIL"
        fidelity["cases"][0]["pass"] = True
        fidelity["cases"][0]["source"]["target_rank"] = 1
        trusted = summarize(fidelity, policy, 50, cache_plan, local_source_untrusted=True, golden_dir=missing_golden, source_vs_golden=compare_path, official_cache_parity=parity_path, golden_sanity=sanity_path, local_dir=local_source)
        assert trusted["source_status"] == "SOURCE_OK_TRUSTED"
        fidelity["cases"][0]["source"]["target_rank"] = 100
    assert row["source_status"] == "BROKEN_SOURCE"
    assert row["sparse_status"] == "SPARSE_OK_BUT_SOURCE_BAD"
    assert row["exact_sparse_runtime_plan"]["missing_slots"] == 4
    assert summarize(fidelity, None, 50)["cases"][0]["source_target_rank"] == 100
    fidelity["cases"][0]["source"]["target_rank"] = 1
    untrusted = summarize(fidelity, None, 50, local_source_untrusted=True)
    assert untrusted["source_status"] == "LOCAL_SOURCE_OK_UNTRUSTED"
    assert untrusted["sparse_status"] == "SPARSE_OK_AGAINST_LOCAL_SOURCE"
    assert untrusted["compression_gate"]["source_status"] == "LOCAL_SOURCE_OK_UNTRUSTED"
    assert untrusted["compression_gate"]["sparse_status"] == "SPARSE_OK_AGAINST_LOCAL_SOURCE"
    assert untrusted["compression_gate"]["sparse_fidelity_exact_topk_ok"] is True
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "status.json"
        out.write_text(json.dumps(row), encoding="utf-8")
        assert load_json(str(out))["kind"] == "qwen_current_source_status"
    print("self-test passed")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--fidelity", default=DEFAULT_FIDELITY)
    p.add_argument("--policy", default="")
    p.add_argument("--cache-plan", default="")
    p.add_argument("--max-good-rank", type=int, default=50)
    p.add_argument("--out", default="")
    p.add_argument("--local-source-untrusted", action="store_true", default=True)
    p.add_argument("--golden-dir", default="golden/qwen3.6-official")
    p.add_argument("--local-dir", default=DEFAULT_LOCAL_DIR)
    p.add_argument("--source-vs-golden", default="docs/plans/qwen3.6-source-vs-golden.json")
    p.add_argument("--official-cache-parity", default="docs/plans/qwen3.6-official-cache-parity.json")
    p.add_argument("--golden-sanity", default="docs/plans/qwen3.6-golden-sanity.json")
    p.add_argument("--mlx-runtime-smoke", default="")
    p.add_argument("--prompted-q4-smoke", default="")
    p.add_argument("--cached-decode-compare", default="")
    p.add_argument("--arithmetic-source-quality", default=DEFAULT_ARITHMETIC_SOURCE_QUALITY)
    p.add_argument("--ablation-gate", default="")
    p.add_argument("--candidate-card", action="append", default=[])
    p.add_argument("--candidate-action-gate", default=DEFAULT_CANDIDATE_ACTION_GATE)
    p.add_argument("--block-sparse-probe-plan", default=DEFAULT_BLOCK_SPARSE_PROBE_PLAN)
    p.add_argument("--block-sparse-dryrun-estimate", default=DEFAULT_BLOCK_SPARSE_DRYRUN_ESTIMATE)
    p.add_argument("--q4-native-stage-probe", default=DEFAULT_Q4_NATIVE_STAGE_PROBE)
    p.add_argument("--circuit-ledger", default=DEFAULT_CIRCUIT_LEDGER)
    p.add_argument("--prompt-behavior-readout", default=DEFAULT_PROMPT_BEHAVIOR)
    p.add_argument("--extension-profile-gate", default=DEFAULT_EXTENSION_PROFILE_GATE)
    p.add_argument("--benchmark-prompts", default=DEFAULT_BENCHMARK_PROMPTS)
    p.add_argument("--benchmark-auto-gate-summary", default=DEFAULT_BENCHMARK_SUMMARY)
    p.add_argument("--route-overlap", default=DEFAULT_ROUTE_OVERLAP)
    p.add_argument("--exact-runtime-invariant-smoke", default=DEFAULT_EXACT_RUNTIME_INVARIANT)
    p.add_argument("--native-moe-layer-gate", default=DEFAULT_NATIVE_MOE_LAYER_GATE)
    p.add_argument("--standard-runtime-matrix-coverage", default=DEFAULT_STANDARD_RUNTIME_MATRIX_COVERAGE)
    p.add_argument("--standard-runtime-cache-policy-selector", default=DEFAULT_STANDARD_RUNTIME_CACHE_POLICY_SELECTOR)
    p.add_argument("--matrix-auto-cache-policy-runtime-smoke", default=DEFAULT_MATRIX_AUTO_CACHE_POLICY_RUNTIME_SMOKE)
    p.add_argument("--matrix-extension-policy-consistency", default=DEFAULT_MATRIX_EXTENSION_POLICY_CONSISTENCY)
    p.add_argument("--combined-auto-cache-extension-runtime-smoke", default=DEFAULT_COMBINED_AUTO_CACHE_EXTENSION_RUNTIME_SMOKE)
    p.add_argument("--lowbit-linear-cache-summary", default=DEFAULT_LOWBIT_LINEAR_CACHE_SUMMARY)
    p.add_argument("--stale-ablation-audit", default=DEFAULT_STALE_ABLATION_AUDIT)
    # ponytail: keep this opt-in; current-plain-status.json is archived inside
    # the handoff tar, while readiness records that tar's hash.
    p.add_argument("--golden-teacher-readiness", default="")
    p.add_argument("--enforce-compression-gate", action="store_true")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    cache_plan = load_json(args.cache_plan) if args.cache_plan else None
    if cache_plan is not None:
        cache_plan["artifact"] = args.cache_plan
    policy = load_json(args.policy) if args.policy else None
    doc = summarize(
        load_json(args.fidelity),
        policy,
        args.max_good_rank,
        cache_plan,
        args.local_source_untrusted,
        args.golden_dir,
        args.source_vs_golden,
        args.official_cache_parity,
        args.golden_sanity,
        args.local_dir,
        args.mlx_runtime_smoke,
        args.prompted_q4_smoke,
        args.cached_decode_compare,
        args.arithmetic_source_quality,
        args.ablation_gate,
        args.candidate_card,
        args.candidate_action_gate,
        args.block_sparse_probe_plan,
        args.block_sparse_dryrun_estimate,
        args.q4_native_stage_probe,
        args.circuit_ledger,
        args.prompt_behavior_readout,
        args.extension_profile_gate,
        args.benchmark_prompts,
        args.benchmark_auto_gate_summary,
        args.route_overlap,
        args.exact_runtime_invariant_smoke,
        args.native_moe_layer_gate,
        args.standard_runtime_matrix_coverage,
        args.standard_runtime_cache_policy_selector,
        args.matrix_auto_cache_policy_runtime_smoke,
        args.matrix_extension_policy_consistency,
        args.combined_auto_cache_extension_runtime_smoke,
        args.lowbit_linear_cache_summary,
        args.stale_ablation_audit,
        args.golden_teacher_readiness,
    )
    text = json.dumps(doc, indent=2, sort_keys=True) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    if args.enforce_compression_gate and not doc["compression_gate"]["compression_allowed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
