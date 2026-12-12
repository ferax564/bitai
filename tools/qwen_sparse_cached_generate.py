#!/usr/bin/env python3
"""Greedy generation through the cached sparse Qwen path."""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import tempfile
import time
from contextlib import contextmanager

import torch
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(__file__))
import qwen_layer3_logits_probe as logits_probe  # noqa: E402
import qwen_cache_policy_select as cache_policy_select  # noqa: E402
import qwen_mixer_cache_parity as mixer  # noqa: E402
import qwen_memory_guard as memguard  # noqa: E402
import qwen_policy_check as policy_check  # noqa: E402
import qwen_schedule_cache_budget as schedule_cache_budget  # noqa: E402
import qwen_sparse_decode_cache_parity as sparse_decode  # noqa: E402
import qwen_sparse_prefix_trace as qwen  # noqa: E402
from qwen_current_status import compression_gate  # noqa: E402


def max_rss_bytes() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


class RuntimeProfiler:
    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.sections: dict[str, float] = {}
        self.counts: dict[str, int] = {}
        self.layer_sections: dict[str, dict[int, float]] = {}
        self.layer_counts: dict[str, dict[int, int]] = {}
        self.sparse_moe_stats: dict[str, float] = {}
        self.sparse_moe_layer_stats: dict[int, dict[str, float]] = {}

    def add(self, name: str, seconds: float) -> None:
        if not self.enabled:
            return
        self.sections[name] = self.sections.get(name, 0.0) + seconds
        self.counts[name] = self.counts.get(name, 0) + 1

    def add_layer(self, name: str, layer: int, seconds: float) -> None:
        if not self.enabled:
            return
        layer_times = self.layer_sections.setdefault(name, {})
        layer_times[layer] = layer_times.get(layer, 0.0) + seconds
        layer_counts = self.layer_counts.setdefault(name, {})
        layer_counts[layer] = layer_counts.get(layer, 0) + 1

    def add_sparse_moe_stats(self, stats: dict) -> None:
        if not self.enabled:
            return
        layer = int(stats.get("layer", -1))
        numeric_keys = (
            "selected_expert_slots",
            "exact_expert_slots_executed",
            "base_packed_expert_slots",
            "packed_expert_slots",
            "extension_expert_slots",
            "source_fallback_expert_slots",
            "missing_expert_slots",
            "skipped_expert_slots",
            "fallback_source_quant_bytes",
            "fallback_cache_bytes",
            "packed_q4_cache_bytes",
            "packed_q4_cache_entries",
            "packed_q4_cache_hits",
            "packed_q4_cache_misses",
            "extension_pack_handle_opens",
            "norm_router_topk_s",
            "routed_loop_s",
            "shared_expert_s",
            "shared_gate_s",
        )
        for key in numeric_keys:
            value = float(stats.get(key, 0) or 0)
            self.sparse_moe_stats[key] = self.sparse_moe_stats.get(key, 0.0) + value
            if layer >= 0:
                layer_row = self.sparse_moe_layer_stats.setdefault(layer, {})
                layer_row[key] = layer_row.get(key, 0.0) + value

    @contextmanager
    def section(self, name: str):
        if not self.enabled:
            yield
            return
        start = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, time.perf_counter() - start)

    def doc(self) -> dict:
        if not self.enabled:
            return {"enabled": False}
        layer_sections = {
            name: [
                {"layer": int(layer), "seconds": seconds, "count": self.layer_counts.get(name, {}).get(layer, 0)}
                for layer, seconds in sorted(rows.items())
            ]
            for name, rows in sorted(self.layer_sections.items())
        }
        return {
            "enabled": True,
            "sections_s": dict(sorted(self.sections.items())),
            "counts": dict(sorted(self.counts.items())),
            "layer_sections_s": layer_sections,
            "sparse_moe_stats": dict(sorted(self.sparse_moe_stats.items())),
            "sparse_moe_layer_stats": [
                {"layer": layer, **dict(sorted(values.items()))}
                for layer, values in sorted(self.sparse_moe_layer_stats.items())
            ],
            "note": "Sections can be nested; do not sum them as exclusive time.",
        }


def timed_layer(profile: RuntimeProfiler, name: str, layer: int, fn):
    if not profile.enabled:
        return fn()
    start = time.perf_counter()
    try:
        return fn()
    finally:
        elapsed = time.perf_counter() - start
        profile.add(name, elapsed)
        profile.add_layer(name, layer, elapsed)


def step_token(local_dir: str, index: dict, cfg: dict, pack: str, manifest: dict, token_id: int, position: int, states: list, layers: int, topk: int, load_missing: bool, direct_q4: bool, cache_packed_q4: bool, profile: RuntimeProfiler | None = None, drop_layer_experts: set[tuple[int, int]] | None = None, extension_pack: str = "", extension_manifest: dict | None = None):
    profile = profile or RuntimeProfiler(False)
    with profile.section("step_token_total"):
        with profile.section("embed"):
            x = qwen.embed(local_dir, index, cfg, [token_id])
        layer_routes = []
        for layer in range(layers):
            typ = cfg["text_config"]["layer_types"][layer]
            if typ == "linear_attention":
                x, states[layer] = timed_layer(
                    profile,
                    "mixer.linear_attention",
                    layer,
                    lambda layer=layer, x=x: mixer.linear_step(local_dir, index, cfg, layer, x, states[layer]),
                )
            elif typ == "full_attention":
                x, states[layer] = timed_layer(
                    profile,
                    "mixer.full_attention",
                    layer,
                    lambda layer=layer, x=x: mixer.attention_step(local_dir, index, cfg, layer, x, position, states[layer]),
                )
            else:
                raise ValueError(f"unsupported layer type {typ}")
            x, routes, stats = timed_layer(
                profile,
                "sparse_moe",
                layer,
                lambda layer=layer, x=x: sparse_decode.sparse_moe(
                    local_dir,
                    index,
                    cfg,
                    pack,
                    manifest,
                    layer,
                    x,
                    topk,
                    load_missing,
                    direct_q4,
                    cache_packed_q4,
                    drop_last_token_experts={expert for drop_layer, expert in (drop_layer_experts or set()) if drop_layer == layer},
                    extension_pack_dir=extension_pack,
                    extension_manifest=extension_manifest,
                ),
            )
            stats["layer"] = layer
            stats["selected_expert_slots"] = sum(len(row.get("top_experts", [])) for row in routes)
            stats["packed_expert_slots"] = sum(len(row.get("kept_experts", [])) for row in routes)
            stats["extension_expert_slots"] = sum(len(row.get("extension_experts", [])) for row in routes)
            stats["base_packed_expert_slots"] = stats["packed_expert_slots"] - stats["extension_expert_slots"]
            stats["source_fallback_expert_slots"] = sum(len(row.get("fallback_experts", [])) for row in routes)
            stats["missing_expert_slots"] = sum(len(row.get("missing_experts", [])) for row in routes)
            stats["skipped_expert_slots"] = sum(len(row.get("skipped_routed_experts", [])) for row in routes)
            stats["exact_expert_slots_executed"] = stats["packed_expert_slots"] + stats["source_fallback_expert_slots"]
            profile.add_sparse_moe_stats(stats)
            layer_routes.append(routes[0])
        return x[0], states, layer_routes


def route_timeline_row(phase: str, step: int, token_id: int, text: str, position: int, routes: list[dict]) -> dict:
    return {
        "phase": phase,
        "step": step,
        "token_id": int(token_id),
        "text": text,
        "position": int(position),
        "routes": [
            {"layer": layer, "top_experts": route.get("top_experts", []), "weights": route.get("weights", [])}
            for layer, route in enumerate(routes)
        ],
    }


def final_logits(local_dir: str, index: dict, cfg: dict, tokenizer: Tokenizer, hidden: torch.Tensor, topk: int, chunk_rows: int, native_lowbit_head: bool = False) -> list[dict]:
    hidden = qwen.rms_norm(hidden, qwen.tensor(local_dir, index, "language_model.model.norm.weight"), cfg["text_config"]["rms_norm_eps"])
    rows = logits_probe.lm_head_topk(local_dir, index, cfg, hidden, topk, chunk_rows, native_lowbit=native_lowbit_head)
    logits_probe.decode_rows(tokenizer, rows)
    return rows


def cache_delta(before: dict, after: dict) -> dict:
    keys = ("hits", "misses", "evictions", "skipped_insertions", "resident_bytes", "entries", "pinned_entries", "pinned_bytes", "loaded_bytes", "loaded_entries")
    return {key: after.get(key, 0) - before.get(key, 0) for key in keys}


def load_benchmark_cases(path: str) -> list[dict]:
    cases = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            row = json.loads(line)
            prompt = row.get("prompt")
            if not isinstance(prompt, str) or not prompt:
                raise ValueError(f"{path}:{line_no}: benchmark row needs a non-empty prompt")
            cases.append({
                "name": row.get("name") or f"case_{len(cases) + 1}",
                "prompt": prompt,
                "generate": int(row.get("generate", 0)) if row.get("generate") is not None else None,
                "description": row.get("description", ""),
            })
    if not cases:
        raise ValueError(f"{path}: no benchmark cases")
    return cases


def last_generated_route_summary(generated: list[dict], topn: int = 10) -> dict:
    if not generated:
        return {"enabled": False}
    routes = generated[-1].get("last_token_routes", [])
    mass: dict[tuple[int, int], float] = {}
    selected_slots = 0
    for route in routes:
        layer = int(route.get("layer", -1))
        for expert, weight in zip(route.get("top_experts", []), route.get("weights", [])):
            key = (layer, int(expert))
            mass[key] = mass.get(key, 0.0) + float(weight)
            selected_slots += 1
    unique_experts = {expert for _layer, expert in mass}
    weighted_slots = [
        {"layer": layer, "expert": expert, "slot": f"{layer}:{expert}", "weight": weight}
        for (layer, expert), weight in sorted(mass.items())
    ]
    return {
        "enabled": True,
        "route_rows": len(routes),
        "selected_slots": selected_slots,
        "unique_layer_expert_slots": len(mass),
        "unique_experts": len(unique_experts),
        "layer_expert_slots": [f"{layer}:{expert}" for layer, expert in sorted(mass)],
        "layer_expert_weights": weighted_slots,
        "top_slots_by_weight": [
            {"layer": layer, "expert": expert, "weight": weight}
            for (layer, expert), weight in sorted(mass.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))[:topn]
        ],
    }


def exact_top8_invariant(doc: dict) -> dict:
    timing = doc.get("timing_profile", {})
    stats = timing.get("sparse_moe_stats", {}) if isinstance(timing, dict) else {}
    measured = bool(timing.get("enabled")) and bool(stats)
    selected = int(stats.get("selected_expert_slots", 0) or 0)
    exact = int(stats.get("exact_expert_slots_executed", 0) or 0)
    missing = int(stats.get("missing_expert_slots", 0) or 0)
    skipped = int(stats.get("skipped_expert_slots", 0) or 0)
    ablation = bool(
        doc.get("ablation_policy_check", {}).get("enabled")
        or doc.get("prefill_ablation", {}).get("enabled")
        or doc.get("feedback_ablation", {}).get("enabled")
    )
    compression_candidate = bool(doc.get("compression_candidate")) or not bool(doc.get("load_missing_experts"))
    exact_runtime_mode = bool(doc.get("load_missing_experts")) and not compression_candidate and not ablation
    passed = bool(measured and exact_runtime_mode and selected == exact and missing == 0 and skipped == 0)
    if ablation:
        status = "INTERPRETABILITY_ABLATION"
    elif compression_candidate:
        status = "COMPRESSION_CANDIDATE"
    elif not measured:
        status = "NOT_MEASURED"
    elif passed:
        status = "PASSED"
    else:
        status = "FAILED"
    return {
        "kind": "qwen_exact_mode_no_dropped_top8_invariant",
        "status": status,
        "measured": measured,
        "exact_runtime_mode": exact_runtime_mode,
        "passed": passed,
        "selected_expert_slots": selected,
        "exact_expert_slots_executed": exact,
        "missing_expert_slots": missing,
        "skipped_expert_slots": skipped,
        "rule": "In exact runtime mode, every selected routed top-k expert must execute exactly via base pack, extension pack, or source fallback.",
    }


def summarize_case(doc: dict) -> dict:
    generated = doc.get("generated", [])
    q4 = doc.get("q4_cache", {})
    packed = doc.get("packed_q4_cache", {})
    lowbit = q4.get("lowbit_linear_cache", {}) if isinstance(q4, dict) else {}
    if not isinstance(packed, dict):
        packed = {}
    if not isinstance(lowbit, dict):
        lowbit = {}
    return {
        "prompt": doc.get("prompt"),
        "text": doc.get("text"),
        "generated_count": len(generated),
        "generated_token_ids": [int(row.get("token_id", -1)) for row in generated],
        "generated_suffix": doc.get("text", "")[len(doc.get("prompt", "")):],
        "wall_s": doc.get("wall_s"),
        "tokens_per_s": (len(generated) / doc["wall_s"]) if doc.get("wall_s") else None,
        "max_rss_bytes": doc.get("max_rss_bytes"),
        "max_rss_within_limit": doc.get("max_rss_within_limit"),
        "cache_policy_selection": doc.get("cache_policy_selection"),
        "extension_pack": doc.get("extension_pack", ""),
        "extension_profile_gate_selection": doc.get("extension_profile_gate_selection"),
        "compression_candidate": doc.get("compression_candidate"),
        "q4_cache": {key: q4.get(key) for key in ("hits", "misses", "evictions", "loaded_entries", "loaded_bytes", "resident_bytes", "entries")},
        "lowbit_linear_cache": {key: lowbit.get(key) for key in ("hits", "misses", "evictions", "loaded_entries", "loaded_bytes", "resident_bytes", "entries")},
        "packed_q4_cache": {key: packed.get(key) for key in ("hits", "misses", "evictions", "loaded_entries", "loaded_bytes", "resident_bytes", "entries")},
        "last_token_route_summary": last_generated_route_summary(generated),
        "exact_top8_invariant": doc.get("exact_top8_invariant"),
        "timing_profile": doc.get("timing_profile"),
        "native_breakdown": doc.get("native_breakdown"),
    }


def native_breakdown(doc: dict) -> dict:
    timing = doc.get("timing_profile", {})
    q4 = doc.get("q4_cache", {})
    native = q4.get("native_q4", {}) if isinstance(q4, dict) else {}
    io = q4.get("io", {}) if isinstance(q4, dict) else {}
    packed_cache = q4.get("packed_cache", {}) if isinstance(q4, dict) else {}
    packed_layer_cache = q4.get("packed_layer_cache", {}) if isinstance(q4, dict) else {}
    sections = timing.get("sections_s", {}) if isinstance(timing, dict) else {}
    stats = timing.get("sparse_moe_stats", {}) if isinstance(timing, dict) else {}
    source_load_s = q4.get("load_s") if isinstance(q4, dict) else None
    packed_cache_load_s = packed_cache.get("load_s") if isinstance(packed_cache, dict) else None
    packed_layer_load_s = packed_layer_cache.get("load_s") if isinstance(packed_layer_cache, dict) else None
    packed_payload_load_s = io.get("packed_payload_load_s") if isinstance(io, dict) else None
    q4_load_s = sum(float(x or 0.0) for x in (source_load_s, packed_cache_load_s, packed_layer_load_s, packed_payload_load_s))
    native_expert_s = float(native.get("native_expert_s") or 0.0) if isinstance(native, dict) else 0.0
    native_kernel_s = float(native.get("native_kernel_s") or 0.0) if isinstance(native, dict) else 0.0
    native_moe_layer_prepare_s = float(native.get("native_moe_layer_prepare_s") or 0.0) if isinstance(native, dict) else 0.0
    native_python_dispatch_s = max(0.0, native_expert_s - native_kernel_s)
    native_expert_calls = int(native.get("fused_expert_calls", 0) or 0) if isinstance(native, dict) else 0
    sparse_moe_calls = int(timing.get("counts", {}).get("sparse_moe", 0)) if isinstance(timing, dict) else 0
    native_moe_layer_calls = int(native.get("moe_layer_calls", 0) or 0) if isinstance(native, dict) else 0
    native_parallel_moe_calls = int(native.get("parallel_moe_calls", 0) or 0) if isinstance(native, dict) else 0
    native_parallel_expert_slots = int(native.get("parallel_expert_slots", 0) or 0) if isinstance(native, dict) else 0
    native_parallel_s = float(native.get("parallel_native_s", 0.0) or 0.0) if isinstance(native, dict) else 0.0
    native_parallel_kernel_s = float(native.get("parallel_kernel_s", 0.0) or 0.0) if isinstance(native, dict) else 0.0
    native_sequential_calls = int(native.get("sequential_native_calls", 0) or 0) if isinstance(native, dict) else 0
    native_sequential_s = float(native.get("sequential_native_s", 0.0) or 0.0) if isinstance(native, dict) else 0.0
    native_sequential_kernel_s = float(native.get("sequential_kernel_s", 0.0) or 0.0) if isinstance(native, dict) else 0.0
    native_moe_layer_expert_slots = int(native.get("moe_layer_expert_slots", 0) or 0) if isinstance(native, dict) else 0
    native_timed_calls = native_parallel_moe_calls + native_moe_layer_calls + native_sequential_calls
    native_timed_kinds = sum(int(count > 0) for count in (native_parallel_moe_calls, native_moe_layer_calls, native_sequential_calls))
    native_timed_call_kind = "mixed" if native_timed_kinds > 1 else ("parallel_moe_group" if native_parallel_moe_calls else ("native_moe_layer" if native_moe_layer_calls else "expert"))
    native_call_avg_s = (native_expert_s / native_expert_calls) if native_expert_calls else None
    native_kernel_avg_s = (native_kernel_s / native_expert_calls) if native_expert_calls else None
    native_dispatch_avg_s = (native_python_dispatch_s / native_expert_calls) if native_expert_calls else None
    source_loaded_bytes = int(q4.get("loaded_bytes", 0) or 0) if isinstance(q4, dict) else 0
    packed_loaded_bytes = int(packed_cache.get("loaded_bytes", 0) or 0) if isinstance(packed_cache, dict) else 0
    packed_loaded_bytes += int(packed_layer_cache.get("loaded_bytes", 0) or 0) if isinstance(packed_layer_cache, dict) else 0
    source_loaded_entries = int(q4.get("loaded_entries", 0) or 0) if isinstance(q4, dict) else 0
    packed_loaded_entries = int(packed_cache.get("loaded_entries", 0) or 0) if isinstance(packed_cache, dict) else 0
    packed_loaded_entries += int(packed_layer_cache.get("loaded_entries", 0) or 0) if isinstance(packed_layer_cache, dict) else 0
    packed_payload_loads = int(io.get("packed_payload_loads", 0) or 0) if isinstance(io, dict) else 0
    return {
        "enabled": bool(timing.get("enabled")) if isinstance(timing, dict) else False,
        "sparse_moe_calls": sparse_moe_calls,
        "native_moe_layer_calls": native_moe_layer_calls or sparse_moe_calls,
        "native_moe_layer_calls_actual": native_moe_layer_calls,
        "native_parallel_moe_calls": native_parallel_moe_calls,
        "native_parallel_expert_slots": native_parallel_expert_slots,
        "native_parallel_moe_avg_s": (native_parallel_s / native_parallel_moe_calls) if native_parallel_moe_calls else None,
        "native_parallel_kernel_avg_s": (native_parallel_kernel_s / native_parallel_moe_calls) if native_parallel_moe_calls else None,
        "native_sequential_expert_calls": native_sequential_calls,
        "native_sequential_expert_avg_s": (native_sequential_s / native_sequential_calls) if native_sequential_calls else None,
        "native_sequential_kernel_avg_s": (native_sequential_kernel_s / native_sequential_calls) if native_sequential_calls else None,
        "native_moe_layer_expert_slots": native_moe_layer_expert_slots,
        "native_moe_layer_fallback_calls": int(native.get("moe_layer_fallback_calls", 0) or 0) if isinstance(native, dict) else 0,
        "native_moe_layer_s": native.get("native_moe_layer_s") if isinstance(native, dict) else None,
        "native_moe_layer_prepare_s": native_moe_layer_prepare_s,
        "native_moe_layer_non_kernel_s_estimate": max(0.0, float(native.get("native_moe_layer_s") or 0.0) - native_kernel_s),
        "sparse_moe_s": sections.get("sparse_moe"),
        "step_token_total_s": sections.get("step_token_total"),
        "mixer_linear_attention_s": sections.get("mixer.linear_attention"),
        "mixer_full_attention_s": sections.get("mixer.full_attention"),
        "decode_logits_s": sections.get("decode.logits"),
        "norm_router_topk_s": stats.get("norm_router_topk_s"),
        "routed_loop_s": stats.get("routed_loop_s"),
        "shared_expert_s": stats.get("shared_expert_s"),
        "shared_gate_s": stats.get("shared_gate_s"),
        "q4_source_cache_get_s": q4.get("get_s") if isinstance(q4, dict) else None,
        "q4_source_cache_load_s": q4.get("load_s") if isinstance(q4, dict) else None,
        "q4_source_cache_hit_s": q4.get("hit_s") if isinstance(q4, dict) else None,
        "q4_source_cache_miss_s": q4.get("miss_s") if isinstance(q4, dict) else None,
        "q4_packed_cache_get_s": packed_cache.get("get_s") if isinstance(packed_cache, dict) else None,
        "q4_packed_cache_load_s": packed_cache.get("load_s") if isinstance(packed_cache, dict) else None,
        "q4_packed_layer_cache_get_s": packed_layer_cache.get("get_s") if isinstance(packed_layer_cache, dict) else None,
        "q4_packed_layer_cache_load_s": packed_layer_cache.get("load_s") if isinstance(packed_layer_cache, dict) else None,
        "q4_packed_payload_load_s": io.get("packed_payload_load_s") if isinstance(io, dict) else None,
        "q4_packed_payload_loads": packed_payload_loads,
        "q4_load_s": q4_load_s,
        "selected_expert_slots": int(stats.get("selected_expert_slots", 0) or 0),
        "exact_expert_slots_executed": int(stats.get("exact_expert_slots_executed", 0) or 0),
        "base_packed_expert_slots": int(stats.get("base_packed_expert_slots", 0) or 0),
        "packed_expert_slots": int(stats.get("packed_expert_slots", 0) or 0),
        "extension_expert_slots": int(stats.get("extension_expert_slots", 0) or 0),
        "extension_pack_handle_opens": int(stats.get("extension_pack_handle_opens", 0) or 0),
        "source_fallback_expert_slots": int(stats.get("source_fallback_expert_slots", 0) or 0),
        "missing_expert_slots": int(stats.get("missing_expert_slots", 0) or 0),
        "skipped_expert_slots": int(stats.get("skipped_expert_slots", 0) or 0),
        "expert_slots_loaded": source_loaded_entries + packed_loaded_entries + packed_payload_loads,
        "source_expert_slots_loaded": source_loaded_entries,
        "packed_expert_slots_loaded": packed_loaded_entries + packed_payload_loads,
        "bytes_loaded_from_source": source_loaded_bytes,
        "bytes_loaded_from_pack": packed_loaded_bytes,
        "fallback_source_quant_bytes_seen_in_layer_calls": int(stats.get("fallback_source_quant_bytes", 0) or 0),
        "native_expert_calls": native_expert_calls,
        "lowbit_kernel_requested": native.get("lowbit_kernel_requested") if isinstance(native, dict) else None,
        "lowbit_kernel_effective": native.get("lowbit_kernel_effective") if isinstance(native, dict) else None,
        "neon_available": native.get("neon_available") if isinstance(native, dict) else None,
        "lowbit_matvec_scope": native.get("lowbit_matvec_scope") if isinstance(native, dict) else None,
        "q4_matvec_calls": int(native.get("q4_matvec_calls", 0) or 0) if isinstance(native, dict) else 0,
        "q4_matvec_s": float(native.get("q4_matvec_s", 0.0) or 0.0) if isinstance(native, dict) else 0.0,
        "q8_matvec_calls": int(native.get("q8_matvec_calls", 0) or 0) if isinstance(native, dict) else 0,
        "q8_matvec_s": float(native.get("q8_matvec_s", 0.0) or 0.0) if isinstance(native, dict) else 0.0,
        "lowbit_matvec_s": float(native.get("lowbit_matvec_s", 0.0) or 0.0) if isinstance(native, dict) else 0.0,
        "native_compute_s": native_kernel_s,
        "native_expert_total_s": native_expert_s,
        "native_python_dispatch_s_estimate": native_python_dispatch_s,
        "native_expert_avg_s": native_call_avg_s,
        "native_kernel_avg_s": native_kernel_avg_s,
        "native_python_dispatch_avg_s_estimate": native_dispatch_avg_s,
        "native_timed_call_count": native_timed_calls,
        "native_timed_call_kind": native_timed_call_kind,
        "native_timed_call_avg_s": (native_expert_s / native_timed_calls) if native_timed_calls else None,
        "native_timed_kernel_avg_s": (native_kernel_s / native_timed_calls) if native_timed_calls else None,
        "native_q4": native,
        "known_limits": "Phase timings are nested under sparse_moe_s. Legacy per-expert averages amortize aggregate wall time across selected slots; use the separate parallel/sequential averages for latency. A native_timed_call_kind of mixed is intentionally heterogeneous. native_moe_layer_prepare_s is measured before the fused C call and is part of native_python_dispatch_s_estimate. Packed payload loads from direct pack slices report calls/time but not byte volume unless a packed cache is enabled.",
    }


def source_slot(slot: dict) -> tuple[int, int] | None:
    key = slot.get("source_cache_key")
    if key:
        if len(key) != 3 or key[0] != "source":
            return None
        return int(key[1]), int(key[2])
    if "layer" in slot and "expert" in slot:
        return int(slot["layer"]), int(slot["expert"])
    return None


def packed_slot(slot: dict) -> tuple[int, int] | None:
    key = slot.get("packed_cache_key")
    if not key or len(key) != 3 or key[0] != "packed":
        return None
    return int(key[1]), int(key[2])


def anchor_slot(row: dict) -> tuple[int, int] | None:
    if "layer" not in row or "expert" not in row:
        return None
    return int(row["layer"]), int(row["expert"])


def select_extension_profile_gate(gate: dict, prompt: str) -> dict:
    if gate.get("compression_approved") is not False:
        raise ValueError("extension profile gate must be exact-cache only")
    for row in gate.get("rows", []):
        if row.get("prompt") != prompt:
            continue
        enabled = row.get("decision") == "enable_extension_pack"
        return {
            "kind": "qwen_extension_profile_gate_selection",
            "known_prompt": True,
            "prompt": prompt,
            "case": row.get("case"),
            "enabled": enabled,
            "extension_pack": gate.get("extension_pack") if enabled else "",
            "reason": row.get("reason"),
            "extension_hit_rate_of_baseline_fallback": row.get("extension_hit_rate_of_baseline_fallback"),
            "threshold_extension_hit_rate_of_baseline_fallback": row.get("threshold_extension_hit_rate_of_baseline_fallback"),
        }
    return {
        "kind": "qwen_extension_profile_gate_selection",
        "known_prompt": False,
        "prompt": prompt,
        "case": None,
        "enabled": False,
        "extension_pack": "",
        "reason": gate.get("default_for_unknown_prompt", "disable_extension_pack"),
    }


class CachePriorityPlan:
    def __init__(self, path: str = "", budget_mib: int = 0):
        self.path = path
        self.budget_mib = int(budget_mib)
        self.source_slots: set[tuple[int, int]] = set()
        self.packed_slots: set[tuple[int, int]] = set()
        self.protected_slots: set[tuple[int, int]] = set()
        self.stats = {
            "enabled": bool(path and budget_mib > 0),
            "path": path,
            "budget_mib": self.budget_mib,
            "available_rows": 0,
            "selected_slots": 0,
            "selected_source_slots": 0,
            "selected_packed_slots": 0,
            "load_requests": 0,
            "load_inserted": 0,
            "load_hits": 0,
            "load_skipped": 0,
            "load_disabled": 0,
            "warning": "Exact cache-priority preload only; selected experts remain exact when routed and this is not compression approval.",
        }
        if not self.stats["enabled"]:
            return
        doc = qwen.load_json(path)
        if doc.get("compression_gate", {}).get("compression_allowed"):
            raise ValueError("cache priority plan must not be a compression-approved plan")
        rows = doc.get("rows", [])
        if any(row.get("compression_approved") for row in rows):
            raise ValueError("cache priority plan contains compression-approved rows")
        q4_bytes = int(doc.get("budget_estimate", {}).get("exact_q4_bytes_per_expert_slot") or 1_769_472)
        budget_slots = (self.budget_mib * 1024 * 1024) // max(q4_bytes, 1)
        selected = rows[:budget_slots]
        self.stats["available_rows"] = len(rows)
        for row in selected:
            slot = anchor_slot(row)
            if slot is None:
                continue
            if "packed" in row.get("cache_priority_tier", ""):
                self.packed_slots.add(slot)
            else:
                self.source_slots.add(slot)
            self.protected_slots.add(slot)
        self.stats["selected_slots"] = len(self.protected_slots)
        self.stats["selected_source_slots"] = len(self.source_slots)
        self.stats["selected_packed_slots"] = len(self.packed_slots)

    def load(self, local_dir: str, model_index: dict, cfg: dict, pack: str, manifest: dict) -> None:
        if not self.stats["enabled"]:
            return
        source = qwen.load_q4_source_slots(local_dir, model_index, cfg, sorted(self.source_slots), pin=True)
        packed = qwen.load_q4_packed_slots(pack, manifest, sorted(self.packed_slots), pin=True)
        self.stats["source_load"] = source
        self.stats["packed_load"] = packed
        self.stats["load_requests"] = source["requests"] + packed["requests"]
        for status, stat_key in (
            ("inserted", "load_inserted"),
            ("hit", "load_hits"),
            ("skipped", "load_skipped"),
            ("disabled", "load_disabled"),
        ):
            self.stats[stat_key] = source[status] + packed[status]

    def doc(self) -> dict:
        return dict(self.stats)


class SharedCorePlan:
    def __init__(self, path: str = "", budget_mib: int = 0):
        self.path = path
        self.budget_mib = int(budget_mib)
        self.source_slots: set[tuple[int, int]] = set()
        self.packed_slots: set[tuple[int, int]] = set()
        self.protected_slots: set[tuple[int, int]] = set()
        self.stats = {
            "enabled": bool(path and budget_mib > 0),
            "path": path,
            "budget_mib": self.budget_mib,
            "available_anchor_slots": 0,
            "selected_slots": 0,
            "selected_source_slots": 0,
            "selected_packed_slots": 0,
            "load_requests": 0,
            "load_inserted": 0,
            "load_hits": 0,
            "load_skipped": 0,
            "load_disabled": 0,
            "warning": "Protected shared-core preloads use the existing source/packed q4 caches; this is not a separate cache tier.",
        }
        if not self.stats["enabled"]:
            return
        doc = qwen.load_json(path)
        q4_bytes = int(doc.get("q4_bytes_per_expert_slot") or 1_769_472)
        budget_slots = (self.budget_mib * 1024 * 1024) // max(q4_bytes, 1)
        anchors = doc.get("top_shared_anchors", [])
        selected = anchors[:budget_slots]
        self.stats["available_anchor_slots"] = len(anchors)
        for row in selected:
            slot = anchor_slot(row)
            if slot is None:
                continue
            if row.get("kind") == "source":
                self.source_slots.add(slot)
            else:
                self.packed_slots.add(slot)
            self.protected_slots.add(slot)
        self.stats["selected_slots"] = len(self.protected_slots)
        self.stats["selected_source_slots"] = len(self.source_slots)
        self.stats["selected_packed_slots"] = len(self.packed_slots)

    def load(self, local_dir: str, model_index: dict, cfg: dict, pack: str, manifest: dict) -> None:
        if not self.stats["enabled"]:
            return
        source = qwen.load_q4_source_slots(local_dir, model_index, cfg, sorted(self.source_slots), pin=True)
        packed = qwen.load_q4_packed_slots(pack, manifest, sorted(self.packed_slots), pin=True)
        self.stats["source_load"] = source
        self.stats["packed_load"] = packed
        self.stats["load_requests"] = source["requests"] + packed["requests"]
        for status, stat_key in (
            ("inserted", "load_inserted"),
            ("hit", "load_hits"),
            ("skipped", "load_skipped"),
            ("disabled", "load_disabled"),
        ):
            self.stats[stat_key] = source[status] + packed[status]

    def doc(self) -> dict:
        return dict(self.stats)


class SourceCacheSchedule:
    def __init__(self, path: str = "", trace_name: str = "", pin_loads: bool = False, protected_slots: set[tuple[int, int]] | None = None):
        self.path = path
        self.trace_name = trace_name
        self.pin_loads = pin_loads
        self.protected_slots = protected_slots or set()
        self.rows = {}
        self.stats = {
            "enabled": bool(path),
            "path": path,
            "trace_name": trace_name,
            "pin_loads": bool(pin_loads),
            "protected_slots": len(self.protected_slots),
            "rows": 0,
            "load_requests": 0,
            "load_inserted": 0,
            "load_hits": 0,
            "load_skipped": 0,
            "load_disabled": 0,
            "load_protected_skips": 0,
            "evict_requests": 0,
            "evicted": 0,
            "evict_misses": 0,
            "evict_protected_skips": 0,
        }
        if path:
            doc = qwen.load_json(path)
            trace = self.select_trace(doc, trace_name)
            self.trace_name = trace.get("name", trace_name)
            self.rows = {int(row["index"]): row for row in trace.get("schedule_rows", [])}
            self.stats["trace_name"] = self.trace_name
            self.stats["rows"] = len(self.rows)

    @staticmethod
    def select_trace(doc: dict, trace_name: str) -> dict:
        if "schedule_rows" in doc:
            return doc
        traces = doc.get("traces", [])
        if not traces:
            raise ValueError("source cache schedule has no schedule_rows")
        if not trace_name:
            return traces[0]
        for trace in traces:
            if trace.get("name") == trace_name:
                return trace
        raise ValueError(f"source cache schedule trace not found: {trace_name}")

    def before(self, row_index: int, local_dir: str, model_index: dict, cfg: dict) -> None:
        row = self.rows.get(row_index)
        if not row:
            return
        parsed_slots = [parsed for slot in row.get("load_before_slots", []) if (parsed := source_slot(slot)) is not None]
        slots = [slot for slot in parsed_slots if slot not in self.protected_slots]
        self.stats["load_protected_skips"] += len(parsed_slots) - len(slots)
        stats = qwen.load_q4_source_slots(local_dir, model_index, cfg, slots, pin=self.pin_loads)
        self.stats["load_requests"] += stats["requests"]
        for status, stat_key in (
            ("inserted", "load_inserted"),
            ("hit", "load_hits"),
            ("skipped", "load_skipped"),
            ("disabled", "load_disabled"),
        ):
            self.stats[stat_key] += stats[status]

    def after(self, row_index: int) -> None:
        row = self.rows.get(row_index)
        if not row:
            return
        for slot in row.get("evict_after_slots", []):
            parsed = source_slot(slot)
            if parsed is None:
                continue
            if parsed in self.protected_slots:
                self.stats["evict_protected_skips"] += 1
                continue
            self.stats["evict_requests"] += 1
            if qwen.evict_q4_source_slot(*parsed):
                self.stats["evicted"] += 1
            else:
                self.stats["evict_misses"] += 1

    def doc(self) -> dict:
        return dict(self.stats)


class PackedCacheSchedule:
    def __init__(self, path: str = "", trace_name: str = "", pin_loads: bool = False, protected_slots: set[tuple[int, int]] | None = None):
        self.path = path
        self.trace_name = trace_name
        self.pin_loads = pin_loads
        self.protected_slots = protected_slots or set()
        self.rows = {}
        self.stats = {
            "enabled": bool(path),
            "path": path,
            "trace_name": trace_name,
            "pin_loads": bool(pin_loads),
            "protected_slots": len(self.protected_slots),
            "rows": 0,
            "load_requests": 0,
            "load_inserted": 0,
            "load_hits": 0,
            "load_skipped": 0,
            "load_disabled": 0,
            "load_protected_skips": 0,
            "evict_requests": 0,
            "evicted": 0,
            "evict_misses": 0,
            "evict_protected_skips": 0,
        }
        if path:
            doc = qwen.load_json(path)
            trace = SourceCacheSchedule.select_trace(doc, trace_name)
            self.trace_name = trace.get("name", trace_name)
            self.rows = {int(row["index"]): row for row in trace.get("schedule_rows", [])}
            self.stats["trace_name"] = self.trace_name
            self.stats["rows"] = len(self.rows)

    def before(self, row_index: int, pack: str, manifest: dict) -> None:
        row = self.rows.get(row_index)
        if not row:
            return
        parsed_slots = [parsed for slot in row.get("packed_load_before_slots", []) if (parsed := packed_slot(slot)) is not None]
        slots = [slot for slot in parsed_slots if slot not in self.protected_slots]
        self.stats["load_protected_skips"] += len(parsed_slots) - len(slots)
        stats = qwen.load_q4_packed_slots(pack, manifest, slots, pin=self.pin_loads)
        self.stats["load_requests"] += stats["requests"]
        for status, stat_key in (
            ("inserted", "load_inserted"),
            ("hit", "load_hits"),
            ("skipped", "load_skipped"),
            ("disabled", "load_disabled"),
        ):
            self.stats[stat_key] += stats[status]

    def after(self, row_index: int, pack: str) -> None:
        row = self.rows.get(row_index)
        if not row:
            return
        for slot in row.get("packed_evict_after_slots", []):
            parsed = packed_slot(slot)
            if parsed is None:
                continue
            if parsed in self.protected_slots:
                self.stats["evict_protected_skips"] += 1
                continue
            self.stats["evict_requests"] += 1
            if qwen.evict_q4_packed_slot(pack, *parsed):
                self.stats["evicted"] += 1
            else:
                self.stats["evict_misses"] += 1

    def doc(self) -> dict:
        return dict(self.stats)


def layer_expert_ablations(routes: list[dict], drops: set[tuple[int, int]]) -> list[dict]:
    out = []
    for layer, expert in sorted(drops):
        route = routes[layer]
        out.append({
            "layer": layer,
            "expert": expert,
            "skipped": expert in route.get("skipped_routed_experts", []),
            "skipped_weight_mass": route.get("skipped_weight_mass", 0.0),
            "top_experts": route.get("top_experts", []),
            "weights": route.get("weights", []),
        })
    return out


def ablation_policy_check(prefill: set[tuple[int, int]] | None, feedback: set[tuple[int, int]] | None) -> dict:
    candidates = sorted({*(prefill or set()), *(feedback or set())})
    if not candidates:
        return {"enabled": False}
    ledger_path = "docs/plans/qwen3.6-current-expert-policy-ledger.json"
    try:
        ledger = qwen.load_json(ledger_path)
    except Exception as exc:
        return {
            "enabled": False,
            "status": "LEDGER_UNAVAILABLE",
            "ledger": ledger_path,
            "error": type(exc).__name__ + ": " + str(exc),
        }
    slots = [f"{layer}:{expert}" for layer, expert in candidates]
    doc = policy_check.check(ledger, slots)
    doc["enabled"] = True
    doc["ledger"] = ledger_path
    doc["warning"] = "Ablation policy status is not pruning approval; compression still requires the teacher/fidelity gates."
    return doc


def run(local_dir: str, pack: str, prompt: str, steps: int, last_tokens: int, layers: int, router_topk: int, logits_topk: int, chunk_rows: int, rmsnorm_mode: str, load_missing: bool, direct_q4: bool, cache_packed_q4: bool, q4_prefetch_profile: str = "", q4_prefetch_topn: int = 0, q4_prefetch_budget_mb: int = 0, q4_prefetch_pin: bool = False, profile_timing: bool = False, ablate_feedback_experts: set[tuple[int, int]] | None = None, ablate_feedback_steps: set[int] | None = None, record_route_timeline: bool = False, source_cache_schedule_path: str = "", source_cache_schedule_name: str = "", source_cache_schedule_pin: bool = False, packed_cache_schedule_path: str = "", packed_cache_schedule_name: str = "", packed_cache_schedule_pin: bool = False, shared_core_plan_path: str = "", shared_core_budget_mb: int = 0, cache_priority_plan_path: str = "", cache_priority_budget_mb: int = 0, native_lowbit_linear: bool = False, native_lowbit_head: bool = False, ablate_prefill_experts: set[tuple[int, int]] | None = None, ablate_prefill_steps: set[int] | None = None, record_step_logits: bool = False, record_step_hidden: bool = False, extension_pack: str = "") -> dict:
    start = time.perf_counter()
    profile = RuntimeProfiler(profile_timing)
    with profile.section("setup"):
        qwen.patch_rms_norm(rmsnorm_mode)
        qwen.configure_native_lowbit_linear(native_lowbit_linear)
        cfg = qwen.load_json(os.path.join(local_dir, "config.json"))
        index = qwen.load_json(os.path.join(local_dir, "model.safetensors.index.json"))
        manifest = qwen.load_json(os.path.join(pack, "routed-pack-manifest.json"))
        extension_manifest = qwen.load_json(os.path.join(extension_pack, "routed-pack-manifest.json")) if extension_pack else None
        tokenizer = Tokenizer.from_file(os.path.join(local_dir, "tokenizer.json"))
        shared_core = SharedCorePlan(shared_core_plan_path, shared_core_budget_mb)
        shared_core.load(local_dir, index, cfg, pack, manifest)
        cache_priority = CachePriorityPlan(cache_priority_plan_path, cache_priority_budget_mb)
        cache_priority.load(local_dir, index, cfg, pack, manifest)
        protected_slots = shared_core.protected_slots | cache_priority.protected_slots
        source_cache_schedule = SourceCacheSchedule(source_cache_schedule_path, source_cache_schedule_name, source_cache_schedule_pin, protected_slots)
        packed_cache_schedule = PackedCacheSchedule(packed_cache_schedule_path, packed_cache_schedule_name, packed_cache_schedule_pin, protected_slots)
    with profile.section("tokenize"):
        enc = tokenizer.encode(prompt)
    token_ids = enc.ids[-last_tokens:]
    start_pos = len(enc.ids) - len(token_ids)
    states = [None] * layers
    hidden = None
    routes = []
    route_timeline = []
    prefill_ablations = []
    route_row_index = 0
    with profile.section("prefill"):
        for offset, token_id in enumerate(token_ids):
            prefill_step = offset + 1
            drops = ablate_prefill_experts if ablate_prefill_experts and (ablate_prefill_steps is None or prefill_step in ablate_prefill_steps) else None
            route_row_index += 1
            with profile.section("source_cache_schedule.before"):
                source_cache_schedule.before(route_row_index, local_dir, index, cfg)
            with profile.section("packed_cache_schedule.before"):
                packed_cache_schedule.before(route_row_index, pack, manifest)
            hidden, states, routes = step_token(local_dir, index, cfg, pack, manifest, int(token_id), start_pos + offset, states, layers, router_topk, load_missing, direct_q4, cache_packed_q4, profile, drops, extension_pack, extension_manifest)
            with profile.section("packed_cache_schedule.after"):
                packed_cache_schedule.after(route_row_index, pack)
            with profile.section("source_cache_schedule.after"):
                source_cache_schedule.after(route_row_index)
            if record_route_timeline:
                route_timeline.append(route_timeline_row("prefill", prefill_step, int(token_id), tokenizer.decode([int(token_id)]), start_pos + offset, routes))
            if drops:
                prefill_ablations.append({
                    "step": prefill_step,
                    "token_id": int(token_id),
                    "text": tokenizer.decode([int(token_id)]),
                    "position": start_pos + offset,
                    "ablations": layer_expert_ablations(routes, drops),
                })

    q4_after_prefill = qwen.q4_cache_stats()
    q4_prefetch = {"enabled": False}
    if q4_prefetch_profile:
        with profile.section("q4_prefetch"):
            q4_prefetch = qwen.prefetch_q4_from_profile(local_dir, index, cfg, q4_prefetch_profile, q4_prefetch_topn, q4_prefetch_budget_mb, pin=q4_prefetch_pin)
        q4_prefetch["timing"] = "after_prefill"
    q4_after_prefetch = qwen.q4_cache_stats()

    text = prompt
    generated = []
    for step in range(steps):
        logits_start = time.perf_counter()
        with profile.section("decode.logits"):
            top = final_logits(local_dir, index, cfg, tokenizer, hidden, logits_topk, chunk_rows, native_lowbit_head)
        logits_s = time.perf_counter() - logits_start
        row = dict(top[0])
        row["step"] = step + 1
        row["timing"] = {"logits_s": logits_s}
        if record_step_logits:
            row["top_logits"] = top
        if record_step_hidden:
            row["hidden"] = hidden.tolist()
        row["q4_cache"] = qwen.q4_cache_stats()
        row["last_token_routes"] = [
            {"layer": layer, "top_experts": route.get("top_experts", []), "weights": route.get("weights", [])}
            for layer, route in enumerate(routes)
        ]
        generated.append(row)
        piece = row["text"]
        text += piece
        if row["token"].startswith("<|"):
            break
        feedback_start = time.perf_counter()
        with profile.section("decode.feedback_step"):
            drops = ablate_feedback_experts if ablate_feedback_experts and (ablate_feedback_steps is None or step + 1 in ablate_feedback_steps) else None
            route_row_index += 1
            with profile.section("source_cache_schedule.before"):
                source_cache_schedule.before(route_row_index, local_dir, index, cfg)
            with profile.section("packed_cache_schedule.before"):
                packed_cache_schedule.before(route_row_index, pack, manifest)
            hidden, states, routes = step_token(local_dir, index, cfg, pack, manifest, int(row["token_id"]), start_pos + len(token_ids) + step, states, layers, router_topk, load_missing, direct_q4, cache_packed_q4, profile, drops, extension_pack, extension_manifest)
            with profile.section("packed_cache_schedule.after"):
                packed_cache_schedule.after(route_row_index, pack)
            with profile.section("source_cache_schedule.after"):
                source_cache_schedule.after(route_row_index)
            if record_route_timeline:
                route_timeline.append(route_timeline_row("generated_feedback", step + 1, int(row["token_id"]), row["text"], start_pos + len(token_ids) + step, routes))
            if drops:
                ablations = layer_expert_ablations(routes, drops)
                row["feedback_ablations"] = ablations
                if len(ablations) == 1:
                    row["feedback_ablation"] = ablations[0]
        row["timing"]["feedback_step_s"] = time.perf_counter() - feedback_start

    q4_final = qwen.q4_cache_stats()
    source_cache_schedule_doc = source_cache_schedule.doc()
    packed_cache_schedule_doc = packed_cache_schedule.doc()
    doc = {
        "kind": "qwen_sparse_cached_generate",
        "pack": pack,
        "extension_pack": extension_pack,
        "prompt": prompt,
        "text": text,
        "generated": generated,
        "last_tokens": last_tokens,
        "layers": layers,
        "router_topk": router_topk,
        "logits_topk": logits_topk,
        "rmsnorm_mode": rmsnorm_mode,
        "load_missing_experts": load_missing,
        "direct_q4_experts": direct_q4,
        "cache_packed_q4": cache_packed_q4,
        "q4_prefetch": q4_prefetch,
        "q4_cache": q4_final,
        "source_cache_schedule": source_cache_schedule_doc,
        "packed_cache_schedule": packed_cache_schedule_doc,
        "shared_core": shared_core.doc(),
        "cache_priority": cache_priority.doc(),
        "q4_cache_phases": {
            "after_prefill": q4_after_prefill,
            "after_prefetch": q4_after_prefetch,
            "final": q4_final,
            "prefetch_delta": cache_delta(q4_after_prefill, q4_after_prefetch),
            "generated_feedback_delta": cache_delta(q4_after_prefetch, q4_final),
        },
        "q4_cache_keys": qwen.q4_cache_key_stats(20),
        "route_timeline_enabled": record_route_timeline,
        "route_timeline": route_timeline,
        "step_logits_recorded": bool(record_step_logits),
        "step_hidden_recorded": bool(record_step_hidden),
        "prefill_ablations": prefill_ablations,
        "ablation_policy_check": ablation_policy_check(ablate_prefill_experts, ablate_feedback_experts),
        "max_rss_bytes": max_rss_bytes(),
        "wall_s": time.perf_counter() - start,
        "timing_profile": profile.doc(),
        "prefill_ablation": {
            "enabled": bool(ablate_prefill_experts),
            "layer_expert": list(next(iter(ablate_prefill_experts))) if ablate_prefill_experts and len(ablate_prefill_experts) == 1 else None,
            "layer_experts": [list(x) for x in sorted(ablate_prefill_experts)] if ablate_prefill_experts else [],
            "steps": sorted(ablate_prefill_steps) if ablate_prefill_steps is not None else "all",
            "warning": "Interpretability ablation only; not a compression or runtime mode.",
        },
        "feedback_ablation": {
            "enabled": bool(ablate_feedback_experts),
            "layer_expert": list(next(iter(ablate_feedback_experts))) if ablate_feedback_experts and len(ablate_feedback_experts) == 1 else None,
            "layer_experts": [list(x) for x in sorted(ablate_feedback_experts)] if ablate_feedback_experts else [],
            "steps": sorted(ablate_feedback_steps) if ablate_feedback_steps is not None else "all",
            "warning": "Interpretability ablation only; not a compression or runtime mode.",
        },
        "warning": "Cached sparse greedy probe; exactness is relative to the local sparse path, not an official teacher.",
    }
    doc["exact_top8_invariant"] = exact_top8_invariant(doc)
    if doc["exact_top8_invariant"]["status"] == "FAILED":
        raise RuntimeError("exact runtime dropped selected top-k experts: " + json.dumps(doc["exact_top8_invariant"], sort_keys=True))
    return doc


def parse_layer_expert(text: str) -> tuple[int, int] | None:
    if not text:
        return None
    layer, expert = text.split(":", 1)
    return int(layer), int(expert)


def parse_layer_experts(text: str) -> set[tuple[int, int]] | None:
    if not text:
        return None
    return {parse_layer_expert(x.strip()) for x in text.split(",") if x.strip()}


def parse_steps(text: str) -> set[int] | None:
    if not text:
        return None
    return {int(x) for x in text.split(",") if x.strip()}


def self_test() -> None:
    assert max_rss_bytes() > 0
    assert final_logits.__name__ == "final_logits"
    assert route_timeline_row("x", 1, 2, "t", 3, [{"top_experts": [4], "weights": [1.0]}])["routes"][0]["layer"] == 0
    qwen.configure_q4_cache(0)
    qwen.configure_packed_q4_cache(0)
    qwen.configure_packed_q4_layer_cache(0, 0)
    assert qwen.prefetch_q4_from_profile("", {}, {}, "unused.json", 1)["enabled"] is False
    assert qwen.prefetch_q4_from_profile("", {}, {}, "unused.json", 0, 16)["enabled"] is False
    assert cache_delta({"hits": 1, "misses": 2}, {"hits": 4, "misses": 3})["hits"] == 3
    assert parse_layer_expert("21:171") == (21, 171)
    assert parse_layer_experts("21:171,30:223") == {(21, 171), (30, 223)}
    assert parse_steps("2,4,12") == {2, 4, 12}
    assert parse_steps("") is None
    with tempfile.NamedTemporaryFile("w", encoding="utf-8") as f:
        f.write(json.dumps({"name": "x", "prompt": "hello", "generate": 2}) + "\n")
        f.flush()
        assert load_benchmark_cases(f.name)[0]["generate"] == 2
    route_summary = last_generated_route_summary([{"last_token_routes": [{"layer": 0, "top_experts": [1, 2], "weights": [0.8, 0.2]}]}])
    assert route_summary["selected_slots"] == 2 and route_summary["top_slots_by_weight"][0]["expert"] == 1
    assert route_summary["layer_expert_weights"][0]["slot"] == "0:1"
    summary = summarize_case({"prompt": "a", "text": "ab", "generated": [{"token_id": 1}], "wall_s": 2.0, "cache_packed_q4": True, "q4_cache": {"lowbit_linear_cache": {"hits": 3}}, "cache_policy_selection": {"policy": "exact_lru_512_32tok"}, "extension_pack": "ext", "extension_profile_gate_selection": {"enabled": True}})
    assert summary["tokens_per_s"] == 0.5 and summary["lowbit_linear_cache"]["hits"] == 3
    assert summary["extension_pack"] == "ext" and summary["extension_profile_gate_selection"]["enabled"] is True
    assert summary["cache_policy_selection"]["policy"] == "exact_lru_512_32tok"
    exact_doc = {
        "load_missing_experts": True,
        "timing_profile": {"enabled": True, "sparse_moe_stats": {"selected_expert_slots": 8, "exact_expert_slots_executed": 8}},
        "ablation_policy_check": {"enabled": False},
    }
    assert exact_top8_invariant(exact_doc)["status"] == "PASSED"
    failed_doc = {
        "load_missing_experts": True,
        "timing_profile": {"enabled": True, "sparse_moe_stats": {"selected_expert_slots": 8, "exact_expert_slots_executed": 7, "missing_expert_slots": 1}},
        "ablation_policy_check": {"enabled": False},
    }
    assert exact_top8_invariant(failed_doc)["status"] == "FAILED"
    assert exact_top8_invariant({"load_missing_experts": False})["status"] == "COMPRESSION_CANDIDATE"
    assert exact_top8_invariant({"load_missing_experts": True, "prefill_ablation": {"enabled": True}})["status"] == "INTERPRETABILITY_ABLATION"
    nb = native_breakdown({
        "timing_profile": {
            "enabled": True,
            "counts": {"sparse_moe": 2},
            "sections_s": {"sparse_moe": 1.5},
            "sparse_moe_stats": {"selected_expert_slots": 16},
        },
        "q4_cache": {
            "native_q4": {
                "expert_calls": 16, "fused_expert_calls": 4, "native_expert_s": 0.30, "native_kernel_s": 0.20,
                "native_moe_layer_s": 0.25, "native_moe_layer_prepare_s": 0.04,
                "lowbit_kernel_requested": "auto", "lowbit_kernel_effective": "neon", "neon_available": True,
                "q4_matvec_calls": 3, "q4_matvec_s": 0.03, "q8_matvec_calls": 2, "q8_matvec_s": 0.02,
                "lowbit_matvec_s": 0.05,
            },
            "io": {"packed_payload_loads": 3, "packed_payload_load_s": 0.05},
            "loaded_entries": 5,
            "loaded_bytes": 40,
            "load_s": 0.07,
        },
    })
    assert nb["selected_expert_slots"] == 16 and nb["q4_packed_payload_loads"] == 3
    assert nb["native_moe_layer_calls"] == 2 and nb["native_expert_calls"] == 4
    assert nb["expert_slots_loaded"] == 8 and nb["bytes_loaded_from_source"] == 40
    assert round(nb["q4_load_s"], 2) == 0.12
    assert round(nb["native_python_dispatch_s_estimate"], 2) == 0.10
    assert round(nb["native_moe_layer_prepare_s"], 2) == 0.04
    assert round(nb["native_moe_layer_non_kernel_s_estimate"], 2) == 0.05
    assert nb["lowbit_kernel_effective"] == "neon" and nb["neon_available"] is True
    assert nb["q4_matvec_calls"] == 3 and nb["q8_matvec_calls"] == 2
    assert round(nb["lowbit_matvec_s"], 2) == 0.05
    ablations = layer_expert_ablations([{"top_experts": [3], "weights": [0.5], "skipped_routed_experts": [3], "skipped_weight_mass": 0.5}], {(0, 3)})
    assert ablations[0]["skipped"] is True and ablations[0]["skipped_weight_mass"] == 0.5
    assert ablation_policy_check(None, None)["enabled"] is False
    policy_doc = ablation_policy_check({(22, 181)}, {(31, 8)})
    assert policy_doc["enabled"] is True and policy_doc["pruning_allowed"] is False
    assert source_slot({"source_cache_key": ["source", 2, 3]}) == (2, 3)
    assert source_slot({"source_cache_key": ["packed", 2, 3]}) is None
    assert packed_slot({"packed_cache_key": ["packed", 2, 3]}) == (2, 3)
    assert packed_slot({"source_cache_key": ["source", 2, 3]}) is None
    assert anchor_slot({"layer": 2, "expert": 3}) == (2, 3)
    ext_gate = {
        "compression_approved": False,
        "extension_pack": "ext-pack",
        "default_for_unknown_prompt": "disable_extension_pack",
        "rows": [
            {"prompt": "a", "case": "raw-a", "decision": "enable_extension_pack", "reason": "hit", "extension_hit_rate_of_baseline_fallback": 0.5, "threshold_extension_hit_rate_of_baseline_fallback": 0.3},
            {"prompt": "b", "case": "raw-b", "decision": "disable_extension_pack", "reason": "miss", "extension_hit_rate_of_baseline_fallback": 0.1, "threshold_extension_hit_rate_of_baseline_fallback": 0.3},
        ],
    }
    assert select_extension_profile_gate(ext_gate, "a")["extension_pack"] == "ext-pack"
    assert select_extension_profile_gate(ext_gate, "b")["enabled"] is False
    assert select_extension_profile_gate(ext_gate, "c")["known_prompt"] is False
    assert CachePriorityPlan().doc()["enabled"] is False
    sched = SourceCacheSchedule()
    assert sched.doc()["enabled"] is False
    assert SourceCacheSchedule(pin_loads=True).doc()["pin_loads"] is True
    assert PackedCacheSchedule(pin_loads=True).doc()["pin_loads"] is True
    picked = SourceCacheSchedule.select_trace({"traces": [{"name": "a", "schedule_rows": []}, {"name": "b", "schedule_rows": [{"index": 1}]}]}, "b")
    assert picked["name"] == "b"
    profile = RuntimeProfiler(True)
    with profile.section("x"):
        pass
    assert profile.doc()["enabled"] is True and "x" in profile.doc()["sections_s"]
    selected = cache_policy_select.select_policy({
        "compression_candidate": False,
        "cache_budget_mib": 4,
        "rows": [{"prompt": "x", "recommended_policy": "pinned", "recommended_pinned_mib": 2, "hotspot_profile": "hot.json"}],
    }, "x")
    assert selected["cache_budget_mib"] == 4 and selected["q4_prefetch_profile"] == "hot.json"
    schedule_selected = schedule_cache_budget.select_policy({
        "compression_candidate": False,
        "schedule": "schedule.json",
        "rows": [{"prompt": "x", "name": "trace-x", "source_budget_mib": 1, "packed_budget_mib": 2, "cli_args": ["--x"]}],
    }, "x")
    assert schedule_selected["known_prompt"] is True
    assert schedule_selected["trace_name"] == "trace-x"
    with tempfile.TemporaryDirectory() as d:
        core_path = os.path.join(d, "core.json")
        with open(core_path, "w", encoding="utf-8") as f:
            json.dump({"q4_bytes_per_expert_slot": 1, "top_shared_anchors": [{"layer": 2, "expert": 3, "kind": "source"}, {"layer": 4, "expert": 5, "kind": "packed"}]}, f)
        core = SharedCorePlan(core_path, 1)
        assert core.source_slots == {(2, 3)}
        assert core.packed_slots == {(4, 5)}
        priority_path = os.path.join(d, "priority.json")
        with open(priority_path, "w", encoding="utf-8") as f:
            json.dump({
                "compression_gate": {"compression_allowed": False},
                "budget_estimate": {"exact_q4_bytes_per_expert_slot": 1},
                "rows": [
                    {"layer": 6, "expert": 7, "cache_priority_tier": "tier1_exact_source_fallback_prefetch", "compression_approved": False},
                    {"layer": 8, "expert": 9, "cache_priority_tier": "tier2_exact_packed_schedule_resident", "compression_approved": False},
                ],
            }, f)
        priority = CachePriorityPlan(priority_path, 1)
        assert priority.source_slots == {(6, 7)}
        assert priority.packed_slots == {(8, 9)}
        schedule_path = os.path.join(d, "schedule.json")
        with open(schedule_path, "w", encoding="utf-8") as f:
            json.dump({
                "schedule_rows": [{
                    "index": 1,
                    "load_before_slots": [{"source_cache_key": ["source", 2, 3]}, {"source_cache_key": ["source", 9, 9]}],
                    "evict_after_slots": [{"source_cache_key": ["source", 2, 3]}, {"source_cache_key": ["source", 9, 9]}],
                    "packed_load_before_slots": [{"packed_cache_key": ["packed", 4, 5]}, {"packed_cache_key": ["packed", 8, 8]}],
                    "packed_evict_after_slots": [{"packed_cache_key": ["packed", 4, 5]}, {"packed_cache_key": ["packed", 8, 8]}],
                }]
            }, f)
        source_loads = []
        packed_loads = []
        source_evicts = []
        packed_evicts = []
        old_source_load = qwen.load_q4_source_slots
        old_packed_load = qwen.load_q4_packed_slots
        old_source_evict = qwen.evict_q4_source_slot
        old_packed_evict = qwen.evict_q4_packed_slot
        try:
            qwen.load_q4_source_slots = lambda _local, _index, _cfg, slots, pin=False: source_loads.append(list(slots)) or {"requests": len(slots), "inserted": len(slots), "hit": 0, "skipped": 0, "disabled": 0}
            qwen.load_q4_packed_slots = lambda _pack, _manifest, slots, pin=False: packed_loads.append(list(slots)) or {"requests": len(slots), "inserted": len(slots), "hit": 0, "skipped": 0, "disabled": 0}
            qwen.evict_q4_source_slot = lambda layer, expert: source_evicts.append((layer, expert)) or True
            qwen.evict_q4_packed_slot = lambda _pack, layer, expert: packed_evicts.append((layer, expert)) or True
            src_sched = SourceCacheSchedule(schedule_path, protected_slots=core.protected_slots)
            pack_sched = PackedCacheSchedule(schedule_path, protected_slots=core.protected_slots)
            src_sched.before(1, "", {}, {})
            pack_sched.before(1, "", {})
            src_sched.after(1)
            pack_sched.after(1, "")
            priority.load("", {}, {}, "", {})
        finally:
            qwen.load_q4_source_slots = old_source_load
            qwen.load_q4_packed_slots = old_packed_load
            qwen.evict_q4_source_slot = old_source_evict
            qwen.evict_q4_packed_slot = old_packed_evict
        assert source_loads == [[(9, 9)], [(6, 7)]]
        assert packed_loads == [[(8, 8)], [(8, 9)]]
        assert source_evicts == [(9, 9)]
        assert packed_evicts == [(8, 8)]
        assert priority.doc()["selected_slots"] == 2
        assert src_sched.doc()["load_protected_skips"] == 1
        assert pack_sched.doc()["evict_protected_skips"] == 1
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir")
    p.add_argument("--pack", default="generated_packs/qwen3.6-k192-rolling-routed")
    p.add_argument("--extension-pack", default="", help="Optional exact routed extension pack checked before source fallback")
    p.add_argument("--auto-extension-profile-gate", action="store_true", help="Enable exact extension pack only for prompts selected by --extension-profile-gate")
    p.add_argument("--extension-profile-gate", default="docs/plans/qwen3.6-extension-pack-profile-gate.json")
    p.add_argument("--prompt", default="The capital of France is")
    p.add_argument("--prompt-json", default="", help="JSON route-plan/status file containing a prompt field")
    p.add_argument("--benchmark-file", default="", help="JSONL file with name/prompt rows; runs each case through the same exact path")
    p.add_argument("--generate", type=int, default=3)
    p.add_argument("--last-tokens", type=int, default=64)
    p.add_argument("--layers", type=int, default=40)
    p.add_argument("--router-topk", type=int, default=8)
    p.add_argument("--logits-topk", type=int, default=20)
    p.add_argument("--chunk-rows", type=int, default=8192)
    p.add_argument("--rmsnorm-mode", choices=("hf-offset", "plain"), default="plain")
    p.add_argument("--q4-cache-mb", type=int, default=1024)
    p.add_argument("--packed-q4-cache-mb", type=int, default=0)
    p.add_argument("--packed-q4-layer-cache-mb", type=int, default=0)
    p.add_argument("--lowbit-linear-cache-mb", type=int, default=0)
    p.add_argument("--max-resident-cache-gb", type=float, default=8.0)
    p.add_argument("--max-rss-gb", type=float, default=8.0)
    p.add_argument("--q4-prefetch-profile", default="")
    p.add_argument("--q4-prefetch-topn", type=int, default=0)
    p.add_argument("--q4-prefetch-budget-mb", type=int, default=0)
    p.add_argument("--q4-prefetch-pin", action="store_true")
    p.add_argument("--auto-cache-policy", action="store_true")
    p.add_argument("--cache-policy-summary", default="docs/plans/qwen3.6-standard-runtime-matrix-coverage.json")
    p.add_argument("--auto-schedule-cache-policy", action="store_true")
    p.add_argument("--schedule-cache-budget-summary", default="docs/plans/qwen3.6-scheduled-source-packed-cache-budget-recommendations.json")
    p.add_argument("--profile-timing", action="store_true")
    p.add_argument("--profile-native-breakdown", action="store_true", help="Emit compact sparse-MoE/native-q4 timing counters; also enables --profile-timing")
    p.add_argument("--record-route-timeline", action="store_true")
    p.add_argument("--record-step-logits", action="store_true", help="Store per-step top logits in the output artifact")
    p.add_argument("--record-step-hidden", action="store_true", help="Store per-step hidden vectors in the output artifact")
    p.add_argument("--source-cache-schedule", default="", help="Route-timeline cache-floor JSON with schedule_rows to load/evict exact source experts")
    p.add_argument("--source-cache-schedule-name", default="", help="Trace name inside a multi-trace source-cache schedule JSON; default is the first trace")
    p.add_argument("--source-cache-schedule-pin", action="store_true", help="Pin scheduled source experts until their scheduled eviction row")
    p.add_argument("--packed-cache-schedule", default="", help="Route-timeline cache-floor JSON with packed schedule rows")
    p.add_argument("--packed-cache-schedule-name", default="", help="Trace name inside a multi-trace packed-cache schedule JSON; default is the first trace")
    p.add_argument("--packed-cache-schedule-pin", action="store_true", help="Pin scheduled packed experts until their scheduled eviction row")
    p.add_argument("--shared-core-plan", default="", help="Optional shared-core cache plan JSON; preloads top shared exact q4 anchors into existing caches")
    p.add_argument("--shared-core-budget-mb", type=int, default=0, help="Budget for --shared-core-plan anchors; uses existing q4 source/packed cache budgets")
    p.add_argument("--cache-priority-plan", default="", help="Optional exact cache-priority JSON; preloads selected action-gate slots into existing q4 caches")
    p.add_argument("--cache-priority-budget-mb", type=int, default=0, help="Selection budget for --cache-priority-plan; selected slots are pinned exact cache entries")
    p.add_argument("--ablate-prefill-expert", default="", help="Interpretability only: drop L:E or comma-separated L:E specs while processing prompt prefill tokens")
    p.add_argument("--ablate-prefill-steps", default="", help="Comma-separated prefill-token steps to ablate; default is all prefill steps")
    p.add_argument("--ablate-feedback-expert", default="", help="Interpretability only: drop L:E or comma-separated L:E specs while processing generated feedback tokens")
    p.add_argument("--ablate-feedback-steps", default="", help="Comma-separated generated-token steps to ablate; default is all feedback steps")
    p.add_argument("--load-missing-experts", action="store_true")
    p.add_argument("--direct-q4-experts", action="store_true")
    p.add_argument("--native-q4-experts", action="store_true")
    p.add_argument("--native-lowbit-kernel", choices=("auto", "scalar", "neon"), default="auto", help="Native packed q4/q8 matvec backend; auto selects NEON on ARM64")
    p.add_argument("--native-expert-workers", type=int, default=None, help="Persistent native q4 expert workers; Apple Silicon defaults to up to 8 based on logical cores, and 0 or 1 disables parallel execution")
    p.add_argument("--native-moe-layer", action="store_true", help="Experimental: batch selected exact q4 experts into one native call per token/layer")
    p.add_argument("--native-lowbit-linear", action="store_true")
    p.add_argument("--native-lowbit-head", action="store_true")
    p.add_argument("--q4-cache-packed-experts", action="store_true")
    p.add_argument("--allow-untrusted-compression", action="store_true")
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
    if not args.local_dir:
        p.error("--local-dir is required unless --self-test is used")
    if args.native_expert_workers is not None and not (args.native_q4_experts or args.auto_schedule_cache_policy):
        p.error("--native-expert-workers requires --native-q4-experts or --auto-schedule-cache-policy")
    if args.benchmark_file and args.prompt_json:
        p.error("--benchmark-file cannot be combined with --prompt-json")
    if args.prompt_json:
        args.prompt = qwen.load_json(args.prompt_json)["prompt"]
    cache_policy_summary = qwen.load_json(args.cache_policy_summary) if args.auto_cache_policy else None
    schedule_budget_summary = qwen.load_json(args.schedule_cache_budget_summary) if args.auto_schedule_cache_policy else None
    extension_profile_gate = qwen.load_json(args.extension_profile_gate) if args.auto_extension_profile_gate else None

    def effective_case_settings(prompt: str) -> dict:
        settings = {
            "prompt": prompt,
            "extension_pack": args.extension_pack,
            "extension_profile_gate_selection": None,
            "q4_cache_mb": args.q4_cache_mb,
            "packed_q4_cache_mb": args.packed_q4_cache_mb,
            "packed_q4_layer_cache_mb": args.packed_q4_layer_cache_mb,
            "lowbit_linear_cache_mb": args.lowbit_linear_cache_mb,
            "q4_prefetch_profile": args.q4_prefetch_profile,
            "q4_prefetch_budget_mb": args.q4_prefetch_budget_mb,
            "q4_prefetch_topn": args.q4_prefetch_topn,
            "q4_prefetch_pin": args.q4_prefetch_pin,
            "source_cache_schedule": args.source_cache_schedule,
            "source_cache_schedule_name": args.source_cache_schedule_name,
            "source_cache_schedule_pin": args.source_cache_schedule_pin,
            "packed_cache_schedule": args.packed_cache_schedule,
            "packed_cache_schedule_name": args.packed_cache_schedule_name,
            "packed_cache_schedule_pin": args.packed_cache_schedule_pin,
            "load_missing_experts": args.load_missing_experts,
            "direct_q4_experts": args.direct_q4_experts,
            "native_q4_experts": args.native_q4_experts,
            "native_lowbit_kernel": args.native_lowbit_kernel,
            "native_moe_layer": args.native_moe_layer,
            "native_lowbit_linear": args.native_lowbit_linear,
            "q4_cache_packed_experts": args.q4_cache_packed_experts,
            "policy_selection": None,
            "schedule_policy_selection": None,
        }
        if args.auto_cache_policy:
            policy_selection = cache_policy_select.select_policy(cache_policy_summary, prompt)
            settings["policy_selection"] = policy_selection
            settings["q4_cache_mb"] = int(policy_selection["cache_budget_mib"])
            settings["q4_prefetch_profile"] = policy_selection["q4_prefetch_profile"]
            settings["q4_prefetch_budget_mb"] = int(policy_selection["q4_prefetch_budget_mib"])
            settings["q4_prefetch_pin"] = bool(policy_selection["q4_prefetch_pin"])
        if args.auto_extension_profile_gate and not args.extension_pack:
            extension_selection = select_extension_profile_gate(extension_profile_gate, prompt)
            settings["extension_profile_gate_selection"] = extension_selection
            settings["extension_pack"] = extension_selection["extension_pack"]
        if args.auto_schedule_cache_policy:
            schedule_policy_selection = schedule_cache_budget.select_policy(schedule_budget_summary, prompt)
            settings["schedule_policy_selection"] = schedule_policy_selection
            if not schedule_policy_selection["known_prompt"]:
                raise SystemExit("no exact route schedule for prompt: " + json.dumps(schedule_policy_selection, sort_keys=True))
            settings["q4_cache_mb"] = int(schedule_policy_selection["source_budget_mib"])
            settings["packed_q4_cache_mb"] = int(schedule_policy_selection["packed_budget_mib"])
            settings["lowbit_linear_cache_mb"] = 1536
            settings["packed_q4_layer_cache_mb"] = 0
            settings["source_cache_schedule"] = schedule_policy_selection["source_cache_schedule"]
            settings["source_cache_schedule_name"] = schedule_policy_selection["trace_name"]
            settings["source_cache_schedule_pin"] = bool(schedule_policy_selection["source_cache_schedule_pin"])
            settings["packed_cache_schedule"] = schedule_policy_selection["packed_cache_schedule"]
            settings["packed_cache_schedule_name"] = schedule_policy_selection["trace_name"]
            settings["packed_cache_schedule_pin"] = bool(schedule_policy_selection["packed_cache_schedule_pin"])
            settings["load_missing_experts"] = True
            settings["direct_q4_experts"] = True
            settings["native_q4_experts"] = True
            settings["native_lowbit_linear"] = True
            settings["q4_cache_packed_experts"] = True
        return settings

    settings = effective_case_settings(args.prompt)
    if args.auto_schedule_cache_policy:
        schedule_policy_selection = settings["schedule_policy_selection"]
        if not schedule_policy_selection["known_prompt"]:
            raise SystemExit("no exact route schedule for prompt: " + json.dumps(schedule_policy_selection, sort_keys=True))
    memguard.enforce_cache_budget(
        args.max_resident_cache_gb,
        settings["q4_cache_mb"],
        settings["packed_q4_layer_cache_mb"] if settings["packed_q4_layer_cache_mb"] > 0 else settings["packed_q4_cache_mb"],
        settings["lowbit_linear_cache_mb"],
    )
    gate = compression_gate(args.golden_dir, args.source_vs_golden, args.official_cache_parity, args.golden_sanity, args.local_dir)
    if not settings["load_missing_experts"] and not args.allow_untrusted_compression and not gate["compression_allowed"]:
        raise SystemExit("compression-like cached sparse generation is frozen: " + json.dumps(gate, sort_keys=True))

    def run_case(case_settings: dict, generate: int) -> dict:
        memguard.enforce_cache_budget(
            args.max_resident_cache_gb,
            case_settings["q4_cache_mb"],
            case_settings["packed_q4_layer_cache_mb"] if case_settings["packed_q4_layer_cache_mb"] > 0 else case_settings["packed_q4_cache_mb"],
            case_settings["lowbit_linear_cache_mb"],
        )
        qwen.configure_q4_cache(case_settings["q4_cache_mb"])
        if case_settings["packed_q4_layer_cache_mb"] > 0:
            qwen.configure_packed_q4_layer_cache(case_settings["packed_q4_layer_cache_mb"], args.layers)
        else:
            qwen.configure_packed_q4_cache(case_settings["packed_q4_cache_mb"])
        qwen.configure_native_lowbit_kernel(case_settings["native_lowbit_kernel"])
        qwen.configure_native_q4(case_settings["native_q4_experts"])
        if args.native_expert_workers is not None:
            if not case_settings["native_q4_experts"]:
                raise SystemExit("--native-expert-workers requires --native-q4-experts or an exact policy that enables it")
            qwen.configure_native_expert_pool(args.native_expert_workers)
        qwen.configure_native_moe_layer(case_settings["native_moe_layer"])
        qwen.configure_lowbit_linear_cache(case_settings["lowbit_linear_cache_mb"])
        doc = run(
            args.local_dir,
            args.pack,
            case_settings["prompt"],
            generate,
            args.last_tokens,
            args.layers,
            args.router_topk,
            args.logits_topk,
            args.chunk_rows,
            args.rmsnorm_mode,
            case_settings["load_missing_experts"],
            case_settings["direct_q4_experts"],
            case_settings["q4_cache_packed_experts"],
            case_settings["q4_prefetch_profile"],
            case_settings["q4_prefetch_topn"],
            case_settings["q4_prefetch_budget_mb"],
            case_settings["q4_prefetch_pin"],
            args.profile_timing or args.profile_native_breakdown,
            parse_layer_experts(args.ablate_feedback_expert),
            parse_steps(args.ablate_feedback_steps),
            args.record_route_timeline,
            case_settings["source_cache_schedule"],
            case_settings["source_cache_schedule_name"],
            case_settings["source_cache_schedule_pin"],
            case_settings["packed_cache_schedule"],
            case_settings["packed_cache_schedule_name"],
            case_settings["packed_cache_schedule_pin"],
            args.shared_core_plan,
            args.shared_core_budget_mb,
            args.cache_priority_plan,
            args.cache_priority_budget_mb,
            case_settings["native_lowbit_linear"],
            args.native_lowbit_head,
            parse_layer_experts(args.ablate_prefill_expert),
            parse_steps(args.ablate_prefill_steps),
            args.record_step_logits,
            args.record_step_hidden,
            case_settings["extension_pack"],
        )
        doc["compression_gate"] = gate
        ablation_enabled = bool(doc.get("prefill_ablation", {}).get("enabled") or doc.get("feedback_ablation", {}).get("enabled"))
        doc["compression_candidate"] = (not case_settings["load_missing_experts"]) or ablation_enabled
        doc["native_q4_experts"] = case_settings["native_q4_experts"]
        doc["native_lowbit_kernel"] = qwen.native_lowbit_kernel_status()
        doc["native_expert_workers"] = qwen.NATIVE_EXPERT_WORKERS
        doc["native_moe_layer"] = case_settings["native_moe_layer"]
        doc["native_lowbit_linear"] = case_settings["native_lowbit_linear"]
        doc["native_lowbit_head"] = args.native_lowbit_head
        doc["extension_pack"] = case_settings["extension_pack"]
        if case_settings["extension_profile_gate_selection"]:
            doc["extension_profile_gate_selection"] = case_settings["extension_profile_gate_selection"]
        doc["lowbit_linear_cache_mb"] = case_settings["lowbit_linear_cache_mb"]
        if case_settings["policy_selection"]:
            doc["cache_policy_selection"] = case_settings["policy_selection"]
        if case_settings["schedule_policy_selection"]:
            doc["schedule_cache_policy_selection"] = case_settings["schedule_policy_selection"]
        if args.profile_native_breakdown:
            doc["native_breakdown"] = native_breakdown(doc)
        memguard.annotate_rss(doc, args.max_rss_gb)
        return doc

    if args.benchmark_file:
        rows = []
        for case in load_benchmark_cases(args.benchmark_file):
            case_settings = effective_case_settings(case["prompt"])
            doc = run_case(case_settings, case["generate"] or args.generate)
            row = summarize_case(doc)
            row["name"] = case["name"]
            row["description"] = case["description"]
            rows.append(row)
        bench = {
            "kind": "qwen_sparse_cached_generate_benchmark",
            "benchmark_file": args.benchmark_file,
            "case_count": len(rows),
            "generate_default": args.generate,
            "compression_gate": gate,
            "compression_candidate": any(row.get("compression_candidate") for row in rows) or not settings["load_missing_experts"],
            "rows": rows,
            "totals": {
                "generated_count": sum(row["generated_count"] for row in rows),
                "wall_s": sum(row["wall_s"] or 0 for row in rows),
                "max_rss_bytes": max((row["max_rss_bytes"] or 0) for row in rows),
                "all_rss_within_limit": all(row["max_rss_within_limit"] for row in rows),
                "measured_exact_top8_invariant_count": sum(
                    1
                    for row in rows
                    if (row.get("exact_top8_invariant") or {}).get("measured")
                    and (row.get("exact_top8_invariant") or {}).get("exact_runtime_mode")
                ),
                "all_measured_exact_top8_invariants_passed": all(
                    (row.get("exact_top8_invariant") or {}).get("passed") is True
                    for row in rows
                    if (row.get("exact_top8_invariant") or {}).get("measured")
                    and (row.get("exact_top8_invariant") or {}).get("exact_runtime_mode")
                ),
            },
            "warning": "Benchmark runner reuses exact cached sparse generation. It is not a compression benchmark unless the trusted-teacher gate is open.",
        }
        text = json.dumps(bench, indent=2, sort_keys=True)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(text + "\n")
        else:
            print(text)
        return 0 if bench["totals"]["all_rss_within_limit"] else 1

    doc = run_case(settings, args.generate)
    text = json.dumps(doc, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0 if doc["max_rss_within_limit"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
