#!/usr/bin/env python3
"""Select an exact q4 cache policy from an exact-runtime summary."""

from __future__ import annotations

import argparse
import json
import shlex
import tempfile
from pathlib import Path
from typing import Any


def load_json(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def prompt_from_args(prompt: str, prompt_json: str) -> str:
    if prompt_json:
        return str(load_json(prompt_json)["prompt"])
    return prompt


def load_jsonl(path: str) -> list[dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def prompt_case(summary: dict[str, Any], prompt: str) -> str | None:
    prompt_file = summary.get("prompt_file")
    if not prompt_file:
        return None
    for row in load_jsonl(str(prompt_file)):
        if row.get("prompt") == prompt:
            return str(row.get("name"))
    return None


def q4prefetch_profile(cell: dict[str, Any]) -> str:
    artifact = cell.get("artifact")
    if not artifact:
        raise ValueError("profile-gated prefetch policy is missing compare artifact")
    doc = load_json(str(artifact))
    for row in doc.get("rows", []):
        if row.get("name") == "q4prefetch512":
            profile = (row.get("q4_prefetch") or {}).get("profile")
            if profile:
                return str(profile)
    raise ValueError(f"profile-gated prefetch policy is missing q4prefetch512 profile: {artifact}")


def matrix_policy_args(policy: str, cell: dict[str, Any] | None = None) -> tuple[int, str, int, bool]:
    if policy == "no_source_cache_32tok":
        return 0, "", 0, False
    if policy == "exact_lru_256_32tok":
        return 256, "", 0, False
    if policy == "exact_lru_512_32tok":
        return 512, "", 0, False
    if policy == "profile_gated_prefetch512_32tok":
        return 512, q4prefetch_profile(cell or {}), 512, True
    raise ValueError(f"unsupported q4 cache policy: {policy}")


def select_matrix_policy(summary: dict[str, Any], prompt: str) -> dict[str, Any]:
    if summary.get("compression_approved") is not False:
        raise ValueError("matrix policy summary must be exact-cache only")
    if summary.get("teacher_gate_required_for_compression") is not True:
        raise ValueError("matrix policy summary must keep compression teacher-gated")

    default_policy = str(summary.get("recommended_unknown_prompt_default") or "exact_lru_512_32tok")
    case = prompt_case(summary, prompt)
    known_prompt = case is not None
    policy = default_policy
    cell = None
    matrix_case_policy = None
    reason = "unknown prompt; defaulting to aggregate exact LRU policy"
    if case:
        table = summary.get("recommended_known_prompt_policy_table") or {}
        matrix_case_policy = str(table.get(case) or default_policy)
        rows = {row.get("case"): row for row in summary.get("rows", [])}
        cells = (rows.get(case) or {}).get("cells") or {}
        try:
            matrix_policy_args(matrix_case_policy, cells.get(matrix_case_policy))
            policy = matrix_case_policy
            cell = cells.get(policy)
            reason = "known prompt policy from standard runtime matrix"
        except ValueError:
            policy = default_policy
            cell = None
            reason = "matrix fastest policy is the auto-extension wrapper; q4-only selector falls back to aggregate q4-cache policy"

    cache_budget, profile, prefetch_budget, pin = matrix_policy_args(policy, cell)
    args = ["--q4-cache-mb", str(cache_budget)]
    if profile:
        args += ["--q4-prefetch-profile", profile, "--q4-prefetch-budget-mb", str(prefetch_budget), "--q4-prefetch-pin"]
    return {
        "kind": "qwen_cache_policy_selection",
        "summary_kind": summary.get("kind"),
        "known_prompt": known_prompt,
        "case": case or "",
        "prompt": prompt,
        "policy": policy,
        "matrix_case_policy": matrix_case_policy or policy,
        "cache_budget_mib": cache_budget,
        "q4_prefetch_profile": profile,
        "q4_prefetch_budget_mib": prefetch_budget,
        "q4_prefetch_pin": pin,
        "cli_args": args,
        "reason": reason,
    }


def select_policy(summary: dict[str, Any], prompt: str) -> dict[str, Any]:
    if summary.get("kind") == "qwen_standard_runtime_matrix_coverage":
        return select_matrix_policy(summary, prompt)
    if summary.get("compression_candidate") is not False:
        raise ValueError("cache policy summary must be exact-cache only")

    cache_budget = int(summary.get("cache_budget_mib", 0))
    for row in summary.get("rows", []):
        if row.get("prompt") != prompt:
            continue
        pinned_mib = int(row.get("recommended_pinned_mib") or 0)
        use_prefetch = pinned_mib > 0
        args = ["--q4-cache-mb", str(cache_budget)]
        if use_prefetch:
            args += [
                "--q4-prefetch-profile",
                str(row["hotspot_profile"]),
                "--q4-prefetch-budget-mb",
                str(pinned_mib),
                "--q4-prefetch-pin",
            ]
        return {
            "kind": "qwen_cache_policy_selection",
            "known_prompt": True,
            "prompt": prompt,
            "policy": row.get("recommended_policy"),
            "cache_budget_mib": cache_budget,
            "q4_prefetch_profile": row.get("hotspot_profile") if use_prefetch else "",
            "q4_prefetch_budget_mib": pinned_mib if use_prefetch else 0,
            "q4_prefetch_pin": use_prefetch,
            "cli_args": args,
            "reason": "known prompt policy from cross-prompt summary",
        }

    return {
        "kind": "qwen_cache_policy_selection",
        "known_prompt": False,
        "prompt": prompt,
        "policy": summary.get("policy", {}).get("unknown_prompt_default", "no_prefetch_plain_exact_lru"),
        "cache_budget_mib": cache_budget,
        "q4_prefetch_profile": "",
        "q4_prefetch_budget_mib": 0,
        "q4_prefetch_pin": False,
        "cli_args": ["--q4-cache-mb", str(cache_budget)],
        "reason": "unknown prompt; defaulting to plain exact LRU",
    }


def self_test() -> None:
    summary = {
        "compression_candidate": False,
        "cache_budget_mib": 256,
        "policy": {"unknown_prompt_default": "no_prefetch_plain_exact_lru"},
        "rows": [
            {
                "prompt": "a",
                "recommended_policy": "pinned192",
                "recommended_pinned_mib": 192,
                "hotspot_profile": "profile.json",
            },
            {
                "prompt": "b ",
                "recommended_policy": "no_prefetch",
                "recommended_pinned_mib": 0,
                "hotspot_profile": "unused.json",
            },
        ],
    }
    known = select_policy(summary, "a")
    assert known["known_prompt"] is True
    assert known["q4_prefetch_profile"] == "profile.json"
    assert "--q4-prefetch-pin" in known["cli_args"]
    no_prefetch = select_policy(summary, "b ")
    assert no_prefetch["known_prompt"] is True
    assert no_prefetch["q4_prefetch_profile"] == ""
    assert no_prefetch["cli_args"] == ["--q4-cache-mb", "256"]
    unknown = select_policy(summary, "c")
    assert unknown["known_prompt"] is False
    assert unknown["policy"] == "no_prefetch_plain_exact_lru"
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        prompts = root / "prompts.jsonl"
        prompts.write_text(
            "\n".join([
                json.dumps({"name": "raw_france", "prompt": "a"}),
                json.dumps({"name": "raw_fox", "prompt": "b"}),
            ]) + "\n",
            encoding="utf-8",
        )
        compare = root / "compare.json"
        compare.write_text(json.dumps({"rows": [{"name": "q4prefetch512", "q4_prefetch": {"profile": "profile.json"}}]}), encoding="utf-8")
        matrix = {
            "kind": "qwen_standard_runtime_matrix_coverage",
            "compression_approved": False,
            "teacher_gate_required_for_compression": True,
            "prompt_file": str(prompts),
            "recommended_unknown_prompt_default": "exact_lru_512_32tok",
            "recommended_known_prompt_policy_table": {
                "raw_france": "profile_gated_prefetch512_32tok",
                "raw_fox": "auto_profile_extension_32tok",
            },
            "rows": [
                {"case": "raw_france", "cells": {"profile_gated_prefetch512_32tok": {"artifact": str(compare)}}},
                {"case": "raw_fox", "cells": {"auto_profile_extension_32tok": {"artifact": "auto.json"}}},
            ],
        }
        france = select_policy(matrix, "a")
        assert france["policy"] == "profile_gated_prefetch512_32tok"
        assert france["q4_prefetch_profile"] == "profile.json"
        assert france["cli_args"] == ["--q4-cache-mb", "512", "--q4-prefetch-profile", "profile.json", "--q4-prefetch-budget-mb", "512", "--q4-prefetch-pin"]
        fox = select_policy(matrix, "b")
        assert fox["policy"] == "exact_lru_512_32tok"
        assert fox["matrix_case_policy"] == "auto_profile_extension_32tok"
        assert "q4-only selector" in fox["reason"]
        matrix_unknown = select_policy(matrix, "c")
        assert matrix_unknown["known_prompt"] is False
        assert matrix_unknown["cli_args"] == ["--q4-cache-mb", "512"]
    try:
        select_policy({"compression_candidate": True}, "a")
    except ValueError:
        pass
    else:
        raise AssertionError("compression candidates must be rejected")
    print("self-test passed")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--summary", default="docs/plans/qwen3.6-cross-prompt-exact-cache-policy-summary.json")
    p.add_argument("--prompt", default="")
    p.add_argument("--prompt-json", default="")
    p.add_argument("--shell-args", action="store_true")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    prompt = prompt_from_args(args.prompt, args.prompt_json)
    doc = select_policy(load_json(args.summary), prompt)
    if args.shell_args:
        print(" ".join(shlex.quote(str(arg)) for arg in doc["cli_args"]))
    else:
        print(json.dumps(doc, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
