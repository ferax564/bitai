#!/usr/bin/env python3
"""Check layer/expert candidates against the current Qwen policy ledger."""

from __future__ import annotations

import argparse
import json
import sys


BLOCKED_POLICIES = {
    "protect_exact_when_selected",
    "prompt_local_causal_cache_only",
    "causal_lead_protect_until_verified",
    "causal_lead_track_input_state",
    "protect_input_state_fidelity",
    "protected_exact",
    "cache_prefetch_signal",
}

GATED_POLICIES = {
    "low_priority_pruning_candidate_only_after_teacher_gate",
    "post_use_eviction_hint",
}


def parse_candidates(items: list[str]) -> list[str]:
    out = []
    for item in items:
        out.extend(part.strip() for part in item.split(",") if part.strip())
    return out


def classify_slot(slot: str, policies: dict[str, dict]) -> dict:
    row = policies.get(slot)
    if row is None:
        return {
            "slot": slot,
            "decision": "unknown_requires_fidelity_gate",
            "policy": "unknown",
            "pruning_allowed": False,
            "reason": "No slot-specific evidence in the current ledger.",
        }
    policy = row["policy"]
    if policy in BLOCKED_POLICIES:
        decision = "blocked_for_pruning"
        pruning_allowed = False
    elif policy in GATED_POLICIES:
        decision = "prompt_or_teacher_gated_only"
        pruning_allowed = False
    else:
        decision = "manual_review"
        pruning_allowed = False
    return {
        "slot": slot,
        "decision": decision,
        "policy": policy,
        "pruning_allowed": pruning_allowed,
        "reason": row.get("reason", ""),
        "compression_action": row.get("compression_action", ""),
        "evidence": row.get("evidence", []),
    }


def check(ledger: dict, candidates: list[str]) -> dict:
    policies = {row["slot"]: row for row in ledger.get("slot_policies", [])}
    rows = [classify_slot(slot, policies) for slot in candidates]
    return {
        "kind": "qwen_policy_check",
        "ledger_kind": ledger.get("kind"),
        "compression_gate": ledger.get("compression_gate"),
        "candidate_count": len(rows),
        "pruning_allowed": all(row["pruning_allowed"] for row in rows),
        "rows": rows,
    }


def self_test() -> None:
    ledger = {
        "kind": "test",
        "compression_gate": "closed",
        "slot_policies": [
            {"slot": "22:181", "policy": "protect_exact_when_selected", "reason": "causal"},
            {"slot": "26:61", "policy": "post_use_eviction_hint", "reason": "weak"},
        ],
    }
    assert parse_candidates(["22:181, 31:8", "26:61"]) == ["22:181", "31:8", "26:61"]
    doc = check(ledger, ["22:181", "26:61", "99:1"])
    assert [row["decision"] for row in doc["rows"]] == [
        "blocked_for_pruning",
        "prompt_or_teacher_gated_only",
        "unknown_requires_fidelity_gate",
    ]
    assert not doc["pruning_allowed"]
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ledger", default="docs/plans/qwen3.6-current-expert-policy-ledger.json")
    p.add_argument("--candidate", action="append", default=[])
    p.add_argument("--out", default="")
    p.add_argument("--enforce-pruning", action="store_true")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    candidates = parse_candidates(args.candidate)
    if not candidates:
        p.error("--candidate is required unless --self-test is used")
    with open(args.ledger, "r", encoding="utf-8") as f:
        ledger = json.load(f)
    doc = check(ledger, candidates)
    text = json.dumps(doc, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 2 if args.enforce_pruning and not doc["pruning_allowed"] else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
