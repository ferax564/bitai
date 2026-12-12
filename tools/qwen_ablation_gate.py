#!/usr/bin/env python3
"""Gate source-ablation compare artifacts before treating them as candidates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_json(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def row(path: str, doc: dict[str, Any], max_score_delta: float) -> dict[str, Any]:
    token_match = doc.get("token_ids_match") is True
    rss_ok = doc.get("ablation_max_rss_within_limit") is True
    score_delta = float(doc.get("max_abs_selected_token_score_delta", 0.0))
    passed = token_match and rss_ok and score_delta <= max_score_delta
    return {
        "artifact": path,
        "kind": doc.get("kind"),
        "pass": passed,
        "token_ids_match": token_match,
        "first_diff_step": doc.get("first_diff_step"),
        "rss_within_limit": rss_ok,
        "max_abs_selected_token_score_delta": score_delta,
        "requested_count": doc.get("requested_count"),
        "skipped_count": doc.get("skipped_count"),
        "unique_skipped_count": doc.get("unique_skipped_count"),
        "skipped_weight_sum": doc.get("skipped_weight_sum"),
        "baseline_text": doc.get("baseline_text"),
        "ablation_text": doc.get("ablation_text"),
    }


def gate(paths: list[str], max_score_delta: float, label: str) -> dict[str, Any]:
    rows = [row(path, load_json(path), max_score_delta) for path in paths]
    passed = all(item["pass"] for item in rows)
    return {
        "kind": "qwen_ablation_gate",
        "label": label,
        "max_score_delta": max_score_delta,
        "case_count": len(rows),
        "pass_count": sum(1 for item in rows if item["pass"]),
        "pass": passed,
        "general_policy": passed,
        "policy": "accepted only for prompts that pass this gate" if passed else "rejected as a general policy; use per-prompt gates only",
        "rows": rows,
    }


def self_test() -> None:
    doc = {
        "kind": "x",
        "token_ids_match": True,
        "ablation_max_rss_within_limit": True,
        "max_abs_selected_token_score_delta": 0.5,
        "requested_count": 1,
        "skipped_count": 1,
        "unique_skipped_count": 1,
    }
    ok = row("a.json", doc, 1.0)
    assert ok["pass"] is True
    doc["token_ids_match"] = False
    bad = row("b.json", doc, 1.0)
    assert bad["pass"] is False
    doc["token_ids_match"] = True
    doc["max_abs_selected_token_score_delta"] = 2.0
    bad = row("c.json", doc, 1.0)
    assert bad["pass"] is False
    print("self-test passed")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--compare", action="append", default=[])
    p.add_argument("--max-score-delta", type=float, default=1.0)
    p.add_argument("--label", default="ablation_candidate")
    p.add_argument("--out", default="")
    p.add_argument("--enforce", action="store_true")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not args.compare:
        p.error("--compare is required unless --self-test is used")
    doc = gate(args.compare, args.max_score_delta, args.label)
    text = json.dumps(doc, indent=2, sort_keys=True) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 1 if args.enforce and not doc["pass"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
