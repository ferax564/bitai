#!/usr/bin/env python3
"""Audit legacy Qwen ablation artifacts with pre-fix compression metadata."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any


DEFAULT_ROOT = "docs/plans"
DEFAULT_OUT = "docs/plans/qwen3.6-stale-ablation-metadata-audit.json"


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {"_non_object_json": True}


def enabled_flag(doc: dict[str, Any], key: str) -> bool:
    value = doc.get(key)
    return isinstance(value, dict) and value.get("enabled") is True


def has_enabled_ablation(doc: dict[str, Any]) -> bool:
    return enabled_flag(doc, "feedback_ablation") or enabled_flag(doc, "prefill_ablation")


def audit(root: str) -> dict[str, Any]:
    root_path = Path(root)
    ablation_artifacts: list[str] = []
    stale_false_compression_candidate: list[str] = []
    fixed_compression_candidate: list[str] = []
    parse_errors: list[dict[str, str]] = []

    for path in sorted(root_path.glob("qwen3.6-*.json")):
        try:
            doc = load_json(path)
        except Exception as exc:  # status audit should surface bad files, not hide them.
            parse_errors.append({"artifact": str(path), "error": str(exc)})
            continue
        if not has_enabled_ablation(doc):
            continue
        artifact = str(path)
        ablation_artifacts.append(artifact)
        if doc.get("compression_candidate") is False:
            stale_false_compression_candidate.append(artifact)
        elif doc.get("compression_candidate") is True:
            fixed_compression_candidate.append(artifact)

    stale_count = len(stale_false_compression_candidate)
    return {
        "kind": "qwen_stale_ablation_metadata_audit",
        "scope": str(root_path),
        "compression_approved": False,
        "compression_allowed": False,
        "current_runtime_tool_fixed": True,
        "current_status_gate_fixed": True,
        "decision": "legacy_false_compression_candidate_ablation_artifacts_are_interpretability_only_not_exact_runtime_evidence",
        "ablation_artifact_count": len(ablation_artifacts),
        "fixed_compression_candidate_count": len(fixed_compression_candidate),
        "stale_false_compression_candidate_count": stale_count,
        "stale_false_compression_candidate_artifacts": stale_false_compression_candidate,
        "fixed_compression_candidate_artifacts": fixed_compression_candidate,
        "parse_error_count": len(parse_errors),
        "parse_errors": parse_errors,
        "pass": stale_count == 0,
        "note": "A failing pass flag means legacy generated ablation artifacts still carry old compression_candidate=false metadata; do not use them as accepted exact-runtime or compression evidence.",
    }


def self_test() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "docs" / "plans"
        root.mkdir(parents=True)
        (root / "qwen3.6-stale.json").write_text(
            json.dumps({"feedback_ablation": {"enabled": True}, "compression_candidate": False}),
            encoding="utf-8",
        )
        (root / "qwen3.6-fixed.json").write_text(
            json.dumps({"prefill_ablation": {"enabled": True}, "compression_candidate": True}),
            encoding="utf-8",
        )
        (root / "qwen3.6-exact.json").write_text(
            json.dumps({"feedback_ablation": {"enabled": False}, "compression_candidate": False}),
            encoding="utf-8",
        )
        doc = audit(str(root))
        assert doc["kind"] == "qwen_stale_ablation_metadata_audit"
        assert doc["compression_approved"] is False
        assert doc["compression_allowed"] is False
        assert doc["ablation_artifact_count"] == 2
        assert doc["fixed_compression_candidate_count"] == 1
        assert doc["stale_false_compression_candidate_count"] == 1
        assert doc["pass"] is False
        assert doc["parse_error_count"] == 0
    print("self-test passed")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=DEFAULT_ROOT)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
        return 0
    doc = audit(args.root)
    Path(args.out).write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
