#!/usr/bin/env python3
"""Compare cached sparse generation artifacts without rerunning the model."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from typing import Any


def load_json(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_named_path(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    name, path = value.split("=", 1)
    if not name or not path:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    return name, path


def generated_suffix(doc: dict[str, Any]) -> str:
    return "".join(row.get("text", "") for row in doc.get("generated", []))


def token_ids(doc: dict[str, Any]) -> list[int]:
    return [int(row["token_id"]) for row in doc.get("generated", [])]


def cache_summary(doc: dict[str, Any]) -> dict[str, Any]:
    q4 = doc.get("q4_cache", {})
    return {
        "budget_bytes": q4.get("budget_bytes"),
        "entries": q4.get("entries"),
        "resident_bytes": q4.get("resident_bytes"),
        "hits": q4.get("hits"),
        "misses": q4.get("misses"),
        "evictions": q4.get("evictions"),
        "loaded_bytes": q4.get("loaded_bytes"),
        "native_q4": q4.get("native_q4"),
    }


def build_row(name: str, path: str, baseline: dict[str, Any]) -> dict[str, Any]:
    doc = load_json(path)
    base_q4 = cache_summary(baseline)
    q4 = cache_summary(doc)
    return {
        "name": name,
        "artifact": path,
        "generated_suffix": generated_suffix(doc),
        "token_ids": token_ids(doc),
        "tokens_match_baseline": token_ids(doc) == token_ids(baseline),
        "q4_prefetch": doc.get("q4_prefetch", {"enabled": False}),
        "q4_cache": q4,
        "native_q4_experts": doc.get("native_q4_experts"),
        "wall_s": doc.get("wall_s"),
        "wall_delta_vs_baseline_s": (doc.get("wall_s") or 0.0) - (baseline.get("wall_s") or 0.0),
        "hit_delta_vs_baseline": (q4.get("hits") or 0) - (base_q4.get("hits") or 0),
        "miss_delta_vs_baseline": (q4.get("misses") or 0) - (base_q4.get("misses") or 0),
        "eviction_delta_vs_baseline": (q4.get("evictions") or 0) - (base_q4.get("evictions") or 0),
        "max_rss_bytes": doc.get("max_rss_bytes"),
        "max_rss_gib": round((doc.get("max_rss_bytes") or 0) / (1024**3), 3),
        "rss_delta_vs_baseline_bytes": (doc.get("max_rss_bytes") or 0) - (baseline.get("max_rss_bytes") or 0),
    }


def build(named_paths: list[tuple[str, str]], prompt: str = "", interpretation: str = "", warning: str = "") -> dict[str, Any]:
    if len(named_paths) < 2:
        raise ValueError("at least two artifacts are required")
    baseline_name, baseline_path = named_paths[0]
    baseline = load_json(baseline_path)
    return {
        "kind": "qwen_cached_generate_compare",
        "prompt": prompt,
        "baseline": baseline_path,
        "generated_count": len(token_ids(baseline)),
        "rows": [build_row(name, path, baseline) for name, path in named_paths],
        "interpretation": interpretation,
        "warning": warning,
    }


def token_mismatches(doc: dict[str, Any]) -> list[str]:
    return [row["name"] for row in doc.get("rows", []) if not row.get("tokens_match_baseline")]


def self_test() -> None:
    with tempfile.TemporaryDirectory() as d:
        a = os.path.join(d, "a.json")
        b = os.path.join(d, "b.json")
        with open(a, "w", encoding="utf-8") as f:
            json.dump({"generated": [{"text": "x", "token_id": 1}], "q4_cache": {"hits": 10, "misses": 5, "evictions": 1}, "max_rss_bytes": 100, "wall_s": 3.0}, f)
        with open(b, "w", encoding="utf-8") as f:
            json.dump({"generated": [{"text": "x", "token_id": 1}], "q4_cache": {"hits": 12, "misses": 4, "evictions": 1}, "max_rss_bytes": 90, "wall_s": 2.5}, f)
        doc = build([("a", a), ("b", b)])
        c = os.path.join(d, "c.json")
        with open(c, "w", encoding="utf-8") as f:
            json.dump({"generated": [{"text": "y", "token_id": 2}], "q4_cache": {}}, f)
        mismatch = build([("a", a), ("c", c)])
    assert doc["generated_count"] == 1
    assert doc["rows"][1]["tokens_match_baseline"] is True
    assert doc["rows"][1]["hit_delta_vs_baseline"] == 2
    assert doc["rows"][1]["miss_delta_vs_baseline"] == -1
    assert doc["rows"][1]["rss_delta_vs_baseline_bytes"] == -10
    assert doc["rows"][1]["wall_delta_vs_baseline_s"] == -0.5
    assert token_mismatches(doc) == []
    assert token_mismatches(mismatch) == ["c"]
    try:
        parse_named_path("bad")
    except argparse.ArgumentTypeError:
        pass
    else:
        raise AssertionError("parse_named_path should reject missing '='")
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--artifact", action="append", default=[], type=parse_named_path, help="NAME=PATH; first artifact is the baseline")
    p.add_argument("--prompt", default="")
    p.add_argument("--interpretation", default="")
    p.add_argument("--warning", default="")
    p.add_argument("--enforce-token-match", action="store_true")
    p.add_argument("--out")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    doc = build(args.artifact, args.prompt, args.interpretation, args.warning)
    text = json.dumps(doc, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    if args.enforce_token_match:
        mismatches = token_mismatches(doc)
        if mismatches:
            print("token mismatch versus baseline: " + ", ".join(mismatches), file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
