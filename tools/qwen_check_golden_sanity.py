#!/usr/bin/env python3
"""Check that a golden Qwen teacher dump is sane before using it as truth."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(__file__))
import qwen_compare_source_to_golden as cmp  # noqa: E402


EXPECTED_MODEL = "Qwen/Qwen3.6-35B-A3B"
EXPECTED_CASE_COUNT = 10


def load_jsonl(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def artifact_checks(golden_dir: str, case_count: int, require_traces: bool = True) -> list[dict]:
    checks = []

    def add(name: str, passed: bool, detail: str = "") -> None:
        checks.append({"name": name, "pass": bool(passed), "detail": detail})

    manifest_path = os.path.join(golden_dir, "manifest.json")
    manifest = load_json(manifest_path) if os.path.exists(manifest_path) else None
    add("manifest_present", manifest is not None, "manifest.json")
    if manifest:
        add("manifest_case_count", int(manifest.get("case_count", -1)) == case_count, str(manifest.get("case_count")))
        add("manifest_model", manifest.get("model") == EXPECTED_MODEL, str(manifest.get("model")))
        for name in manifest.get("files", []):
            add(f"manifest_file:{name}", os.path.exists(os.path.join(golden_dir, name)), name)
        if manifest.get("dump_traces") or require_traces:
            for name in ("final_hidden_last.npy", "per_layer_last_hidden_norms.npy", "per_layer_router_top8.npy", "per_layer_router_weights.npy"):
                add(f"trace_file:{name}", os.path.exists(os.path.join(golden_dir, name)), name)
        if manifest.get("auto_class") == "unknown":
            add("auto_class_known", False, "unknown")

    for name in ("input_ids.npy", "attention_mask.npy", "cache_position.npy"):
        path = os.path.join(golden_dir, name)
        if not os.path.exists(path):
            add(f"prompt_array:{name}", False, "missing")
            continue
        arr = np.load(path)
        add(f"prompt_array:{name}", arr.ndim == 2 and arr.shape[0] == case_count, str(arr.shape))

    forward_path = os.path.join(golden_dir, "forward_input_ids.json")
    add("forward_input_ids_present", os.path.exists(forward_path), "forward_input_ids.json")
    if os.path.exists(forward_path) and os.path.exists(os.path.join(golden_dir, "input_ids.npy")) and os.path.exists(os.path.join(golden_dir, "attention_mask.npy")):
        forward = load_json(forward_path).get("cases", [])
        input_ids = np.load(os.path.join(golden_dir, "input_ids.npy"))
        attention_mask = np.load(os.path.join(golden_dir, "attention_mask.npy"))
        matches = len(forward) == case_count
        for i, row in enumerate(forward):
            if i >= case_count:
                matches = False
                break
            active = [int(x) for x in input_ids[i][attention_mask[i].astype(bool)].tolist()]
            matches = matches and active == [int(x) for x in row.get("input_ids", [])]
        add("forward_input_ids_match_arrays", matches, str(len(forward)))

    for name, ndim in (
        ("final_hidden_last.npy", 2),
        ("per_layer_last_hidden_norms.npy", 2),
        ("per_layer_router_top8.npy", 4),
        ("per_layer_router_weights.npy", 4),
    ):
        path = os.path.join(golden_dir, name)
        if os.path.exists(path):
            arr = np.load(path)
            add(f"trace_shape:{name}", arr.ndim == ndim and arr.shape[0] == case_count, str(arr.shape))

    route_path = os.path.join(golden_dir, "per_layer_router_top8.npy")
    weight_path = os.path.join(golden_dir, "per_layer_router_weights.npy")
    if os.path.exists(route_path) and os.path.exists(weight_path):
        routes = np.load(route_path)
        weights = np.load(weight_path)
        same_shape = routes.shape == weights.shape
        add("router_weight_shape_matches_routes", same_shape, f"{routes.shape} vs {weights.shape}")
        if same_shape:
            active = routes >= 0
            active_rows = active.any(axis=-1)
            active_weights = weights[active]
            row_sums = np.where(active_rows, weights.sum(axis=-1), 0.0)
            valid = (
                bool(active_weights.size)
                and np.all(np.isfinite(active_weights))
                and np.all(active_weights >= 0.0)
                and np.all(row_sums[active_rows] > 0.0)
                and np.all(row_sums[active_rows] <= 1.0001)
            )
            add("router_weights_are_probabilities", valid, f"active_rows={int(active_rows.sum())}")

    return checks


def topk_checks(topk: list[list[dict]], case_count: int, min_topk: int) -> list[dict]:
    checks = [{"name": "topk_case_count", "pass": len(topk) == case_count, "detail": str(len(topk))}]
    for i, rows in enumerate(topk):
        finite = bool(rows) and all(np.isfinite(float(row["score"])) for row in rows)
        unique = len({int(row["token_id"]) for row in rows}) == len(rows)
        checks.append({"name": f"topk_row:{i}", "pass": bool(rows) and len(rows) >= min_topk and finite and unique, "detail": str(len(rows))})
    return checks


def first_token_id(tokenizer: Tokenizer, text: str) -> int | None:
    if not text:
        return None
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    return int(ids[0]) if ids else None


def rank_in_topk(rows: list[dict], token_id: int | None) -> int | None:
    if token_id is None:
        return None
    for i, row in enumerate(rows, 1):
        if int(row["token_id"]) == token_id:
            return i
    return None


def rank_limit(kind: str, default: int) -> int:
    if kind in {"raw_completion", "raw_qa", "chat_no_thinking"}:
        return min(default, 50)
    if kind in {"tool", "coding", "multilingual"}:
        return min(default, 200)
    return default


def run(golden_dir: str, local_dir: str, max_target_rank: int, min_topk: int, require_traces: bool = True) -> dict:
    prompts = load_jsonl(os.path.join(golden_dir, "prompts.jsonl"))
    topk = cmp.load_teacher_topk(golden_dir)
    checks = artifact_checks(golden_dir, len(prompts), require_traces)
    checks.extend(topk_checks(topk, len(prompts), min_topk))
    tokenizer = Tokenizer.from_file(os.path.join(local_dir, "tokenizer.json"))
    cases = []
    for prompt, rows in zip(prompts, topk):
        target_id = first_token_id(tokenizer, prompt.get("target", ""))
        target_rank = rank_in_topk(rows, target_id)
        limit = rank_limit(prompt.get("kind", ""), max_target_rank)
        has_target = target_id is not None
        passed = (not has_target) or (target_rank is not None and target_rank <= limit)
        cases.append({
            "name": prompt.get("name", ""),
            "kind": prompt.get("kind", ""),
            "target": prompt.get("target", ""),
            "target_token_id": target_id,
            "target_rank": target_rank,
            "max_target_rank": limit if has_target else None,
            "top_token_id": int(rows[0]["token_id"]),
            "top_score": float(rows[0]["score"]),
            "pass": passed,
        })
    return {
        "kind": "qwen_golden_sanity",
        "golden_dir": golden_dir,
        "local_dir": local_dir,
        "case_count": len(cases),
        "expected_case_count": EXPECTED_CASE_COUNT,
        "case_count_ok": len(cases) == EXPECTED_CASE_COUNT,
        "min_topk": min_topk,
        "require_traces": require_traces,
        "pass": len(cases) == EXPECTED_CASE_COUNT and all(row["pass"] for row in cases) and all(row["pass"] for row in checks),
        "artifact_checks": checks,
        "cases": cases,
    }


def self_test() -> None:
    assert rank_in_topk([{"token_id": 7}], 7) == 1
    assert rank_in_topk([{"token_id": 7}], 8) is None
    assert rank_limit("raw_completion", 1024) == 50
    assert rank_limit("chat_thinking", 1024) == 1024
    assert all(row["pass"] for row in topk_checks([[{"token_id": 7, "score": 1.0}]], 1, 1))
    assert not all(row["pass"] for row in topk_checks([[{"token_id": 7, "score": 1.0}]], 1, 2))
    assert not all(row["pass"] for row in topk_checks([[{"token_id": 7, "score": float("nan")}]], 1, 1))
    with tempfile.TemporaryDirectory() as d:
        np.save(os.path.join(d, "input_ids.npy"), np.zeros((2, 3), dtype=np.int64))
        np.save(os.path.join(d, "attention_mask.npy"), np.ones((2, 3), dtype=np.int64))
        np.save(os.path.join(d, "cache_position.npy"), np.zeros((2, 3), dtype=np.int64))
        np.save(os.path.join(d, "per_layer_router_top8.npy"), np.ones((2, 1, 3, 2), dtype=np.int64))
        np.save(os.path.join(d, "per_layer_router_weights.npy"), np.full((2, 1, 3, 2), 0.5, dtype=np.float32))
        with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump({"model": EXPECTED_MODEL, "case_count": 2, "files": ["input_ids.npy", "forward_input_ids.json"], "auto_class": "image-text"}, f)
        with open(os.path.join(d, "forward_input_ids.json"), "w", encoding="utf-8") as f:
            json.dump({"cases": [{"input_ids": [0, 0, 0]}, {"input_ids": [0, 0, 0]}]}, f)
        checks = artifact_checks(d, 2, require_traces=False)
        assert all(row["pass"] for row in checks)
        checks = artifact_checks(d, 2)
        assert not all(row["pass"] for row in checks)
        np.save(os.path.join(d, "final_hidden_last.npy"), np.zeros((2, 4), dtype=np.float32))
        np.save(os.path.join(d, "per_layer_last_hidden_norms.npy"), np.zeros((2, 1), dtype=np.float32))
        checks = artifact_checks(d, 2)
        assert all(row["pass"] for row in checks)
        with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump({"model": "wrong", "case_count": 2, "files": ["input_ids.npy", "forward_input_ids.json"], "auto_class": "image-text"}, f)
        assert not all(row["pass"] for row in artifact_checks(d, 2, require_traces=False))
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--golden-dir")
    p.add_argument("--local-dir")
    p.add_argument("--max-target-rank", type=int, default=1024)
    p.add_argument("--min-topk", type=int, default=1024)
    p.add_argument("--out")
    p.add_argument("--enforce", action="store_true")
    p.add_argument("--allow-missing-traces", action="store_true")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not args.golden_dir or not args.local_dir:
        p.error("--golden-dir and --local-dir are required unless --self-test is used")
    doc = run(args.golden_dir, args.local_dir, args.max_target_rank, args.min_topk, not args.allow_missing_traces)
    text = json.dumps(doc, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 1 if args.enforce and not doc["pass"] else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
