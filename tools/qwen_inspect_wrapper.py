#!/usr/bin/env python3
"""Inspect Qwen wrapper-level config and output-head wiring without loading weights."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def bool_text(value: bool) -> str:
    return "true" if value else "false"


def parse_bool(text: str) -> bool:
    if text.lower() in ("1", "true", "yes"):
        return True
    if text.lower() in ("0", "false", "no"):
        return False
    raise ValueError(f"expected true/false, got {text!r}")


def weight_keys(local_dir: str) -> list[str]:
    path = os.path.join(local_dir, "model.safetensors.index.json")
    if not os.path.exists(path):
        return []
    data = load_json(path)
    return sorted(data.get("weight_map", data).keys())


def inspect(local_dir: str) -> dict:
    cfg = load_json(os.path.join(local_dir, "config.json"))
    text = cfg.get("text_config", {})
    keys = weight_keys(local_dir)
    lm_head_keys = [k for k in keys if k.endswith("lm_head.weight") or ".lm_head." in k]
    embed_keys = [k for k in keys if ".embed_tokens." in k or k.endswith("embed_tokens.weight")]
    return {
        "kind": "qwen_wrapper_inspection",
        "local_dir": local_dir,
        "architectures": cfg.get("architectures", []),
        "model_type": cfg.get("model_type"),
        "tie_word_embeddings": bool(cfg.get("tie_word_embeddings", text.get("tie_word_embeddings", False))),
        "text_config": {
            "vocab_size": text.get("vocab_size", cfg.get("vocab_size")),
            "hidden_size": text.get("hidden_size"),
            "num_hidden_layers": text.get("num_hidden_layers"),
            "num_experts": text.get("num_experts"),
            "num_experts_per_tok": text.get("num_experts_per_tok"),
            "num_shared_experts": text.get("num_shared_experts"),
        },
        "root_lm_head_present": bool(lm_head_keys),
        "lm_head_keys": lm_head_keys,
        "embed_keys": embed_keys,
    }


def check_expectations(args, doc: dict) -> list[str]:
    errors = []
    if args.expect_architecture and args.expect_architecture not in doc["architectures"]:
        errors.append(f"architecture {doc['architectures']} != expected {args.expect_architecture}")
    if args.expect_tie_word_embeddings:
        expected = parse_bool(args.expect_tie_word_embeddings)
        if doc["tie_word_embeddings"] != expected:
            errors.append(
                f"tie_word_embeddings {bool_text(doc['tie_word_embeddings'])} != expected {bool_text(expected)}"
            )
    if args.expect_root_lm_head:
        expected = parse_bool(args.expect_root_lm_head)
        if doc["root_lm_head_present"] != expected:
            errors.append(f"root_lm_head_present {bool_text(doc['root_lm_head_present'])} != expected {bool_text(expected)}")
    return errors


def self_test() -> None:
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "architectures": ["Qwen3_5MoeForConditionalGeneration"],
                    "model_type": "qwen3_5_moe",
                    "tie_word_embeddings": False,
                    "text_config": {"vocab_size": 248320, "hidden_size": 2048},
                },
                f,
            )
        with open(os.path.join(d, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "weight_map": {
                        "language_model.lm_head.weight": "a.safetensors",
                        "language_model.model.embed_tokens.weight": "a.safetensors",
                    }
                },
                f,
            )
        doc = inspect(d)
        assert doc["architectures"] == ["Qwen3_5MoeForConditionalGeneration"]
        assert doc["tie_word_embeddings"] is False
        assert doc["root_lm_head_present"] is True
        assert doc["lm_head_keys"] == ["language_model.lm_head.weight"]
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir")
    p.add_argument("--expect-architecture", default="")
    p.add_argument("--expect-tie-word-embeddings", default="")
    p.add_argument("--expect-root-lm-head", default="")
    p.add_argument("--out", default="")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not args.local_dir:
        p.error("--local-dir is required unless --self-test is used")

    doc = inspect(args.local_dir)
    errors = check_expectations(args, doc)
    doc["pass"] = not errors
    doc["errors"] = errors
    text = json.dumps(doc, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
