#!/usr/bin/env python3
"""Classify top logits as special/control/plain tokenizer outputs."""

from __future__ import annotations

import argparse
import json
import os
import sys

from tokenizers import Tokenizer


def tokenizer_special_ids(local_dir: str) -> set[int]:
    tok = Tokenizer.from_file(os.path.join(local_dir, "tokenizer.json"))
    return {int(i) for i, t in tok.get_added_tokens_decoder().items() if t.special}


def is_control_token(token: str) -> bool:
    return token.startswith("<|") and token.endswith("|>")


def load_logits(path: str) -> list[dict]:
    data = json.load(open(path, "r", encoding="utf-8"))
    if "top_logits" in data:
        return data["top_logits"]
    if "cases" in data:
        row = data["cases"][0]
        if "top_logits" in row:
            return row["top_logits"]
    raise ValueError("expected JSON with top_logits")


def run(local_dir: str, logits_json: str) -> dict:
    special = tokenizer_special_ids(local_dir)
    rows = []
    for i, row in enumerate(load_logits(logits_json), 1):
        token = row.get("token") or ""
        token_id = int(row["token_id"])
        rows.append({
            "rank": i,
            "token_id": token_id,
            "token": token,
            "text": row.get("text", ""),
            "score": float(row["score"]),
            "is_special": token_id in special,
            "is_control_token": is_control_token(token),
        })
    return {
        "kind": "qwen_output_token_policy",
        "logits_json": logits_json,
        "local_dir": local_dir,
        "top_token": rows[0] if rows else None,
        "special_in_topk": sum(1 for row in rows if row["is_special"]),
        "control_in_topk": sum(1 for row in rows if row["is_control_token"]),
        "plain_in_topk": sum(1 for row in rows if not row["is_special"] and not row["is_control_token"]),
        "rows": rows,
    }


def self_test() -> None:
    assert is_control_token("<|im_end|>")
    assert not is_control_token("Paris")
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir")
    p.add_argument("--logits-json")
    p.add_argument("--out")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not args.local_dir or not args.logits_json:
        p.error("--local-dir and --logits-json are required unless --self-test is used")
    doc = run(args.local_dir, args.logits_json)
    text = json.dumps(doc, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
