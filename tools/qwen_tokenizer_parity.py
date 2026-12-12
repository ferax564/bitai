#!/usr/bin/env python3
"""Compare local raw tokenizer IDs against the official prompt-ID package."""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from tokenizers import Tokenizer


def active_ids(input_ids: np.ndarray, attention_mask: np.ndarray, row: int) -> list[int]:
    return [int(x) for x in input_ids[row][attention_mask[row].astype(bool)].tolist()]


def run(prompt_ids_dir: str, local_dir: str) -> dict:
    prompt_tokens = json.load(open(os.path.join(prompt_ids_dir, "prompt_tokens.json"), "r", encoding="utf-8"))
    input_ids = np.load(os.path.join(prompt_ids_dir, "input_ids.npy"))
    attention_mask = np.load(os.path.join(prompt_ids_dir, "attention_mask.npy"))
    tok = Tokenizer.from_file(os.path.join(local_dir, "tokenizer.json"))

    cases = []
    for i, row in enumerate(prompt_tokens):
        official = active_ids(input_ids, attention_mask, i)
        default_ids = tok.encode(row["prompt"]).ids
        no_special_ids = tok.encode(row["prompt"], add_special_tokens=False).ids
        cases.append({
            "name": row.get("name", ""),
            "official_len": len(official),
            "raw_default_len": len(default_ids),
            "raw_no_special_len": len(no_special_ids),
            "raw_default_match": official == default_ids,
            "raw_no_special_match": official == no_special_ids,
        })
    return {
        "kind": "qwen_tokenizer_parity",
        "prompt_ids_dir": prompt_ids_dir,
        "local_dir": local_dir,
        "case_count": len(cases),
        "pass": all(row["raw_default_match"] and row["raw_no_special_match"] for row in cases),
        "cases": cases,
    }


def self_test() -> None:
    ids = np.array([[0, 1, 2], [3, 4, 0]])
    mask = np.array([[0, 1, 1], [1, 1, 0]])
    assert active_ids(ids, mask, 0) == [1, 2]
    assert active_ids(ids, mask, 1) == [3, 4]
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--prompt-ids-dir", default="docs/plans/qwen3.6-golden-prompt-ids")
    p.add_argument("--local-dir")
    p.add_argument("--out")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not args.local_dir:
        manifest = json.load(open(os.path.join(args.prompt_ids_dir, "manifest.json"), "r", encoding="utf-8"))
        args.local_dir = manifest["local_dir"]
    doc = run(args.prompt_ids_dir, args.local_dir)
    text = json.dumps(doc, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0 if doc["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
