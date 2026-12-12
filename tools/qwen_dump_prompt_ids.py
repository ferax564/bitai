#!/usr/bin/env python3
"""Dump exact Qwen prompt token IDs for a golden teacher run."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import numpy as np
from transformers import AutoTokenizer


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def prompt_text(row: dict, tokenizer, enable_thinking: bool) -> str:
    if "messages" in row:
        return tokenizer.apply_chat_template(
            row["messages"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    return row["prompt"]


def pad_rows(rows: list[list[int]], pad_id: int, padding_side: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    max_len = max(len(row) for row in rows)
    ids = np.full((len(rows), max_len), pad_id, dtype=np.int64)
    mask = np.zeros((len(rows), max_len), dtype=np.int64)
    pos = np.full((len(rows), max_len), -1, dtype=np.int64)
    for i, row in enumerate(rows):
        n = len(row)
        start = max_len - n if padding_side == "left" else 0
        ids[i, start : start + n] = row
        mask[i, start : start + n] = 1
        pos[i, start : start + n] = np.arange(n, dtype=np.int64)
    return ids, mask, pos


def run(local_dir: str, prompt_set: str, out_dir: str, enable_thinking: bool, add_special_tokens: bool) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=True)
    rows = load_jsonl(prompt_set)
    prompts = [prompt_text(row, tokenizer, enable_thinking) for row in rows]
    encs = [tokenizer(p, add_special_tokens=add_special_tokens) for p in prompts]
    token_ids = [[int(x) for x in enc["input_ids"]] for enc in encs]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    input_ids, attention_mask, cache_position = pad_rows(token_ids, pad_id, tokenizer.padding_side)
    lengths = np.array([len(row) for row in token_ids], dtype=np.int64)

    np.save(os.path.join(out_dir, "input_ids.npy"), input_ids)
    np.save(os.path.join(out_dir, "attention_mask.npy"), attention_mask)
    np.save(os.path.join(out_dir, "cache_position.npy"), cache_position)
    np.save(os.path.join(out_dir, "lengths.npy"), lengths)
    shutil.copyfile(prompt_set, os.path.join(out_dir, "prompts.jsonl"))

    token_dump = []
    for row, prompt, ids in zip(rows, prompts, token_ids):
        token_dump.append({
            "name": row.get("name", ""),
            "kind": row.get("kind", ""),
            "target": row.get("target", ""),
            "prompt": prompt,
            "length": len(ids),
            "ids": ids,
            "tokens": tokenizer.convert_ids_to_tokens(ids),
        })
    with open(os.path.join(out_dir, "prompt_tokens.json"), "w", encoding="utf-8") as f:
        json.dump(token_dump, f, indent=2, sort_keys=True)
        f.write("\n")

    manifest = {
        "kind": "qwen_prompt_id_dump",
        "local_dir": local_dir,
        "prompt_set": prompt_set,
        "out_dir": out_dir,
        "case_count": len(rows),
        "padding_side": tokenizer.padding_side,
        "pad_token_id": pad_id,
        "add_special_tokens": add_special_tokens,
        "enable_thinking_for_messages": enable_thinking,
        "max_length": int(input_ids.shape[1]),
        "lengths": lengths.tolist(),
        "files": [
            "prompts.jsonl",
            "input_ids.npy",
            "attention_mask.npy",
            "cache_position.npy",
            "lengths.npy",
            "prompt_tokens.json",
        ],
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    return manifest


def self_test() -> None:
    ids, mask, pos = pad_rows([[1, 2], [3]], 0, "left")
    assert ids.tolist() == [[1, 2], [0, 3]]
    assert mask.tolist() == [[1, 1], [0, 1]]
    assert pos.tolist() == [[0, 1], [-1, 0]]
    ids, _mask, pos = pad_rows([[1], [2, 3]], 0, "right")
    assert ids.tolist() == [[1, 0], [2, 3]]
    assert pos.tolist() == [[0, -1], [0, 1]]
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir")
    p.add_argument("--prompt-set", default="docs/plans/qwen3.6-golden-prompts.jsonl")
    p.add_argument("--out-dir", default="docs/plans/qwen3.6-golden-prompt-ids")
    p.add_argument("--official", action="store_true", help="Document that AutoTokenizer.from_pretrained is used.")
    p.add_argument("--enable-thinking", action="store_true", help="Only applies to rows with messages.")
    p.add_argument("--add-special-tokens", action="store_true")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not args.local_dir:
        p.error("--local-dir is required unless --self-test is used")
    manifest = run(args.local_dir, args.prompt_set, args.out_dir, args.enable_thinking, args.add_special_tokens)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
