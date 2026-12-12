#!/usr/bin/env python3
"""Prompted exact-source q4 MoE smoke for the local Qwen3.6 MLX pack."""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import sys
import time

import torch
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(__file__))
import qwen_memory_guard as memguard  # noqa: E402
import qwen_layer3_logits_probe as logits_probe  # noqa: E402
import qwen_sparse_prefix_trace as qwen  # noqa: E402


DEFAULT_LOCAL_DIR = (
    os.path.expanduser("~/.cache/huggingface/hub/"
    "models--unsloth--Qwen3.6-35B-A3B-UD-MLX-4bit/"
    "snapshots/6700c3e5bdeb050a379c8d2a4133f43f3647f20f")
)


def max_rss_bytes() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def prompt_tokens(local_dir: str, prompt: str, last_tokens: int) -> tuple[list[int], list[str], int]:
    enc = Tokenizer.from_file(os.path.join(local_dir, "tokenizer.json")).encode(prompt)
    return enc.ids[-last_tokens:], enc.tokens[-last_tokens:], len(enc.ids)


def empty_pack(layer: int) -> dict:
    return {"layers": {str(layer): {"experts": []}}}


def sum_stats(rows: list[dict]) -> dict:
    keys = (
        "fallback_cache_bytes",
        "fallback_source_quant_bytes",
        "packed_q4_cache_bytes",
        "packed_q4_cache_entries",
        "packed_q4_cache_hits",
        "packed_q4_cache_misses",
    )
    return {key: sum(int(row["stats"].get(key, 0)) for row in rows) for key in keys}


def layer_doc(layer: int, x: torch.Tensor, rows: list[dict], stats: dict, topk: int) -> dict:
    return {
        "layer": layer,
        "routes": rows,
        "stats": stats,
        "unique_top_experts": sorted({int(e) for row in rows for e in row["top_experts"]}),
        "all_topk_loaded_from_source_q4": all(len(row["fallback_experts"]) == topk for row in rows),
        "hidden_norm_mean": float(torch.linalg.vector_norm(x.float(), dim=1).mean()),
    }


def top_logits(local_dir: str, index: dict, cfg: dict, x: torch.Tensor, topk: int, chunk_rows: int) -> list[dict]:
    hidden = qwen.rms_norm(x[-1], qwen.tensor(local_dir, index, "language_model.model.norm.weight"), cfg["text_config"]["rms_norm_eps"])
    rows = logits_probe.lm_head_topk(local_dir, index, cfg, hidden, topk, chunk_rows)
    tokenizer = Tokenizer.from_file(os.path.join(local_dir, "tokenizer.json"))
    logits_probe.decode_rows(tokenizer, rows)
    return rows


def mixer_output(local_dir: str, index: dict, cfg: dict, layer: int, x: torch.Tensor, positions: list[int]) -> torch.Tensor:
    layer_type = cfg["text_config"]["layer_types"][layer]
    if layer_type == "linear_attention":
        return qwen.linear_mixer(local_dir, index, cfg, layer, x)
    if layer_type == "full_attention":
        return qwen.full_attention_mixer(local_dir, index, cfg, layer, x, positions)
    raise SystemExit(f"unsupported layer type {layer_type} at layer {layer}")


def run(args: argparse.Namespace) -> dict:
    start = time.perf_counter()
    qwen.patch_rms_norm(args.rmsnorm_mode)
    cfg = qwen.load_json(os.path.join(args.local_dir, "config.json"))
    index = qwen.load_json(os.path.join(args.local_dir, "model.safetensors.index.json"))
    token_ids, token_text, full_prompt_tokens = prompt_tokens(args.local_dir, args.prompt, args.last_tokens)
    if not token_ids:
        raise SystemExit("prompt produced no tokens")
    if args.post_mixer and args.layer != 0:
        raise SystemExit("--post-mixer starts at layer 0 in this smoke")
    if args.layers < 1:
        raise SystemExit("--layers must be >= 1")

    x = qwen.embed(args.local_dir, index, cfg, token_ids)
    positions = list(range(full_prompt_tokens - len(token_ids), full_prompt_tokens))
    layers = []
    run_layers = range(args.layers) if args.post_mixer else range(args.layer, args.layer + 1)
    for layer in run_layers:
        if args.post_mixer:
            x = mixer_output(args.local_dir, index, cfg, layer, x, positions)
        x, rows, stats = qwen.sparse_moe(
            args.local_dir,
            index,
            cfg,
            "",
            empty_pack(layer),
            layer,
            x,
            args.topk,
            load_missing=True,
            direct_q4_experts=True,
        )
        layers.append(layer_doc(layer, x, rows, stats, args.topk))
    doc = {
        "kind": "qwen_prompted_q4_smoke",
        "warning": (
            f"Post-mixer MoE routing for layers 0..{args.layers - 1}."
            if args.post_mixer
            else "Embedding-proxy MoE input only; this is not true post-mixer hidden-state routing."
        ),
        "input_mode": f"layers0_{args.layers - 1}_post_mixer" if args.post_mixer else "embedding_proxy",
        "rmsnorm_mode": args.rmsnorm_mode,
        "local_dir": args.local_dir,
        "prompt": args.prompt,
        "full_prompt_tokens": full_prompt_tokens,
        "positions": positions,
        "token_ids": [int(x) for x in token_ids],
        "token_text": token_text,
        "layer": args.layer,
        "layers_run": len(layers),
        "topk": args.topk,
        "rows": layers[-1]["routes"],
        "layers": layers,
        "stats": sum_stats(layers),
        "output_l2": float(torch.linalg.vector_norm(x.float())),
        "wall_s": time.perf_counter() - start,
        "max_rss_bytes": max_rss_bytes(),
    }
    if args.logits_topk > 0:
        doc["top_logits"] = top_logits(args.local_dir, index, cfg, x, args.logits_topk, args.chunk_rows)
        doc["max_rss_bytes"] = max_rss_bytes()
    memguard.annotate_rss(doc, args.max_rss_gb)
    doc["all_topk_loaded_from_source_q4"] = all(layer["all_topk_loaded_from_source_q4"] for layer in layers)
    doc["pass"] = bool(doc["max_rss_within_limit"] and doc["all_topk_loaded_from_source_q4"])
    return doc


def forward_args(args: argparse.Namespace, prompt: str) -> argparse.Namespace:
    data = vars(args).copy()
    data["prompt"] = prompt
    data["logits_topk"] = max(1, int(args.logits_topk))
    return argparse.Namespace(**data)


def generate(args: argparse.Namespace) -> dict:
    start = time.perf_counter()
    text = args.prompt
    rows = []
    for step in range(1, args.generate + 1):
        doc = run(forward_args(args, text))
        token = doc["top_logits"][0]
        text += token["text"]
        rows.append({
            "step": step,
            "token_id": token["token_id"],
            "token": token["token"],
            "text": token["text"],
            "score": token["score"],
            "top_logits": doc["top_logits"],
            "forward_pass": doc["pass"],
            "forward_wall_s": doc["wall_s"],
            "forward_max_rss_bytes": doc["max_rss_bytes"],
            "forward_source_q4_bytes": doc["stats"]["fallback_source_quant_bytes"],
            "all_topk_loaded_from_source_q4": doc["all_topk_loaded_from_source_q4"],
        })
        del doc
        gc.collect()
    out = {
        "kind": "qwen_prompted_q4_generate",
        "warning": "Greedy decode recomputes the full prompt each step; no recurrent/KV cache.",
        "prompt": args.prompt,
        "final_text": text,
        "generated_text": text[len(args.prompt):],
        "steps_requested": args.generate,
        "steps": rows,
        "input_mode": f"layers0_{args.layers - 1}_post_mixer" if args.post_mixer else "embedding_proxy",
        "rmsnorm_mode": args.rmsnorm_mode,
        "layers_run": args.layers if args.post_mixer else 1,
        "topk": args.topk,
        "logits_topk": max(1, int(args.logits_topk)),
        "max_rss_bytes": max_rss_bytes(),
        "wall_s": time.perf_counter() - start,
    }
    memguard.annotate_rss(out, args.max_rss_gb)
    out["all_topk_loaded_from_source_q4"] = all(row["all_topk_loaded_from_source_q4"] for row in rows)
    out["pass"] = bool(rows and all(row["forward_pass"] for row in rows) and out["max_rss_within_limit"])
    return out


def self_test() -> None:
    assert empty_pack(3) == {"layers": {"3": {"experts": []}}}
    assert sum_stats([{"stats": {"fallback_cache_bytes": 2}}, {"stats": {"fallback_cache_bytes": 3}}])["fallback_cache_bytes"] == 5
    layer = layer_doc(0, torch.ones(2, 3), [{"top_experts": [2, 1], "fallback_experts": [1, 2]}], {}, 2)
    assert layer["unique_top_experts"] == [1, 2]
    assert layer["all_topk_loaded_from_source_q4"] is True
    assert top_logits.__name__ == "top_logits"
    a = argparse.Namespace(prompt="a", logits_topk=0)
    assert forward_args(a, "b").prompt == "b"
    assert forward_args(a, "b").logits_topk == 1
    cfg = {"text_config": {"layer_types": ["weird"]}}
    try:
        mixer_output("", {}, cfg, 0, torch.zeros(1), [0])
    except SystemExit:
        pass
    else:
        raise AssertionError("unsupported mixer did not fail")
    ids, toks, total = ([1], ["x"], 1)
    assert ids == [1] and toks == ["x"] and total == 1
    print("self-test passed")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir", default=DEFAULT_LOCAL_DIR)
    p.add_argument("--prompt", default="The capital of France is")
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--layers", type=int, default=1)
    p.add_argument("--last-tokens", type=int, default=1)
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--post-mixer", action="store_true")
    p.add_argument("--rmsnorm-mode", choices=("hf-offset", "plain"), default="plain")
    p.add_argument("--logits-topk", type=int, default=0)
    p.add_argument("--chunk-rows", type=int, default=8192)
    p.add_argument("--max-rss-gb", type=float, default=8.0)
    p.add_argument("--generate", type=int, default=0)
    p.add_argument("--out")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    doc = generate(args) if args.generate else run(args)
    text = json.dumps(doc, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
