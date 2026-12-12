#!/usr/bin/env python3
"""Compare full, chunked, and token decode cache behavior for Qwen wrappers."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import qwen_dump_golden_teacher as golden  # noqa: E402


def top_ids(rows: list[dict], n: int) -> set[int]:
    return {int(row["token_id"]) for row in rows[:n]}


def top_overlap(a: list[dict], b: list[dict], n: int) -> float:
    denom = max(1, min(n, len(a), len(b)))
    return len(top_ids(a, denom) & top_ids(b, denom)) / denom


def softmax_map(rows: list[dict], ids: set[int]) -> dict[int, float]:
    scores = {int(row["token_id"]): float(row["score"]) for row in rows if int(row["token_id"]) in ids}
    floor = min(scores.values(), default=0.0) - 50.0
    vals = {i: scores.get(i, floor) for i in ids}
    m = max(vals.values(), default=0.0)
    exps = {i: math.exp(v - m) for i, v in vals.items()}
    z = sum(exps.values()) or 1.0
    return {i: v / z for i, v in exps.items()}


def js_divergence(a: list[dict], b: list[dict], n: int) -> float:
    ids = top_ids(a, n) | top_ids(b, n)
    pa = softmax_map(a, ids)
    pb = softmax_map(b, ids)
    m = {i: 0.5 * (pa[i] + pb[i]) for i in ids}

    def kl(p: dict[int, float], q: dict[int, float]) -> float:
        return sum(p[i] * math.log(max(p[i], 1e-30) / max(q[i], 1e-30)) for i in ids)

    return 0.5 * kl(pa, m) + 0.5 * kl(pb, m)


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a)) or 1.0
    return float(np.linalg.norm(a - b) / denom)


def parse_modes(text: str) -> list[str]:
    modes = [x.strip() for x in text.split(",") if x.strip()]
    allowed = {"full", "chunked", "decode"}
    bad = [x for x in modes if x not in allowed]
    if bad:
        raise ValueError(f"unsupported modes: {bad}")
    return modes


def parse_checks(text: str) -> set[str]:
    checks = {x.strip() for x in text.split(",") if x.strip()}
    allowed = {"hidden", "last_logits", "routes"}
    bad = sorted(checks - allowed)
    if bad:
        raise ValueError(f"unsupported checks: {bad}")
    return checks


def prompt_case_count(prompt_ids_dir: str) -> int:
    input_ids = np.load(os.path.join(prompt_ids_dir, "input_ids.npy"), mmap_mode="r")
    return int(input_ids.shape[0])


def load_prompt_ids(args, case_index: int | None = None) -> list[int]:
    if args.prompt_ids_dir:
        input_ids = np.load(os.path.join(args.prompt_ids_dir, "input_ids.npy"))
        attention_mask = np.load(os.path.join(args.prompt_ids_dir, "attention_mask.npy"))
        return golden.prompt_ids_for_case(input_ids, attention_mask, args.case_index if case_index is None else case_index)

    from transformers import AutoTokenizer

    if not args.prompt:
        raise ValueError("provide --prompt or --prompt-ids-dir")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=not args.no_trust_remote_code)
    return [int(x) for x in tokenizer(args.prompt, add_special_tokens=args.add_special_tokens)["input_ids"]]


def model_device(model) -> Any:
    return golden.model_input_device(model)


def forward_cached(model, ids_t, chunk_ranges: list[tuple[int, int]], dump_traces: bool):
    import torch

    past = None
    outputs = None
    for start, end in chunk_ranges:
        chunk = ids_t[:, start:end]
        attention_mask = torch.ones((1, end), dtype=torch.long, device=ids_t.device)
        cache_position = torch.arange(start, end, dtype=torch.long, device=ids_t.device)
        kwargs = {
            "input_ids": chunk,
            "attention_mask": attention_mask,
            "past_key_values": past,
            "use_cache": True,
            "cache_position": cache_position,
            "return_dict": True,
            "logits_to_keep": 1,
            "output_hidden_states": dump_traces,
            "output_router_logits": dump_traces,
        }
        if past is None:
            kwargs.pop("past_key_values")
        try:
            outputs = model(**kwargs)
        except TypeError:
            kwargs.pop("logits_to_keep", None)
            outputs = model(**kwargs)
        past = outputs.past_key_values
    return outputs


def route_last_token(router_logits_tuple, router_topk: int) -> list[list[int]]:
    import torch

    routes = []
    for layer_logits in router_logits_tuple:
        seq_logits = golden.router_tensor_to_seq(layer_logits)
        k = min(int(router_topk), int(seq_logits.shape[-1]))
        _weights, ids = torch.topk(seq_logits[-1], k=k, dim=-1)
        routes.append([int(x) for x in ids.detach().cpu().tolist()])
    return routes


def tensor_shape(value) -> list[int] | None:
    if value is None:
        return None
    return [int(x) for x in value.shape]


def cache_state_summary(cache) -> dict:
    if cache is None:
        return {"present": False}

    layer_types = list(getattr(cache, "layer_types", []) or [])
    linear_layers = [i for i, kind in enumerate(layer_types) if kind == "linear_attention"]
    attention_layers = [i for i, kind in enumerate(layer_types) if kind == "full_attention"]

    conv_states = list(getattr(cache, "conv_states", []) or [])
    recurrent_states = list(getattr(cache, "recurrent_states", []) or [])
    key_cache = list(getattr(cache, "key_cache", []) or [])
    value_cache = list(getattr(cache, "value_cache", []) or [])

    def present_count(values: list) -> int:
        return sum(value is not None for value in values)

    missing_conv = [i for i in linear_layers if i >= len(conv_states) or conv_states[i] is None]
    missing_recurrent = [i for i in linear_layers if i >= len(recurrent_states) or recurrent_states[i] is None]
    missing_key = [i for i in attention_layers if i >= len(key_cache) or key_cache[i] is None]
    missing_value = [i for i in attention_layers if i >= len(value_cache) or value_cache[i] is None]

    sample_shapes = {}
    for label, values, layers in (
        ("conv", conv_states, linear_layers),
        ("recurrent", recurrent_states, linear_layers),
        ("key", key_cache, attention_layers),
        ("value", value_cache, attention_layers),
    ):
        for layer in layers:
            if layer < len(values) and values[layer] is not None:
                sample_shapes[label] = {"layer": layer, "shape": tensor_shape(values[layer])}
                break

    return {
        "present": True,
        "class": type(cache).__name__,
        "layer_count": len(layer_types) or len(cache) if hasattr(cache, "__len__") else 0,
        "linear_attention_layers": len(linear_layers),
        "full_attention_layers": len(attention_layers),
        "conv_states_present": present_count(conv_states),
        "recurrent_states_present": present_count(recurrent_states),
        "key_cache_present": present_count(key_cache),
        "value_cache_present": present_count(value_cache),
        "missing_linear_conv_layers": missing_conv,
        "missing_linear_recurrent_layers": missing_recurrent,
        "missing_attention_key_layers": missing_key,
        "missing_attention_value_layers": missing_value,
        "hybrid_cache_complete": not missing_conv and not missing_recurrent,
        "attention_cache_complete": not missing_key and not missing_value,
        "sample_shapes": sample_shapes,
    }


def summarize_outputs(outputs, topk: int, checks: set[str], router_topk: int) -> dict:
    logits = outputs.logits[0, -1].detach().float().cpu().numpy().astype(np.float32)
    top_rows, _ids, _scores = golden.top_logits_rows(outputs.logits[0, -1].detach().float().cpu(), topk)
    row = {
        "top_logits": top_rows,
        "top_token_id": top_rows[0]["token_id"],
        "last_logits": logits if "last_logits" in checks else None,
        "cache_state": cache_state_summary(getattr(outputs, "past_key_values", None)),
    }
    if "hidden" in checks and getattr(outputs, "hidden_states", None):
        row["hidden"] = outputs.hidden_states[-1][0, -1].detach().float().cpu().numpy().astype(np.float32)
    else:
        row["hidden"] = None
    if "routes" in checks and getattr(outputs, "router_logits", None):
        row["routes"] = route_last_token(outputs.router_logits, router_topk)
    else:
        row["routes"] = None
    return row


def chunk_ranges(seq_len: int, mode: str, chunk_size: int) -> list[tuple[int, int]]:
    if mode == "full":
        return [(0, seq_len)]
    if mode == "decode":
        return [(i, i + 1) for i in range(seq_len)]
    ranges = []
    start = 0
    while start < seq_len:
        end = min(seq_len, start + chunk_size)
        ranges.append((start, end))
        start = end
    return ranges


def route_overlap(a: list[list[int]] | None, b: list[list[int]] | None) -> dict | None:
    if a is None or b is None:
        return None
    overlaps = []
    top1 = []
    exact = []
    for layer, (ra, rb) in enumerate(zip(a, b)):
        if not ra or not rb:
            continue
        denom = max(1, min(len(ra), len(rb)))
        overlaps.append(len(set(ra) & set(rb)) / denom)
        top1.append(ra[0] == rb[0])
        exact.append(ra == rb[: len(ra)])
    if not overlaps:
        return None
    return {
        "mean_overlap": sum(overlaps) / len(overlaps),
        "min_overlap": min(overlaps),
        "top1_match_rate": sum(top1) / len(top1),
        "exact_match_rate": sum(exact) / len(exact),
        "layer_count": len(overlaps),
    }


def compare_to_full(full: dict, other: dict) -> dict:
    row = {
        "top_match": full["top_token_id"] == other["top_token_id"],
        "top20_overlap": top_overlap(full["top_logits"], other["top_logits"], 20),
        "top256_js": js_divergence(full["top_logits"], other["top_logits"], 256),
    }
    if full["last_logits"] is not None and other["last_logits"] is not None:
        row["last_logits_rel_l2"] = rel_l2(full["last_logits"], other["last_logits"])
        row["last_logits_max_abs"] = float(np.max(np.abs(full["last_logits"] - other["last_logits"])))
    if full["hidden"] is not None and other["hidden"] is not None:
        row["hidden_rel_l2"] = rel_l2(full["hidden"], other["hidden"])
    routes = route_overlap(full["routes"], other["routes"])
    if routes is not None:
        row["route_metrics"] = routes
    return row


def row_pass(row: dict, tolerance: float, min_route_overlap: float) -> bool:
    if not row["top_match"]:
        return False
    if row.get("last_logits_rel_l2", 0.0) > tolerance:
        return False
    if row.get("hidden_rel_l2", 0.0) > tolerance:
        return False
    routes = row.get("route_metrics")
    if routes is not None and routes["min_overlap"] < min_route_overlap:
        return False
    return True


def cache_pass(summaries: dict, require_hybrid_cache: bool) -> bool:
    if not require_hybrid_cache:
        return True
    for row in summaries.values():
        state = row.get("cache_state", {})
        if not state.get("present", False):
            return False
        if not state.get("hybrid_cache_complete", False):
            return False
        if not state.get("attention_cache_complete", False):
            return False
    return True


def run_case(args, model, checks: set[str], modes: list[str], case_index: int) -> dict:
    import torch

    ids = load_prompt_ids(args, case_index)
    device = model_device(model)
    ids_t = torch.tensor([ids], dtype=torch.long, device=device)

    summaries = {}
    with torch.inference_mode():
        for mode in modes:
            golden.reset_wrapper_state(model)
            outputs = forward_cached(
                model,
                ids_t,
                chunk_ranges(len(ids), mode, args.chunk_size),
                dump_traces=bool(checks & {"hidden", "routes"}),
            )
            summaries[mode] = summarize_outputs(outputs, args.topk, checks, args.router_topk)

    comparisons = {
        mode: compare_to_full(summaries["full"], summaries[mode])
        for mode in modes
        if mode != "full"
    }
    for row in comparisons.values():
        row["pass"] = row_pass(row, args.tolerance, args.min_route_overlap)
    state_pass = cache_pass(summaries, args.require_hybrid_cache)

    doc = {
        "kind": "qwen_cache_parity",
        "model": args.model,
        "auto_class": getattr(model, "_qwen_golden_auto_class", "unknown"),
        "prompt_ids_dir": args.prompt_ids_dir,
        "case_index": case_index,
        "prompt_length": len(ids),
        "modes": modes,
        "checks": sorted(checks),
        "chunk_size": args.chunk_size,
        "tolerance": args.tolerance,
        "min_route_overlap": args.min_route_overlap,
        "require_hybrid_cache": args.require_hybrid_cache,
        "cache_pass": state_pass,
        "pass": state_pass and all(row["pass"] for row in comparisons.values()),
        "summaries": {
            mode: {
                "top_token_id": row["top_token_id"],
                "top_logits": row["top_logits"][: min(20, len(row["top_logits"]))],
                "cache_state": row["cache_state"],
            }
            for mode, row in summaries.items()
        },
        "comparisons": comparisons,
    }
    return doc


def run(args) -> dict:
    checks = parse_checks(args.check)
    modes = parse_modes(args.modes)
    if "full" not in modes:
        modes = ["full", *modes]
    if args.all_cases and not args.prompt_ids_dir:
        raise ValueError("--all-cases requires --prompt-ids-dir")

    model = golden.load_model(args)
    model.eval()

    if not args.all_cases:
        return run_case(args, model, checks, modes, args.case_index)

    cases = [run_case(args, model, checks, modes, i) for i in range(prompt_case_count(args.prompt_ids_dir))]
    return {
        "kind": "qwen_cache_parity",
        "model": args.model,
        "auto_class": getattr(model, "_qwen_golden_auto_class", "unknown"),
        "prompt_ids_dir": args.prompt_ids_dir,
        "case_index": "all",
        "case_count": len(cases),
        "modes": modes,
        "checks": sorted(checks),
        "chunk_size": args.chunk_size,
        "tolerance": args.tolerance,
        "min_route_overlap": args.min_route_overlap,
        "require_hybrid_cache": args.require_hybrid_cache,
        "cache_pass": all(row["cache_pass"] for row in cases),
        "pass": all(row["pass"] for row in cases),
        "cases": cases,
    }


def self_test() -> None:
    assert parse_modes("full,chunked,decode") == ["full", "chunked", "decode"]
    assert parse_checks("hidden,last_logits,routes") == {"hidden", "last_logits", "routes"}
    assert chunk_ranges(5, "full", 2) == [(0, 5)]
    assert chunk_ranges(5, "decode", 2) == [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]
    assert chunk_ranges(5, "chunked", 2) == [(0, 2), (2, 4), (4, 5)]
    a = [{"token_id": 1, "score": 3.0}, {"token_id": 2, "score": 2.0}]
    b = [{"token_id": 1, "score": 2.5}, {"token_id": 3, "score": 2.0}]
    assert top_overlap(a, b, 2) == 0.5
    assert js_divergence(a, a, 2) < 1e-12
    routes = route_overlap([[1, 2, 3]], [[1, 4, 3]])
    assert routes is not None and routes["min_overlap"] == 2 / 3
    assert cache_state_summary(None) == {"present": False}

    class FakeCache:
        layer_types = ["linear_attention", "full_attention"]
        conv_states = [np.zeros((1, 2, 3)), None]
        recurrent_states = [np.zeros((1, 2, 4)), None]
        key_cache = [None, np.zeros((1, 1, 5, 8))]
        value_cache = [None, np.zeros((1, 1, 5, 8))]

        def __len__(self):
            return len(self.layer_types)

    state = cache_state_summary(FakeCache())
    assert state["hybrid_cache_complete"] is True
    assert state["attention_cache_complete"] is True
    assert cache_pass({"full": {"cache_state": state}}, True) is True
    with tempfile.TemporaryDirectory() as d:
        np.save(os.path.join(d, "input_ids.npy"), np.zeros((3, 4), dtype=np.int64))
        assert prompt_case_count(d) == 3
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model")
    p.add_argument("--prompt", default="")
    p.add_argument("--prompt-ids-dir", default="")
    p.add_argument("--case-index", type=int, default=0)
    p.add_argument("--all-cases", action="store_true")
    p.add_argument("--modes", default="full,chunked,decode")
    p.add_argument("--check", default="hidden,last_logits,routes")
    p.add_argument("--chunk-size", type=int, default=8)
    p.add_argument("--topk", type=int, default=256)
    p.add_argument("--router-topk", type=int, default=8)
    p.add_argument("--tolerance", type=float, default=1e-3)
    p.add_argument("--min-route-overlap", type=float, default=1.0)
    p.add_argument("--dtype", choices=["auto", "bfloat16", "float16", "float32"], default="auto")
    p.add_argument("--auto-class", choices=["auto", "image-text", "causal"], default="auto")
    p.add_argument("--device-map", default="auto", help="Transformers device_map value, or 'none'.")
    p.add_argument("--attn-implementation", default="")
    p.add_argument("--add-special-tokens", action="store_true")
    p.add_argument("--no-trust-remote-code", action="store_true")
    p.add_argument("--no-require-hybrid-cache", dest="require_hybrid_cache", action="store_false")
    p.add_argument("--out")
    p.add_argument("--enforce", action="store_true")
    p.add_argument("--self-test", action="store_true")
    p.set_defaults(require_hybrid_cache=True)
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not args.model:
        p.error("--model is required unless --self-test is used")
    doc = run(args)
    text = json.dumps(doc, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 1 if args.enforce and not doc["pass"] else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
