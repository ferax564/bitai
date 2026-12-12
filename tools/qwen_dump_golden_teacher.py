#!/usr/bin/env python3
"""Dump wrapper-level Qwen golden-teacher logits from an official runtime.

Run this on a machine that can load the official BF16/FP8/quantized checkpoint.
It consumes the exact prompt-ID package created by qwen_dump_prompt_ids.py and
does not depend on the local manual MLX/source-top8 execution path.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from typing import Any

import numpy as np


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def prompt_ids_for_case(input_ids: np.ndarray, attention_mask: np.ndarray, case_idx: int) -> list[int]:
    row = input_ids[case_idx]
    mask = attention_mask[case_idx].astype(bool)
    return [int(x) for x in row[mask]]


def copy_prompt_arrays(prompt_ids_dir: str, out_dir: str, max_cases: int) -> list[str]:
    files = []
    for name in ("input_ids.npy", "attention_mask.npy", "cache_position.npy", "lengths.npy"):
        src = os.path.join(prompt_ids_dir, name)
        if not os.path.exists(src):
            continue
        arr = np.load(src)
        if max_cases:
            arr = arr[:max_cases]
        np.save(os.path.join(out_dir, name), arr)
        files.append(name)

    cache_path = os.path.join(prompt_ids_dir, "cache_position.npy")
    if os.path.exists(cache_path):
        position_ids = np.load(cache_path)
        if max_cases:
            position_ids = position_ids[:max_cases]
        np.save(os.path.join(out_dir, "position_ids.npy"), position_ids)
        files.append("position_ids.npy")
    return files


def parse_torch_dtype(name: str):
    if name == "auto":
        return "auto"
    import torch

    table = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if name not in table:
        raise ValueError(f"unsupported dtype {name!r}")
    return table[name]


def model_input_device(model) -> Any:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return None


def reset_wrapper_state(model) -> None:
    target = getattr(model, "model", None)
    if target is not None and hasattr(target, "rope_deltas"):
        target.rope_deltas = None


def select_auto_class(auto_class: str, architectures: list[str] | None) -> str:
    if auto_class != "auto":
        return auto_class
    if any("ForConditionalGeneration" in arch for arch in architectures or []):
        return "image-text"
    return "causal"


def load_model(args):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    trust_remote_code = not args.no_trust_remote_code
    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=trust_remote_code)
    selected = select_auto_class(getattr(args, "auto_class", "auto"), getattr(cfg, "architectures", []))
    model_cls = AutoModelForImageTextToText if selected == "image-text" else AutoModelForCausalLM
    kwargs = {
        "config": cfg,
        "trust_remote_code": trust_remote_code,
        "torch_dtype": parse_torch_dtype(args.dtype),
        "low_cpu_mem_usage": True,
    }
    if args.device_map != "none":
        kwargs["device_map"] = args.device_map
    if args.attn_implementation:
        kwargs["attn_implementation"] = args.attn_implementation
    model = model_cls.from_pretrained(args.model, **kwargs)
    model._qwen_golden_auto_class = selected
    return model


def forward_model(model, input_ids, attention_mask, dump_traces: bool):
    kwargs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "use_cache": False,
        "return_dict": True,
        "logits_to_keep": 1,
        "output_hidden_states": dump_traces,
        "output_router_logits": dump_traces,
    }
    try:
        return model(**kwargs)
    except TypeError:
        kwargs.pop("logits_to_keep", None)
        return model(**kwargs)


def top_logits_rows(logits, topk: int) -> tuple[list[dict], np.ndarray, np.ndarray]:
    import torch

    topk = min(int(topk), int(logits.numel()))
    values, ids = torch.topk(logits.float(), k=topk)
    ids_np = ids.detach().cpu().numpy().astype(np.int64)
    scores_np = values.detach().cpu().numpy().astype(np.float32)
    rows = [
        {"token_id": int(tok), "score": float(score)}
        for tok, score in zip(ids_np.tolist(), scores_np.tolist())
    ]
    return rows, ids_np, scores_np


def router_tensor_to_seq(router_logits) -> Any:
    t = router_logits.detach().float().cpu()
    if t.ndim == 3:
        if t.shape[0] != 1:
            raise ValueError(f"expected batch size 1 for router logits, got shape {tuple(t.shape)}")
        return t[0]
    if t.ndim == 2:
        return t
    raise ValueError(f"unsupported router logits shape {tuple(t.shape)}")


def router_topk_trace(router_logits_tuple, router_topk: int, normalize: bool) -> tuple[np.ndarray, np.ndarray]:
    import torch

    ids_by_layer = []
    weights_by_layer = []
    for layer_logits in router_logits_tuple:
        seq_logits = router_tensor_to_seq(layer_logits)
        k = min(int(router_topk), int(seq_logits.shape[-1]))
        probs = torch.softmax(seq_logits.float(), dim=-1)
        weights, ids = torch.topk(probs, k=k, dim=-1)
        if normalize:
            denom = weights.sum(dim=-1, keepdim=True).clamp_min(1e-30)
            weights = weights / denom
        ids_by_layer.append(ids.numpy().astype(np.int64))
        weights_by_layer.append(weights.numpy().astype(np.float32))
    return np.stack(ids_by_layer, axis=0), np.stack(weights_by_layer, axis=0)


def pad_router_traces(
    traces: list[tuple[np.ndarray, np.ndarray] | None],
    case_count: int,
    max_len: int,
    router_topk: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    present = [trace for trace in traces if trace is not None]
    if not present:
        return None, None
    layers = max(trace[0].shape[0] for trace in present)
    ids_out = np.full((case_count, layers, max_len, router_topk), -1, dtype=np.int64)
    weights_out = np.zeros((case_count, layers, max_len, router_topk), dtype=np.float32)
    for case_idx, trace in enumerate(traces):
        if trace is None:
            continue
        ids, weights = trace
        layer_n, seq_n, k_n = ids.shape
        ids_out[case_idx, :layer_n, :seq_n, :k_n] = ids
        weights_out[case_idx, :layer_n, :seq_n, :k_n] = weights
    return ids_out, weights_out


def missing_trace_outputs(case_count: int, final_hidden_rows: list, norm_rows: list, router_traces: list) -> list[str]:
    missing = []
    if len(final_hidden_rows) != case_count:
        missing.append("final_hidden_last.npy")
    if len(norm_rows) != case_count:
        missing.append("per_layer_last_hidden_norms.npy")
    if len(router_traces) != case_count or any(trace is None for trace in router_traces):
        missing.extend(["per_layer_router_top8.npy", "per_layer_router_weights.npy"])
    return missing


def run(args) -> dict:
    import torch

    os.makedirs(args.out_dir, exist_ok=True)
    prompts_path = os.path.join(args.prompt_ids_dir, "prompts.jsonl")
    prompts = load_jsonl(prompts_path)
    if args.max_cases:
        prompts = prompts[: args.max_cases]

    input_ids_np = np.load(os.path.join(args.prompt_ids_dir, "input_ids.npy"))
    attention_mask_np = np.load(os.path.join(args.prompt_ids_dir, "attention_mask.npy"))
    if args.max_cases:
        input_ids_np = input_ids_np[: args.max_cases]
        attention_mask_np = attention_mask_np[: args.max_cases]
    if len(prompts) != input_ids_np.shape[0]:
        raise ValueError(f"prompt count {len(prompts)} != input row count {input_ids_np.shape[0]}")

    shutil.copyfile(prompts_path, os.path.join(args.out_dir, "prompts.jsonl"))
    prompt_array_files = copy_prompt_arrays(args.prompt_ids_dir, args.out_dir, args.max_cases)
    model = load_model(args)
    model.eval()
    device = model_input_device(model)

    case_docs = []
    top_ids = []
    top_scores = []
    forward_rows = []
    final_hidden_rows = []
    norm_rows = []
    router_traces = []
    started = time.time()

    with torch.inference_mode():
        for case_idx, prompt in enumerate(prompts):
            ids = prompt_ids_for_case(input_ids_np, attention_mask_np, case_idx)
            forward_rows.append({
                "name": prompt.get("name", ""),
                "length": len(ids),
                "input_ids": ids,
            })
            ids_t = torch.tensor([ids], dtype=torch.long, device=device)
            mask_t = torch.ones_like(ids_t, dtype=torch.long, device=device)
            reset_wrapper_state(model)
            outputs = forward_model(model, ids_t, mask_t, args.dump_traces)
            logits = outputs.logits[0, -1]
            rows, ids_np, scores_np = top_logits_rows(logits, args.topk)
            top_ids.append(ids_np)
            top_scores.append(scores_np)

            case = {
                "name": prompt.get("name", ""),
                "kind": prompt.get("kind", ""),
                "target": prompt.get("target", ""),
                "prompt_length": len(ids),
                "top_logits": rows,
            }

            if args.dump_traces and getattr(outputs, "hidden_states", None):
                hidden_last = outputs.hidden_states[-1][0, -1].detach().float().cpu().numpy().astype(np.float32)
                final_hidden_rows.append(hidden_last)
                norms = [
                    float(state[0, -1].detach().float().norm().cpu())
                    for state in outputs.hidden_states
                ]
                norm_rows.append(norms)

            if args.dump_traces and getattr(outputs, "router_logits", None):
                router_traces.append(
                    router_topk_trace(outputs.router_logits, args.router_topk, args.normalize_router_weights)
                )
            elif args.dump_traces:
                router_traces.append(None)

            case_docs.append(case)
            print(f"dumped case {case_idx + 1}/{len(prompts)}: {case['name']}", file=sys.stderr)

    if args.dump_traces:
        missing = missing_trace_outputs(len(case_docs), final_hidden_rows, norm_rows, router_traces)
        if missing:
            raise RuntimeError("official runtime did not return required traces: " + ", ".join(missing))

    doc = {
        "kind": "qwen_golden_teacher_topk",
        "model": args.model,
        "prompt_ids_dir": args.prompt_ids_dir,
        "topk": args.topk,
        "case_count": len(case_docs),
        "dump_traces": args.dump_traces,
        "cases": case_docs,
    }
    with open(os.path.join(args.out_dir, "final_logits_top1024.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
        f.write("\n")
    with open(os.path.join(args.out_dir, "forward_input_ids.json"), "w", encoding="utf-8") as f:
        json.dump({"kind": "qwen_forward_input_ids", "cases": forward_rows}, f, indent=2, sort_keys=True)
        f.write("\n")

    top_ids_np = np.stack(top_ids, axis=0)
    top_scores_np = np.stack(top_scores, axis=0)
    pair_np = np.stack([top_ids_np.astype(np.float64), top_scores_np.astype(np.float64)], axis=-1)
    np.save(os.path.join(args.out_dir, "final_logits_top1024.npy"), pair_np)
    np.save(os.path.join(args.out_dir, "final_logits_top1024_token_ids.npy"), top_ids_np)
    np.save(os.path.join(args.out_dir, "final_logits_top1024_scores.npy"), top_scores_np)

    files = [
        "prompts.jsonl",
        "final_logits_top1024.json",
        "final_logits_top1024.npy",
        "final_logits_top1024_token_ids.npy",
        "final_logits_top1024_scores.npy",
        "forward_input_ids.json",
        *prompt_array_files,
    ]
    if final_hidden_rows:
        np.save(os.path.join(args.out_dir, "final_hidden_last.npy"), np.stack(final_hidden_rows, axis=0))
        files.append("final_hidden_last.npy")
    if norm_rows:
        np.save(os.path.join(args.out_dir, "per_layer_last_hidden_norms.npy"), np.asarray(norm_rows, dtype=np.float32))
        files.append("per_layer_last_hidden_norms.npy")
    if router_traces:
        router_ids, router_weights = pad_router_traces(
            router_traces,
            case_count=len(case_docs),
            max_len=int(input_ids_np.shape[1]),
            router_topk=args.router_topk,
        )
        if router_ids is not None and router_weights is not None:
            np.save(os.path.join(args.out_dir, "per_layer_router_top8.npy"), router_ids)
            np.save(os.path.join(args.out_dir, "per_layer_router_weights.npy"), router_weights)
            files.extend(["per_layer_router_top8.npy", "per_layer_router_weights.npy"])

    manifest = {
        "kind": "qwen_golden_teacher_dump",
        "model": args.model,
        "auto_class": getattr(model, "_qwen_golden_auto_class", "unknown"),
        "prompt_ids_dir": args.prompt_ids_dir,
        "out_dir": args.out_dir,
        "dtype": args.dtype,
        "device_map": args.device_map,
        "attn_implementation": args.attn_implementation,
        "topk": args.topk,
        "router_topk": args.router_topk,
        "case_count": len(case_docs),
        "dump_traces": args.dump_traces,
        "forward_input_convention": "unpadded input_ids selected from copied input_ids.npy by copied attention_mask.npy; forward attention_mask is all ones",
        "trace_scope": "all_prompt_tokens_for_router_last_token_for_hidden_norms",
        "elapsed_seconds": time.time() - started,
        "files": files,
    }
    with open(os.path.join(args.out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    return manifest


def self_test() -> None:
    ids = np.array([[0, 10, 11], [12, 13, 0]], dtype=np.int64)
    mask = np.array([[0, 1, 1], [1, 1, 0]], dtype=np.int64)
    assert prompt_ids_for_case(ids, mask, 0) == [10, 11]
    assert prompt_ids_for_case(ids, mask, 1) == [12, 13]
    traces = [
        (
            np.array([[[1, 2], [3, 4]]], dtype=np.int64),
            np.array([[[0.7, 0.3], [0.6, 0.4]]], dtype=np.float32),
        ),
        None,
    ]
    routed_ids, routed_weights = pad_router_traces(traces, 2, 3, 2)
    assert routed_ids is not None and routed_weights is not None
    assert routed_ids.shape == (2, 1, 3, 2)
    assert routed_ids[0, 0, 1, 1] == 4
    assert routed_ids[1, 0, 0, 0] == -1
    assert missing_trace_outputs(2, [1, 2], [1, 2], traces) == ["per_layer_router_top8.npy", "per_layer_router_weights.npy"]
    assert missing_trace_outputs(1, [1], [1], [traces[0]]) == []
    import torch

    route_ids, route_weights = router_topk_trace((torch.tensor([[[0.0, 1.0, 2.0]]]),), 2, True)
    assert route_ids.tolist() == [[[2, 1]]]
    assert abs(float(route_weights.sum()) - 1.0) < 1e-6
    _route_ids, raw_weights = router_topk_trace((torch.tensor([[[0.0, 1.0, 2.0]]]),), 2, False)
    assert 0.0 < float(raw_weights.sum()) < 1.0
    assert select_auto_class("auto", ["Qwen3_5MoeForConditionalGeneration"]) == "image-text"
    assert select_auto_class("auto", ["Qwen3_5MoeForCausalLM"]) == "causal"
    assert select_auto_class("causal", ["Qwen3_5MoeForConditionalGeneration"]) == "causal"
    class Wrapper:
        rope_deltas = 1

    class Model:
        model = Wrapper()

    fake = Model()
    reset_wrapper_state(fake)
    assert fake.model.rope_deltas is None
    import tempfile

    with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as dst:
        np.save(os.path.join(src, "input_ids.npy"), ids)
        np.save(os.path.join(src, "attention_mask.npy"), mask)
        np.save(os.path.join(src, "cache_position.npy"), np.array([[0, 1, 2], [0, 1, -1]], dtype=np.int64))
        files = copy_prompt_arrays(src, dst, 1)
        assert "input_ids.npy" in files
        assert "position_ids.npy" in files
        assert np.load(os.path.join(dst, "input_ids.npy")).shape == (1, 3)
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", help="Official model id or local path, for example Qwen/Qwen3.6-35B-A3B.")
    p.add_argument("--prompt-ids-dir", default="docs/plans/qwen3.6-golden-prompt-ids")
    p.add_argument("--out-dir", default="golden/qwen3.6-official")
    p.add_argument("--topk", type=int, default=1024)
    p.add_argument("--router-topk", type=int, default=8)
    p.add_argument("--dtype", choices=["auto", "bfloat16", "float16", "float32"], default="auto")
    p.add_argument("--auto-class", choices=["auto", "image-text", "causal"], default="auto")
    p.add_argument("--device-map", default="auto", help="Transformers device_map value, or 'none'.")
    p.add_argument("--attn-implementation", default="")
    p.add_argument("--max-cases", type=int, default=0)
    p.add_argument("--dump-traces", action="store_true", help="Also dump hidden norms and router top-k traces.")
    p.add_argument("--no-normalize-router-weights", dest="normalize_router_weights", action="store_false")
    p.add_argument("--no-trust-remote-code", action="store_true")
    p.add_argument("--self-test", action="store_true")
    p.set_defaults(normalize_router_weights=True)
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not args.model:
        p.error("--model is required unless --self-test is used")
    manifest = run(args)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
