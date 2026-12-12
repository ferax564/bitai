#!/usr/bin/env python3
"""Probe Qwen3.6 source logits with alternate RMSNorm weight conventions."""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(__file__))
import qwen_layer3_logits_probe as probe  # noqa: E402
import qwen_sparse_prefix_trace as qwen  # noqa: E402


ORIGINAL_RMS_NORM = qwen.rms_norm


def hf_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps) * (1.0 + weight.float())


def plain_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps) * weight.float()


def patch_rms_norm(mode: str) -> None:
    qwen.rms_norm = ORIGINAL_RMS_NORM
    if mode == "hf-offset":
        return
    qwen.rms_norm = plain_rms_norm


def prompt_from_args(args: argparse.Namespace) -> str:
    route = qwen.load_json(args.route_replay) if args.route_replay else {}
    prompt = args.prompt or route.get("prompt")
    if not prompt:
        raise SystemExit("--prompt or --route-replay with prompt is required")
    return prompt


def run(args: argparse.Namespace) -> dict:
    patch_rms_norm(args.mode)
    prompt = prompt_from_args(args)
    result = probe.run(
        local_dir=args.local_dir,
        pack_dir=args.pack,
        prompt=prompt,
        last_tokens=args.last_tokens,
        layers=args.layers,
        router_topk=args.router_topk,
        logits_topk=args.logits_topk,
        chunk_rows=args.chunk_rows,
        source_top8=True,
        source_prompt_cache_k=0,
        source_prompt_cache_layers="",
        trace_logit_lens_layers="",
        trace_logit_lens_stages=False,
        trace_moe_contrib_layer=-1,
        source_drop_last_token_expert="",
        score_texts_arg=[args.target],
        compare_embed_head=False,
        compare_normalized_head=False,
    )
    target_row = result["scored_texts"][0]["tokens"][0]
    return {
        "kind": "qwen_rmsnorm_mode_probe",
        "mode": args.mode,
        "baseline_artifact": args.baseline_artifact,
        "prompt": prompt,
        "target": args.target,
        "layers": args.layers,
        "router_topk": args.router_topk,
        "final_hidden_norm": result["final_hidden_norm"],
        "target_row": target_row,
        "top_logits": result["top_logits"],
    }


def score_final(args: argparse.Namespace, cfg: dict, index: dict, hidden: torch.Tensor, final_mode: str) -> dict:
    norm_weight = qwen.tensor(args.local_dir, index, "language_model.model.norm.weight")
    norm = plain_rms_norm if final_mode == "plain" else hf_rms_norm
    final = norm(hidden, norm_weight, cfg["text_config"]["rms_norm_eps"])
    tokenizer = Tokenizer.from_file(os.path.join(args.local_dir, "tokenizer.json"))
    top = probe.lm_head_topk(args.local_dir, index, cfg, final, args.logits_topk, args.chunk_rows)
    probe.decode_rows(tokenizer, top)
    target_row = probe.score_texts(args.local_dir, index, cfg, tokenizer, "language_model.lm_head", final, [args.target], args.chunk_rows)[0]["tokens"][0]
    return {
        "final_hidden_norm": float(torch.linalg.vector_norm(final)),
        "target_row": target_row,
        "top_logits": top,
    }


def source_hidden_with_mode(args: argparse.Namespace, prompt: str, layer_mode: str) -> tuple[dict, dict, torch.Tensor]:
    patch_rms_norm(layer_mode)
    cfg, index, _tokens, hidden, _layers, _traces, _norms = probe.source_hidden(
        args.local_dir,
        prompt,
        args.last_tokens,
        args.layers,
        args.router_topk,
    )
    return cfg, index, hidden


def run_ablation(args: argparse.Namespace) -> dict:
    prompt = prompt_from_args(args)
    rows = []
    for layer_mode in ("hf-offset", "plain"):
        cfg, index, hidden = source_hidden_with_mode(args, prompt, layer_mode)
        for final_mode in ("hf-offset", "plain"):
            row = score_final(args, cfg, index, hidden, final_mode)
            row["layer_rmsnorm_mode"] = layer_mode
            row["final_rmsnorm_mode"] = final_mode
            rows.append(row)
    return {
        "kind": "qwen_rmsnorm_ablation_probe",
        "prompt": prompt,
        "target": args.target,
        "layers": args.layers,
        "router_topk": args.router_topk,
        "rows": rows,
    }


def self_test() -> None:
    x = torch.tensor([[3.0, 4.0]])
    w = torch.tensor([2.0, 2.0])
    patch_rms_norm("plain")
    y = qwen.rms_norm(x, w, 1e-6)
    assert y.shape == x.shape
    assert float(y[0, 0]) > 1.0
    assert torch.allclose(plain_rms_norm(x, w, 1e-6), y)
    assert float(hf_rms_norm(x, w, 1e-6)[0, 0]) > float(y[0, 0])
    patch_rms_norm("hf-offset")
    assert qwen.rms_norm is ORIGINAL_RMS_NORM
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir")
    p.add_argument("--pack", default="generated_packs/qwen3.6-k192-rolling-routed")
    p.add_argument("--route-replay", default="docs/plans/qwen3.6-chat-exact-route-replay-plan.json")
    p.add_argument("--prompt", default="")
    p.add_argument("--target", default=" Paris")
    p.add_argument("--mode", choices=("hf-offset", "plain"), default="plain")
    p.add_argument("--last-tokens", type=int, default=64)
    p.add_argument("--layers", type=int, default=40)
    p.add_argument("--router-topk", type=int, default=8)
    p.add_argument("--logits-topk", type=int, default=20)
    p.add_argument("--chunk-rows", type=int, default=8192)
    p.add_argument("--baseline-artifact", default="docs/plans/qwen3.6-current-source-status.json")
    p.add_argument("--ablate", action="store_true")
    p.add_argument("--out")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not args.local_dir:
        p.error("--local-dir is required unless --self-test is used")
    doc = run_ablation(args) if args.ablate else run(args)
    text = json.dumps(doc, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
