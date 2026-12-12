#!/usr/bin/env python3
"""Check local Qwen mixer full-prefix vs token cached parity."""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(__file__))
import qwen_sparse_prefix_trace as qwen  # noqa: E402


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(a).clamp_min(1e-12))


def conv1d_step(raw: torch.Tensor, tail: torch.Tensor, weight: torch.Tensor, kernel: int) -> tuple[torch.Tensor, torch.Tensor]:
    if tail.shape[0] < kernel - 1:
        tail = torch.cat((torch.zeros(kernel - 1 - tail.shape[0], raw.shape[-1]), tail), dim=0)
    window = torch.cat((tail, raw), dim=0)[-kernel:]
    out = (window.T * weight).sum(dim=1, keepdim=True).T
    new_tail = torch.cat((tail, raw), dim=0)[-(kernel - 1):]
    return out, new_tail


def gated_delta_step(query, key, value, g, beta, state):
    heads, k_dim = query.shape
    if state is None:
        state = torch.zeros(heads, k_dim, value.shape[-1])
    query = qwen.l2norm(query) * (1.0 / (k_dim ** 0.5))
    key = qwen.l2norm(key)
    state = state * g.exp().reshape(heads, 1, 1)
    kv_mem = (state * key.unsqueeze(-1)).sum(dim=-2)
    delta = (value - kv_mem) * beta.reshape(heads, 1)
    state = state + key.unsqueeze(-1) * delta.unsqueeze(-2)
    return (state * query.unsqueeze(-1)).sum(dim=-2), state


def linear_step(local_dir: str, index: dict, cfg: dict, layer_idx: int, x: torch.Tensor, state: dict | None) -> tuple[torch.Tensor, dict]:
    text = cfg["text_config"]
    eps = text["rms_norm_eps"]
    layer = f"language_model.model.layers.{layer_idx}"
    hidden = qwen.rms_norm(x, qwen.tensor(local_dir, index, layer + ".input_layernorm.weight"), eps)

    raw = qwen.qlinear(local_dir, index, cfg, layer + ".linear_attn.in_proj_qkv", hidden)
    weight = qwen.tensor(local_dir, index, layer + ".linear_attn.conv1d.weight").float().squeeze(-1)
    conv_tail = torch.empty(0, raw.shape[-1]) if state is None else state["conv_tail"]
    qkv, conv_tail = conv1d_step(raw, conv_tail, weight, text["linear_conv_kernel_dim"])
    qkv = F.silu(qkv)

    key_dim = text["linear_key_head_dim"] * text["linear_num_key_heads"]
    value_dim = text["linear_value_head_dim"] * text["linear_num_value_heads"]
    query, key, value = torch.split(qkv, [key_dim, key_dim, value_dim], dim=-1)
    query = query.reshape(1, text["linear_num_key_heads"], text["linear_key_head_dim"])
    key = key.reshape(1, text["linear_num_key_heads"], text["linear_key_head_dim"])
    value = value.reshape(1, text["linear_num_value_heads"], text["linear_value_head_dim"])
    rep = text["linear_num_value_heads"] // text["linear_num_key_heads"]
    if rep > 1:
        query = query.repeat_interleave(rep, dim=1)
        key = key.repeat_interleave(rep, dim=1)

    z = qwen.qlinear(local_dir, index, cfg, layer + ".linear_attn.in_proj_z", hidden).reshape(
        1, text["linear_num_value_heads"], text["linear_value_head_dim"]
    )
    beta = qwen.qlinear(local_dir, index, cfg, layer + ".linear_attn.in_proj_b", hidden).sigmoid()
    a = qwen.qlinear(local_dir, index, cfg, layer + ".linear_attn.in_proj_a", hidden)
    g = -qwen.tensor(local_dir, index, layer + ".linear_attn.A_log").float().exp() * F.softplus(
        a.float() + qwen.tensor(local_dir, index, layer + ".linear_attn.dt_bias").float()
    )

    core, recurrent = gated_delta_step(query[0], key[0], value[0], g[0], beta[0], None if state is None else state["recurrent"])
    core = qwen.rms_norm_gated(
        core.reshape(-1, text["linear_value_head_dim"]),
        z.reshape(-1, text["linear_value_head_dim"]),
        qwen.tensor(local_dir, index, layer + ".linear_attn.norm.weight").float(),
        eps,
    ).reshape(1, value_dim)
    return x + qwen.qlinear(local_dir, index, cfg, layer + ".linear_attn.out_proj", core), {"conv_tail": conv_tail, "recurrent": recurrent}


def attention_step(local_dir: str, index: dict, cfg: dict, layer_idx: int, x: torch.Tensor, position: int, state: dict | None) -> tuple[torch.Tensor, dict]:
    text = cfg["text_config"]
    layer = f"language_model.model.layers.{layer_idx}"
    hidden = qwen.rms_norm(x, qwen.tensor(local_dir, index, layer + ".input_layernorm.weight"), text["rms_norm_eps"])
    head_dim = text["head_dim"]
    n_heads = text["num_attention_heads"]
    n_kv = text["num_key_value_heads"]
    n_rep = n_heads // n_kv

    q_gate = qwen.qlinear(local_dir, index, cfg, layer + ".self_attn.q_proj", hidden).reshape(1, n_heads, head_dim * 2)
    query, gate = torch.chunk(q_gate, 2, dim=-1)
    key = qwen.qlinear(local_dir, index, cfg, layer + ".self_attn.k_proj", hidden).reshape(1, n_kv, head_dim)
    value = qwen.qlinear(local_dir, index, cfg, layer + ".self_attn.v_proj", hidden).reshape(1, n_kv, head_dim)
    query = qwen.rms_norm(query, qwen.tensor(local_dir, index, layer + ".self_attn.q_norm.weight"), text["rms_norm_eps"])
    key = qwen.rms_norm(key, qwen.tensor(local_dir, index, layer + ".self_attn.k_norm.weight"), text["rms_norm_eps"])
    query, key = qwen.apply_rope(query, key, *qwen.rope_cos_sin(text, [position]))
    key = key[:, :, None, :].expand(1, n_kv, n_rep, head_dim).reshape(1, n_heads, head_dim)
    value = value[:, :, None, :].expand(1, n_kv, n_rep, head_dim).reshape(1, n_heads, head_dim)
    past_k = torch.empty(0, n_heads, head_dim) if state is None else state["key"]
    past_v = torch.empty(0, n_heads, head_dim) if state is None else state["value"]
    all_k = torch.cat((past_k, key), dim=0)
    all_v = torch.cat((past_v, value), dim=0)

    scores = torch.einsum("thd,shd->hts", query, all_k) * (head_dim ** -0.5)
    attn = torch.softmax(scores.float(), dim=-1)
    out = torch.einsum("hts,shd->thd", attn, all_v).reshape(1, n_heads * head_dim)
    out = out * torch.sigmoid(gate.reshape(1, n_heads * head_dim))
    return x + qwen.qlinear(local_dir, index, cfg, layer + ".self_attn.o_proj", out), {"key": all_k, "value": all_v}


def cached_mixer(local_dir: str, index: dict, cfg: dict, layer: int, x: torch.Tensor, positions: list[int]) -> torch.Tensor:
    state = None
    rows = []
    layer_type = cfg["text_config"]["layer_types"][layer]
    for i, position in enumerate(positions):
        if layer_type == "linear_attention":
            out, state = linear_step(local_dir, index, cfg, layer, x[i : i + 1], state)
        elif layer_type == "full_attention":
            out, state = attention_step(local_dir, index, cfg, layer, x[i : i + 1], position, state)
        else:
            raise ValueError(f"unsupported layer type {layer_type}")
        rows.append(out[0])
    return torch.stack(rows, dim=0)


def run(local_dir: str, prompt: str, last_tokens: int, layers: list[int], rmsnorm_mode: str, tolerance: float) -> dict:
    qwen.patch_rms_norm(rmsnorm_mode)
    cfg = qwen.load_json(os.path.join(local_dir, "config.json"))
    index = qwen.load_json(os.path.join(local_dir, "model.safetensors.index.json"))
    enc = Tokenizer.from_file(os.path.join(local_dir, "tokenizer.json")).encode(prompt)
    token_ids = enc.ids[-last_tokens:]
    positions = list(range(len(enc.ids) - len(token_ids), len(enc.ids)))
    x = qwen.embed(local_dir, index, cfg, token_ids)
    rows = []
    for layer in layers:
        layer_type = cfg["text_config"]["layer_types"][layer]
        full = qwen.linear_mixer(local_dir, index, cfg, layer, x) if layer_type == "linear_attention" else qwen.full_attention_mixer(local_dir, index, cfg, layer, x, positions)
        cached = cached_mixer(local_dir, index, cfg, layer, x, positions)
        delta = (full - cached).abs()
        rows.append({
            "layer": layer,
            "layer_type": layer_type,
            "rel_l2": rel_l2(full, cached),
            "max_abs": float(delta.max()),
            "pass": rel_l2(full, cached) <= tolerance,
        })
    return {
        "kind": "qwen_mixer_cache_parity",
        "prompt": prompt,
        "last_tokens": last_tokens,
        "layers": rows,
        "tolerance": tolerance,
        "rmsnorm_mode": rmsnorm_mode,
        "pass": all(row["pass"] for row in rows),
    }


def parse_layers(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip()]


def self_test() -> None:
    raw = torch.arange(10, dtype=torch.float32).reshape(5, 2)
    weight = torch.tensor([[0.25, 0.5, 1.0], [1.0, -1.0, 0.5]])
    full = F.conv1d(raw.T.unsqueeze(0), weight.unsqueeze(1), padding=2, groups=2)[:, :, :5].squeeze(0).T
    tail = torch.empty(0, 2)
    rows = []
    for row in raw:
        out, tail = conv1d_step(row.reshape(1, 2), tail, weight, 3)
        rows.append(out[0])
    assert torch.allclose(torch.stack(rows), full)
    assert parse_layers("0, 3") == [0, 3]
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir")
    p.add_argument("--prompt", default="The capital of France is")
    p.add_argument("--last-tokens", type=int, default=8)
    p.add_argument("--layers", default="0,3")
    p.add_argument("--rmsnorm-mode", choices=("hf-offset", "plain"), default="plain")
    p.add_argument("--tolerance", type=float, default=1e-5)
    p.add_argument("--out")
    p.add_argument("--enforce", action="store_true")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not args.local_dir:
        p.error("--local-dir is required unless --self-test is used")
    doc = run(args.local_dir, args.prompt, args.last_tokens, parse_layers(args.layers), args.rmsnorm_mode, args.tolerance)
    text = json.dumps(doc, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 1 if args.enforce and not doc["pass"] else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
