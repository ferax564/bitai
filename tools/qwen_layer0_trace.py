#!/usr/bin/env python3
"""Short-context true layer-0 route trace for Qwen3.6 MLX.

Runs layer 0 through the real Gated DeltaNet token mixer, then traces the MoE
router on the post-attention hidden state. This is the first true hidden-state
router trace; it still stops before computing the full layer output.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer


def load_json(path: str) -> dict:
    with open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"))


def tensor_path(local_dir: str, index: dict, name: str) -> str:
    return os.path.join(local_dir, index["weight_map"][name])


def tensor(local_dir: str, index: dict, name: str) -> torch.Tensor:
    with safe_open(tensor_path(local_dir, index, name), framework="pt", device="cpu") as f:
        return f.get_tensor(name)


def row(local_dir: str, index: dict, name: str, i: int) -> torch.Tensor:
    with safe_open(tensor_path(local_dir, index, name), framework="pt", device="cpu") as f:
        return f.get_slice(name)[i]


def unpack_u32(values: torch.Tensor, bits: int) -> torch.Tensor:
    values = values.to(torch.int64).reshape(-1)
    mask = (1 << bits) - 1
    per_word = 32 // bits
    shifts = torch.arange(0, 32, bits, dtype=torch.int64)
    return ((values[:, None] >> shifts[:per_word]) & mask).reshape(-1).float()


def dequant_matrix(q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, bits: int, group: int) -> torch.Tensor:
    rows, groups = scales.shape
    codes = unpack_u32(q, bits)[: rows * groups * group]
    codes = codes.reshape(rows, groups, group)
    return (codes * scales.float()[:, :, None] + biases.float()[:, :, None]).reshape(rows, groups * group)


def dequant_row(q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, bits: int, group: int) -> torch.Tensor:
    return dequant_matrix(q.unsqueeze(0), scales.unsqueeze(0), biases.unsqueeze(0), bits, group).reshape(-1)


def qlinear(local_dir: str, index: dict, cfg: dict, prefix: str, x: torch.Tensor) -> torch.Tensor:
    qcfg = cfg["quantization"][prefix]
    w = dequant_matrix(
        tensor(local_dir, index, prefix + ".weight"),
        tensor(local_dir, index, prefix + ".scales"),
        tensor(local_dir, index, prefix + ".biases"),
        qcfg["bits"],
        qcfg["group_size"],
    )
    return x.float() @ w.T


def embed(local_dir: str, index: dict, cfg: dict, token_ids: list[int]) -> torch.Tensor:
    qcfg = cfg["quantization"]["language_model.model.embed_tokens"]
    rows = []
    for tid in token_ids:
        rows.append(
            dequant_row(
                row(local_dir, index, "language_model.model.embed_tokens.weight", tid),
                row(local_dir, index, "language_model.model.embed_tokens.scales", tid),
                row(local_dir, index, "language_model.model.embed_tokens.biases", tid),
                qcfg["bits"],
                qcfg["group_size"],
            )
        )
    return torch.stack(rows, dim=0)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps) * (1.0 + weight.float())


def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def gated_delta_recurrent(query, key, value, g, beta):
    # Shapes after input: [T, H, Dk/Dv], g/beta [T, H]
    t_len, heads, k_dim = query.shape
    v_dim = value.shape[-1]
    state = torch.zeros(heads, k_dim, v_dim)
    out = []
    scale = 1.0 / math.sqrt(k_dim)
    query = l2norm(query) * scale
    key = l2norm(key)
    for t in range(t_len):
        q_t = query[t]
        k_t = key[t]
        v_t = value[t]
        g_t = g[t].exp().reshape(heads, 1, 1)
        beta_t = beta[t].reshape(heads, 1)
        state = state * g_t
        kv_mem = (state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        out.append((state * q_t.unsqueeze(-1)).sum(dim=-2))
    return torch.stack(out, dim=0)


def layer0_mixer(local_dir: str, index: dict, cfg: dict, x: torch.Tensor) -> torch.Tensor:
    text = cfg["text_config"]
    eps = text["rms_norm_eps"]
    layer = "language_model.model.layers.0"
    hidden = rms_norm(x, tensor(local_dir, index, layer + ".input_layernorm.weight"), eps)

    qkv = qlinear(local_dir, index, cfg, layer + ".linear_attn.in_proj_qkv", hidden).T.unsqueeze(0)
    conv_w = tensor(local_dir, index, layer + ".linear_attn.conv1d.weight").float().squeeze(-1).unsqueeze(1)
    qkv = F.silu(F.conv1d(qkv, conv_w, padding=text["linear_conv_kernel_dim"] - 1, groups=qkv.shape[1])[:, :, : hidden.shape[0]])
    qkv = qkv.squeeze(0).T

    key_dim = text["linear_key_head_dim"] * text["linear_num_key_heads"]
    value_dim = text["linear_value_head_dim"] * text["linear_num_value_heads"]
    query, key, value = torch.split(qkv, [key_dim, key_dim, value_dim], dim=-1)
    query = query.reshape(hidden.shape[0], text["linear_num_key_heads"], text["linear_key_head_dim"])
    key = key.reshape(hidden.shape[0], text["linear_num_key_heads"], text["linear_key_head_dim"])
    value = value.reshape(hidden.shape[0], text["linear_num_value_heads"], text["linear_value_head_dim"])

    if text["linear_num_value_heads"] // text["linear_num_key_heads"] > 1:
        rep = text["linear_num_value_heads"] // text["linear_num_key_heads"]
        query = query.repeat_interleave(rep, dim=1)
        key = key.repeat_interleave(rep, dim=1)

    z = qlinear(local_dir, index, cfg, layer + ".linear_attn.in_proj_z", hidden).reshape(
        hidden.shape[0], text["linear_num_value_heads"], text["linear_value_head_dim"]
    )
    b = qlinear(local_dir, index, cfg, layer + ".linear_attn.in_proj_b", hidden).sigmoid()
    a = qlinear(local_dir, index, cfg, layer + ".linear_attn.in_proj_a", hidden)
    a_log = tensor(local_dir, index, layer + ".linear_attn.A_log").float()
    dt_bias = tensor(local_dir, index, layer + ".linear_attn.dt_bias").float()
    g = -a_log.exp() * F.softplus(a.float() + dt_bias)

    core = gated_delta_recurrent(query, key, value, g, b)
    norm_w = tensor(local_dir, index, layer + ".linear_attn.norm.weight").float()
    core = rms_norm(core.reshape(-1, text["linear_value_head_dim"]), norm_w, eps)
    core = core * F.silu(z.reshape(-1, text["linear_value_head_dim"]))
    core = core.reshape(hidden.shape[0], value_dim)
    mixed = qlinear(local_dir, index, cfg, layer + ".linear_attn.out_proj", core)
    return x + mixed


def trace(local_dir: str, pack_dir: str, prompt: str, last_tokens: int, topk: int) -> dict:
    cfg = load_json(os.path.join(local_dir, "config.json"))
    text = cfg["text_config"]
    index = load_json(os.path.join(local_dir, "model.safetensors.index.json"))
    manifest = load_json(os.path.join(pack_dir, "routed-pack-manifest.json"))
    kept = set(manifest["layers"]["0"]["experts"])
    tokenizer = Tokenizer.from_file(os.path.join(local_dir, "tokenizer.json"))
    enc = tokenizer.encode(prompt)
    token_ids = enc.ids[-last_tokens:]
    token_text = enc.tokens[-last_tokens:]
    x = embed(local_dir, index, cfg, token_ids)
    post_attn = layer0_mixer(local_dir, index, cfg, x)
    mlp_input = rms_norm(post_attn, tensor(local_dir, index, "language_model.model.layers.0.post_attention_layernorm.weight"), text["rms_norm_eps"])
    router = tensor(local_dir, index, "language_model.model.layers.0.mlp.gate.weight").float()
    logits = mlp_input @ router.T
    top = torch.topk(logits, topk, dim=1)
    probs = torch.softmax(top.values.float(), dim=1)
    rows = []
    hits = 0
    mass = 0.0
    for pos, (tid, tok, experts, p) in enumerate(zip(token_ids, token_text, top.indices.tolist(), probs.tolist())):
        kept_flags = [e in kept for e in experts]
        hits += int(kept_flags[0])
        mass += sum(prob for e, prob in zip(experts, p) if e in kept)
        rows.append({
            "pos": pos,
            "token_id": int(tid),
            "token": tok,
            "top_experts": [int(e) for e in experts],
            "top_probs": [float(x) for x in p],
            "kept_in_topk": [int(e) for e in experts if e in kept],
            "top1_in_keep": kept_flags[0],
        })
    return {
        "warning": "True layer-0 token mixer and router only; later layers and logits are not run.",
        "layer": 0,
        "tokens": len(rows),
        "top1_keep_rate": hits / max(1, len(rows)),
        "avg_topk_mass_in_keep": mass / max(1, len(rows)),
        "rows": rows,
    }


def self_test() -> None:
    packed = torch.tensor([0x76543210], dtype=torch.uint32)
    assert unpack_u32(packed, 4).tolist() == list(range(8))
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir")
    p.add_argument("--pack", default="generated_packs/qwen3.6-k32-prompt-proxy-routed")
    p.add_argument("--prompt")
    p.add_argument("--last-tokens", type=int, default=8)
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not args.local_dir or not args.prompt:
        p.error("--local-dir and --prompt are required unless --self-test is used")
    print(json.dumps(trace(args.local_dir, args.pack, args.prompt, args.last_tokens, args.topk), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
