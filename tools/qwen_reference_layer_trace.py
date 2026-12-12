#!/usr/bin/env python3
"""Compare local Qwen3.6 source runner against Transformers one layer at a time."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys

import torch
from tokenizers import Tokenizer
from transformers import AutoConfig
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as ref

sys.path.insert(0, os.path.dirname(__file__))
import qwen_layer3_logits_probe as logits_probe  # noqa: E402
import qwen_sparse_prefix_trace as qwen  # noqa: E402
import qwen_true_prefix_route_plan as true_route  # noqa: E402


def deq(local_dir: str, index: dict, cfg: dict, name: str) -> torch.Tensor:
    qcfg = cfg["quantization"][name]
    return qwen.dequant_matrix(
        qwen.tensor(local_dir, index, name + ".weight"),
        qwen.tensor(local_dir, index, name + ".scales"),
        qwen.tensor(local_dir, index, name + ".biases"),
        qcfg["bits"],
        qcfg["group_size"],
    )


def copy_moe(local_dir: str, index: dict, cfg: dict, module, prefix: str) -> None:
    text = cfg["text_config"]
    with torch.no_grad():
        module.mlp.gate.weight.copy_(qwen.tensor(local_dir, index, prefix + ".mlp.gate.weight").float())
        for expert in range(text["num_experts"]):
            mats = {}
            for proj in qwen.PROJS:
                name = f"{prefix}.mlp.switch_mlp.{proj}"
                qcfg = cfg["quantization"][name]
                mats[proj] = qwen.dequant_matrix(
                    qwen.row(local_dir, index, name + ".weight", expert),
                    qwen.row(local_dir, index, name + ".scales", expert),
                    qwen.row(local_dir, index, name + ".biases", expert),
                    qcfg["bits"],
                    qcfg["group_size"],
                )
            module.mlp.experts.gate_up_proj[expert].copy_(torch.cat((mats["gate_proj"], mats["up_proj"]), dim=0))
            module.mlp.experts.down_proj[expert].copy_(mats["down_proj"])
        for proj in qwen.PROJS:
            getattr(module.mlp.shared_expert, proj).weight.copy_(deq(local_dir, index, cfg, f"{prefix}.mlp.shared_expert.{proj}"))
        module.mlp.shared_expert_gate.weight.copy_(qwen.tensor(local_dir, index, prefix + ".mlp.shared_expert_gate.weight").float())


def load_ref_layer(local_dir: str, index: dict, cfg: dict, hf_cfg, layer: int):
    prefix = f"language_model.model.layers.{layer}"
    module = ref.Qwen3_5MoeDecoderLayer(hf_cfg, layer).eval()
    with torch.no_grad():
        module.input_layernorm.weight.copy_(qwen.tensor(local_dir, index, prefix + ".input_layernorm.weight").float())
        module.post_attention_layernorm.weight.copy_(qwen.tensor(local_dir, index, prefix + ".post_attention_layernorm.weight").float())
        if cfg["text_config"]["layer_types"][layer] == "linear_attention":
            for proj in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"):
                getattr(module.linear_attn, proj).weight.copy_(deq(local_dir, index, cfg, f"{prefix}.linear_attn.{proj}"))
            module.linear_attn.dt_bias.copy_(qwen.tensor(local_dir, index, prefix + ".linear_attn.dt_bias").float())
            module.linear_attn.A_log.copy_(qwen.tensor(local_dir, index, prefix + ".linear_attn.A_log").float())
            conv = qwen.tensor(local_dir, index, prefix + ".linear_attn.conv1d.weight").float().squeeze(-1).unsqueeze(1)
            module.linear_attn.conv1d.weight.copy_(conv)
            module.linear_attn.norm.weight.copy_(qwen.tensor(local_dir, index, prefix + ".linear_attn.norm.weight").float())
        else:
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                getattr(module.self_attn, proj).weight.copy_(deq(local_dir, index, cfg, f"{prefix}.self_attn.{proj}"))
            module.self_attn.q_norm.weight.copy_(qwen.tensor(local_dir, index, prefix + ".self_attn.q_norm.weight").float())
            module.self_attn.k_norm.weight.copy_(qwen.tensor(local_dir, index, prefix + ".self_attn.k_norm.weight").float())
    copy_moe(local_dir, index, cfg, module, prefix)
    return module


def causal_mask(length: int) -> torch.Tensor:
    keep = torch.tril(torch.ones(length, length, dtype=torch.bool))
    return torch.zeros(1, 1, length, length).masked_fill(~keep.reshape(1, 1, length, length), torch.finfo(torch.float32).min)


def local_step(local_dir: str, index: dict, cfg: dict, layer: int, x: torch.Tensor, positions: list[int], topk: int) -> torch.Tensor:
    text = cfg["text_config"]
    if text["layer_types"][layer] == "linear_attention":
        x = qwen.linear_mixer(local_dir, index, cfg, layer, x)
    else:
        x = qwen.full_attention_mixer(local_dir, index, cfg, layer, x, positions)
    stats = {
        layer: {
            "mass": torch.zeros(text["num_experts"], dtype=torch.float64),
            "freq": torch.zeros(text["num_experts"], dtype=torch.int64),
            "weighted_out_norm": torch.zeros(text["num_experts"], dtype=torch.float64),
            "routes": [],
        }
    }
    return true_route.source_moe(local_dir, index, cfg, layer, x, topk, stats)[0]


def run(local_dir: str, prompt: str, last_tokens: int, layers: int, topk: int, logits_topk: int, chunk_rows: int) -> dict:
    torch.set_grad_enabled(False)
    cfg = qwen.load_json(os.path.join(local_dir, "config.json"))
    text = cfg["text_config"]
    index = qwen.load_json(os.path.join(local_dir, "model.safetensors.index.json"))
    hf_cfg = AutoConfig.from_pretrained(local_dir, trust_remote_code=True).text_config
    tokenizer = Tokenizer.from_file(os.path.join(local_dir, "tokenizer.json"))

    enc = tokenizer.encode(prompt)
    token_ids = enc.ids[-last_tokens:]
    positions = list(range(len(enc.ids) - len(token_ids), len(enc.ids)))
    local_x = qwen.embed(local_dir, index, cfg, token_ids)
    ref_x = local_x.clone()
    rotary = ref.Qwen3_5MoeTextRotaryEmbedding(hf_cfg)
    position_ids = torch.tensor(positions, dtype=torch.long).reshape(1, 1, -1).expand(3, 1, -1)

    rows = []
    for layer in range(layers):
        module = load_ref_layer(local_dir, index, cfg, hf_cfg, layer)
        local_x = local_step(local_dir, index, cfg, layer, local_x, positions, topk)
        pos = rotary(ref_x.unsqueeze(0), position_ids)
        mask = causal_mask(ref_x.shape[0]) if text["layer_types"][layer] == "full_attention" else None
        ref_x = module(ref_x.unsqueeze(0), position_embeddings=pos, attention_mask=mask)[0]
        delta = (local_x - ref_x).abs()
        rows.append({
            "layer": layer,
            "type": text["layer_types"][layer],
            "max_abs": float(delta.max()),
            "mean_abs": float(delta.mean()),
            "local_norm": float(torch.linalg.vector_norm(local_x, dim=1).mean()),
            "ref_norm": float(torch.linalg.vector_norm(ref_x, dim=1).mean()),
        })
        del module, pos, mask, delta
        gc.collect()

    norm_w = qwen.tensor(local_dir, index, "language_model.model.norm.weight")
    local_hidden = qwen.rms_norm(local_x[-1], norm_w, text["rms_norm_eps"])
    ref_hidden = qwen.rms_norm(ref_x[-1], norm_w, text["rms_norm_eps"])
    norm_delta = (local_hidden - ref_hidden).abs()
    local_logits = logits_probe.lm_head_topk(local_dir, index, cfg, local_hidden, logits_topk, chunk_rows)
    ref_logits = logits_probe.lm_head_topk(local_dir, index, cfg, ref_hidden, logits_topk, chunk_rows)
    for row in local_logits + ref_logits:
        row["token"] = tokenizer.id_to_token(row["token_id"])
        row["text"] = tokenizer.decode([row["token_id"]], skip_special_tokens=False)

    return {
        "kind": "qwen_reference_layer_trace",
        "prompt": prompt,
        "layers_run": layers,
        "context_tokens": [{"id": int(i), "token": t} for i, t in zip(token_ids, enc.tokens[-last_tokens:])],
        "layer_deltas": rows,
        "final_norm_delta": {"max_abs": float(norm_delta.max()), "mean_abs": float(norm_delta.mean())},
        "local_top_logits": local_logits,
        "reference_top_logits": ref_logits,
    }


def self_test() -> None:
    mask = causal_mask(3)
    assert mask.shape == (1, 1, 3, 3)
    assert mask[0, 0, 0, 2] < -1e20
    assert mask[0, 0, 2, 0] == 0
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir")
    p.add_argument("--prompt")
    p.add_argument("--last-tokens", type=int, default=64)
    p.add_argument("--layers", type=int, default=40)
    p.add_argument("--router-topk", type=int, default=8)
    p.add_argument("--logits-topk", type=int, default=10)
    p.add_argument("--chunk-rows", type=int, default=8192)
    p.add_argument("--out")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not args.local_dir or not args.prompt:
        p.error("--local-dir and --prompt are required unless --self-test is used")
    result = run(args.local_dir, args.prompt, args.last_tokens, args.layers, args.router_topk, args.logits_topk, args.chunk_rows)
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
