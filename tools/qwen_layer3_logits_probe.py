#!/usr/bin/env python3
"""Probe lm_head top-k from the sparse prefix runner's last hidden state."""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys

import torch
from safetensors import safe_open
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(__file__))
import qwen_memory_guard as memguard  # noqa: E402
import qwen_sparse_prefix_trace as qwen  # noqa: E402
import qwen_true_prefix_route_plan as true_route  # noqa: E402
from qwen_current_status import compression_gate  # noqa: E402


ORIGINAL_RMS_NORM = qwen.rms_norm


def max_rss_bytes() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def patch_rms_norm(mode: str) -> None:
    qwen.rms_norm = ORIGINAL_RMS_NORM
    if mode == "plain":
        qwen.rms_norm = lambda x, weight, eps: x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps) * weight.float()


def fallback_cache_nbytes(cache: dict, direct_q4_experts: bool) -> int:
    return sum(qwen.q4_nbytes(mats) if direct_q4_experts else qwen.mats_nbytes(mats) for mats in cache.values())


def replay_moe(local_dir: str, index: dict, cfg: dict, pack_dir: str, manifest: dict, layer_idx: int, x: torch.Tensor, routes: list[dict], load_missing: bool = False, direct_q4_experts: bool = False, cache_packed_q4: bool = False):
    text = cfg["text_config"]
    layer = f"language_model.model.layers.{layer_idx}"
    mlp_in = qwen.rms_norm(x, qwen.tensor(local_dir, index, layer + ".post_attention_layernorm.weight"), text["rms_norm_eps"])
    kept = set(manifest["layers"][str(layer_idx)]["experts"])

    out = torch.zeros_like(mlp_in)
    rows = []
    packed_q4_cache = {}
    packed_q4_hits = 0
    packed_q4_misses = 0
    fallback_cache = {}
    fallback_qbytes = {}
    for i, route in enumerate(routes):
        token_out = torch.zeros(text["hidden_size"])
        experts = [int(e) for e in route["top_experts"]]
        weights = [float(w) for w in route["weights"]]
        missing = [e for e in experts if e not in kept]
        if missing and not load_missing:
            raise RuntimeError(f"route replay layer {layer_idx} token {i} missing experts {missing}")
        fallback = []
        for expert, weight in zip(experts, weights):
            if expert in kept:
                if direct_q4_experts:
                    if cache_packed_q4 and qwen.Q4_CACHE is not None:
                        packed_out = qwen.packed_expert_q4(pack_dir, manifest, cfg, layer_idx, expert, mlp_in[i], None, True)
                    else:
                        if expert in packed_q4_cache:
                            packed_q4_hits += 1
                        else:
                            packed_q4_misses += 1
                        packed_out = qwen.packed_expert_q4(pack_dir, manifest, cfg, layer_idx, expert, mlp_in[i], packed_q4_cache)
                else:
                    packed_out = qwen.packed_expert(pack_dir, manifest, cfg, layer_idx, expert, mlp_in[i])
                token_out += packed_out * weight
            else:
                if expert not in fallback_cache:
                    if direct_q4_experts:
                        fallback_cache[expert], fallback_qbytes[expert] = (
                            qwen.Q4_CACHE.get(local_dir, index, cfg, layer_idx, expert)
                            if qwen.Q4_CACHE is not None
                            else qwen.source_expert_q4(local_dir, index, cfg, layer_idx, expert)
                        )
                    else:
                        fallback_cache[expert], fallback_qbytes[expert] = qwen.source_expert_mats_and_qbytes(local_dir, index, cfg, layer_idx, expert)
                expert_out = qwen.apply_expert_q4(cfg, layer_idx, fallback_cache[expert], mlp_in[i]) if direct_q4_experts else qwen.apply_expert(fallback_cache[expert], mlp_in[i])
                token_out += expert_out * weight
                fallback.append(expert)
        out[i] = token_out
        rows.append({
            "token_index": i,
            "top_experts": experts,
            "weights": weights,
            "kept_experts": [e for e in experts if e in kept],
            "fallback_experts": fallback,
            "missing_experts": [],
            "kept_weight_mass": sum(weights),
            "fallback_weight_mass": sum(w for e, w in zip(experts, weights) if e in fallback),
            "missing_weight_mass": 0.0,
            "top1_in_keep": True,
            "top1_in_pack": experts[0] in kept,
            "route_replay": True,
        })

    shared = qwen.source_mlp(local_dir, index, cfg, layer + ".mlp.shared_expert", mlp_in)
    shared_gate = torch.sigmoid(mlp_in @ qwen.tensor(local_dir, index, layer + ".mlp.shared_expert_gate.weight").float().T)
    stats = {
        "fallback_cache_bytes": fallback_cache_nbytes(fallback_cache, direct_q4_experts),
        "fallback_source_quant_bytes": sum(fallback_qbytes.values()),
        "packed_q4_cache_bytes": sum(qwen.q4_nbytes(mats) for mats in packed_q4_cache.values()),
        "packed_q4_cache_entries": len(packed_q4_cache),
        "packed_q4_cache_hits": packed_q4_hits,
        "packed_q4_cache_misses": packed_q4_misses,
    }
    return x + out + shared_gate * shared, rows, stats


def layer_replay_routes(route_replay: dict | None, layer: int, token_count: int) -> list[dict] | None:
    if not route_replay:
        return None
    routes = route_replay["layers"][str(layer)].get("routes", [])
    if len(routes) != token_count:
        raise RuntimeError(f"route replay layer {layer} has {len(routes)} routes for {token_count} tokens")
    return routes


def sparse_hidden(local_dir: str, pack_dir: str, prompt: str, last_tokens: int, layers: int, topk: int, route_replay: dict | None = None, load_missing: bool = False, missing_min_weight: float = 0.0, missing_min_layer: int = 0, direct_q4_experts: bool = False, skip_last_token_routed_layer: int = -1, cache_packed_q4: bool = False) -> tuple[dict, dict, dict, torch.Tensor, list[dict]]:
    cfg = qwen.load_json(os.path.join(local_dir, "config.json"))
    text = cfg["text_config"]
    index = qwen.load_json(os.path.join(local_dir, "model.safetensors.index.json"))
    manifest = qwen.load_json(os.path.join(pack_dir, "routed-pack-manifest.json"))
    tokenizer = Tokenizer.from_file(os.path.join(local_dir, "tokenizer.json"))
    enc = tokenizer.encode(prompt)
    token_ids = enc.ids[-last_tokens:]
    positions = list(range(len(enc.ids) - len(token_ids), len(enc.ids)))
    x = qwen.embed(local_dir, index, cfg, token_ids)

    layer_docs = []
    for layer in range(layers):
        if text["layer_types"][layer] == "linear_attention":
            x = qwen.linear_mixer(local_dir, index, cfg, layer, x)
        elif text["layer_types"][layer] == "full_attention":
            x = qwen.full_attention_mixer(local_dir, index, cfg, layer, x, positions)
        else:
            raise SystemExit(f"unsupported layer type {text['layer_types'][layer]} at layer {layer}")
        replay_routes = layer_replay_routes(route_replay, layer, x.shape[0])
        if replay_routes is None:
            x, routes, stats = qwen.sparse_moe(local_dir, index, cfg, pack_dir, manifest, layer, x, topk, load_missing, missing_min_weight, missing_min_layer, direct_q4_experts, skip_last_token_routed_layer, cache_packed_q4)
        else:
            x, routes, stats = replay_moe(local_dir, index, cfg, pack_dir, manifest, layer, x, replay_routes, load_missing, direct_q4_experts, cache_packed_q4)
        layer_docs.append({
            "layer": layer,
            "top1_keep_rate": sum(int(r["top1_in_keep"]) for r in routes) / len(routes),
            "avg_kept_weight_mass": sum(r["kept_weight_mass"] for r in routes) / len(routes),
            "fallback_expert_count": sum(len(r.get("fallback_experts", [])) for r in routes),
            "fallback_unique_expert_count": len({e for r in routes for e in r.get("fallback_experts", [])}),
            "skipped_routed_expert_count": sum(len(r.get("skipped_routed_experts", [])) for r in routes),
            "skipped_routed_weight_mass": sum(r.get("skipped_weight_mass", 0.0) for r in routes),
            "fallback_cache_bytes": stats["fallback_cache_bytes"],
            "fallback_source_quant_bytes": stats["fallback_source_quant_bytes"],
            "packed_q4_cache_bytes": stats["packed_q4_cache_bytes"],
            "packed_q4_cache_entries": stats["packed_q4_cache_entries"],
            "packed_q4_cache_hits": stats["packed_q4_cache_hits"],
            "packed_q4_cache_misses": stats["packed_q4_cache_misses"],
            "missing_expert_count": sum(len(r["missing_experts"]) for r in routes),
            "last_token_route": routes[-1],
            "route_replay": replay_routes is not None,
        })
    return cfg, index, {"ids": token_ids, "tokens": enc.tokens[-last_tokens:]}, x[-1], layer_docs


def moe_contrib_traces(local_dir: str, index: dict, cfg: dict, layer: int, x: torch.Tensor, topk: int) -> list[dict]:
    text = cfg["text_config"]
    prefix = f"language_model.model.layers.{layer}"
    mlp_in = qwen.rms_norm(x, qwen.tensor(local_dir, index, prefix + ".post_attention_layernorm.weight"), text["rms_norm_eps"])
    router = qwen.tensor(local_dir, index, prefix + ".mlp.gate.weight").float()
    full_probs = torch.softmax((mlp_in @ router.T).float(), dim=-1)
    top = torch.topk(full_probs, topk, dim=1)
    weights = top.values / top.values.sum(dim=-1, keepdim=True)
    token_i = mlp_in.shape[0] - 1
    route = [(int(e), float(w)) for e, w in zip(top.indices[token_i].tolist(), weights[token_i].tolist())]

    shared = qwen.source_mlp(local_dir, index, cfg, prefix + ".mlp.shared_expert", mlp_in)
    shared_gate = torch.sigmoid(mlp_in @ qwen.tensor(local_dir, index, prefix + ".mlp.shared_expert_gate.weight").float().T)
    running = x[token_i].clone()
    traces = [
        {"layer": layer, "stage": "post_mixer", "route": route, "hidden": running.clone()},
    ]
    shared_contrib = (shared_gate * shared)[token_i]
    running = running + shared_contrib
    traces.append({
        "layer": layer,
        "stage": "shared_only",
        "contrib_norm": float(torch.linalg.vector_norm(shared_contrib)),
        "contrib": shared_contrib.clone(),
        "route": route,
        "hidden": running.clone(),
    })
    contribs = []
    for rank, (expert, weight) in enumerate(route, 1):
        contrib = true_route.expert_out(local_dir, index, cfg, layer, expert, mlp_in[token_i]) * weight
        contribs.append((rank, expert, weight, contrib.clone()))
        running = running + contrib
        traces.append({
            "layer": layer,
            "stage": f"expert_{rank}",
            "expert": expert,
            "weight": weight,
            "contrib_norm": float(torch.linalg.vector_norm(contrib)),
            "contrib": contrib.clone(),
            "route": route,
            "hidden": running.clone(),
        })
    for rank, expert, weight, contrib in contribs:
        traces.append({
            "layer": layer,
            "stage": f"without_expert_{rank}",
            "expert": expert,
            "weight": weight,
            "contrib_norm": float(torch.linalg.vector_norm(contrib)),
            "contrib": contrib.clone(),
            "route": route,
            "hidden": (running - contrib).clone(),
        })
    traces.append({
        "layer": layer,
        "stage": "without_shared",
        "contrib_norm": float(torch.linalg.vector_norm(shared_contrib)),
        "contrib": shared_contrib.clone(),
        "route": route,
        "hidden": (running - shared_contrib).clone(),
    })
    return traces


def attention_head_traces(local_dir: str, index: dict, cfg: dict, layer_idx: int, x: torch.Tensor, positions: list[int]) -> list[dict]:
    text = cfg["text_config"]
    if text["layer_types"][layer_idx] != "full_attention":
        raise RuntimeError(f"layer {layer_idx} is {text['layer_types'][layer_idx]}, not full_attention")
    prefix = f"language_model.model.layers.{layer_idx}"
    hidden = qwen.rms_norm(x, qwen.tensor(local_dir, index, prefix + ".input_layernorm.weight"), text["rms_norm_eps"])
    head_dim = text["head_dim"]
    n_heads = text["num_attention_heads"]
    n_kv = text["num_key_value_heads"]
    n_rep = n_heads // n_kv

    q_gate = qwen.qlinear(local_dir, index, cfg, prefix + ".self_attn.q_proj", hidden).reshape(
        hidden.shape[0], n_heads, head_dim * 2
    )
    query, gate = torch.chunk(q_gate, 2, dim=-1)
    key = qwen.qlinear(local_dir, index, cfg, prefix + ".self_attn.k_proj", hidden).reshape(hidden.shape[0], n_kv, head_dim)
    value = qwen.qlinear(local_dir, index, cfg, prefix + ".self_attn.v_proj", hidden).reshape(hidden.shape[0], n_kv, head_dim)

    query = qwen.rms_norm(query, qwen.tensor(local_dir, index, prefix + ".self_attn.q_norm.weight"), text["rms_norm_eps"])
    key = qwen.rms_norm(key, qwen.tensor(local_dir, index, prefix + ".self_attn.k_norm.weight"), text["rms_norm_eps"])
    query, key = qwen.apply_rope(query, key, *qwen.rope_cos_sin(text, positions))
    key = key[:, :, None, :].expand(key.shape[0], n_kv, n_rep, head_dim).reshape(key.shape[0], n_heads, head_dim)
    value = value[:, :, None, :].expand(value.shape[0], n_kv, n_rep, head_dim).reshape(value.shape[0], n_heads, head_dim)

    scores = torch.einsum("thd,shd->hts", query, key) * (head_dim ** -0.5)
    causal = torch.tril(torch.ones(hidden.shape[0], hidden.shape[0], dtype=torch.bool))
    attn = torch.softmax(scores.masked_fill(~causal[None, :, :], -torch.inf).float(), dim=-1)
    head_out = torch.einsum("hts,shd->thd", attn, value) * torch.sigmoid(gate)

    qcfg = cfg["quantization"][prefix + ".self_attn.o_proj"]
    o_weight = qwen.dequant_matrix(
        qwen.tensor(local_dir, index, prefix + ".self_attn.o_proj.weight"),
        qwen.tensor(local_dir, index, prefix + ".self_attn.o_proj.scales"),
        qwen.tensor(local_dir, index, prefix + ".self_attn.o_proj.biases"),
        qcfg["bits"],
        qcfg["group_size"],
    )

    token_i = x.shape[0] - 1
    contribs = []
    traces = [{
        "layer": layer_idx,
        "stage": "attention_input",
        "hidden": x[token_i].clone(),
    }]
    for head in range(n_heads):
        start = head * head_dim
        end = start + head_dim
        contrib = o_weight[:, start:end] @ head_out[token_i, head].float()
        contribs.append(contrib)
        probs = attn[head, token_i].float()
        top_vals, top_ids = torch.topk(probs, min(5, probs.numel()))
        traces.append({
            "layer": layer_idx,
            "stage": f"attention_head_{head}",
            "head": head,
            "key_value_head": head // n_rep,
            "attention_entropy": float(-(probs.clamp_min(1e-30) * torch.log(probs.clamp_min(1e-30))).sum()),
            "attention_top": [
                {"token_index": int(i), "position": int(positions[i]), "weight": float(v)}
                for v, i in zip(top_vals.tolist(), top_ids.tolist())
            ],
            "gate_mean": float(torch.sigmoid(gate[token_i, head]).mean()),
            "raw_head_norm": float(torch.linalg.vector_norm(head_out[token_i, head])),
            "contrib_norm": float(torch.linalg.vector_norm(contrib)),
            "contrib": contrib.clone(),
            "hidden": (x[token_i] + contrib).clone(),
        })

    summed = torch.stack(contribs).sum(dim=0)
    full = o_weight @ head_out[token_i].reshape(n_heads * head_dim).float()
    traces.append({
        "layer": layer_idx,
        "stage": "attention_heads_sum",
        "head_count": n_heads,
        "reconstruction_max_abs": float(torch.max(torch.abs(summed - full))),
        "contrib_norm": float(torch.linalg.vector_norm(summed)),
        "contrib": summed.clone(),
        "hidden": (x[token_i] + summed).clone(),
    })
    return traces


def last_token_expert_contrib(local_dir: str, index: dict, cfg: dict, layer: int, x: torch.Tensor, topk: int, expert: int) -> tuple[torch.Tensor | None, dict]:
    text = cfg["text_config"]
    prefix = f"language_model.model.layers.{layer}"
    mlp_in = qwen.rms_norm(x, qwen.tensor(local_dir, index, prefix + ".post_attention_layernorm.weight"), text["rms_norm_eps"])
    router = qwen.tensor(local_dir, index, prefix + ".mlp.gate.weight").float()
    full_probs = torch.softmax((mlp_in @ router.T).float(), dim=-1)
    top = torch.topk(full_probs, topk, dim=1)
    weights = top.values / top.values.sum(dim=-1, keepdim=True)
    token_i = mlp_in.shape[0] - 1
    route = [(int(e), float(w)) for e, w in zip(top.indices[token_i].tolist(), weights[token_i].tolist())]
    for routed_expert, weight in route:
        if routed_expert == expert:
            contrib = true_route.expert_out(local_dir, index, cfg, layer, expert, mlp_in[token_i]) * weight
            return contrib, {
                "layer": layer,
                "expert": expert,
                "weight": weight,
                "contrib_norm": float(torch.linalg.vector_norm(contrib)),
                "last_token_route": route,
            }
    return None, {"layer": layer, "expert": expert, "last_token_route": route}


def lowrank_project(w: torch.Tensor, x: torch.Tensor, rank: int) -> torch.Tensor:
    u, s, vh = torch.linalg.svd(w.float(), full_matrices=False)
    r = min(rank, s.numel())
    return u[:, :r] @ (s[:r] * (vh[:r] @ x.float()))


def lowrank_expert_out(mats: dict[str, torch.Tensor], x: torch.Tensor, rank: int) -> torch.Tensor:
    gate = lowrank_project(mats["gate_proj"], x, rank)
    up = lowrank_project(mats["up_proj"], x, rank)
    return lowrank_project(mats["down_proj"], torch.nn.functional.silu(gate) * up, rank)


def last_token_lowrank_expert_delta(local_dir: str, index: dict, cfg: dict, layer: int, x: torch.Tensor, topk: int, expert: int, rank: int) -> tuple[torch.Tensor | None, dict]:
    text = cfg["text_config"]
    prefix = f"language_model.model.layers.{layer}"
    mlp_in = qwen.rms_norm(x, qwen.tensor(local_dir, index, prefix + ".post_attention_layernorm.weight"), text["rms_norm_eps"])
    router = qwen.tensor(local_dir, index, prefix + ".mlp.gate.weight").float()
    full_probs = torch.softmax((mlp_in @ router.T).float(), dim=-1)
    top = torch.topk(full_probs, topk, dim=1)
    weights = top.values / top.values.sum(dim=-1, keepdim=True)
    token_i = mlp_in.shape[0] - 1
    route = [(int(e), float(w)) for e, w in zip(top.indices[token_i].tolist(), weights[token_i].tolist())]
    for routed_expert, weight in route:
        if routed_expert != expert:
            continue
        mats, qbytes = qwen.source_expert_mats_and_qbytes(local_dir, index, cfg, layer, expert)
        exact = qwen.apply_expert(mats, mlp_in[token_i]) * weight
        approx = lowrank_expert_out(mats, mlp_in[token_i], rank) * weight
        delta = approx - exact
        hidden = int(text["hidden_size"])
        intermediate = int(text["moe_intermediate_size"])
        dense_params = 3 * hidden * intermediate
        lowrank_params = 3 * rank * (hidden + intermediate)
        return delta, {
            "layer": layer,
            "expert": expert,
            "rank": rank,
            "weight": weight,
            "exact_contrib_norm": float(torch.linalg.vector_norm(exact)),
            "approx_contrib_norm": float(torch.linalg.vector_norm(approx)),
            "delta_norm": float(torch.linalg.vector_norm(delta)),
            "relative_delta_norm": float(torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(exact).clamp_min(1e-12)),
            "dense_params": dense_params,
            "lowrank_params": lowrank_params,
            "lowrank_param_ratio": lowrank_params / dense_params,
            "q4_payload_bytes": qbytes,
            "last_token_route": route,
        }
    return None, {"layer": layer, "expert": expert, "rank": rank, "last_token_route": route}


def last_token_shared_contrib(local_dir: str, index: dict, cfg: dict, layer: int, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
    text = cfg["text_config"]
    prefix = f"language_model.model.layers.{layer}"
    mlp_in = qwen.rms_norm(x, qwen.tensor(local_dir, index, prefix + ".post_attention_layernorm.weight"), text["rms_norm_eps"])
    shared = qwen.source_mlp(local_dir, index, cfg, prefix + ".mlp.shared_expert", mlp_in)
    shared_gate = torch.sigmoid(mlp_in @ qwen.tensor(local_dir, index, prefix + ".mlp.shared_expert_gate.weight").float().T)
    contrib = (shared_gate * shared)[-1]
    return contrib, {"layer": layer, "contrib_norm": float(torch.linalg.vector_norm(contrib))}


def source_hidden(local_dir: str, prompt: str, last_tokens: int, layers: int, topk: int, trace_layers: set[int] | None = None, trace_stages: bool = False, moe_contrib_layer: int = -1, attention_head_layer: int = -1, drop_last_token_experts: set[tuple[int, int]] | None = None, drop_shared_layer: int = -1, include_layer_norms: bool = False, lowrank_last_token_experts: dict[tuple[int, int], int] | None = None) -> tuple[dict, dict, dict, torch.Tensor, list[dict], list[dict], list[float]]:
    cfg = qwen.load_json(os.path.join(local_dir, "config.json"))
    text = cfg["text_config"]
    index = qwen.load_json(os.path.join(local_dir, "model.safetensors.index.json"))
    tokenizer = Tokenizer.from_file(os.path.join(local_dir, "tokenizer.json"))
    enc = tokenizer.encode(prompt)
    token_ids = enc.ids[-last_tokens:]
    positions = list(range(len(enc.ids) - len(token_ids), len(enc.ids)))
    x = qwen.embed(local_dir, index, cfg, token_ids)
    stats = {
        layer: {
            "mass": torch.zeros(text["num_experts"], dtype=torch.float64),
            "freq": torch.zeros(text["num_experts"], dtype=torch.int64),
            "weighted_out_norm": torch.zeros(text["num_experts"], dtype=torch.float64),
            "routes": [],
        }
        for layer in range(layers)
    }

    layer_docs = []
    trace_docs = []
    layer_norms = [float(torch.linalg.vector_norm(x[-1]))] if include_layer_norms else []
    for layer in range(layers):
        if text["layer_types"][layer] == "linear_attention":
            x = qwen.linear_mixer(local_dir, index, cfg, layer, x)
        elif text["layer_types"][layer] == "full_attention":
            if layer == attention_head_layer:
                trace_docs.extend(attention_head_traces(local_dir, index, cfg, layer, x, positions))
            x = qwen.full_attention_mixer(local_dir, index, cfg, layer, x, positions)
        else:
            raise SystemExit(f"unsupported layer type {text['layer_types'][layer]} at layer {layer}")
        if trace_layers and trace_stages and layer in trace_layers:
            trace_docs.append({"layer": layer, "stage": "post_mixer", "hidden": x[-1].clone()})
        if layer == moe_contrib_layer:
            trace_docs.extend(moe_contrib_traces(local_dir, index, cfg, layer, x, topk))
        drop_docs = []
        drop_contribs = []
        lowrank_docs = []
        lowrank_deltas = []
        for _drop_layer, drop_expert in sorted(drop_last_token_experts or set()):
            if layer != _drop_layer:
                continue
            drop_contrib, drop_doc = last_token_expert_contrib(local_dir, index, cfg, layer, x, topk, drop_expert)
            drop_docs.append(drop_doc)
            if drop_contrib is not None:
                drop_contribs.append(drop_contrib)
        for (_rank_layer, rank_expert), rank in sorted((lowrank_last_token_experts or {}).items()):
            if layer != _rank_layer:
                continue
            delta, doc = last_token_lowrank_expert_delta(local_dir, index, cfg, layer, x, topk, rank_expert, rank)
            lowrank_docs.append(doc)
            if delta is not None:
                lowrank_deltas.append(delta)
        drop_shared_contrib = None
        drop_shared_doc = None
        if layer == drop_shared_layer:
            drop_shared_contrib, drop_shared_doc = last_token_shared_contrib(local_dir, index, cfg, layer, x)
        x, routes = true_route.source_moe(local_dir, index, cfg, layer, x, topk, stats)
        for drop_contrib in drop_contribs:
            x[-1] = x[-1] - drop_contrib
        for delta in lowrank_deltas:
            x[-1] = x[-1] + delta
        if drop_shared_contrib is not None:
            x[-1] = x[-1] - drop_shared_contrib
        stats[layer]["routes"].extend(routes)
        experts = {expert for row in routes for expert in row["top_experts"]}
        top1_experts = {row["top_experts"][0] for row in routes}
        mass_by_expert: dict[int, float] = {}
        for row in routes:
            for expert, weight in zip(row["top_experts"], row["weights"]):
                mass_by_expert[expert] = mass_by_expert.get(expert, 0.0) + weight
        mass_values = list(mass_by_expert.values())
        mass_total = sum(mass_values)
        effective = (mass_total * mass_total / sum(v * v for v in mass_values)) if mass_values else 0.0
        layer_doc = {
            "layer": layer,
            "source_topk": topk,
            "avg_renorm_top1_weight": sum(r["weights"][0] for r in routes) / len(routes),
            "last_token_route": routes[-1],
            "prompt_unique_experts": len(experts),
            "prompt_top1_unique_experts": len(top1_experts),
            "prompt_effective_mass_experts": effective,
        }
        if drop_docs:
            layer_doc["dropped_last_token_experts"] = drop_docs
            if len(drop_docs) == 1:
                layer_doc["dropped_last_token_expert"] = drop_docs[0]
        if lowrank_docs:
            layer_doc["lowrank_last_token_experts"] = lowrank_docs
            if len(lowrank_docs) == 1:
                layer_doc["lowrank_last_token_expert"] = lowrank_docs[0]
        if drop_shared_doc is not None:
            layer_doc["dropped_last_token_shared_expert"] = drop_shared_doc
        layer_docs.append(layer_doc)
        if trace_layers and layer in trace_layers:
            trace_docs.append({"layer": layer, "stage": "post_layer", "hidden": x[-1].clone()})
        if include_layer_norms:
            layer_norms.append(float(torch.linalg.vector_norm(x[-1])))
    return cfg, index, {"ids": token_ids, "tokens": enc.tokens[-last_tokens:]}, x[-1], layer_docs, trace_docs, layer_norms


def prompt_cache_keep(routes: list[dict], keep: int) -> set[int]:
    scores: dict[int, float] = {}
    for row in routes:
        for expert, weight in zip(row["top_experts"], row["weights"]):
            scores[expert] = scores.get(expert, 0.0) + weight
    return {expert for expert, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:keep]}


def source_prompt_cache_moe(local_dir: str, index: dict, cfg: dict, layer: int, x: torch.Tensor, topk: int, cache_k: int) -> tuple[torch.Tensor, list[dict]]:
    text = cfg["text_config"]
    prefix = f"language_model.model.layers.{layer}"
    mlp_in = qwen.rms_norm(x, qwen.tensor(local_dir, index, prefix + ".post_attention_layernorm.weight"), text["rms_norm_eps"])
    router = qwen.tensor(local_dir, index, prefix + ".mlp.gate.weight").float()
    full_probs = torch.softmax((mlp_in @ router.T).float(), dim=-1)
    top = torch.topk(full_probs, topk, dim=1)
    weights = top.values / top.values.sum(dim=-1, keepdim=True)
    routes = [
        {
            "token_index": token_i,
            "top_experts": [int(v) for v in top.indices[token_i].tolist()],
            "weights": [float(v) for v in weights[token_i].tolist()],
        }
        for token_i in range(mlp_in.shape[0])
    ]
    kept = (
        {expert for row in routes for expert in row["top_experts"]}
        if cache_k < 0
        else prompt_cache_keep(routes, cache_k)
    )

    out = torch.zeros_like(mlp_in)
    for row in routes:
        token_i = row["token_index"]
        token_out = torch.zeros(text["hidden_size"])
        kept_mass = 0.0
        kept_experts = []
        for expert, weight in zip(row["top_experts"], row["weights"]):
            if expert in kept:
                token_out += true_route.expert_out(local_dir, index, cfg, layer, expert, mlp_in[token_i]) * weight
                kept_mass += weight
                kept_experts.append(expert)
        out[token_i] = token_out
        row["kept_experts"] = kept_experts
        row["kept_weight_mass"] = kept_mass
        row["top1_in_keep"] = row["top_experts"][0] in kept

    shared = qwen.source_mlp(local_dir, index, cfg, prefix + ".mlp.shared_expert", mlp_in)
    shared_gate = torch.sigmoid(mlp_in @ qwen.tensor(local_dir, index, prefix + ".mlp.shared_expert_gate.weight").float().T)
    return x + out + shared_gate * shared, routes


def source_prompt_cache_hidden(local_dir: str, prompt: str, last_tokens: int, layers: int, topk: int, cache_k: int, cache_layers: set[int] | None) -> tuple[dict, dict, dict, torch.Tensor, list[dict]]:
    cfg = qwen.load_json(os.path.join(local_dir, "config.json"))
    text = cfg["text_config"]
    index = qwen.load_json(os.path.join(local_dir, "model.safetensors.index.json"))
    tokenizer = Tokenizer.from_file(os.path.join(local_dir, "tokenizer.json"))
    enc = tokenizer.encode(prompt)
    token_ids = enc.ids[-last_tokens:]
    positions = list(range(len(enc.ids) - len(token_ids), len(enc.ids)))
    x = qwen.embed(local_dir, index, cfg, token_ids)

    layer_docs = []
    for layer in range(layers):
        if text["layer_types"][layer] == "linear_attention":
            x = qwen.linear_mixer(local_dir, index, cfg, layer, x)
        elif text["layer_types"][layer] == "full_attention":
            x = qwen.full_attention_mixer(local_dir, index, cfg, layer, x, positions)
        else:
            raise SystemExit(f"unsupported layer type {text['layer_types'][layer]} at layer {layer}")
        use_cache = cache_layers is None or layer in cache_layers
        if use_cache:
            x, routes = source_prompt_cache_moe(local_dir, index, cfg, layer, x, topk, cache_k)
            top1_keep_rate = sum(int(r["top1_in_keep"]) for r in routes) / len(routes)
            avg_kept_weight_mass = sum(r["kept_weight_mass"] for r in routes) / len(routes)
            kept_experts = sorted({expert for row in routes for expert in row["top_experts"]}) if cache_k < 0 else sorted(prompt_cache_keep(routes, cache_k))
        else:
            stats = {
                layer: {
                    "mass": torch.zeros(text["num_experts"], dtype=torch.float64),
                    "freq": torch.zeros(text["num_experts"], dtype=torch.int64),
                    "weighted_out_norm": torch.zeros(text["num_experts"], dtype=torch.float64),
                    "routes": [],
                }
            }
            x, routes = true_route.source_moe(local_dir, index, cfg, layer, x, topk, stats)
            top1_keep_rate = 1.0
            avg_kept_weight_mass = 1.0
            kept_experts = []
        layer_docs.append({
            "layer": layer,
            "source_topk": topk,
            "prompt_cache_k": cache_k,
            "prompt_cache_mode": "exact" if cache_k < 0 else "top_mass",
            "prompt_cache_applied": use_cache,
            "top1_keep_rate": top1_keep_rate,
            "avg_kept_weight_mass": avg_kept_weight_mass,
            "kept_expert_count": len(kept_experts),
            "kept_experts": kept_experts,
        })
    return cfg, index, {"ids": token_ids, "tokens": enc.tokens[-last_tokens:]}, x[-1], layer_docs


def project_head(w: torch.Tensor, x: torch.Tensor, normalize: bool) -> torch.Tensor:
    vals = w @ x.float()
    if normalize:
        vals = vals / torch.linalg.vector_norm(w, dim=1).clamp_min(1e-6)
    return vals


def head_chunk_scores(qcfg: dict, q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, x: torch.Tensor, normalize: bool, native_lowbit: bool) -> torch.Tensor:
    if native_lowbit:
        qwen.NATIVE_Q4_STATS["head_calls"] = qwen.NATIVE_Q4_STATS.get("head_calls", 0) + 1
    if native_lowbit and not normalize and x.ndim == 1 and qcfg["bits"] in (4, 8) and qcfg["group_size"] == 64:
        proj = qwen.native_q4_proj if qcfg["bits"] == 4 else qwen.native_q8_proj
        qwen.NATIVE_Q4_STATS["native_head_calls"] = qwen.NATIVE_Q4_STATS.get("native_head_calls", 0) + 1
        return proj(q, scales, biases, x)
    if native_lowbit:
        qwen.NATIVE_Q4_STATS["python_head_calls"] = qwen.NATIVE_Q4_STATS.get("python_head_calls", 0) + 1
    w = qwen.dequant_matrix(q, scales, biases, qcfg["bits"], qcfg["group_size"])
    return project_head(w, x, normalize)


def head_topk(local_dir: str, index: dict, cfg: dict, name: str, x: torch.Tensor, topk: int, chunk_rows: int, normalize: bool = False, native_lowbit: bool = False) -> list[dict]:
    qcfg = cfg["quantization"][name]
    weight_name = name + ".weight"
    path = qwen.tensor_path(local_dir, index, weight_name)
    best_vals = torch.empty(0)
    best_ids = torch.empty(0, dtype=torch.int64)
    with safe_open(path, framework="pt", device="cpu") as f:
        rows = f.get_slice(weight_name).get_shape()[0]
        for start in range(0, rows, chunk_rows):
            end = min(rows, start + chunk_rows)
            vals = head_chunk_scores(
                qcfg,
                f.get_slice(weight_name)[start:end],
                f.get_slice(name + ".scales")[start:end],
                f.get_slice(name + ".biases")[start:end],
                x,
                normalize,
                native_lowbit,
            )
            vals, ids = torch.topk(vals, min(topk, end - start))
            vals = torch.cat((best_vals, vals))
            ids = torch.cat((best_ids, ids.to(torch.int64) + start))
            best_vals, order = torch.topk(vals, min(topk, vals.numel()))
            best_ids = ids[order]
    return [{"token_id": int(i), "score": float(v)} for i, v in zip(best_ids.tolist(), best_vals.tolist())]


def lm_head_topk(local_dir: str, index: dict, cfg: dict, x: torch.Tensor, topk: int, chunk_rows: int, native_lowbit: bool = False) -> list[dict]:
    return head_topk(local_dir, index, cfg, "language_model.lm_head", x, topk, chunk_rows, native_lowbit=native_lowbit)


def count_better(vals: torch.Tensor, score: float) -> int:
    return int((vals > score).sum())


def count_better_excluding_self(vals: torch.Tensor, score: float, self_idx: int | None) -> int:
    better = count_better(vals, score)
    if self_idx is not None and 0 <= self_idx < vals.numel() and vals[self_idx] > score:
        better -= 1
    return better


def head_ranks(local_dir: str, index: dict, cfg: dict, name: str, x: torch.Tensor, token_ids: list[int], chunk_rows: int, normalize: bool = False) -> list[dict]:
    qcfg = cfg["quantization"][name]
    weight_name = name + ".weight"
    path = qwen.tensor_path(local_dir, index, weight_name)
    scores = {}
    for token_id in token_ids:
        w = qwen.dequant_row(
            qwen.row(local_dir, index, weight_name, token_id),
            qwen.row(local_dir, index, name + ".scales", token_id),
            qwen.row(local_dir, index, name + ".biases", token_id),
            qcfg["bits"],
            qcfg["group_size"],
        )
        score = w @ x.float()
        if normalize:
            score = score / torch.linalg.vector_norm(w).clamp_min(1e-6)
        scores[token_id] = float(score)

    better = {token_id: 0 for token_id in token_ids}
    with safe_open(path, framework="pt", device="cpu") as f:
        rows = f.get_slice(weight_name).get_shape()[0]
        for start in range(0, rows, chunk_rows):
            end = min(rows, start + chunk_rows)
            w = qwen.dequant_matrix(
                f.get_slice(weight_name)[start:end],
                f.get_slice(name + ".scales")[start:end],
                f.get_slice(name + ".biases")[start:end],
                qcfg["bits"],
                qcfg["group_size"],
            )
            vals = project_head(w, x, normalize)
            for token_id, score in scores.items():
                self_idx = token_id - start if start <= token_id < end else None
                better[token_id] += count_better_excluding_self(vals, score, self_idx)
    return [{"token_id": int(token_id), "score": scores[token_id], "rank": better[token_id] + 1} for token_id in token_ids]


def lm_head_ranks(local_dir: str, index: dict, cfg: dict, x: torch.Tensor, token_ids: list[int], chunk_rows: int) -> list[dict]:
    return head_ranks(local_dir, index, cfg, "language_model.lm_head", x, token_ids, chunk_rows)


def decode_rows(tokenizer: Tokenizer, rows: list[dict]) -> None:
    for row in rows:
        row["token"] = tokenizer.id_to_token(row["token_id"])
        row["text"] = tokenizer.decode([row["token_id"]], skip_special_tokens=False)


def score_texts(local_dir: str, index: dict, cfg: dict, tokenizer: Tokenizer, head_name: str, hidden: torch.Tensor, texts: list[str], chunk_rows: int, normalize: bool = False) -> list[dict]:
    score_rows = []
    for text in texts:
        ranks = head_ranks(local_dir, index, cfg, head_name, hidden, tokenizer.encode(text).ids, chunk_rows, normalize)
        decode_rows(tokenizer, ranks)
        score_rows.append({"text": text, "tokens": ranks})
    return score_rows


def logit_lens_rows(local_dir: str, index: dict, cfg: dict, tokenizer: Tokenizer, traces: list[dict], texts: list[str], topk: int, chunk_rows: int) -> list[dict]:
    if not traces:
        return []
    rows = []
    norm_weight = qwen.tensor(local_dir, index, "language_model.model.norm.weight")
    eps = cfg["text_config"]["rms_norm_eps"]
    for trace in traces:
        hidden = qwen.rms_norm(trace["hidden"], norm_weight, eps)
        top = lm_head_topk(local_dir, index, cfg, hidden, topk, chunk_rows)
        decode_rows(tokenizer, top)
        row = {
            "layer": trace["layer"],
            "stage": trace.get("stage", "post_layer"),
            "hidden_norm": float(torch.linalg.vector_norm(trace["hidden"])),
            "top_logits": top,
            "scored_texts": score_texts(local_dir, index, cfg, tokenizer, "language_model.lm_head", hidden, texts, chunk_rows),
        }
        for key in ("expert", "weight", "contrib_norm", "route", "head", "key_value_head", "head_count", "raw_head_norm", "gate_mean", "attention_entropy", "attention_top", "reconstruction_max_abs"):
            if key in trace:
                row[key] = trace[key]
        if "contrib" in trace:
            direct_top = lm_head_topk(local_dir, index, cfg, trace["contrib"], topk, chunk_rows)
            decode_rows(tokenizer, direct_top)
            direct_suppressed = lm_head_topk(local_dir, index, cfg, -trace["contrib"], topk, chunk_rows)
            decode_rows(tokenizer, direct_suppressed)
            for item in direct_suppressed:
                item["score"] = -item["score"]
            row["direct_contrib_top_logits"] = direct_top
            row["direct_contrib_suppressed_logits"] = direct_suppressed
            row["direct_contrib_scored_texts"] = score_texts(local_dir, index, cfg, tokenizer, "language_model.lm_head", trace["contrib"], texts, chunk_rows)
        rows.append(row)
    return rows


def parse_layers(text: str) -> set[int] | None:
    if not text:
        return None
    return {int(x) for x in text.split(",") if x.strip()}


def parse_layer_expert(text: str) -> tuple[int, int] | None:
    if not text:
        return None
    layer, expert = text.split(":", 1)
    return int(layer), int(expert)


def parse_layer_experts(text: str) -> set[tuple[int, int]]:
    return {parse_layer_expert(x.strip()) for x in text.split(",") if x.strip()}


def parse_lowrank_specs(text: str) -> dict[tuple[int, int], int]:
    out = {}
    for spec in text.split(","):
        spec = spec.strip()
        if not spec:
            continue
        layer, expert, rank = spec.split(":")
        out[(int(layer), int(expert))] = int(rank)
    return out


def run(local_dir: str, pack_dir: str, prompt: str, last_tokens: int, layers: int, router_topk: int, logits_topk: int, chunk_rows: int, source_top8: bool, source_prompt_cache_k: int, source_prompt_cache_layers: str, trace_logit_lens_layers: str, trace_logit_lens_stages: bool, trace_moe_contrib_layer: int, trace_attention_head_layer: int, source_drop_last_token_expert: str, source_lowrank_last_token_expert: str, score_texts_arg: list[str], compare_embed_head: bool, compare_normalized_head: bool, source_drop_shared_layer: int = -1, route_replay_path: str = "", load_missing_experts: bool = False, missing_min_weight: float = 0.0, missing_min_layer: int = 0, direct_q4_experts: bool = False, include_hidden_vector: bool = False, include_layer_norms: bool = False, skip_last_token_routed_layer: int = -1, cache_packed_q4: bool = False) -> dict:
    traces = []
    layer_norms = []
    route_replay = qwen.load_json(route_replay_path) if route_replay_path else None
    if source_prompt_cache_k:
        cfg, index, tokens, hidden, layer_docs = source_prompt_cache_hidden(local_dir, prompt, last_tokens, layers, router_topk, source_prompt_cache_k, parse_layers(source_prompt_cache_layers))
    elif source_top8:
        cfg, index, tokens, hidden, layer_docs, traces, layer_norms = source_hidden(local_dir, prompt, last_tokens, layers, router_topk, parse_layers(trace_logit_lens_layers), trace_logit_lens_stages, trace_moe_contrib_layer, trace_attention_head_layer, parse_layer_experts(source_drop_last_token_expert), source_drop_shared_layer, include_layer_norms, parse_lowrank_specs(source_lowrank_last_token_expert))
    else:
        cfg, index, tokens, hidden, layer_docs = sparse_hidden(local_dir, pack_dir, prompt, last_tokens, layers, router_topk, route_replay, load_missing_experts, missing_min_weight, missing_min_layer, direct_q4_experts, skip_last_token_routed_layer, cache_packed_q4)
    hidden = qwen.rms_norm(hidden, qwen.tensor(local_dir, index, "language_model.model.norm.weight"), cfg["text_config"]["rms_norm_eps"])
    top = lm_head_topk(local_dir, index, cfg, hidden, logits_topk, chunk_rows)
    tokenizer = Tokenizer.from_file(os.path.join(local_dir, "tokenizer.json"))
    decode_rows(tokenizer, top)
    result = {
        "warning": ("Source exact prompt-cache probe: keeps every prompt-local routed expert per layer." if source_prompt_cache_k < 0 else "Source prompt-cache probe: keeps only prompt-local hot routed experts.") if source_prompt_cache_k else ("Source top-k probe: streams routed experts from source tensors." if source_top8 else "Partial logits probe: only sparse layers 0..N are run; this is not full-model generation."),
        "pack": ("source-prompt-exact-cache" if source_prompt_cache_k < 0 else "source-prompt-cache") if source_prompt_cache_k else ("source-topk" if source_top8 else pack_dir),
        "route_replay": route_replay_path,
        "load_missing_experts": load_missing_experts,
        "missing_min_weight": missing_min_weight,
        "missing_min_layer": missing_min_layer,
        "direct_q4_experts": direct_q4_experts,
        "cache_packed_q4": cache_packed_q4,
        "skip_last_token_routed_layer": skip_last_token_routed_layer,
        "prompt": prompt,
        "layers_run": layers,
        "context_tokens": [{"id": int(i), "token": t} for i, t in zip(tokens["ids"], tokens["tokens"])],
        "layer_route_summary": layer_docs,
        "exact_topk_invariant": qwen.exact_topk_invariant_summary(
            layer_docs,
            (not source_top8 and not source_prompt_cache_k and qwen.exact_topk_mode(load_missing_experts, missing_min_weight, skip_last_token_routed_layer, -1, None)),
            len(tokens["ids"]),
            router_topk,
        ),
        "final_hidden_norm": float(torch.linalg.vector_norm(hidden)),
        "top_logits": top,
        "scored_texts": score_texts(local_dir, index, cfg, tokenizer, "language_model.lm_head", hidden, score_texts_arg, chunk_rows),
        "max_rss_bytes": max_rss_bytes(),
    }
    if include_hidden_vector:
        result["final_hidden"] = hidden.tolist()
    if layer_norms:
        result["per_layer_last_hidden_norms"] = layer_norms
    if traces:
        result["logit_lens"] = logit_lens_rows(local_dir, index, cfg, tokenizer, traces, score_texts_arg, logits_topk, chunk_rows)
    if compare_embed_head:
        embed_name = "language_model.model.embed_tokens"
        embed_top = head_topk(local_dir, index, cfg, embed_name, hidden, logits_topk, chunk_rows)
        decode_rows(tokenizer, embed_top)
        result["embedding_head_top_logits"] = embed_top
        result["embedding_head_scored_texts"] = score_texts(local_dir, index, cfg, tokenizer, embed_name, hidden, score_texts_arg, chunk_rows)
    if compare_normalized_head:
        norm_top = head_topk(local_dir, index, cfg, "language_model.lm_head", hidden, logits_topk, chunk_rows, True)
        decode_rows(tokenizer, norm_top)
        result["normalized_lm_head_top_logits"] = norm_top
        result["normalized_lm_head_scored_texts"] = score_texts(local_dir, index, cfg, tokenizer, "language_model.lm_head", hidden, score_texts_arg, chunk_rows, True)
    return result


def generation_runtime_summary(result: dict) -> dict:
    layers = result.get("layer_route_summary", [])
    return {
        "fallback_expert_uses": sum(row.get("fallback_expert_count", 0) for row in layers),
        "fallback_unique_layer_experts": sum(row.get("fallback_unique_expert_count", 0) for row in layers),
        "fallback_source_quant_bytes": sum(row.get("fallback_source_quant_bytes", 0) for row in layers),
        "fallback_cache_bytes": sum(row.get("fallback_cache_bytes", 0) for row in layers),
        "max_layer_fallback_cache_bytes": max((row.get("fallback_cache_bytes", 0) for row in layers), default=0),
        "missing_expert_count": sum(row.get("missing_expert_count", 0) for row in layers),
    }


def generation_routes(result: dict) -> list[dict]:
    out = []
    for row in result.get("layer_route_summary", []):
        route = row.get("last_token_route", {})
        out.append({
            "layer": row["layer"],
            "top_experts": route.get("top_experts", []),
            "weights": route.get("weights", []),
        })
    return out


def is_compression_candidate(args, prompt_cache_k: int) -> bool:
    return (
        prompt_cache_k > 0
        or args.missing_min_weight > 0.0
        or args.skip_last_token_routed_layer >= 0
        or bool(args.source_lowrank_last_token_expert)
        or (not args.source_top8 and not args.load_missing_experts)
    )


def is_source_ablation(args) -> bool:
    return bool(args.source_drop_last_token_expert) or args.source_drop_shared_layer >= 0


def generate(local_dir: str, pack_dir: str, prompt: str, steps: int, last_tokens: int, layers: int, router_topk: int, logits_topk: int, chunk_rows: int, source_top8: bool, source_prompt_cache_k: int, source_prompt_cache_layers: str, load_missing_experts: bool = False, missing_min_weight: float = 0.0, missing_min_layer: int = 0, direct_q4_experts: bool = False, trace_routes: bool = False, cache_packed_q4: bool = False) -> dict:
    tokenizer = Tokenizer.from_file(os.path.join(local_dir, "tokenizer.json"))
    text = prompt
    generated = []
    for _ in range(steps):
        result = run(local_dir, pack_dir, text, last_tokens, layers, router_topk, logits_topk, chunk_rows, source_top8, source_prompt_cache_k, source_prompt_cache_layers, "", False, -1, -1, "", "", [], False, False, -1, "", load_missing_experts, missing_min_weight, missing_min_layer, direct_q4_experts, False, False, -1, cache_packed_q4)
        row = result["top_logits"][0]
        token_id = row["token_id"]
        token = row["token"]
        piece = tokenizer.decode([token_id], skip_special_tokens=False)
        gen_row = {"token_id": token_id, "token": token, "text": piece, "score": row["score"]}
        gen_row.update(generation_runtime_summary(result))
        if trace_routes:
            gen_row["last_token_routes"] = generation_routes(result)
        generated.append(gen_row)
        if token.startswith("<|"):
            break
        text += piece
    return {
        "warning": "Greedy probe: recomputes the sparse prefix for each token; this is a quality test, not an efficient generator.",
        "pack": ("source-prompt-exact-cache" if source_prompt_cache_k < 0 else "source-prompt-cache") if source_prompt_cache_k else ("source-topk" if source_top8 else pack_dir),
        "load_missing_experts": load_missing_experts,
        "missing_min_weight": missing_min_weight,
        "missing_min_layer": missing_min_layer,
        "direct_q4_experts": direct_q4_experts,
        "cache_packed_q4": cache_packed_q4,
        "prompt": prompt,
        "layers_run": layers,
        "generated": generated,
        "text": text,
    }


def self_test() -> None:
    assert max_rss_bytes() > 0
    vals = [{"token_id": 2, "score": 1.5}]
    assert vals[0]["token_id"] == 2
    assert vals[0]["score"] > 1.0
    assert count_better(torch.tensor([3.0, 1.0, 2.0]), 1.5) == 2
    assert count_better_excluding_self(torch.tensor([3.0, 1.0, 2.0]), 1.5, 0) == 1
    projected = project_head(torch.eye(2), torch.tensor([2.0, 1.0]), True)
    assert projected.tolist() == [2.0, 1.0]
    q8 = torch.tensor([[0x03020100] * 16], dtype=torch.uint32)
    scales = torch.ones((1, 1), dtype=torch.bfloat16)
    biases = torch.zeros((1, 1), dtype=torch.bfloat16)
    x = torch.arange(64, dtype=torch.float32)
    native = head_chunk_scores({"bits": 8, "group_size": 64}, q8, scales, biases, x, False, True)
    dense = head_chunk_scores({"bits": 8, "group_size": 64}, q8, scales, biases, x, False, False)
    assert torch.allclose(native, dense, atol=1e-4)
    kept = prompt_cache_keep([
        {"top_experts": [1, 2], "weights": [0.6, 0.4]},
        {"top_experts": [2, 3], "weights": [0.7, 0.3]},
    ], 1)
    assert kept == {2}
    assert parse_layers("") is None
    assert parse_layers("3, 7") == {3, 7}
    assert parse_layer_expert("") is None
    assert parse_layer_expert("5:115") == (5, 115)
    assert parse_layer_experts("5:115,31:8") == {(5, 115), (31, 8)}
    assert parse_lowrank_specs("") == {}
    assert parse_lowrank_specs("39:110:256") == {(39, 110): 256}
    assert layer_replay_routes({"layers": {"0": {"routes": [{"top_experts": [1], "weights": [1.0]}]}}}, 0, 1)[0]["top_experts"] == [1]
    assert logit_lens_rows("", {}, {}, None, [], [], 1, 1) == []
    assert moe_contrib_traces.__name__ == "moe_contrib_traces"
    assert attention_head_traces.__name__ == "attention_head_traces"
    assert last_token_shared_contrib.__name__ == "last_token_shared_contrib"
    dense_cache = {"x": {"a": torch.zeros(2, dtype=torch.float32)}}
    q4_cache = {"x": {"a": (torch.zeros(2, dtype=torch.uint32), torch.zeros(3, dtype=torch.float16), torch.zeros(4, dtype=torch.float16))}}
    assert fallback_cache_nbytes(dense_cache, False) == 8
    assert fallback_cache_nbytes(q4_cache, True) == 22
    assert generation_runtime_summary({"layer_route_summary": [{"fallback_expert_count": 2}, {"missing_expert_count": 1}]})["fallback_expert_uses"] == 2
    assert generation_routes({"layer_route_summary": [{"layer": 0, "last_token_route": {"top_experts": [3], "weights": [1.0]}}]})[0]["top_experts"] == [3]
    inv = qwen.exact_topk_invariant_summary([{"missing_expert_count": 0, "skipped_routed_expert_count": 0}], True, 2, 8)
    assert inv["status"] == "PASSED" and inv["selected_expert_slots"] == 16
    patch_rms_norm("plain")
    assert qwen.rms_norm is not ORIGINAL_RMS_NORM
    patch_rms_norm("hf-offset")
    assert qwen.rms_norm is ORIGINAL_RMS_NORM
    class Args:
        source_top8 = False
        load_missing_experts = True
        missing_min_weight = 0.0
        skip_last_token_routed_layer = -1
        source_lowrank_last_token_expert = ""
    assert not is_compression_candidate(Args, 0)
    assert is_compression_candidate(Args, 32)
    Args.missing_min_weight = 0.01
    assert is_compression_candidate(Args, 0)
    Args.missing_min_weight = 0.0
    Args.load_missing_experts = False
    assert is_compression_candidate(Args, 0)
    Args.source_drop_last_token_expert = ""
    Args.source_drop_shared_layer = -1
    assert not is_source_ablation(Args)
    Args.source_drop_shared_layer = 39
    assert is_source_ablation(Args)
    Args.source_drop_shared_layer = -1
    Args.source_drop_last_token_expert = "39:110"
    assert is_source_ablation(Args)
    Args.load_missing_experts = True
    assert not is_compression_candidate(Args, 0)
    Args.source_lowrank_last_token_expert = "39:110:256"
    assert is_compression_candidate(Args, 0)
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir")
    p.add_argument("--pack", default="generated_packs/qwen3.6-k160-sparse-prefix-plus-layer3-routed")
    p.add_argument("--prompt")
    p.add_argument("--last-tokens", type=int, default=4)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--router-topk", type=int, default=8)
    p.add_argument("--logits-topk", type=int, default=10)
    p.add_argument("--chunk-rows", type=int, default=8192)
    p.add_argument("--generate", type=int, default=0)
    p.add_argument("--generate-trace-routes", action="store_true")
    p.add_argument("--source-top8", action="store_true")
    p.add_argument("--source-prompt-cache-k", type=int, default=0)
    p.add_argument("--source-prompt-cache-exact", action="store_true")
    p.add_argument("--source-prompt-cache-layers", default="")
    p.add_argument("--route-replay", default="")
    p.add_argument("--load-missing-experts", action="store_true")
    p.add_argument("--missing-min-weight", type=float, default=0.0)
    p.add_argument("--missing-min-layer", type=int, default=0)
    p.add_argument("--q4-cache-mb", type=int, default=0)
    p.add_argument("--max-resident-cache-gb", type=float, default=8.0)
    p.add_argument("--max-rss-gb", type=float, default=8.0)
    p.add_argument("--q4-cache-packed-experts", action="store_true")
    p.add_argument("--q4-prefetch-profile", default="")
    p.add_argument("--q4-prefetch-route-plan", default="")
    p.add_argument("--q4-prefetch-topn", type=int, default=0)
    p.add_argument("--q4-prefetch-budget-mb", type=int, default=0)
    p.add_argument("--direct-q4-experts", action="store_true")
    p.add_argument("--skip-last-token-routed-layer", type=int, default=-1)
    p.add_argument("--rmsnorm-mode", choices=("hf-offset", "plain"), default="hf-offset")
    p.add_argument("--trace-logit-lens-layers", default="")
    p.add_argument("--trace-logit-lens-stages", action="store_true")
    p.add_argument("--trace-moe-contrib-layer", type=int, default=-1)
    p.add_argument("--trace-attn-head-layer", type=int, default=-1)
    p.add_argument("--source-drop-last-token-expert", default="")
    p.add_argument("--source-lowrank-last-token-expert", default="", help="Untrusted local experiment: replace selected last-token L:E with rank-r low-rank contribution via L:E:R")
    p.add_argument("--source-drop-shared-layer", type=int, default=-1)
    p.add_argument("--score-text", action="append", default=[])
    p.add_argument("--compare-embed-head", action="store_true")
    p.add_argument("--compare-normalized-head", action="store_true")
    p.add_argument("--allow-untrusted-compression", action="store_true")
    p.add_argument("--golden-dir", default="golden/qwen3.6-official")
    p.add_argument("--source-vs-golden", default="docs/plans/qwen3.6-source-vs-golden.json")
    p.add_argument("--official-cache-parity", default="docs/plans/qwen3.6-official-cache-parity.json")
    p.add_argument("--golden-sanity", default="docs/plans/qwen3.6-golden-sanity.json")
    p.add_argument("--out")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if args.route_replay and not args.prompt:
        args.prompt = qwen.load_json(args.route_replay)["prompt"]
    if not args.local_dir or not args.prompt:
        p.error("--local-dir and --prompt are required unless --self-test is used")
    prompt_cache_k = -1 if args.source_prompt_cache_exact else args.source_prompt_cache_k
    gate = compression_gate(args.golden_dir, args.source_vs_golden, args.official_cache_parity, args.golden_sanity, args.local_dir)
    if is_compression_candidate(args, prompt_cache_k) and not args.allow_untrusted_compression and not gate["compression_allowed"]:
        raise SystemExit("compression-like logits probe is frozen: " + json.dumps(gate, sort_keys=True))
    memguard.enforce_cache_budget(args.max_resident_cache_gb, args.q4_cache_mb)
    qwen.configure_q4_cache(args.q4_cache_mb)
    cfg_for_prefetch = qwen.load_json(os.path.join(args.local_dir, "config.json"))
    index_for_prefetch = qwen.load_json(os.path.join(args.local_dir, "model.safetensors.index.json"))
    profile_prefetch = qwen.prefetch_q4_from_profile(args.local_dir, index_for_prefetch, cfg_for_prefetch, args.q4_prefetch_profile, args.q4_prefetch_topn, args.q4_prefetch_budget_mb)
    route_prefetch = {"enabled": False}
    if args.q4_prefetch_route_plan:
        manifest_for_prefetch = qwen.load_json(os.path.join(args.pack, "routed-pack-manifest.json"))
        route_prefetch = qwen.prefetch_q4_from_route_plan(args.local_dir, index_for_prefetch, cfg_for_prefetch, manifest_for_prefetch, args.q4_prefetch_route_plan, args.q4_prefetch_topn)
    q4_prefetch = {"profile": profile_prefetch, "route_plan": route_prefetch} if args.q4_prefetch_profile and args.q4_prefetch_route_plan else (route_prefetch if args.q4_prefetch_route_plan else profile_prefetch)
    patch_rms_norm(args.rmsnorm_mode)
    if args.generate:
        result = generate(args.local_dir, args.pack, args.prompt, args.generate, args.last_tokens, args.layers, args.router_topk, args.logits_topk, args.chunk_rows, args.source_top8, prompt_cache_k, args.source_prompt_cache_layers, args.load_missing_experts, args.missing_min_weight, args.missing_min_layer, args.direct_q4_experts, args.generate_trace_routes, args.q4_cache_packed_experts)
    else:
        result = run(args.local_dir, args.pack, args.prompt, args.last_tokens, args.layers, args.router_topk, args.logits_topk, args.chunk_rows, args.source_top8, prompt_cache_k, args.source_prompt_cache_layers, args.trace_logit_lens_layers, args.trace_logit_lens_stages, args.trace_moe_contrib_layer, args.trace_attn_head_layer, args.source_drop_last_token_expert, args.source_lowrank_last_token_expert, args.score_text, args.compare_embed_head, args.compare_normalized_head, args.source_drop_shared_layer, args.route_replay, args.load_missing_experts, args.missing_min_weight, args.missing_min_layer, args.direct_q4_experts, False, False, args.skip_last_token_routed_layer, args.q4_cache_packed_experts)
    result["rmsnorm_mode"] = args.rmsnorm_mode
    result["q4_prefetch"] = q4_prefetch
    result["q4_cache"] = qwen.q4_cache_stats()
    result["compression_gate"] = gate
    result["compression_candidate"] = is_compression_candidate(args, prompt_cache_k)
    result["source_ablation"] = is_source_ablation(args)
    if result["source_ablation"]:
        result["ablation_warning"] = "Interpretability ablation only; dropped source contributions are not a compression or runtime mode."
    result["source_lowrank_approximation"] = bool(args.source_lowrank_last_token_expert)
    if result["source_lowrank_approximation"]:
        result["lowrank_warning"] = "Local untrusted low-rank approximation experiment; not an accepted compression/runtime mode."
    memguard.annotate_rss(result, args.max_rss_gb)
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0 if result["max_rss_within_limit"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
