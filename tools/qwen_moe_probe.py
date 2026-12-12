#!/usr/bin/env python3
"""MoE accounting probe for Qwen/Qwen3.6-35B-A3B packs.

Fetches only config, index, and safetensors headers. It does not download
weight payloads, so it stays small enough for an 8 GB RAM machine.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import struct
import sys
import urllib.request


DEFAULT_MODEL = "Qwen/Qwen3.6-35B-A3B"
DTYPE_BITS = {"BF16": 16, "F16": 16, "F32": 32, "I8": 8, "U8": 8, "U32": 32}
TEXT_LAYER_RE = re.compile(
    r"(?:model\.language_model|language_model\.model)\.layers\.(\d+)\."
)


def fetch(url: str, byte_range: tuple[int, int] | None = None) -> bytes:
    headers = {}
    if byte_range:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
        return r.read()


def hf_url(model: str, filename: str, revision: str = "main") -> str:
    return f"https://huggingface.co/{model}/resolve/{revision}/{filename}"


def fetch_json(model: str, filename: str, revision: str) -> dict:
    return json.loads(fetch(hf_url(model, filename, revision)).decode("utf-8"))


def load_json(path: str) -> dict:
    with open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"))


def fetch_safetensors_header(model: str, shard: str, revision: str) -> dict:
    url = hf_url(model, shard, revision)
    n = struct.unpack("<Q", fetch(url, (0, 7)))[0]
    return json.loads(fetch(url, (8, 7 + n)).decode("utf-8"))


def read_safetensors_header(path: str) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n).decode("utf-8"))


def tensor_nbytes(meta: dict) -> int:
    if "data_offsets" in meta:
        start, end = meta["data_offsets"]
        return end - start
    bits = DTYPE_BITS[meta["dtype"]]
    n = 1
    for dim in meta["shape"]:
        n *= dim
    return n * bits // 8


def tensor_class(name: str) -> str:
    if name.startswith("model.visual."):
        return "vision"
    if name.startswith("mtp."):
        return "mtp"
    if ".mlp.experts." in name or ".mlp.switch_mlp." in name:
        return "text_routed_experts"
    if "shared_expert" in name:
        return "text_shared_experts"
    if ".mlp.gate.weight" in name:
        return "text_routers"
    if "embed_tokens" in name:
        return "text_embeddings"
    if name == "lm_head.weight":
        return "lm_head"
    if "linear_attn" in name or "self_attn" in name:
        return "text_attention_or_ssm"
    if "norm" in name:
        return "norms"
    return "other_text"


def fmt_gib(n: float) -> str:
    return f"{n / 1024**3:.3f} GiB"


def fmt_mib(n: float) -> str:
    return f"{n / 1024**2:.2f} MiB"


def load_tensor_meta(model: str, revision: str, local_dir: str | None) -> tuple[dict, dict, dict]:
    if local_dir:
        config = load_json(os.path.join(local_dir, "config.json"))
        index = load_json(os.path.join(local_dir, "model.safetensors.index.json"))
    else:
        config = fetch_json(model, "config.json", revision)
        index = fetch_json(model, "model.safetensors.index.json", revision)

    tensors = {}
    for shard in sorted(set(index["weight_map"].values())):
        if local_dir:
            header = read_safetensors_header(os.path.join(local_dir, shard))
        else:
            header = fetch_safetensors_header(model, shard, revision)
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            tensors[name] = dict(meta, shard=shard)
    return config, index, tensors


def quant_suffix(name: str) -> str:
    suffix = name.rsplit(".", 1)[-1]
    if suffix in {"weight", "scales", "biases"}:
        return suffix
    return "plain"


def analyze(config: dict, tensors: dict, keep_experts: list[int]) -> dict:
    text = config.get("text_config", config)
    classes = collections.Counter()
    counts = collections.Counter()
    text_routed_by_layer = collections.Counter()
    text_router_by_layer = collections.Counter()
    text_shared_by_layer = collections.Counter()
    routed_parts = collections.Counter()
    shard_bytes = collections.Counter()
    layer_shards = collections.defaultdict(set)

    for name, meta in tensors.items():
        nbytes = tensor_nbytes(meta)
        cls = tensor_class(name)
        classes[cls] += nbytes
        counts[cls] += 1
        shard_bytes[meta.get("shard", "<memory>")] += nbytes

        m = TEXT_LAYER_RE.match(name)
        if not m:
            continue
        layer = int(m.group(1))
        layer_shards[layer].add(meta.get("shard", "<memory>"))
        if cls == "text_routed_experts":
            text_routed_by_layer[layer] += nbytes
            routed_parts[quant_suffix(name)] += nbytes
        elif cls == "text_routers":
            text_router_by_layer[layer] += nbytes
        elif cls == "text_shared_experts":
            text_shared_by_layer[layer] += nbytes

    expert_count = text["num_experts"]
    active = text["num_experts_per_tok"]
    layers = text["num_hidden_layers"]
    routed_actual_per_layer = sum(text_routed_by_layer.values()) / max(1, len(text_routed_by_layer))
    expert_actual = routed_actual_per_layer / expert_count
    expert_bf16 = 3 * text["hidden_size"] * text["moe_intermediate_size"] * 2

    qbits = [16, 8, 4, 2, 1.58]
    expert_formats = [
        {"bits": b, "bytes_per_expert": expert_bf16 * b / 16.0}
        for b in qbits
    ]
    active_bytes = [
        {"bits": b, "routed_expert_bytes_per_token": expert_bf16 * b / 16.0 * active * layers}
        for b in qbits
    ]
    actual_active_bytes = expert_actual * active * layers
    keep_budgets = [
        {
            "keep_per_layer": k,
            "actual_routed_pack": expert_actual * k * layers,
            "q2_routed_pack": expert_bf16 * 2 / 16.0 * k * layers,
            "q4_routed_pack": expert_bf16 * 4 / 16.0 * k * layers,
        }
        for k in keep_experts
    ]
    return {
        "text_config": text,
        "quantization": config.get("quantization"),
        "class_bytes": dict(classes),
        "class_tensor_counts": dict(counts),
        "text_routed_layers": len(text_routed_by_layer),
        "text_routed_actual_per_layer": routed_actual_per_layer,
        "text_routed_actual_per_expert": expert_actual,
        "text_routed_bf16_est_per_expert": expert_bf16,
        "text_router_total": sum(text_router_by_layer.values()),
        "text_shared_total": sum(text_shared_by_layer.values()),
        "routed_part_bytes": dict(routed_parts),
        "expert_formats": expert_formats,
        "active_bytes": active_bytes,
        "actual_active_bytes": actual_active_bytes,
        "keep_budgets": keep_budgets,
        "shard_bytes": dict(sorted(shard_bytes.items())),
        "layer_shards": {str(k): sorted(v) for k, v in sorted(layer_shards.items())},
    }


def print_report(model: str, revision: str, report: dict) -> None:
    text = report["text_config"]
    total = report.get("index_total_size")
    print(f"model: {model}@{revision}")
    if total:
        print(f"checkpoint payload: {fmt_gib(total)}")
    print(
        "text MoE: "
        f"{text['num_hidden_layers']} layers, hidden={text['hidden_size']}, "
        f"experts={text['num_experts']}, active={text['num_experts_per_tok']}, "
        f"moe_intermediate={text['moe_intermediate_size']}, vocab={text['vocab_size']}"
    )
    q = report.get("quantization")
    if q:
        print(
            "quantization: "
            f"default {q.get('bits')}-bit {q.get('mode')} group={q.get('group_size')}"
        )
    print()
    print("tensor classes:")
    for cls, nbytes in sorted(report["class_bytes"].items(), key=lambda x: -x[1]):
        count = report["class_tensor_counts"][cls]
        print(f"  {cls:24s} {fmt_gib(nbytes):>11s}  tensors={count}")
    text_only = sum(
        nbytes
        for cls, nbytes in report["class_bytes"].items()
        if cls not in {"vision", "mtp"}
    )
    print(f"  {'text_only_total':24s} {fmt_gib(text_only):>11s}")
    print()
    print(f"text routed actual per layer:  {fmt_mib(report['text_routed_actual_per_layer'])}")
    print(f"text routed actual per expert: {fmt_mib(report['text_routed_actual_per_expert'])}")
    print(f"text routed BF16 est/expert:   {fmt_mib(report['text_routed_bf16_est_per_expert'])}")
    print(f"text routers total actual:     {fmt_mib(report['text_router_total'])}")
    print(f"text shared experts actual:    {fmt_mib(report['text_shared_total'])}")
    if report["routed_part_bytes"]:
        print("text routed expert payload parts:")
        for part, nbytes in sorted(report["routed_part_bytes"].items(), key=lambda x: -x[1]):
            print(f"  {part:7s} {fmt_gib(nbytes)}")
    print()
    print("single routed expert theoretical storage:")
    for row in report["expert_formats"]:
        print(f"  q{row['bits']:<4g} {fmt_mib(row['bytes_per_expert'])}")
    print()
    print("routed expert bytes touched per generated token at configured top-k:")
    print(f"  actual pack {fmt_gib(report['actual_active_bytes'])}")
    for row in report["active_bytes"]:
        print(f"  q{row['bits']:<4g} {fmt_gib(row['routed_expert_bytes_per_token'])}")
    print()
    print("uniform keep-per-layer routed pack budgets:")
    for row in report["keep_budgets"]:
        print(
            f"  K{row['keep_per_layer']:<3d} "
            f"actual={fmt_gib(row['actual_routed_pack'])}  "
            f"q2={fmt_gib(row['q2_routed_pack'])}  "
            f"q4={fmt_gib(row['q4_routed_pack'])}"
        )
    print()
    print("shards:")
    for shard, nbytes in report["shard_bytes"].items():
        print(f"  {shard:32s} {fmt_gib(nbytes)}")


def self_test() -> None:
    cfg = {
        "text_config": {
            "num_hidden_layers": 1,
            "hidden_size": 4,
            "num_experts": 2,
            "num_experts_per_tok": 1,
            "moe_intermediate_size": 3,
            "vocab_size": 8,
        }
    }
    tensors = {
        "model.language_model.layers.0.mlp.experts.gate_up_proj": {
            "dtype": "BF16",
            "shape": [2, 6, 4],
            "data_offsets": [0, 96],
        },
        "model.language_model.layers.0.mlp.experts.down_proj": {
            "dtype": "BF16",
            "shape": [2, 4, 3],
            "data_offsets": [0, 48],
        },
        "model.language_model.layers.0.mlp.gate.weight": {
            "dtype": "BF16",
            "shape": [2, 4],
            "data_offsets": [0, 16],
        },
    }
    r = analyze(cfg, tensors, [1])
    assert r["text_routed_actual_per_layer"] == 144
    assert r["text_routed_actual_per_expert"] == 72
    assert r["text_routed_bf16_est_per_expert"] == 72
    assert r["active_bytes"][0]["routed_expert_bytes_per_token"] == 72
    assert r["actual_active_bytes"] == 72
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--revision", default="main")
    p.add_argument("--local-dir")
    p.add_argument("--keep", default="8,16,32,64,128,256")
    p.add_argument("--json", action="store_true")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)

    if args.self_test:
        self_test()
        return 0

    keep = [int(x) for x in args.keep.split(",") if x.strip()]
    config, index, tensors = load_tensor_meta(args.model, args.revision, args.local_dir)
    report = analyze(config, tensors, keep)
    report["index_total_size"] = index.get("metadata", {}).get("total_size")

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print_report(args.model, args.revision, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
