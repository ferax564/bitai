#!/usr/bin/env python3
"""Build matrix cards for Qwen layer/expert slots."""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
import qwen_policy_check as policy_check  # noqa: E402
import qwen_sparse_prefix_trace as qwen  # noqa: E402


DEFAULT_LOCAL_DIR = os.path.expanduser("~/.cache/huggingface/hub/models--unsloth--Qwen3.6-35B-A3B-UD-MLX-4bit/snapshots/6700c3e5bdeb050a379c8d2a4133f43f3647f20f")
RANKS = (64, 128, 256)


def max_rss_bytes() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def parse_slots(items: list[str]) -> list[tuple[int, int]]:
    slots = []
    for item in items:
        for part in item.split(","):
            part = part.strip()
            if not part:
                continue
            layer, expert = part.split(":", 1)
            slots.append((int(layer), int(expert)))
    return slots


def tensor_stats(x: torch.Tensor) -> dict:
    y = x.float().reshape(-1)
    ay = y.abs()
    return {
        "shape": list(x.shape),
        "mean": float(y.mean()),
        "std": float(y.std()),
        "abs_mean": float(ay.mean()),
        "abs_max": float(ay.max()),
        "near_zero_1e_3_fraction": float((ay < 1e-3).float().mean()),
        "near_zero_1e_2_fraction": float((ay < 1e-2).float().mean()),
    }


def q_code_stats(q: torch.Tensor) -> dict:
    codes = qwen.unpack_u32(q, 4)
    hist = torch.bincount(codes.to(torch.int64), minlength=16).float()
    probs = hist / hist.sum().clamp_min(1)
    entropy = float(-(probs[probs > 0] * probs[probs > 0].log2()).sum())
    return {
        "hist": [int(x) for x in hist.tolist()],
        "entropy_bits": entropy,
        "zero_code_fraction": float(probs[0]),
        "max_code_fraction": float(probs.max()),
    }


def block_rms_stats(w: torch.Tensor, block_rows: int, block_cols: int) -> dict:
    rows, cols = w.shape
    trimmed = w[: rows - rows % block_rows, : cols - cols % block_cols].float()
    blocks = trimmed.reshape(trimmed.shape[0] // block_rows, block_rows, trimmed.shape[1] // block_cols, block_cols)
    rms = torch.sqrt((blocks * blocks).mean(dim=(1, 3))).reshape(-1)
    return {
        "block_rows": block_rows,
        "block_cols": block_cols,
        "blocks": int(rms.numel()),
        "rms_p10": float(torch.quantile(rms, 0.10)),
        "rms_p50": float(torch.quantile(rms, 0.50)),
        "rms_p90": float(torch.quantile(rms, 0.90)),
        "low_rms_lt_1e_2_fraction": float((rms < 1e-2).float().mean()),
        "low_rms_lt_1e_3_fraction": float((rms < 1e-3).float().mean()),
    }


def lowrank_rows(w: torch.Tensor) -> list[dict]:
    t0 = time.perf_counter()
    s = torch.linalg.svdvals(w.float())
    energy = s.square()
    total = energy.sum().clamp_min(1e-30)
    rows = []
    for rank in RANKS:
        used = min(rank, int(s.numel()))
        frac = float(energy[:used].sum() / total)
        rows.append({
            "rank": rank,
            "energy_fraction": frac,
            "relative_fro_error": math.sqrt(max(0.0, 1.0 - frac)),
        })
    return rows + [{"svd_seconds": time.perf_counter() - t0, "singular_values": int(s.numel())}]


def router_context(local_dir: str, index: dict, layer: int, expert: int) -> dict:
    name = f"language_model.model.layers.{layer}.mlp.gate.weight"
    w = qwen.tensor(local_dir, index, name).float()
    norms = torch.linalg.vector_norm(w, dim=1)
    norm = float(norms[expert])
    rank = int((norms > norms[expert]).sum().item() + 1)
    unit = w / norms[:, None].clamp_min(1e-12)
    cos = unit @ unit[expert]
    cos[expert] = -2
    near = torch.topk(cos, 5)
    return {
        "row_norm": norm,
        "row_norm_rank_desc": rank,
        "row_norm_percentile": float((norms <= norms[expert]).float().mean()),
        "nearest_router_rows_by_cosine": [
            {"expert": int(i), "cosine": float(v)}
            for v, i in zip(near.values.tolist(), near.indices.tolist())
        ],
    }


def projection_card(cfg: dict, layer: int, proj: str, payload: dict) -> dict:
    q, scales, biases = payload[proj]
    w = qwen.dequant_matrix(q, scales, biases, 4, cfg["quantization"]["group_size"])
    return {
        "packed_q_shape": list(q.shape),
        "scales": tensor_stats(scales),
        "biases": tensor_stats(biases),
        "q_code": q_code_stats(q),
        "dequant_weight": tensor_stats(w),
        "block16x64": block_rms_stats(w, 16, 64),
        "block32x64": block_rms_stats(w, 32, 64),
        "lowrank": lowrank_rows(w),
    }


def build(local_dir: str, slots: list[tuple[int, int]], ledger_path: str) -> dict:
    cfg = qwen.load_json(os.path.join(local_dir, "config.json"))
    index = qwen.load_json(os.path.join(local_dir, "model.safetensors.index.json"))
    ledger = qwen.load_json(ledger_path)
    policy = policy_check.check(ledger, [f"{layer}:{expert}" for layer, expert in slots])
    cards = []
    start = time.perf_counter()
    for layer, expert in slots:
        q4, nbytes = qwen.source_expert_q4(local_dir, index, cfg, layer, expert)
        cards.append({
            "slot": f"{layer}:{expert}",
            "layer": layer,
            "expert": expert,
            "q4_payload_bytes": nbytes,
            "router": router_context(local_dir, index, layer, expert),
            "projections": {
                proj: projection_card(cfg, layer, proj, q4)
                for proj in qwen.PROJS
            },
        })
    return {
        "kind": "qwen_expert_matrix_card",
        "local_dir": local_dir,
        "ledger": ledger_path,
        "policy_check": policy,
        "slots": cards,
        "warning": "Matrix compression stats are descriptive only; policy_check and fidelity gates decide whether a slot can be approximated.",
        "wall_s": time.perf_counter() - start,
        "max_rss_bytes": max_rss_bytes(),
    }


def self_test() -> None:
    assert parse_slots(["22:181,31:8"]) == [(22, 181), (31, 8)]
    assert q_code_stats(torch.tensor([0xFEDCBA98, 0x76543210], dtype=torch.uint32))["hist"] == [1] * 16
    x = torch.ones(32, 64)
    assert block_rms_stats(x, 16, 64)["blocks"] == 2
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir", default=DEFAULT_LOCAL_DIR)
    p.add_argument("--slot", action="append", default=[])
    p.add_argument("--ledger", default="docs/plans/qwen3.6-current-expert-policy-ledger.json")
    p.add_argument("--out", default="")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    doc = build(args.local_dir, parse_slots(args.slot or ["22:181,31:8"]), args.ledger)
    text = json.dumps(doc, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
