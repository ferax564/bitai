#!/usr/bin/env python3
"""Compare dequant-matvec and direct q4 matvec for one Qwen3.6 expert."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
import tempfile

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
import qwen_memory_guard as memguard  # noqa: E402
import qwen_sparse_prefix_trace as qwen  # noqa: E402


NATIVE_C = r"""
#include <stdint.h>
#include <string.h>
#include <math.h>

static inline float bf16_to_f32(uint16_t x) {
    uint32_t u = ((uint32_t)x) << 16;
    float f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

void q4_matvec_bf16(
    const uint32_t * restrict q,
    const uint16_t * restrict scales,
    const uint16_t * restrict biases,
    const float * restrict x,
    float * restrict out,
    int rows,
    int groups,
    int group_size
) {
    const int words_per_group = group_size / 8;
    float xsum[64];
    for (int g = 0; g < groups; g++) {
        const float *xg = x + (int64_t)g * group_size;
        float s = 0.0f;
        for (int k = 0; k < group_size; k++) {
            s += xg[k];
        }
        xsum[g] = s;
    }
    for (int r = 0; r < rows; r++) {
        float acc = 0.0f;
        const uint32_t *row_q = q + (int64_t)r * groups * words_per_group;
        const uint16_t *row_s = scales + (int64_t)r * groups;
        const uint16_t *row_b = biases + (int64_t)r * groups;
        for (int g = 0; g < groups; g++) {
            const float *xg = x + (int64_t)g * group_size;
            float code_dot = 0.0f;
            for (int w = 0; w < words_per_group; w++) {
                uint32_t word = row_q[g * words_per_group + w];
                const float *xw = xg + w * 8;
                code_dot += (float)( word        & 15u) * xw[0];
                code_dot += (float)((word >>  4) & 15u) * xw[1];
                code_dot += (float)((word >>  8) & 15u) * xw[2];
                code_dot += (float)((word >> 12) & 15u) * xw[3];
                code_dot += (float)((word >> 16) & 15u) * xw[4];
                code_dot += (float)((word >> 20) & 15u) * xw[5];
                code_dot += (float)((word >> 24) & 15u) * xw[6];
                code_dot += (float)((word >> 28) & 15u) * xw[7];
            }
            acc += code_dot * bf16_to_f32(row_s[g]) + xsum[g] * bf16_to_f32(row_b[g]);
        }
        out[r] = acc;
    }
}

void q4_expert_bf16(
    const uint32_t * restrict gate_q,
    const uint16_t * restrict gate_scales,
    const uint16_t * restrict gate_biases,
    const uint32_t * restrict up_q,
    const uint16_t * restrict up_scales,
    const uint16_t * restrict up_biases,
    const uint32_t * restrict down_q,
    const uint16_t * restrict down_scales,
    const uint16_t * restrict down_biases,
    const float * restrict x,
    float * restrict out,
    int hidden_size,
    int intermediate_size,
    int group_size
) {
    float gate[4096];
    float up[4096];
    float mid[4096];
    q4_matvec_bf16(gate_q, gate_scales, gate_biases, x, gate, intermediate_size, hidden_size / group_size, group_size);
    q4_matvec_bf16(up_q, up_scales, up_biases, x, up, intermediate_size, hidden_size / group_size, group_size);
    for (int i = 0; i < intermediate_size; i++) {
        mid[i] = (gate[i] / (1.0f + expf(-gate[i]))) * up[i];
    }
    q4_matvec_bf16(down_q, down_scales, down_biases, mid, out, hidden_size, intermediate_size / group_size, group_size);
}
"""


def bench(fn, iters: int) -> tuple[torch.Tensor, float]:
    out = fn()
    start = time.perf_counter()
    for _ in range(iters):
        out = fn()
    return out, time.perf_counter() - start


def compile_native_c() -> ctypes.CDLL:
    tmp = tempfile.TemporaryDirectory(prefix="qwen-q4-native-")
    src = os.path.join(tmp.name, "q4.c")
    lib = os.path.join(tmp.name, "libq4.dylib")
    with open(src, "w", encoding="utf-8") as f:
        f.write(NATIVE_C)
    cmd = ["cc", "-Ofast", "-march=native", "-shared", "-fPIC", src, "-o", lib]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
    except subprocess.CalledProcessError:
        subprocess.run(["cc", "-O3", "-shared", "-fPIC", src, "-o", lib], check=True)
    cdll = ctypes.CDLL(lib)
    cdll._tmpdir = tmp  # keep dylib alive
    fn = cdll.q4_matvec_bf16
    ptr = ctypes.c_void_p
    fn.argtypes = [ptr, ptr, ptr, ptr, ptr, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    fn.restype = None
    expert = cdll.q4_expert_bf16
    expert.argtypes = [ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    expert.restype = None
    return cdll


def native_q4_proj(cdll: ctypes.CDLL, q, scales, biases, x: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 1
    q = q.contiguous()
    scales = scales.contiguous()
    biases = biases.contiguous()
    x = x.float().contiguous()
    out = torch.empty(scales.shape[0], dtype=torch.float32)
    cdll.q4_matvec_bf16(
        ctypes.c_void_p(q.data_ptr()),
        ctypes.c_void_p(scales.data_ptr()),
        ctypes.c_void_p(biases.data_ptr()),
        ctypes.c_void_p(x.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        int(scales.shape[0]),
        int(scales.shape[1]),
        64,
    )
    return out


def native_q4_expert(cdll: ctypes.CDLL, q4: dict, x: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 1
    gate = tuple(t.contiguous() for t in q4["gate_proj"])
    up = tuple(t.contiguous() for t in q4["up_proj"])
    down = tuple(t.contiguous() for t in q4["down_proj"])
    x = x.float().contiguous()
    out = torch.empty(down[1].shape[0], dtype=torch.float32)
    cdll.q4_expert_bf16(
        ctypes.c_void_p(gate[0].data_ptr()),
        ctypes.c_void_p(gate[1].data_ptr()),
        ctypes.c_void_p(gate[2].data_ptr()),
        ctypes.c_void_p(up[0].data_ptr()),
        ctypes.c_void_p(up[1].data_ptr()),
        ctypes.c_void_p(up[2].data_ptr()),
        ctypes.c_void_p(down[0].data_ptr()),
        ctypes.c_void_p(down[1].data_ptr()),
        ctypes.c_void_p(down[2].data_ptr()),
        ctypes.c_void_p(x.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        int(out.numel()),
        int(gate[1].shape[0]),
        64,
    )
    return out


def native_stage_profile(args: argparse.Namespace, cfg: dict, q4: dict, x: torch.Tensor, direct_gate: torch.Tensor, direct_up: torch.Tensor) -> dict | None:
    if not args.native_c or x.ndim != 1:
        return None
    cdll = compile_native_c()
    gate_out, gate_s = bench(lambda: native_q4_proj(cdll, *q4["gate_proj"], x), args.iters)
    up_out, up_s = bench(lambda: native_q4_proj(cdll, *q4["up_proj"], x), args.iters)
    mid = F.silu(gate_out) * up_out
    down_out, down_s = bench(lambda: native_q4_proj(cdll, *q4["down_proj"], mid), args.iters)
    direct_down = qwen.q4_proj(cfg, args.layer, "down_proj", q4, F.silu(direct_gate) * direct_up)
    expert_out, expert_s = bench(lambda: native_q4_expert(cdll, q4, x), args.iters)
    return {
        "enabled": True,
        "stage_seconds": {
            "gate_proj": gate_s,
            "up_proj": up_s,
            "down_proj": down_s,
            "sum": gate_s + up_s + down_s,
        },
        "max_abs_diff": float((down_out - direct_down).abs().max()),
        "rel_l2": float(torch.linalg.vector_norm(down_out - direct_down) / (torch.linalg.vector_norm(direct_down) or 1.0)),
        "expert_seconds": expert_s,
        "expert_max_abs_diff": float((expert_out - direct_down).abs().max()),
        "expert_rel_l2": float(torch.linalg.vector_norm(expert_out - direct_down) / (torch.linalg.vector_norm(direct_down) or 1.0)),
    }


def run(args: argparse.Namespace) -> dict:
    cfg = qwen.load_json(os.path.join(args.local_dir, "config.json"))
    index = qwen.load_json(os.path.join(args.local_dir, "model.safetensors.index.json"))
    q4, qbytes = qwen.source_expert_q4(args.local_dir, index, cfg, args.layer, args.expert)
    mats = qwen.dequant_expert_q4(cfg, args.layer, q4)
    torch.manual_seed(args.seed)
    if args.batch_size > 1:
        x = torch.randn(args.batch_size, cfg["text_config"]["hidden_size"])
    else:
        x = torch.randn(cfg["text_config"]["hidden_size"])

    dense_out, dense_s = bench(lambda: qwen.apply_expert(mats, x), args.iters)
    dequant_out, dequant_s = bench(lambda: qwen.apply_expert(qwen.dequant_expert_q4(cfg, args.layer, q4), x), args.iters)
    direct_out, direct_s = bench(lambda: qwen.apply_expert_q4(cfg, args.layer, q4, x), args.iters)
    _dequant_mats, dequant_only_s = bench(lambda: qwen.dequant_expert_q4(cfg, args.layer, q4), args.iters)
    direct_gate, direct_gate_s = bench(lambda: qwen.q4_proj(cfg, args.layer, "gate_proj", q4, x), args.iters)
    direct_up, direct_up_s = bench(lambda: qwen.q4_proj(cfg, args.layer, "up_proj", q4, x), args.iters)
    mid = F.silu(direct_gate) * direct_up
    _direct_down, direct_down_s = bench(lambda: qwen.q4_proj(cfg, args.layer, "down_proj", q4, mid), args.iters)
    diff = direct_out - dense_out
    return {
        "kind": "qwen_q4_matvec_probe",
        "layer": args.layer,
        "expert": args.expert,
        "iters": args.iters,
        "batch_size": args.batch_size,
        "q4_bytes": qbytes,
        "dense_dequant_bytes": qwen.mats_nbytes(mats),
        "dense_seconds": dense_s,
        "dequant_only_seconds": dequant_only_s,
        "dequant_each_seconds": dequant_s,
        "direct_seconds": direct_s,
        "direct_stage_seconds": {
            "gate_proj": direct_gate_s,
            "up_proj": direct_up_s,
            "down_proj": direct_down_s,
            "sum": direct_gate_s + direct_up_s + direct_down_s,
        },
        "native_c": native_stage_profile(args, cfg, q4, x, direct_gate, direct_up),
        "direct_vs_dequant_each_speedup": dequant_s / direct_s if direct_s else None,
        "direct_vs_dense_matvec_speedup": dense_s / direct_s if direct_s else None,
        "max_abs_diff": float(diff.abs().max()),
        "rel_l2": float(torch.linalg.vector_norm(diff) / (torch.linalg.vector_norm(dense_out) or 1.0)),
        "max_rss_bytes": qwen.max_rss_bytes(),
    }


def self_test() -> None:
    q = torch.tensor([[0x76543210]], dtype=torch.uint32)
    scales = torch.ones((1, 1), dtype=torch.float32)
    biases = torch.zeros((1, 1), dtype=torch.float32)
    x = torch.arange(8, dtype=torch.float32)
    assert torch.allclose(qwen.qmatvec(q, scales, biases, 4, 8, x), qwen.dequant_matrix(q, scales, biases, 4, 8) @ x)
    xb = torch.stack([x, x + 1], dim=0)
    assert torch.allclose(qwen.qmatmul(q, scales, biases, 4, 8, xb), xb @ qwen.dequant_matrix(q, scales, biases, 4, 8).T)
    q64 = torch.tensor([[0x76543210] * 8], dtype=torch.uint32)
    s64 = torch.ones((1, 1), dtype=torch.bfloat16)
    b64 = torch.zeros((1, 1), dtype=torch.bfloat16)
    x64 = torch.arange(64, dtype=torch.float32)
    cdll = compile_native_c()
    native = native_q4_proj(cdll, q64, s64, b64, x64)
    assert torch.allclose(native, qwen.qmatvec(q64, s64, b64, 4, 64, x64))
    q64x64 = torch.tensor([[0x76543210] * 8] * 64, dtype=torch.uint32)
    s64x64 = torch.ones((64, 1), dtype=torch.bfloat16)
    b64x64 = torch.zeros((64, 1), dtype=torch.bfloat16)
    q4 = {"gate_proj": (q64x64, s64x64, b64x64), "up_proj": (q64x64, s64x64, b64x64), "down_proj": (q64x64, s64x64, b64x64)}
    gate = native_q4_proj(cdll, *q4["gate_proj"], x64)
    up = native_q4_proj(cdll, *q4["up_proj"], x64)
    down = native_q4_proj(cdll, *q4["down_proj"], F.silu(gate) * up)
    assert torch.allclose(native_q4_expert(cdll, q4, x64), down)
    print("self-test passed")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir")
    p.add_argument("--layer", type=int, default=30)
    p.add_argument("--expert", type=int, default=160)
    p.add_argument("--iters", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--max-rss-gb", type=float, default=8.0)
    p.add_argument("--native-c", action="store_true")
    p.add_argument("--out")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not args.local_dir:
        p.error("--local-dir is required unless --self-test is used")
    doc = run(args)
    memguard.annotate_rss(doc, args.max_rss_gb)
    text = json.dumps(doc, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0 if doc["max_rss_within_limit"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
