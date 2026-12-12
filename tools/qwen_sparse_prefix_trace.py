#!/usr/bin/env python3
"""Sparse prefix runner for Qwen3.6 MLX layers 0..N.

Runs linear-attention layers exactly enough for tracing, then applies a sparse
MoE approximation: shared expert is computed, routed experts are computed only
when present in the generated K32 pack.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import resource
import stat
import subprocess
import sys
import tempfile
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(__file__))
import qwen_memory_guard as memguard  # noqa: E402
from qwen_current_status import compression_gate  # noqa: E402


PROJS = ("gate_proj", "up_proj", "down_proj")
Q4_CACHE = None
Q4_PACKED_CACHE = None
Q4_PACKED_LAYER_CACHES = None
LOWBIT_LINEAR_CACHE = None
NATIVE_Q4_ENABLED = False
NATIVE_MOE_LAYER_ENABLED = False
NATIVE_LOWBIT_LINEAR_ENABLED = False
NATIVE_Q4 = None
NATIVE_EXPERT_POOL = None
NATIVE_EXPERT_WORKERS = 0
NATIVE_LOWBIT_KERNEL_REQUESTED = "auto"
NATIVE_Q4_STATS = {}
Q4_IO_STATS = {}


NATIVE_Q4_C = r"""
#include <stdint.h>
#include <string.h>
#include <math.h>
#if defined(__aarch64__) && defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#define BITAI_ARM64_NEON 1
#include <arm_neon.h>
#else
#define BITAI_ARM64_NEON 0
#endif

enum {
    LOWBIT_BACKEND_AUTO = 0,
    LOWBIT_BACKEND_SCALAR = 1,
    LOWBIT_BACKEND_NEON = 2
};

static int lowbit_backend_requested = LOWBIT_BACKEND_AUTO;

int lowbit_neon_available(void) {
#if BITAI_ARM64_NEON
    return 1;
#else
    return 0;
#endif
}

int lowbit_get_backend(void) {
    if (lowbit_backend_requested == LOWBIT_BACKEND_AUTO) {
        return lowbit_neon_available() ? LOWBIT_BACKEND_NEON : LOWBIT_BACKEND_SCALAR;
    }
    return lowbit_backend_requested;
}

int lowbit_set_backend(int backend) {
    if (backend < LOWBIT_BACKEND_AUTO || backend > LOWBIT_BACKEND_NEON) return -2;
    if (backend == LOWBIT_BACKEND_NEON && !lowbit_neon_available()) return -1;
    lowbit_backend_requested = backend;
    return lowbit_get_backend();
}

static inline float bf16_to_f32(uint16_t x) {
    uint32_t u = ((uint32_t)x) << 16;
    float f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

static void q4_matvec_bf16_scalar(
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
        for (int k = 0; k < group_size; k++) s += xg[k];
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

static void q8_matvec_bf16_scalar(
    const uint32_t * restrict q,
    const uint16_t * restrict scales,
    const uint16_t * restrict biases,
    const float * restrict x,
    float * restrict out,
    int rows,
    int groups,
    int group_size
) {
    const int words_per_group = group_size / 4;
    float xsum[64];
    for (int g = 0; g < groups; g++) {
        const float *xg = x + (int64_t)g * group_size;
        float s = 0.0f;
        for (int k = 0; k < group_size; k++) s += xg[k];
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
                const float *xw = xg + w * 4;
                code_dot += (float)( word        & 255u) * xw[0];
                code_dot += (float)((word >>  8) & 255u) * xw[1];
                code_dot += (float)((word >> 16) & 255u) * xw[2];
                code_dot += (float)((word >> 24) & 255u) * xw[3];
            }
            acc += code_dot * bf16_to_f32(row_s[g]) + xsum[g] * bf16_to_f32(row_b[g]);
        }
        out[r] = acc;
    }
}

#if BITAI_ARM64_NEON
static inline float neon_dot_u8_f32_16(uint8x16_t codes, const float * restrict x) {
    uint16x8_t codes_lo16 = vmovl_u8(vget_low_u8(codes));
    uint16x8_t codes_hi16 = vmovl_u8(vget_high_u8(codes));
    uint32x4_t codes0 = vmovl_u16(vget_low_u16(codes_lo16));
    uint32x4_t codes1 = vmovl_u16(vget_high_u16(codes_lo16));
    uint32x4_t codes2 = vmovl_u16(vget_low_u16(codes_hi16));
    uint32x4_t codes3 = vmovl_u16(vget_high_u16(codes_hi16));
    float32x4_t acc = vmulq_f32(vcvtq_f32_u32(codes0), vld1q_f32(x));
    acc = vmlaq_f32(acc, vcvtq_f32_u32(codes1), vld1q_f32(x + 4));
    acc = vmlaq_f32(acc, vcvtq_f32_u32(codes2), vld1q_f32(x + 8));
    acc = vmlaq_f32(acc, vcvtq_f32_u32(codes3), vld1q_f32(x + 12));
    return vaddvq_f32(acc);
}

static inline float neon_sum_f32_64(const float * restrict x) {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (int k = 0; k < 64; k += 8) {
        acc0 = vaddq_f32(acc0, vld1q_f32(x + k));
        acc1 = vaddq_f32(acc1, vld1q_f32(x + k + 4));
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
}

static inline float neon_q4_dot_group64(const uint32_t * restrict q, const float * restrict x) {
    const uint8_t *packed = (const uint8_t *)q;
    const uint8x16_t mask = vdupq_n_u8(15u);
    uint8x16_t bytes0 = vld1q_u8(packed);
    uint8x16_t bytes1 = vld1q_u8(packed + 16);
    uint8x16_t lo0 = vandq_u8(bytes0, mask);
    uint8x16_t hi0 = vshrq_n_u8(bytes0, 4);
    uint8x16_t lo1 = vandq_u8(bytes1, mask);
    uint8x16_t hi1 = vshrq_n_u8(bytes1, 4);
    return neon_dot_u8_f32_16(vzip1q_u8(lo0, hi0), x)
        + neon_dot_u8_f32_16(vzip2q_u8(lo0, hi0), x + 16)
        + neon_dot_u8_f32_16(vzip1q_u8(lo1, hi1), x + 32)
        + neon_dot_u8_f32_16(vzip2q_u8(lo1, hi1), x + 48);
}

static inline float neon_q8_dot_group64(const uint32_t * restrict q, const float * restrict x) {
    const uint8_t *codes = (const uint8_t *)q;
    return neon_dot_u8_f32_16(vld1q_u8(codes), x)
        + neon_dot_u8_f32_16(vld1q_u8(codes + 16), x + 16)
        + neon_dot_u8_f32_16(vld1q_u8(codes + 32), x + 32)
        + neon_dot_u8_f32_16(vld1q_u8(codes + 48), x + 48);
}

static void q4_matvec_bf16_neon64(
    const uint32_t * restrict q,
    const uint16_t * restrict scales,
    const uint16_t * restrict biases,
    const float * restrict x,
    float * restrict out,
    int rows,
    int groups
) {
    float xsum[groups];
    for (int g = 0; g < groups; g++) xsum[g] = neon_sum_f32_64(x + (int64_t)g * 64);
    for (int r = 0; r < rows; r++) {
        float acc = 0.0f;
        const uint32_t *row_q = q + (int64_t)r * groups * 8;
        const uint16_t *row_s = scales + (int64_t)r * groups;
        const uint16_t *row_b = biases + (int64_t)r * groups;
        for (int g = 0; g < groups; g++) {
            const float *xg = x + (int64_t)g * 64;
            float code_dot = neon_q4_dot_group64(row_q + g * 8, xg);
            acc += code_dot * bf16_to_f32(row_s[g]) + xsum[g] * bf16_to_f32(row_b[g]);
        }
        out[r] = acc;
    }
}

static void q8_matvec_bf16_neon64(
    const uint32_t * restrict q,
    const uint16_t * restrict scales,
    const uint16_t * restrict biases,
    const float * restrict x,
    float * restrict out,
    int rows,
    int groups
) {
    float xsum[groups];
    for (int g = 0; g < groups; g++) xsum[g] = neon_sum_f32_64(x + (int64_t)g * 64);
    for (int r = 0; r < rows; r++) {
        float acc = 0.0f;
        const uint32_t *row_q = q + (int64_t)r * groups * 16;
        const uint16_t *row_s = scales + (int64_t)r * groups;
        const uint16_t *row_b = biases + (int64_t)r * groups;
        for (int g = 0; g < groups; g++) {
            const float *xg = x + (int64_t)g * 64;
            float code_dot = neon_q8_dot_group64(row_q + g * 16, xg);
            acc += code_dot * bf16_to_f32(row_s[g]) + xsum[g] * bf16_to_f32(row_b[g]);
        }
        out[r] = acc;
    }
}
#endif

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
#if BITAI_ARM64_NEON
    if (group_size == 64 && lowbit_get_backend() == LOWBIT_BACKEND_NEON) {
        q4_matvec_bf16_neon64(q, scales, biases, x, out, rows, groups);
        return;
    }
#endif
    q4_matvec_bf16_scalar(q, scales, biases, x, out, rows, groups, group_size);
}

void q8_matvec_bf16(
    const uint32_t * restrict q,
    const uint16_t * restrict scales,
    const uint16_t * restrict biases,
    const float * restrict x,
    float * restrict out,
    int rows,
    int groups,
    int group_size
) {
#if BITAI_ARM64_NEON
    if (group_size == 64 && lowbit_get_backend() == LOWBIT_BACKEND_NEON) {
        q8_matvec_bf16_neon64(q, scales, biases, x, out, rows, groups);
        return;
    }
#endif
    q8_matvec_bf16_scalar(q, scales, biases, x, out, rows, groups, group_size);
}

void q4_expert_bf16(
    const uint32_t * restrict gate_q, const uint16_t * restrict gate_scales, const uint16_t * restrict gate_biases,
    const uint32_t * restrict up_q, const uint16_t * restrict up_scales, const uint16_t * restrict up_biases,
    const uint32_t * restrict down_q, const uint16_t * restrict down_scales, const uint16_t * restrict down_biases,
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
    for (int i = 0; i < intermediate_size; i++) mid[i] = (gate[i] / (1.0f + expf(-gate[i]))) * up[i];
    q4_matvec_bf16(down_q, down_scales, down_biases, mid, out, hidden_size, intermediate_size / group_size, group_size);
}

static inline void q4_matvec_bf16_accum_scalar(
    const uint32_t * restrict q,
    const uint16_t * restrict scales,
    const uint16_t * restrict biases,
    const float * restrict x,
    float * restrict out,
    int rows,
    int groups,
    int group_size,
    float weight
) {
    const int words_per_group = group_size / 8;
    float xsum[64];
    for (int g = 0; g < groups; g++) {
        const float *xg = x + (int64_t)g * group_size;
        float s = 0.0f;
        for (int k = 0; k < group_size; k++) s += xg[k];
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
        out[r] += acc * weight;
    }
}

#if BITAI_ARM64_NEON
static inline void q4_matvec_bf16_accum_neon64(
    const uint32_t * restrict q,
    const uint16_t * restrict scales,
    const uint16_t * restrict biases,
    const float * restrict x,
    float * restrict out,
    int rows,
    int groups,
    float weight
) {
    float xsum[groups];
    for (int g = 0; g < groups; g++) xsum[g] = neon_sum_f32_64(x + (int64_t)g * 64);
    for (int r = 0; r < rows; r++) {
        float acc = 0.0f;
        const uint32_t *row_q = q + (int64_t)r * groups * 8;
        const uint16_t *row_s = scales + (int64_t)r * groups;
        const uint16_t *row_b = biases + (int64_t)r * groups;
        for (int g = 0; g < groups; g++) {
            const float *xg = x + (int64_t)g * 64;
            float code_dot = neon_q4_dot_group64(row_q + g * 8, xg);
            acc += code_dot * bf16_to_f32(row_s[g]) + xsum[g] * bf16_to_f32(row_b[g]);
        }
        out[r] += acc * weight;
    }
}
#endif

static inline void q4_matvec_bf16_accum(
    const uint32_t * restrict q,
    const uint16_t * restrict scales,
    const uint16_t * restrict biases,
    const float * restrict x,
    float * restrict out,
    int rows,
    int groups,
    int group_size,
    float weight
) {
#if BITAI_ARM64_NEON
    if (group_size == 64 && lowbit_get_backend() == LOWBIT_BACKEND_NEON) {
        q4_matvec_bf16_accum_neon64(q, scales, biases, x, out, rows, groups, weight);
        return;
    }
#endif
    q4_matvec_bf16_accum_scalar(q, scales, biases, x, out, rows, groups, group_size, weight);
}

void q4_moe_layer_bf16(
    const void * const * restrict gate_qs,
    const void * const * restrict gate_scales,
    const void * const * restrict gate_biases,
    const void * const * restrict up_qs,
    const void * const * restrict up_scales,
    const void * const * restrict up_biases,
    const void * const * restrict down_qs,
    const void * const * restrict down_scales,
    const void * const * restrict down_biases,
    const float * restrict weights,
    int expert_count,
    const float * restrict x,
    float * restrict out,
    int hidden_size,
    int intermediate_size,
    int group_size
) {
    float gate[4096];
    float up[4096];
    float mid[4096];
    for (int h = 0; h < hidden_size; h++) out[h] = 0.0f;
    for (int e = 0; e < expert_count; e++) {
        q4_matvec_bf16(
            (const uint32_t *)gate_qs[e],
            (const uint16_t *)gate_scales[e],
            (const uint16_t *)gate_biases[e],
            x,
            gate,
            intermediate_size,
            hidden_size / group_size,
            group_size
        );
        q4_matvec_bf16(
            (const uint32_t *)up_qs[e],
            (const uint16_t *)up_scales[e],
            (const uint16_t *)up_biases[e],
            x,
            up,
            intermediate_size,
            hidden_size / group_size,
            group_size
        );
        for (int i = 0; i < intermediate_size; i++) mid[i] = (gate[i] / (1.0f + expf(-gate[i]))) * up[i];
        q4_matvec_bf16_accum(
            (const uint32_t *)down_qs[e],
            (const uint16_t *)down_scales[e],
            (const uint16_t *)down_biases[e],
            mid,
            out,
            hidden_size,
            intermediate_size / group_size,
            group_size,
            weights[e]
        );
    }
}
"""


def max_rss_bytes() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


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


def pack_slice(pack_dir: str, shard: str, name: str, row_idx: int) -> torch.Tensor:
    with safe_open(os.path.join(pack_dir, shard), framework="pt", device="cpu") as f:
        return f.get_slice(name)[row_idx]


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


def qmatvec(q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, bits: int, group: int, x: torch.Tensor) -> torch.Tensor:
    rows, groups = scales.shape
    per_word = 32 // bits
    words_per_group = group // per_word
    words = q.to(torch.int64).reshape(rows, groups, words_per_group)
    shifts = torch.arange(0, 32, bits, dtype=torch.int64)
    codes = ((words[..., None] >> shifts[:per_word]) & ((1 << bits) - 1)).reshape(rows, groups, group).float()
    xg = x.float().reshape(groups, group)
    code_dot = (codes * xg[None, :, :]).sum(dim=2)
    bias_dot = biases.float() * xg.sum(dim=1)[None, :]
    return (code_dot * scales.float() + bias_dot).sum(dim=1)


def qmatmul(q: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, bits: int, group: int, x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 1:
        return qmatvec(q, scales, biases, bits, group, x)
    rows, groups = scales.shape
    per_word = 32 // bits
    words_per_group = group // per_word
    words = q.to(torch.int64).reshape(rows, groups, words_per_group)
    shifts = torch.arange(0, 32, bits, dtype=torch.int64)
    codes = ((words[..., None] >> shifts[:per_word]) & ((1 << bits) - 1)).reshape(rows, groups, group).float()
    xg = x.float().reshape(x.shape[0], groups, group)
    code_dot = torch.einsum("rgh,bgh->brg", codes, xg)
    bias_dot = biases.float()[None, :, :] * xg.sum(dim=2)[:, None, :]
    return (code_dot * scales.float()[None, :, :] + bias_dot).sum(dim=2)


def native_q4_cdll():
    global NATIVE_Q4
    if NATIVE_Q4 is not None:
        return NATIVE_Q4
    default_cache_dir = os.path.expanduser(
        "~/Library/Caches/BitAi/native"
        if sys.platform == "darwin"
        else os.path.join(os.environ.get("XDG_CACHE_HOME", "~/.cache"), "bitai", "native")
    )
    cache_dir = os.environ.get("BITAI_NATIVE_CACHE_DIR", default_cache_dir)
    cache_key = hashlib.sha256(f"signed-v2:{sys.platform}:{os.uname().machine}:{NATIVE_Q4_C}".encode()).hexdigest()[:16]
    try:
        os.makedirs(cache_dir, mode=0o700, exist_ok=True)
        os.chmod(cache_dir, 0o700)
    except PermissionError:
        cache_dir = os.path.join(tempfile.gettempdir(), f"bitai-native-{os.getuid()}")
        os.makedirs(cache_dir, mode=0o700, exist_ok=True)
        os.chmod(cache_dir, 0o700)
    cache_dir_stat = os.stat(cache_dir)
    if cache_dir_stat.st_uid != os.getuid():
        raise PermissionError(f"native cache is not owned by the current user: {cache_dir}")
    lib = os.path.join(cache_dir, f"q4-{cache_key}.dylib")

    def valid_cached_library() -> bool:
        try:
            info = os.lstat(lib)
        except FileNotFoundError:
            return False
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o022:
            return False
        if sys.platform == "darwin":
            check = subprocess.run(["codesign", "--verify", "--strict", lib], capture_output=True)
            return check.returncode == 0
        return True

    cache_hit = valid_cached_library()
    if not cache_hit and os.path.lexists(lib):
        os.unlink(lib)
    if not cache_hit:
        with tempfile.TemporaryDirectory(prefix="qwen-q4-build-", dir=cache_dir) as tmp:
            src = os.path.join(tmp, "q4.c")
            built_lib = os.path.join(tmp, "libq4.dylib")
            with open(src, "w", encoding="utf-8") as f:
                f.write(NATIVE_Q4_C)
            try:
                subprocess.run(["cc", "-Ofast", "-march=native", "-shared", "-fPIC", src, "-o", built_lib], check=True, capture_output=True)
            except subprocess.CalledProcessError:
                subprocess.run(["cc", "-O3", "-shared", "-fPIC", src, "-o", built_lib], check=True)
            if sys.platform == "darwin":
                subprocess.run(["codesign", "--force", "--sign", "-", built_lib], check=True, capture_output=True)
            os.replace(built_lib, lib)
    try:
        cdll = ctypes.CDLL(lib)
    except OSError:
        if cache_hit:
            os.unlink(lib)
            return native_q4_cdll()
        raise
    cdll._cache_hit = cache_hit
    ptr = ctypes.c_void_p
    cdll.lowbit_neon_available.argtypes = []
    cdll.lowbit_neon_available.restype = ctypes.c_int
    cdll.lowbit_get_backend.argtypes = []
    cdll.lowbit_get_backend.restype = ctypes.c_int
    cdll.lowbit_set_backend.argtypes = [ctypes.c_int]
    cdll.lowbit_set_backend.restype = ctypes.c_int
    cdll.q4_matvec_bf16.argtypes = [ptr, ptr, ptr, ptr, ptr, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    cdll.q4_matvec_bf16.restype = None
    cdll.q8_matvec_bf16.argtypes = [ptr, ptr, ptr, ptr, ptr, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    cdll.q8_matvec_bf16.restype = None
    cdll.q4_expert_bf16.argtypes = [ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    cdll.q4_expert_bf16.restype = None
    ptr_array = ctypes.POINTER(ctypes.c_void_p)
    cdll.q4_moe_layer_bf16.argtypes = [
        ptr_array, ptr_array, ptr_array,
        ptr_array, ptr_array, ptr_array,
        ptr_array, ptr_array, ptr_array,
        ptr, ctypes.c_int, ptr, ptr, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    cdll.q4_moe_layer_bf16.restype = None
    backend_id = {"auto": 0, "scalar": 1, "neon": 2}[NATIVE_LOWBIT_KERNEL_REQUESTED]
    if cdll.lowbit_set_backend(backend_id) < 0:
        raise RuntimeError(f"native low-bit backend is unavailable: {NATIVE_LOWBIT_KERNEL_REQUESTED}")
    NATIVE_Q4 = cdll
    return cdll


def configure_native_lowbit_kernel(backend: str) -> None:
    global NATIVE_LOWBIT_KERNEL_REQUESTED
    backend = str(backend).lower()
    if backend not in ("auto", "scalar", "neon"):
        raise ValueError(f"unknown native low-bit backend: {backend}")
    if backend == "neon" and (os.uname().machine != "arm64" or sys.byteorder != "little"):
        raise RuntimeError("native low-bit NEON backend requires little-endian ARM64")
    NATIVE_LOWBIT_KERNEL_REQUESTED = backend
    if NATIVE_Q4 is not None:
        result = NATIVE_Q4.lowbit_set_backend({"auto": 0, "scalar": 1, "neon": 2}[backend])
        if result < 0:
            raise RuntimeError(f"native low-bit backend is unavailable: {backend}")


def native_lowbit_kernel_status() -> dict:
    available = os.uname().machine == "arm64" and sys.byteorder == "little"
    effective = ("neon" if available else "scalar") if NATIVE_LOWBIT_KERNEL_REQUESTED == "auto" else NATIVE_LOWBIT_KERNEL_REQUESTED
    if NATIVE_Q4 is not None:
        available = bool(NATIVE_Q4.lowbit_neon_available())
        effective = {1: "scalar", 2: "neon"}.get(int(NATIVE_Q4.lowbit_get_backend()), "unknown")
    return {
        "requested": NATIVE_LOWBIT_KERNEL_REQUESTED,
        "effective": effective,
        "neon_available": available,
    }


def configure_native_q4(enabled: bool) -> None:
    global NATIVE_Q4_ENABLED, NATIVE_Q4_STATS, Q4_IO_STATS
    NATIVE_Q4_ENABLED = bool(enabled)
    NATIVE_Q4_STATS = {
        "expert_calls": 0,
        "fused_expert_calls": 0,
        "parallel_moe_calls": 0,
        "parallel_expert_slots": 0,
        "parallel_native_s": 0.0,
        "parallel_kernel_s": 0.0,
        "sequential_native_calls": 0,
        "sequential_native_s": 0.0,
        "sequential_kernel_s": 0.0,
        "fallback_expert_calls": 0,
        "python_expert_calls": 0,
        "moe_layer_calls": 0,
        "moe_layer_expert_slots": 0,
        "moe_layer_fallback_calls": 0,
        "native_moe_layer_s": 0.0,
        "native_moe_layer_prepare_s": 0.0,
        "linear_calls": 0,
        "native_linear_calls": 0,
        "python_linear_calls": 0,
        "head_calls": 0,
        "native_head_calls": 0,
        "python_head_calls": 0,
        "native_expert_s": 0.0,
        "native_kernel_s": 0.0,
        "python_expert_s": 0.0,
        "q4_matvec_calls": 0,
        "q4_matvec_s": 0.0,
        "q8_matvec_calls": 0,
        "q8_matvec_s": 0.0,
        "lowbit_matvec_s": 0.0,
    }
    Q4_IO_STATS = {
        "packed_payload_loads": 0,
        "packed_payload_load_s": 0.0,
    }
    if NATIVE_Q4_ENABLED:
        native_q4_cdll()
        configure_native_expert_pool()
    else:
        configure_native_expert_pool(0)


def configure_native_expert_pool(workers: int | None = None) -> None:
    global NATIVE_EXPERT_POOL, NATIVE_EXPERT_WORKERS
    if workers is None:
        apple_silicon_workers = min(8, os.cpu_count() or 1) if sys.platform == "darwin" and os.uname().machine == "arm64" else 0
        workers = int(os.environ.get("BITAI_Q4_EXPERT_WORKERS", apple_silicon_workers))
    workers = max(0, min(8, int(workers)))
    if workers == NATIVE_EXPERT_WORKERS:
        return
    if NATIVE_EXPERT_POOL is not None:
        NATIVE_EXPERT_POOL.shutdown()
    NATIVE_EXPERT_WORKERS = workers
    NATIVE_EXPERT_POOL = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="bitai-q4") if workers > 1 else None


def configure_native_moe_layer(enabled: bool) -> None:
    global NATIVE_MOE_LAYER_ENABLED
    NATIVE_MOE_LAYER_ENABLED = bool(enabled)
    if NATIVE_MOE_LAYER_ENABLED:
        native_q4_cdll()


def configure_native_lowbit_linear(enabled: bool) -> None:
    global NATIVE_LOWBIT_LINEAR_ENABLED
    NATIVE_LOWBIT_LINEAR_ENABLED = bool(enabled)
    NATIVE_Q4_STATS.setdefault("linear_calls", 0)
    NATIVE_Q4_STATS.setdefault("native_linear_calls", 0)
    NATIVE_Q4_STATS.setdefault("python_linear_calls", 0)
    NATIVE_Q4_STATS.setdefault("q4_matvec_calls", 0)
    NATIVE_Q4_STATS.setdefault("q4_matvec_s", 0.0)
    NATIVE_Q4_STATS.setdefault("q8_matvec_calls", 0)
    NATIVE_Q4_STATS.setdefault("q8_matvec_s", 0.0)
    NATIVE_Q4_STATS.setdefault("lowbit_matvec_s", 0.0)
    if NATIVE_LOWBIT_LINEAR_ENABLED:
        native_q4_cdll()


def native_q4_proj(q, scales, biases, x: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 1
    q = q.contiguous()
    scales = scales.contiguous()
    biases = biases.contiguous()
    x = x.float().contiguous()
    out = torch.empty(scales.shape[0], dtype=torch.float32)
    start = time.perf_counter()
    try:
        native_q4_cdll().q4_matvec_bf16(
            ctypes.c_void_p(q.data_ptr()),
            ctypes.c_void_p(scales.data_ptr()),
            ctypes.c_void_p(biases.data_ptr()),
            ctypes.c_void_p(x.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            int(scales.shape[0]),
            int(scales.shape[1]),
            64,
        )
    finally:
        elapsed = time.perf_counter() - start
        NATIVE_Q4_STATS["q4_matvec_calls"] = NATIVE_Q4_STATS.get("q4_matvec_calls", 0) + 1
        NATIVE_Q4_STATS["q4_matvec_s"] = NATIVE_Q4_STATS.get("q4_matvec_s", 0.0) + elapsed
        NATIVE_Q4_STATS["lowbit_matvec_s"] = NATIVE_Q4_STATS.get("lowbit_matvec_s", 0.0) + elapsed
    return out


def native_q8_proj(q, scales, biases, x: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 1
    q = q.contiguous()
    scales = scales.contiguous()
    biases = biases.contiguous()
    x = x.float().contiguous()
    out = torch.empty(scales.shape[0], dtype=torch.float32)
    start = time.perf_counter()
    try:
        native_q4_cdll().q8_matvec_bf16(
            ctypes.c_void_p(q.data_ptr()),
            ctypes.c_void_p(scales.data_ptr()),
            ctypes.c_void_p(biases.data_ptr()),
            ctypes.c_void_p(x.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            int(scales.shape[0]),
            int(scales.shape[1]),
            64,
        )
    finally:
        elapsed = time.perf_counter() - start
        NATIVE_Q4_STATS["q8_matvec_calls"] = NATIVE_Q4_STATS.get("q8_matvec_calls", 0) + 1
        NATIVE_Q4_STATS["q8_matvec_s"] = NATIVE_Q4_STATS.get("q8_matvec_s", 0.0) + elapsed
        NATIVE_Q4_STATS["lowbit_matvec_s"] = NATIVE_Q4_STATS.get("lowbit_matvec_s", 0.0) + elapsed
    return out


def native_q4_expert_raw(q4: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]], x: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 1
    gate = tuple(t.contiguous() for t in q4["gate_proj"])
    up = tuple(t.contiguous() for t in q4["up_proj"])
    down = tuple(t.contiguous() for t in q4["down_proj"])
    x = x.float().contiguous()
    out = torch.empty(down[1].shape[0], dtype=torch.float32)
    native_q4_cdll().q4_expert_bf16(
        ctypes.c_void_p(gate[0].data_ptr()), ctypes.c_void_p(gate[1].data_ptr()), ctypes.c_void_p(gate[2].data_ptr()),
        ctypes.c_void_p(up[0].data_ptr()), ctypes.c_void_p(up[1].data_ptr()), ctypes.c_void_p(up[2].data_ptr()),
        ctypes.c_void_p(down[0].data_ptr()), ctypes.c_void_p(down[1].data_ptr()), ctypes.c_void_p(down[2].data_ptr()),
        ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(out.data_ptr()),
        int(out.numel()), int(gate[1].shape[0]), 64,
    )
    return out


def native_q4_expert(q4: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]], x: torch.Tensor) -> torch.Tensor:
    start = time.perf_counter()
    try:
        return native_q4_expert_raw(q4, x)
    finally:
        elapsed = time.perf_counter() - start
        NATIVE_Q4_STATS["native_kernel_s"] = NATIVE_Q4_STATS.get("native_kernel_s", 0.0) + elapsed
        NATIVE_Q4_STATS["sequential_kernel_s"] = NATIVE_Q4_STATS.get("sequential_kernel_s", 0.0) + elapsed


def native_q4_moe_layer(q4s: list[dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]], weights: list[float], x: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 1
    assert len(q4s) == len(weights)
    if not q4s:
        return torch.zeros_like(x.float())
    prepare_start = time.perf_counter()
    contiguous = []
    for q4 in q4s:
        contiguous.append({proj: tuple(t.contiguous() for t in q4[proj]) for proj in PROJS})
    n = len(contiguous)
    array_t = ctypes.c_void_p * n

    def ptrs(proj: str, item: int):
        return array_t(*(ctypes.c_void_p(q4[proj][item].data_ptr()) for q4 in contiguous))

    weight_tensor = torch.tensor(weights, dtype=torch.float32).contiguous()
    x = x.float().contiguous()
    out = torch.empty(contiguous[0]["down_proj"][1].shape[0], dtype=torch.float32)
    gate_qs, gate_scales, gate_biases = ptrs("gate_proj", 0), ptrs("gate_proj", 1), ptrs("gate_proj", 2)
    up_qs, up_scales, up_biases = ptrs("up_proj", 0), ptrs("up_proj", 1), ptrs("up_proj", 2)
    down_qs, down_scales, down_biases = ptrs("down_proj", 0), ptrs("down_proj", 1), ptrs("down_proj", 2)
    NATIVE_Q4_STATS["native_moe_layer_prepare_s"] = NATIVE_Q4_STATS.get("native_moe_layer_prepare_s", 0.0) + (time.perf_counter() - prepare_start)
    start = time.perf_counter()
    try:
        native_q4_cdll().q4_moe_layer_bf16(
            gate_qs, gate_scales, gate_biases,
            up_qs, up_scales, up_biases,
            down_qs, down_scales, down_biases,
            ctypes.c_void_p(weight_tensor.data_ptr()),
            int(n),
            ctypes.c_void_p(x.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            int(out.numel()),
            int(contiguous[0]["gate_proj"][1].shape[0]),
            64,
        )
    finally:
        NATIVE_Q4_STATS["native_kernel_s"] = NATIVE_Q4_STATS.get("native_kernel_s", 0.0) + (time.perf_counter() - start)
    return out


def native_q4_compatible(cfg: dict, layer_idx: int, q4: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]], x: torch.Tensor) -> bool:
    if x.ndim != 1:
        return False
    for proj in PROJS:
        prefix = f"language_model.model.layers.{layer_idx}.mlp.switch_mlp.{proj}"
        qcfg = cfg["quantization"][prefix]
        q, scales, biases = q4[proj]
        if qcfg["bits"] != 4 or qcfg["group_size"] != 64:
            return False
        if q.dtype != torch.uint32 or scales.dtype != torch.bfloat16 or biases.dtype != torch.bfloat16:
            return False
    return True


def apply_weighted_experts_q4(cfg: dict, layer_idx: int, q4s: list[dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]], weights: list[float], x: torch.Tensor) -> torch.Tensor:
    if not q4s:
        return torch.zeros_like(x.float())
    if NATIVE_MOE_LAYER_ENABLED and NATIVE_Q4_ENABLED and all(native_q4_compatible(cfg, layer_idx, q4, x) for q4 in q4s):
        NATIVE_Q4_STATS["expert_calls"] = NATIVE_Q4_STATS.get("expert_calls", 0) + len(q4s)
        NATIVE_Q4_STATS["fused_expert_calls"] = NATIVE_Q4_STATS.get("fused_expert_calls", 0) + len(q4s)
        NATIVE_Q4_STATS["moe_layer_calls"] = NATIVE_Q4_STATS.get("moe_layer_calls", 0) + 1
        NATIVE_Q4_STATS["moe_layer_expert_slots"] = NATIVE_Q4_STATS.get("moe_layer_expert_slots", 0) + len(q4s)
        start = time.perf_counter()
        try:
            return native_q4_moe_layer(q4s, weights, x)
        finally:
            elapsed = time.perf_counter() - start
            NATIVE_Q4_STATS["native_expert_s"] = NATIVE_Q4_STATS.get("native_expert_s", 0.0) + elapsed
            NATIVE_Q4_STATS["native_moe_layer_s"] = NATIVE_Q4_STATS.get("native_moe_layer_s", 0.0) + elapsed
    if len(q4s) > 1 and NATIVE_EXPERT_POOL is not None and NATIVE_Q4_ENABLED and all(native_q4_compatible(cfg, layer_idx, q4, x) for q4 in q4s):
        NATIVE_Q4_STATS["expert_calls"] = NATIVE_Q4_STATS.get("expert_calls", 0) + len(q4s)
        NATIVE_Q4_STATS["fused_expert_calls"] = NATIVE_Q4_STATS.get("fused_expert_calls", 0) + len(q4s)
        NATIVE_Q4_STATS["parallel_moe_calls"] = NATIVE_Q4_STATS.get("parallel_moe_calls", 0) + 1
        NATIVE_Q4_STATS["parallel_expert_slots"] = NATIVE_Q4_STATS.get("parallel_expert_slots", 0) + len(q4s)
        start = time.perf_counter()
        outputs = list(NATIVE_EXPERT_POOL.map(lambda q4: native_q4_expert_raw(q4, x), q4s))
        kernel_elapsed = time.perf_counter() - start
        token_out = torch.zeros_like(x.float())
        for output, weight in zip(outputs, weights):
            token_out += output * float(weight)
        elapsed = time.perf_counter() - start
        NATIVE_Q4_STATS["native_kernel_s"] = NATIVE_Q4_STATS.get("native_kernel_s", 0.0) + kernel_elapsed
        NATIVE_Q4_STATS["native_expert_s"] = NATIVE_Q4_STATS.get("native_expert_s", 0.0) + elapsed
        NATIVE_Q4_STATS["parallel_kernel_s"] = NATIVE_Q4_STATS.get("parallel_kernel_s", 0.0) + kernel_elapsed
        NATIVE_Q4_STATS["parallel_native_s"] = NATIVE_Q4_STATS.get("parallel_native_s", 0.0) + elapsed
        return token_out
    NATIVE_Q4_STATS["moe_layer_fallback_calls"] = NATIVE_Q4_STATS.get("moe_layer_fallback_calls", 0) + 1
    token_out = torch.zeros_like(x.float())
    for q4, weight in zip(q4s, weights):
        token_out += apply_expert_q4(cfg, layer_idx, q4, x) * float(weight)
    return token_out


def qlinear(local_dir: str, index: dict, cfg: dict, prefix: str, x: torch.Tensor) -> torch.Tensor:
    qcfg = cfg["quantization"][prefix]
    native_input = x[0] if x.ndim == 2 and x.shape[0] == 1 else x
    if NATIVE_LOWBIT_LINEAR_ENABLED:
        NATIVE_Q4_STATS["linear_calls"] = NATIVE_Q4_STATS.get("linear_calls", 0) + 1
    if (
        NATIVE_LOWBIT_LINEAR_ENABLED
        and native_input.ndim == 1
        and qcfg["bits"] in (4, 8)
        and qcfg["group_size"] == 64
    ):
        def load():
            payload = (
                tensor(local_dir, index, prefix + ".weight"),
                tensor(local_dir, index, prefix + ".scales"),
                tensor(local_dir, index, prefix + ".biases"),
            )
            return payload, sum(tensor_nbytes(t) for t in payload)

        if LOWBIT_LINEAR_CACHE is not None:
            (q, scales, biases), _qbytes = LOWBIT_LINEAR_CACHE.get_entry(("linear", prefix), load)
        else:
            q, scales, biases = load()[0]
        proj = native_q4_proj if qcfg["bits"] == 4 else native_q8_proj
        out = proj(q, scales, biases, native_input)
        NATIVE_Q4_STATS["native_linear_calls"] = NATIVE_Q4_STATS.get("native_linear_calls", 0) + 1
        return out.reshape(1, -1) if x.ndim == 2 else out
    if NATIVE_LOWBIT_LINEAR_ENABLED:
        NATIVE_Q4_STATS["python_linear_calls"] = NATIVE_Q4_STATS.get("python_linear_calls", 0) + 1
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


ORIGINAL_RMS_NORM = rms_norm


def patch_rms_norm(mode: str) -> None:
    global rms_norm
    rms_norm = ORIGINAL_RMS_NORM
    if mode == "plain":
        rms_norm = lambda x, weight, eps: x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps) * weight.float()


def rms_norm_gated(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps) * weight.float() * F.silu(gate.float())


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def rope_cos_sin(text: dict, positions: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    rope = text["rope_parameters"]
    head_dim = text["head_dim"]
    rotary_dim = int(head_dim * rope.get("partial_rotary_factor", 1.0))
    inv = 1.0 / (rope["rope_theta"] ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
    freqs = torch.outer(torch.tensor(positions, dtype=torch.float32), inv)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rotary_dim = cos.shape[-1]
    cos = cos[:, None, :]
    sin = sin[:, None, :]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q = torch.cat((q_rot * cos + rotate_half(q_rot) * sin, q_pass), dim=-1)
    k = torch.cat((k_rot * cos + rotate_half(k_rot) * sin, k_pass), dim=-1)
    return q, k


def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def gated_delta_recurrent(query, key, value, g, beta):
    t_len, heads, k_dim = query.shape
    v_dim = value.shape[-1]
    state = torch.zeros(heads, k_dim, v_dim)
    out = []
    query = l2norm(query) * (1.0 / math.sqrt(k_dim))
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


def linear_mixer(local_dir: str, index: dict, cfg: dict, layer_idx: int, x: torch.Tensor) -> torch.Tensor:
    text = cfg["text_config"]
    eps = text["rms_norm_eps"]
    layer = f"language_model.model.layers.{layer_idx}"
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
    rep = text["linear_num_value_heads"] // text["linear_num_key_heads"]
    if rep > 1:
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
    core = rms_norm_gated(
        core.reshape(-1, text["linear_value_head_dim"]),
        z.reshape(-1, text["linear_value_head_dim"]),
        tensor(local_dir, index, layer + ".linear_attn.norm.weight").float(),
        eps,
    )
    core = core.reshape(hidden.shape[0], value_dim)
    return x + qlinear(local_dir, index, cfg, layer + ".linear_attn.out_proj", core)


def full_attention_mixer(local_dir: str, index: dict, cfg: dict, layer_idx: int, x: torch.Tensor, positions: list[int]) -> torch.Tensor:
    text = cfg["text_config"]
    layer = f"language_model.model.layers.{layer_idx}"
    hidden = rms_norm(x, tensor(local_dir, index, layer + ".input_layernorm.weight"), text["rms_norm_eps"])
    head_dim = text["head_dim"]
    n_heads = text["num_attention_heads"]
    n_kv = text["num_key_value_heads"]
    n_rep = n_heads // n_kv

    q_gate = qlinear(local_dir, index, cfg, layer + ".self_attn.q_proj", hidden).reshape(
        hidden.shape[0], n_heads, head_dim * 2
    )
    query, gate = torch.chunk(q_gate, 2, dim=-1)
    key = qlinear(local_dir, index, cfg, layer + ".self_attn.k_proj", hidden).reshape(hidden.shape[0], n_kv, head_dim)
    value = qlinear(local_dir, index, cfg, layer + ".self_attn.v_proj", hidden).reshape(hidden.shape[0], n_kv, head_dim)

    query = rms_norm(query, tensor(local_dir, index, layer + ".self_attn.q_norm.weight"), text["rms_norm_eps"])
    key = rms_norm(key, tensor(local_dir, index, layer + ".self_attn.k_norm.weight"), text["rms_norm_eps"])
    query, key = apply_rope(query, key, *rope_cos_sin(text, positions))

    key = key[:, :, None, :].expand(key.shape[0], n_kv, n_rep, head_dim).reshape(key.shape[0], n_heads, head_dim)
    value = value[:, :, None, :].expand(value.shape[0], n_kv, n_rep, head_dim).reshape(value.shape[0], n_heads, head_dim)
    scores = torch.einsum("thd,shd->hts", query, key) * (head_dim ** -0.5)
    scores = scores.masked_fill(~torch.tril(torch.ones(hidden.shape[0], hidden.shape[0], dtype=torch.bool))[None, :, :], -torch.inf)
    attn = torch.softmax(scores.float(), dim=-1)
    out = torch.einsum("hts,shd->thd", attn, value).reshape(hidden.shape[0], n_heads * head_dim)
    out = out * torch.sigmoid(gate.reshape(hidden.shape[0], n_heads * head_dim))
    return x + qlinear(local_dir, index, cfg, layer + ".self_attn.o_proj", out)


def source_mlp(local_dir: str, index: dict, cfg: dict, prefix: str, x: torch.Tensor) -> torch.Tensor:
    gate = qlinear(local_dir, index, cfg, prefix + ".gate_proj", x)
    up = qlinear(local_dir, index, cfg, prefix + ".up_proj", x)
    return qlinear(local_dir, index, cfg, prefix + ".down_proj", F.silu(gate) * up)


def tensor_nbytes(x: torch.Tensor) -> int:
    return x.numel() * x.element_size()


class Q4ExpertCache:
    def __init__(self, budget_bytes: int):
        self.budget_bytes = budget_bytes
        self.bytes = 0
        self.entries = OrderedDict()
        self.pinned = set()
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.skipped_insertions = 0
        self.loaded_bytes = 0
        self.loaded_entries = 0
        self.get_s = 0.0
        self.hit_s = 0.0
        self.miss_s = 0.0
        self.load_s = 0.0
        self.key_hits = {}
        self.key_misses = {}
        self.key_evictions = {}

    def bump(self, stats: dict, key: tuple) -> None:
        stats[key] = stats.get(key, 0) + 1

    def evict_one_unpinned(self) -> bool:
        for old_key in list(self.entries):
            if old_key in self.pinned:
                continue
            self.evict_key(old_key)
            return True
        return False

    def evict_key(self, key: tuple) -> bool:
        if key not in self.entries:
            return False
        _old_q4, old_qbytes = self.entries.pop(key)
        self.pinned.discard(key)
        self.bytes -= old_qbytes
        self.evictions += 1
        self.bump(self.key_evictions, key)
        return True

    def get_entry(self, key: tuple, load, pin: bool = False):
        start = time.perf_counter()
        if key in self.entries:
            self.hits += 1
            self.bump(self.key_hits, key)
            if pin:
                self.pinned.add(key)
            self.entries.move_to_end(key)
            elapsed = time.perf_counter() - start
            self.hit_s += elapsed
            self.get_s += elapsed
            return self.entries[key]
        self.misses += 1
        self.bump(self.key_misses, key)
        load_start = time.perf_counter()
        entry = load()
        self.load_s += time.perf_counter() - load_start
        q4, qbytes = entry
        self.loaded_bytes += qbytes
        self.loaded_entries += 1
        if qbytes <= self.budget_bytes:
            while self.bytes + qbytes > self.budget_bytes and self.entries:
                if not self.evict_one_unpinned():
                    break
            if self.bytes + qbytes <= self.budget_bytes:
                self.entries[key] = entry
                if pin:
                    self.pinned.add(key)
                self.bytes += qbytes
            else:
                self.skipped_insertions += 1
        elapsed = time.perf_counter() - start
        self.miss_s += elapsed
        self.get_s += elapsed
        return q4, qbytes

    def get(self, local_dir: str, index: dict, cfg: dict, layer_idx: int, expert: int, pin: bool = False) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]], int]:
        return self.get_entry(("source", layer_idx, expert), lambda: source_expert_q4(local_dir, index, cfg, layer_idx, expert), pin=pin)


def load_q4_source_slot(local_dir: str, index: dict, cfg: dict, layer_idx: int, expert: int, pin: bool = False) -> str:
    stats = load_q4_source_slots(local_dir, index, cfg, [(int(layer_idx), int(expert))], pin=pin)
    for status in ("disabled", "hit", "inserted", "skipped"):
        if stats[status]:
            return status
    return "disabled"


def source_row_from_handles(handles: dict[str, object], stack: ExitStack, local_dir: str, index: dict, name: str, i: int) -> torch.Tensor:
    path = tensor_path(local_dir, index, name)
    if path not in handles:
        handles[path] = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
        Q4_IO_STATS["source_handle_opens"] = Q4_IO_STATS.get("source_handle_opens", 0) + 1
    return handles[path].get_slice(name)[i]


def source_expert_q4_from_handles(handles: dict[str, object], stack: ExitStack, local_dir: str, index: dict, layer_idx: int, expert: int) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]], int]:
    q4 = {}
    qbytes = 0
    for proj in PROJS:
        prefix = f"language_model.model.layers.{layer_idx}.mlp.switch_mlp.{proj}"
        q = source_row_from_handles(handles, stack, local_dir, index, prefix + ".weight", expert).clone()
        scales = source_row_from_handles(handles, stack, local_dir, index, prefix + ".scales", expert).clone()
        biases = source_row_from_handles(handles, stack, local_dir, index, prefix + ".biases", expert).clone()
        qbytes += tensor_nbytes(q) + tensor_nbytes(scales) + tensor_nbytes(biases)
        q4[proj] = (q, scales, biases)
    return q4, qbytes


def load_q4_source_slots(local_dir: str, index: dict, cfg: dict, slots: list[tuple[int, int]], pin: bool = False) -> dict[str, int]:
    stats = {"requests": 0, "inserted": 0, "hit": 0, "skipped": 0, "disabled": 0}
    pending = []
    for layer_idx, expert in slots:
        stats["requests"] += 1
        if Q4_CACHE is None:
            stats["disabled"] += 1
            continue
        layer_idx = int(layer_idx)
        expert = int(expert)
        key = ("source", layer_idx, expert)
        if key in Q4_CACHE.entries:
            Q4_CACHE.get_entry(key, lambda: (_ for _ in ()).throw(AssertionError("cache hit loaded unexpectedly")), pin=pin)
            stats["hit"] += 1
            continue
        pending.append((key, layer_idx, expert))

    with ExitStack() as stack:
        handles = {}
        for key, layer_idx, expert in pending:
            def load(layer_idx=layer_idx, expert=expert):
                return source_expert_q4_from_handles(handles, stack, local_dir, index, layer_idx, expert)

            Q4_CACHE.get_entry(key, load, pin=pin)
            if key in Q4_CACHE.entries:
                stats["inserted"] += 1
            else:
                stats["skipped"] += 1
    return stats


def evict_q4_source_slot(layer_idx: int, expert: int) -> bool:
    if Q4_CACHE is None:
        return False
    return Q4_CACHE.evict_key(("source", int(layer_idx), int(expert)))


def packed_q4_cache_for_layer(layer_idx: int) -> Q4ExpertCache | None:
    if Q4_PACKED_LAYER_CACHES is not None and 0 <= int(layer_idx) < len(Q4_PACKED_LAYER_CACHES):
        return Q4_PACKED_LAYER_CACHES[int(layer_idx)]
    return Q4_PACKED_CACHE or Q4_CACHE


def packed_q4_key(pack_dir: str, layer_idx: int, expert: int) -> tuple:
    return ("packed", os.path.abspath(pack_dir), int(layer_idx), int(expert))


def packed_expert_q4_payload_from_handle(f, manifest: dict, layer_idx: int, expert: int, clone: bool = True, contiguous: bool = False) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    start = time.perf_counter()
    info = manifest["layers"][str(layer_idx)]
    compact = info["experts"].index(expert)
    q4 = {}
    def materialize(t: torch.Tensor) -> torch.Tensor:
        if clone:
            return t.clone()
        return t.contiguous() if contiguous else t
    for proj in PROJS:
        prefix = f"language_model.model.layers.{layer_idx}.mlp.switch_mlp.{proj}"
        q = f.get_slice(prefix + ".weight")[compact]
        scales = f.get_slice(prefix + ".scales")[compact]
        biases = f.get_slice(prefix + ".biases")[compact]
        q4[proj] = (
            materialize(q),
            materialize(scales),
            materialize(biases),
        )
    Q4_IO_STATS["packed_payload_loads"] = Q4_IO_STATS.get("packed_payload_loads", 0) + 1
    Q4_IO_STATS["packed_payload_load_s"] = Q4_IO_STATS.get("packed_payload_load_s", 0.0) + (time.perf_counter() - start)
    return q4


def load_q4_packed_slots(pack_dir: str, manifest: dict, slots: list[tuple[int, int]], pin: bool = False) -> dict[str, int]:
    stats = {"requests": 0, "inserted": 0, "hit": 0, "skipped": 0, "disabled": 0}
    pending_by_shard = {}
    for layer_idx, expert in slots:
        stats["requests"] += 1
        layer_idx = int(layer_idx)
        expert = int(expert)
        cache = packed_q4_cache_for_layer(layer_idx)
        if cache is None:
            stats["disabled"] += 1
            continue
        key = packed_q4_key(pack_dir, layer_idx, expert)
        if key in cache.entries:
            cache.get_entry(key, lambda: (_ for _ in ()).throw(AssertionError("cache hit loaded unexpectedly")), pin=pin)
            stats["hit"] += 1
            continue
        shard = manifest["layers"][str(layer_idx)]["shard"]
        pending_by_shard.setdefault(shard, []).append((cache, key, layer_idx, expert))

    for shard, rows in pending_by_shard.items():
        with safe_open(os.path.join(pack_dir, shard), framework="pt", device="cpu") as f:
            for cache, key, layer_idx, expert in rows:
                def load(layer_idx=layer_idx, expert=expert):
                    q4 = packed_expert_q4_payload_from_handle(f, manifest, layer_idx, expert)
                    return q4, q4_nbytes(q4)

                cache.get_entry(key, load, pin=pin)
                if key in cache.entries:
                    stats["inserted"] += 1
                else:
                    stats["skipped"] += 1
    return stats


def load_q4_packed_slot(pack_dir: str, manifest: dict, layer_idx: int, expert: int, pin: bool = False) -> str:
    stats = load_q4_packed_slots(pack_dir, manifest, [(int(layer_idx), int(expert))], pin=pin)
    for status in ("disabled", "hit", "inserted", "skipped"):
        if stats[status]:
            return status
    return "disabled"



def evict_q4_packed_slot(pack_dir: str, layer_idx: int, expert: int) -> bool:
    cache = packed_q4_cache_for_layer(layer_idx)
    if cache is None:
        return False
    return cache.evict_key(packed_q4_key(pack_dir, layer_idx, expert))


def configure_q4_cache(mb: int) -> None:
    global Q4_CACHE
    Q4_CACHE = Q4ExpertCache(mb * 1024 * 1024) if mb > 0 else None


def configure_packed_q4_cache(mb: int) -> None:
    global Q4_PACKED_CACHE, Q4_PACKED_LAYER_CACHES
    Q4_PACKED_CACHE = Q4ExpertCache(mb * 1024 * 1024) if mb > 0 else None
    Q4_PACKED_LAYER_CACHES = None


def configure_packed_q4_layer_cache(total_mb: int, layers: int) -> None:
    global Q4_PACKED_CACHE, Q4_PACKED_LAYER_CACHES
    Q4_PACKED_CACHE = None
    if total_mb <= 0 or layers <= 0:
        Q4_PACKED_LAYER_CACHES = None
        return
    per_layer = max(1, (total_mb * 1024 * 1024) // layers)
    Q4_PACKED_LAYER_CACHES = [Q4ExpertCache(per_layer) for _ in range(layers)]


def configure_lowbit_linear_cache(mb: int) -> None:
    global LOWBIT_LINEAR_CACHE
    LOWBIT_LINEAR_CACHE = Q4ExpertCache(mb * 1024 * 1024) if mb > 0 else None


def cache_stats(cache: Q4ExpertCache | None) -> dict:
    if cache is None:
        return {"enabled": False}
    return {
        "enabled": True,
        "budget_bytes": cache.budget_bytes,
        "resident_bytes": cache.bytes,
        "entries": len(cache.entries),
        "pinned_entries": len(cache.pinned),
        "pinned_bytes": sum(cache.entries[key][1] for key in cache.pinned if key in cache.entries),
        "hits": cache.hits,
        "misses": cache.misses,
        "evictions": cache.evictions,
        "skipped_insertions": cache.skipped_insertions,
        "loaded_bytes": cache.loaded_bytes,
        "loaded_entries": cache.loaded_entries,
        "get_s": cache.get_s,
        "hit_s": cache.hit_s,
        "miss_s": cache.miss_s,
        "load_s": cache.load_s,
    }


def q4_cache_stats() -> dict:
    out = cache_stats(Q4_CACHE)
    kernel_status = native_lowbit_kernel_status()
    out["native_q4"] = {
        "enabled": NATIVE_Q4_ENABLED,
        "moe_layer_enabled": NATIVE_MOE_LAYER_ENABLED,
        "compiled": NATIVE_Q4 is not None,
        "library_cache_hit": bool(getattr(NATIVE_Q4, "_cache_hit", False)),
        "expert_workers": NATIVE_EXPERT_WORKERS,
        "lowbit_kernel_requested": kernel_status["requested"],
        "lowbit_kernel_effective": kernel_status["effective"],
        "neon_available": kernel_status["neon_available"],
        "lowbit_matvec_scope": "standalone native linear/head calls; expert q4 pipelines are timed by native_kernel_s",
        **NATIVE_Q4_STATS,
    }
    out["io"] = dict(Q4_IO_STATS)
    out["native_lowbit_linear"] = {"enabled": NATIVE_LOWBIT_LINEAR_ENABLED}
    out["lowbit_linear_cache"] = cache_stats(LOWBIT_LINEAR_CACHE)
    out["packed_cache"] = cache_stats(Q4_PACKED_CACHE)
    if Q4_PACKED_LAYER_CACHES is not None:
        out["packed_layer_cache"] = {
            "enabled": True,
            "layers": len(Q4_PACKED_LAYER_CACHES),
            "budget_bytes": sum(cache.budget_bytes for cache in Q4_PACKED_LAYER_CACHES),
            "per_layer_budget_bytes": Q4_PACKED_LAYER_CACHES[0].budget_bytes if Q4_PACKED_LAYER_CACHES else 0,
            "resident_bytes": sum(cache.bytes for cache in Q4_PACKED_LAYER_CACHES),
            "entries": sum(len(cache.entries) for cache in Q4_PACKED_LAYER_CACHES),
            "hits": sum(cache.hits for cache in Q4_PACKED_LAYER_CACHES),
            "misses": sum(cache.misses for cache in Q4_PACKED_LAYER_CACHES),
            "evictions": sum(cache.evictions for cache in Q4_PACKED_LAYER_CACHES),
            "skipped_insertions": sum(cache.skipped_insertions for cache in Q4_PACKED_LAYER_CACHES),
            "loaded_bytes": sum(cache.loaded_bytes for cache in Q4_PACKED_LAYER_CACHES),
            "loaded_entries": sum(cache.loaded_entries for cache in Q4_PACKED_LAYER_CACHES),
            "get_s": sum(cache.get_s for cache in Q4_PACKED_LAYER_CACHES),
            "hit_s": sum(cache.hit_s for cache in Q4_PACKED_LAYER_CACHES),
            "miss_s": sum(cache.miss_s for cache in Q4_PACKED_LAYER_CACHES),
            "load_s": sum(cache.load_s for cache in Q4_PACKED_LAYER_CACHES),
        }
    return out


def q4_key_row(cache: Q4ExpertCache, key: tuple, value: int, label: str) -> dict:
    row = {"key": list(key), label: value}
    if len(key) >= 3 and key[0] == "source":
        row.update({"kind": "source", "layer": int(key[1]), "expert": int(key[2])})
    elif len(key) >= 4 and key[0] == "packed":
        row.update({"kind": "packed", "layer": int(key[2]), "expert": int(key[3])})
    else:
        row["kind"] = str(key[0]) if key else "unknown"
    row["resident"] = key in cache.entries
    row["pinned"] = key in cache.pinned
    row["hits"] = cache.key_hits.get(key, 0)
    row["misses"] = cache.key_misses.get(key, 0)
    row["evictions"] = cache.key_evictions.get(key, 0)
    return row


def top_key_rows(cache: Q4ExpertCache, stats: dict, label: str, topn: int) -> list[dict]:
    return [
        q4_key_row(cache, key, value, label)
        for key, value in sorted(stats.items(), key=lambda kv: (-kv[1], kv[0]))[:topn]
    ]


def cache_key_stats(cache: Q4ExpertCache | None, topn: int) -> dict:
    if cache is None:
        return {"enabled": False}
    return {
        "enabled": True,
        "topn": topn,
        "top_hits": top_key_rows(cache, cache.key_hits, "hits", topn),
        "top_misses": top_key_rows(cache, cache.key_misses, "misses", topn),
        "top_evictions": top_key_rows(cache, cache.key_evictions, "evictions", topn),
        "pinned": [
            q4_key_row(cache, key, cache.key_hits.get(key, 0), "hits")
            for key in sorted(cache.pinned)
            if key in cache.entries
        ],
    }


def q4_cache_key_stats(topn: int = 20) -> dict:
    out = cache_key_stats(Q4_CACHE, topn)
    out["lowbit_linear_cache"] = cache_key_stats(LOWBIT_LINEAR_CACHE, topn)
    out["packed_cache"] = cache_key_stats(Q4_PACKED_CACHE, topn)
    if Q4_PACKED_LAYER_CACHES is not None:
        hits = {}
        misses = {}
        evictions = {}
        for cache in Q4_PACKED_LAYER_CACHES:
            hits.update(cache.key_hits)
            misses.update(cache.key_misses)
            evictions.update(cache.key_evictions)
        fake = Q4ExpertCache(1)
        fake.key_hits = hits
        fake.key_misses = misses
        fake.key_evictions = evictions
        fake.entries = OrderedDict((key, value) for cache in Q4_PACKED_LAYER_CACHES for key, value in cache.entries.items())
        out["packed_layer_cache"] = cache_key_stats(fake, topn)
    return out


def profile_prefetch_rows(profile: dict, topn: int, budget_mib: int) -> list[dict]:
    rows = profile.get("global_top_missing_slots_by_mass", [])
    if budget_mib > 0:
        slot_bytes = int(profile.get("q4_bytes_per_expert", 1_769_472))
        budget_slots = (budget_mib * 1024 * 1024) // max(slot_bytes, 1)
        rows = rows[:budget_slots]
    if topn > 0:
        rows = rows[:topn]
    return rows


def prefetch_q4_from_profile(local_dir: str, index: dict, cfg: dict, profile_path: str, topn: int, budget_mib: int = 0, pin: bool = False) -> dict:
    if Q4_CACHE is None or not profile_path or (topn <= 0 and budget_mib <= 0):
        return {"enabled": False}
    profile = load_json(profile_path)
    rows = profile_prefetch_rows(profile, topn, budget_mib)
    inserted = 0
    for row in rows:
        layer = int(row["layer"])
        expert = int(row["expert"])
        key = ("source", layer, expert)
        was_present = key in Q4_CACHE.entries
        Q4_CACHE.get(local_dir, index, cfg, layer, expert, pin=pin)
        inserted += int((not was_present) and key in Q4_CACHE.entries)
    return {
        "enabled": True,
        "profile": profile_path,
        "budget_mib": budget_mib,
        "requested_slots": len(rows),
        "inserted_slots": inserted,
        "pinned": pin,
        "resident_bytes": Q4_CACHE.bytes,
        "entries": len(Q4_CACHE.entries),
        "pinned_entries": len(Q4_CACHE.pinned),
    }


def route_plan_missing_slots(manifest: dict, plan: dict) -> list[dict]:
    scores = {}
    for layer_key, layer_plan in plan.get("layers", {}).items():
        layer = int(layer_key)
        resident = set(manifest.get("layers", {}).get(str(layer), {}).get("experts", []))
        for route in layer_plan.get("routes", []):
            for expert, weight in zip(route.get("top_experts", []), route.get("weights", [])):
                expert = int(expert)
                if expert in resident:
                    continue
                key = (layer, expert)
                row = scores.setdefault(key, {"layer": layer, "expert": expert, "mass": 0.0, "count": 0})
                row["mass"] += float(weight)
                row["count"] += 1
        if not layer_plan.get("routes"):
            for expert in layer_plan.get("keep", []):
                expert = int(expert)
                if expert not in resident:
                    scores.setdefault((layer, expert), {"layer": layer, "expert": expert, "mass": 0.0, "count": 0})
    return sorted(scores.values(), key=lambda x: (-x["mass"], x["layer"], x["expert"]))


def prefetch_q4_from_route_plan(local_dir: str, index: dict, cfg: dict, manifest: dict, plan_path: str, topn: int = 0) -> dict:
    if Q4_CACHE is None or not plan_path:
        return {"enabled": False}
    rows = route_plan_missing_slots(manifest, load_json(plan_path))
    total_slots = len(rows)
    if topn > 0:
        rows = rows[:topn]
    inserted = 0
    slot_bytes = None
    for row in rows:
        if slot_bytes is not None and Q4_CACHE.bytes + slot_bytes > Q4_CACHE.budget_bytes:
            break
        layer = int(row["layer"])
        expert = int(row["expert"])
        key = ("source", layer, expert)
        was_present = key in Q4_CACHE.entries
        _q4, qbytes = Q4_CACHE.get(local_dir, index, cfg, layer, expert)
        slot_bytes = qbytes
        inserted += int((not was_present) and key in Q4_CACHE.entries)
    return {
        "enabled": True,
        "route_plan": plan_path,
        "total_missing_slots": total_slots,
        "requested_slots": len(rows),
        "inserted_slots": inserted,
        "resident_bytes": Q4_CACHE.bytes,
        "entries": len(Q4_CACHE.entries),
    }


def source_expert_q4(local_dir: str, index: dict, cfg: dict, layer_idx: int, expert: int) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]], int]:
    q4 = {}
    qbytes = 0
    for proj in PROJS:
        prefix = f"language_model.model.layers.{layer_idx}.mlp.switch_mlp.{proj}"
        q = row(local_dir, index, prefix + ".weight", expert).clone()
        scales = row(local_dir, index, prefix + ".scales", expert).clone()
        biases = row(local_dir, index, prefix + ".biases", expert).clone()
        qbytes += tensor_nbytes(q) + tensor_nbytes(scales) + tensor_nbytes(biases)
        q4[proj] = (q, scales, biases)
    return q4, qbytes


def cached_source_expert_q4(local_dir: str, index: dict, cfg: dict, layer_idx: int, expert: int, load=None):
    load = load or (lambda: source_expert_q4(local_dir, index, cfg, layer_idx, expert))
    if Q4_CACHE is not None:
        return Q4_CACHE.get_entry(("source", layer_idx, expert), load)
    return load()


def dequant_expert_q4(cfg: dict, layer_idx: int, q4: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> dict[str, torch.Tensor]:
    mats = {}
    for proj, (q, scales, biases) in q4.items():
        prefix = f"language_model.model.layers.{layer_idx}.mlp.switch_mlp.{proj}"
        qcfg = cfg["quantization"][prefix]
        mats[proj] = dequant_matrix(
            q,
            scales,
            biases,
            qcfg["bits"],
            qcfg["group_size"],
        )
    return mats


def source_expert_mats_and_qbytes(local_dir: str, index: dict, cfg: dict, layer_idx: int, expert: int) -> tuple[dict[str, torch.Tensor], int]:
    q4, qbytes = cached_source_expert_q4(local_dir, index, cfg, layer_idx, expert)
    mats = dequant_expert_q4(cfg, layer_idx, q4)
    return mats, qbytes


def source_expert_mats(local_dir: str, index: dict, cfg: dict, layer_idx: int, expert: int) -> dict[str, torch.Tensor]:
    mats, _qbytes = source_expert_mats_and_qbytes(local_dir, index, cfg, layer_idx, expert)
    return mats


def apply_expert(mats: dict[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 1:
        gate = mats["gate_proj"] @ x.float()
        up = mats["up_proj"] @ x.float()
        return mats["down_proj"] @ (F.silu(gate) * up)
    gate = x.float() @ mats["gate_proj"].T
    up = x.float() @ mats["up_proj"].T
    return (F.silu(gate) * up) @ mats["down_proj"].T


def q4_proj(cfg: dict, layer_idx: int, proj: str, q4: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]], x: torch.Tensor) -> torch.Tensor:
    prefix = f"language_model.model.layers.{layer_idx}.mlp.switch_mlp.{proj}"
    qcfg = cfg["quantization"][prefix]
    q, scales, biases = q4[proj]
    return qmatmul(q, scales, biases, qcfg["bits"], qcfg["group_size"], x)


def apply_expert_q4(cfg: dict, layer_idx: int, q4: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]], x: torch.Tensor) -> torch.Tensor:
    NATIVE_Q4_STATS["expert_calls"] = NATIVE_Q4_STATS.get("expert_calls", 0) + 1
    if NATIVE_Q4_ENABLED:
        if native_q4_compatible(cfg, layer_idx, q4, x):
            NATIVE_Q4_STATS["fused_expert_calls"] = NATIVE_Q4_STATS.get("fused_expert_calls", 0) + 1
            NATIVE_Q4_STATS["sequential_native_calls"] = NATIVE_Q4_STATS.get("sequential_native_calls", 0) + 1
            start = time.perf_counter()
            try:
                return native_q4_expert(q4, x)
            finally:
                elapsed = time.perf_counter() - start
                NATIVE_Q4_STATS["native_expert_s"] = NATIVE_Q4_STATS.get("native_expert_s", 0.0) + elapsed
                NATIVE_Q4_STATS["sequential_native_s"] = NATIVE_Q4_STATS.get("sequential_native_s", 0.0) + elapsed
        NATIVE_Q4_STATS["fallback_expert_calls"] = NATIVE_Q4_STATS.get("fallback_expert_calls", 0) + 1
    else:
        NATIVE_Q4_STATS["python_expert_calls"] = NATIVE_Q4_STATS.get("python_expert_calls", 0) + 1
    start = time.perf_counter()
    try:
        gate = q4_proj(cfg, layer_idx, "gate_proj", q4, x)
        up = q4_proj(cfg, layer_idx, "up_proj", q4, x)
        return q4_proj(cfg, layer_idx, "down_proj", q4, F.silu(gate) * up)
    finally:
        NATIVE_Q4_STATS["python_expert_s"] = NATIVE_Q4_STATS.get("python_expert_s", 0.0) + (time.perf_counter() - start)


def mats_nbytes(mats: dict[str, torch.Tensor]) -> int:
    return sum(t.numel() * t.element_size() for t in mats.values())


def q4_nbytes(q4: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> int:
    return sum(t.numel() * t.element_size() for tensors in q4.values() for t in tensors)


def source_expert(local_dir: str, index: dict, cfg: dict, layer_idx: int, expert: int, x: torch.Tensor) -> torch.Tensor:
    return apply_expert(source_expert_mats(local_dir, index, cfg, layer_idx, expert), x)


def packed_expert(pack_dir: str, manifest: dict, cfg: dict, layer_idx: int, expert: int, x: torch.Tensor) -> torch.Tensor:
    info = manifest["layers"][str(layer_idx)]
    compact = info["experts"].index(expert)
    shard = info["shard"]
    qcfg = cfg["quantization"][f"language_model.model.layers.{layer_idx}.mlp.switch_mlp.gate_proj"]
    mats = {}
    for proj in PROJS:
        prefix = f"language_model.model.layers.{layer_idx}.mlp.switch_mlp.{proj}"
        mats[proj] = dequant_matrix(
            pack_slice(pack_dir, shard, prefix + ".weight", compact),
            pack_slice(pack_dir, shard, prefix + ".scales", compact),
            pack_slice(pack_dir, shard, prefix + ".biases", compact),
            qcfg["bits"],
            qcfg["group_size"],
        )
    gate = mats["gate_proj"] @ x.float()
    up = mats["up_proj"] @ x.float()
    return mats["down_proj"] @ (F.silu(gate) * up)


def packed_expert_q4_payload(pack_dir: str, manifest: dict, layer_idx: int, expert: int) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    start = time.perf_counter()
    info = manifest["layers"][str(layer_idx)]
    compact = info["experts"].index(expert)
    shard = info["shard"]
    q4 = {}
    for proj in PROJS:
        prefix = f"language_model.model.layers.{layer_idx}.mlp.switch_mlp.{proj}"
        q4[proj] = (
            pack_slice(pack_dir, shard, prefix + ".weight", compact).clone(),
            pack_slice(pack_dir, shard, prefix + ".scales", compact).clone(),
            pack_slice(pack_dir, shard, prefix + ".biases", compact).clone(),
        )
    Q4_IO_STATS["packed_payload_loads"] = Q4_IO_STATS.get("packed_payload_loads", 0) + 1
    Q4_IO_STATS["packed_payload_load_s"] = Q4_IO_STATS.get("packed_payload_load_s", 0.0) + (time.perf_counter() - start)
    return q4


def cached_packed_expert_q4_payload(pack_dir: str, manifest: dict, layer_idx: int, expert: int):
    cache = packed_q4_cache_for_layer(layer_idx)
    if cache is None:
        return packed_expert_q4_payload(pack_dir, manifest, layer_idx, expert)

    def load():
        q4 = packed_expert_q4_payload(pack_dir, manifest, layer_idx, expert)
        return q4, q4_nbytes(q4)

    q4, _qbytes = cache.get_entry(packed_q4_key(pack_dir, layer_idx, expert), load)
    return q4


def packed_expert_q4(pack_dir: str, manifest: dict, cfg: dict, layer_idx: int, expert: int, x: torch.Tensor, q4_cache: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] | None = None, use_global_cache: bool = False) -> torch.Tensor:
    if use_global_cache:
        q4 = cached_packed_expert_q4_payload(pack_dir, manifest, layer_idx, expert)
    elif q4_cache is not None:
        if expert not in q4_cache:
            q4_cache[expert] = packed_expert_q4_payload(pack_dir, manifest, layer_idx, expert)
        q4 = q4_cache[expert]
    else:
        q4 = packed_expert_q4_payload(pack_dir, manifest, layer_idx, expert)
    return apply_expert_q4(cfg, layer_idx, q4, x)


def skip_routed_expert(layer_idx: int, token_i: int, token_count: int, expert: int, skip_last_token_routed_layer: int = -1, drop_last_token_expert: int = -1, drop_last_token_experts: set[int] | None = None) -> bool:
    if token_i != token_count - 1:
        return False
    return layer_idx == skip_last_token_routed_layer or int(expert) == drop_last_token_expert or int(expert) in (drop_last_token_experts or set())


def exact_topk_mode(load_missing: bool, missing_min_weight: float, skip_last_token_routed_layer: int, drop_last_token_expert: int, drop_last_token_experts: set[int] | None) -> bool:
    return bool(load_missing) and missing_min_weight <= 0.0 and skip_last_token_routed_layer < 0 and drop_last_token_expert < 0 and not drop_last_token_experts


def enforce_exact_topk(rows: list[dict], layer_idx: int) -> None:
    dropped = [
        {"token_index": row["token_index"], "missing_experts": row.get("missing_experts", []), "skipped_routed_experts": row.get("skipped_routed_experts", [])}
        for row in rows
        if row.get("missing_experts") or row.get("skipped_routed_experts")
    ]
    if dropped:
        raise RuntimeError(f"exact sparse MoE dropped selected top-k experts at layer {layer_idx}: {dropped[:3]}")


def exact_topk_invariant_summary(layer_docs: list[dict], exact_mode: bool, token_count: int | None = None, topk: int | None = None) -> dict:
    selected = 0
    missing = 0
    skipped = 0
    measured = bool(layer_docs)
    for layer in layer_docs:
        routes = layer.get("routes")
        if routes is not None:
            selected += sum(len(row.get("top_experts", [])) for row in routes)
            missing += sum(len(row.get("missing_experts", [])) for row in routes)
            skipped += sum(len(row.get("skipped_routed_experts", [])) for row in routes)
        elif token_count is not None and topk is not None:
            selected += int(token_count) * int(topk)
            missing += int(layer.get("missing_expert_count", 0) or 0)
            skipped += int(layer.get("skipped_routed_expert_count", 0) or 0)
        else:
            measured = False
    exact = selected - missing - skipped
    passed = bool(measured and exact_mode and selected == exact and missing == 0 and skipped == 0)
    return {
        "measured": measured,
        "exact_runtime_mode": bool(exact_mode),
        "passed": passed,
        "status": "PASSED" if passed else ("FAILED" if measured and exact_mode else "NOT_EXACT_RUNTIME"),
        "selected_expert_slots": selected,
        "exact_expert_slots_executed": exact,
        "missing_expert_slots": missing,
        "skipped_expert_slots": skipped,
    }


def sparse_moe(local_dir: str, index: dict, cfg: dict, pack_dir: str, manifest: dict, layer_idx: int, x: torch.Tensor, topk: int, load_missing: bool = False, missing_min_weight: float = 0.0, missing_min_layer: int = 0, direct_q4_experts: bool = False, skip_last_token_routed_layer: int = -1, cache_packed_q4: bool = False, drop_last_token_expert: int = -1, drop_last_token_experts: set[int] | None = None, extension_pack_dir: str = "", extension_manifest: dict | None = None):
    stats = {
        "norm_router_topk_s": 0.0,
        "routed_loop_s": 0.0,
        "shared_expert_s": 0.0,
        "shared_gate_s": 0.0,
        "extension_pack_handle_opens": 0,
    }
    start = time.perf_counter()
    text = cfg["text_config"]
    layer = f"language_model.model.layers.{layer_idx}"
    mlp_in = rms_norm(x, tensor(local_dir, index, layer + ".post_attention_layernorm.weight"), text["rms_norm_eps"])
    router = tensor(local_dir, index, layer + ".mlp.gate.weight").float()
    logits = mlp_in @ router.T
    full_probs = torch.softmax(logits.float(), dim=-1)
    top = torch.topk(full_probs, topk, dim=1)
    weights = top.values / top.values.sum(dim=-1, keepdim=True)
    kept = set(manifest["layers"][str(layer_idx)]["experts"])
    extension_layer = (extension_manifest or {}).get("layers", {}).get(str(layer_idx), {})
    extension_kept = set(int(expert) for expert in extension_layer.get("experts", []))
    stats["norm_router_topk_s"] += time.perf_counter() - start

    out = torch.zeros_like(mlp_in)
    rows = []
    packed_q4_cache = {}
    extension_q4_cache = {}
    packed_q4_hits = 0
    packed_q4_misses = 0
    fallback_cache = {}
    fallback_qbytes = {}
    start = time.perf_counter()
    with ExitStack() as packed_stack:
        source_handles = {}

        def load_source(expert: int):
            return cached_source_expert_q4(
                local_dir,
                index,
                cfg,
                layer_idx,
                expert,
                lambda: source_expert_q4_from_handles(source_handles, packed_stack, local_dir, index, layer_idx, expert),
            )

        packed_handle = None
        extension_handle = None
        if direct_q4_experts and not (cache_packed_q4 and packed_q4_cache_for_layer(layer_idx) is not None):
            shard = manifest["layers"][str(layer_idx)]["shard"]
            packed_handle = packed_stack.enter_context(safe_open(os.path.join(pack_dir, shard), framework="pt", device="cpu"))
        for i in range(mlp_in.shape[0]):
            token_out = torch.zeros(text["hidden_size"])
            cached_packed_q4s = []
            cached_packed_q4_weights = []
            weighted_q4s = []
            q4_weights = []
            kept_mass = 0.0
            missing_mass = 0.0
            kept_experts = []
            fallback_experts = []
            extension_experts = []
            missing_experts = []
            skipped_experts = []
            skipped_mass = 0.0
            for expert, weight in zip(top.indices[i].tolist(), weights[i].tolist()):
                if skip_routed_expert(layer_idx, i, mlp_in.shape[0], int(expert), skip_last_token_routed_layer, drop_last_token_expert, drop_last_token_experts):
                    skipped_experts.append(int(expert))
                    skipped_mass += float(weight)
                elif expert in kept:
                    if direct_q4_experts:
                        key = int(expert)
                        if cache_packed_q4 and packed_q4_cache_for_layer(layer_idx) is not None:
                            if NATIVE_MOE_LAYER_ENABLED:
                                token_out += packed_expert_q4(pack_dir, manifest, cfg, layer_idx, key, mlp_in[i], None, True) * float(weight)
                            else:
                                cached_packed_q4s.append(cached_packed_expert_q4_payload(pack_dir, manifest, layer_idx, key))
                                cached_packed_q4_weights.append(float(weight))
                        else:
                            if key in packed_q4_cache:
                                packed_q4_hits += 1
                            else:
                                packed_q4_misses += 1
                                packed_q4_cache[key] = packed_expert_q4_payload_from_handle(packed_handle, manifest, layer_idx, key, clone=False, contiguous=True)
                            weighted_q4s.append(packed_q4_cache[key])
                            q4_weights.append(float(weight))
                    else:
                        packed_out = packed_expert(pack_dir, manifest, cfg, layer_idx, int(expert), mlp_in[i])
                        token_out += packed_out * float(weight)
                    kept_mass += float(weight)
                    kept_experts.append(int(expert))
                elif expert in extension_kept:
                    key = int(expert)
                    if direct_q4_experts:
                        if cache_packed_q4 and packed_q4_cache_for_layer(layer_idx) is not None:
                            if NATIVE_MOE_LAYER_ENABLED:
                                token_out += packed_expert_q4(extension_pack_dir, extension_manifest, cfg, layer_idx, key, mlp_in[i], None, True) * float(weight)
                            else:
                                cached_packed_q4s.append(cached_packed_expert_q4_payload(extension_pack_dir, extension_manifest, layer_idx, key))
                                cached_packed_q4_weights.append(float(weight))
                        else:
                            if key in extension_q4_cache:
                                packed_q4_hits += 1
                            else:
                                packed_q4_misses += 1
                                if extension_handle is None:
                                    extension_shard = extension_layer["shard"]
                                    extension_handle = packed_stack.enter_context(safe_open(os.path.join(extension_pack_dir, extension_shard), framework="pt", device="cpu"))
                                    stats["extension_pack_handle_opens"] += 1
                                extension_q4_cache[key] = packed_expert_q4_payload_from_handle(extension_handle, extension_manifest, layer_idx, key, clone=False, contiguous=True)
                            weighted_q4s.append(extension_q4_cache[key])
                            q4_weights.append(float(weight))
                    else:
                        packed_out = packed_expert(extension_pack_dir, extension_manifest, cfg, layer_idx, key, mlp_in[i])
                        token_out += packed_out * float(weight)
                    kept_mass += float(weight)
                    kept_experts.append(key)
                    extension_experts.append(key)
                elif load_missing and (layer_idx < missing_min_layer or float(weight) >= missing_min_weight):
                    key = int(expert)
                    if key not in fallback_cache:
                        q4, fallback_qbytes[key] = load_source(key)
                        fallback_cache[key] = q4 if direct_q4_experts else dequant_expert_q4(cfg, layer_idx, q4)
                    if direct_q4_experts:
                        weighted_q4s.append(fallback_cache[key])
                        q4_weights.append(float(weight))
                    else:
                        expert_out = apply_expert(fallback_cache[key], mlp_in[i])
                        token_out += expert_out * float(weight)
                    kept_mass += float(weight)
                    fallback_experts.append(int(expert))
                else:
                    missing_mass += float(weight)
                    missing_experts.append(int(expert))
            if cached_packed_q4s:
                token_out += apply_weighted_experts_q4(cfg, layer_idx, cached_packed_q4s, cached_packed_q4_weights, mlp_in[i])
            if weighted_q4s:
                token_out += apply_weighted_experts_q4(cfg, layer_idx, weighted_q4s, q4_weights, mlp_in[i])
            out[i] = token_out
            rows.append({
                "token_index": i,
                "top_experts": [int(x) for x in top.indices[i].tolist()],
                "weights": [float(x) for x in weights[i].tolist()],
                "kept_experts": kept_experts,
                "extension_experts": extension_experts,
                "fallback_experts": fallback_experts,
                "missing_experts": missing_experts,
                "skipped_routed_experts": skipped_experts,
                "kept_weight_mass": kept_mass,
                "fallback_weight_mass": sum(float(w) for e, w in zip(top.indices[i].tolist(), weights[i].tolist()) if int(e) in fallback_experts),
                "missing_weight_mass": missing_mass,
                "skipped_weight_mass": skipped_mass,
                "top1_in_pack": bool(top.indices[i, 0].item() in kept or int(top.indices[i, 0].item()) in extension_kept),
                "top1_in_keep": bool(top.indices[i, 0].item() in kept or int(top.indices[i, 0].item()) in extension_kept or int(top.indices[i, 0].item()) in fallback_experts or int(top.indices[i, 0].item()) in skipped_experts),
            })
    if exact_topk_mode(load_missing, missing_min_weight, skip_last_token_routed_layer, drop_last_token_expert, drop_last_token_experts):
        enforce_exact_topk(rows, layer_idx)

    stats["routed_loop_s"] += time.perf_counter() - start
    start = time.perf_counter()
    shared = source_mlp(local_dir, index, cfg, layer + ".mlp.shared_expert", mlp_in)
    stats["shared_expert_s"] += time.perf_counter() - start
    start = time.perf_counter()
    shared_gate = torch.sigmoid(mlp_in @ tensor(local_dir, index, layer + ".mlp.shared_expert_gate.weight").float().T)
    stats["shared_gate_s"] += time.perf_counter() - start
    out = out + shared_gate * shared
    stats.update({
        "fallback_cache_bytes": sum((q4_nbytes(mats) if direct_q4_experts else mats_nbytes(mats)) for mats in fallback_cache.values()),
        "fallback_source_quant_bytes": sum(fallback_qbytes.values()),
        "packed_q4_cache_bytes": sum(q4_nbytes(mats) for mats in packed_q4_cache.values()) + sum(q4_nbytes(mats) for mats in extension_q4_cache.values()),
        "packed_q4_cache_entries": len(packed_q4_cache) + len(extension_q4_cache),
        "packed_q4_cache_hits": packed_q4_hits,
        "packed_q4_cache_misses": packed_q4_misses,
    })
    return x + out, rows, stats


def run(local_dir: str, pack_dir: str, prompt: str, last_tokens: int, layers: int, topk: int, load_missing: bool = False, missing_min_weight: float = 0.0, missing_min_layer: int = 0, direct_q4_experts: bool = False, skip_last_token_routed_layer: int = -1, cache_packed_q4: bool = False) -> dict:
    cfg = load_json(os.path.join(local_dir, "config.json"))
    text = cfg["text_config"]
    index = load_json(os.path.join(local_dir, "model.safetensors.index.json"))
    manifest = load_json(os.path.join(pack_dir, "routed-pack-manifest.json"))
    tokenizer = Tokenizer.from_file(os.path.join(local_dir, "tokenizer.json"))
    enc = tokenizer.encode(prompt)
    token_ids = enc.ids[-last_tokens:]
    token_text = enc.tokens[-last_tokens:]
    positions = list(range(len(enc.ids) - len(token_ids), len(enc.ids)))
    x = embed(local_dir, index, cfg, token_ids)

    layer_docs = []
    for layer_idx in range(layers):
        if text["layer_types"][layer_idx] == "linear_attention":
            x = linear_mixer(local_dir, index, cfg, layer_idx, x)
        elif text["layer_types"][layer_idx] == "full_attention":
            x = full_attention_mixer(local_dir, index, cfg, layer_idx, x, positions)
        else:
            raise SystemExit(f"unsupported layer type {text['layer_types'][layer_idx]} at layer {layer_idx}")
        x, route_rows, stats = sparse_moe(local_dir, index, cfg, pack_dir, manifest, layer_idx, x, topk, load_missing, missing_min_weight, missing_min_layer, direct_q4_experts, skip_last_token_routed_layer, cache_packed_q4)
        layer_docs.append({
            "layer": layer_idx,
            "top1_keep_rate": sum(int(r["top1_in_keep"]) for r in route_rows) / len(route_rows),
            "avg_kept_weight_mass": sum(r["kept_weight_mass"] for r in route_rows) / len(route_rows),
            "fallback_expert_count": sum(len(r.get("fallback_experts", [])) for r in route_rows),
            "fallback_unique_expert_count": len({e for r in route_rows for e in r.get("fallback_experts", [])}),
            "skipped_routed_expert_count": sum(len(r.get("skipped_routed_experts", [])) for r in route_rows),
            "skipped_routed_weight_mass": sum(r.get("skipped_weight_mass", 0.0) for r in route_rows),
            "fallback_cache_bytes": stats["fallback_cache_bytes"],
            "fallback_source_quant_bytes": stats["fallback_source_quant_bytes"],
            "packed_q4_cache_bytes": stats["packed_q4_cache_bytes"],
            "packed_q4_cache_entries": stats["packed_q4_cache_entries"],
            "packed_q4_cache_hits": stats["packed_q4_cache_hits"],
            "packed_q4_cache_misses": stats["packed_q4_cache_misses"],
            "missing_expert_count": sum(len(r["missing_experts"]) for r in route_rows),
            "hidden_norm_mean": float(torch.linalg.vector_norm(x, dim=1).mean()),
            "routes": route_rows,
        })

    return {
        "warning": "Sparse prefix approximation: missing routed experts are loaded from source." if load_missing else "Sparse prefix approximation: missing routed experts are dropped; no logits are produced.",
        "tokens": [{"id": int(i), "text": t} for i, t in zip(token_ids, token_text)],
        "layers_run": layers,
        "exact_topk_invariant": exact_topk_invariant_summary(
            layer_docs,
            exact_topk_mode(load_missing, missing_min_weight, skip_last_token_routed_layer, -1, None),
            len(token_ids),
            topk,
        ),
        "missing_min_weight": missing_min_weight,
        "missing_min_layer": missing_min_layer,
        "direct_q4_experts": direct_q4_experts,
        "cache_packed_q4": cache_packed_q4,
        "skip_last_token_routed_layer": skip_last_token_routed_layer,
        "final_hidden_norm_mean": float(torch.linalg.vector_norm(x, dim=1).mean()),
        "layers": layer_docs,
    }


def is_compression_candidate(args) -> bool:
    return (
        args.missing_min_weight > 0.0
        or args.skip_last_token_routed_layer >= 0
        or not args.load_missing_experts
    )


def self_test() -> None:
    global Q4_CACHE, Q4_PACKED_CACHE
    packed = torch.tensor([0x76543210], dtype=torch.uint32)
    assert unpack_u32(packed, 4).tolist() == list(range(8))
    q = torch.tensor([[0x76543210]], dtype=torch.uint32)
    scales = torch.ones((1, 1), dtype=torch.float32)
    biases = torch.zeros((1, 1), dtype=torch.float32)
    x = torch.arange(8, dtype=torch.float32)
    assert torch.allclose(qmatvec(q, scales, biases, 4, 8, x), dequant_matrix(q, scales, biases, 4, 8) @ x)
    xb = torch.stack([x, x + 1], dim=0)
    assert torch.allclose(qmatmul(q, scales, biases, 4, 8, xb), xb @ dequant_matrix(q, scales, biases, 4, 8).T)
    q64 = torch.tensor([[0x76543210] * 8] * 64, dtype=torch.uint32)
    q64_b = torch.tensor([[0x01234567] * 8] * 64, dtype=torch.uint32)
    s64 = torch.ones((64, 1), dtype=torch.bfloat16)
    s64_b = torch.full((64, 1), 0.5, dtype=torch.bfloat16)
    b64 = torch.full((64, 1), 0.125, dtype=torch.bfloat16)
    x64 = torch.arange(64, dtype=torch.float32)
    q8_64 = torch.tensor([[0x03020100] * 16] * 64, dtype=torch.uint32)
    tiny_q4 = {"gate_proj": (q64, s64, b64), "up_proj": (q64, s64, b64), "down_proj": (q64, s64, b64)}
    tiny_q4_b = {"gate_proj": (q64_b, s64_b, b64), "up_proj": (q64_b, s64_b, b64), "down_proj": (q64_b, s64_b, b64)}
    configure_native_lowbit_kernel("scalar")
    configure_native_q4(True)
    scalar_q4 = native_q4_proj(q64, s64, b64, x64)
    scalar_q8 = native_q8_proj(q8_64, s64, b64, x64)
    assert torch.allclose(scalar_q4, qmatvec(q64, s64, b64, 4, 64, x64), rtol=1e-5, atol=1e-3)
    assert torch.allclose(scalar_q8, qmatvec(q8_64, s64, b64, 8, 64, x64), rtol=1e-5, atol=1e-3)
    generator = torch.Generator().manual_seed(7)
    random_q4 = torch.randint(0, 2**31, (7, 3 * 8), generator=generator, dtype=torch.int64).to(torch.uint32)
    random_q8 = torch.randint(0, 2**31, (7, 3 * 16), generator=generator, dtype=torch.int64).to(torch.uint32)
    random_scales = (torch.randn((7, 3), generator=generator) * 0.125).to(torch.bfloat16)
    random_biases = (torch.randn((7, 3), generator=generator) * 0.125).to(torch.bfloat16)
    random_x = torch.randn(3 * 64, generator=generator)
    scalar_random_q4 = native_q4_proj(random_q4, random_scales, random_biases, random_x)
    scalar_random_q8 = native_q8_proj(random_q8, random_scales, random_biases, random_x)
    assert torch.allclose(scalar_random_q4, qmatvec(random_q4, random_scales, random_biases, 4, 64, random_x), rtol=1e-5, atol=1e-4)
    assert torch.allclose(scalar_random_q8, qmatvec(random_q8, random_scales, random_biases, 8, 64, random_x), rtol=1e-5, atol=1e-4)
    assert native_lowbit_kernel_status()["effective"] == "scalar"
    configure_native_lowbit_kernel("auto")
    auto_q4 = native_q4_proj(q64, s64, b64, x64)
    auto_q8 = native_q8_proj(q8_64, s64, b64, x64)
    assert torch.allclose(auto_q4, scalar_q4, rtol=1e-5, atol=1e-3)
    assert torch.allclose(auto_q8, scalar_q8, rtol=1e-5, atol=1e-3)
    assert torch.allclose(native_q4_proj(random_q4, random_scales, random_biases, random_x), scalar_random_q4, rtol=1e-5, atol=1e-4)
    assert torch.allclose(native_q8_proj(random_q8, random_scales, random_biases, random_x), scalar_random_q8, rtol=1e-5, atol=1e-4)
    kernel_status = native_lowbit_kernel_status()
    if kernel_status["neon_available"]:
        assert kernel_status["effective"] == "neon"
        configure_native_lowbit_kernel("neon")
        assert torch.allclose(native_q4_proj(q64, s64, b64, x64), scalar_q4, rtol=1e-5, atol=1e-3)
        assert torch.allclose(native_q8_proj(q8_64, s64, b64, x64), scalar_q8, rtol=1e-5, atol=1e-3)
        configure_native_lowbit_kernel("auto")
    native_stats = q4_cache_stats()["native_q4"]
    assert native_stats["q4_matvec_calls"] >= 2
    assert native_stats["q8_matvec_calls"] >= 2
    assert native_stats["q4_matvec_s"] > 0.0
    assert native_stats["q8_matvec_s"] > 0.0
    native = apply_expert_q4({"quantization": {f"language_model.model.layers.0.mlp.switch_mlp.{p}": {"bits": 4, "group_size": 64} for p in PROJS}}, 0, tiny_q4, x64)
    assert not torch.equal(native, native_q4_expert_raw(tiny_q4_b, x64))
    assert q4_cache_stats()["native_q4"]["fused_expert_calls"] == 1
    configure_native_expert_pool(1)
    sequential = apply_weighted_experts_q4(
        {"quantization": {f"language_model.model.layers.0.mlp.switch_mlp.{p}": {"bits": 4, "group_size": 64} for p in PROJS}},
        0,
        [tiny_q4, tiny_q4_b],
        [0.25, 0.75],
        x64,
    )
    configure_native_expert_pool(8)
    parallel = apply_weighted_experts_q4(
        {"quantization": {f"language_model.model.layers.0.mlp.switch_mlp.{p}": {"bits": 4, "group_size": 64} for p in PROJS}},
        0,
        [tiny_q4, tiny_q4_b],
        [0.25, 0.75],
        x64,
    )
    assert torch.equal(parallel, sequential)
    assert q4_cache_stats()["native_q4"]["parallel_moe_calls"] == 1
    assert q4_cache_stats()["native_q4"]["expert_workers"] == 8
    configure_native_moe_layer(True)
    weighted = apply_weighted_experts_q4(
        {"quantization": {f"language_model.model.layers.0.mlp.switch_mlp.{p}": {"bits": 4, "group_size": 64} for p in PROJS}},
        0,
        [tiny_q4, tiny_q4],
        [0.25, 0.75],
        x64,
    )
    assert torch.allclose(weighted, native, atol=1e-4)
    assert q4_cache_stats()["native_q4"]["moe_layer_calls"] == 1
    assert q4_cache_stats()["native_q4"]["moe_layer_expert_slots"] == 2
    configure_native_moe_layer(False)
    configure_native_q4(False)
    assert NATIVE_EXPERT_POOL is None
    assert q4_cache_stats()["native_q4"]["expert_workers"] == 0
    plain = apply_expert_q4({"quantization": {f"language_model.model.layers.0.mlp.switch_mlp.{p}": {"bits": 4, "group_size": 64} for p in PROJS}}, 0, tiny_q4, x64)
    assert q4_cache_stats()["native_q4"]["python_expert_calls"] == 1
    assert torch.allclose(native, plain)
    assert tensor_nbytes(torch.zeros(3, dtype=torch.float16)) == 6
    assert mats_nbytes({"a": torch.zeros(2, dtype=torch.float32), "b": torch.zeros(3, dtype=torch.float16)}) == 14
    assert q4_nbytes({"a": (torch.zeros(2, dtype=torch.uint32), torch.zeros(3, dtype=torch.float16), torch.zeros(4, dtype=torch.float16))}) == 22
    tiny = {"gate_proj": torch.eye(2), "up_proj": torch.eye(2), "down_proj": torch.eye(2)}
    assert apply_expert(tiny, torch.ones(2)).shape == (2,)
    assert apply_expert(tiny, torch.ones(3, 2)).shape == (3, 2)
    assert packed_expert_q4.__name__ == "packed_expert_q4"
    assert skip_routed_expert(21, 0, 1, 171, -1, 171)
    assert skip_routed_expert(21, 0, 1, 172, -1, -1, {172})
    assert skip_routed_expert(21, 0, 1, 3, 21, -1)
    assert not skip_routed_expert(21, 0, 2, 171, -1, 171)
    assert exact_topk_mode(True, 0.0, -1, -1, None)
    assert not exact_topk_mode(True, 0.01, -1, -1, None)
    enforce_exact_topk([{"token_index": 0, "missing_experts": [], "skipped_routed_experts": []}], 0)
    inv = exact_topk_invariant_summary([{"routes": [{"top_experts": [1, 2], "missing_experts": [], "skipped_routed_experts": []}]}], True)
    assert inv["status"] == "PASSED" and inv["selected_expert_slots"] == 2
    inv = exact_topk_invariant_summary([{"missing_expert_count": 1, "skipped_routed_expert_count": 0}], True, 1, 2)
    assert inv["status"] == "FAILED" and inv["exact_expert_slots_executed"] == 1
    try:
        enforce_exact_topk([{"token_index": 0, "missing_experts": [7], "skipped_routed_experts": []}], 3)
        raise AssertionError("dropped exact top-k accepted")
    except RuntimeError:
        pass
    configure_q4_cache(0)
    assert q4_cache_stats()["enabled"] is False
    configure_q4_cache(1)
    assert q4_cache_stats()["enabled"] is True
    assert q4_cache_stats()["loaded_bytes"] == 0
    assert q4_cache_stats()["packed_cache"]["enabled"] is False
    configure_packed_q4_cache(1)
    assert q4_cache_stats()["packed_cache"]["enabled"] is True
    configure_packed_q4_cache(0)
    configure_packed_q4_layer_cache(2, 2)
    layer_stats = q4_cache_stats()["packed_layer_cache"]
    assert layer_stats["enabled"] is True
    assert layer_stats["layers"] == 2
    assert layer_stats["budget_bytes"] == 2 * 1024 * 1024
    assert layer_stats["loaded_bytes"] == 0
    assert layer_stats["loaded_entries"] == 0
    assert packed_q4_cache_for_layer(1) is Q4_PACKED_LAYER_CACHES[1]
    assert packed_q4_key("pack", 1, 2)[0] == "packed"
    assert evict_q4_packed_slot("pack", 1, 2) is False
    configure_packed_q4_layer_cache(0, 0)
    import tempfile
    from safetensors.torch import save_file
    with tempfile.TemporaryDirectory() as tmp:
        source_shard = "source.safetensors"
        source_index = {"weight_map": {}}
        source_tensors = {}
        for proj in PROJS:
            prefix = f"language_model.model.layers.0.mlp.switch_mlp.{proj}"
            for suffix, tensor in (
                (".weight", torch.zeros((8, 1), dtype=torch.uint32)),
                (".scales", torch.ones((8, 1), dtype=torch.bfloat16)),
                (".biases", torch.zeros((8, 1), dtype=torch.bfloat16)),
            ):
                name = prefix + suffix
                source_tensors[name] = tensor
                source_index["weight_map"][name] = source_shard
        for suffix, tensor in (
            (".weight", q64),
            (".scales", s64),
            (".biases", b64),
        ):
            name = "linear" + suffix
            source_tensors[name] = tensor
            source_index["weight_map"][name] = source_shard
        for suffix, tensor in (
            (".weight", q8_64),
            (".scales", s64.clone()),
            (".biases", b64.clone()),
        ):
            name = "linear8" + suffix
            source_tensors[name] = tensor
            source_index["weight_map"][name] = source_shard
        save_file(source_tensors, os.path.join(tmp, source_shard))
        linear_cfg = {"quantization": {"linear": {"bits": 4, "group_size": 64}, "linear8": {"bits": 8, "group_size": 64}}}
        configure_native_lowbit_linear(False)
        plain_linear = qlinear(tmp, source_index, linear_cfg, "linear", x64.reshape(1, -1))
        plain_linear8 = qlinear(tmp, source_index, linear_cfg, "linear8", x64.reshape(1, -1))
        configure_native_lowbit_linear(True)
        configure_lowbit_linear_cache(1)
        native_linear = qlinear(tmp, source_index, linear_cfg, "linear", x64.reshape(1, -1))
        native_linear8 = qlinear(tmp, source_index, linear_cfg, "linear8", x64.reshape(1, -1))
        _native_linear8_hit = qlinear(tmp, source_index, linear_cfg, "linear8", x64.reshape(1, -1))
        assert torch.allclose(native_linear, plain_linear, atol=1e-4)
        assert torch.allclose(native_linear8, plain_linear8, atol=1e-4)
        assert q4_cache_stats()["native_q4"]["native_linear_calls"] == 3
        assert q4_cache_stats()["native_q4"]["q4_matvec_calls"] == 1
        assert q4_cache_stats()["native_q4"]["q8_matvec_calls"] == 2
        assert q4_cache_stats()["native_q4"]["lowbit_matvec_s"] > 0.0
        assert q4_cache_stats()["lowbit_linear_cache"]["hits"] == 1
        configure_native_lowbit_linear(False)
        configure_lowbit_linear_cache(0)
        Q4_IO_STATS.clear()
        configure_q4_cache(0)
        with ExitStack() as stack:
            handles = {}
            for expert in (6, 7):
                cached_source_expert_q4(
                    tmp,
                    source_index,
                    {},
                    0,
                    expert,
                    lambda expert=expert: source_expert_q4_from_handles(handles, stack, tmp, source_index, 0, expert),
                )
        assert Q4_IO_STATS["source_handle_opens"] == 1
        configure_q4_cache(1)
        loaded_source = load_q4_source_slots(tmp, source_index, {}, [(0, 7)], pin=True)
        assert loaded_source["inserted"] == 1 and loaded_source["requests"] == 1
        hit_source = load_q4_source_slots(tmp, source_index, {}, [(0, 7)], pin=True)
        assert hit_source["hit"] == 1
        assert evict_q4_source_slot(0, 7)

        shard = "tiny.safetensors"
        manifest = {"layers": {"0": {"experts": [7], "shard": shard}}}
        tensors = {}
        for proj in PROJS:
            prefix = f"language_model.model.layers.0.mlp.switch_mlp.{proj}"
            tensors[prefix + ".weight"] = torch.zeros((1, 1), dtype=torch.uint32)
            tensors[prefix + ".scales"] = torch.ones((1, 1), dtype=torch.bfloat16)
            tensors[prefix + ".biases"] = torch.zeros((1, 1), dtype=torch.bfloat16)
        save_file(tensors, os.path.join(tmp, shard))
        configure_packed_q4_cache(1)
        loaded = load_q4_packed_slots(tmp, manifest, [(0, 7)], pin=True)
        assert loaded["inserted"] == 1 and loaded["requests"] == 1
        hit = load_q4_packed_slots(tmp, manifest, [(0, 7)], pin=True)
        assert hit["hit"] == 1
        assert evict_q4_packed_slot(tmp, 0, 7)
        with safe_open(os.path.join(tmp, shard), framework="pt", device="cpu") as f:
            no_clone = packed_expert_q4_payload_from_handle(f, manifest, 0, 7, clone=False)
            assert no_clone["gate_proj"][0].shape == (1,)
            local_contiguous = packed_expert_q4_payload_from_handle(f, manifest, 0, 7, clone=False, contiguous=True)
            assert local_contiguous["gate_proj"][0].is_contiguous()
        configure_packed_q4_cache(0)
    configure_q4_cache(1)
    assert Q4_CACHE is not None
    loaded = Q4_CACHE.get_entry(("fake",), lambda: ({"a": (torch.zeros(1, dtype=torch.uint32), torch.zeros(1), torch.zeros(1))}, 12))
    assert loaded[1] == 12
    assert q4_cache_stats()["loaded_bytes"] == 12
    assert q4_cache_stats()["loaded_entries"] == 1
    assert Q4_CACHE.get_entry(("fake",), lambda: (_ for _ in ()).throw(AssertionError()))[1] == 12
    assert Q4_CACHE.evict_key(("fake",))
    assert ("fake",) not in Q4_CACHE.entries
    assert not Q4_CACHE.evict_key(("fake",))
    assert evict_q4_source_slot(0, 1) is False
    cache = Q4ExpertCache(24)
    payload = lambda: ({"x": (torch.zeros(1, dtype=torch.uint32), torch.zeros(1), torch.zeros(1))}, 12)
    cache.get_entry(("a",), payload)
    cache.get_entry(("b",), payload, pin=True)
    cache.get_entry(("c",), payload)
    assert ("a",) not in cache.entries
    assert ("b",) in cache.entries
    assert ("b",) in cache.pinned
    assert ("c",) in cache.entries
    cache.get_entry(("d",), payload, pin=True)
    assert ("c",) not in cache.entries
    assert ("d",) in cache.entries
    cache.get_entry(("e",), payload)
    assert ("e",) not in cache.entries
    assert cache.skipped_insertions == 1
    old_cache = Q4_CACHE
    Q4_CACHE = cache
    detail = q4_cache_key_stats(3)
    assert detail["top_misses"][0]["misses"] >= 1
    assert any(row["key"] == ["b"] for row in detail["pinned"])
    Q4_CACHE = old_cache
    configure_q4_cache(0)
    assert prefetch_q4_from_profile("", {}, {}, "", 1)["enabled"] is False
    profile = {"q4_bytes_per_expert": 512 * 1024, "global_top_missing_slots_by_mass": [{"i": i} for i in range(5)]}
    assert profile_prefetch_rows(profile, 0, 0) == profile["global_top_missing_slots_by_mass"]
    assert [r["i"] for r in profile_prefetch_rows(profile, 0, 0)] == [0, 1, 2, 3, 4]
    assert [r["i"] for r in profile_prefetch_rows(profile, 3, 0)] == [0, 1, 2]
    assert [r["i"] for r in profile_prefetch_rows(profile, 0, 1)] == [0, 1]
    assert [r["i"] for r in profile_prefetch_rows(profile, 2, 1)] == [0, 1]
    manifest = {"layers": {"0": {"experts": [1]}, "1": {"experts": []}}}
    plan = {"layers": {"0": {"routes": [{"top_experts": [1, 2], "weights": [0.75, 0.25]}]}, "1": {"keep": [3]}}}
    assert route_plan_missing_slots(manifest, plan) == [
        {"layer": 0, "expert": 2, "mass": 0.25, "count": 1},
        {"layer": 1, "expert": 3, "mass": 0.0, "count": 0},
    ]
    assert prefetch_q4_from_route_plan("", {}, {}, {}, "", 0)["enabled"] is False
    cos, sin = rope_cos_sin({"head_dim": 256, "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10000000}}, [3, 4])
    assert cos.shape == (2, 64)
    assert sin.shape == (2, 64)
    patch_rms_norm("plain")
    assert rms_norm is not ORIGINAL_RMS_NORM
    patch_rms_norm("hf-offset")
    assert rms_norm is ORIGINAL_RMS_NORM
    class Args:
        load_missing_experts = True
        missing_min_weight = 0.0
        skip_last_token_routed_layer = -1
    assert not is_compression_candidate(Args)
    Args.load_missing_experts = False
    assert is_compression_candidate(Args)
    Args.load_missing_experts = True
    Args.missing_min_weight = 0.01
    assert is_compression_candidate(Args)
    print("self-test passed")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir")
    p.add_argument("--pack", default="generated_packs/qwen3.6-k32-prompt-proxy-routed")
    p.add_argument("--prompt")
    p.add_argument("--last-tokens", type=int, default=4)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--load-missing-experts", action="store_true")
    p.add_argument("--missing-min-weight", type=float, default=0.0)
    p.add_argument("--missing-min-layer", type=int, default=0)
    p.add_argument("--q4-cache-mb", type=int, default=0)
    p.add_argument("--max-resident-cache-gb", type=float, default=8.0)
    p.add_argument("--max-rss-gb", type=float, default=8.0)
    p.add_argument("--direct-q4-experts", action="store_true")
    p.add_argument("--native-q4-experts", action="store_true")
    p.add_argument("--native-lowbit-kernel", choices=("auto", "scalar", "neon"), default="auto", help="Native packed q4/q8 matvec backend; auto selects NEON on ARM64")
    p.add_argument("--native-moe-layer", action="store_true", help="Experimental: batch selected exact q4 experts into one native call per token/layer")
    p.add_argument("--q4-cache-packed-experts", action="store_true")
    p.add_argument("--skip-last-token-routed-layer", type=int, default=-1)
    p.add_argument("--rmsnorm-mode", choices=("hf-offset", "plain"), default="hf-offset")
    p.add_argument("--allow-untrusted-compression", action="store_true")
    p.add_argument("--golden-dir", default="golden/qwen3.6-official")
    p.add_argument("--source-vs-golden", default="docs/plans/qwen3.6-source-vs-golden.json")
    p.add_argument("--official-cache-parity", default="docs/plans/qwen3.6-official-cache-parity.json")
    p.add_argument("--golden-sanity", default="docs/plans/qwen3.6-golden-sanity.json")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not args.local_dir or not args.prompt:
        p.error("--local-dir and --prompt are required unless --self-test is used")
    gate = compression_gate(args.golden_dir, args.source_vs_golden, args.official_cache_parity, args.golden_sanity, args.local_dir)
    if is_compression_candidate(args) and not args.allow_untrusted_compression and not gate["compression_allowed"]:
        raise SystemExit("compression-like sparse prefix trace is frozen: " + json.dumps(gate, sort_keys=True))
    memguard.enforce_cache_budget(args.max_resident_cache_gb, args.q4_cache_mb)
    configure_q4_cache(args.q4_cache_mb)
    configure_native_lowbit_kernel(args.native_lowbit_kernel)
    configure_native_q4(args.native_q4_experts)
    configure_native_moe_layer(args.native_moe_layer)
    patch_rms_norm(args.rmsnorm_mode)
    result = run(args.local_dir, args.pack, args.prompt, args.last_tokens, args.layers, args.topk, args.load_missing_experts, args.missing_min_weight, args.missing_min_layer, args.direct_q4_experts, args.skip_last_token_routed_layer, args.q4_cache_packed_experts)
    result["q4_cache"] = q4_cache_stats()
    result["native_q4_experts"] = args.native_q4_experts
    result["native_lowbit_kernel"] = native_lowbit_kernel_status()
    result["native_moe_layer"] = args.native_moe_layer
    result["compression_gate"] = gate
    result["compression_candidate"] = is_compression_candidate(args)
    result["max_rss_bytes"] = max_rss_bytes()
    memguard.annotate_rss(result, args.max_rss_gb)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["max_rss_within_limit"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
