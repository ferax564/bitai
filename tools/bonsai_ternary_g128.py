#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0

"""Bonsai 2.5-style Ternary g128 + Blockwise T128 Hadamard codec & Metal kernel.

Implements PrismML Ternary Bonsai 2.5's core compression primitive:
  - Blockwise normalized Sylvester Walsh-Hadamard transform (T128) folded into
    weights offline and applied to activations at runtime.
  - True ternary weights {-1, 0, +1} packed 5 trits per byte (26 bytes per 128
    weights) + 1 FP16 scale per 128-weight group = 28 bytes / 128 weights
    (1.750 bits per weight; 9.14x smaller than FP16).
  - Pure-NumPy reference path (always runnable) + MLX Metal kernel path
    (`mx.fast.metal_kernel`) using an L1 constant-memory 243-entry trit LUT
    and fused T128 activation rotation.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


GROUP_SIZE = 128
PACKED_BYTES_PER_GROUP = 26  # ceil(128 / 5) = 26 bytes (130 trit slots)
BYTES_PER_GROUP = PACKED_BYTES_PER_GROUP + 2  # + fp16 scale = 28 bytes = 1.75 bpw

_TRIT_LUT = np.zeros((256, 5), dtype=np.int8)
for _b in range(243):
    _v = _b
    for _k in range(5):
        _TRIT_LUT[_b, _k] = (_v % 3) - 1
        _v //= 3

_TERNARY_G128_MATVEC_KERNEL: Any | None = None
_FUSED_T128_KERNEL: Any | None = None


def t128_numpy(x: np.ndarray) -> np.ndarray:
    """Normalized Sylvester Walsh-Hadamard transform along last dim in blocks of 128."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.shape[-1] % GROUP_SIZE != 0:
        raise ValueError(f"last dim must be divisible by {GROUP_SIZE}, got {arr.shape[-1]}")
    orig_shape = arr.shape
    blocks = arr.reshape(-1, GROUP_SIZE).copy()
    h = 1
    while h < GROUP_SIZE:
        blocks = blocks.reshape(-1, GROUP_SIZE // (2 * h), 2, h)
        a = blocks[:, :, 0, :].copy()
        b = blocks[:, :, 1, :].copy()
        blocks[:, :, 0, :] = a + b
        blocks[:, :, 1, :] = a - b
        blocks = blocks.reshape(-1, GROUP_SIZE)
        h <<= 1
    blocks *= 1.0 / math.sqrt(GROUP_SIZE)
    return blocks.reshape(orig_shape)


def pad_cols_g128(weight: np.ndarray) -> np.ndarray:
    """Zero-pad [out, in] to in % 128 == 0 (exact under T128: H is orthogonal)."""
    w = np.asarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"weight must be [out, in], got {w.shape}")
    pad = (-w.shape[1]) % GROUP_SIZE
    return np.pad(w, ((0, 0), (0, pad))) if pad else w


def pack_ternary_g128(
    weight: np.ndarray,
    *,
    hadamard: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize [out_features, in_features] float matrix into Bonsai Ternary g128.

    Returns:
        packed: uint8 [out_features, in_features // 128, 26]
        scales: float16 [out_features, in_features // 128]
    """
    w = pad_cols_g128(weight)
    out_f, in_f = w.shape
    n_groups = in_f // GROUP_SIZE

    work = t128_numpy(w) if hadamard else w
    groups = work.reshape(out_f * n_groups, GROUP_SIZE)

    packed = np.full((out_f * n_groups, PACKED_BYTES_PER_GROUP), 121, dtype=np.uint8)
    scales = np.zeros((out_f * n_groups,), dtype=np.float16)

    # Vectorized MSE-optimal threshold search across 6 dead-zone ratios
    abs_g = np.abs(groups)
    mean_abs = abs_g.mean(axis=1, keepdims=True)
    max_abs = abs_g.max(axis=1, keepdims=True)

    best_sse = np.full((out_f * n_groups,), np.inf, dtype=np.float64)
    best_trits = np.zeros_like(groups, dtype=np.int8)
    best_scale = np.zeros((out_f * n_groups,), dtype=np.float32)

    candidates = [
        0.5 * mean_abs,
        0.75 * mean_abs,
        1.0 * mean_abs,
        1.25 * mean_abs,
        0.33 * max_abs,
        0.5 * max_abs,
    ]
    for tau in candidates:
        tau_safe = np.maximum(tau, 1e-8)
        trits = np.where(groups >= tau_safe, 1, np.where(groups <= -tau_safe, -1, 0)).astype(np.int8)
        active = (trits != 0)
        counts = active.sum(axis=1)
        scale = np.where(
            counts > 0,
            (abs_g * active).sum(axis=1) / np.maximum(counts, 1),
            0.0,
        ).astype(np.float32)
        recon = trits.astype(np.float32) * scale[:, None]
        sse = ((groups - recon) ** 2).sum(axis=1, dtype=np.float64)
        better = sse < best_sse
        best_sse = np.where(better, sse, best_sse)
        best_scale = np.where(better, scale, best_scale)
        best_trits = np.where(better[:, None], trits, best_trits)

    scales[:] = best_scale.astype(np.float16)

    # Pad 128 -> 130 trits (26 * 5) and pack 5 trits per byte
    padded = np.zeros((out_f * n_groups, 130), dtype=np.uint8)
    padded[:, :GROUP_SIZE] = (best_trits + 1).astype(np.uint8)
    padded[:, GROUP_SIZE:] = 1  # trit 0 -> code 1
    reshaped = padded.reshape(out_f * n_groups, PACKED_BYTES_PER_GROUP, 5)
    packed[:] = (
        reshaped[:, :, 0]
        + 3 * reshaped[:, :, 1]
        + 9 * reshaped[:, :, 2]
        + 27 * reshaped[:, :, 3]
        + 81 * reshaped[:, :, 4]
    )

    return packed.reshape(out_f, n_groups, PACKED_BYTES_PER_GROUP), scales.reshape(out_f, n_groups)


def unpack_ternary_g128(
    packed: np.ndarray,
    scales: np.ndarray,
    *,
    hadamard: bool = True,
) -> np.ndarray:
    """Reconstruct dense float32 weights (for parity / SQNR validation only)."""
    out_f, n_groups, _ = packed.shape
    trits = _TRIT_LUT[packed.reshape(-1, PACKED_BYTES_PER_GROUP)]  # [G, 26, 5]
    trits = trits.reshape(out_f * n_groups, 130)[:, :GROUP_SIZE].astype(np.float32)
    recon = trits * scales.reshape(-1, 1).astype(np.float32)
    recon = recon.reshape(out_f, n_groups * GROUP_SIZE)
    return t128_numpy(recon) if hadamard else recon


def ternary_g128_matvec_numpy(
    x: np.ndarray,
    packed: np.ndarray,
    scales: np.ndarray,
    *,
    hadamard: bool = True,
) -> np.ndarray:
    """Exact reference matvec y = x @ W^T consuming packed g128 trits."""
    out_f, n_groups, _ = packed.shape
    x_vec = np.asarray(x, dtype=np.float32).reshape(-1)
    x_vec = np.pad(x_vec, (0, n_groups * GROUP_SIZE - x_vec.size))
    xh = t128_numpy(x_vec) if hadamard else x_vec
    xh_g = xh.reshape(n_groups, GROUP_SIZE)
    trits = _TRIT_LUT[packed].reshape(out_f, n_groups, 130)[:, :, :GROUP_SIZE].astype(np.float32)
    dots = np.einsum("ong,ng->on", trits, xh_g)
    return (dots * scales.astype(np.float32)).sum(axis=1)


def _metal_ternary_g128_kernel(mx: Any) -> Any:
    """MLX Metal kernel: direct 5-trit-per-byte g128 matvec (no dense FP16 expansion)."""
    global _TERNARY_G128_MATVEC_KERNEL
    if _TERNARY_G128_MATVEC_KERNEL is None:
        source = """
            uint row = thread_position_in_grid.x;
            float acc = 0.0f;
            for (uint g = 0u; g < N_GROUPS; ++g) {
                uint p_base = (row * N_GROUPS + g) * 26u;
                uint x_base = g * 128u;
                float s = float(scales[row * N_GROUPS + g]);
                if (s == 0.0f) {
                    continue;
                }
                float group_acc = 0.0f;
                for (uint b = 0u; b < 25u; ++b) {
                    uint code = uint(packed[p_base + b]);
                    uint base_i = x_base + b * 5u;
                    int t0 = int(code % 3u) - 1; code /= 3u;
                    int t1 = int(code % 3u) - 1; code /= 3u;
                    int t2 = int(code % 3u) - 1; code /= 3u;
                    int t3 = int(code % 3u) - 1; code /= 3u;
                    int t4 = int(code) - 1;
                    group_acc += float(t0) * float(xh[base_i])
                               + float(t1) * float(xh[base_i + 1u])
                               + float(t2) * float(xh[base_i + 2u])
                               + float(t3) * float(xh[base_i + 3u])
                               + float(t4) * float(xh[base_i + 4u]);
                }
                {
                    uint code = uint(packed[p_base + 25u]);
                    uint base_i = x_base + 125u;
                    int t0 = int(code % 3u) - 1; code /= 3u;
                    int t1 = int(code % 3u) - 1; code /= 3u;
                    int t2 = int(code % 3u) - 1;
                    group_acc += float(t0) * float(xh[base_i])
                               + float(t1) * float(xh[base_i + 1u])
                               + float(t2) * float(xh[base_i + 2u]);
                }
                acc += s * group_acc;
            }
            out[row] = acc;
        """
        _TERNARY_G128_MATVEC_KERNEL = mx.fast.metal_kernel(
            name="bonsai_ternary_g128_matvec",
            input_names=["xh", "packed", "scales"],
            output_names=["out"],
            source=source,
        )
    return _TERNARY_G128_MATVEC_KERNEL


def ternary_g128_matvec_metal(
    x: Any,
    packed: Any,
    scales: Any,
    *,
    hadamard: bool = True,
    mx: Any | None = None,
) -> Any:
    """Run Bonsai-style T128 + Ternary g128 matvec on Apple Silicon Metal via MLX."""
    if mx is None:
        import mlx.core as mx
    from escha_mlx_kernels import t128_scale_metal

    out_f, n_groups, _ = packed.shape
    in_f = n_groups * GROUP_SIZE
    x_vec = x.reshape(in_f).astype(mx.float32)
    if hadamard:
        ones = mx.ones((in_f,), dtype=mx.float32)
        xh = t128_scale_metal(x_vec, ones, scale_before=True, mx=mx)
    else:
        xh = x_vec
    return _metal_ternary_g128_kernel(mx)(
        inputs=[
            xh.reshape(in_f),
            packed.reshape(out_f * n_groups * PACKED_BYTES_PER_GROUP).astype(mx.uint8),
            scales.reshape(out_f * n_groups).astype(mx.float16),
        ],
        template=[("N_GROUPS", int(n_groups))],
        grid=(int(out_f), 1, 1),
        threadgroup=(min(256, int(out_f)), 1, 1),
        output_shapes=[(int(out_f),)],
        output_dtypes=[mx.float32],
    )[0]


# ---------------------------------------------------------------------------
# CompactRes128: 2-pass residual ternary in the T128-rotated domain.
#   W_rot ~= s0*q0 + s1*q1, 2 x 28 B per 128-group = 56 B = 3.50 bpw.
# Layout: packed uint8 [2, out, G, 26], scales float16 [2, out, G].
# ---------------------------------------------------------------------------


def pack_compact_res128(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize W_rot -> (q0, s0), residual W_rot - s0*q0 -> (q1, s1)."""
    w_rot = t128_numpy(pad_cols_g128(weight))
    p0, s0 = pack_ternary_g128(w_rot, hadamard=False)
    resid = w_rot - unpack_ternary_g128(p0, s0, hadamard=False)  # uses fp16-rounded s0
    p1, s1 = pack_ternary_g128(resid, hadamard=False)
    return np.stack([p0, p1]), np.stack([s0, s1])


def unpack_compact_res128(packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Dense float32 [out, padded_in] reconstruction in the original domain."""
    w_rot = sum(unpack_ternary_g128(p, s, hadamard=False) for p, s in zip(packed, scales))
    return t128_numpy(w_rot)


def compact_res128_matvec_numpy(x: np.ndarray, packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
    return sum(ternary_g128_matvec_numpy(x, p, s, hadamard=True) for p, s in zip(packed, scales))


def packed_nbytes(packed: np.ndarray, scales: np.ndarray) -> int:
    """Exact storage bytes incl. fp16 scales and K-padding groups."""
    return int(np.asarray(packed).nbytes + np.asarray(scales).nbytes)


# ---------------------------------------------------------------------------
# Fused Metal kernel: zero-pad + WHT_128 in threadgroup memory + packed base-3
# trit decode + dot + scale, for 1 (T128) or 2 (CompactRes128) ternary passes,
# batched over BT activation rows per threadgroup.
# K is tiled in TG_G groups of 128 so threadgroup memory is BT*TG_G*128 floats
# regardless of K (the old untiled kernel overflowed 32 KiB at K >= 8192).
# PREROT=1 consumes an already-rotated, padded x_rot [B, KP] (see
# wht128_prerotate) so q/k/v and gate/up share one WHT_128 per layer.
# Grid: x = 32 lanes * ROWS simdgroups per TG (RPS output rows per simdgroup),
#       y = ceil(B / BT) batch tiles.
# ---------------------------------------------------------------------------

_FUSED_ROWS = 8  # simdgroups per threadgroup
_FUSED_RPS = 4  # output rows per simdgroup
_TG_MEM_FLOATS = 8192 - 2  # 32 KiB threadgroup memory budget
_TILE_FLOATS = 2048  # per-TG x tile (8 KiB): keeps occupancy high; swept on M3 Pro
_FUSED_KERNELS: dict[tuple[bool, bool], Any] = {}


def _trit_lut_header() -> str:
    rows4 = ",".join("float4(%d,%d,%d,%d)" % tuple(_TRIT_LUT[c, :4]) for c in range(243))
    rows1 = ",".join(str(int(_TRIT_LUT[c, 4])) for c in range(243))
    return (f"constant float4 BONSAI_LUT4[243] = {{{rows4}}};\n"
            f"constant float BONSAI_LUT1[243] = {{{rows1}}};\n")


def _shuffle_wht_load(nsg: str, tile: str) -> str:
    """MSL: load a BT x TG_G-group x tile straight from device, WHT_128 each group in registers
    (4 values/lane, simd_shuffle_xor for h<32), store to xs. One barrier instead of seven."""
    return f"""
            for (uint u = (tid >> 5u); u < BT * TG_G; u += {nsg}) {{
                uint bb = u / TG_G;
                uint gl = u - bb * TG_G;
                uint kb = k0 + gl * 128u;
                float r[4];
                for (uint i = 0u; i < 4u; ++i) {{
                    uint k = kb + lane + 32u * i;
                    r[i] = (k < XK && b0 + bb < B && (k0 / 128u) + gl < NG) ? float(x[(b0 + bb) * XK + k]) : 0.0f;
                }}
                for (uint h = 1u; h < 32u; h <<= 1u) {{
                    bool hi = (lane & h) != 0u;
                    for (uint i = 0u; i < 4u; ++i) {{
                        float o = simd_shuffle_xor(r[i], ushort(h));
                        r[i] = hi ? (o - r[i]) : (r[i] + o);
                    }}
                }}
                float a0 = r[0] + r[1], a1 = r[0] - r[1], a2 = r[2] + r[3], a3 = r[2] - r[3];
                uint o0 = bb * {tile} + gl * 128u + lane;
                xs[o0] = a0 + a2;
                xs[o0 + 32u] = a1 + a3;
                xs[o0 + 64u] = a0 - a2;
                xs[o0 + 96u] = a1 - a3;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);"""


def _fused_t128_kernel(mx: Any, prerot: bool = False, lut: bool = False) -> Any:
    key = (prerot, lut)
    if key not in _FUSED_KERNELS:
        if lut:
            decode = """
                    float4 t4 = BONSAI_LUT4[code];
                    float t5 = BONSAI_LUT1[code];
                    for (uint b = 0u; b < BT; ++b) {
                        uint o = b * TILE + base;
                        acc[rr * BT + b] += s * (dot(t4, float4(xs[o], xs[o + 1u], xs[o + 2u], xs[o + 3u]))
                                                 + t5 * xs[o + 4u]);
                    }"""
        else:
            decode = """
                    float t0 = float(int(code % 3u) - 1); code /= 3u;
                    float t1 = float(int(code % 3u) - 1); code /= 3u;
                    float t2 = float(int(code % 3u) - 1); code /= 3u;
                    float t3 = float(int(code % 3u) - 1); code /= 3u;
                    float t4 = float(int(code) - 1);
                    for (uint b = 0u; b < BT; ++b) {
                        uint o = b * TILE + base;
                        acc[rr * BT + b] += s * (t0 * xs[o] + t1 * xs[o + 1u] + t2 * xs[o + 2u]
                                                 + t3 * xs[o + 3u] + t4 * xs[o + 4u]);
                    }"""
        plain_load = """
                for (uint i = tid; i < BT * TILE; i += TGS) {
                    uint b = i / TILE;
                    uint k = k0 + (i - b * TILE);
                    float v = 0.0f;
                    if (k < XK && b0 + b < B) {
                        v = float(x[(b0 + b) * XK + k]);
                    }
                    xs[i] = v;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);"""
        load = plain_load if prerot else _shuffle_wht_load("ROWS", "TILE")
        source = """
            constexpr uint TGS = 32u * ROWS;
            constexpr uint NG = KP / 128u;
            constexpr uint TILE = TG_G * 128u;
            constexpr uint XK = PREROT ? KP : K;  // row stride of x
            threadgroup float xs[BT * TILE + 2];
            uint tid = thread_position_in_threadgroup.x;
            uint lane = tid & 31u;
            uint b0 = threadgroup_position_in_grid.y * BT;
            uint row0 = (threadgroup_position_in_grid.x * ROWS + (tid >> 5u)) * RPS;
            float acc[RPS * BT];
            for (uint i = 0u; i < RPS * BT; ++i) {
                acc[i] = 0.0f;
            }
            if (tid < 2u) {
                xs[BT * TILE + tid] = 0.0f;  // slack read by j==25 pad trits (weight 0)
            }
            for (uint g0 = 0u; g0 < NG; g0 += TG_G) {
                uint k0 = g0 * 128u;
                %LOAD%
                uint g1 = min(g0 + TG_G, NG);
                for (uint rr = 0u; rr < RPS; ++rr) {
                    uint row = row0 + rr;
                    if (row >= OUT) {
                        break;
                    }
                    for (uint r = 0u; r < RES; ++r) {
                        uint rbase = (r * OUT + row) * NG;
                        // constexpr trip count lets the compiler unroll and overlap the byte loads
                        #pragma unroll
                        for (uint it = 0u; it < (TG_G * 26u + 31u) / 32u; ++it) {
                            uint bi = g0 * 26u + lane + 32u * it;
                            if (bi >= g1 * 26u) {
                                break;
                            }
                            uint g = bi / 26u;
                            uint j = bi - g * 26u;
                            float s = float(scales[rbase + g]);
                            uint code = uint(packed[rbase * 26u + bi]);
                            uint base = (g - g0) * 128u + j * 5u;
                            %DECODE%
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint rr = 0u; rr < RPS; ++rr) {
                uint row = row0 + rr;
                for (uint b = 0u; b < BT; ++b) {
                    float v = simd_sum(acc[rr * BT + b]);
                    if (lane == 0u && row < OUT && b0 + b < B) {
                        out[(b0 + b) * OUT + row] = PREROT ? v : v * 0.08838834764831845f;
                    }
                }
            }
        """.replace("%LOAD%", load).replace("%DECODE%", decode)
        _FUSED_KERNELS[key] = mx.fast.metal_kernel(
            name=f"bonsai_fused_wht128_ternary_g128_tiled_p{int(prerot)}_l{int(lut)}",
            input_names=["x", "packed", "scales"],
            output_names=["out"],
            source=source,
            header=_trit_lut_header() if lut else "",
        )
    return _FUSED_KERNELS[key]


def _launch_fused(mx, x, packed_flat, scales_flat, *, res, out_f, n_groups, k, prerot, rps, tile_groups, lut,
                  out_dtype=None):
    """x: any [..., k] contiguous (indexed flat, no reshape nodes); packed/scales already 1-D."""
    kp = n_groups * GROUP_SIZE
    batch = int(x.size) // k
    bt = 1
    while bt * 2 <= min(batch, 8) and bt * 2 * GROUP_SIZE <= _TILE_FLOATS:
        bt *= 2
    tg = tile_groups or max(1, _TILE_FLOATS // (bt * GROUP_SIZE))
    tg = max(1, min(tg, n_groups, _TG_MEM_FLOATS // (bt * GROUP_SIZE)))  # never exceed 32 KiB
    rps = rps or _FUSED_RPS
    n_tg = (out_f + _FUSED_ROWS * rps - 1) // (_FUSED_ROWS * rps)
    return _fused_t128_kernel(mx, prerot, lut)(
        inputs=[x, packed_flat, scales_flat],
        template=[("K", k), ("KP", kp), ("OUT", out_f), ("B", batch), ("BT", bt),
                  ("RES", res), ("ROWS", _FUSED_ROWS), ("RPS", rps), ("TG_G", tg),
                  ("PREROT", bool(prerot))],
        grid=(32 * _FUSED_ROWS * n_tg, (batch + bt - 1) // bt, 1),
        threadgroup=(32 * _FUSED_ROWS, 1, 1),
        output_shapes=[tuple(x.shape[:-1]) + (out_f,)],
        output_dtypes=[out_dtype or mx.float32],
    )[0]


_DEFAULT_LUT = False  # set from M3 Pro profiling (see docs/plans/r2-metal-decode.md)


def fused_wht128_ternary_g128_matvec(
    x: Any,
    packed: Any,
    scales: Any,
    *,
    in_features: int | None = None,
    rows_per_simdgroup: int = 0,
    tile_groups: int = 0,
    lut: bool | None = None,
    out_dtype: Any | None = None,
    mx: Any | None = None,
) -> Any:
    """Single-launch y = x @ W^T for T128 (packed [out,G,26]) or CompactRes128 ([2,out,G,26]).

    x: [B, in_features] or [in_features] (fp16/fp32, unpadded). Returns float32 [B, out] / [out].
    """
    if mx is None:
        import mlx.core as mx
    n_groups = int(packed.shape[-2])
    kp = n_groups * GROUP_SIZE
    k = int(in_features if in_features is not None else x.shape[-1])
    if not (kp - GROUP_SIZE < k <= kp):
        raise ValueError(f"in_features {k} inconsistent with {n_groups} groups")
    if int(x.shape[-1]) != k:
        x = x.reshape(-1, k)
    if x.dtype not in (mx.float16, mx.float32):
        x = x.astype(mx.float32)
    return _launch_fused(mx, x, packed.reshape(-1), scales.reshape(-1), res=2 if packed.ndim == 4 else 1,
                         out_f=int(packed.shape[-3]), n_groups=n_groups, k=k, prerot=False, rps=rows_per_simdgroup,
                         tile_groups=tile_groups, lut=_DEFAULT_LUT if lut is None else lut, out_dtype=out_dtype)


_H128_MX: dict[Any, Any] = {}


def t128_matrix() -> np.ndarray:
    """Dense normalized Sylvester H_128 (symmetric, orthonormal) as float32 [128, 128]."""
    return t128_numpy(np.eye(GROUP_SIZE, dtype=np.float32))


def wht128_transform(x: np.ndarray) -> np.ndarray:
    """Alias of t128_numpy (blockwise normalized WHT_128 along the last dim)."""
    return t128_numpy(x)


def wht128_prerotate(x: Any, n_groups: int | None = None, *, mx: Any | None = None) -> Any:
    """x [..., K] -> zero-padded, blockwise-rotated fp32 x_rot [..., G*128] (one launch, MLX matmul)."""
    if mx is None:
        import mlx.core as mx
    k = int(x.shape[-1])
    g = int(n_groups if n_groups is not None else -(-k // GROUP_SIZE))
    xf = x.astype(mx.float32)
    if g * GROUP_SIZE != k:
        xf = mx.pad(xf, [(0, 0)] * (x.ndim - 1) + [(0, g * GROUP_SIZE - k)])
    if "h" not in _H128_MX:
        _H128_MX["h"] = mx.array(t128_matrix())
    lead = xf.shape[:-1]
    return (xf.reshape(-1, g, GROUP_SIZE) @ _H128_MX["h"]).reshape(*lead, g * GROUP_SIZE)


def fused_ternary_g128_prerot_matvec(
    x_rot: Any,
    packed: Any,
    scales: Any,
    *,
    rows_per_simdgroup: int = 0,
    tile_groups: int = 0,
    lut: bool | None = None,
    mx: Any | None = None,
) -> Any:
    """y = x @ W^T given x_rot = wht128_prerotate(x) [B, G*128] or [G*128]; skips the in-kernel WHT."""
    if mx is None:
        import mlx.core as mx
    kp = int(packed.shape[-2]) * GROUP_SIZE
    if int(x_rot.shape[-1]) != kp:
        raise ValueError(f"x_rot last dim {x_rot.shape[-1]} != padded K {kp}")
    return _launch_fused(mx, x_rot, packed.reshape(-1), scales.reshape(-1), res=2 if packed.ndim == 4 else 1,
                         out_f=int(packed.shape[-3]), n_groups=kp // GROUP_SIZE, k=kp, prerot=True,
                         rps=rows_per_simdgroup, tile_groups=tile_groups, lut=_DEFAULT_LUT if lut is None else lut)


# ---------------------------------------------------------------------------
# Column-major ("CM") decode kernel. Same bytes as pack_ternary_g128, permuted
# losslessly at load time so that one uint32 load = byte j of group g for 4
# consecutive output rows:
#   words  uint32 [RES, G, 26, OUT/4]   scales_cm float16 [RES, G, OUT]
# Each lane owns 4 output rows; all lanes of a simdgroup read the SAME 5 x
# values per byte (threadgroup broadcast, no bank conflicts). Simdgroups split
# the TG's K range; grid.y splits K across TGs; partials are atomically added.
# WHT_128 runs in-kernel on a 128*TG_G tile (PREROT=0) or is skipped (PREROT=1).
# ---------------------------------------------------------------------------

_CM_KERNELS: dict[tuple[bool, bool], Any] = {}
_CM_KSL = 8  # simdgroups per threadgroup (K slices)


def to_colmajor_layout(packed: np.ndarray, scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[out,G,26]/[2,out,G,26] + scales -> (uint32 [RES,G,26,out/4], fp16 [RES,G,out]). Lossless permutation."""
    p = np.asarray(packed, dtype=np.uint8)
    s = np.asarray(scales, dtype=np.float16)
    if p.ndim == 3:
        p, s = p[None], s[None]
    res, out_f, n_groups, _ = p.shape
    if out_f % 4:
        raise ValueError(f"out_features must be a multiple of 4, got {out_f}")
    # [R, out, G, 26] -> [R, G, 26, out] -> group rows in quads -> little-endian uint32
    t = np.ascontiguousarray(p.transpose(0, 2, 3, 1)).reshape(res, n_groups, PACKED_BYTES_PER_GROUP, out_f // 4, 4)
    words = np.ascontiguousarray(t).view(np.uint32).reshape(res, n_groups, PACKED_BYTES_PER_GROUP, out_f // 4)
    return words, np.ascontiguousarray(s.transpose(0, 2, 1))


def from_colmajor_layout(words: np.ndarray, scales_cm: np.ndarray, *, squeeze: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of to_colmajor_layout."""
    w = np.ascontiguousarray(words, dtype=np.uint32)
    res, n_groups, nb, out4 = w.shape
    p = w.view(np.uint8).reshape(res, n_groups, nb, out4 * 4).transpose(0, 3, 1, 2)
    s = np.asarray(scales_cm).transpose(0, 2, 1)
    p, s = np.ascontiguousarray(p), np.ascontiguousarray(s)
    return (p[0], s[0]) if squeeze and res == 1 else (p, s)


def _cm_kernel(mx: Any, prerot: bool, lut: int) -> Any:
    key = (prerot, lut)
    if key in _CM_KERNELS:
        return _CM_KERNELS[key]
    if lut:
        pre = "L" if lut == 2 else "BONSAI_"
        dec = f"""
                        float4 ta = {pre}LUT4[c];
                        float tb = {pre}LUT1[c];
                        for (uint b = 0u; b < BT; ++b) {{
                            gacc[k * BT + b] += dot(ta, xa[b]) + tb * xb[b];
                        }}"""
    else:
        dec = """
                        float t0 = float(int(c % 3u) - 1); c /= 3u;
                        float t1 = float(int(c % 3u) - 1); c /= 3u;
                        float t2 = float(int(c % 3u) - 1); c /= 3u;
                        float t3 = float(int(c % 3u) - 1); c /= 3u;
                        float4 ta = float4(t0, t1, t2, t3);
                        float tb = float(int(c) - 1);
                        for (uint b = 0u; b < BT; ++b) {
                            gacc[k * BT + b] += dot(ta, xa[b]) + tb * xb[b];
                        }"""
    # tile groups past this TG's K range (>= gend) only feed lanes whose gl >= tn: never read
    load = _shuffle_wht_load("KSL", "TILE") if not prerot else """
            for (uint i = tid; i < BT * TILE; i += TGS) {
                uint b = i / TILE;
                uint kk = i - b * TILE;
                uint k = k0 + kk;
                float v = 0.0f;
                if (kk < tn * 128u && k < XK && b0 + b < B) {
                    v = float(x[(b0 + b) * XK + k]);
                }
                xs[i] = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);"""
    source = """
        constexpr uint TGS = 32u * KSL;
        constexpr uint NG = KP / 128u;
        constexpr uint OUT4 = OUT / 4u;
        constexpr uint TILE = TG_G * 128u;
        constexpr uint XK = PREROT ? KP : K;
        threadgroup float xs[BT * TILE + 8];
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg = tid >> 5u;
        uint q = threadgroup_position_in_grid.x * 32u + lane;
        bool qok = q < OUT4;
        uint b0 = threadgroup_position_in_grid.z * BT;
        uint gbeg = threadgroup_position_in_grid.y * GPT;
        uint gend = min(gbeg + uint(GPT), NG);
        if (tid < 8u) {
            xs[BT * TILE + tid] = 0.0f;
        }
        %TGLUT%
        float acc[4 * BT];
        for (uint i = 0u; i < 4u * BT; ++i) {
            acc[i] = 0.0f;
        }
        for (uint t0 = gbeg; t0 < gend; t0 += TG_G) {
            uint tn = min(uint(TG_G), gend - t0);
            uint k0 = t0 * 128u;
            %LOAD%
            if (qok) {
                for (uint gl = sg; gl < tn; gl += KSL) {
                    uint g = t0 + gl;
                    for (uint r = 0u; r < RES; ++r) {
                        float gacc[4 * BT];
                        for (uint i = 0u; i < 4u * BT; ++i) {
                            gacc[i] = 0.0f;
                        }
                        uint wbase = ((r * NG + g) * 26u) * OUT4 + q;
                        for (uint j = 0u; j < 26u; ++j) {
                            uint w = words[wbase + j * OUT4];
                            float4 xa[BT];
                            float xb[BT];
                            for (uint b = 0u; b < BT; ++b) {
                                uint o = b * TILE + gl * 128u + j * 5u;
                                xa[b] = float4(xs[o], xs[o + 1u], xs[o + 2u], xs[o + 3u]);
                                xb[b] = xs[o + 4u];
                            }
                            for (uint k = 0u; k < 4u; ++k) {
                                uint c = (w >> (8u * k)) & 255u;
                                %DEC%
                            }
                        }
                        float4 s4 = float4(((device const half4*)scales)[(r * NG + g) * OUT4 + q]);
                        for (uint b = 0u; b < BT; ++b) {
                            acc[0u * BT + b] += s4.x * gacc[0u * BT + b];
                            acc[1u * BT + b] += s4.y * gacc[1u * BT + b];
                            acc[2u * BT + b] += s4.z * gacc[2u * BT + b];
                            acc[3u * BT + b] += s4.w * gacc[3u * BT + b];
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (qok) {
            constexpr float NORM = PREROT ? 1.0f : 0.08838834764831845f;
            for (uint k = 0u; k < 4u; ++k) {
                for (uint b = 0u; b < BT; ++b) {
                    if (b0 + b < B) {
                        atomic_fetch_add_explicit(&out[(b0 + b) * OUT + 4u * q + k], acc[k * BT + b] * NORM,
                                                  memory_order_relaxed);
                    }
                }
            }
        }
    """.replace("%LOAD%", load).replace("%DEC%", dec).replace("%TGLUT%", "" if lut != 2 else """
        threadgroup float4 LLUT4[243];
        threadgroup float LLUT1[243];
        for (uint i = tid; i < 243u; i += TGS) {
            LLUT4[i] = BONSAI_LUT4[i];
            LLUT1[i] = BONSAI_LUT1[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);""")
    _CM_KERNELS[key] = mx.fast.metal_kernel(
        name=f"bonsai_cm_ternary_g128_p{int(prerot)}_l{int(lut)}",
        input_names=["x", "words", "scales"],
        output_names=["out"],
        source=source,
        header=_trit_lut_header() if lut else "",
        atomic_outputs=True,
    )
    return _CM_KERNELS[key]


def cm_ternary_g128_matmul(
    x: Any,
    words: Any,
    scales_cm: Any,
    *,
    in_features: int | None = None,
    prerot: bool = False,
    ksplit: int = 0,
    tile_groups: int = 8,
    batch_tile: int = 0,
    lut: int = 1,
    mx: Any | None = None,
) -> Any:
    """y = x @ W^T from column-major words (see to_colmajor_layout). x: [B, K] or [K]; fp32 out."""
    if mx is None:
        import mlx.core as mx
    res, n_groups, _, out4 = (int(d) for d in words.shape)
    kp = n_groups * GROUP_SIZE
    k = kp if prerot else int(in_features if in_features is not None else x.shape[-1])
    if not (kp - GROUP_SIZE < k <= kp):
        raise ValueError(f"in_features {k} inconsistent with {n_groups} groups")
    if int(x.shape[-1]) != k:
        x = x.reshape(-1, k)
    if x.dtype not in (mx.float16, mx.float32):
        x = x.astype(mx.float32)
    return _launch_cm(mx, x, words.reshape(-1), scales_cm.reshape(-1), res=res, n_groups=n_groups, out4=out4, k=k,
                      prerot=prerot, ksplit=ksplit, tile_groups=tile_groups, batch_tile=batch_tile, lut=lut)


def _launch_cm(mx, x, words_flat, sc_flat, *, res, n_groups, out4, k, prerot, ksplit=0, tile_groups=8,
               batch_tile=0, lut=1):
    """x: any [..., k] contiguous, indexed flat; words/scales already 1-D. fp32 out (atomic accumulate)."""
    out_f, kp = out4 * 4, n_groups * GROUP_SIZE
    batch = int(x.size) // k
    bt = batch_tile or min(batch, 4)
    tg_g = max(1, min(tile_groups, n_groups, _TG_MEM_FLOATS // (bt * GROUP_SIZE) - 1))
    n_tx = (out4 + 31) // 32
    if not ksplit:  # aim for >= ~64 threadgroups so small-OUT layers still fill the GPU
        ksplit = max(1, min(-(-n_groups // tg_g), 64 // max(1, n_tx * ((batch + bt - 1) // bt))))
    gpt = -(-n_groups // ksplit)
    gpt = -(-gpt // tg_g) * tg_g if gpt > tg_g else gpt
    ksplit = -(-n_groups // gpt)
    return _cm_kernel(mx, prerot, int(lut))(
        inputs=[x, words_flat, sc_flat],
        template=[("K", k), ("KP", kp), ("OUT", out_f), ("B", batch), ("BT", bt), ("RES", res),
                  ("KSL", _CM_KSL), ("TG_G", tg_g), ("GPT", gpt), ("PREROT", bool(prerot))],
        grid=(32 * _CM_KSL * n_tx, ksplit, (batch + bt - 1) // bt),
        threadgroup=(32 * _CM_KSL, 1, 1),
        output_shapes=[tuple(x.shape[:-1]) + (out_f,)],
        output_dtypes=[mx.float32],
        init_value=0,
    )[0]


# ---------------------------------------------------------------------------
# Transient dequant (prefill only): packed -> rotated-domain fp16 W_rot [out, KP]
# in one launch; y = wht128_prerotate(x) @ W_rot^T. The dense tile is freed after
# the call, so resident weights stay packed.
# ---------------------------------------------------------------------------

_DEQUANT_KERNELS: dict[bool, Any] = {}


def _dequant_kernel(mx: Any, cm: bool) -> Any:
    if cm not in _DEQUANT_KERNELS:
        fetch = ("uint code = (words[((r * NG + g) * 26u + j) * (OUT / 4u) + row / 4u] >> (8u * (row & 3u))) & 255u;\n"
                 "                float s = float(scales[(r * NG + g) * OUT + row]);") if cm else (
                 "uint code = uint(words[((r * OUT + row) * NG + g) * 26u + j]);\n"
                 "                float s = float(scales[(r * OUT + row) * NG + g]);")
        source = f"""
            constexpr uint NG = KP / 128u;
            uint idx = thread_position_in_grid.x;
            if (idx >= OUT * NG * 26u) {{
                return;
            }}
            uint j = idx % 26u;
            uint g = (idx / 26u) % NG;
            uint row = idx / (26u * NG);
            float v[5] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
            for (uint r = 0u; r < RES; ++r) {{
                {fetch}
                float4 t4 = BONSAI_LUT4[code];
                v[0] += s * t4.x; v[1] += s * t4.y; v[2] += s * t4.z; v[3] += s * t4.w;
                v[4] += s * BONSAI_LUT1[code];
            }}
            uint base = row * KP + g * 128u + j * 5u;
            for (uint t = 0u; t < 5u && j * 5u + t < 128u; ++t) {{
                out[base + t] = half(v[t]);
            }}
        """
        _DEQUANT_KERNELS[cm] = mx.fast.metal_kernel(
            name=f"bonsai_dequant_rot_cm{int(cm)}",
            input_names=["words", "scales"],
            output_names=["out"],
            source=source,
            header=_trit_lut_header(),
        )
    return _DEQUANT_KERNELS[cm]


def dequant_rotated_metal(words: Any, scales: Any, *, cm: bool, mx: Any | None = None) -> Any:
    """Packed (row-major [R?,out,G,26] or CM [R,G,26,out/4]) -> fp16 W_rot [out, G*128]."""
    if mx is None:
        import mlx.core as mx
    if cm:
        res, n_groups, _, out4 = (int(d) for d in words.shape)
        out_f = out4 * 4
    else:
        res = 2 if words.ndim == 4 else 1
        out_f, n_groups = int(words.shape[-3]), int(words.shape[-2])
    return _launch_dequant(mx, words.reshape(-1), scales.reshape(-1), cm=cm, res=res, out_f=out_f, n_groups=n_groups)


def _launch_dequant(mx, words_flat, sc_flat, *, cm, res, out_f, n_groups):
    kp = n_groups * GROUP_SIZE
    n = out_f * n_groups * PACKED_BYTES_PER_GROUP
    return _dequant_kernel(mx, cm)(
        inputs=[words_flat, sc_flat],
        template=[("OUT", out_f), ("KP", kp), ("RES", res)],
        grid=(n, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(out_f, kp)],
        output_dtypes=[mx.float16],
    )[0]


# ---------------------------------------------------------------------------
# PackedBonsaiLinear + whole-model conversion (MLX). Only packed uint8/uint32
# trits and fp16 scales are module parameters; no dense weight is kept.
# ---------------------------------------------------------------------------

BLOCK_PROJECTIONS = (("self_attn", "q_proj"), ("self_attn", "k_proj"), ("self_attn", "v_proj"),
                     ("self_attn", "o_proj"), ("mlp", "gate_proj"), ("mlp", "up_proj"), ("mlp", "down_proj"))
PREFILL_MIN_ROWS = 64  # >= this many tokens per call: transient dequant + matmul (prefill)
CM_MIN_K = 2048  # CM kernel wins for large K; row-tiled kernel wins on SmolLM's K <= 1536


def _make_packed_linear_class():
    import mlx.core as mx
    import mlx.nn as nn

    class PackedBonsaiLinear(nn.Module):
        """y = x @ W^T with W stored only as Bonsai T128 (1 pass) / CompactRes128 (2 passes) trits."""

        def __init__(self, packed: np.ndarray, scales: np.ndarray, in_features: int, layout: str = "auto",
                     prefill_min_rows: int = PREFILL_MIN_ROWS):
            super().__init__()
            packed = np.asarray(packed, dtype=np.uint8)
            scales = np.asarray(scales, dtype=np.float16)
            self.res = 2 if packed.ndim == 4 else 1
            self.out_features = int(packed.shape[-3])
            self.in_features = int(in_features)
            n_groups = int(packed.shape[-2])
            if not (n_groups * GROUP_SIZE - GROUP_SIZE < in_features <= n_groups * GROUP_SIZE):
                raise ValueError(f"in_features {in_features} inconsistent with {n_groups} groups")
            if layout == "auto":
                layout = "cm" if in_features >= CM_MIN_K and self.out_features % 4 == 0 else "row"
            self.layout = layout
            self.prefill_min_rows = prefill_min_rows
            self.n_groups = n_groups
            if layout == "cm":
                packed, scales = to_colmajor_layout(packed, scales)
            elif layout != "row":
                raise ValueError(f"unknown layout {layout!r}")
            # stored 1-D: per-call reshape nodes cost ~10 us each in dependent decode chains
            self.words, self.scales = mx.array(packed.reshape(-1)), mx.array(scales.reshape(-1))

        @property
        def packed_bytes(self) -> int:
            return int(self.words.nbytes + self.scales.nbytes)

        def __call__(self, x):
            if x.dtype not in (mx.float16, mx.float32):
                x = x.astype(mx.float32)
            n = int(x.size) // self.in_features
            if n >= self.prefill_min_rows:
                w_rot = _launch_dequant(mx, self.words, self.scales, cm=self.layout == "cm", res=self.res,
                                        out_f=self.out_features, n_groups=self.n_groups)
                return (wht128_prerotate(x, self.n_groups, mx=mx).astype(x.dtype) @ w_rot.T.astype(x.dtype))
            if self.layout == "cm":
                y = _launch_cm(mx, x, self.words, self.scales, res=self.res, n_groups=self.n_groups,
                               out4=self.out_features // 4, k=self.in_features, prerot=False)
                return y.astype(x.dtype) if y.dtype != x.dtype else y
            return _launch_fused(mx, x, self.words, self.scales, res=self.res, out_f=self.out_features,
                                 n_groups=self.n_groups, k=self.in_features, prerot=False, rps=0, tile_groups=0,
                                 lut=_DEFAULT_LUT, out_dtype=x.dtype)

    class SharedInputSlice(nn.Module):
        """Output columns [start, stop) of a row-concatenated PackedBonsaiLinear shared by sibling
        projections on the same input (q/k/v, gate/up): one kernel launch instead of 3 / 2."""

        def __init__(self, src, start: int, stop: int, owner: bool):
            super().__init__()
            if owner:
                self.fused = src  # parameters are owned (and counted) exactly once
            object.__setattr__(self, "_src", src)
            self.start, self.stop = start, stop

        @property
        def out_features(self) -> int:
            return self.stop - self.start

        def __call__(self, x):
            cache = self._src.__dict__.setdefault("_shared_cache", {})
            if cache.get("x") is not x:  # identity of the live input array: siblings see the same object
                cache["x"], cache["y"] = x, self._src(x)
            return cache["y"][..., self.start:self.stop]

    return PackedBonsaiLinear, SharedInputSlice


_PACKED_CLASSES: Any | None = None


def __getattr__(name: str) -> Any:  # lazy: keep this module importable without MLX
    global _PACKED_CLASSES
    if name in ("PackedBonsaiLinear", "SharedInputSlice"):
        if _PACKED_CLASSES is None:
            _PACKED_CLASSES = _make_packed_linear_class()
        return _PACKED_CLASSES[0] if name == "PackedBonsaiLinear" else _PACKED_CLASSES[1]
    raise AttributeError(name)


def pack_for_codec(weight: np.ndarray, codec: str) -> tuple[np.ndarray, np.ndarray]:
    if codec == "t128":
        return pack_ternary_g128(weight)
    if codec == "res128":
        return pack_compact_res128(weight)
    raise ValueError(f"unknown codec {codec!r}")


def unpack_for_codec(packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
    return unpack_compact_res128(packed, scales) if np.asarray(packed).ndim == 4 else unpack_ternary_g128(packed, scales)


def load_packed_manifest(manifest_path: str, ckpt_path: str | None = None) -> tuple[dict, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Read an Agent-A style manifest (+ .npz) -> (manifest, {module_name: (packed, scales)})."""
    import hashlib
    import json

    man = json.loads(open(manifest_path).read())
    ckpt = ckpt_path or man["ckpt"]
    if "ckpt_sha256" in man:
        h = hashlib.sha256()
        with open(ckpt, "rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
        if h.hexdigest() != man["ckpt_sha256"]:
            raise ValueError("checkpoint sha256 mismatch")
    data = np.load(ckpt)
    return man, {n: (data[m["packed_key"]], data[m["scales_key"]]) for n, m in man["modules"].items()}


def convert_model_to_packed_bonsai(
    model: Any,
    codec: str = "t128",
    *,
    packed_weights: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    layout: str = "auto",
    prefill_min_rows: int = PREFILL_MIN_ROWS,
    fuse_shared_input: bool = False,
) -> dict:
    """Replace every transformer-block q/k/v/o/gate/up/down nn.Linear with packed Metal modules in place.

    packed_weights: optional {"model.layers.{i}.{parent}.{name}": (packed, scales)} (e.g. a QAT checkpoint);
    otherwise each FP weight is PTQ-packed with `codec`. fuse_shared_input row-concatenates q/k/v and
    gate/up into one PackedBonsaiLinear each (exact: rows are independent). Returns a summary.
    """
    import mlx.core as mx

    cls = __getattr__("PackedBonsaiLinear")
    slice_cls = __getattr__("SharedInputSlice")
    groups = ((("self_attn", "q_proj"), ("self_attn", "k_proj"), ("self_attn", "v_proj")),
              (("self_attn", "o_proj"),), (("mlp", "gate_proj"), ("mlp", "up_proj")), (("mlp", "down_proj"),))
    if not fuse_shared_input:
        groups = tuple((pn,) for pn in BLOCK_PROJECTIONS)
    n_replaced = n_params = packed_b = n_kernels = 0
    for i, layer in enumerate(model.model.layers):
        for grp in groups:
            ps, ss, outs, in_fs = [], [], [], set()
            for parent, nm in grp:
                lin = getattr(getattr(layer, parent), nm)
                name = f"model.layers.{i}.{parent}.{nm}"
                out_f, in_f = (int(d) for d in lin.weight.shape)
                if getattr(lin, "bias", None) is not None:
                    raise ValueError(f"{name}: biased linear not supported")
                if packed_weights is not None:
                    p, s = packed_weights[name]
                else:
                    p, s = pack_for_codec(np.asarray(lin.weight.astype(mx.float32)), codec)
                if int(np.asarray(p).shape[-3]) != out_f:
                    raise ValueError(f"{name}: packed out {np.asarray(p).shape[-3]} != {out_f}")
                ps.append(np.asarray(p))
                ss.append(np.asarray(s))
                outs.append(out_f)
                in_fs.add(in_f)
                n_params += out_f * in_f
            assert len(in_fs) == 1, (i, grp, in_fs)
            in_f = in_fs.pop()
            new = cls(np.concatenate(ps, axis=-3), np.concatenate(ss, axis=-2), in_f, layout=layout,
                      prefill_min_rows=prefill_min_rows)
            n_kernels += 1
            packed_b += new.packed_bytes
            if len(grp) == 1:
                setattr(getattr(layer, grp[0][0]), grp[0][1], new)
            else:
                off = 0
                for j, ((parent, nm), o) in enumerate(zip(grp, outs)):
                    setattr(getattr(layer, parent), nm, slice_cls(new, off, off + o, owner=j == 0))
                    off += o
            n_replaced += len(grp)
    mx.eval(model.parameters())
    return {"codec": codec, "n_replaced": n_replaced, "n_packed_kernel_modules": n_kernels, "n_params": n_params,
            "packed_bytes": packed_b, "effective_bpw": packed_b * 8 / max(1, n_params),
            "fuse_shared_input": fuse_shared_input}
