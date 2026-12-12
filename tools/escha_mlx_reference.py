#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0

"""Numerically clear MLX reference pieces for the Escha-W2 inference port.

This is a parity implementation, not the final fast path. The production path
will replace the decoded dense matmul with a fused K2/K3 Metal kernel while
keeping these transform and routing semantics as its oracle.
"""

from __future__ import annotations

import math
import struct
from typing import Any, Iterable


# Exact fp16 outputs for cbA states 0..7, recovered from the Apache runtime's
# embedded PTX `escham_reconstruct_kernel<1, K>`. These are useful decoder
# test vectors, but they are not a scalar K-bit codebook: cbA is a trellis
# decoder and each value consumes a sliding 16-bit state.
CB_A_F16 = (
    1.84375,
    0.134521484375,
    -0.75927734375,
    0.83984375,
    0.6650390625,
    -0.460693359375,
    -1.66015625,
    -1.1103515625,
)

_CBA_MULTIPLIER = 0xCBAC1FED
_CBA_MASK = 0x8FFF8FFF
_CBA_BASE = 0x3B603B60

_BLOCK_PLACEMENTS = (
    (7, 0, 0),
    (6, 1, 0),
    (5, 8, 0),
    (4, 9, 0),
    (3, 0, 8),
    (2, 1, 8),
    (1, 8, 8),
    (0, 9, 8),
)


def _power_of_two(value: int) -> bool:
    return value > 0 and value & (value - 1) == 0


def hadamard_reference(
    values: Iterable[float], block_size: int = 128
) -> list[float]:
    """Normalized blockwise Sylvester-Hadamard transform of a flat vector."""

    if not _power_of_two(block_size):
        raise ValueError(f"block_size must be a power of two, found {block_size}")
    result = [float(value) for value in values]
    if len(result) % block_size:
        raise ValueError(
            f"length {len(result)} must be divisible by block_size {block_size}"
        )
    for block_start in range(0, len(result), block_size):
        stride = 1
        while stride < block_size:
            group_width = 2 * stride
            for group_start in range(
                block_start, block_start + block_size, group_width
            ):
                for offset in range(stride):
                    left_index = group_start + offset
                    right_index = left_index + stride
                    left = result[left_index]
                    right = result[right_index]
                    result[left_index] = left + right
                    result[right_index] = left - right
            stride *= 2
    scale = block_size**-0.5
    return [value * scale for value in result]


def _u32_le(payload: bytes, offset: int) -> int:
    return int.from_bytes(payload[offset : offset + 4], "little")


def _round_f16(value: float) -> float:
    return struct.unpack("<e", struct.pack("<e", value))[0]


def decode_cba_state_reference(state: int) -> float:
    """Decode one 16-bit cbA trellis state exactly like the shipped PTX."""

    product = (int(state) & 0xFFFF) * _CBA_MULTIPLIER & 0xFFFFFFFF
    bits = _CBA_BASE ^ (product & _CBA_MASK)
    low = struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]
    high = struct.unpack("<e", struct.pack("<H", bits >> 16))[0]
    return _round_f16(low + high)


def _k3_lane_codes(payload: bytes, lane: int) -> list[int]:
    """Mirror the runtime PTX's unaligned 24-bit extraction for one lane."""

    bit_position = lane * 24
    adjusted = bit_position + 791
    aligned = adjusted & 2016
    relative = aligned - bit_position
    first_shift = relative - 760
    second_shift = relative - 748
    upper_word_index = 23 if lane == 0 else ((bit_position + 755) >> 5) - 24
    upper_offset = 4 * upper_word_index
    lower_offset = ((adjusted >> 3) & 252) - 96
    lower = _u32_le(payload, lower_offset)
    upper = _u32_le(payload, upper_offset)
    combined = lower | (upper << 32)
    first = (combined >> first_shift) & 0xFFFFFFFF
    second = (combined >> second_shift) & 0xFFFFFFFF
    return [
        (first >> shift) & 7 for shift in (0, 3, 6, 9)
    ] + [
        (second >> shift) & 7 for shift in (0, 3, 6, 9)
    ]


def _k2_lane_states(words: list[int], lane: int) -> list[int]:
    """Return the eight sliding 16-bit cbA states used by one CUDA lane."""

    if lane & 1:
        low_word = lane - 1
        high_word = lane
    else:
        low_word = lane + 1
        high_word = (lane - 2) & 31
    stream = words[low_word] | (words[high_word] << 16)
    return [(stream >> (2 * slot)) & 0xFFFF for slot in range(8)]


def _k3_lane_states(payload: bytes, lane: int) -> list[int]:
    """Mirror the runtime PTX's circular 24-bit lane-state extraction."""

    bit_position = lane * 24
    adjusted = bit_position + 791
    aligned = adjusted & 2016
    first_shift = aligned - bit_position - 760
    upper_word_index = (
        23 if lane == 0 else ((bit_position + 755) >> 5) - 24
    )
    lower_word_index = (((adjusted >> 3) & 252) - 96) >> 2
    lower = _u32_le(payload, 4 * lower_word_index)
    upper = _u32_le(payload, 4 * upper_word_index)
    combined = lower | (upper << 32)
    return [
        (combined >> (first_shift + 3 * slot)) & 0xFFFF
        for slot in range(8)
    ]


def packed_lane_states(
    packed_words: Iterable[int], k: int
) -> list[list[int]]:
    """Return the 32x8 sliding cbA states for one packed 16x16 block."""

    words = [int(word) & 0xFFFF for word in packed_words]
    expected_words = 16 * k
    if len(words) != expected_words:
        raise ValueError(
            f"K={k} block requires {expected_words} int16 words, "
            f"found {len(words)}"
        )
    if k == 2:
        return [_k2_lane_states(words, lane) for lane in range(32)]
    if k == 3:
        payload = struct.pack(f"<{len(words)}H", *words)
        return [_k3_lane_states(payload, lane) for lane in range(32)]
    raise ValueError(f"only K=2 and K=3 are supported, found K={k}")


def packed_lane_codes(
    packed_words: Iterable[int], k: int
) -> list[list[int]]:
    """Decode the 32 logical lanes in one 16x16 Escha code block."""

    words = [int(word) & 0xFFFF for word in packed_words]
    expected_words = 16 * k
    if len(words) != expected_words:
        raise ValueError(
            f"K={k} block requires {expected_words} int16 words, "
            f"found {len(words)}"
        )
    if k == 2:
        lanes = []
        for lane in range(32):
            word = words[lane ^ 1]
            lanes.append([(word >> (2 * slot)) & 3 for slot in range(8)])
        return lanes
    if k == 3:
        payload = struct.pack(f"<{len(words)}H", *words)
        return [_k3_lane_codes(payload, lane) for lane in range(32)]
    raise ValueError(f"only K=2 and K=3 are supported, found K={k}")


def _k3_lane_bit_positions(lane: int) -> list[tuple[int, int, int]]:
    """Return the three packed source bits for each K3 code in one lane."""

    bit_position = lane * 24
    adjusted = bit_position + 791
    aligned = adjusted & 2016
    relative = aligned - bit_position
    first_shift = relative - 760
    second_shift = relative - 748
    upper_word_index = 23 if lane == 0 else ((bit_position + 755) >> 5) - 24
    upper_offset = 4 * upper_word_index
    lower_offset = ((adjusted >> 3) & 252) - 96

    positions = []
    for slot in range(8):
        base_shift = (
            first_shift + 3 * slot
            if slot < 4
            else second_shift + 3 * (slot - 4)
        )
        code_positions = []
        for bit in range(3):
            combined_bit = base_shift + bit
            if combined_bit < 32:
                code_positions.append(lower_offset * 8 + combined_bit)
            else:
                code_positions.append(upper_offset * 8 + combined_bit - 32)
        positions.append(tuple(code_positions))
    return positions


def decode_bit_positions_block(k: int) -> list[list[tuple[int, ...]]]:
    """Map each decoded [input, output] value to its K packed source bits.

    Bit positions count from the least-significant bit of the first on-disk
    int16 word. This table is the compact contract consumed by the Metal
    kernels; it also makes the recovered CUDA lane permutation inspectable.
    """

    if k == 2:
        lane_positions = [
            [
                (
                    (lane ^ 1) * 16 + 2 * slot,
                    (lane ^ 1) * 16 + 2 * slot + 1,
                )
                for slot in range(8)
            ]
            for lane in range(32)
        ]
    elif k == 3:
        lane_positions = [_k3_lane_bit_positions(lane) for lane in range(32)]
    else:
        raise ValueError(f"only K=2 and K=3 are supported, found K={k}")

    result: list[list[tuple[int, ...] | None]] = [
        [None for _ in range(16)] for _ in range(16)
    ]
    for lane in range(32):
        if lane & 4:
            continue
        row_base = 2 * (lane & 3)
        column_base = 2 * (lane // 8)
        for partner_offset in (0, 4):
            source = lane_positions[lane + partner_offset]
            column = column_base + partner_offset // 4
            for slot, row_offset, column_offset in _BLOCK_PLACEMENTS:
                result[row_base + row_offset][column + column_offset] = source[slot]

    if any(value is None for row in result for value in row):
        raise AssertionError("incomplete Escha block bit-position map")
    return [
        [tuple(value) for value in row if value is not None]
        for row in result
    ]


def decode_code_indices_block(
    packed_words: Iterable[int], k: int
) -> list[list[int]]:
    """Decode one packed block into the runtime's [16 input, 16 output] order."""

    lanes = packed_lane_codes(packed_words, k)
    result = [[0 for _ in range(16)] for _ in range(16)]
    # The CUDA reconstruction kernel pairs lane L with L+4 and scatters the
    # eight lane values into a transposed 16x16 tile. This is the same logical
    # order the direct Metal matvec must consume.
    for lane in range(32):
        if lane & 4:
            continue
        row_base = 2 * (lane & 3)
        column_base = 2 * (lane // 8)
        for partner_offset in (0, 4):
            source = lanes[lane + partner_offset]
            column = column_base + partner_offset // 4
            for slot, row_offset, column_offset in _BLOCK_PLACEMENTS:
                result[row_base + row_offset][column + column_offset] = source[
                    slot
                ]
    return result


def decode_lane_slots_block() -> list[list[tuple[int, int]]]:
    """Map each decoded matrix value to the CUDA lane and trellis slot."""

    result: list[list[tuple[int, int] | None]] = [
        [None for _ in range(16)] for _ in range(16)
    ]
    for lane in range(32):
        if lane & 4:
            continue
        row_base = 2 * (lane & 3)
        column_base = 2 * (lane // 8)
        for partner_offset in (0, 4):
            source_lane = lane + partner_offset
            column = column_base + partner_offset // 4
            for slot, row_offset, column_offset in _BLOCK_PLACEMENTS:
                result[row_base + row_offset][column + column_offset] = (
                    source_lane,
                    slot,
                )
    if any(value is None for row in result for value in row):
        raise AssertionError("incomplete Escha lane/slot map")
    return [
        [value for value in row if value is not None]
        for row in result
    ]


def decode_block_reference(
    packed_words: Iterable[int],
    k: int,
) -> list[list[float]]:
    """Decode one Escha 16x16 block with the exact cbA trellis contract."""

    states = packed_lane_states(packed_words, k)
    lane_slots = decode_lane_slots_block()
    return [
        [
            decode_cba_state_reference(states[lane][slot])
            for lane, slot in row
        ]
        for row in lane_slots
    ]


def t128_mlx(
    x: Any,
    *,
    pre_scale: Any | None = None,
    post_scale: Any | None = None,
    block_size: int = 128,
    mx: Any | None = None,
) -> Any:
    """Apply the Escha normalized block transform on an MLX array's last axis."""

    if mx is None:
        import mlx.core as mx

    if not _power_of_two(block_size):
        raise ValueError(f"block_size must be a power of two, found {block_size}")
    width = int(x.shape[-1])
    if width % block_size:
        raise ValueError(
            f"last dimension {width} must be divisible by {block_size}"
        )
    if pre_scale is not None:
        x = x * pre_scale

    original_shape = tuple(int(dim) for dim in x.shape)
    leading = original_shape[:-1]
    y = x.reshape(*leading, width // block_size, block_size)
    stride = 1
    while stride < block_size:
        groups = block_size // (2 * stride)
        y = y.reshape(*leading, width // block_size, groups, 2, stride)
        left = y[..., 0, :]
        right = y[..., 1, :]
        y = mx.concatenate((left + right, left - right), axis=-1)
        stride *= 2
    y = y.reshape(*original_shape) * (block_size**-0.5)
    if post_scale is not None:
        y = y * post_scale
    return y


def dense_escha_linear_mlx(
    x: Any,
    decoded_weight: Any,
    rin: Any,
    rout: Any,
    *,
    block_size: int = 128,
    mx: Any | None = None,
) -> Any:
    """Reference Escha linear from an already decoded [in, out] weight.

    Dense decoding is intentionally outside this function. It is suitable for
    tiny parity fixtures only; the production Metal path must consume packed
    code directly and never materialize the full dense matrix.
    """

    if mx is None:
        import mlx.core as mx

    in_features = int(x.shape[-1])
    if tuple(int(v) for v in decoded_weight.shape) != (
        in_features,
        int(rout.shape[-1]),
    ):
        raise ValueError(
            "decoded_weight must have shape [in_features, out_features], found "
            f"{tuple(decoded_weight.shape)}"
        )
    if int(rin.shape[-1]) != in_features:
        raise ValueError("rin width does not match the input")
    transformed = t128_mlx(
        x, pre_scale=rin, block_size=block_size, mx=mx
    )
    projected = transformed @ decoded_weight
    return t128_mlx(
        projected, post_scale=rout, block_size=block_size, mx=mx
    )


def contiguous_swiglu_mlx(gate_up: Any, *, nn: Any | None = None) -> Any:
    """Qwen3.6 expert activation: contiguous gate/up split and plain SiLU."""

    if nn is None:
        import mlx.nn as nn

    width = int(gate_up.shape[-1])
    if width % 2:
        raise ValueError(f"gate_up width must be even, found {width}")
    gate, up = gate_up[..., : width // 2], gate_up[..., width // 2 :]
    return nn.silu(gate) * up


def softmax_reference(logits: Iterable[float]) -> list[float]:
    values = [float(value) for value in logits]
    if not values:
        raise ValueError("logits must not be empty")
    peak = max(values)
    exponentials = [math.exp(value - peak) for value in values]
    denominator = sum(exponentials)
    return [value / denominator for value in exponentials]


def topk_router_reference(
    logits: Iterable[float], k: int, *, normalize_topk: bool = True
) -> tuple[list[int], list[float]]:
    """Escha router oracle: softmax all experts, then renormalize top-k."""

    probabilities = softmax_reference(logits)
    if not 0 < k <= len(probabilities):
        raise ValueError(f"k={k} outside [1, {len(probabilities)}]")
    indices = sorted(
        range(len(probabilities)), key=probabilities.__getitem__, reverse=True
    )[:k]
    scores = [probabilities[index] for index in indices]
    if normalize_topk:
        selected_sum = sum(scores)
        scores = [score / selected_sum for score in scores]
    return indices, scores


def topk_router_mlx(
    logits: Any,
    k: int,
    *,
    normalize_topk: bool = True,
    mx: Any | None = None,
) -> tuple[Any, Any]:
    """MLX router matching Escha's norm_topk_prob=true contract."""

    if mx is None:
        import mlx.core as mx

    expert_count = int(logits.shape[-1])
    if not 0 < k <= expert_count:
        raise ValueError(f"k={k} outside [1, {expert_count}]")
    probabilities = mx.softmax(logits, axis=-1, precise=True)
    indices = mx.argpartition(probabilities, kth=-k, axis=-1)[..., -k:]
    scores = mx.take_along_axis(probabilities, indices, axis=-1)
    if normalize_topk:
        scores = scores / scores.sum(axis=-1, keepdims=True)
    return indices, scores
