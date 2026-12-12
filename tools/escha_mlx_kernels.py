#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0

"""Correctness-first MLX Metal kernels for Escha-W2 packed expert blocks.

These kernels deliberately operate on one 16x16 code block. They establish
the packed decode and accumulation contract before the same operation is tiled
across a complete routed projection.
"""

from __future__ import annotations

from typing import Any

from escha_mlx_reference import (
    contiguous_swiglu_mlx,
    decode_lane_slots_block,
)


_DECODE_KERNEL: Any | None = None
_MATVEC_KERNEL: Any | None = None
_PROJECTION_KERNEL: Any | None = None
_T128_SCALE_KERNEL: Any | None = None
_BATCHED_PROJECTION_KERNEL: Any | None = None
_INDEXED_BATCHED_PROJECTION_KERNEL: Any | None = None


def _validate_k(k: int) -> None:
    if k not in (2, 3):
        raise ValueError(f"only K=2 and K=3 are supported, found K={k}")


def _trellis_decode_source() -> str:
    """Metal translation of shipped `reconstruct_kernel<cbA, K>` PTX.

    The snippet expects `block_word_base`, `lane`, and `slot` in scope.
    """

    return """
        uint state;
        if (K == 2) {
            uint low_word = (lane & 1u) != 0u ? lane - 1u : lane + 1u;
            uint high_word = (lane & 1u) != 0u
                ? lane
                : ((lane + 30u) & 31u);
            uint stream =
                uint(ushort(packed[block_word_base + low_word]))
                | (uint(ushort(packed[block_word_base + high_word])) << 16);
            state = (stream >> (2u * slot)) & 65535u;
        } else {
            uint bit_position = lane * 24u;
            uint adjusted = bit_position + 791u;
            uint aligned = adjusted & 2016u;
            uint first_shift = aligned - bit_position - 760u;
            uint upper_u32 = lane == 0u
                ? 23u
                : ((bit_position + 755u) >> 5) - 24u;
            uint lower_u32 = ((((adjusted >> 3) & 252u) - 96u) >> 2);
            uint lower_word = block_word_base + 2u * lower_u32;
            uint upper_word = block_word_base + 2u * upper_u32;
            uint lower =
                uint(ushort(packed[lower_word]))
                | (uint(ushort(packed[lower_word + 1u])) << 16);
            uint upper =
                uint(ushort(packed[upper_word]))
                | (uint(ushort(packed[upper_word + 1u])) << 16);
            ulong stream = ulong(lower) | (ulong(upper) << 32);
            state = uint(
                (stream >> (first_shift + 3u * slot)) & 65535ul
            );
        }
        uint product = state * 0xcbac1fedu;
        uint decoded_bits = 0x3b603b60u ^ (product & 0x8fff8fffu);
        half low = as_type<half>(ushort(decoded_bits));
        half high = as_type<half>(ushort(decoded_bits >> 16));
        float value = float(half(low + high));
    """


def _flat_lane_slots() -> list[int]:
    return [
        (lane << 3) | slot
        for row in decode_lane_slots_block()
        for lane, slot in row
    ]


def _packed_and_descriptors(
    packed: Any, k: int, mx: Any
) -> tuple[Any, Any]:
    _validate_k(k)
    expected_words = 16 * k
    if int(packed.size) != expected_words:
        raise ValueError(
            f"K={k} block requires {expected_words} int16 words, "
            f"found {int(packed.size)}"
        )
    packed_i16 = packed.reshape(expected_words).astype(mx.int16)
    descriptors = mx.array(_flat_lane_slots(), dtype=mx.uint32)
    return packed_i16, descriptors


def _decode_kernel(mx: Any) -> Any:
    global _DECODE_KERNEL
    if _DECODE_KERNEL is None:
        source = f"""
            uint elem = thread_position_in_grid.x;
            uint descriptor = descriptors[elem];
            uint lane = descriptor >> 3;
            uint slot = descriptor & 7u;
            uint block_word_base = 0u;
            {_trellis_decode_source()}
            out[elem] = value;
        """
        _DECODE_KERNEL = mx.fast.metal_kernel(
            name="escha_cba_decode_block",
            input_names=["packed", "descriptors"],
            output_names=["out"],
            source=source,
        )
    return _DECODE_KERNEL


def _matvec_kernel(mx: Any) -> Any:
    global _MATVEC_KERNEL
    if _MATVEC_KERNEL is None:
        source = f"""
            uint column = thread_position_in_grid.x;
            uint block_word_base = 0u;
            float accumulator = 0.0f;
            for (uint row = 0u; row < 16u; ++row) {{
                uint elem = row * 16u + column;
                uint descriptor = descriptors[elem];
                uint lane = descriptor >> 3;
                uint slot = descriptor & 7u;
                {_trellis_decode_source()}
                accumulator += float(x[row]) * value;
            }}
            out[column] = accumulator;
        """
        _MATVEC_KERNEL = mx.fast.metal_kernel(
            name="escha_cba_block_matvec",
            input_names=["x", "packed", "descriptors"],
            output_names=["out"],
            source=source,
        )
    return _MATVEC_KERNEL


def _projection_kernel(mx: Any) -> Any:
    global _PROJECTION_KERNEL
    if _PROJECTION_KERNEL is None:
        source = f"""
            uint column = thread_position_in_grid.x;
            uint output_block = column >> 4;
            uint local_column = column & 15u;
            float accumulator = 0.0f;
            for (uint input_block = 0u; input_block < IN_BLOCKS; ++input_block) {{
                uint block_word_base =
                    (input_block * OUT_BLOCKS + output_block) * (16u * K);
                for (uint local_row = 0u; local_row < 16u; ++local_row) {{
                    uint elem = local_row * 16u + local_column;
                    uint descriptor = descriptors[elem];
                    uint lane = descriptor >> 3;
                    uint slot = descriptor & 7u;
                    {_trellis_decode_source()}
                    uint input_index = input_block * 16u + local_row;
                    accumulator += float(x[input_index]) * value;
                }}
            }}
            out[column] = accumulator;
        """
        _PROJECTION_KERNEL = mx.fast.metal_kernel(
            name="escha_cba_projection_matvec",
            input_names=["x", "packed", "descriptors"],
            output_names=["out"],
            source=source,
        )
    return _PROJECTION_KERNEL


def _t128_scale_kernel(mx: Any) -> Any:
    global _T128_SCALE_KERNEL
    if _T128_SCALE_KERNEL is None:
        source = """
            uint elem = thread_position_in_grid.x;
            uint lane = thread_position_in_threadgroup.x;
            threadgroup float scratch[128];

            float value = float(x[elem]);
            if (SCALE_BEFORE) {
                value *= float(scale[elem]);
            }
            scratch[lane] = value;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint stride = 1u; stride < 128u; stride <<= 1) {
                float other = scratch[lane ^ stride];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                value = (lane & stride) == 0u
                    ? value + other
                    : other - value;
                scratch[lane] = value;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            value *= 0.08838834764831845f;
            if (!SCALE_BEFORE) {
                value *= float(scale[elem]);
            }
            out[elem] = value;
        """
        _T128_SCALE_KERNEL = mx.fast.metal_kernel(
            name="escha_t128_scale",
            input_names=["x", "scale"],
            output_names=["out"],
            source=source,
        )
    return _T128_SCALE_KERNEL


def _batched_projection_kernel(mx: Any) -> Any:
    global _BATCHED_PROJECTION_KERNEL
    if _BATCHED_PROJECTION_KERNEL is None:
        source = f"""
            uint global_column = thread_position_in_grid.x;
            uint expert = global_column / OUT_FEATURES;
            uint column = global_column - expert * OUT_FEATURES;
            uint output_block = column >> 4;
            uint local_column = column & 15u;
            constexpr uint WORDS_PER_EXPERT =
                IN_BLOCKS * OUT_BLOCKS * 16u * K;
            uint expert_word_base = expert * WORDS_PER_EXPERT;
            uint expert_input_base = expert * IN_FEATURES;
            float accumulator = 0.0f;
            for (uint input_block = 0u; input_block < IN_BLOCKS; ++input_block) {{
                uint block_word_base = expert_word_base
                    + (input_block * OUT_BLOCKS + output_block) * (16u * K);
                for (uint local_row = 0u; local_row < 16u; ++local_row) {{
                    uint elem = local_row * 16u + local_column;
                    uint descriptor = descriptors[elem];
                    uint lane = descriptor >> 3;
                    uint slot = descriptor & 7u;
                    {_trellis_decode_source()}
                    uint input_index =
                        expert_input_base + input_block * 16u + local_row;
                    accumulator += float(x[input_index]) * value;
                }}
            }}
            out[global_column] = accumulator;
        """
        _BATCHED_PROJECTION_KERNEL = mx.fast.metal_kernel(
            name="escha_cba_batched_projection_matvec",
            input_names=["x", "packed", "descriptors"],
            output_names=["out"],
            source=source,
        )
    return _BATCHED_PROJECTION_KERNEL


def _indexed_batched_projection_kernel(mx: Any) -> Any:
    global _INDEXED_BATCHED_PROJECTION_KERNEL
    if _INDEXED_BATCHED_PROJECTION_KERNEL is None:
        source = f"""
            uint global_column = thread_position_in_grid.x;
            uint selected;
            uint column;
            if (PREFILL_LAYOUT) {{
                column = global_column / SELECTED;
                selected = global_column - column * SELECTED;
            }} else {{
                selected = global_column / OUT_FEATURES;
                column = global_column - selected * OUT_FEATURES;
            }}
            uint expert_slot = uint(expert_ids[selected]);
            uint output_block = column >> 4;
            uint local_column = column & 15u;
            constexpr uint WORDS_PER_EXPERT =
                IN_BLOCKS * OUT_BLOCKS * 16u * K;
            uint expert_word_base = expert_slot * WORDS_PER_EXPERT;
            uint selected_input_base = selected * IN_FEATURES;
            float accumulator = 0.0f;
            for (uint input_block = 0u; input_block < IN_BLOCKS; ++input_block) {{
                uint block_word_base = expert_word_base
                    + (input_block * OUT_BLOCKS + output_block) * (16u * K);
                for (uint local_row = 0u; local_row < 16u; ++local_row) {{
                    uint elem = local_row * 16u + local_column;
                    uint descriptor = descriptors[elem];
                    uint lane = descriptor >> 3;
                    uint slot = descriptor & 7u;
                    {_trellis_decode_source()}
                    uint input_index =
                        selected_input_base + input_block * 16u + local_row;
                    accumulator += float(x[input_index]) * value;
                }}
            }}
            out[selected * OUT_FEATURES + column] = accumulator;
        """
        _INDEXED_BATCHED_PROJECTION_KERNEL = mx.fast.metal_kernel(
            name="escha_cba_indexed_batched_projection_matvec",
            input_names=[
                "x",
                "packed",
                "descriptors",
                "expert_ids",
            ],
            output_names=["out"],
            source=source,
        )
    return _INDEXED_BATCHED_PROJECTION_KERNEL


def decode_block_metal(
    packed: Any,
    k: int,
    *,
    mx: Any | None = None,
    verbose: bool = False,
) -> Any:
    """Decode one packed Escha block to an MLX float16 [16, 16] array."""

    if mx is None:
        import mlx.core as mx

    packed_i16, descriptors = _packed_and_descriptors(packed, k, mx)
    return _decode_kernel(mx)(
        inputs=[packed_i16, descriptors],
        template=[("K", k)],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(16, 16)],
        output_dtypes=[mx.float16],
        verbose=verbose,
    )[0]


def packed_block_matvec_metal(
    x: Any,
    packed: Any,
    k: int,
    *,
    mx: Any | None = None,
    verbose: bool = False,
) -> Any:
    """Compute x[16] @ decode(packed)[16,16] without a dense weight tile."""

    if mx is None:
        import mlx.core as mx

    if int(x.size) != 16:
        raise ValueError(f"block matvec requires 16 input values, found {int(x.size)}")
    x_f32 = x.reshape(16).astype(mx.float32)
    packed_i16, descriptors = _packed_and_descriptors(packed, k, mx)
    return _matvec_kernel(mx)(
        inputs=[x_f32, packed_i16, descriptors],
        template=[("K", k)],
        grid=(16, 1, 1),
        threadgroup=(16, 1, 1),
        output_shapes=[(16,)],
        output_dtypes=[mx.float32],
        verbose=verbose,
    )[0]


def packed_projection_matvec_metal(
    x: Any,
    packed: Any,
    k: int,
    *,
    in_features: int,
    out_features: int,
    mx: Any | None = None,
    verbose: bool = False,
) -> Any:
    """Compute one complete packed expert projection without dense weights."""

    if mx is None:
        import mlx.core as mx

    _validate_k(k)
    if in_features <= 0 or in_features % 16:
        raise ValueError(
            f"in_features must be a positive multiple of 16, found {in_features}"
        )
    if out_features <= 0 or out_features % 16:
        raise ValueError(
            f"out_features must be a positive multiple of 16, found {out_features}"
        )
    if int(x.size) != in_features:
        raise ValueError(
            f"projection requires {in_features} input values, found {int(x.size)}"
        )

    in_blocks = in_features // 16
    out_blocks = out_features // 16
    expected_words = in_blocks * out_blocks * 16 * k
    if int(packed.size) != expected_words:
        raise ValueError(
            f"K={k} [{in_features}, {out_features}] projection requires "
            f"{expected_words} int16 words, found {int(packed.size)}"
        )

    x_f32 = x.reshape(in_features).astype(mx.float32)
    packed_i16 = packed.reshape(expected_words).astype(mx.int16)
    descriptors = mx.array(_flat_lane_slots(), dtype=mx.uint32)
    return _projection_kernel(mx)(
        inputs=[x_f32, packed_i16, descriptors],
        template=[
            ("K", k),
            ("IN_BLOCKS", in_blocks),
            ("OUT_BLOCKS", out_blocks),
        ],
        grid=(out_features, 1, 1),
        threadgroup=(min(256, out_features), 1, 1),
        output_shapes=[(out_features,)],
        output_dtypes=[mx.float32],
        verbose=verbose,
    )[0]


def packed_row_major_projection_matvec_metal(
    x: Any,
    packed: Any,
    k: int,
    *,
    in_features: int,
    out_features: int,
    mx: Any | None = None,
    verbose: bool = False,
) -> Any:
    """Reject a legacy optimization that breaks cbA trellis state windows."""

    raise ValueError(
        "row-major field repacking is invalid for Escha cbA trellis weights"
    )


def packed_batched_projection_matvec_metal(
    x: Any,
    packed: Any,
    k: int,
    *,
    experts: int,
    in_features: int,
    out_features: int,
    mx: Any | None = None,
    verbose: bool = False,
) -> Any:
    """Apply the same projection for a contiguous bank of selected experts."""

    if mx is None:
        import mlx.core as mx

    _validate_k(k)
    if experts <= 0:
        raise ValueError(f"experts must be positive, found {experts}")
    if in_features <= 0 or in_features % 16:
        raise ValueError(
            f"in_features must be a positive multiple of 16, found {in_features}"
        )
    if out_features <= 0 or out_features % 16:
        raise ValueError(
            f"out_features must be a positive multiple of 16, found {out_features}"
        )
    if int(x.size) != experts * in_features:
        raise ValueError(
            f"batched projection requires {experts * in_features} input values, "
            f"found {int(x.size)}"
        )

    in_blocks = in_features // 16
    out_blocks = out_features // 16
    words_per_expert = in_blocks * out_blocks * 16 * k
    expected_words = experts * words_per_expert
    if int(packed.size) != expected_words:
        raise ValueError(
            f"K={k} bank requires {expected_words} int16 words, "
            f"found {int(packed.size)}"
        )

    x_f32 = x.reshape(experts * in_features).astype(mx.float32)
    packed_i16 = packed.reshape(expected_words).astype(mx.int16)
    descriptors = mx.array(_flat_lane_slots(), dtype=mx.uint32)
    output_size = experts * out_features
    return _batched_projection_kernel(mx)(
        inputs=[x_f32, packed_i16, descriptors],
        template=[
            ("K", k),
            ("IN_BLOCKS", in_blocks),
            ("OUT_BLOCKS", out_blocks),
            ("IN_FEATURES", in_features),
            ("OUT_FEATURES", out_features),
        ],
        grid=(output_size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(experts, out_features)],
        output_dtypes=[mx.float32],
        verbose=verbose,
    )[0]


def packed_indexed_projection_matvec_metal(
    x: Any,
    packed: Any,
    expert_ids: Any,
    k: int,
    *,
    slots: int,
    in_features: int,
    out_features: int,
    prefill_layout: bool = False,
    mx: Any | None = None,
    verbose: bool = False,
) -> Any:
    """Apply selected expert slots directly from a resident packed bank."""

    if mx is None:
        import mlx.core as mx

    _validate_k(k)
    selected = int(expert_ids.size)
    if slots <= 0 or selected <= 0:
        raise ValueError("resident slots and selected experts must be positive")
    if in_features <= 0 or in_features % 16:
        raise ValueError(
            f"in_features must be a positive multiple of 16, found {in_features}"
        )
    if out_features <= 0 or out_features % 16:
        raise ValueError(
            f"out_features must be a positive multiple of 16, found {out_features}"
        )
    if int(x.size) != selected * in_features:
        raise ValueError(
            f"indexed projection requires {selected * in_features} input values, "
            f"found {int(x.size)}"
        )
    in_blocks = in_features // 16
    out_blocks = out_features // 16
    words_per_expert = in_blocks * out_blocks * 16 * k
    expected_words = slots * words_per_expert
    if int(packed.size) != expected_words:
        raise ValueError(
            f"K={k} bank requires {expected_words} int16 words, "
            f"found {int(packed.size)}"
        )

    x_f32 = x.reshape(selected * in_features).astype(mx.float32)
    packed_i16 = packed.reshape(expected_words).astype(mx.int16)
    descriptors = mx.array(_flat_lane_slots(), dtype=mx.uint32)
    ids = expert_ids.reshape(selected).astype(mx.uint32)
    output_size = selected * out_features
    return _indexed_batched_projection_kernel(mx)(
        inputs=[
            x_f32,
            packed_i16,
            descriptors,
            ids,
        ],
        template=[
            ("K", k),
            ("IN_BLOCKS", in_blocks),
            ("OUT_BLOCKS", out_blocks),
            ("IN_FEATURES", in_features),
            ("OUT_FEATURES", out_features),
            ("SELECTED", selected),
            ("PREFILL_LAYOUT", prefill_layout),
        ],
        grid=(output_size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(selected, out_features)],
        output_dtypes=[mx.float32],
        verbose=verbose,
    )[0]


def t128_scale_metal(
    x: Any,
    scale: Any,
    *,
    scale_before: bool,
    mx: Any | None = None,
    verbose: bool = False,
) -> Any:
    """Apply blockwise normalized T128 with one fused pre/post scale."""

    if mx is None:
        import mlx.core as mx

    width = int(x.size)
    if width <= 0 or width % 128:
        raise ValueError(
            f"T128 input must be a positive multiple of 128, found {width}"
        )
    if int(scale.size) != width:
        raise ValueError(
            f"T128 scale requires {width} values, found {int(scale.size)}"
        )
    return _t128_scale_kernel(mx)(
        inputs=[x.reshape(width), scale.reshape(width)],
        template=[("SCALE_BEFORE", scale_before)],
        grid=(width, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(width,)],
        output_dtypes=[mx.float32],
        verbose=verbose,
    )[0]


def escha_linear_vector_metal(
    x: Any,
    packed: Any,
    rin: Any,
    rout: Any,
    k: int,
    *,
    block_size: int = 128,
    layout: str = "escha",
    mx: Any | None = None,
    verbose: bool = False,
) -> Any:
    """Apply one Escha projection to a vector from packed code and scales."""

    if mx is None:
        import mlx.core as mx

    in_features = int(rin.size)
    out_features = int(rout.size)
    if block_size != 128:
        raise ValueError(f"Metal Escha linear requires T128, found T{block_size}")
    if int(x.size) != in_features:
        raise ValueError(
            f"rin has {in_features} values but input has {int(x.size)}"
        )
    if in_features % block_size or out_features % block_size:
        raise ValueError(
            f"projection widths must be divisible by T{block_size}, found "
            f"[{in_features}, {out_features}]"
        )

    transformed = t128_scale_metal(
        x.reshape(in_features),
        rin.reshape(in_features),
        scale_before=True,
        mx=mx,
        verbose=verbose,
    )
    if layout != "escha":
        raise ValueError(f"only native Escha layout is valid, found {layout!r}")
    projected = packed_projection_matvec_metal(
        transformed,
        packed,
        k,
        in_features=in_features,
        out_features=out_features,
        mx=mx,
        verbose=verbose,
    )
    return t128_scale_metal(
        projected,
        rout.reshape(out_features),
        scale_before=False,
        mx=mx,
        verbose=verbose,
    )


def escha_batched_linear_metal(
    x: Any,
    packed: Any,
    rin: Any,
    rout: Any,
    k: int,
    *,
    experts: int,
    in_features: int,
    out_features: int,
    mx: Any | None = None,
    verbose: bool = False,
) -> Any:
    """Apply one Escha projection to a contiguous selected-expert bank."""

    if mx is None:
        import mlx.core as mx

    if in_features % 128 or out_features % 128:
        raise ValueError(
            "batched Escha projection widths must be divisible by T128"
        )
    if int(x.size) != experts * in_features:
        raise ValueError("batched Escha input geometry does not match")
    if int(rin.size) != experts * in_features:
        raise ValueError("batched rin geometry does not match")
    if int(rout.size) != experts * out_features:
        raise ValueError("batched rout geometry does not match")

    transformed = t128_scale_metal(
        x.reshape(experts * in_features),
        rin.reshape(experts * in_features),
        scale_before=True,
        mx=mx,
        verbose=verbose,
    )
    projected = packed_batched_projection_matvec_metal(
        transformed,
        packed,
        k,
        experts=experts,
        in_features=in_features,
        out_features=out_features,
        mx=mx,
        verbose=verbose,
    )
    return t128_scale_metal(
        projected.reshape(experts * out_features),
        rout.reshape(experts * out_features),
        scale_before=False,
        mx=mx,
        verbose=verbose,
    ).reshape(experts, out_features)


def escha_expert_bank_metal(
    x: Any,
    gate_up_code: Any,
    gate_up_rin: Any,
    gate_up_rout: Any,
    down_code: Any,
    down_rin: Any,
    down_rout: Any,
    *,
    mx: Any | None = None,
    verbose: bool = False,
) -> Any:
    """Run gate/up, SwiGLU, and down for a contiguous selected-expert bank."""

    if mx is None:
        import mlx.core as mx

    input_features = int(x.size)
    if input_features <= 0 or input_features % 128:
        raise ValueError("expert-bank input must be a positive T128 width")
    if int(gate_up_rin.size) % input_features:
        raise ValueError("gate_up_rin does not contain complete expert rows")
    experts = int(gate_up_rin.size) // input_features
    if experts <= 0:
        raise ValueError("expert bank must not be empty")
    gate_up_features = int(gate_up_rout.size) // experts
    if gate_up_features <= 0 or gate_up_features % 2:
        raise ValueError("gate/up output must split evenly")
    intermediate_features = gate_up_features // 2
    if int(down_rin.size) != experts * intermediate_features:
        raise ValueError("down_rin geometry does not match gate/up width")
    output_features = int(down_rout.size) // experts

    x_bank = mx.broadcast_to(
        x.reshape(1, input_features),
        (experts, input_features),
    )
    gate_up = escha_batched_linear_metal(
        x_bank,
        gate_up_code,
        gate_up_rin,
        gate_up_rout,
        2,
        experts=experts,
        in_features=input_features,
        out_features=gate_up_features,
        mx=mx,
        verbose=verbose,
    )
    hidden = contiguous_swiglu_mlx(gate_up)
    return escha_batched_linear_metal(
        hidden,
        down_code,
        down_rin,
        down_rout,
        3,
        experts=experts,
        in_features=intermediate_features,
        out_features=output_features,
        mx=mx,
        verbose=verbose,
    )


def escha_indexed_expert_bank_metal(
    x: Any,
    expert_ids: Any,
    gate_up_code_bank: Any,
    gate_up_rin_bank: Any,
    gate_up_rout_bank: Any,
    down_code_bank: Any,
    down_rin_bank: Any,
    down_rout_bank: Any,
    *,
    router_scores: Any | None = None,
    mx: Any | None = None,
    verbose: bool = False,
) -> Any:
    """Run selected slots from a resident bank and optionally reduce by scores."""

    if mx is None:
        import mlx.core as mx

    input_features = int(gate_up_rin_bank.shape[-1])
    slots = int(gate_up_rin_bank.shape[0])
    selected = int(expert_ids.size)
    if slots <= 0 or selected <= 0:
        raise ValueError("resident and selected expert banks must not be empty")
    if int(gate_up_rin_bank.size) % slots:
        raise ValueError("gate_up_rin bank has irregular rows")
    if int(x.size) not in (input_features, selected * input_features):
        raise ValueError(
            f"indexed expert input must contain one shared row or {selected} "
            f"selected rows of width {input_features}, found {int(x.size)} values"
        )
    gate_up_features = int(gate_up_rout_bank.shape[-1])
    if gate_up_features <= 0 or gate_up_features % 2:
        raise ValueError("gate/up output must split evenly")
    intermediate_features = gate_up_features // 2
    output_features = int(down_rout_bank.shape[-1])
    if int(down_rin_bank.shape[-1]) != intermediate_features:
        raise ValueError("down_rin width does not match the intermediate width")
    if int(gate_up_rout_bank.shape[0]) != slots:
        raise ValueError("gate_up scale banks have different slot counts")
    if int(down_rin_bank.shape[0]) != slots:
        raise ValueError("down scale bank slot count does not match")
    if int(down_rout_bank.shape[0]) != slots:
        raise ValueError("down scale banks have different slot counts")

    ids = expert_ids.reshape(selected).astype(mx.uint32)
    # Sorting and column-major scheduling pay off once enough token/expert
    # pairs can reuse packed rows. For very short prompts their overhead wins.
    prefill_layout = int(x.size) != input_features and selected >= 64
    selected_gate_rin = mx.take(gate_up_rin_bank, ids, axis=0)
    selected_gate_rout = mx.take(gate_up_rout_bank, ids, axis=0)
    if int(x.size) == input_features:
        x_bank = mx.broadcast_to(
            x.reshape(1, input_features),
            (selected, input_features),
        )
    else:
        x_bank = x.reshape(selected, input_features)
    inverse_order = None
    if prefill_layout:
        order = mx.argsort(ids)
        inverse_order = mx.argsort(order)
        ids = mx.take(ids, order, axis=0)
        x_bank = mx.take(x_bank, order, axis=0)
        selected_gate_rin = mx.take(selected_gate_rin, order, axis=0)
        selected_gate_rout = mx.take(selected_gate_rout, order, axis=0)
    transformed = t128_scale_metal(
        x_bank.reshape(selected * input_features),
        selected_gate_rin.reshape(selected * input_features),
        scale_before=True,
        mx=mx,
        verbose=verbose,
    )
    gate_up = packed_indexed_projection_matvec_metal(
        transformed,
        gate_up_code_bank,
        ids,
        2,
        slots=slots,
        in_features=input_features,
        out_features=gate_up_features,
        prefill_layout=prefill_layout,
        mx=mx,
        verbose=verbose,
    )
    gate_up = t128_scale_metal(
        gate_up.reshape(selected * gate_up_features),
        selected_gate_rout.reshape(selected * gate_up_features),
        scale_before=False,
        mx=mx,
        verbose=verbose,
    ).reshape(selected, gate_up_features)
    hidden = contiguous_swiglu_mlx(gate_up)

    selected_down_rin = mx.take(down_rin_bank, ids, axis=0)
    selected_down_rout = mx.take(down_rout_bank, ids, axis=0)
    transformed_hidden = t128_scale_metal(
        hidden.reshape(selected * intermediate_features),
        selected_down_rin.reshape(selected * intermediate_features),
        scale_before=True,
        mx=mx,
        verbose=verbose,
    )
    output = packed_indexed_projection_matvec_metal(
        transformed_hidden,
        down_code_bank,
        ids,
        3,
        slots=slots,
        in_features=intermediate_features,
        out_features=output_features,
        prefill_layout=prefill_layout,
        mx=mx,
        verbose=verbose,
    )
    output = t128_scale_metal(
        output.reshape(selected * output_features),
        selected_down_rout.reshape(selected * output_features),
        scale_before=False,
        mx=mx,
        verbose=verbose,
    ).reshape(selected, output_features)
    if inverse_order is not None:
        output = mx.take(output, inverse_order, axis=0)
    if router_scores is None:
        return output
    if int(router_scores.size) != selected:
        raise ValueError(
            f"router_scores must contain {selected} values, "
            f"found {int(router_scores.size)}"
        )
    return (
        output
        * router_scores.reshape(selected, 1).astype(mx.float32)
    ).sum(axis=0)
