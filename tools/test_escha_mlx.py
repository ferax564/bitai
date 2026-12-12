#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic tests for the Escha-W2 MLX format and parity scaffold."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path


_TOOLS = Path(__file__).resolve().parent
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

import escha_mlx_format as fmt  # noqa: E402
import escha_mlx_generate as generate  # noqa: E402
import escha_mlx_kernels as kernels  # noqa: E402
import escha_mlx_loader_plan as loader_plan  # noqa: E402
import escha_mlx_reference as ref  # noqa: E402


def tensor_meta(dtype: str, shape: list[int], start: int = 0) -> dict:
    size = math.prod(shape) * fmt.DTYPE_BYTES[dtype]
    return {
        "dtype": dtype,
        "shape": shape,
        "data_offsets": [start, start + size],
        "shard": "synthetic.safetensors",
    }


def synthetic_checkpoint() -> tuple[dict, dict, dict]:
    config = {
        "model_type": "qwen3_5_moe",
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "num_hidden_layers": 1,
            "hidden_size": 128,
            "moe_intermediate_size": 128,
            "num_experts": 2,
            "num_experts_per_tok": 1,
        },
    }
    tensors = {}
    prefix = "language_model.model.layers.0.mlp.experts"
    projections = {
        "gate_up_proj": (128, 256, 2),
        "down_proj": (128, 128, 3),
    }
    cursor = 0
    for projection, (in_features, out_features, k) in projections.items():
        root = f"{prefix}.{projection}"
        fields = {
            "escha_code": (
                "I16",
                [2, in_features // 16, out_features // 16, 16 * k],
            ),
            "escha_config": ("I32", [9]),
            "escha_rin": ("F16", [2, in_features]),
            "escha_rout": ("F16", [2, out_features]),
            "escha_s_in": ("F32", [2, in_features]),
            "escha_s_out": ("F32", [2, out_features]),
        }
        for suffix, (dtype, shape) in fields.items():
            meta = tensor_meta(dtype, shape, cursor)
            tensors[f"{root}.{suffix}"] = meta
            cursor = meta["data_offsets"][1]
    index = {"metadata": {"total_size": cursor}, "weight_map": {}}
    return config, index, tensors


def deterministic_projection_words(
    in_features: int, out_features: int, k: int
) -> list[int]:
    word_count = (in_features // 16) * (out_features // 16) * 16 * k
    return [
        (0xD1B5 * (index + 3) + 0xA5A5) & 0xFFFF
        for index in range(word_count)
    ]


def decode_projection_reference(
    words: list[int], in_features: int, out_features: int, k: int
) -> list[list[float]]:
    in_blocks = in_features // 16
    out_blocks = out_features // 16
    words_per_block = 16 * k
    result = [
        [0.0 for _ in range(out_features)] for _ in range(in_features)
    ]
    for input_block in range(in_blocks):
        for output_block in range(out_blocks):
            block_index = input_block * out_blocks + output_block
            start = block_index * words_per_block
            block = ref.decode_block_reference(
                words[start : start + words_per_block], k
            )
            for local_row in range(16):
                for local_column in range(16):
                    result[input_block * 16 + local_row][
                        output_block * 16 + local_column
                    ] = block[local_row][local_column]
    return result


class TestEschaFormat(unittest.TestCase):
    def test_valid_geometry_is_exact_k_bits(self):
        config, index, tensors = synthetic_checkpoint()
        report = fmt.inspect_escha_format(config, index, tensors)
        self.assertTrue(report["valid"], report["errors"])
        self.assertEqual(report["projection_count"], 2)
        by_name = {row["projection"]: row for row in report["projections"]}
        self.assertEqual(by_name["gate_up_proj"]["effective_code_bits"], 2.0)
        self.assertEqual(by_name["down_proj"]["effective_code_bits"], 3.0)
        self.assertTrue(report["normalize_topk_prob"])
        self.assertTrue(any("force true" in row for row in report["warnings"]))

    def test_missing_companion_is_rejected(self):
        config, index, tensors = synthetic_checkpoint()
        del tensors[
            "language_model.model.layers.0.mlp.experts."
            "down_proj.escha_rout"
        ]
        report = fmt.inspect_escha_format(config, index, tensors)
        self.assertFalse(report["valid"])
        self.assertTrue(any("missing" in row for row in report["errors"]))

    def test_wrong_k_is_rejected(self):
        config, index, tensors = synthetic_checkpoint()
        key = (
            "language_model.model.layers.0.mlp.experts."
            "gate_up_proj.escha_code"
        )
        tensors[key] = tensor_meta("I16", [2, 8, 16, 48])
        report = fmt.inspect_escha_format(config, index, tensors)
        self.assertFalse(report["valid"])
        self.assertTrue(any("expected K=2" in row for row in report["errors"]))

    def test_explicit_nonrenormalized_router_is_rejected(self):
        config, index, tensors = synthetic_checkpoint()
        config["text_config"]["norm_topk_prob"] = False
        report = fmt.inspect_escha_format(config, index, tensors)
        self.assertFalse(report["valid"])
        with self.assertRaises(fmt.EschaFormatError):
            fmt.resolve_normalize_topk(config)

    def test_tensor_row_range_accounts_for_header(self):
        meta = {
            "dtype": "I16",
            "shape": [4, 5, 5],
            "data_offsets": [100, 300],
        }
        # 200-byte tensor / four rows = 50 bytes. Data begins after 8-byte
        # length word and a 1,024-byte JSON header.
        self.assertEqual(
            fmt.tensor_row_byte_range(meta, row=2, header_bytes=1024),
            (1232, 1281),
        )

    def test_config_contract_documents_codebook_slot(self):
        # [L, K, V, cb_id, E, in_f, out_f, in_p, out_p]
        config = [1, 2, 2, 1, 256, 2048, 1024, 2048, 1024]
        self.assertEqual(config[1], 2)
        self.assertEqual(config[3], 1)

    def test_loader_plan_pairs_int8_and_drops_recovery_and_mtp(self):
        config, index, tensors = synthetic_checkpoint()
        cursor = int(index["metadata"]["total_size"])
        int8_name = (
            "model.language_model.layers.0.linear_attn."
            "out_proj.weight_int8"
        )
        tensors[int8_name] = tensor_meta("I8", [128, 128], cursor)
        cursor = tensors[int8_name]["data_offsets"][1]
        scale_name = int8_name.replace(".weight_int8", ".weight_scale")
        tensors[scale_name] = tensor_meta("F16", [128], cursor)
        cursor = tensors[scale_name]["data_offsets"][1]
        tensors["mtp.proj.weight"] = tensor_meta("F16", [128, 128], cursor)
        cursor = tensors["mtp.proj.weight"]["data_offsets"][1]
        index["metadata"]["total_size"] = cursor

        report = loader_plan.build_loader_plan(
            config, index, tensors, memory_gib=1.0
        )
        self.assertTrue(report["valid"], report["errors"])
        self.assertEqual(report["int8_pairs"], 1)
        self.assertEqual(report["categories"]["drop_mtp"]["tensors"], 1)
        self.assertEqual(
            report["categories"]["drop_folded_recovery"]["tensors"],
            6,
        )
        self.assertTrue(report["gates"]["all_int8_pairs_complete"])

        del tensors[scale_name]
        invalid = loader_plan.build_loader_plan(
            config, index, tensors, memory_gib=1.0
        )
        self.assertFalse(invalid["valid"])
        self.assertFalse(invalid["gates"]["all_int8_pairs_complete"])


class TestHadamardReference(unittest.TestCase):
    def test_known_h4(self):
        actual = ref.hadamard_reference([1, 2, 3, 4], block_size=4)
        self.assertEqual(actual, [5.0, -1.0, -2.0, 0.0])

    def test_normalized_transform_is_involution(self):
        values = [float((index * 7) % 19 - 9) for index in range(256)]
        once = ref.hadamard_reference(values)
        twice = ref.hadamard_reference(once)
        for expected, actual in zip(values, twice):
            self.assertAlmostEqual(expected, actual, places=10)

    def test_invalid_width_is_rejected(self):
        with self.assertRaises(ValueError):
            ref.hadamard_reference([1.0, 2.0, 3.0], block_size=4)


class TestPackedCodeReference(unittest.TestCase):
    def test_cba_state_decoder_matches_embedded_ptx_vectors(self):
        self.assertEqual(len(ref.CB_A_F16), 8)
        self.assertEqual(
            tuple(ref.decode_cba_state_reference(state) for state in range(8)),
            ref.CB_A_F16,
        )

    def test_cba_uses_the_full_sliding_state_not_a_scalar_code(self):
        self.assertNotEqual(
            ref.decode_cba_state_reference(0),
            ref.decode_cba_state_reference(1 << 15),
        )

    def test_k2_zero_and_one_filled_blocks(self):
        zeros = ref.decode_code_indices_block([0] * 32, 2)
        self.assertTrue(all(value == 0 for row in zeros for value in row))
        ones = ref.decode_code_indices_block([0xFFFF] * 32, 2)
        self.assertTrue(all(value == 3 for row in ones for value in row))

    def test_k3_zero_and_one_filled_blocks(self):
        zeros = ref.decode_code_indices_block([0] * 48, 3)
        self.assertTrue(all(value == 0 for row in zeros for value in row))
        ones = ref.decode_code_indices_block([0xFFFF] * 48, 3)
        self.assertTrue(all(value == 7 for row in ones for value in row))

    def test_lane_scatter_covers_every_matrix_element(self):
        # K2 words encode their word id modulo four. Each word contributes
        # exactly eight matrix elements after the CUDA lane permutation.
        words = [sum((word % 4) << (2 * slot) for slot in range(8)) for word in range(32)]
        decoded = ref.decode_code_indices_block(words, 2)
        counts = [sum(value == code for row in decoded for value in row) for code in range(4)]
        self.assertEqual(counts, [64, 64, 64, 64])

    def test_bit_position_map_is_a_bijection_and_reconstructs_codes(self):
        for k in (2, 3):
            words = [
                (0x9E37 * (index + 1) + 0xB529) & 0xFFFF
                for index in range(16 * k)
            ]
            positions = ref.decode_bit_positions_block(k)
            flattened = [
                bit_position
                for row in positions
                for value in row
                for bit_position in value
            ]
            self.assertEqual(sorted(flattened), list(range(256 * k)))

            reconstructed = []
            for row in positions:
                reconstructed_row = []
                for value in row:
                    code = sum(
                        (
                            (words[bit_position // 16] >> (bit_position % 16))
                            & 1
                        )
                        << bit
                        for bit, bit_position in enumerate(value)
                    )
                    reconstructed_row.append(code)
                reconstructed.append(reconstructed_row)
            self.assertEqual(
                reconstructed,
                ref.decode_code_indices_block(words, k),
            )

class TestRoutingReference(unittest.TestCase):
    def test_selected_probabilities_are_renormalized(self):
        indices, scores = ref.topk_router_reference([0.0, 0.0, 0.0], 2)
        self.assertEqual(indices, [0, 1])
        self.assertAlmostEqual(sum(scores), 1.0)
        _, unnormalized = ref.topk_router_reference(
            [0.0, 0.0, 0.0], 2, normalize_topk=False
        )
        self.assertAlmostEqual(sum(unnormalized), 2.0 / 3.0)


class TestMlxReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import mlx.core as mx
        except ImportError:
            raise unittest.SkipTest("MLX is not installed")
        # The custom kernels require a real Metal device. Headless Codex/CI
        # sessions may import the MLX wheel while exposing no usable GPU.
        try:
            mx.set_default_device(mx.gpu)
            probe = mx.array([0.0], dtype=mx.float32)
            mx.eval(probe)
        except RuntimeError as exc:
            if "No Metal device available" in str(exc):
                raise unittest.SkipTest("MLX Metal device is unavailable")
            raise
        cls.mx = mx

    def test_mlx_transform_matches_scalar_oracle(self):
        mx = self.mx
        values = [float(index - 64) for index in range(128)]
        x = mx.array([values], dtype=mx.float32)
        actual = ref.t128_mlx(x, mx=mx)
        mx.eval(actual)
        expected = ref.hadamard_reference(values)
        for left, right in zip(actual.tolist()[0], expected):
            self.assertAlmostEqual(left, right, delta=5e-5)

    def test_metal_t128_fused_pre_and_post_scale_match_reference(self):
        mx = self.mx
        width = 256
        x = mx.array(
            [((index * 11) % 31 - 15) / 16.0 for index in range(width)],
            dtype=mx.float32,
        )
        scale = mx.array(
            [0.75 + (index % 9) / 32.0 for index in range(width)],
            dtype=mx.float16,
        )
        expected_pre = ref.t128_mlx(x, pre_scale=scale, mx=mx)
        actual_pre = kernels.t128_scale_metal(
            x, scale, scale_before=True, mx=mx
        )
        expected_post = ref.t128_mlx(x, post_scale=scale, mx=mx)
        actual_post = kernels.t128_scale_metal(
            x, scale, scale_before=False, mx=mx
        )
        mx.eval(expected_pre, actual_pre, expected_post, actual_post)
        pre_error = mx.max(mx.abs(expected_pre - actual_pre))
        post_error = mx.max(mx.abs(expected_post - actual_post))
        mx.eval(pre_error, post_error)
        self.assertLess(float(pre_error.item()), 2e-5)
        self.assertLess(float(post_error.item()), 2e-5)

    def test_dense_identity_round_trip(self):
        mx = self.mx
        width = 128
        x = mx.arange(width, dtype=mx.float32).reshape(1, width) / width
        weight = mx.eye(width, dtype=mx.float32)
        ones = mx.ones((width,), dtype=mx.float32)
        actual = ref.dense_escha_linear_mlx(
            x, weight, ones, ones, mx=mx
        )
        mx.eval(actual)
        delta = mx.max(mx.abs(actual - x))
        mx.eval(delta)
        self.assertLess(float(delta.item()), 1e-5)

    def test_mlx_router_renormalizes_selected_mass(self):
        mx = self.mx
        logits = mx.array([[3.0, 2.0, 1.0, 0.0]], dtype=mx.float32)
        _, scores = ref.topk_router_mlx(logits, 2, mx=mx)
        mx.eval(scores)
        self.assertAlmostEqual(sum(scores.tolist()[0]), 1.0, places=6)
        _, unnormalized = ref.topk_router_mlx(
            logits, 2, normalize_topk=False, mx=mx
        )
        mx.eval(unnormalized)
        self.assertLess(sum(unnormalized.tolist()[0]), 1.0)


    def test_metal_block_decode_matches_scalar_oracle(self):
        mx = self.mx
        for k in (2, 3):
            words = [
                (0x9E37 * (index + 1) + 0xB529) & 0xFFFF
                for index in range(16 * k)
            ]
            signed_words = [
                word if word < 0x8000 else word - 0x10000 for word in words
            ]
            packed = mx.array(signed_words, dtype=mx.int16)
            actual = kernels.decode_block_metal(packed, k, mx=mx)
            mx.eval(actual)
            self.assertEqual(
                actual.tolist(),
                ref.decode_block_reference(words, k),
            )

    def test_metal_packed_block_matvec_matches_scalar_oracle(self):
        mx = self.mx
        x_values = [((index * 7) % 17 - 8) / 8.0 for index in range(16)]
        x = mx.array(x_values, dtype=mx.float32)
        for k in (2, 3):
            words = [
                (0xD1B5 * (index + 3) + 0xA5A5) & 0xFFFF
                for index in range(16 * k)
            ]
            signed_words = [
                word if word < 0x8000 else word - 0x10000 for word in words
            ]
            decoded = ref.decode_block_reference(words, k)
            expected = [
                sum(x_values[row] * decoded[row][column] for row in range(16))
                for column in range(16)
            ]
            packed = mx.array(signed_words, dtype=mx.int16)
            actual = kernels.packed_block_matvec_metal(
                x, packed, k, mx=mx
            )
            mx.eval(actual)
            for left, right in zip(actual.tolist(), expected):
                self.assertAlmostEqual(left, right, delta=2e-5)

    def test_metal_complete_projection_matches_scalar_oracle(self):
        mx = self.mx
        in_features = 32
        out_features = 48
        x_values = [((index * 7) % 17 - 8) / 8.0 for index in range(in_features)]
        x = mx.array(x_values, dtype=mx.float32)
        for k in (2, 3):
            words = deterministic_projection_words(
                in_features, out_features, k
            )
            decoded = decode_projection_reference(
                words, in_features, out_features, k
            )
            expected = [
                sum(
                    x_values[row] * decoded[row][column]
                    for row in range(in_features)
                )
                for column in range(out_features)
            ]
            signed_words = [
                word if word < 0x8000 else word - 0x10000 for word in words
            ]
            packed = mx.array(signed_words, dtype=mx.int16)
            actual = kernels.packed_projection_matvec_metal(
                x,
                packed,
                k,
                in_features=in_features,
                out_features=out_features,
                mx=mx,
            )
            mx.eval(actual)
            for left, right in zip(actual.tolist(), expected):
                self.assertAlmostEqual(left, right, delta=4e-5)

            with self.assertRaisesRegex(ValueError, "trellis"):
                kernels.packed_row_major_projection_matvec_metal(
                    x,
                    packed,
                    k,
                    in_features=in_features,
                    out_features=out_features,
                    mx=mx,
                )

    def test_metal_escha_linear_composition_matches_dense_reference(self):
        mx = self.mx
        width = 128
        x = mx.array(
            [((index * 11) % 29 - 14) / 16.0 for index in range(width)],
            dtype=mx.float32,
        )
        rin = mx.array(
            [0.75 + (index % 7) / 32.0 for index in range(width)],
            dtype=mx.float16,
        )
        rout = mx.array(
            [0.875 + (index % 5) / 32.0 for index in range(width)],
            dtype=mx.float16,
        )
        for k in (2, 3):
            words = deterministic_projection_words(width, width, k)
            signed_words = [
                word if word < 0x8000 else word - 0x10000 for word in words
            ]
            packed = mx.array(signed_words, dtype=mx.int16)
            decoded = mx.array(
                decode_projection_reference(words, width, width, k),
                dtype=mx.float32,
            )
            expected = ref.dense_escha_linear_mlx(
                x, decoded, rin, rout, mx=mx
            )
            actual = kernels.escha_linear_vector_metal(
                x, packed, rin, rout, k, mx=mx
            )
            mx.eval(expected, actual)
            maximum_error = mx.max(mx.abs(actual - expected))
            mx.eval(maximum_error)
            self.assertLess(float(maximum_error.item()), 2e-4)

    def test_metal_batched_expert_bank_matches_individual_experts(self):
        mx = self.mx
        experts = 3
        width = 128
        gate_up_width = 256
        x = mx.array(
            [((index * 13) % 37 - 18) / 16.0 for index in range(width)],
            dtype=mx.float32,
        )
        gate_words_per_expert = (
            (width // 16) * (gate_up_width // 16) * 32
        )
        down_words_per_expert = (width // 16) * (width // 16) * 48
        gate_words = [
            (0x9E37 * (index + 1) + 0xB529) & 0xFFFF
            for index in range(experts * gate_words_per_expert)
        ]
        down_words = [
            (0xD1B5 * (index + 3) + 0xA5A5) & 0xFFFF
            for index in range(experts * down_words_per_expert)
        ]
        signed_gate = [
            word if word < 0x8000 else word - 0x10000
            for word in gate_words
        ]
        signed_down = [
            word if word < 0x8000 else word - 0x10000
            for word in down_words
        ]
        gate_code = mx.array(signed_gate, dtype=mx.int16)
        down_code = mx.array(signed_down, dtype=mx.int16)
        gate_rin = mx.array(
            [
                0.75 + ((expert + index) % 7) / 32.0
                for expert in range(experts)
                for index in range(width)
            ],
            dtype=mx.float16,
        ).reshape(experts, width)
        gate_rout = mx.array(
            [
                0.875 + ((2 * expert + index) % 5) / 32.0
                for expert in range(experts)
                for index in range(gate_up_width)
            ],
            dtype=mx.float16,
        ).reshape(experts, gate_up_width)
        down_rin = mx.array(
            [
                0.8125 + ((expert + 3 * index) % 7) / 32.0
                for expert in range(experts)
                for index in range(width)
            ],
            dtype=mx.float16,
        ).reshape(experts, width)
        down_rout = mx.array(
            [
                0.9375 + ((expert + index) % 3) / 32.0
                for expert in range(experts)
                for index in range(width)
            ],
            dtype=mx.float16,
        ).reshape(experts, width)

        actual = kernels.escha_expert_bank_metal(
            x,
            gate_code,
            gate_rin,
            gate_rout,
            down_code,
            down_rin,
            down_rout,
            mx=mx,
        )
        expected_rows = []
        for expert in range(experts):
            gate_start = expert * gate_words_per_expert
            down_start = expert * down_words_per_expert
            gate = kernels.escha_linear_vector_metal(
                x,
                gate_code[
                    gate_start : gate_start + gate_words_per_expert
                ],
                gate_rin[expert],
                gate_rout[expert],
                2,
                mx=mx,
            )
            hidden = ref.contiguous_swiglu_mlx(gate)
            expected_rows.append(
                kernels.escha_linear_vector_metal(
                    hidden,
                    down_code[
                        down_start : down_start + down_words_per_expert
                    ],
                    down_rin[expert],
                    down_rout[expert],
                    3,
                    mx=mx,
                )
            )
        expected = mx.stack(expected_rows)
        mx.eval(actual, expected)
        maximum_error = mx.max(mx.abs(actual - expected))
        mx.eval(maximum_error)
        self.assertLess(float(maximum_error.item()), 2e-4)

        selected_ids = mx.array([2, 0], dtype=mx.uint32)
        indexed = kernels.escha_indexed_expert_bank_metal(
            x,
            selected_ids,
            gate_code.reshape(experts, gate_words_per_expert),
            gate_rin,
            gate_rout,
            down_code.reshape(experts, down_words_per_expert),
            down_rin,
            down_rout,
            mx=mx,
        )
        selected_expected = mx.stack([expected[2], expected[0]])
        scores = mx.array([0.3, 0.2], dtype=mx.float32)
        weighted = kernels.escha_indexed_expert_bank_metal(
            x,
            selected_ids,
            gate_code.reshape(experts, gate_words_per_expert),
            gate_rin,
            gate_rout,
            down_code.reshape(experts, down_words_per_expert),
            down_rin,
            down_rout,
            router_scores=scores,
            mx=mx,
        )
        weighted_expected = (
            selected_expected * scores.reshape(2, 1)
        ).sum(axis=0)
        mx.eval(indexed, selected_expected, weighted, weighted_expected)
        indexed_error = mx.max(mx.abs(indexed - selected_expected))
        weighted_error = mx.max(mx.abs(weighted - weighted_expected))
        mx.eval(indexed_error, weighted_error)
        self.assertLess(float(indexed_error.item()), 2e-4)
        self.assertLess(float(weighted_error.item()), 2e-4)

        import escha_mlx_runtime as runtime

        lookup = mx.array([2, 0, 1], dtype=mx.uint32)
        switch = runtime.EschaSwitchGLU(
            gate_code.reshape(experts, gate_words_per_expert),
            gate_rin,
            gate_rout,
            down_code.reshape(experts, down_words_per_expert),
            down_rin,
            down_rout,
            expert_lookup=lookup,
        )
        adapted = switch(
            x.reshape(1, 1, width),
            mx.array([[[0, 1]]], dtype=mx.uint32),
        )
        second_x = x * 0.5
        second_expected = kernels.escha_indexed_expert_bank_metal(
            second_x,
            mx.array([0, 1], dtype=mx.uint32),
            gate_code.reshape(experts, gate_words_per_expert),
            gate_rin,
            gate_rout,
            down_code.reshape(experts, down_words_per_expert),
            down_rin,
            down_rout,
            mx=mx,
        )
        batched = switch(
            mx.stack((x, second_x)).reshape(1, 2, width),
            mx.array([[[0, 1], [1, 2]]], dtype=mx.uint32),
        )
        batched_expected = mx.stack(
            (selected_expected, second_expected)
        ).reshape(1, 2, 2, width)
        mx.eval(adapted, batched, batched_expected)
        adapter_error = mx.max(
            mx.abs(adapted.reshape(2, width) - selected_expected)
        )
        batched_error = mx.max(mx.abs(batched - batched_expected))
        mx.eval(adapter_error, batched_error)
        self.assertLess(float(adapter_error.item()), 2e-4)
        self.assertLess(float(batched_error.item()), 2e-4)

    def test_metal_symmetric_int8_linear_and_embedding_match_dequant(self):
        import escha_mlx_int8 as int8_runtime
        import escha_mlx_load as full_loader

        mx = self.mx
        in_features = 256
        out_features = 96
        weight = mx.array(
            [
                ((row * 19 + column * 7) % 255) - 127
                for row in range(out_features)
                for column in range(in_features)
            ],
            dtype=mx.int8,
        ).reshape(out_features, in_features)
        scale = mx.array(
            [0.001 + (row % 11) * 0.00025 for row in range(out_features)],
            dtype=mx.float16,
        )
        x = mx.array(
            [((column * 13) % 41 - 20) / 32.0 for column in range(in_features)],
            dtype=mx.float32,
        )
        dense = (
            weight.astype(mx.float32) * scale[:, None].astype(mx.float32)
        ).astype(mx.float16)
        expected = x @ dense.T
        actual = int8_runtime.symmetric_int8_matvec_metal(
            x, weight, scale
        )
        module = int8_runtime.SymmetricInt8Linear(weight, scale)
        module_output = module(x.reshape(1, 1, in_features))
        x_batch = mx.stack((x, x * 0.5, x * -0.25)).reshape(
            1, 3, in_features
        )
        batched_expected = x_batch @ dense.T
        batched_output = module(x_batch)
        mx.eval(
            expected,
            actual,
            module_output,
            batched_expected,
            batched_output,
        )
        direct_error = mx.max(mx.abs(actual - expected))
        module_error = mx.max(
            mx.abs(module_output.reshape(out_features) - expected)
        )
        batched_error = mx.max(mx.abs(batched_output - batched_expected))
        mx.eval(direct_error, module_error, batched_error)
        self.assertLess(float(direct_error.item()), 2e-4)
        self.assertLess(float(module_error.item()), 2e-4)
        self.assertLess(float(batched_error.item()), 2e-4)

        ids = mx.array([[3, 7, 1]], dtype=mx.uint32)
        embedding = int8_runtime.SymmetricInt8Embedding(weight, scale)
        embedded = embedding(ids)
        embedded_expected = mx.take(dense, ids, axis=0)
        mx.eval(embedded, embedded_expected)
        embedding_error = mx.max(mx.abs(embedded - embedded_expected))
        mx.eval(embedding_error)
        self.assertEqual(embedded.shape, (1, 3, in_features))
        self.assertEqual(float(embedding_error.item()), 0.0)

        class Box:
            pass

        model = Box()
        model.language_model = Box()
        model.language_model.model = Box()
        model.language_model.model.layers = [Box()]
        model.language_model.model.layers[0].linear_attn = Box()
        model.language_model.model.layers[0].linear_attn.out_proj = object()
        replacement = int8_runtime.install_symmetric_int8_pair(
            model,
            "model.language_model.layers.0.linear_attn.out_proj",
            weight,
            scale,
        )
        self.assertIs(
            model.language_model.model.layers[0].linear_attn.out_proj,
            replacement,
        )
        self.assertEqual(
            int8_runtime.mlx_module_path("lm_head"),
            "language_model.lm_head",
        )
        self.assertEqual(
            full_loader.checkpoint_to_mlx_path(
                "model.language_model.layers.3.input_layernorm.weight"
            ),
            "language_model.model.layers.3.input_layernorm.weight",
        )
        self.assertEqual(
            full_loader.packed_bank_field(
                "model.language_model.layers.7.mlp.experts."
                "gate_up_proj.escha_code"
            ),
            (7, "gate_up_code"),
        )


class TestPrefillUtilities(unittest.TestCase):
    def test_prefill_buckets_are_sorted_unique_and_can_be_disabled(self):
        self.assertEqual(
            generate.parse_prefill_buckets("128,32,32,64"),
            (32, 64, 128),
        )
        self.assertEqual(generate.parse_prefill_buckets("exact"), ())

    def test_prompt_chunk_right_pads_to_smallest_bucket(self):
        padded, valid = generate.padded_prompt_chunk(
            [10, 11, 12, 13, 14],
            (8, 16, 32),
            0,
        )
        self.assertEqual(valid, 5)
        self.assertEqual(padded, [10, 11, 12, 13, 14, 0, 0, 0])
        exact, valid = generate.padded_prompt_chunk(
            [10, 11, 12],
            (),
            0,
        )
        self.assertEqual((exact, valid), ([10, 11, 12], 3))


if __name__ == "__main__":
    unittest.main()
