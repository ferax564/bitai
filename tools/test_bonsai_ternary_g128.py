#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Bonsai 2.5-style Ternary g128 + T128 Hadamard codec."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

_TOOLS = Path(__file__).resolve().parent
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

import bonsai_ternary_g128 as bonsai  # noqa: E402


class TestBonsaiTernaryG128(unittest.TestCase):
    def test_t128_is_orthonormal_involution(self):
        rng = np.random.default_rng(42)
        x = rng.standard_normal((4, 256)).astype(np.float32)
        y = bonsai.t128_numpy(bonsai.t128_numpy(x))
        np.testing.assert_allclose(y, x, atol=1e-5)

    def test_effective_bits_per_weight_is_1_75(self):
        rng = np.random.default_rng(7)
        w = rng.standard_normal((32, 256)).astype(np.float32)
        packed, scales = bonsai.pack_ternary_g128(w, hadamard=True)
        total_bits = (packed.nbytes + scales.nbytes) * 8
        bpw = total_bits / w.size
        self.assertAlmostEqual(bpw, 1.75, places=6)

    def test_packed_matvec_matches_reconstructed_dense(self):
        rng = np.random.default_rng(123)
        w = rng.standard_normal((64, 256)).astype(np.float32)
        x = rng.standard_normal((256,)).astype(np.float32)
        for had in (False, True):
            packed, scales = bonsai.pack_ternary_g128(w, hadamard=had)
            w_rec = bonsai.unpack_ternary_g128(packed, scales, hadamard=had)
            y_dense = w_rec @ x
            y_packed = bonsai.ternary_g128_matvec_numpy(x, packed, scales, hadamard=had)
            np.testing.assert_allclose(y_packed, y_dense, atol=1e-4)

    def test_hadamard_dramatically_improves_heavy_tailed_weights(self):
        rng = np.random.default_rng(99)
        # Heavy-tailed LLM weight matrix with multi-scale channel outliers per 128-group.
        # Theoretical Lloyd-Max ternary cosine on Gaussian is sqrt(0.809) ~= 0.899;
        # T128 pushes heavy-tailed weights right up to that theoretical ceiling.
        w = rng.standard_normal((64, 256)).astype(np.float32) * 0.25
        for g in (0, 128):
            w[:, g + 0] += rng.choice([-1.0, 1.0], size=64) * 6.0
            w[:, g + 1] += rng.choice([-1.0, 1.0], size=64) * 2.4
            w[:, g + 2] += rng.choice([-1.0, 1.0], size=64) * 1.8
            w[:, g + 3] += rng.choice([-1.0, 1.0], size=64) * 1.5
            w[:, g + 4] += rng.choice([-1.0, 1.0], size=64) * 1.2

        p_raw, s_raw = bonsai.pack_ternary_g128(w, hadamard=False)
        w_raw = bonsai.unpack_ternary_g128(p_raw, s_raw, hadamard=False)

        p_had, s_had = bonsai.pack_ternary_g128(w, hadamard=True)
        w_had = bonsai.unpack_ternary_g128(p_had, s_had, hadamard=True)

        cos_raw = float(np.sum(w * w_raw) / (np.linalg.norm(w) * np.linalg.norm(w_raw)))
        cos_had = float(np.sum(w * w_had) / (np.linalg.norm(w) * np.linalg.norm(w_had)))
        self.assertGreater(cos_had, cos_raw + 0.05)
        self.assertGreater(cos_had, 0.88)

    def test_metal_kernel_parity_when_mlx_available(self):
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("MLX not installed in this Python interpreter")
        rng = np.random.default_rng(321)
        w = rng.standard_normal((64, 256)).astype(np.float32)
        x = rng.standard_normal((256,)).astype(np.float32)
        packed, scales = bonsai.pack_ternary_g128(w, hadamard=True)
        y_ref = bonsai.ternary_g128_matvec_numpy(x, packed, scales, hadamard=True)
        y_mlx = bonsai.ternary_g128_matvec_metal(
            mx.array(x), mx.array(packed), mx.array(scales), hadamard=True, mx=mx
        )
        mx.eval(y_mlx)
        np.testing.assert_allclose(np.asarray(y_mlx), y_ref, atol=1e-3)

    def test_compact_res128_is_3_5_bpw_and_beats_single_pass(self):
        rng = np.random.default_rng(5)
        w = rng.standard_normal((32, 256)).astype(np.float32)
        p, s = bonsai.pack_compact_res128(w)
        self.assertAlmostEqual(bonsai.packed_nbytes(p, s) * 8 / w.size, 3.5, places=6)
        x = rng.standard_normal((256,)).astype(np.float32)
        w_rec = bonsai.unpack_compact_res128(p, s)
        np.testing.assert_allclose(bonsai.compact_res128_matvec_numpy(x, p, s), w_rec @ x, atol=1e-4)
        w1 = bonsai.unpack_ternary_g128(*bonsai.pack_ternary_g128(w))
        self.assertLess(np.linalg.norm(w_rec - w), 0.6 * np.linalg.norm(w1 - w))

    def test_padding_non_multiple_of_128_is_exact(self):
        rng = np.random.default_rng(11)
        w = rng.standard_normal((16, 576)).astype(np.float32)
        x = rng.standard_normal((576,)).astype(np.float32)
        p, s = bonsai.pack_ternary_g128(w)
        self.assertEqual(p.shape, (16, 5, 26))
        w_rec = bonsai.unpack_ternary_g128(p, s)
        np.testing.assert_allclose(bonsai.ternary_g128_matvec_numpy(x, p, s), w_rec[:, :576] @ x, atol=1e-4)

    def test_fused_metal_t128_and_compact_res128_parity_smollm_shapes(self):
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("MLX not installed in this Python interpreter")
        rng = np.random.default_rng(2026)
        for out_f, in_f in ((1536, 576), (576, 1536), (576, 576)):
            w = (rng.standard_normal((out_f, in_f)) * 0.02).astype(np.float32)
            for codec in ("t128", "res128"):
                if codec == "t128":
                    p, s = bonsai.pack_ternary_g128(w)
                    w_rec = bonsai.unpack_ternary_g128(p, s)[:, :in_f]
                else:
                    p, s = bonsai.pack_compact_res128(w)
                    w_rec = bonsai.unpack_compact_res128(p, s)[:, :in_f]
                for batch in (1, 3, 32):
                    x = rng.standard_normal((batch, in_f)).astype(np.float32)
                    ref = x @ w_rec.T
                    y = bonsai.fused_wht128_ternary_g128_matvec(
                        mx.array(x), mx.array(p), mx.array(s), mx=mx
                    )
                    rel = float(np.linalg.norm(np.asarray(y) - ref) / np.linalg.norm(ref))
                    with self.subTest(shape=(out_f, in_f), codec=codec, batch=batch):
                        self.assertLessEqual(rel, 0.002)

    def test_large_tiled_shapes_parity_row_and_cm(self):
        """K >= 8192 used to overflow 32 KiB threadgroup memory; random valid codes keep this fast."""
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("MLX not installed in this Python interpreter")
        rng = np.random.default_rng(77)
        for out_f, in_f in ((2048, 6144), (2560, 9728), (4096, 12288), (12288, 4096)):
            g = in_f // 128
            for res in (1, 2):
                lead = (res,) if res == 2 else ()
                p = rng.integers(0, 243, lead + (out_f, g, 26), dtype=np.uint8)
                p[..., 25] = p[..., 25] % 27 + 27 + 81  # pad trits 128,129 must be 0 (code 1), as packed
                s = (rng.random(lead + (out_f, g)) * 0.01).astype(np.float16)
                w_rec = bonsai.unpack_for_codec(p, s)[:, :in_f]
                wq, sc = bonsai.to_colmajor_layout(p, s)
                mp, ms, mwq, msc = mx.array(p), mx.array(s), mx.array(wq), mx.array(sc)
                for batch in (1, 32):
                    x = rng.standard_normal((batch, in_f)).astype(np.float32)
                    ref = x @ w_rec.T
                    ys = {
                        "row": bonsai.fused_wht128_ternary_g128_matvec(mx.array(x), mp, ms, mx=mx),
                        "cm": bonsai.cm_ternary_g128_matmul(mx.array(x), mwq, msc, mx=mx),
                        "cm_prerot": bonsai.cm_ternary_g128_matmul(
                            bonsai.wht128_prerotate(mx.array(x), mx=mx), mwq, msc, prerot=True, mx=mx),
                        "row_prerot": bonsai.fused_ternary_g128_prerot_matvec(
                            bonsai.wht128_prerotate(mx.array(x), mx=mx), mp, ms, mx=mx),
                    }
                    for name, y in ys.items():
                        rel = float(np.linalg.norm(np.asarray(y) - ref) / np.linalg.norm(ref))
                        with self.subTest(shape=(out_f, in_f), res=res, batch=batch, path=name):
                            self.assertLessEqual(rel, 0.002)

    def test_colmajor_layout_roundtrip_is_lossless(self):
        rng = np.random.default_rng(3)
        for lead in ((), (2,)):
            p = rng.integers(0, 243, lead + (12, 5, 26), dtype=np.uint8)
            s = rng.random(lead + (12, 5)).astype(np.float16)
            wq, sc = bonsai.to_colmajor_layout(p, s)
            self.assertEqual(wq.nbytes + sc.nbytes, p.nbytes + s.nbytes)
            p2, s2 = bonsai.from_colmajor_layout(wq, sc)
            np.testing.assert_array_equal(p2, p)
            np.testing.assert_array_equal(s2, s)

    def test_packed_bonsai_linear_and_model_conversion(self):
        try:
            import mlx.core as mx
            import mlx.nn as nn
            from mlx.utils import tree_flatten
        except ImportError:
            self.skipTest("MLX not installed in this Python interpreter")
        rng = np.random.default_rng(8)
        d, f = 576, 1536

        class Attn(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj, self.k_proj = nn.Linear(d, d, bias=False), nn.Linear(d, 192, bias=False)
                self.v_proj, self.o_proj = nn.Linear(d, 192, bias=False), nn.Linear(d, d, bias=False)

        class Mlp(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate_proj, self.up_proj = nn.Linear(d, f, bias=False), nn.Linear(d, f, bias=False)
                self.down_proj = nn.Linear(f, d, bias=False)

        class Layer(nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn, self.mlp = Attn(), Mlp()

        class Inner(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = [Layer(), Layer()]

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = Inner()

        for codec, fuse in (("t128", False), ("res128", False), ("t128", True), ("res128", True)):
            model = Model()
            dense = {}
            for i, layer in enumerate(model.model.layers):
                for parent, nm in bonsai.BLOCK_PROJECTIONS:
                    lin = getattr(getattr(layer, parent), nm)
                    p, s = bonsai.pack_for_codec(np.asarray(lin.weight), codec)
                    dense[(i, parent, nm)] = bonsai.unpack_for_codec(p, s)[:, : lin.weight.shape[1]]
            summary = bonsai.convert_model_to_packed_bonsai(model, codec, fuse_shared_input=fuse)
            self.assertEqual(summary["n_replaced"], 14)
            self.assertEqual(summary["n_packed_kernel_modules"], 8 if fuse else 14)
            names = [k for k, _ in tree_flatten(model.parameters())]
            self.assertFalse([k for k in names if k.endswith("weight")])
            self.assertEqual(len(names), 2 * summary["n_packed_kernel_modules"])  # words + scales, owned once
            for (i, parent, nm), w_rec in dense.items():
                mod = getattr(getattr(model.model.layers[i], parent), nm)
                self.assertIsInstance(mod, bonsai.SharedInputSlice if fuse and nm not in ("o_proj", "down_proj")
                                      else bonsai.PackedBonsaiLinear)
                for n in (1, 7, 100):  # decode kernel and transient-dequant prefill paths
                    x = rng.standard_normal((n, w_rec.shape[1])).astype(np.float32)
                    ref = x @ w_rec.T
                    y = np.asarray(mod(mx.array(x)))
                    rel = float(np.linalg.norm(y - ref) / np.linalg.norm(ref))
                    with self.subTest(codec=codec, fuse=fuse, mod=nm, n=n):
                        self.assertLessEqual(rel, 0.002)


if __name__ == "__main__":
    unittest.main()
