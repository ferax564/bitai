#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0

"""Parity + gradient + export tests for the pure-MLX GPU STE codecs in bench_bonsai_smollm.py.

Run: .venv-mlx/bin/python tools/test_bonsai_smollm_qat.py -v
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_bonsai_smollm as b  # noqa: E402
import bonsai_ternary_g128 as bonsai  # noqa: E402

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402

_MODEL = None


def model_and_tok():
    global _MODEL
    if _MODEL is None:
        _MODEL = b.load_model()
    return _MODEL


def rel_l2(a, r):
    a, r = np.asarray(a, np.float64), np.asarray(r, np.float64)
    return float(np.linalg.norm(a - r) / max(np.linalg.norm(r), 1e-30))


def synthetic_weights() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    w = rng.standard_normal((64, 576)).astype(np.float32) * 0.05
    w[3] = 0.0  # all-zero row -> every group zero
    w[5, 128:256] = 0.0  # zero group in the original domain (still zero after T128)
    w[7, :] = 1e-3  # constant row: T128 concentrates into one coefficient per group
    return {"synthetic_576_zero_groups": w, "synthetic_256": rng.standard_normal((32, 256)).astype(np.float32)}


class TestParity(unittest.TestCase):
    """MLX GPU codes / scales / dense recon vs bonsai.pack_ternary_g128 and pack_compact_res128."""

    @classmethod
    def setUpClass(cls):
        model, _ = model_and_tok()
        blk = model.model.layers[15]
        cls.mats = synthetic_weights()
        for nm, lin in (("q_proj", blk.self_attn.q_proj), ("k_proj", blk.self_attn.k_proj),
                        ("o_proj", blk.self_attn.o_proj), ("gate_proj", blk.mlp.gate_proj),
                        ("down_proj", blk.mlp.down_proj)):
            cls.mats[f"L15.{nm}"] = np.asarray(lin.weight.astype(mx.float32))
        cls.report = []

    @classmethod
    def tearDownClass(cls):
        for r in cls.report:
            print(r, file=sys.stderr)

    def _check(self, name, w, codec):
        in_f = w.shape[1]
        if codec == "t128":
            p_ref, s_ref = bonsai.pack_ternary_g128(w)
            dense_ref = bonsai.unpack_ternary_g128(p_ref, s_ref)[:, :in_f]
        else:
            p_ref, s_ref = bonsai.pack_compact_res128(w)
            dense_ref = bonsai.unpack_compact_res128(p_ref, s_ref)[:, :in_f]
        p_mx, s_mx = b.export_ternary(mx.array(w), b.PASSES[codec])
        dense_mx = np.asarray(b.FQ_MX[codec](mx.array(w)))
        self.assertEqual(p_mx.shape, p_ref.shape)
        self.assertEqual(s_mx.shape, s_ref.shape)
        self.assertEqual(dense_mx.shape, w.shape)
        # group mismatch = any differing byte or scale in a (pass, row, group)
        g_bad = (p_mx != p_ref).any(-1) | (s_mx != s_ref)
        frac_bad = float(g_bad.mean())
        rl2 = rel_l2(dense_mx, dense_ref)
        # max abs error restricted to rows whose groups all match (ties perturb the whole row via T128)
        row_ok = ~g_bad.reshape(-1, *g_bad.shape[-2:]).any(0).any(-1)
        max_abs = float(np.abs(dense_mx - dense_ref)[row_ok].max()) if row_ok.any() else 0.0
        self.report.append(f"{codec:6s} {name:28s} groups={g_bad.size:7d} mismatched={int(g_bad.sum()):3d} "
                           f"({frac_bad:.2e}) dense_relL2={rl2:.2e} max_abs(matching rows)={max_abs:.2e}")
        self.assertLess(frac_bad, 1e-3, "code mismatch above tie-rate tolerance")
        self.assertLess(rl2, 1e-4)
        self.assertLess(max_abs, 1e-4)
        # dense recon must also equal the NumPy decode of the MLX-exported codes (format self-consistency)
        self.assertLess(rel_l2(b.unpack_dense(p_mx, s_mx, in_f), dense_mx), 1e-5)
        self.assertEqual(float(mx.abs(b.decode_mx(p_mx, s_mx, in_f) - mx.array(dense_mx)).max()), 0.0)

    def test_t128(self):
        for n, w in self.mats.items():
            with self.subTest(n):
                self._check(n, w, "t128")

    def test_res128(self):
        for n, w in self.mats.items():
            with self.subTest(n):
                self._check(n, w, "res128")

    def test_zero_padding_and_zero_groups(self):
        w = self.mats["synthetic_576_zero_groups"]
        p, s = b.export_ternary(mx.array(w), 2)
        self.assertEqual(p.shape, (2, 64, 5, 26))  # 576 -> 640 = 5 groups
        self.assertTrue((s[:, 3] == 0).all())
        self.assertTrue((p[:, 3] == 121).all())  # all-zero trits code = 1+3+9+27+81
        self.assertEqual(float(np.abs(np.asarray(b.FQ_MX["res128"](mx.array(w)))[3]).max()), 0.0)

    def test_mlx4_fq_matches_nn_quantize(self):
        w = mx.array(self.mats["L15.gate_proj"])
        ref = mx.dequantize(*mx.quantize(w.astype(mx.float16), group_size=64, bits=4), group_size=64, bits=4)
        self.assertEqual(float(mx.abs(b.FQ_MX["mlx4"](w) - ref.astype(mx.float32)).max()), 0.0)


class TestGradients(unittest.TestCase):
    def test_ste_grads_reach_all_210(self):
        model, _ = b.load_model()
        for codec in ("res128", "t128", "mlx4"):
            with self.subTest(codec):
                stes = b.install_ste(model, codec, "all") if codec == "res128" else stes_reuse(model, codec)
                self.assertEqual(len(stes), 210)
                kinds = {n.rsplit(".", 1)[1] for n in stes}
                self.assertEqual(kinds, {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"})
                x = mx.array(np.arange(64, dtype=np.int32).reshape(2, 32) + 100)
                t_logp = nn.log_softmax(mx.random.normal((2, 32, 49152)), axis=-1)
                _, grads = nn.value_and_grad(model, b.kl_loss)(model, x, t_logp)
                flat = dict(nn.utils.tree_flatten(grads))
                self.assertEqual(set(flat), {f"{n}.weight" for n in stes})  # only shadows train
                for n in stes:
                    g = flat[f"{n}.weight"]
                    self.assertTrue(bool(mx.isfinite(g).all()), n)
                    self.assertGreater(float(mx.abs(g).max()), 0.0, n)


def stes_reuse(model, codec):
    """Switch an already-installed STE model to another codec (same shadows)."""
    stes = {}
    for n, m in model.named_modules():
        if isinstance(m, b.STELinear):
            m._codec = codec
            m.refresh()
            stes[n] = m
    mx.eval([s.wq for s in stes.values()])
    return stes


class TestExport(unittest.TestCase):
    def test_checkpoint_roundtrip_val_nll(self):
        _, tok = model_and_tok()
        val = b.split_tokens(tok, "validation")
        for codec in ("res128", "t128"):
            with self.subTest(codec):
                student, _ = b.load_model()
                stes = b.install_ste(student, codec, "all")
                # one perturbation so the checkpoint is not just PTQ of the base weights
                for s in list(stes.values())[::7]:
                    s.weight = s.weight * 1.01
                    s.refresh()
                v0 = float(b.chunk_nll(student, val, 4096).mean())
                with tempfile.TemporaryDirectory() as d:
                    ck, mf = Path(d) / "c.npz", Path(d) / "m.json"
                    man = b.save_checkpoint(stes, codec, ck, mf, {})
                    self.assertEqual(man["n_modules"], 210)
                    self.assertEqual(man["packed_bytes"], b.codec_bytes(codec, stes))
                    fresh, _ = b.load_model()
                    b.load_checkpoint(fresh, ck, mf)
                    v1 = float(b.chunk_nll(fresh, val, 4096).mean())
                print(f"{codec} export val NLL train-graph={v0:.6f} reloaded={v1:.6f} diff={abs(v1 - v0):.2e}",
                      file=sys.stderr)
                self.assertLess(abs(v1 - v0), 1e-4)


if __name__ == "__main__":
    unittest.main()
