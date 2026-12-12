#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0

"""SmolLM2-135M pilot for Bonsai-style T128 (1.75 bpw) and CompactRes128 (3.50 bpw).

Modes (all print one JSON blob to stdout; --out also writes it to a file):
  kernels  Microbench real projection shapes, batch 1 and 32:
           FP16 matmul | MLX 4-bit g64 | two-launch T128 | fused T128 | fused CompactRes128
  ppl      WikiText-2 test PPL (32,768 predicted tokens, 64 chunks x 512) for FP16,
           MLX 4-bit, T128 and CompactRes128 all-linear PTQ (embeddings / tied lm_head FP16).
  speed    Steady-state QAT tok/s: pure-MLX GPU STE vs Round-1 per-layer NumPy round trip.
  qat      Teacher-logit KL distillation of all 210 block linears (or MLP only) into T128,
           CompactRes128 or MLX 4-bit g64 with FP32 shadow weights + STE. The fake-quant runs
           on GPU (W_rot = W_g @ H128, 6-candidate MSE ternary, fp16 scales, residual pass).
           Train split only; best-val checkpoint; test + off-domain for the final report.

Run with: .venv-mlx/bin/python tools/bench_bonsai_smollm.py <mode> [...]
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bonsai_ternary_g128 as bonsai  # noqa: E402

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
import mlx.optimizers as optim  # noqa: E402

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
DATA_REPO = "Salesforce/wikitext"
DATA_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
CTX = 512
N_EVAL_TOKENS = 32768


def env_info() -> dict:
    return {
        "python": sys.version.split()[0],
        "mlx": version("mlx"),
        "mlx_lm": version("mlx-lm"),
        "numpy": np.__version__,
        "device": str(mx.default_device()),
        "model": REPO,
        "model_revision": REV,
        "dataset": DATA_REPO,
        "dataset_revision": DATA_REV,
    }


def load_model():
    from huggingface_hub import snapshot_download
    from mlx_lm import load

    path = snapshot_download(REPO, revision=REV, allow_patterns=["*.json", "*.safetensors", "*.txt"])
    model, tok = load(path)
    model.set_dtype(mx.float16)
    return model, tok


def linears(model) -> list[tuple[str, nn.Linear]]:
    return [(n, m) for n, m in model.named_modules() if type(m) is nn.Linear]


def split_tokens(tok, split: str) -> np.ndarray:
    from datasets import load_dataset

    ds = load_dataset(DATA_REPO, "wikitext-2-raw-v1", split=split, revision=DATA_REV)
    return np.asarray(tok.encode("\n\n".join(ds["text"])), dtype=np.int32)


def chunk_nll(model, tokens: np.ndarray, n_tokens: int = N_EVAL_TOKENS, batch: int = 4) -> np.ndarray:
    """Mean NLL per 512-token chunk; chunk i predicts tokens[i*512+1 : i*512+513]."""
    n_chunks = n_tokens // CTX
    assert tokens.size >= n_chunks * CTX + 1, "not enough tokens"
    idx = np.arange(n_chunks)[:, None] * CTX + np.arange(CTX + 1)[None, :]
    seqs = tokens[idx]
    out = []
    for i in range(0, n_chunks, batch):
        s = mx.array(seqs[i : i + batch])
        logits = model(s[:, :-1]).astype(mx.float32)
        nll = nn.losses.cross_entropy(logits, s[:, 1:], reduction="none").mean(axis=1)
        mx.eval(nll)
        out.append(np.asarray(nll))
    return np.concatenate(out)


def summarize(nll: np.ndarray) -> dict:
    m = float(nll.mean())
    return {"mean_nll": m, "ppl": math.exp(m)}


# ----------------------------------------------------------------------------- codecs


def t128_dense(w: np.ndarray) -> tuple[np.ndarray, int]:
    p, s = bonsai.pack_ternary_g128(w)
    return bonsai.unpack_ternary_g128(p, s)[:, : w.shape[1]], bonsai.packed_nbytes(p, s)


def res128_dense(w: np.ndarray) -> tuple[np.ndarray, int]:
    p, s = bonsai.pack_compact_res128(w)
    return bonsai.unpack_compact_res128(p, s)[:, : w.shape[1]], bonsai.packed_nbytes(p, s)


def ptq_model(model, codec: str) -> dict:
    """Quantize every nn.Linear in place. Ternary codecs are evaluated as exact fake-quant
    (dense FP16 of the reconstructed weights); kernel parity is checked in `kernels` mode."""
    n_params = fp16_bytes = q_bytes = 0
    if codec == "mlx4":
        for _, m in linears(model):
            n_params += m.weight.size
            fp16_bytes += m.weight.size * 2
        nn.quantize(model, group_size=64, bits=4, class_predicate=lambda _p, m: type(m) is nn.Linear)
        for _, m in model.named_modules():
            if isinstance(m, nn.QuantizedLinear):
                q_bytes += m.weight.nbytes + m.scales.nbytes + m.biases.nbytes
    else:
        fn = t128_dense if codec == "t128" else res128_dense
        for _, m in linears(model):
            w = np.asarray(m.weight.astype(mx.float32))
            rec, nb = fn(w)
            m.weight = mx.array(rec).astype(mx.float16)
            n_params += w.size
            fp16_bytes += w.size * 2
            q_bytes += nb
    mx.eval(model.parameters())
    return {
        "codec": codec,
        "n_linear_params": int(n_params),
        "fp16_linear_MB": fp16_bytes / 1e6,
        "quant_linear_MB": q_bytes / 1e6,
        "effective_bpw": q_bytes * 8 / n_params,
    }


# ----------------------------------------------------------------------------- kernels


def time_ms(fn, inner: int = 50, repeats: int = 7, warmup: int = 3) -> float:
    for _ in range(warmup):
        mx.eval(fn())
    ts = []
    for _ in range(repeats):
        mx.synchronize()
        t0 = time.perf_counter()
        mx.eval([fn() for _ in range(inner)])
        mx.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3 / inner)
    return statistics.median(ts)


def rel_l2(a, b) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def cmd_kernels(args) -> dict:
    model, _ = load_model()
    layer = model.model.layers[args.layer]
    projs = {
        "q_proj": layer.self_attn.q_proj,
        "k_proj": layer.self_attn.k_proj,
        "gate_proj": layer.mlp.gate_proj,
        "down_proj": layer.mlp.down_proj,
    }
    rng = np.random.default_rng(0)
    rows = []
    for name, lin in projs.items():
        w16 = lin.weight
        w = np.asarray(w16.astype(mx.float32))
        out_f, in_f = w.shape
        p1, s1 = bonsai.pack_ternary_g128(w)
        p2, s2 = bonsai.pack_compact_res128(w)
        rec1 = bonsai.unpack_ternary_g128(p1, s1)[:, :in_f]
        rec2 = bonsai.unpack_compact_res128(p2, s2)[:, :in_f]
        mp1, ms1, mp2, ms2 = (mx.array(a) for a in (p1, s1, p2, s2))
        wq, sq, bq = mx.quantize(w16, group_size=64, bits=4)
        mx.eval(wq, sq, bq, mp1, ms1, mp2, ms2)
        kp = p1.shape[1] * 128
        bytes_ = {
            "fp16": w.size * 2,
            "mlx4_g64": wq.nbytes + sq.nbytes + bq.nbytes,
            "t128": bonsai.packed_nbytes(p1, s1),
            "res128": bonsai.packed_nbytes(p2, s2),
        }
        for batch in (1, 32):
            xn = rng.standard_normal((batch, in_f)).astype(np.float32)
            x = mx.array(xn).astype(mx.float16)
            x32 = x.astype(mx.float32)
            xpad = mx.pad(x32, [(0, 0), (0, kp - in_f)])  # pre-padded: not charged to baseline
            mx.eval(x, x32, xpad)

            def two_launch():
                ys = [bonsai.ternary_g128_matvec_metal(xpad[b], mp1, ms1, mx=mx) for b in range(batch)]
                return mx.stack(ys) if batch > 1 else ys[0][None]

            fns = {
                "fp16": lambda: mx.matmul(x, w16.T),
                "mlx4_g64": lambda: mx.quantized_matmul(x, wq, sq, bq, transpose=True, group_size=64, bits=4),
                "t128_two_launch": two_launch,
                "t128_fused": lambda: bonsai.fused_wht128_ternary_g128_matvec(x, mp1, ms1, mx=mx),
                "res128_fused": lambda: bonsai.fused_wht128_ternary_g128_matvec(x, mp2, ms2, mx=mx),
            }
            ms = {k: time_ms(f, inner=args.inner) for k, f in fns.items()}
            xr = np.asarray(x32)
            ref1, ref2 = xr @ rec1.T, xr @ rec2.T
            ref16 = xr @ w.T
            y2l, y1, y2 = (np.asarray(fns[k]()) for k in ("t128_two_launch", "t128_fused", "res128_fused"))
            rows.append({
                "proj": name, "shape_out_in": [out_f, in_f], "batch": batch, "bytes": bytes_, "median_ms": ms,
                "parity_rel_l2": {
                    "t128_two_launch_vs_numpy": rel_l2(y2l, ref1),
                    "t128_fused_vs_numpy": rel_l2(y1, ref1),
                    "res128_fused_vs_numpy": rel_l2(y2, ref2),
                },
                "quant_error_rel_l2_vs_fp32_weights": {"t128": rel_l2(ref1, ref16), "res128": rel_l2(ref2, ref16)},
                "speedup_fused_vs_two_launch": ms["t128_two_launch"] / ms["t128_fused"],
                "res128_speedup_vs_two_launch": ms["t128_two_launch"] / ms["res128_fused"],
                "t128_fused_time_ratio_vs_fp16": ms["t128_fused"] / ms["fp16"],
                "t128_fused_time_ratio_vs_mlx4": ms["t128_fused"] / ms["mlx4_g64"],
                "res128_time_ratio_vs_fp16": ms["res128_fused"] / ms["fp16"],
                "res128_time_ratio_vs_mlx4": ms["res128_fused"] / ms["mlx4_g64"],
            })
            print(json.dumps(rows[-1]), file=sys.stderr)
    b1 = [r for r in rows if r["batch"] == 1]
    parity_ok = all(v <= 0.002 for r in rows for k, v in r["parity_rel_l2"].items() if "fused" in k)
    n_fast = sum(r["speedup_fused_vs_two_launch"] >= 1.15 for r in b1)
    return {
        "env": env_info(), "layer": args.layer, "inner_calls_per_repeat": args.inner, "rows": rows,
        "astra_kernel_gate": {"parity_ok": parity_ok, "shapes_ge_1.15x_batch1": n_fast,
                              "pass": parity_ok and n_fast >= 2},
    }


# ----------------------------------------------------------------------------- ppl


def cmd_ppl(args) -> dict:
    _, tok = load_model()
    test = split_tokens(tok, "test")
    res = {"env": env_info(), "n_test_tokens_total": int(test.size), "n_eval_tokens": N_EVAL_TOKENS, "ctx": CTX,
           "runs": {}}
    for codec in args.codecs:
        model, _ = load_model()
        info = ptq_model(model, codec) if codec != "fp16" else {"codec": "fp16"}
        t0 = time.perf_counter()
        nll = chunk_nll(model, test)
        info.update(summarize(nll), eval_s=time.perf_counter() - t0)
        res["runs"][codec] = info
        print(json.dumps(info), file=sys.stderr)
        del model
    if "fp16" in res["runs"] and "res128" in res["runs"]:
        ratio = res["runs"]["res128"]["ppl"] / res["runs"]["fp16"]["ppl"]
        res["fable_ptq_gate"] = {"res128_ppl_over_fp16": ratio, "pass": ratio <= 2.0}
    return res


# ----------------------------------------------------------------------------- pure-MLX GPU STE codecs

_H128 = None
# (multiplier, stat) in the exact order of bonsai.pack_ternary_g128; stat 0 = mean|g|, 1 = max|g|
_TAUS = ((0.5, 0), (0.75, 0), (1.0, 0), (1.25, 0), (0.33, 1), (0.5, 1))


def h128() -> mx.array:
    """Normalized Sylvester H (symmetric, H @ H = I): row-vector t128(x) == x @ H."""
    global _H128
    if _H128 is None:
        _H128 = mx.array(bonsai.t128_numpy(np.eye(bonsai.GROUP_SIZE, dtype=np.float32)))
    return _H128


def ternary_groups_mx(g: mx.array) -> tuple[mx.array, mx.array]:
    """Vectorized MSE-optimal ternary over [..., 128] groups. Returns trits (f32) and fp16-rounded scale.

    Same 6 candidates as NumPy, closed form: with s = mean|g| over the active set (|g| >= tau),
    SSE = sum(g^2) - S*s, so each candidate needs only S = sum_active |g| and C = |active|;
    trits are built once for the argmin (first minimum wins, matching NumPy's strict '<')."""
    a = mx.abs(g)
    stats = (a.mean(-1, keepdims=True), a.max(-1, keepdims=True))
    g2 = mx.square(g).sum(-1, keepdims=True)
    taus, scales, sses = [], [], []
    for c, k in _TAUS:
        tau = mx.maximum(c * stats[k], 1e-8)
        act = a >= tau  # == (g >= tau) | (g <= -tau)
        s_act = mx.where(act, a, 0.0).sum(-1, keepdims=True)
        sc = s_act / mx.maximum(act.sum(-1, keepdims=True).astype(mx.float32), 1.0)
        taus.append(tau), scales.append(sc), sses.append(g2 - s_act * sc)
    idx = mx.argmin(mx.concatenate(sses, -1), axis=-1, keepdims=True)
    tau = mx.take_along_axis(mx.concatenate(taus, -1), idx, axis=-1)
    scale = mx.take_along_axis(mx.concatenate(scales, -1), idx, axis=-1)
    t = (g >= tau).astype(mx.float32) - (g <= -tau).astype(mx.float32)
    return t, scale.astype(mx.float16).astype(mx.float32)


def ternary_codes_mx(w: mx.array, passes: int) -> list[tuple[mx.array, mx.array]]:
    """[out, in] -> per pass (trits [out, G, 128], scales [out, G, 1]) in the T128-rotated domain."""
    out_f, in_f = w.shape
    pad = (-in_f) % bonsai.GROUP_SIZE
    wp = mx.pad(w.astype(mx.float32), [(0, 0), (0, pad)]) if pad else w.astype(mx.float32)
    g = wp.reshape(out_f, -1, bonsai.GROUP_SIZE) @ h128()
    codes = []
    for _ in range(passes):
        t, s = ternary_groups_mx(g)
        codes.append((t, s))
        g = g - t * s
    return codes


def _ternary_fq(passes: int):
    def fq(w):
        out_f, in_f = w.shape
        rot = sum(t * s for t, s in ternary_codes_mx(w, passes))
        return (rot @ h128()).reshape(out_f, -1)[:, :in_f]
    return mx.compile(fq)


def _mlx4_fq(w):
    w16 = w.astype(mx.float16)  # deployed weights are fp16 before nn.quantize, as in the PTQ baseline
    return mx.dequantize(*mx.quantize(w16, group_size=64, bits=4), group_size=64, bits=4).astype(mx.float32)


FQ_MX = {"t128": _ternary_fq(1), "res128": _ternary_fq(2), "mlx4": mx.compile(_mlx4_fq)}
PASSES = {"t128": 1, "res128": 2}


def fq_numpy(codec: str, w: np.ndarray) -> np.ndarray:
    """Round-1 reference path: per-layer NumPy/CPU round trip (kept for the speed comparison)."""
    return (t128_dense if codec == "t128" else res128_dense)(w)[0]


def pack_trits(trits: np.ndarray) -> np.ndarray:
    """int trits [..., 128] in {-1,0,1} -> base-3 uint8 [..., 26] (bonsai layout, pad trits = 0)."""
    lead = trits.shape[:-1]
    codes = np.ones(lead + (130,), dtype=np.uint8)
    codes[..., :128] = (trits + 1).astype(np.uint8)
    c = codes.reshape(lead + (26, 5)).astype(np.uint16)
    return (c[..., 0] + 3 * c[..., 1] + 9 * c[..., 2] + 27 * c[..., 3] + 81 * c[..., 4]).astype(np.uint8)


def export_ternary(w: mx.array, passes: int) -> tuple[np.ndarray, np.ndarray]:
    """Bonsai layout: T128 packed [out,G,26] / scales [out,G]; Res128 adds a leading [2] axis."""
    pk, sc = [], []
    for t, s in ternary_codes_mx(w, passes):
        pk.append(pack_trits(np.asarray(t).astype(np.int8)))
        sc.append(np.asarray(s[..., 0]).astype(np.float16))
    return (pk[0], sc[0]) if passes == 1 else (np.stack(pk), np.stack(sc))


def decode_mx(packed: np.ndarray, scales: np.ndarray, in_f: int) -> mx.array:
    """GPU decode of an exported entry, bitwise identical to the training fake-quant (same @H GEMM)."""
    pk = packed if packed.ndim == 4 else packed[None]
    sc = scales if scales.ndim == 3 else scales[None]
    trits = bonsai._TRIT_LUT[pk].reshape(pk.shape[:-1] + (130,))[..., :128]
    rot = sum(mx.array(t.astype(np.float32)) * mx.array(c.astype(np.float32))[..., None] for t, c in zip(trits, sc))
    return (rot @ h128()).reshape(pk.shape[1], -1)[:, :in_f]


def unpack_dense(packed: np.ndarray, scales: np.ndarray, in_f: int) -> np.ndarray:
    """Reference NumPy decode of an exported entry -> dense fp32 [out, in_f]."""
    if packed.ndim == 4:
        return bonsai.unpack_compact_res128(packed, scales)[:, :in_f]
    return bonsai.unpack_ternary_g128(packed, scales)[:, :in_f]


class STELinear(nn.Module):
    """FP32 shadow weight; forward uses the fake-quant weight, gradient passes straight through."""

    def __init__(self, weight_fp16, codec: str, backend: str = "mlx"):
        super().__init__()
        self.weight = weight_fp16.astype(mx.float32)
        self._codec, self._backend = codec, backend
        self.refresh()

    def refresh(self):
        if self._backend == "numpy":
            self.wq = mx.array(fq_numpy(self._codec, np.asarray(self.weight)))
        else:
            self.wq = FQ_MX[self._codec](self.weight)  # lazy: evaluated with the optimizer step

    def __call__(self, x):
        # value is exactly wq (w - sg(w) == 0 bitwise), gradient is identity to the shadow weight
        w = mx.stop_gradient(self.wq) + (self.weight - mx.stop_gradient(self.weight))
        return x @ w.T.astype(x.dtype)


PROJ_SETS = {
    "mlp": (("mlp", "gate_proj"), ("mlp", "up_proj"), ("mlp", "down_proj")),
    "all": (("self_attn", "q_proj"), ("self_attn", "k_proj"), ("self_attn", "v_proj"), ("self_attn", "o_proj"),
            ("mlp", "gate_proj"), ("mlp", "up_proj"), ("mlp", "down_proj")),
}


def install_ste(model, codec: str, scope: str = "all", n_blocks: int | None = None,
                backend: str = "mlx") -> dict[str, STELinear]:
    """Swap block linears for STELinear; freeze everything else (embeddings, norms, tied lm_head)."""
    model.freeze()
    layers = model.model.layers
    first = len(layers) - (n_blocks or len(layers))
    stes = {}
    for i in range(first, len(layers)):
        for parent, nm in PROJ_SETS[scope]:
            mod = getattr(layers[i], parent)
            ste = STELinear(getattr(mod, nm).weight, codec, backend)
            setattr(mod, nm, ste)
            stes[f"model.layers.{i}.{parent}.{nm}"] = ste
    for s in stes.values():
        s.freeze()
        s.unfreeze(keys=["weight"])
    mx.eval([s.wq for s in stes.values()])
    return stes


def codec_bytes(codec: str, stes: dict[str, STELinear]) -> int:
    n = 0
    for s in stes.values():
        out_f, in_f = s.weight.shape
        if codec == "mlx4":
            n += out_f * in_f // 2 + 2 * (out_f * in_f // 64) * 2  # uint4 + fp16 scale & bias per 64
        else:
            n += PASSES[codec] * out_f * math.ceil(in_f / 128) * bonsai.BYTES_PER_GROUP
    return n


def sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tokens_sha256(t: np.ndarray) -> str:
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(t, dtype=np.int32).tobytes()).hexdigest()


def save_checkpoint(stes: dict[str, STELinear], codec: str, ckpt: Path, manifest: Path, extra: dict) -> dict:
    arrays, modules = {}, {}
    for name, s in stes.items():
        out_f, in_f = s.weight.shape
        pk, sc = export_ternary(s.weight, PASSES[codec])
        arrays[f"{name}.packed"], arrays[f"{name}.scales"] = pk, sc
        modules[name] = {"shape": [int(out_f), int(in_f)], "padded_in": int(pk.shape[-2] * 128),
                         "packed_key": f"{name}.packed", "packed_shape": list(pk.shape), "packed_dtype": "uint8",
                         "scales_key": f"{name}.scales", "scales_shape": list(sc.shape), "scales_dtype": "float16"}
    np.savez(ckpt, **arrays)
    man = {"codec": {"t128": "t128_ternary_g128", "res128": "compact_res128"}[codec], "group_size": 128,
           "trit_packing": "base3_5_per_byte_26B_per_group", "rotation": "normalized_sylvester_wht128_in_dim",
           "model": REPO, "model_revision": REV, "ckpt": str(ckpt), "ckpt_sha256": sha256_file(ckpt),
           "packed_bytes": int(sum(a.nbytes for a in arrays.values())), "n_modules": len(modules),
           "modules": modules, **extra}
    manifest.write_text(json.dumps(man, indent=2))
    return man


def load_checkpoint(model, ckpt: Path, manifest: Path) -> dict:
    """Load an exported ternary checkpoint into a plain FP16 model (GPU decode; NumPy decode parity is tested)."""
    man = json.loads(manifest.read_text())
    if sha256_file(ckpt) != man["ckpt_sha256"]:
        raise ValueError("checkpoint sha256 mismatch")
    data = np.load(ckpt)
    for name, meta in man["modules"].items():
        w = decode_mx(data[meta["packed_key"]], data[meta["scales_key"]], meta["shape"][1])
        assert list(w.shape) == meta["shape"], (name, w.shape)
        parent, attr = name.rsplit(".", 1)
        mod = model
        for part in parent.split("."):
            mod = mod[int(part)] if part.isdigit() else getattr(mod, part)
        getattr(mod, attr).weight = w.astype(mx.float16)
    mx.eval(model.parameters())
    return man


def mean_ci(d: np.ndarray) -> tuple[float, float, float]:
    # 95% CI; t(7) quantile for 8 blocks, normal approx otherwise
    n = d.size
    q = 2.365 if n == 8 else 1.96
    h = q * float(d.std(ddof=1)) / math.sqrt(n)
    return float(d.mean()), float(d.mean()) - h, float(d.mean()) + h


def block_ci(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Paired 8-block CI of mean NLL(a) - NLL(b) (each block = 8 chunks x 512 = 4,096 tokens on test)."""
    return mean_ci((a - b).reshape(8, -1).mean(axis=1))


def offdomain_tokens(tok, path: Path, n: int, start: int = 100_000) -> np.ndarray:
    t = np.asarray(tok.encode(path.read_text()), dtype=np.int32)
    assert t.size >= start + n + 1, "off-domain text too short"
    return t[start : start + n + 1]


# ----------------------------------------------------------------------------- qat


def kl_loss(model, x, t_logp):
    s_logp = nn.log_softmax(model(x).astype(mx.float32), axis=-1)
    return (mx.exp(t_logp) * (t_logp - s_logp)).sum(axis=-1).mean()


def make_step(teacher, student, stes, opt, clip: float):
    vg = nn.value_and_grad(student, kl_loss)

    def step(x):
        t_logp = mx.stop_gradient(nn.log_softmax(teacher(x).astype(mx.float32), axis=-1))
        loss, grads = vg(student, x, t_logp)
        grads, gnorm = optim.clip_grad_norm(grads, clip)
        opt.update(student, grads)
        for s in stes.values():
            s.refresh()
        mx.eval(loss, gnorm, student.trainable_parameters(), opt.state, [s.wq for s in stes.values()])
        return float(loss), float(gnorm)
    return step


def cmd_speed(args) -> dict:
    """Steady-state QAT tok/s (no eval): first 2 steps are warmup, then args.steps timed steps."""
    teacher, tok = load_model()
    teacher.freeze()
    train = split_tokens(tok, "train")
    rows = []
    for codec in args.codecs:
        for backend in args.backends:
            if codec == "mlx4" and backend == "numpy":
                continue
            student, _ = load_model()
            stes = install_ste(student, codec, args.scope, args.qat_blocks, backend)
            step = make_step(teacher, student, stes, optim.Adam(learning_rate=args.lr), args.clip)
            rng = np.random.default_rng(args.seed)
            ts = []
            for i in range(args.steps + 2):
                offs = rng.integers(0, train.size - args.seq - 1, size=args.batch)
                x = mx.array(np.stack([train[o : o + args.seq] for o in offs]))
                t0 = time.perf_counter()
                step(x)
                if i >= 2:
                    ts.append(time.perf_counter() - t0)
            tps = args.batch * args.seq * len(ts) / sum(ts)
            rows.append({"codec": codec, "backend": backend, "scope": args.scope, "n_proj": len(stes),
                         "steps_timed": len(ts), "tokens_per_step": args.batch * args.seq,
                         "median_step_s": statistics.median(ts), "tok_per_s": tps,
                         "tok_per_s_median_step": args.batch * args.seq / statistics.median(ts)})
            print(json.dumps(rows[-1]), file=sys.stderr)
            del student, stes
    return {"env": env_info(), "rows": rows}


def cmd_qat(args) -> dict:
    teacher, tok = load_model()
    teacher.freeze()
    splits = {s: split_tokens(tok, s) for s in ("train", "validation", "test")}
    train, val, test = splits["train"], splits["validation"], splits["test"]
    off = offdomain_tokens(tok, args.offdomain, args.offdomain_tokens)
    data_info = {
        "dataset": DATA_REPO, "dataset_revision": DATA_REV,
        **{f"{k}_tokens": int(v.size) for k, v in splits.items()},
        **{f"{k}_sha256": tokens_sha256(v) for k, v in splits.items()},
        "offdomain_file": str(args.offdomain), "offdomain_file_sha256": sha256_file(args.offdomain),
        "offdomain_eval_tokens": args.offdomain_tokens, "offdomain_slice_sha256": tokens_sha256(off),
    }
    n_val = args.val_tokens

    def evals(m, sets=("val", "test", "off")):
        src = {"val": (val, n_val), "test": (test, N_EVAL_TOKENS), "off": (off, args.offdomain_tokens)}
        return {k: chunk_nll(m, *src[k]) for k in sets}

    ref = {"fp16": evals(teacher)}
    mlx4, _ = load_model()
    ptq_model(mlx4, "mlx4")
    ref["mlx4_ptq"] = evals(mlx4)
    del mlx4

    student, _ = load_model()
    stes = install_ste(student, args.codec, args.scope, args.qat_blocks)
    q_bytes = codec_bytes(args.codec, stes)
    ref["ptq"] = evals(student)
    print(json.dumps({k: {s: summarize(v) for s, v in d.items()} for k, d in ref.items()}), file=sys.stderr)

    n_steps = max(1, args.tokens // (args.batch * args.seq))
    lr = optim.cosine_decay(args.lr, n_steps, args.lr_end)
    step = make_step(teacher, student, stes, optim.Adam(learning_rate=lr), args.clip)
    rng = np.random.default_rng(args.seed)
    tps = args.batch * args.seq
    eval_every = max(1, args.eval_every // tps)
    curve, losses = [], []
    best = {"val_nll": float(ref["ptq"]["val"].mean()), "step": 0, "wq": {k: s.wq for k, s in stes.items()},
            "w": {k: s.weight for k, s in stes.items()}}
    train_s = 0.0
    for i in range(1, n_steps + 1):
        offs = rng.integers(0, train.size - args.seq - 1, size=args.batch)
        x = mx.array(np.stack([train[o : o + args.seq] for o in offs]))
        t0 = time.perf_counter()
        loss, gnorm = step(x)
        train_s += time.perf_counter() - t0
        losses.append(loss)
        if i % 16 == 0:
            print(f"step {i}/{n_steps} kl {np.mean(losses[-16:]):.4f} gnorm {gnorm:.3f}", file=sys.stderr)
        if i % eval_every == 0 or i == n_steps:
            v = chunk_nll(student, val, n_val)
            row = {"step": i, "tokens": i * tps, "kl_mean_since_last": float(np.mean(losses[-eval_every:])),
                   "val_nll": float(v.mean()), "val_ppl": math.exp(float(v.mean())), "train_s": train_s}
            if row["val_nll"] < best["val_nll"]:
                best = {"val_nll": row["val_nll"], "step": i, "wq": {k: s.wq for k, s in stes.items()},
                        "w": {k: s.weight for k, s in stes.items()}}
            curve.append(row)
            print(json.dumps(row), file=sys.stderr)

    # restore best-val snapshot (immutable MLX arrays: holding refs is the snapshot)
    for k, s in stes.items():
        s.weight, s.wq = best["w"][k], best["wq"][k]
    qat = evals(student)

    export = None
    if args.ckpt and args.codec in PASSES:
        man = save_checkpoint(stes, args.codec, args.ckpt, args.manifest,
                              {"best_step": best["step"], "tokens_seen_at_best": best["step"] * tps})
        fresh, _ = load_model()
        load_checkpoint(fresh, args.ckpt, args.manifest)
        reload_val = chunk_nll(fresh, val, n_val)
        del fresh
        export = {"ckpt": str(args.ckpt), "manifest": str(args.manifest), "ckpt_sha256": man["ckpt_sha256"],
                  "packed_bytes": man["packed_bytes"], "reload_val_nll": float(reload_val.mean()),
                  "reload_val_abs_diff": abs(float(reload_val.mean()) - float(qat["val"].mean())),
                  "reload_pass": abs(float(reload_val.mean()) - float(qat["val"].mean())) < 1e-4}

    def table(d):
        return {s: summarize(v) for s, v in d.items()}

    excess_ptq = float(ref["ptq"]["val"].mean() - ref["fp16"]["val"].mean())
    excess_qat = float(qat["val"].mean() - ref["fp16"]["val"].mean())
    t_q = qat["test"]
    return {
        "env": env_info(), "data": data_info, "codec": args.codec, "scope": args.scope, "n_proj": len(stes),
        "quant_linear_MB": q_bytes / 1e6, "steps": n_steps, "batch": args.batch, "seq": args.seq,
        "train_tokens": n_steps * tps, "lr": args.lr, "lr_end": args.lr_end, "clip": args.clip, "seed": args.seed,
        "train_s": train_s, "train_tok_per_s": n_steps * tps / train_s, "best_step": best["step"],
        "curve": curve,
        "results": {"fp16": table(ref["fp16"]), "mlx4_ptq": table(ref["mlx4_ptq"]),
                    f"{args.codec}_ptq": table(ref["ptq"]), f"{args.codec}_qat": table(qat)},
        "val_pct_excess_recovered": 100 * (excess_ptq - excess_qat) / excess_ptq if excess_ptq > 0 else None,
        "test_ci95_8block": {
            "qat_minus_mlx4_ptq": block_ci(t_q, ref["mlx4_ptq"]["test"]),
            "qat_minus_fp16": block_ci(t_q, ref["fp16"]["test"]),
            "qat_minus_ptq": block_ci(t_q, ref["ptq"]["test"]),
        },
        "test_chunk_nll": {"fp16": ref["fp16"]["test"].tolist(), "mlx4_ptq": ref["mlx4_ptq"]["test"].tolist(),
                           "ptq": ref["ptq"]["test"].tolist(), "qat": t_q.tolist()},
        "export": export,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["kernels", "ppl", "speed", "qat"])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--layer", type=int, default=15)
    ap.add_argument("--inner", type=int, default=50)
    ap.add_argument("--codecs", nargs="+", default=None, help="ppl: fp16 mlx4 t128 res128; speed: t128 res128 mlx4")
    ap.add_argument("--backends", nargs="+", default=["mlx", "numpy"], help="speed mode STE quantizer backends")
    ap.add_argument("--codec", choices=["t128", "res128", "mlx4"], default="res128")
    ap.add_argument("--scope", choices=["mlp", "all"], default="all")
    ap.add_argument("--qat-blocks", type=int, default=None, help="last N blocks (default: all 30)")
    ap.add_argument("--tokens", type=int, default=1 << 20, help="QAT training token budget")
    ap.add_argument("--steps", type=int, default=32, help="speed mode timed steps")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-end", type=float, default=1e-5)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-tokens", type=int, default=16384)
    ap.add_argument("--eval-every", type=int, default=1 << 18, help="val eval interval in training tokens")
    ap.add_argument("--offdomain", type=Path, default=Path("/tmp/bitai_corpus.txt"))
    ap.add_argument("--offdomain-tokens", type=int, default=16384)
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--manifest", type=Path)
    args = ap.parse_args()
    if args.codecs is None:
        args.codecs = ["fp16", "mlx4", "t128", "res128"] if args.mode == "ppl" else ["res128", "t128", "mlx4"]
    res = {"kernels": cmd_kernels, "ppl": cmd_ppl, "speed": cmd_speed, "qat": cmd_qat}[args.mode](args)
    text = json.dumps(res, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text)


if __name__ == "__main__":
    main()
