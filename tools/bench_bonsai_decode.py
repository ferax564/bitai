#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0

"""Packed Bonsai T128 / CompactRes128 Metal decode benchmarks (Round 2, Agent B).

Subcommands:
  large-shapes  Seeded synthetic Qwen3-1.7B / Qwen3-4B / 4096x12288 projections, B=1 & B=32:
                FP16 matmul vs MLX 4-bit g64 vs fused T128 / CompactRes128 kernels (+ rel L2 parity).
  decode        Real SmolLM2-135M: 210/210 packed-projection gate, |dNLL| gate vs fake-quant dense,
                then interleaved batch-1 greedy KV-cache decode (FP16, MLX4 g64, packed T128, packed Res128).
  all           Both.

Run: .venv-mlx/bin/python tools/bench_bonsai_decode.py all --out /tmp/r2_metal_decode.json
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
from mlx.utils import tree_flatten  # noqa: E402

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
DATA_REPO = "Salesforce/wikitext"
DATA_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
CTX = 512
T_975 = {6: 2.4469}  # two-sided 95% Student t, df = repeats - 1

LARGE_SHAPES = [
    ("Qwen3-1.7B up/gate", 6144, 2048), ("Qwen3-1.7B down", 2048, 6144),
    ("Qwen3-4B up/gate", 9728, 2560), ("Qwen3-4B down", 2560, 9728),
    ("stress up", 12288, 4096), ("stress down", 4096, 12288),
]


def env_info() -> dict:
    return {"python": sys.version.split()[0], "mlx": version("mlx"), "mlx_lm": version("mlx-lm"),
            "numpy": np.__version__, "device": mx.device_info().get("device_name", str(mx.default_device())),
            "model": REPO, "model_revision": REV, "dataset": DATA_REPO, "dataset_revision": DATA_REV}


# ----------------------------------------------------------------------------- timing


def time_ms(fn, inner: int = 50, repeats: int = 7, warmup: int = 3) -> list[float]:
    """Per-call ms for each repeat: `inner` independent calls evaluated together, synchronized."""
    for _ in range(warmup):
        mx.eval(fn())
    ts = []
    for _ in range(repeats):
        mx.synchronize()
        t0 = time.perf_counter()
        mx.eval([fn() for _ in range(inner)])
        mx.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3 / inner)
    return ts


_EMPTY = None


def empty_kernel_floor_ms(repeats: int = 7) -> float:
    global _EMPTY
    if _EMPTY is None:
        _EMPTY = mx.fast.metal_kernel(name="bonsai_empty", input_names=["x"], output_names=["out"],
                                      source="if (thread_position_in_grid.x == 0) { out[0] = x[0]; }")
    x = mx.zeros((1,), dtype=mx.float32)
    fn = lambda: _EMPTY(inputs=[x], grid=(32, 1, 1), threadgroup=(32, 1, 1),  # noqa: E731
                        output_shapes=[(1,)], output_dtypes=[mx.float32])[0]
    return statistics.median(time_ms(fn, repeats=repeats))


def rel_l2(a, b) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def paired_ratio(num: list[float], den: list[float]) -> dict:
    """Geometric-mean ratio num/den over paired repeats with a 95% t CI on log ratios."""
    lr = np.log(np.asarray(num) / np.asarray(den))
    n = lr.size
    m, sd = float(lr.mean()), float(lr.std(ddof=1)) if n > 1 else 0.0
    h = T_975.get(n - 1, 1.96) * sd / math.sqrt(n)
    return {"ratio": math.exp(m), "lo95": math.exp(m - h), "hi95": math.exp(m + h),
            "median_ratio": float(np.median(np.asarray(num) / np.asarray(den)))}


# ----------------------------------------------------------------------------- large shapes


def cmd_large_shapes(args) -> dict:
    floor = empty_kernel_floor_ms()
    rows = []
    for label, out_f, in_f in LARGE_SHAPES:
        rng = np.random.default_rng(1000 + out_f + in_f)
        w = (rng.standard_normal((out_f, in_f)) * 0.02).astype(np.float32)  # SYNTHETIC seeded weights
        t0 = time.perf_counter()
        p1, s1 = bonsai.pack_ternary_g128(w)
        p2, s2 = bonsai.pack_compact_res128(w)
        pack_s = time.perf_counter() - t0
        rec = {"t128": bonsai.unpack_ternary_g128(p1, s1)[:, :in_f], "res128": bonsai.unpack_compact_res128(p2, s2)[:, :in_f]}
        cm1, cm2 = (tuple(map(mx.array, bonsai.to_colmajor_layout(p, s))) for p, s in ((p1, s1), (p2, s2)))
        mp1, ms1, mp2, ms2 = map(mx.array, (p1, s1, p2, s2))
        w16 = mx.array(w).astype(mx.float16)
        q4 = nn.QuantizedLinear(in_f, out_f, bias=False, group_size=64, bits=4)
        q4.weight, q4.scales, q4.biases = mx.quantize(w16, group_size=64, bits=4)
        mx.eval(w16, q4.parameters(), *cm1, *cm2, mp1, ms1, mp2, ms2)
        nbytes = {"fp16": w16.nbytes, "mlx4_g64": q4.weight.nbytes + q4.scales.nbytes + q4.biases.nbytes,
                  "t128": bonsai.packed_nbytes(p1, s1), "res128": bonsai.packed_nbytes(p2, s2)}
        for batch in (1, 32):
            x32 = rng.standard_normal((batch, in_f)).astype(np.float32)
            x = mx.array(x32).astype(mx.float16)
            xr = bonsai.wht128_prerotate(x, mx=mx)
            mx.eval(xr)
            fns = {
                "fp16": lambda: x @ w16.T,
                "mlx4_g64": lambda: q4(x),
                "t128_row": lambda: bonsai.fused_wht128_ternary_g128_matvec(x, mp1, ms1, mx=mx),
                "t128_cm": lambda: bonsai.cm_ternary_g128_matmul(x, *cm1, mx=mx),
                "t128_cm_prerot": lambda: bonsai.cm_ternary_g128_matmul(xr, *cm1, prerot=True, mx=mx),
                "wht_prerotate": lambda: bonsai.wht128_prerotate(x, mx=mx),
                "res128_row": lambda: bonsai.fused_wht128_ternary_g128_matvec(x, mp2, ms2, mx=mx),
                "res128_cm": lambda: bonsai.cm_ternary_g128_matmul(x, *cm2, mx=mx),
            }
            parity = {}
            xm = mx.array(x32)
            for name, codec, y in (
                ("t128_row", "t128", bonsai.fused_wht128_ternary_g128_matvec(xm, mp1, ms1, mx=mx)),
                ("t128_cm", "t128", bonsai.cm_ternary_g128_matmul(xm, *cm1, mx=mx)),
                ("t128_cm_prerot", "t128", bonsai.cm_ternary_g128_matmul(bonsai.wht128_prerotate(xm, mx=mx), *cm1,
                                                                         prerot=True, mx=mx)),
                ("res128_row", "res128", bonsai.fused_wht128_ternary_g128_matvec(xm, mp2, ms2, mx=mx)),
                ("res128_cm", "res128", bonsai.cm_ternary_g128_matmul(xm, *cm2, mx=mx)),
            ):
                parity[name] = rel_l2(np.asarray(y), x32 @ rec[codec].T)
            # interleave repeats across backends so drift/contention hits all equally
            per = {k: [] for k in fns}
            for _ in range(args.repeats):
                for k, fn in fns.items():
                    per[k].extend(time_ms(fn, repeats=1, warmup=1))
            med = {k: statistics.median(v) for k, v in per.items()}
            row = {"label": label, "shape": [out_f, in_f], "batch": batch, "median_ms": med, "rel_l2": parity,
                   "bytes": nbytes, "pack_s": pack_s,
                   "ratio_vs_mlx4": {k: v / med["mlx4_g64"] for k, v in med.items()},
                   "ratio_vs_fp16": {k: v / med["fp16"] for k, v in med.items()},
                   "paired_vs_mlx4": {k: paired_ratio(per[k], per["mlx4_g64"]) for k in fns}}
            rows.append(row)
            print(f"[large] {label:20s} {out_f}x{in_f} B={batch:2d} " +
                  " ".join(f"{k}={v:.4f}" for k, v in med.items()) +
                  f" | relL2 max={max(parity.values()):.2e}", flush=True)
    # Fable gate: best T128 fused kernel (in-kernel WHT, real use) <= 0.8x MLX4 at B=1
    gate = []
    for r in rows:
        if r["batch"] != 1:
            continue
        best = min(("t128_row", "t128_cm"), key=lambda k: r["median_ms"][k])
        gate.append({"label": r["label"], "shape": r["shape"], "best": best,
                     "ratio_vs_mlx4": r["ratio_vs_mlx4"][best], "pass_le_0.8": r["ratio_vs_mlx4"][best] <= 0.8})
    return {"launch_floor_ms": floor, "rows": rows, "fable_big_shape_gate": gate,
            "parity_all_le_0.002": all(v <= 0.002 for r in rows for v in r["rel_l2"].values())}


# ----------------------------------------------------------------------------- SmolLM2 decode


def load_model():
    from huggingface_hub import snapshot_download
    from mlx_lm import load

    path = snapshot_download(REPO, revision=REV, allow_patterns=["*.json", "*.safetensors", "*.txt"])
    model, tok = load(path)
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    return model, tok


def wiki_tokens(tok, split: str = "test") -> np.ndarray:
    from datasets import load_dataset

    ds = load_dataset(DATA_REPO, "wikitext-2-raw-v1", split=split, revision=DATA_REV)
    return np.asarray(tok.encode("\n\n".join(ds["text"])), dtype=np.int32)


def chunk_nll(model, tokens: np.ndarray, n_chunks: int = 8, batch: int = 4) -> np.ndarray:
    idx = np.arange(n_chunks)[:, None] * CTX + np.arange(CTX + 1)[None, :]
    seqs = tokens[idx]
    out = []
    for i in range(0, n_chunks, batch):
        s = mx.array(seqs[i:i + batch])
        logits = model(s[:, :-1]).astype(mx.float32)
        nll = nn.losses.cross_entropy(logits, s[:, 1:], reduction="none")
        mx.eval(nll)
        out.append(np.asarray(nll))
    return np.concatenate(out).reshape(-1)  # per-token NLL, n_chunks * 512


def packed_weights_for(model, codec: str, cache_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """PTQ-pack the 210 block projections once; cached as .npz keyed by model revision + codec."""
    path = cache_dir / f"r2b_smollm2_{REV[:12]}_{codec}_ptq.npz"
    if path.exists():
        d = np.load(path)
        return {k[:-7]: (d[k], d[k[:-7] + ".scales"]) for k in d.files if k.endswith(".packed")}
    out, arrays = {}, {}
    for i, layer in enumerate(model.model.layers):
        for parent, nm in bonsai.BLOCK_PROJECTIONS:
            name = f"model.layers.{i}.{parent}.{nm}"
            w = np.asarray(getattr(getattr(layer, parent), nm).weight.astype(mx.float32))
            p, s = bonsai.pack_for_codec(w, codec)
            out[name] = (p, s)
            arrays[name + ".packed"], arrays[name + ".scales"] = p, s
    np.savez(path, **arrays)
    return out


def set_fake_quant(model, pw: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    for i, layer in enumerate(model.model.layers):
        for parent, nm in bonsai.BLOCK_PROJECTIONS:
            lin = getattr(getattr(layer, parent), nm)
            p, s = pw[f"model.layers.{i}.{parent}.{nm}"]
            lin.weight = mx.array(bonsai.unpack_for_codec(p, s)[:, :lin.weight.shape[1]]).astype(mx.float16)
    mx.eval(model.parameters())


def packed_modules(model) -> list[tuple[str, object]]:
    return [(n, m) for n, m in model.named_modules() if isinstance(m, bonsai.PackedBonsaiLinear)]


def audit_packed(model) -> dict:
    """Count replaced projections and assert no dense shadow weight remains for any of them."""
    mods = packed_modules(model)
    proj_names, replaced = set(), set()
    for i, layer in enumerate(model.model.layers):
        for p, n in bonsai.BLOCK_PROJECTIONS:
            proj_names.add(f"model.layers.{i}.{p}.{n}")
            if isinstance(getattr(getattr(layer, p), n), (bonsai.PackedBonsaiLinear, bonsai.SharedInputSlice)):
                replaced.add(f"model.layers.{i}.{p}.{n}")
    params = dict(tree_flatten(model.parameters()))
    under = [k for k in params if any(k.startswith(pn + ".") for pn in proj_names)]
    shadow = [k for k in under if not (k.endswith(".words") or k.endswith(".scales"))
              or params[k].dtype not in (mx.uint8, mx.uint32, mx.float16)]
    return {"n_replaced_projections": len(replaced), "n_block_projections": len(proj_names),
            "n_packed_kernel_modules": len(mods), "all_replaced": replaced == proj_names,
            "dense_shadow_params": shadow, "n_packed_param_arrays": len(under),
            "packed_linear_MB": sum(m.packed_bytes for _, m in mods) / 1e6,
            "resident_weight_MB": sum(v.nbytes for v in params.values()) / 1e6,
            "layouts": sorted({m.layout for _, m in mods})}


def resident_MB(model) -> float:
    return sum(v.nbytes for _, v in tree_flatten(model.parameters())) / 1e6


def decode_once(model, prompt: np.ndarray, n_gen: int) -> dict:
    from mlx_lm.models.cache import make_prompt_cache

    cache = make_prompt_cache(model)
    active0 = mx.get_active_memory()
    mx.reset_peak_memory()
    mx.synchronize()
    t0 = time.perf_counter()
    logits = model(mx.array(prompt)[None], cache=cache)
    y = mx.argmax(logits[0, -1])
    mx.eval(y)
    t1 = time.perf_counter()
    toks = [int(y.item())]
    for _ in range(n_gen):
        logits = model(y.reshape(1, 1), cache=cache)
        y = mx.argmax(logits[0, -1])
        mx.eval(y)  # every step depends on the previous token: full sync per step
        toks.append(int(y.item()))
    mx.synchronize()
    t2 = time.perf_counter()
    return {"prefill_ms": (t1 - t0) * 1e3, "decode_tok_s": n_gen / (t2 - t1),
            "peak_MB": mx.get_peak_memory() / 1e6, "peak_minus_active_MB": (mx.get_peak_memory() - active0) / 1e6,
            "tokens": toks}


def cmd_decode(args) -> dict:
    cache_dir = Path(args.cache_dir)
    base, tok = load_model()
    tokens = wiki_tokens(tok, "test")
    man = None
    if args.checkpoint:
        man, ckpt_pw = bonsai.load_packed_manifest(args.checkpoint)
        ckpt_codec = {"t128_ternary_g128": "t128", "compact_res128": "res128"}[man["codec"]]
    pw = {}
    for codec in ("t128", "res128"):
        pw[codec] = ckpt_pw if man is not None and ckpt_codec == codec else packed_weights_for(base, codec, cache_dir)

    # --- correctness gate: packed Metal vs reconstructed-dense fake-quant of the SAME weights
    gate = {}
    packed_models = {}
    for codec in ("t128", "res128"):
        fq, _ = load_model()
        set_fake_quant(fq, pw[codec])
        pk, _ = load_model()
        conv = bonsai.convert_model_to_packed_bonsai(pk, codec, packed_weights=pw[codec])
        audit = audit_packed(pk)
        assert conv["n_replaced"] == 210 and audit["n_packed_kernel_modules"] == 210 and audit["all_replaced"], audit
        assert not audit["dense_shadow_params"], audit["dense_shadow_params"]
        nll_fq = chunk_nll(fq, tokens)
        for _, m in packed_modules(pk):  # force the real packed decode kernels for every row
            m.prefill_min_rows = 1 << 30
        nll_kernel = chunk_nll(pk, tokens)
        for _, m in packed_modules(pk):
            m.prefill_min_rows = bonsai.PREFILL_MIN_ROWS
        nll_dequant = chunk_nll(pk, tokens)
        d_k = float(nll_kernel.mean() - nll_fq.mean())
        d_d = float(nll_dequant.mean() - nll_fq.mean())
        gate[codec] = {"conversion": conv, "audit": audit, "n_tokens": int(nll_fq.size),
                       "fakequant_mean_nll": float(nll_fq.mean()), "packed_kernel_mean_nll": float(nll_kernel.mean()),
                       "packed_prefill_dequant_mean_nll": float(nll_dequant.mean()),
                       "delta_nll_kernel": d_k, "delta_nll_dequant": d_d,
                       "pass_abs_delta_le_0.01": abs(d_k) <= 0.01 and abs(d_d) <= 0.01,
                       "source": "checkpoint" if man is not None and ckpt_codec == codec else "ptq"}
        print(f"[gate] {codec}: 210/210 packed, 0 dense shadows, resident {audit['resident_weight_MB']:.1f} MB, "
              f"fq NLL {nll_fq.mean():.5f}, packed-kernel {nll_kernel.mean():.5f} (d={d_k:+.5f}), "
              f"packed-dequant {nll_dequant.mean():.5f} (d={d_d:+.5f})", flush=True)
        del fq
        packed_models[codec] = pk
    fp16 = base
    mlx4, _ = load_model()
    nn.quantize(mlx4, group_size=64, bits=4)
    mx.eval(mlx4.parameters())
    backends = {"fp16": fp16, "mlx4_g64": mlx4, "packed_t128": packed_models["t128"],
                "packed_res128": packed_models["res128"]}
    fused_audit = {}
    for codec in ("t128", "res128"):  # same packed bytes, q/k/v and gate/up share one launch each
        fm, _ = load_model()
        conv = bonsai.convert_model_to_packed_bonsai(fm, codec, packed_weights=pw[codec], fuse_shared_input=True)
        fused_audit[codec] = audit_packed(fm)
        assert conv["n_replaced"] == 210 and fused_audit[codec]["all_replaced"], fused_audit[codec]
        assert not fused_audit[codec]["dense_shadow_params"], fused_audit[codec]["dense_shadow_params"]
        backends[f"packed_{codec}_fused"] = fm
    resident = {k: resident_MB(m) for k, m in backends.items()}
    linear_MB = {"packed_t128": gate["t128"]["audit"]["packed_linear_MB"],
                 "packed_res128": gate["res128"]["audit"]["packed_linear_MB"],
                 "packed_t128_fused": fused_audit["t128"]["packed_linear_MB"],
                 "packed_res128_fused": fused_audit["res128"]["packed_linear_MB"]}
    blk = lambda m: sum(v.nbytes for k, v in tree_flatten(m.parameters()) if ".layers." in k and "_proj" in k) / 1e6  # noqa: E731
    linear_MB["fp16"], linear_MB["mlx4_g64"] = blk(fp16), blk(mlx4)

    # --- interleaved decode benchmark
    results = {}
    start = 200_000
    for plen in args.prompt_lens:
        prompt = tokens[start:start + plen]
        for m in backends.values():  # warm kernels and allocator for this prompt length
            decode_once(m, prompt, 8)
        runs = {k: [] for k in backends}
        for rep in range(args.repeats):
            order = list(backends) if rep % 2 == 0 else list(reversed(backends))
            for k in order:
                runs[k].append(decode_once(backends[k], prompt, args.gen))
        row = {}
        for k, rs in runs.items():
            tps = [r["decode_tok_s"] for r in rs]
            row[k] = {"median_decode_tok_s": statistics.median(tps), "decode_tok_s": tps,
                      "median_prefill_ms": statistics.median(r["prefill_ms"] for r in rs),
                      "peak_MB": max(r["peak_MB"] for r in rs),
                      "peak_minus_active_MB": max(r["peak_minus_active_MB"] for r in rs),
                      "resident_weight_MB": resident[k], "block_linear_MB": linear_MB[k],
                      "paired_vs_mlx4": paired_ratio(tps, [r["decode_tok_s"] for r in runs["mlx4_g64"]]),
                      "paired_vs_fp16": paired_ratio(tps, [r["decode_tok_s"] for r in runs["fp16"]]),
                      "greedy_tokens_first_run": rs[0]["tokens"][:16]}
            print(f"[decode] prompt={plen} {k:14s} prefill {row[k]['median_prefill_ms']:7.2f} ms  "
                  f"decode {row[k]['median_decode_tok_s']:7.1f} tok/s  "
                  f"x mlx4 {row[k]['paired_vs_mlx4']['ratio']:.3f} [{row[k]['paired_vs_mlx4']['lo95']:.3f},"
                  f"{row[k]['paired_vs_mlx4']['hi95']:.3f}]  resident {resident[k]:.1f} MB  peak {row[k]['peak_MB']:.0f} MB",
                  flush=True)
        results[str(plen)] = row
    astra = {}
    for k in ("packed_t128", "packed_res128", "packed_t128_fused", "packed_res128_fused"):
        per_len = {pl: {"median_ratio_vs_mlx4": results[pl][k]["median_decode_tok_s"] / results[pl]["mlx4_g64"]["median_decode_tok_s"],
                        "paired_lo95": results[pl][k]["paired_vs_mlx4"]["lo95"]} for pl in results}
        astra[k] = {"per_prompt": per_len,
                    "pass": all(v["median_ratio_vs_mlx4"] >= 1.10 and v["paired_lo95"] > 1.0 for v in per_len.values())}
    return {"correctness_gate": gate, "fused_audit": fused_audit, "decode": results, "astra_decode_gate": astra,
            "gen_tokens": args.gen, "repeats": args.repeats, "checkpoint_manifest": args.checkpoint}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["large-shapes", "decode", "all"])
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--gen", type=int, default=128, help="dependent decode steps per run")
    ap.add_argument("--prompt-lens", type=int, nargs="+", default=[128, 512])
    ap.add_argument("--checkpoint", default=None, help="Agent-A manifest JSON (its .npz path is read from it)")
    ap.add_argument("--cache-dir", default="/tmp")
    ap.add_argument("--out", default=None, help="write JSON results here")
    args = ap.parse_args()
    res = {"env": env_info(), "mode": args.mode}
    if args.mode in ("large-shapes", "all"):
        res["large_shapes"] = cmd_large_shapes(args)
    if args.mode in ("decode", "all"):
        res["decode"] = cmd_decode(args)
    text = json.dumps(res, indent=2, default=float)
    if args.out:
        Path(args.out).write_text(text)
        print(f"wrote {args.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
