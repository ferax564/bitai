#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bet 3 — 1-bit Hadamard XNOR prefilter attention on real LLMs (zero training).

Sub-commands (combine freely):
  --self-test   WHT orthogonality, Metal popcount(xnor) bit-exactness, dense == full-k sparse
  --gate0       decode latency breakdown (total vs attention) at L in {512,2048,4096,8192}
  --gate1       attention-mass capture + end-to-end PPL of Hamming top-k sparse attention
  --kernel      Metal popcount(xnor) scorer vs FP16 Q@K^T (+ end-to-end prefilter pipeline)

Sparse attention is simulated inside prefill by monkeypatching mlx_lm's
`scaled_dot_product_attention`: score every causal key with the 1-bit code
(sign(Qc).sign(Kc) == 2*popcount(xnor)-D, exact integer identity), keep top-k
(+ optional 4 sinks + 32 local), then exact softmax/V over the kept set only.
Only small cached models are ever loaded (SmolLM2-135M, Qwen2.5-3B-4bit).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import resource
import sys
import time

import numpy as np
import mlx.core as mx

SMOL = "HuggingFaceTB/SmolLM2-135M"
QWEN = "mlx-community/Qwen2.5-3B-Instruct-4bit"
ALLOWED = {SMOL, QWEN}
N_SINK, N_LOCAL = 4, 32
VARIANTS = ("raw", "wht", "cwht", "cwhtg", "2bit")
KS = (32, 64, 128, 256)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

mx.set_cache_limit(512 << 20)


def rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30  # macOS: bytes


def mem_report() -> dict:
    return {"peak_rss_gb": round(rss_gb(), 3), "mlx_peak_gb": round(mx.get_peak_memory() / 2**30, 3)}


def guard_mem(tag: str, limit_gb: float = 4.0) -> None:
    m = max(rss_gb(), mx.get_peak_memory() / 2**30)
    if m > limit_gb:
        raise SystemExit(f"[{tag}] memory {m:.2f} GB > {limit_gb} GB safety limit — abort")


# ----------------------------------------------------------------------------- WHT
def hadamard(d: int) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < d:
        h = np.block([[h, h], [h, -h]])
    assert h.shape[0] == d, "head_dim must be a power of two"
    return h / math.sqrt(d)


def fwht_add_only(x: np.ndarray) -> np.ndarray:
    """Unnormalized butterfly WHT: only adds/subs (normalisation irrelevant for sign())."""
    x = np.array(x, dtype=np.float64)
    d, h = x.shape[-1], 1
    while h < d:
        x = x.reshape(*x.shape[:-1], d // (2 * h), 2, h)
        a, b = x[..., 0, :].copy(), x[..., 1, :].copy()
        x[..., 0, :], x[..., 1, :] = a + b, a - b
        x = x.reshape(*x.shape[:-3], d)
        h *= 2
    return x


_H_CACHE: dict[int, mx.array] = {}


def H_mx(d: int) -> mx.array:
    if d not in _H_CACHE:
        _H_CACHE[d] = mx.array(hadamard(d))
    return _H_CACHE[d]


def sgn(x: mx.array) -> mx.array:
    return mx.where(x >= 0, 1.0, -1.0)


def quant2(x: mx.array) -> mx.array:
    # 4-level Lloyd-Max for Gaussian: thresholds 0, +-0.98 sigma; levels +-0.45, +-1.51 sigma
    s = mx.sqrt(mx.mean(x * x, axis=-1, keepdims=True)) + 1e-6
    a = mx.abs(x) / s
    return mx.where(x >= 0, 1.0, -1.0) * mx.where(a > 0.98, 1.51, 0.45)


def encode(q: mx.array, k: mx.array, variant: str) -> tuple[mx.array, mx.array]:
    """q:(B,H,Lq,D) k:(B,H,L,D) float32 -> code vectors whose dot product is the prefilter score."""
    if variant == "raw":
        return sgn(q), sgn(k)
    H = H_mx(q.shape[-1])
    if variant == "wht":
        return sgn(q @ H), sgn(k @ H)
    # running (causal, write-time) per-head channel mean: q.(k-mu) = q.k - q.mu keeps per-query order
    if variant == "cwhtg":  # context-global mean (constant over keys -> exact order kept); upper bound
        return sgn(q @ H), sgn((k - mx.mean(k, axis=2, keepdims=True)) @ H)
    cnt = mx.arange(1, k.shape[2] + 1, dtype=mx.float32)[None, None, :, None]
    kc = k - mx.cumsum(k, axis=2) / cnt
    if variant == "cwht":
        return sgn(q @ H), sgn(kc @ H)
    if variant == "2bit":
        return quant2(q @ H), quant2(kc @ H)
    raise ValueError(variant)


# ----------------------------------------------------------------------------- sparse SDPA patch
class State:
    mode = "dense"  # dense | sparse | mass
    variant = "cwht"
    k = 64
    guard = True
    ks = KS
    tail_from = 0.5  # mass is averaged over queries i >= tail_from * L
    mass_acc: dict = {}  # (layer, guard, k) -> np sum per head ; counts in mass_cnt
    mass_cnt: dict = {}
    layer = 0


_ORIG_SDPA = None


def _chunk(Hq: int, L: int) -> int:
    return max(16, min(L, (16 << 20) // max(1, Hq * L)))  # ~64 MB fp32 per (H,C,L) slab (8K Qwen < 4 GB)


def sparse_sdpa(queries, keys, values, cache, scale, mask, sinks=None):
    B, Hq, L, D = queries.shape
    if State.mode == "dense" or L == 1 or keys.shape[2] != L:
        return _ORIG_SDPA(queries, keys, values, cache, scale=scale, mask=mask, sinks=sinks)
    assert B == 1 and sinks is None
    G = Hq // keys.shape[1]
    q = queries.astype(mx.float32)
    k = mx.repeat(keys.astype(mx.float32), G, axis=1)
    v = mx.repeat(values.astype(mx.float32), G, axis=1)
    qc, kc = encode(q, k, State.variant)
    mx.eval(qc, kc, k, v)
    lay = State.layer
    State.layer += 1
    j = mx.arange(L)[None, None, None, :]
    eps = j.astype(mx.float32) / (10.0 * L)  # tie-break toward recent keys (< 0.1 < 1 score step)
    outs = []
    C = _chunk(Hq, L)
    tail = int(State.tail_from * L)
    for s in range(0, L, C):
        e = min(L, s + C)
        i = mx.arange(s, e)[None, None, :, None]
        causal = j <= i
        exact = mx.where(causal, (q[:, :, s:e] * scale) @ k.swapaxes(-1, -2), -mx.inf)
        ham = mx.where(causal, qc[:, :, s:e] @ kc.swapaxes(-1, -2) + eps, -mx.inf)
        gmask = causal & ((j < N_SINK) | (i - j < N_LOCAL))
        hamg = mx.where(gmask, 1e9, ham)
        if State.mode == "sparse":
            hs = hamg if State.guard else ham
            budget = min(L, State.k + (N_SINK + N_LOCAL if State.guard else 0))
            thr = mx.min(mx.topk(hs, budget, axis=-1), axis=-1, keepdims=True)
            sel = (hs >= thr) & causal
            p = mx.softmax(mx.where(sel, exact, -mx.inf), axis=-1)
        else:  # mass: dense output, record captured softmax mass for every k / guard
            p = mx.softmax(exact, axis=-1)
            if e > tail:
                lo = max(0, tail - s)
                kmax = min(L, max(State.ks) + N_SINK + N_LOCAL)
                for g, hs in ((True, hamg), (False, ham)):
                    top = mx.sort(mx.topk(hs[:, :, lo:], kmax, axis=-1), axis=-1)
                    pt = p[:, :, lo:]
                    for kk in State.ks:
                        b = min(kmax, kk + (N_SINK + N_LOCAL if g else 0))
                        thr = top[..., kmax - b: kmax - b + 1]
                        m = mx.sum(mx.where(hs[:, :, lo:] >= thr, pt, 0.0), axis=-1)  # (1,H,c)
                        m = np.array(mx.sum(m, axis=-1)[0])
                        key = (lay, g, kk)
                        State.mass_acc[key] = State.mass_acc.get(key, 0) + m
                        State.mass_cnt[key] = State.mass_cnt.get(key, 0) + (e - s - lo)
        o = p @ v
        mx.eval(o)
        outs.append(o)
    return mx.concatenate(outs, axis=2).astype(queries.dtype)


def install_patch() -> None:
    global _ORIG_SDPA
    import mlx_lm.models.base as base
    import mlx_lm.models.llama as llama
    import mlx_lm.models.qwen2 as qwen2

    if _ORIG_SDPA is None:
        _ORIG_SDPA = base.scaled_dot_product_attention
    llama.scaled_dot_product_attention = sparse_sdpa
    qwen2.scaled_dot_product_attention = sparse_sdpa


# ----------------------------------------------------------------------------- model + text
def load_model(name: str):
    assert name in ALLOWED, f"model {name} not in allow-list"
    from mlx_lm import load

    model, tok = load(name)
    return model, tok


def corpus_ids(tok, n: int) -> list[int]:
    files = sorted(glob.glob(os.path.join(ROOT, "docs", "**", "*.md"), recursive=True))
    text = "\n\n".join(open(f, encoding="utf-8", errors="ignore").read() for f in files)
    ids = tok.encode(text)
    assert len(ids) >= n, f"corpus too short: {len(ids)} < {n}"
    return ids[:n]


def nll_tokens(model, ids: list[int]) -> np.ndarray:
    """Per-token NLL (nats) of ids[1:] given prefix; lm_head applied in chunks (no L x V blowup)."""
    State.layer = 0
    x = mx.array(ids)[None]
    h = model.model(x)
    mx.eval(h)
    tgt = mx.array(ids[1:])
    out = []
    for s in range(0, len(ids) - 1, 512):
        hs = h[:, s: min(len(ids) - 1, s + 512)]
        if model.args.tie_word_embeddings:
            lg = model.model.embed_tokens.as_linear(hs)
        else:
            lg = model.lm_head(hs)
        lg = lg[0].astype(mx.float32)
        t = tgt[s: s + lg.shape[0]]
        nll = mx.logsumexp(lg, axis=-1) - mx.take_along_axis(lg, t[:, None], axis=-1)[:, 0]
        mx.eval(nll)
        out.append(np.array(nll))
    return np.concatenate(out)


# ----------------------------------------------------------------------------- gate 0
def time_sdpa(Hq, Hk, D, L, n_layers, dtype, iters=10) -> float:
    q = mx.random.normal((1, Hq, 1, D)).astype(dtype)
    ks = [mx.random.normal((1, Hk, L, D)).astype(dtype) for _ in range(n_layers)]
    vs = [mx.random.normal((1, Hk, L, D)).astype(dtype) for _ in range(n_layers)]
    mx.eval(q, ks, vs)
    sc = D ** -0.5
    f = lambda: mx.eval([mx.fast.scaled_dot_product_attention(q, ks[i], vs[i], scale=sc) for i in range(n_layers)])
    f()
    t = time.perf_counter()
    for _ in range(iters):
        f()
    dt = (time.perf_counter() - t) / iters
    del ks, vs
    mx.clear_cache()
    return dt


def gate0(name: str, Ls=(512, 2048, 4096, 8192), steps=24) -> dict:
    from mlx_lm.models.cache import make_prompt_cache

    install_patch()
    State.mode = "dense"
    model, tok = load_model(name)
    a = model.args
    Hq, Hk, nl = a.num_attention_heads, a.num_key_value_heads, a.num_hidden_layers
    D = getattr(a, "head_dim", None) or a.hidden_size // Hq
    wbytes = sum(v.nbytes for _, v in __import__("mlx.utils", fromlist=["tree_flatten"]).tree_flatten(model.parameters()))
    dtype = model.model.embed_tokens(mx.array([[0]])).dtype
    ids = corpus_ids(tok, max(Ls) + 64)
    rows = []
    for L in (32,) + tuple(Ls):
        cache = make_prompt_cache(model)
        for s in range(0, L, 512):
            model(mx.array(ids[s: min(L, s + 512)])[None], cache=cache)
            mx.eval([c.state for c in cache])
        y = mx.array([[ids[L]]])
        for _ in range(3):
            mx.eval(model(y, cache=cache))
        t = time.perf_counter()
        for _ in range(steps):
            lg = model(y, cache=cache)
            mx.eval(lg)
        tot = (time.perf_counter() - t) / steps * 1e3
        del cache
        mx.clear_cache()
        att = time_sdpa(Hq, Hk, D, L, nl, dtype) * 1e3
        kv = 2 * nl * Hk * D * L * 2
        rows.append({"L": L, "decode_ms": round(tot, 3), "attn_sdpa_ms": round(att, 3),
                     "attn_share_sdpa": round(att / tot, 4), "kv_cache_MB": round(kv / 2**20, 1),
                     "kv_over_weights": round(kv / wbytes, 4)})
        guard_mem("gate0")
        print(json.dumps(rows[-1]), flush=True)
    base = rows[0]["decode_ms"]
    for r in rows[1:]:
        r["delta_vs_L32_ms"] = round(r["decode_ms"] - base, 3)
        r["attn_share_delta"] = round(max(0.0, r["decode_ms"] - base + rows[0]["attn_sdpa_ms"]) / r["decode_ms"], 4)
        r["non_attn_ms"] = round(r["decode_ms"] - r["attn_sdpa_ms"], 3)
    # linear model: attn(L) = slope*L (fit on SDPA timings), other = mean(non-attn) -> crossover L*
    Lv = np.array([r["L"] for r in rows[1:]], float)
    av = np.array([r["attn_sdpa_ms"] for r in rows[1:]])
    slope = float((Lv @ av) / (Lv @ Lv))
    other = float(np.mean([r["non_attn_ms"] for r in rows[1:]]))
    cross = {f"L_star_{int(f*100)}pct": int(f / (1 - f) * other / slope) for f in (0.15, 0.5)}
    res = {"model": name, "Hq": Hq, "Hk": Hk, "head_dim": D, "layers": nl,
           "weight_MB": round(wbytes / 2**20, 1), "kv_bytes_per_token": 2 * nl * Hk * D * 2,
           "rows": rows, "attn_ms_per_1k_tokens": round(slope * 1e3, 4), "non_attn_ms": round(other, 3),
           **cross, **mem_report()}
    del model
    mx.clear_cache()
    return res


# ----------------------------------------------------------------------------- gate 1
def gate1(name: str, Ls, variants=VARIANTS, ks=KS, ppl_pure_ks=(64, 128)) -> list[dict]:
    install_patch()
    model, tok = load_model(name)
    out = []
    for L in Ls:
        ids = corpus_ids(tok, L)
        State.mode = "dense"
        fused = float(np.exp(nll_tokens(model, ids).mean()))
        # reference = same fp32 path with every key kept, so deltas isolate the selection error
        State.mode, State.k, State.guard = "sparse", 10**9, False
        dense = nll_tokens(model, ids)
        half = (L - 1) // 2
        d_all, d_tail = float(np.exp(dense.mean())), float(np.exp(dense[half:].mean()))
        rec = {"model": name, "L": L, "ppl_fused_sdpa": round(fused, 4), "ppl_dense": round(d_all, 4),
               "ppl_dense_tail": round(d_tail, 4), "variants": {}}
        print(f"[{name} L={L}] dense ppl {d_all:.4f} tail {d_tail:.4f}", flush=True)
        for var in variants:
            State.variant = var
            # mass on the dense trajectory (layers independent)
            State.mode, State.mass_acc, State.mass_cnt, State.ks = "mass", {}, {}, ks
            nll_tokens(model, ids)
            vr = {"mass": {}, "ppl": {}}
            for g in (True, False):
                for kk in ks:
                    per = np.stack([State.mass_acc[(l, g, kk)] / State.mass_cnt[(l, g, kk)]
                                    for l in sorted({a for a, _, _ in State.mass_acc})])  # (layers, H)
                    vr["mass"][f"{'guard' if g else 'pure'}_k{kk}"] = {
                        "mean": round(float(per.mean()), 4), "frac_ge_0.98": round(float((per >= 0.98).mean()), 4),
                        "frac_lt_0.90": round(float((per < 0.90).mean()), 4), "min_head": round(float(per.min()), 4)}
            # end-to-end PPL with sparse attention in all layers
            State.mode = "sparse"
            for g in (True, False):
                for kk in (ks if g else ppl_pure_ks):
                    State.k, State.guard = kk, g
                    s = nll_tokens(model, ids)
                    pa, pt = float(np.exp(s.mean())), float(np.exp(s[half:].mean()))
                    vr["ppl"][f"{'guard' if g else 'pure'}_k{kk}"] = {
                        "ppl": round(pa, 4), "delta_pct": round(100 * (pa / d_all - 1), 3),
                        "tail_delta_pct": round(100 * (pt / d_tail - 1), 3)}
                    guard_mem("gate1")
            rec["variants"][var] = vr
            print(json.dumps({"L": L, "variant": var, **vr}), flush=True)
            mx.clear_cache()
        rec.update(mem_report())
        out.append(rec)
    State.mode = "dense"
    del model
    mx.clear_cache()
    return out


# ----------------------------------------------------------------------------- Metal kernel
_XNOR = None


def xnor_kernel():
    global _XNOR
    if _XNOR is None:
        _XNOR = mx.fast.metal_kernel(
            name="xnor_popcount_score",
            input_names=["qb", "kb"],
            output_names=["score"],
            source="""
            uint t = thread_position_in_grid.x;   // one thread per (kv_head, key)
            if (t >= HK * LL) return;
            uint h = t / LL, j = t - h * LL;
            uint kw[W];
            for (uint w = 0; w < W; ++w) kw[w] = kb[t * W + w];
            for (uint g = 0; g < G; ++g) {
                uint qh = h * G + g, m = 0;
                for (uint w = 0; w < W; ++w) m += popcount(~(qb[qh * W + w] ^ kw[w]));
                score[qh * LL + j] = (uchar)min(m, 255u);
            }
            """,
        )
    return _XNOR


def xnor_scores(qb: mx.array, kb: mx.array, G: int) -> mx.array:
    """qb (Hq, W) uint32, kb (Hk, L, W) uint32 -> (Hq, L) uint8 matching-bit counts (0 multiplies)."""
    Hk, L, W = kb.shape
    return xnor_kernel()(inputs=[qb, kb], template=[("HK", Hk), ("LL", L), ("W", W), ("G", G)],
                         grid=(Hk * L, 1, 1), threadgroup=(256, 1, 1),
                         output_shapes=[(Hk * G, L)], output_dtypes=[mx.uint8])[0]


def pack_bits_np(x: np.ndarray) -> np.ndarray:
    b = (x >= 0).astype(np.uint64).reshape(*x.shape[:-1], -1, 32)
    return (b << np.arange(32, dtype=np.uint64)).sum(-1).astype(np.uint32)


_SHIFTS = mx.arange(32, dtype=mx.uint32)


def pack_bits_mx(x: mx.array) -> mx.array:
    b = (x >= 0).astype(mx.uint32).reshape(*x.shape[:-1], -1, 32)
    return mx.sum(b << _SHIFTS, axis=-1).astype(mx.uint32)


def ref_scores_np(qb: np.ndarray, kb: np.ndarray, G: int) -> np.ndarray:
    Hk, L, W = kb.shape
    x = ~(np.repeat(kb, G, axis=0)[:, :, :] ^ qb[:, None, :])
    pc = np.unpackbits(x.view(np.uint8), axis=-1).reshape(Hk * G, L, -1).sum(-1)
    return pc.astype(np.int64)


def kernel_bench(Ls=(2048, 8192, 16384, 32768, 65536), Hq=16, Hk=2, D=128, n_layers=36, iters=5) -> dict:
    G, W = Hq // Hk, D // 32
    rows = []
    H = mx.array(hadamard(D)).astype(mx.float16)
    for L in Ls:
        nb = max(4, min(n_layers, (768 << 20) // (2 * Hk * L * D * 2)))  # distinct layer buffers (defeat SLC reuse)
        q = mx.random.normal((Hk, G, D)).astype(mx.float16)
        K = [mx.random.normal((Hk, L, D)).astype(mx.float16) for _ in range(nb)]
        V = [mx.random.normal((Hk, L, D)).astype(mx.float16) for _ in range(nb)]
        KB = [pack_bits_mx(k @ H) for k in K]
        qb = pack_bits_mx((q @ H).reshape(Hq, D))
        mx.eval(q, K, V, KB, qb)
        guard_mem("kernel")
        # bit-exact check on layer 0
        got = np.array(xnor_scores(qb, KB[0], G)).astype(np.int64)
        ok = bool(np.array_equal(got, ref_scores_np(np.array(qb), np.array(KB[0]), G)))
        sc = D ** -0.5
        qs = q.reshape(1, Hq, 1, D)
        kvh = mx.repeat(mx.arange(Hk), G)[:, None]
        budget = 128 + N_SINK + N_LOCAL

        def t_of(fn):
            mx.eval(fn(0))
            t = time.perf_counter()
            for _ in range(iters):
                mx.eval([fn(i) for i in range(nb)])
            return (time.perf_counter() - t) / (iters * nb) * 1e6

        fp16 = t_of(lambda i: q @ K[i].swapaxes(-1, -2))
        xn = t_of(lambda i: xnor_scores(qb, KB[i], G))
        dense = t_of(lambda i: mx.fast.scaled_dot_product_attention(qs, K[i][None], V[i][None], scale=sc))

        def pipe(i):  # end-to-end prefilter decode attention: WHT(q)->pack->xnor->topk->gather K,V->exact attn
            qbi = pack_bits_mx((q @ H).reshape(Hq, D))
            s = xnor_scores(qbi, KB[i], G).astype(mx.uint16)
            idx = mx.argpartition(-s.astype(mx.int16), budget, axis=-1)[:, :budget]
            kg, vg = K[i][kvh, idx], V[i][kvh, idx]  # (Hq, budget, D)
            return mx.fast.scaled_dot_product_attention(q.reshape(Hq, 1, 1, D), kg[:, None], vg[:, None], scale=sc)

        pp = t_of(pipe)
        S = [xnor_scores(qb, KB[i], G).astype(mx.int16) for i in range(nb)]
        I = [mx.argpartition(-S[i], budget, axis=-1)[:, :budget] for i in range(nb)]
        mx.eval(S, I)
        tk = t_of(lambda i: mx.argpartition(-S[i], budget, axis=-1)[:, :budget])
        ga = t_of(lambda i: mx.fast.scaled_dot_product_attention(
            q.reshape(Hq, 1, 1, D), K[i][kvh, I[i]][:, None], V[i][kvh, I[i]][:, None], scale=sc))
        rows_extra = {"topk_argpartition_us": round(tk, 2), "gather_attn_us": round(ga, 2)}
        rows.append({"L": L, "bit_exact": ok, "fp16_qk_us": round(fp16, 2), "xnor_us": round(xn, 2),
                     "xnor_speedup_vs_fp16_qk": round(fp16 / xn, 2), "dense_sdpa_us": round(dense, 2),
                     "prefilter_pipeline_us": round(pp, 2), "pipeline_speedup_vs_dense": round(dense / pp, 2),
                     "K_bytes_fp16_per_tok_kvhead": D * 2, "K_bytes_1bit_per_tok_kvhead": D // 8,
                     "fp16_K_GBps": round(Hk * L * D * 2 / fp16 / 1e3, 1),
                     "xnor_K_GBps": round(Hk * L * D // 8 / xn / 1e3, 1), "layer_buffers": nb, **rows_extra})
        print(json.dumps(rows[-1]), flush=True)
        del K, V, KB, S, I
        mx.clear_cache()
    return {"Hq": Hq, "Hk": Hk, "D": D, "rows": rows, **mem_report()}


# ----------------------------------------------------------------------------- self test
def self_test() -> None:
    rng = np.random.default_rng(0)
    for d in (64, 128):
        Hm = hadamard(d)
        assert np.allclose(Hm @ Hm.T, np.eye(d), atol=1e-5), "WHT not orthogonal"
        x = rng.standard_normal((5, d))
        assert np.allclose(fwht_add_only(x) / math.sqrt(d), x @ Hm, atol=1e-5), "fast WHT != matrix"
    print("ok  WHT orthogonal + add-only butterfly == H matrix (d=64,128)")

    for D, Hq, Hk, L in ((128, 16, 2, 1000), (64, 9, 3, 777), (128, 4, 4, 4096)):
        q = rng.standard_normal((Hq, D)).astype(np.float32)
        k = rng.standard_normal((Hk, L, D)).astype(np.float32)
        qb, kb = pack_bits_np(q), pack_bits_np(k)
        got = np.array(xnor_scores(mx.array(qb), mx.array(kb), Hq // Hk)).astype(np.int64)
        assert np.array_equal(got, ref_scores_np(qb, kb, Hq // Hk)), "metal popcount != numpy"
        sq, sk = np.where(q >= 0, 1, -1), np.where(k >= 0, 1, -1)
        dot = np.einsum("hd,hld->hl", sq, np.repeat(sk, Hq // Hk, axis=0))
        assert np.array_equal(got, (D + dot) // 2), "popcount(xnor) != (D + sign.sign)/2"
        assert np.array_equal(np.array(pack_bits_mx(mx.array(k))), kb), "mx bit packing != numpy"
    print("ok  Metal popcount(xnor) bit-exact vs CPU, == (D+sign.sign)/2, mx packer == numpy")

    # centering keeps per-query key order exactly
    qv, kv = rng.standard_normal(64), rng.standard_normal((50, 64))
    mu = kv.mean(0)
    assert np.array_equal(np.argsort(kv @ qv), np.argsort((kv - mu) @ qv)), "centering changed order"
    print("ok  key centering preserves exact per-query ranking")

    # dense == sparse with budget >= L, on random tensors and on a real model forward
    install_patch()
    for var in VARIANTS:
        qa = mx.random.normal((1, 8, 96, 64)); ka = mx.random.normal((1, 2, 96, 64)); va = mx.random.normal((1, 2, 96, 64))
        State.mode, State.variant, State.k, State.guard = "dense", var, 4096, False
        ref = sparse_sdpa(qa, ka, va, None, 0.125, "causal")
        State.mode = "sparse"
        got = sparse_sdpa(qa, ka, va, None, 0.125, "causal")
        assert float(mx.max(mx.abs(ref - got))) < 1e-4, f"full-k sparse != dense ({var})"
    model, tok = load_model(SMOL)
    ids = corpus_ids(tok, 200)
    State.mode = "dense"
    d = nll_tokens(model, ids)
    State.mode, State.k, State.guard, State.variant = "sparse", 4096, True, "cwht"
    s = nll_tokens(model, ids)
    assert abs(d.mean() - s.mean()) < 2e-3, (d.mean(), s.mean())
    # k=4 must actually change things (sparse path is live)
    State.k, State.guard = 4, False
    s4 = nll_tokens(model, ids)
    assert s4.mean() > d.mean() + 1e-3, "sparse path not active"
    State.mode = "sparse"
    State.mode, State.mass_acc, State.mass_cnt, State.ks = "mass", {}, {}, (256,)
    nll_tokens(model, ids)
    m = np.mean([State.mass_acc[k_] / State.mass_cnt[k_] for k_ in State.mass_acc if k_[1]])
    assert abs(m - 1.0) < 1e-4, f"mass with budget >= L should be 1, got {m}"
    State.mode = "dense"
    print(f"ok  dense == full-k sparse (4 variants, random) and SmolLM2 nll {d.mean():.4f} == {s.mean():.4f}; k=4 -> {s4.mean():.4f}; full mass=1")
    print(json.dumps(mem_report()))
    print("SELF-TEST PASS")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--gate0", action="store_true")
    ap.add_argument("--gate1", action="store_true")
    ap.add_argument("--kernel", action="store_true")
    ap.add_argument("--models", default="smol,qwen")
    ap.add_argument("--smol-L", default="1024,2048")
    ap.add_argument("--qwen-L", default="2048,4096,8192")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--out", default="/tmp/bet3_results.json")
    a = ap.parse_args()
    if a.self_test:
        self_test()
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    names = {"smol": SMOL, "qwen": QWEN}
    Ls = {"smol": [int(x) for x in a.smol_L.split(",")], "qwen": [int(x) for x in a.qwen_L.split(",")]}
    for m in a.models.split(","):
        if a.gate0:
            res[f"gate0_{m}"] = gate0(names[m])
            json.dump(res, open(a.out, "w"), indent=1)
        if a.gate1:
            res[f"gate1_{m}"] = gate1(names[m], Ls[m], variants=a.variants.split(","))
            json.dump(res, open(a.out, "w"), indent=1)
    if a.kernel:
        res["kernel"] = kernel_bench()
        json.dump(res, open(a.out, "w"), indent=1)
    if a.gate0 or a.gate1 or a.kernel:
        print(f"wrote {a.out}  {mem_report()}")


if __name__ == "__main__":
    sys.exit(main())
