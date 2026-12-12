#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Round 6 — flipped BitAi: global patch attention (P=16/32 bytes) + zero-multiply XRA/XRAC local byte decoder (MLX).

Arms (all strictly causal, scored in bits per raw text8 byte on identical 200 KB slices):
  A   dense    BPE-4096 Transformer L8 d384 h6 SwiGLU1024 (RoPE, RMSNorm), bf16 compute / fp32 master
  B   patch    patch encoder (P byte emb -> Linear(P*384,384)) -> same L8 d384 global at 1/P rate ->
               offset proj_j(g_m) + prev-byte emb -> FP MLGRU byte decoder (L_local, d_local) -> V=256 head
  C   patch    same global, zero-multiply XRAC (fixR+A+C, Bet B1) / XRA (fixR+A) local decoder + ternary V=256 head
  D   local    arm-B byte decoder with g_m = 0 (no global)
Global input for patch m is ONLY completed patch m-1 (start vector for m=0); the local recurrence carries
across patch boundaries (O(1) state, no local KV cache); the j=0 input is the last byte of the previous patch.

  --self-test                     BPE roundtrip, causality, step-decode == forward, BPB accounting, int32 parity
  --prep                          text8 -> BPE-4096 (trained on text8[0:2M]) -> token caches in $R6_OUT
  --bench [--device cpu]          Step 1 batch-1 decode ceiling at 16 KB raw context
  --train ARM --steps N [...]     Step 2 training run (ARM in A, B, C, D) -> $R6_OUT/train_<tag>.json
  --parity TAG                    pure-int32 local decoder vs STE sim on a trained C checkpoint (val)
  --summary                       print markdown tables from $R6_OUT
"""
from __future__ import annotations

import argparse, glob, hashlib, heapq, json, math, os, re, resource, subprocess, sys, time
from collections import defaultdict
from functools import partial

import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

MEM_CAP = int(3.6 * 2**30)
mx.set_memory_limit(MEM_CAP)
mx.set_cache_limit(512 << 20)

OUT = os.environ.get("R6_OUT", "/tmp/r6fp")
TEXT8 = "/tmp/text8_dl/text8"
LN2 = math.log(2.0)
FRAC = 16
A_MIN = 2.0 ** -7
BOS = 256
V_BPE = 4096
CTX = 16384  # Step-1 raw context bytes
sg = mx.stop_gradient
F32, BF16 = mx.float32, mx.bfloat16


def peak():
    return {"mlx_peak_gb": round(mx.get_peak_memory() / 2**30, 3),
            "rss_peak_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30, 3)}


# ============================================================================ byte-level BPE (== R5 Bet D)
CHUNK_RE = re.compile(rb" ?[^ ]+| +")


def bpe_train(data: bytes, vocab: int):
    freq = defaultdict(int)
    for c in CHUNK_RE.findall(data):
        freq[c] += 1
    seqs, cnts = [list(w) for w in freq], list(freq.values())
    pc, where = defaultdict(int), defaultdict(set)
    for i, s in enumerate(seqs):
        for a, b in zip(s, s[1:]):
            pc[(a, b)] += cnts[i]
            where[(a, b)].add(i)
    heap = [(-c, p) for p, c in pc.items()]
    heapq.heapify(heap)
    merges, nxt = [], 256
    while nxt < vocab and heap:
        c, p = heapq.heappop(heap)
        if -c != pc.get(p, 0) or -c <= 0:
            continue
        merges.append(p)
        touched = set()
        for i in list(where[p]):
            s, n = seqs[i], cnts[i]
            for a, b in zip(s, s[1:]):
                pc[(a, b)] -= n
                touched.add((a, b))
            out, k = [], 0
            while k < len(s):
                if k + 1 < len(s) and s[k] == p[0] and s[k + 1] == p[1]:
                    out.append(nxt); k += 2
                else:
                    out.append(s[k]); k += 1
            seqs[i] = out
            for a, b in zip(out, out[1:]):
                pc[(a, b)] += n
                where[(a, b)].add(i)
                touched.add((a, b))
        del where[p]
        pc.pop(p, None)
        for q in touched:
            if pc.get(q, 0) > 0:
                heapq.heappush(heap, (-pc[q], q))
        nxt += 1
    return merges


class BPE:
    def __init__(self, merges):
        self.merges = [tuple(m) for m in merges]
        self.rank = {m: i for i, m in enumerate(self.merges)}
        self.vocab = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self.cache = {}
        self.toklen = np.array([len(v) for v in self.vocab], dtype=np.int64)

    def _chunk(self, c):
        s = list(c)
        while len(s) > 1:
            best = min((self.rank.get((a, b), 1 << 30), k) for k, (a, b) in enumerate(zip(s, s[1:])))
            if best[0] == 1 << 30:
                break
            a, b = self.merges[best[0]]
            new, out, k = 256 + best[0], [], 0
            while k < len(s):
                if k + 1 < len(s) and s[k] == a and s[k + 1] == b:
                    out.append(new); k += 2
                else:
                    out.append(s[k]); k += 1
            s = out
        return s

    def encode(self, data: bytes):
        out = []
        for c in CHUNK_RE.findall(data):
            t = self.cache.get(c)
            if t is None:
                t = self.cache[c] = self._chunk(c)
            out.extend(t)
        return np.array(out, dtype=np.int16)

    def decode(self, ids):
        return b"".join(self.vocab[int(i)] for i in ids)


def text8_raw():
    raw = open(TEXT8, "rb").read()
    assert len(raw) == 100_000_000, len(raw)
    return raw


SPLITS = {"train": (0, 50_000_000), "val": (90_000_000, 90_200_000), "test": (95_000_000, 95_200_000)}


def prep():
    os.makedirs(OUT, exist_ok=True)
    raw = text8_raw()
    sha = hashlib.sha256(raw).hexdigest()
    assert sha.startswith("6e890197"), sha
    t0 = time.time()
    merges = bpe_train(raw[:2_000_000], V_BPE)
    assert len(merges) == V_BPE - 256
    json.dump({"merges": merges}, open(f"{OUT}/bpe4096.json", "w"))
    bpe = BPE(merges)
    info = {"sha256": sha, "bpe_train_sec": round(time.time() - t0, 1), "splits": {}}
    for name, (a, b) in SPLITS.items():
        t0, parts, cut = time.time(), [], a
        while cut < b:  # encode in ~5 MB pieces cut right before a space: identical to whole-stream chunking
            nx = min(b, cut + 5_000_000)
            if nx < b:
                nx = raw.index(b" ", nx, b)
            parts.append(bpe.encode(raw[cut:nx]))
            cut = nx
        toks = np.concatenate(parts)
        assert bpe.decode(toks) == raw[a:b], f"roundtrip failed on {name}"
        np.save(f"{OUT}/tok_{name}.npy", toks)
        info["splits"][name] = {"bytes": b - a, "tokens": int(len(toks)), "bytes_per_tok": (b - a) / len(toks),
                                "encode_sec": round(time.time() - t0, 1), "roundtrip": True}
        print(name, info["splits"][name], flush=True)
    json.dump(info, open(f"{OUT}/prep.json", "w"), indent=1)


def get_bpe():
    return BPE(json.load(open(f"{OUT}/bpe4096.json"))["merges"])


def split_bytes(name):
    a, b = SPLITS[name]
    with open(TEXT8, "rb") as f:
        f.seek(a)
        return np.frombuffer(f.read(b - a), dtype=np.uint8).copy()


# ============================================================================ zero-multiply quantizers (Bet B1)
def thr_k(kmin, kmax):  # f >= thr[m] <=> round(softplus(f)/ln2) >= m+1
    return [math.log(2.0 ** (m + 0.5) - 1.0) for m in range(kmin, kmax)]


# fixR half-octave complementary leak: delta in {2^-k (k=1..8), 0.75*2^-k (k=0..7)}, a = 1-delta in [0.25, 0.9961]
REC_LV = sorted([(2.0 ** -k, k, 0) for k in range(1, 9)] + [(0.75 * 2.0 ** -k, k + 1, k + 2) for k in range(8)],
                reverse=True)
_mid = [math.sqrt(REC_LV[i][0] * REC_LV[i + 1][0]) for i in range(len(REC_LV) - 1)]
REC_THR = [math.log((1 - m) / m) for m in _mid]
REC_D = mx.array([v for v, _, _ in REC_LV], dtype=F32)
REC_THR_A = mx.array(REC_THR, dtype=F32)


def pow2_round(x):
    return 2.0 ** mx.round(mx.log2(mx.maximum(x, 1e-12)))


def csd2_val(x, span=8):
    """Nearest 2-term CSD value 2^e1 + s 2^e2 to x > 0 (same candidates/tie order as Bet B1)."""
    x = mx.maximum(x, 1e-12)
    a = mx.floor(mx.log2(x))
    p = 2.0 ** a
    b = mx.minimum(mx.maximum(mx.round(mx.log2(mx.maximum(x - p, 1e-30))), a - span), a - 1)
    b2 = mx.minimum(mx.maximum(mx.round(mx.log2(mx.maximum(2 * p - x, 1e-30))), a - span), a)
    best = p
    be = mx.abs(best - x)
    for c in (2 * p, p + 2.0 ** b, 2 * p - 2.0 ** b2):
        e = mx.abs(c - x)
        m = e < be
        best, be = mx.where(m, c, best), mx.where(m, e, be)
    return best


def csd2_np(x, span=8):
    """float64 numpy twin of csd2_val returning integer (e1, s, e2)."""
    x = np.maximum(np.asarray(x, np.float64), 1e-12)
    a = np.floor(np.log2(x))
    r = x - 2 ** a
    b = np.clip(np.round(np.log2(np.maximum(r, 1e-30))), a - span, a - 1)
    r2 = 2 ** (a + 1) - x
    b2 = np.clip(np.round(np.log2(np.maximum(r2, 1e-30))), a - span, a)
    cands = [(a, 0 * a, a - 1), (a + 1, 0 * a, a), (a, 0 * a + 1, b), (a + 1, 0 * a - 1, b2)]
    best, berr = None, None
    for e1, s, e2 in cands:
        err = np.abs(2 ** e1 + s * 2 ** e2 - x)
        if best is None:
            best, berr = [e1, s, e2], err
        else:
            m = err < berr
            best = [np.where(m, n, o) for n, o in zip((e1, s, e2), best)]
            berr = np.where(m, err, berr)
    return tuple(np.asarray(v).astype(np.int64) for v in best)


# ============================================================================ local byte decoder (MLGRU)
def kind_cfg(kind):
    return {"fp": {"zm": False, "fixA": False, "fixC": False},
            "xrac": {"zm": True, "fixA": True, "fixC": True},
            "xra": {"zm": True, "fixA": True, "fixC": False}}[kind]


class QLin(nn.Module):
    """FP linear, or ternary STE with pow2 (XRA) / 2-term CSD (XRAC) absmean scale."""

    def __init__(self, i, o, cfg, bias=False, bias_init=0.0):
        super().__init__()
        s = i ** -0.5
        self.weight = mx.random.uniform(-s, s, (o, i))
        if bias:
            self.bias = mx.full((o,), bias_init)
        self.zm, self.fixC = cfg["zm"], cfg["fixC"]

    def q(self):
        w = self.weight
        if self.zm:
            g = mx.mean(mx.abs(w)) + 1e-8
            t = mx.clip(mx.round(w / g), -1, 1)
            w = w + sg(t * (csd2_val(g) if self.fixC else pow2_round(g)) - w)
        return w.T, (self["bias"] if "bias" in self else mx.zeros((w.shape[0],)))


class QNorm(nn.Module):
    def __init__(self, d, cfg):
        super().__init__()
        self.weight = mx.ones((d,))
        self.zm, self.fixA = cfg["zm"], cfg["fixA"]

    def q(self):
        w = self.weight
        if not self.zm:
            return w
        gq = csd2_val(mx.abs(w)) if self.fixA else pow2_round(mx.abs(w))
        return w + sg(gq - w)


def norm_apply(x, g, cfg):
    if not cfg["zm"]:
        return x * mx.rsqrt(mx.mean(x * x, -1, keepdims=True) + 1e-5) * g
    sh = 2 ** math.ceil(math.log2(x.shape[-1]))  # L1 shift-norm: stat = sum|x| >> ceil(log2 d)
    s = mx.sum(mx.abs(x), -1, keepdims=True) / sh + 1e-12
    p = 2.0 ** mx.floor(mx.log2(s))
    m = mx.where(s / p >= 4.0 / 3.0, 0.75, 1.0) if cfg["fixA"] else 1.0  # x0.75 = x - x>>2
    return (x / s) * sg(s * m / p) * g


class LBlock(nn.Module):
    def __init__(self, d, cfg):
        super().__init__()
        self.n1, self.n2 = QNorm(d, cfg), QNorm(d, cfg)
        self.wf = QLin(d, d, cfg, bias=True, bias_init=1.0)
        self.wc, self.wg, self.wo = QLin(d, d, cfg), QLin(d, d, cfg), QLin(d, d, cfg)
        self.w1, self.w2 = QLin(d, 2 * d, cfg), QLin(2 * d, d, cfg)

    def q(self):
        (Wf, bf), (Wc, _), (Wg, _) = self.wf.q(), self.wc.q(), self.wg.q()
        z = mx.zeros_like(bf)
        return {"n1": self.n1.q(), "n2": self.n2.q(), "Wfcg": mx.concatenate([Wf, Wc, Wg], 1),
                "bfcg": mx.concatenate([bf, z, z]), "Wo": self.wo.q()[0], "W1": self.w1.q()[0], "W2": self.w2.q()[0]}


_SCAN_FWD = """
    uint i = thread_position_in_grid.x;
    if (i >= NB * D) return;
    uint b = i / D, d = i % D;
    float h = h0[i];
    for (int t = 0; t < T; ++t) {
        uint o = (b * T + t) * D + d;
        h = a[o] * h + x[o];
        out[o] = h;
    }
"""
_SCAN_BWD = """
    uint i = thread_position_in_grid.x;
    if (i >= NB * D) return;
    uint b = i / D, d = i % D;
    float c = 0.0f;
    for (int t = T - 1; t >= 0; --t) {
        uint o = (b * T + t) * D + d;
        float g = gy[o] + c;
        gx[o] = g;
        ga[o] = g * (t > 0 ? y[o - D] : h0[i]);
        c = a[o] * g;
    }
    gh0[i] = c;
"""
_KF = _KB = None


def _launch(k, ins, shapes, B, T, D):
    return k(inputs=ins, template=[("NB", B), ("T", T), ("D", D)], grid=(B * D, 1, 1),
             threadgroup=(min(256, B * D), 1, 1), output_shapes=shapes, output_dtypes=[F32] * len(shapes))


@mx.custom_function
def metal_scan(a, x, h0):
    """Fused Metal linear recurrence h_t = a_t h_{t-1} + x_t (one thread per (batch, channel))."""
    global _KF
    _KF = _KF or mx.fast.metal_kernel(name="r6_scan_fwd", input_names=["a", "x", "h0"], output_names=["out"],
                                      source=_SCAN_FWD)
    B, T, D = a.shape
    return _launch(_KF, [a, x, h0], [a.shape], B, T, D)[0]


@metal_scan.vjp
def _metal_scan_vjp(primals, gy, y):
    global _KB
    a, x, h0 = primals
    _KB = _KB or mx.fast.metal_kernel(name="r6_scan_bwd", input_names=["a", "y", "h0", "gy"],
                                      output_names=["ga", "gx", "gh0"], source=_SCAN_BWD)
    B, T, D = a.shape
    return tuple(_launch(_KB, [a, y, h0, gy], [a.shape, a.shape, h0.shape], B, T, D))


USE_METAL_SCAN = True


def scan(a, b, h0=None):
    if USE_METAL_SCAN and mx.default_device() == mx.gpu:
        return metal_scan(a.astype(F32), b.astype(F32), mx.zeros((a.shape[0], a.shape[2])) if h0 is None else h0)
    return scan_chunked(a, b, h0)


def scan_chunked(a, b, h0=None, C=16):
    """h_t = a_t h_{t-1} + b_t along axis 1. Sequential inside C-step chunks (vectorised over chunks), then a
    masked exp(G_c - G_c') chunk-carry matrix: every decay factor is <= 1, so it is stable at any T."""
    B, T, D = a.shape
    if T % C:
        C = T
    n = T // C
    a4, b4 = a.reshape(B, n, C, D), b.reshape(B, n, C, D)
    h, p = mx.zeros((B, n, D)), mx.ones((B, n, D))
    hs, ps = [], []
    for t in range(C):
        at = a4[:, :, t]
        h, p = at * h + b4[:, :, t], p * at
        hs.append(h); ps.append(p)
    loc, cp = mx.stack(hs, 2), mx.stack(ps, 2)
    G = mx.cumsum(mx.log(mx.maximum(cp[:, :, -1], 1e-30)), axis=1)
    Hin = mx.zeros((B, 1, D))
    if n > 1:
        tri = mx.tri(n, n, 0, dtype=mx.bool_)
        Wm = mx.where(tri[None, :, :, None], mx.exp(mx.minimum(G[:, :, None] - G[:, None, :], 0.0)), 0.0)
        H = mx.sum(Wm * loc[:, None, :, -1], axis=2)
        Hin = mx.concatenate([Hin, H[:, :-1]], 1)
    if h0 is not None:
        Hin = Hin + mx.exp(mx.concatenate([mx.zeros((B, 1, D)), G[:, :-1]], 1)) * h0[:, None]
    return (loc + cp * Hin[:, :, None]).reshape(B, T, D)


def local_layer(L, cfg, x, h0, step):
    f, c, g = mx.split(norm_apply(x, L["n1"], cfg) @ L["Wfcg"] + L["bfcg"], 3, axis=-1)
    ac = mx.maximum(mx.sigmoid(f), A_MIN)
    if cfg["zm"]:  # fixR: 16 half-octave levels by threshold count; STE onto sigmoid
        dq = REC_D[mx.sum(f[..., None] >= REC_THR_A, axis=-1)]
        a = ac + sg(1.0 - dq - ac)
        u = mx.clip(c, -2.0, 2.0)
        j = mx.round(mx.logaddexp(0.0, -g) / LN2)
        gc = mx.sigmoid(g)
        gate = gc + sg(mx.where(j <= 3, 2.0 ** -j, 0.0) - gc)
    else:
        a, u, gate = ac, nn.silu(c), mx.sigmoid(g)
    b = (1 - a) * u
    if step:
        hseq = a * h0 + b
        h = hseq
    else:
        hseq = scan(a, b, h0)
        h = hseq[:, -1]
    x = x + (gate * hseq) @ L["Wo"]
    act = nn.relu if cfg["zm"] else nn.silu
    return x + act(norm_apply(x, L["n2"], cfg) @ L["W1"]) @ L["W2"], h


def local_fwd(Q, cfg, x, hs=None, step=False):
    new = []
    for i, L in enumerate(Q["layers"]):
        x, h = local_layer(L, cfg, x, None if hs is None else hs[i], step)
        new.append(h)
    return norm_apply(x, Q["nf"], cfg) @ Q["Wh"], new


# ============================================================================ global Transformer (bf16 compute)
class GBlock(nn.Module):
    def __init__(self, d, h, mlp, nl):
        super().__init__()
        self.h, self.dh = h, d // h
        self.n1, self.n2 = mx.ones((d,)), mx.ones((d,))
        r = lambda *s, std=0.02: mx.random.normal(s) * std
        self.qkv, self.o = r(3 * d, d), r(d, d, std=0.02 / math.sqrt(2 * nl))
        self.w12, self.w3 = r(2 * mlp, d), r(d, mlp, std=0.02 / math.sqrt(2 * nl))

    def __call__(self, x, off, cache):
        dt, (B, T, d) = x.dtype, x.shape
        w = lambda p: p.astype(dt).T
        qkv = (mx.fast.rms_norm(x, self.n1.astype(dt), 1e-6) @ w(self.qkv)).reshape(B, T, 3, self.h, self.dh)
        q, k, v = qkv.transpose(2, 0, 3, 1, 4)
        q = mx.fast.rope(q, self.dh, traditional=False, base=1e4, scale=1.0, offset=off)
        k = mx.fast.rope(k, self.dh, traditional=False, base=1e4, scale=1.0, offset=off)
        sc = self.dh ** -0.5
        if cache is None:
            a, new = mx.fast.scaled_dot_product_attention(q, k, v, scale=sc, mask="causal"), (k, v)
        else:  # static-size cache, one-hot write at position `off` (T == 1): fixed shapes -> one compile
            K, Vc = cache
            M = K.shape[2]
            sel = (mx.arange(M) == off)[:, None]
            K, Vc = mx.where(sel, k, K), mx.where(sel, v, Vc)
            a = mx.fast.scaled_dot_product_attention(q, K, Vc, scale=sc, mask=(mx.arange(M) <= off)[None, None, None])
            new = (K, Vc)
        x = x + a.transpose(0, 2, 1, 3).reshape(B, T, d) @ w(self.o)
        g1, g2 = mx.split(mx.fast.rms_norm(x, self.n2.astype(dt), 1e-6) @ w(self.w12), 2, axis=-1)
        return x + (nn.silu(g1) * g2) @ w(self.w3), new


class Stack(nn.Module):
    def __init__(self, n, d, h, mlp):
        super().__init__()
        self.blocks = [GBlock(d, h, mlp, n) for _ in range(n)]
        self.norm = mx.ones((d,))

    def __call__(self, x, off=0, caches=None):
        new = []
        for i, b in enumerate(self.blocks):
            x, c = b(x, off, None if caches is None else caches[i])
            new.append(c)
        return mx.fast.rms_norm(x, self.norm.astype(x.dtype), 1e-6), new


def pad_cache(kv, M):
    return [tuple(mx.pad(t, [(0, 0), (0, 0), (0, M - t.shape[2]), (0, 0)]) for t in c) for c in kv]


GCFG = dict(d=384, L=8, h=6, mlp=1024)


class Dense(nn.Module):
    def __init__(self, V=V_BPE, dt=BF16, g=GCFG):
        super().__init__()
        self.V, self.dt = V, dt
        self.emb = mx.random.normal((V + 1, g["d"])) * 0.02  # +1 = BOS input
        self.stack = Stack(g["L"], g["d"], g["h"], g["mlp"])
        self.head = mx.random.normal((V, g["d"])) * 0.02

    def __call__(self, z):
        h, _ = self.stack(self.emb[z].astype(self.dt))
        return (h @ self.head.astype(self.dt).T).astype(F32)

    def prefill(self, z, M):
        h, kv = self.stack(self.emb[z][None].astype(self.dt))
        return (h[:, -1] @ self.head.astype(self.dt).T).astype(F32), pad_cache(kv, M)

    def step(self, tok, pos, caches, head=True):
        h, caches = self.stack(self.emb[tok].reshape(1, 1, -1).astype(self.dt), pos, caches)
        if not head:
            return mx.sum(h), caches
        lg = (h[:, -1] @ self.head.astype(self.dt).T).astype(F32)
        return lg, caches


class PatchLM(nn.Module):
    def __init__(self, P, dl, Ll, kind, use_global=True, dt=BF16, g=GCFG):
        super().__init__()
        self.P, self.dl, self.kind, self.glob_on, self.dt, self.dg = P, dl, kind, use_global, dt, g["d"]
        self.cfg = kind_cfg(kind)
        if use_global:
            dg = g["d"]
            self.emb_g = mx.random.normal((256, dg)) * 0.02
            self.enc = mx.random.normal((dg, P * dg)) * 0.02  # == sum_j W_j emb(byte_j) over the completed patch
            self.start = mx.random.normal((dg,)) * 0.02
            self.glob = Stack(g["L"], dg, g["h"], g["mlp"])
            self.proj = mx.zeros((P * dl, dg))  # offset-specific proj_j(g_m); zero-init: B/C start as D
        self.emb_l = mx.random.normal((257, dl)) * dl ** -0.5
        self.blocks = [LBlock(dl, self.cfg) for _ in range(Ll)]
        self.nf = QNorm(dl, self.cfg)
        self.head = QLin(dl, 256, self.cfg)

    def qlocal(self):
        return {"layers": [b.q() for b in self.blocks], "nf": self.nf.q(), "Wh": self.head.q()[0]}

    def _enc(self, x):  # x (B, k*P) bytes -> (B, k, dg)
        B = x.shape[0]
        return (self.emb_g[x].reshape(B, -1, self.P * self.dg) @ self.enc.T).astype(self.dt)

    def cond(self, x):
        """(B,T) bytes -> (B,T,dl): g_m from completed patches < m only."""
        B, T = x.shape
        if not self.glob_on:
            return mx.zeros((B, T, self.dl))
        e = self._enc(x[:, : T - self.P]) if T > self.P else mx.zeros((B, 0, self.dg), self.dt)
        u = mx.concatenate([mx.broadcast_to(self.start.astype(self.dt), (B, 1, self.dg)), e], 1)
        gm, _ = self.glob(u)
        return (gm @ self.proj.astype(self.dt).T).astype(F32).reshape(B, T, self.dl)

    def local_inputs(self, x):
        z = mx.concatenate([mx.full((x.shape[0], 1), BOS, dtype=x.dtype), x[:, :-1]], 1)
        return self.emb_l[z] + self.cond(x)

    def __call__(self, x):
        return local_fwd(self.qlocal(), self.cfg, self.local_inputs(x))[0]

    # ---- batch-1 decode
    def prefill(self, ctx, Mg, seg=1024):
        """ctx (L,) bytes, L % P == 0 -> state dict ready to predict byte L."""
        L, P = ctx.shape[0], self.P
        k = L // P
        st = {"gpos": k + 1}
        if self.glob_on:
            u = mx.concatenate([self.start.astype(self.dt)[None, None], self._enc(ctx[None])], 1)
            gm, kv = self.glob(u)
            pr = (gm[0] @ self.proj.astype(self.dt).T).astype(F32).reshape(k + 1, P, self.dl)
            st["gc"], st["cond"], c_all = pad_cache(kv, Mg), pr[-1], pr[:-1].reshape(L, self.dl)
        else:
            st["cond"], c_all = mx.zeros((P, self.dl)), mx.zeros((L, self.dl))
        z = mx.concatenate([mx.array([BOS]), ctx[:-1]])
        inp = self.emb_l[z] + c_all
        Q, hs = self.qlocal(), None
        for s in range(0, L, seg):
            _, hs = local_fwd(Q, self.cfg, inp[None, s:s + seg], hs)
        st["hs"], st["prev"], st["j"] = hs, ctx[-1:], 0
        return st


# ============================================================================ compiled decode
def make_steps(m, Q):
    cfg = m.cfg

    def lstep(prev, cond, j, hs):
        x = m.emb_l[prev] + mx.take(cond, j, axis=0)[None]
        lg, hs = local_fwd(Q, cfg, x, hs, step=True)
        return mx.argmax(lg, -1), lg, hs

    def gstep(patch, gpos, gc):
        gm, gc = m.glob(m._enc(patch[None]), gpos, gc)
        return (gm[0, -1] @ m.proj.astype(m.dt).T).astype(F32).reshape(m.P, m.dl), gc

    return mx.compile(lstep), (mx.compile(gstep) if m.glob_on else None)


def patch_decode(m, st, steps, n, sync=1, free_global=False, lstream=None):
    lstep, gstep = steps
    if lstream is not None:  # hybrid: tiny local decoder on the CPU stream, global stays on GPU (unified memory)
        _l = lstep
        def lstep(*a):
            with mx.stream(lstream):
                return _l(*a)
    cond, hs, prev, j, gpos, gc = st["cond"], st["hs"], st["prev"], 0, st["gpos"], st.get("gc")
    out, buf = [], []
    t0 = time.perf_counter()
    for i in range(n):
        prev, _, hs = lstep(prev, cond, mx.array(j), hs)
        if (i + 1) % sync == 0:
            mx.eval(prev, hs)
        out.append(prev); buf.append(prev)
        j += 1
        if j == m.P:
            if gstep is not None and not free_global:
                cond, gc = gstep(mx.concatenate(buf), mx.array(gpos), gc)
                gpos += 1
            j, buf = 0, []
    mx.eval(out, hs, cond)
    return time.perf_counter() - t0, np.array(mx.concatenate(out))


def dense_decode(m, step, lg0, caches, pos, n, sync=1):
    tok = mx.argmax(lg0, -1)
    out = []
    t0 = time.perf_counter()
    for i in range(n):
        lg, caches = step(tok.reshape(1), mx.array(pos + i), caches)
        tok = mx.argmax(lg, -1)
        if (i + 1) % sync == 0:
            mx.eval(tok, caches)
        out.append(tok)
    mx.eval(out, caches)
    return time.perf_counter() - t0, np.array(mx.concatenate(out))


def med(f, reps=3):
    f()  # warm (compile + caches)
    ts = sorted(f()[0] for _ in range(reps))
    return ts[reps // 2]


def nparams(m):
    return sum(v.size for _, v in tree_flatten(m.parameters()))


def bench(device="gpu", n_bytes=256, out_tag=None):
    lstream = mx.cpu if device == "hybrid" else None
    if device == "cpu":
        mx.set_default_device(mx.cpu)
    ctx_b = split_bytes("test")[:CTX]
    toks = np.load(f"{OUT}/tok_test.npy").astype(np.int64)
    bpt = SPLITS["test"][1] - SPLITS["test"][0]
    bpt /= len(toks)
    bpe = get_bpe()
    ctx_t = bpe.encode(ctx_b.tobytes()).astype(np.int64)
    n_tok = int(round(n_bytes / bpt))
    res = {"device": device, "ctx_bytes": CTX, "ctx_bpe_tokens": int(len(ctx_t)), "n_bytes": n_bytes,
           "dense_tokens": n_tok, "bytes_per_token_test": bpt, "runs": []}
    reps = 3
    # ---- Dense
    for V in (() if device == "hybrid" else (4096, 32768)):
        mx.random.seed(0)
        m = Dense(V=V)
        mx.eval(m.parameters())
        M = len(ctx_t) + 1 + n_tok + 4
        z = mx.array(np.concatenate([[V], ctx_t]))
        lg0, caches = m.prefill(z, M)
        mx.eval(lg0, caches)
        step = mx.compile(m.step)
        step_nh = mx.compile(partial(m.step, head=False))
        pos = len(ctx_t) + 1
        r = {"arm": f"A_dense_V{V}", "params": nparams(m)}
        for sync, name in ((1, "sync1"), (4, "sync4")):
            t = med(lambda: dense_decode(m, step, lg0, caches, pos, n_tok, sync), reps)
            r[f"ms_per_tok_{name}"] = 1e3 * t / n_tok
            r[f"bytes_per_s_{name}"] = n_tok * bpt / t
        def nohead():
            c, t0 = caches, time.perf_counter()
            for i in range(n_tok):
                s, c = step_nh(mx.array([1]), mx.array(pos + i), c)
                mx.eval(s, c)
            return time.perf_counter() - t0, None
        r["ms_per_tok_nohead"] = 1e3 * med(nohead, reps) / n_tok
        r["head_pct"] = 100 * (1 - r["ms_per_tok_nohead"] / r["ms_per_tok_sync1"])
        r["ms_per_byte"] = r["ms_per_tok_sync1"] / bpt
        # bandwidth floor: bf16 non-embedding weights + KV read at this context
        wb = 2 * (nparams(m) - (V + 1) * 384)
        kvb = 2 * 8 * 2 * pos * 384
        r["floor_ms_per_byte_150GBs"] = 1e3 * (wb + kvb) / 150e9 / bpt
        r["flops_per_byte"] = (2 * (nparams(m) - (V + 1) * 384) + 4 * 8 * pos * 384) / bpt
        res["runs"].append(r)
        print(json.dumps(r), flush=True)
        del m, caches, step, step_nh
        mx.clear_cache()
    # ---- Patch arms
    ctx = mx.array(ctx_b.astype(np.int32))
    for P in (16, 32):
        for kind in ("fp", "xrac"):
            for Ll in (1, 2):
                for dl in (128, 192):
                    mx.random.seed(0)
                    m = PatchLM(P, dl, Ll, kind)
                    mx.eval(m.parameters())
                    Mg = CTX // P + 2 + n_bytes // P + 2
                    st = m.prefill(ctx, Mg)
                    Q = m.qlocal()
                    mx.eval(st, Q)
                    steps = make_steps(m, Q)
                    r = {"arm": f"{'B' if kind == 'fp' else 'C'}_P{P}_{kind}_L{Ll}_d{dl}", "P": P, "kind": kind,
                         "L_local": Ll, "d_local": dl, "params": nparams(m)}
                    for sync, name in ((1, "sync1"), (P, f"syncP")):
                        t = med(lambda: patch_decode(m, st, steps, n_bytes, sync, lstream=lstream), reps)
                        r[f"ms_per_byte_{name}"] = 1e3 * t / n_bytes
                        r[f"bytes_per_s_{name}"] = n_bytes / t
                    t = med(lambda: patch_decode(m, st, steps, n_bytes, 1, True, lstream), reps)
                    r["local_only_ms_per_byte"] = 1e3 * t / n_bytes
                    gst = steps[1]
                    patch = mx.array(ctx_b[:P].astype(np.int32))
                    def gonly():
                        gc, t0 = st["gc"], time.perf_counter()
                        for i in range(n_bytes // P):
                            c, gc = gst(patch, mx.array(st["gpos"] + i), gc)
                            mx.eval(c, gc)
                        return time.perf_counter() - t0, None
                    r["global_ms_per_patch"] = 1e3 * med(gonly, reps) / (n_bytes // P)
                    lp = sum(v.size for k, v in tree_flatten(m.parameters()) if k.split(".")[0] in ("blocks", "nf", "head"))
                    gp = nparams(m) - lp - 257 * dl - 256 * 384
                    kvb = 2 * 8 * 2 * (CTX // P + 1) * 384
                    r["floor_ms_per_byte_150GBs"] = 1e3 * (4 * lp + (2 * gp + kvb) / P) / 150e9
                    r["local_floor_ms_per_byte_150GBs"] = 1e3 * 4 * lp / 150e9
                    r["flops_per_byte"] = 2 * lp + (2 * gp + 4 * 8 * (CTX // P + 1) * 384) / P
                    res["runs"].append(r)
                    print(json.dumps(r), flush=True)
                    del m, st, Q, steps
                    mx.clear_cache()
    res.update(peak())
    json.dump(res, open(f"{OUT}/bench_{out_tag or device}.json", "w"), indent=1)
    return res


# ============================================================================ data / eval
def byte_windows(data, T=1024):
    n = len(data)
    nw = -(-n // T)
    X = np.zeros(nw * T, np.int32)
    X[:n] = data
    Mk = np.zeros(nw * T, np.float32)
    Mk[:n] = 1
    return X.reshape(nw, T), Mk.reshape(nw, T)


def tok_windows(toks, T=256, V=V_BPE):
    n = len(toks)
    nw = -(-n // T)
    Y = np.zeros(nw * T, np.int32)
    Y[:n] = toks
    Y = Y.reshape(nw, T)
    Mk = np.zeros(nw * T, np.float32)
    Mk[:n] = 1
    Z = np.concatenate([np.full((nw, 1), V, np.int32), Y[:, :-1]], 1)
    return Z, Y, Mk.reshape(nw, T)


def eval_bpb(model, split, bs=32, cache={}):
    """Bits per raw byte of the split. Byte arms: 1024-byte windows; dense: 256-token windows (~1 KB)."""
    nbytes = SPLITS[split][1] - SPLITS[split][0]
    dense = isinstance(model, Dense)
    key = (split, dense)
    if key not in cache:
        cache[key] = tok_windows(np.load(f"{OUT}/tok_{split}.npy").astype(np.int32)) if dense else \
            byte_windows(split_bytes(split))
    return eval_arrays(model, cache[key], dense, nbytes, bs)


def eval_arrays(model, arrs, dense, nbytes, bs=32):
    tot = 0.0
    if dense:
        Z, Y, Mk = arrs
    else:
        (Y, Mk), Z = arrs, arrs[0]
    for i in range(0, len(Z), bs):
        lg = model(mx.array(Z[i:i + bs]))
        ce = nn.losses.cross_entropy(lg, mx.array(Y[i:i + bs]), reduction="none") * mx.array(Mk[i:i + bs])
        tot += float(mx.sum(ce))
    return tot / LN2 / nbytes


# ============================================================================ training
def build_arm(arm, P, dl, Ll, kind):
    if arm == "A":
        return Dense()
    if arm == "D":
        return PatchLM(P, dl, Ll, "fp", use_global=False)
    return PatchLM(P, dl, Ll, "fp" if arm == "B" else kind)


LOCAL_KEYS = ("emb_l", "blocks", "nf", "head")


def train(arm, steps, seed=0, lr=1e-3, B=32, P=16, dl=128, Ll=2, kind="xrac", tag=None, eval_every=100, lr_local=None):
    tag = tag or f"{arm}_P{P}_s{seed}"
    mx.random.seed(seed)
    m = build_arm(arm, P, dl, Ll, kind)
    mx.eval(m.parameters())
    dense = arm == "A"
    raw = split_bytes("train")
    if dense:
        toks = np.load(f"{OUT}/tok_train.npy").astype(np.int32)
        toklen = get_bpe().toklen
        starts = np.concatenate([[0], np.cumsum(toklen[toks])[:-1]])
    T = 1024
    wu = max(1, steps // 20)
    mk = lambda l: optim.AdamW(learning_rate=optim.join_schedules(
        [optim.linear_schedule(l * 0.01, l, wu), optim.cosine_decay(l, steps - wu, l * 0.1)], [wu]),
        betas=[0.9, 0.95], weight_decay=0.1)
    lr_local = lr_local or lr
    if dense or lr_local == lr:
        opt = mk(lr)
    else:  # byte decoder (tiny recurrent, STE) gets its own LR; global stack / encoder / proj keep lr
        opt = optim.MultiOptimizer([mk(lr_local), mk(lr)], [lambda path, w: path.split(".")[0] in LOCAL_KEYS])

    def loss_fn(mm, x, y):
        return nn.losses.cross_entropy(mm(x), y, reduction="mean")

    lvg = nn.value_and_grad(m, loss_fn)
    state = [m.state, opt.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(x, y):
        loss, g = lvg(m, x, y)
        g, _ = optim.clip_grad_norm(g, 1.0)
        opt.update(m, g)
        return loss

    rng = np.random.default_rng(1000 + seed)  # identical raw-byte data order across arms for a seed
    curve, wall, seen = [], 0.0, 0
    res = {"arm": arm, "tag": tag, "P": P, "d_local": dl, "L_local": Ll, "kind": kind if arm == "C" else
           ("fp" if arm in "BD" else "dense"), "steps": steps, "B": B, "lr": lr, "lr_local": lr_local or lr, "seed": seed, "params": nparams(m)}
    print(json.dumps(res), flush=True)

    def ev(i):
        t0 = time.time()
        rec = {"step": i, "wall_sec": round(wall, 2), "raw_bytes_seen": seen, "val_bpb": round(eval_bpb(m, "val"), 4)}
        rec["eval_sec"] = round(time.time() - t0, 1)
        curve.append(rec)
        print(f"[{tag}] {json.dumps(rec)}", flush=True)

    for i in range(steps):
        if i % eval_every == 0:
            ev(i)
        off = rng.integers(0, len(raw) - T - 1, size=B)
        if dense:
            ix = np.minimum(np.searchsorted(starts, off), len(toks) - 257)
            y = np.stack([toks[k:k + 256] for k in ix])
            x = np.concatenate([np.full((B, 1), V_BPE, np.int32), y[:, :-1]], 1)
            nb = int(toklen[y].sum())
        else:
            y = x = np.stack([raw[o:o + T] for o in off]).astype(np.int32)
            nb = B * T
        t0 = time.perf_counter()
        loss = step(mx.array(x), mx.array(y))
        mx.eval(loss, state)
        wall += time.perf_counter() - t0
        seen += nb
        if i % 50 == 0:
            print(f"[{tag}] step {i} loss {loss.item():.4f} wall {wall:.0f}s {wall / (i + 1):.3f}s/step", flush=True)
    ev(steps)
    res.update({"curve": curve, "final_val_bpb": curve[-1]["val_bpb"], "test_bpb": round(eval_bpb(m, "test"), 4),
                "train_wall_sec": round(wall, 1), "s_per_step": round(wall / steps, 4), "raw_bytes_seen": seen,
                **peak()})
    os.makedirs(OUT, exist_ok=True)
    m.save_weights(f"{OUT}/ckpt_{tag}.safetensors")
    json.dump(res, open(f"{OUT}/train_{tag}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "curve"}), flush=True)
    return m, res


# ============================================================================ pure-integer local decoder
class IntOps:
    """Only +, -, >>, <<, comparisons, select. Tracks max |value| to certify int32 range."""

    def __init__(self):
        self.maxabs = 0

    def chk(self, x):
        self.maxabs = max(self.maxabs, int(np.abs(x).max()))
        return x

    @staticmethod
    def rshift(x, k):  # round-half-up arithmetic shift, k >= 0
        k = np.asarray(k, dtype=np.int64)
        half = np.where(k > 0, np.left_shift(np.int64(1), np.maximum(k - 1, 0)), 0)
        return np.right_shift(x + half, k)

    def shift(self, x, s):
        s = np.asarray(s, dtype=np.int64)
        return np.where(s >= 0, np.left_shift(x, np.maximum(s, 0)), self.rshift(x, np.maximum(-s, 0)))

    def csd(self, x, e1, s, e2):
        lo = self.shift(x, e2)
        return self.shift(x, e1) + np.where(s > 0, lo, np.where(s < 0, -lo, 0))

    @staticmethod
    def floor_log2(s):
        return sum((s >= (np.int64(1) << i)).astype(np.int64) for i in range(1, 48))

    def tern(self, x, P, N):
        # masked add/sub evaluated with float64 BLAS as an exact adder (|x| < 2^31, fan-in <= 512 -> exact)
        assert np.abs(x).max() < 2**31
        return self.chk(np.rint(x.astype(np.float64) @ (P - N).astype(np.float64)).astype(np.int64))

    def norm(self, x, G, fixA, d):
        s = np.maximum(np.right_shift(np.abs(x).sum(-1, keepdims=True), int(math.ceil(math.log2(d)))), 1)
        e = self.floor_log2(s) - FRAC
        if not fixA:
            return self.chk(self.shift(x, G[None] - e))
        y = self.csd(x, G[0][None] - e, G[1][None], G[2][None] - e)
        big = (s + np.left_shift(s, 1)) >= np.left_shift(np.int64(1), e + FRAC + 2)
        return self.chk(np.where(big, y - self.rshift(y, 2), y))


def export_int(m):
    """Offline conversion (float allowed): ternary masks, shift/CSD exponents, Q16 biases."""
    cfg = m.cfg
    assert cfg["zm"]
    f64 = lambda a: np.array(a.astype(F32)).astype(np.float64)

    def lin(L):
        w = f64(L.weight)
        gm = np.abs(w).mean() + 1e-8
        t = np.clip(np.round(w / gm), -1, 1).astype(np.int64).T
        sc = tuple(int(v) for v in csd2_np(gm)) if cfg["fixC"] else (int(np.round(np.log2(gm))), 0, 0)
        b = np.round(f64(L["bias"]) * 2**FRAC).astype(np.int64) if "bias" in L else None
        return {"P": (t == 1).astype(np.int64), "N": (t == -1).astype(np.int64), "sc": sc, "b": b}

    def gn(n):
        w = np.abs(f64(n.weight))
        return csd2_np(w) if cfg["fixA"] else np.round(np.log2(w + 1e-12)).astype(np.int64)

    return {"d": m.dl, "nf": gn(m.nf), "head": lin(m.head),
            "blocks": [{"n1": gn(b.n1), "n2": gn(b.n2), **{k: lin(getattr(b, k)) for k in
                        ("wf", "wc", "wg", "wo", "w1", "w2")}} for b in m.blocks]}


def int_local(W, cfg, X, ops):
    """X int64 Q16 local inputs (n,T,d) = emb_l[prev] + proj_j(g_m) -> Q16 logits; only +,-,shifts,compares."""
    fixA, d, two = cfg["fixA"], W["d"], 2 << FRAC

    def lin(x, L):
        y = ops.csd(ops.tern(x, L["P"], L["N"]), *L["sc"])
        return y if L["b"] is None else y + L["b"]

    kthr = [np.int64(round(t * 2**FRAC)) for t in REC_THR]
    RK1, RK2 = np.array([k1 for _, k1, _ in REC_LV]), np.array([k2 for _, _, k2 in REC_LV])
    gthr = [np.int64(round(-t * 2**FRAC)) for t in thr_k(0, 4)]
    h = ops.chk(X)
    n, T, _ = h.shape
    for Bk in W["blocks"]:
        xn = ops.norm(h, Bk["n1"], fixA, d)
        f, c, g = lin(xn, Bk["wf"]), lin(xn, Bk["wc"]), lin(xn, Bk["wg"])
        u = np.clip(c, -two, two)
        k = sum((f >= t).astype(np.int64) for t in kthr)
        k1, k2 = RK1[k], RK2[k]
        hs, hseq = np.zeros((n, d), np.int64), np.empty_like(u)
        for t in range(T):
            dd = u[:, t] - hs
            hs = hs + ops.rshift(dd, k1[:, t]) + np.where(k2[:, t] > 0, ops.rshift(dd, k2[:, t]), 0)
            hseq[:, t] = ops.chk(hs)
        j = sum((g <= t).astype(np.int64) for t in gthr)
        o = np.where(j <= 3, ops.rshift(hseq, np.minimum(j, 3)), 0)
        h = ops.chk(h + lin(o, Bk["wo"]))
        h = ops.chk(h + lin(np.maximum(lin(ops.norm(h, Bk["n2"], fixA, d), Bk["w1"]), 0), Bk["w2"]))
    return lin(ops.norm(h, W["nf"], fixA, d), W["head"])


def nll_bits(lg, Y, Mk):
    mx_ = lg.max(-1, keepdims=True)
    lse = np.log(np.exp(lg - mx_).sum(-1)) + mx_[..., 0]
    return float(((lse - np.take_along_axis(lg, Y[..., None], -1)[..., 0]) * Mk).sum()) / LN2


def int_parity(m, X, Mk, bs=32):
    """Returns (int_bits, sim_bits, argmax_agree, max|int|) summed over windows X (n,T) bytes."""
    W, ops = export_int(m), IntOps()
    bi = bsim = agree = cnt = 0.0
    for s in range(0, len(X), bs):
        xb = mx.array(X[s:s + bs])
        inp = m.local_inputs(xb)
        sim = np.array(local_fwd(m.qlocal(), m.cfg, inp)[0]).astype(np.float64)
        xi = np.round(np.array(inp).astype(np.float64) * 2**FRAC).astype(np.int64)
        lg = int_local(W, m.cfg, xi, ops).astype(np.float64) / 2**FRAC  # float only for scoring
        Y, mk = X[s:s + bs], Mk[s:s + bs]
        bi += nll_bits(lg, Y, mk)
        bsim += nll_bits(sim, Y, mk)
        agree += float(((lg.argmax(-1) == sim.argmax(-1)) * mk).sum())
        cnt += float(mk.sum())
    return bi, bsim, agree / cnt, ops.maxabs


def parity_run(tag):
    r = json.load(open(f"{OUT}/train_{tag}.json"))
    mx.random.seed(0)
    m = build_arm(r["arm"], r["P"], r["d_local"], r["L_local"], r["kind"])
    m.load_weights(f"{OUT}/ckpt_{tag}.safetensors")
    X, Mk = byte_windows(split_bytes("val"))
    t0 = time.time()
    bi, bs_, ag, mxa = int_parity(m, X, Mk)
    nb = SPLITS["val"][1] - SPLITS["val"][0]
    out = {"tag": tag, "int_val_bpb": round(bi / nb, 5), "sim_val_bpb": round(bs_ / nb, 5),
           "delta_bpb": round((bi - bs_) / nb, 5), "argmax_agree": round(ag, 5), "max_abs_int": mxa,
           "int32_safe": mxa < 2**31, "sec": round(time.time() - t0, 1), **peak()}
    json.dump(out, open(f"{OUT}/parity_{tag}.json", "w"), indent=1)
    print(json.dumps(out), flush=True)


# ============================================================================ self test
def self_test():
    mx.random.seed(0)
    np.random.seed(0)
    # 1. BPE roundtrip + determinism (+ real-split roundtrip is asserted in --prep)
    txt = (b" anarchism originated as a term of abuse first used against early working class radicals including the diggers"
           b" of the english revolution and the sans culottes of the french revolution  whilst the term is still used") * 20
    m1, m2 = bpe_train(txt, 400), bpe_train(txt, 400)
    assert m1 == m2 and len(m1) > 50
    bpe = BPE(m1)
    for s in [txt, b"", b" ", b"  double  spaces ", b"unseen zyxwv qq", bytes(range(1, 256))]:
        assert bpe.decode(bpe.encode(s)) == s
    assert len(bpe.encode(txt)) < len(txt) / 3
    if os.path.exists(f"{OUT}/bpe4096.json"):
        b = get_bpe()
        s = split_bytes("val")[:50_000].tobytes()
        assert b.decode(b.encode(s)) == s and len(b.vocab) == V_BPE
    print("ok  BPE roundtrip + deterministic merges (and real BPE-4096 on 50 KB of val if prepped)")

    # 2. scan == sequential recurrence, with and without h0, T multiple / non-multiple of chunk
    for T in (48, 37, 7):
        a = mx.random.uniform(A_MIN, 1, (3, T, 5))
        b = mx.random.normal((3, T, 5))
        h0 = mx.random.normal((3, 5))
        for init in (None, h0):
            h, ref = (np.zeros((3, 5)) if init is None else np.array(init)), []
            for t in range(T):
                h = np.array(a[:, t]) * h + np.array(b[:, t])
                ref.append(h)
            assert np.allclose(np.array(scan_chunked(a, b, init)), np.stack(ref, 1), atol=1e-4), T
            assert np.allclose(np.array(scan(a, b, init)), np.stack(ref, 1), atol=1e-4), T
        w = mx.random.normal((3, T, 5))
        lf = lambda fn: (lambda a, b, h: mx.sum(fn(a, b, h) * w))
        g1 = mx.grad(lf(scan_chunked), argnums=(0, 1, 2))(a, b, h0)
        g2 = mx.grad(lf(scan), argnums=(0, 1, 2))(a, b, h0)
        assert all(np.allclose(np.array(u), np.array(v), atol=1e-3) for u, v in zip(g1, g2)), T
    print("ok  Metal fused scan & chunked scan == sequential (with/without h0); Metal VJP == chunked autodiff grads")

    # 3. quantizer tables: fixR thresholds == nearest level in log2; csd2 MLX == numpy twin
    f = np.random.uniform(-8, 8, 20000)
    rl = np.array([v for v, _, _ in REC_LV])
    nr = np.abs(np.log2(1 / (1 + np.exp(f)))[:, None] - np.log2(rl)[None]).argmin(1)
    assert (nr == sum((f >= t).astype(int) for t in REC_THR)).mean() > 0.9999
    a_lv = 1 - rl
    assert abs(a_lv.min() - 0.25) < 1e-12 and abs(a_lv.max() - (1 - 2 ** -8)) < 1e-12
    x = np.random.uniform(1e-3, 10, 5000)
    e1, s_, e2 = csd2_np(x)
    assert np.allclose(np.array(csd2_val(mx.array(x.astype(np.float32)))), 2.0 ** e1 + s_ * 2.0 ** e2, rtol=1e-6)
    print(f"ok  fixR 16 levels a in [{a_lv.min():.4f}, {a_lv.max():.4f}]; csd2 MLX == numpy")

    # 4. strict byte-level causality within and across patches + dense token causality
    g = dict(d=32, L=2, h=4, mlp=48)
    P, T = 8, 64
    x = mx.array(np.random.randint(0, 256, (2, T)).astype(np.int32))
    for arm, mk in (("B", lambda: PatchLM(P, 32, 2, "fp", dt=F32, g=g)), ("C", lambda: PatchLM(P, 32, 2, "xrac", dt=F32, g=g)),
                    ("Cxra", lambda: PatchLM(P, 32, 1, "xra", dt=F32, g=g)), ("D", lambda: PatchLM(P, 32, 2, "fp", False, dt=F32, g=g))):
        m = mk()
        base = np.array(m(x))
        for t in (P - 1, P, P + 3, 2 * P - 1, 3 * P + 5):
            x2 = np.array(x)
            x2[:, t] = (x2[:, t] + 1) % 256
            out = np.array(m(mx.array(x2)))
            assert np.abs(out[:, :t + 1] - base[:, :t + 1]).max() == 0.0, (arm, t)
            assert np.abs(out[:, t + 1] - base[:, t + 1]).max() > 0, (arm, t)
    md = Dense(V=97, dt=F32, g=g)
    z = mx.array(np.random.randint(0, 97, (2, 40)).astype(np.int32))
    base = np.array(md(z))
    for t in (1, 13, 39):
        z2 = np.array(z)
        z2[:, t] = (z2[:, t] + 1) % 97
        out = np.array(md(mx.array(z2)))
        assert np.abs(out[:, :t] - base[:, :t]).max() == 0.0 and np.abs(out[:, t] - base[:, t]).max() > 0
    # global influence: changing patch 0 must change predictions from patch 1 on even with local state equal
    mB = PatchLM(P, 32, 2, "fp", dt=F32, g=g)
    c1 = np.array(mB.cond(x))
    x2 = np.array(x); x2[:, 2] += 1
    c2 = np.array(mB.cond(mx.array(x2)))
    assert np.abs(c1[:, :P] - c2[:, :P]).max() == 0 and np.abs(c1[:, P:2 * P] - c2[:, P:2 * P]).max() > 0
    print("ok  strict causality: logits 0..t bit-identical, t+1 changes (in-patch & boundary t), "
          "g_m depends only on patches < m; dense token causality")

    # 5. step-decode == full forward (dense KV-cached, patch global KV + local recurrent state)
    for arm, m in (("B", PatchLM(P, 32, 2, "fp", dt=F32, g=g)), ("C", PatchLM(P, 32, 2, "xrac", dt=F32, g=g)),
                   ("D", PatchLM(P, 32, 2, "fp", False, dt=F32, g=g))):
        seq = mx.array(np.random.randint(0, 256, (T,)).astype(np.int32))
        full = np.array(m(seq[None]))[0]
        for nctx in (16, 32):
            st = m.prefill(seq[:nctx], T // P + 4, seg=16)
            Q = m.qlocal()
            lstep, gstep = make_steps(m, Q)
            cond, hs, prev, j, gpos, gc, buf, worst = st["cond"], st["hs"], st["prev"], 0, st["gpos"], st.get("gc"), [], 0.0
            for i in range(nctx, T):
                _, lg, hs = lstep(prev, cond, mx.array(j), hs)
                worst = max(worst, float(np.abs(np.array(lg)[0] - full[i]).max()))
                prev = seq[i:i + 1]
                buf.append(prev); j += 1
                if j == P:
                    if gstep is not None:
                        cond, gc = gstep(mx.concatenate(buf), mx.array(gpos), gc)
                        gpos += 1
                    j, buf = 0, []
            assert worst < 1e-3, (arm, nctx, worst)
        print(f"ok  {arm} step-decode == forward across patch boundaries: max|dlogit| {worst:.2e}")
    z1 = mx.array(np.random.randint(0, 97, (40,)).astype(np.int32))
    zz = mx.concatenate([mx.array([97]), z1])
    full = np.array(md(zz[None]))[0]
    lg, caches = md.prefill(zz[:11], 48)
    worst = float(np.abs(np.array(lg)[0] - full[10]).max())
    step = mx.compile(md.step)
    for i in range(11, 41):
        lg, caches = step(zz[i:i + 1], mx.array(i), caches)
        worst = max(worst, float(np.abs(np.array(lg)[0] - full[i]).max()))
    assert worst < 1e-3, worst
    print(f"ok  dense KV-cached step == forward: max|dlogit| {worst:.2e}")

    # 6. BPB accounting: uniform model -> log2(V) * n_predicted / nbytes, padding ignored
    class Uni:
        def __init__(self, V): self.V = V
        def __call__(self, z): return mx.zeros((*z.shape, self.V))
    data = np.random.randint(0, 256, 3000).astype(np.uint8)  # not a multiple of 1024 -> tail padding
    bb = eval_arrays(Uni(256), byte_windows(data), False, 3000, bs=2)
    assert abs(bb - 8.0) < 1e-5, bb
    tk = np.random.randint(0, 97, 1000)
    bt = eval_arrays(Uni(97), tok_windows(tk, V=97), True, 3700, bs=3)
    assert abs(bt - 1000 * math.log2(97) / 3700) < 1e-5, bt
    mB = PatchLM(P, 32, 2, "fp", dt=F32, g=g)
    w1 = eval_arrays(mB, byte_windows(data, 64), False, 3000, bs=7)
    X2, M2 = byte_windows(data, 64)
    X2 = X2.copy(); X2[-1, (3000 % 64):] = 77  # different padding bytes
    w2 = eval_arrays(mB, (X2, M2), False, 3000, bs=5)
    assert abs(w1 - w2) < 1e-6
    print(f"ok  BPB accounting: uniform byte {bb:.5f} == 8, uniform token == log2(97)*1000/3700; padding-invariant")

    # 7. pure-int32 zero-multiply local decoder == STE sim (random init, trained-like cond magnitudes)
    for kind, dl, Ll in (("xrac", 64, 2), ("xrac", 128, 2), ("xra", 128, 1), ("xrac", 192, 1)):
        m = PatchLM(P, dl, Ll, kind, dt=F32, g=g)
        X, Mk = byte_windows(split_bytes("val")[:8 * 128], 128)
        bi, bs_, ag, mxa = int_parity(m, X, Mk)
        n = Mk.sum()
        assert abs(bi - bs_) / n < 0.005 and mxa < 2**31 and ag > 0.9, (kind, dl, bi / n, bs_ / n, ag)
        print(f"ok  {kind} d={dl} L={Ll} int32 local decoder ~ STE sim: bpb {bi / n:.4f} vs {bs_ / n:.4f}, "
              f"argmax {ag:.3f}, max|int| {mxa} < 2^31")
    print(json.dumps(peak()))
    print("SELF-TEST PASS")


# ============================================================================ summary
def summary():
    for f in sorted(glob.glob(f"{OUT}/bench_*.json")):
        r = json.load(open(f))
        print(f"\n## {os.path.basename(f)}  ctx={r['ctx_bytes']} B ({r['ctx_bpe_tokens']} BPE tok), "
              f"{r['n_bytes']} bytes, {r['bytes_per_token_test']:.3f} B/tok, peak {r.get('mlx_peak_gb')} GB")
        d = {x["arm"]: x for x in r["runs"]}
        if "A_dense_V4096" not in d:
            d.update({x["arm"]: x for x in json.load(open(f"{OUT}/bench_gpu.json"))["runs"] if x["arm"].startswith("A")})
        for x in r["runs"]:
            if x["arm"].startswith("A"):
                print(f"| {x['arm']} | {x['ms_per_tok_sync1']:.3f} ms/tok | {x['ms_per_byte']:.4f} ms/B | "
                      f"{x['bytes_per_s_sync1']:.0f} B/s (sync4 {x['bytes_per_s_sync4']:.0f}) | head {x['head_pct']:.0f}% | "
                      f"floor {x['floor_ms_per_byte_150GBs']:.4f} ms/B |")
        A4, A32 = d["A_dense_V4096"], d["A_dense_V32768"]
        print("| arm | params | B/s sync1 | x vs A4096 | x vs A32768 | B/s syncP | x A4096 (sync4) | local-only ms/B | "
              "local % of A4096 | % of A32768 | global ms/patch | floor ms/B |")
        for x in r["runs"]:
            if x["arm"].startswith("A"):
                continue
            lo = x["local_only_ms_per_byte"]
            print(f"| {x['arm']} | {x['params'] / 1e6:.1f}M | {x['bytes_per_s_sync1']:.0f} | "
                  f"{x['bytes_per_s_sync1'] / A4['bytes_per_s_sync1']:.2f} | {x['bytes_per_s_sync1'] / A32['bytes_per_s_sync1']:.2f} | "
                  f"{x['bytes_per_s_syncP']:.0f} | {x['bytes_per_s_syncP'] / A4['bytes_per_s_sync4']:.2f} | {lo:.4f} | "
                  f"{100 * lo / A4['ms_per_byte']:.1f}% | {100 * lo / A32['ms_per_byte']:.1f}% | "
                  f"{x['global_ms_per_patch']:.3f} | {x['floor_ms_per_byte_150GBs']:.5f} |")
    runs = {}
    for f in sorted(glob.glob(f"{OUT}/train_*.json")):
        r = json.load(open(f))
        if r["tag"].startswith("probe"):
            continue
        runs[r["tag"]] = r
        par = f"{OUT}/parity_{r['tag']}.json"
        p = json.load(open(par)) if os.path.exists(par) else {}
        print(f"| {r['tag']} | {r['kind']} | {r['params'] / 1e6:.2f}M | {r['steps']} | {r['raw_bytes_seen'] / 1e6:.1f}M | "
              f"{r['train_wall_sec']:.0f}s | {r['final_val_bpb']:.4f} | {r['test_bpb']:.4f} | "
              f"{p.get('delta_bpb', '')} | {r.get('mlx_peak_gb')} / {r.get('rss_peak_gb')} GB |")
    A = [r for r in runs.values() if r["arm"] == "A"]
    for a in A:
        tgt = a["final_val_bpb"] + 0.03
        print(f"\ncross target (A {a['tag']} final {a['final_val_bpb']} + 0.03 = {tgt:.4f}, T_dense {a['train_wall_sec']}s):")
        for r in runs.values():
            hit = next((c for c in r["curve"] if c["val_bpb"] <= tgt), None)
            print(f"  {r['tag']}: " + (f"crossed at {hit['wall_sec']}s step {hit['step']} -> "
                                        f"{a['train_wall_sec'] / max(hit['wall_sec'], 1e-9):.2f}x" if hit else "not crossed"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--device", default="gpu")
    ap.add_argument("--train")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-local", type=float, default=None)
    ap.add_argument("--B", type=int, default=32)
    ap.add_argument("--P", type=int, default=16)
    ap.add_argument("--dl", type=int, default=128)
    ap.add_argument("--Ll", type=int, default=2)
    ap.add_argument("--kind", default="xrac")
    ap.add_argument("--tag")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--parity")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.self_test:
        self_test()
    if a.prep:
        prep()
    if a.bench:
        bench(a.device)
    if a.train:
        train(a.train, a.steps, a.seed, a.lr, a.B, a.P, a.dl, a.Ll, a.kind, a.tag, a.eval_every, a.lr_local)
    if a.parity:
        parity_run(a.parity)
    if a.summary:
        summary()


if __name__ == "__main__":
    sys.exit(main())
