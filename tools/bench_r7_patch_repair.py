#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Round 7 — global-path repair & patch-granularity falsification (PyTorch CPU, boat.dev VM only).

Arms (strictly causal; scored in bits per raw text8 byte on identical 200 KB val/test slices):
  A        Dense-BPE-4096: L4 d256 h4 SwiGLU768 Transformer (RoPE, RMSNorm), tied emb/head (~4.5M)
  D        local-only byte decoder: 2L d128 FP MLGRU, continuous cross-patch state, g_m = 0
  P16-old  R6 wiring: proj = 0, continuous unreset local state, prev-byte at j=0, no pre-head residual
  P{16,8,4}-fix  MegaByte-style repair:
           (1) local state reset + BOS input at j=0 of every patch (no local cross-patch path),
           (2) gn = LayerNorm(g_m) (g_m from completed patches < m), offset proj_j(gn) added to emb_l,
               non-zero init with RMS(proj_j(gn)) ~= RMS(emb_l),
           (3) offset W_res_j(gn) added to the normed pre-head state (direct gradient highway).
Global path for every patch arm: emb_g bytes -> Linear(P*256, 256) patch encoder -> same L4 d256 stack.

  --prep                    text8 checks, BPE-4096 on text8[0:2M], token caches (roundtrip asserted)
  --self-test               BPE edge cases, causality, zero-shortcut, step==forward, BPB/shuffle sanity
  --pilot ARM --steps N     time warmed training steps (B from --B)
  --train ARM               train to --raw-bytes, eval val/test, shuffle-g + per-offset diagnostics
  --bench                   batch-1 CPU decode at 16 KB raw context (threads from --threads)
  --summary                 markdown tables + gates from $R7_OUT
"""
from __future__ import annotations

import argparse, copy, hashlib, heapq, json, math, os, re, resource, sys, time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = os.environ.get("R7_OUT", "/home/user/r7")
TEXT8 = os.environ.get("TEXT8", "/tmp/text8")
LN2 = math.log(2.0)
BOS = 256
V_BPE = 4096
CTX = 16384
T_BYTES = 1024
DG, NL, NH, MLP = 256, 4, 4, 768
DL, LL = 128, 2
A_MIN = 2.0 ** -7
SPLITS = {"train": (0, 50_000_000), "val": (90_000_000, 90_200_000), "test": (95_000_000, 95_200_000)}
ARMS = ("A", "D", "P16-old", "P16-fix", "P8-fix", "P4-fix")


def rss_gb():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 3)


# ============================================================================ byte-level BPE (== R5/R6)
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
    info = {"sha256": sha, "bytes": len(raw), "bpe_train_sec": round(time.time() - t0, 1), "splits": {}}
    for name, (a, b) in SPLITS.items():
        t0, parts, cut = time.time(), [], a
        while cut < b:  # ~5 MB pieces cut right before a space: identical to whole-stream chunking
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


# ============================================================================ shared pieces
def rms(x, w, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


_ROPE = {}


def rope(x, off):
    """x (B,h,T,dh), non-interleaved half split, base 1e4; off = absolute position of x[:, :, 0]."""
    dh, T = x.shape[-1], x.shape[2]
    if dh not in _ROPE:
        with torch.inference_mode(False):  # table is reused by autograd-tracked training after eval
            inv = 1.0 / 1e4 ** (torch.arange(0, dh, 2).double() / dh)
            f = torch.outer(torch.arange(32768).double(), inv)
            _ROPE[dh] = (f.cos().float(), f.sin().float())
    c, s = _ROPE[dh][0][off:off + T], _ROPE[dh][1][off:off + T]
    x1, x2 = x.chunk(2, -1)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1)


class GBlock(nn.Module):
    def __init__(self, d=DG, h=NH, mlp=MLP, nl=NL):
        super().__init__()
        self.h, self.dh = h, d // h
        self.n1, self.n2 = nn.Parameter(torch.ones(d)), nn.Parameter(torch.ones(d))
        self.qkv, self.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.w12, self.w3 = nn.Linear(d, 2 * mlp, bias=False), nn.Linear(mlp, d, bias=False)
        for l in (self.qkv, self.w12):
            nn.init.normal_(l.weight, std=0.02)
        for l in (self.o, self.w3):
            nn.init.normal_(l.weight, std=0.02 / math.sqrt(2 * nl))

    def forward(self, x, off=0, cache=None):
        B, T, d = x.shape
        q, k, v = self.qkv(rms(x, self.n1)).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k = rope(q, off), rope(k, off)
        if cache is None:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:  # preallocated (1,h,M,dh) cache, written in place; T > 1 only as a prefill from position 0
            K, Vc = cache
            K[:, :, off:off + T], Vc[:, :, off:off + T] = k, v
            assert T == 1 or off == 0
            a = F.scaled_dot_product_attention(q, K[:, :, :off + T], Vc[:, :, :off + T], is_causal=T > 1)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, d))
        g1, g2 = self.w12(rms(x, self.n2)).chunk(2, -1)
        return x + self.w3(F.silu(g1) * g2)


class Stack(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([GBlock() for _ in range(NL)])
        self.norm = nn.Parameter(torch.ones(DG))

    def forward(self, x, off=0, caches=None):
        for i, b in enumerate(self.blocks):
            x = b(x, off, None if caches is None else caches[i])
        return rms(x, self.norm)

    def new_caches(self, M):
        return [(torch.zeros(1, NH, M, DG // NH), torch.zeros(1, NH, M, DG // NH)) for _ in range(NL)]


def clone_caches(c):
    return [(k.clone(), v.clone()) for k, v in c]


class Dense(nn.Module):
    def __init__(self, V=V_BPE):
        super().__init__()
        self.V = V
        self.emb = nn.Parameter(torch.randn(V + 1, DG) * 0.02)  # row V = BOS input; head tied to rows [0, V)
        self.stack = Stack()

    def forward(self, z):
        return self.stack(self.emb[z]) @ self.emb[: self.V].T


# ============================================================================ local MLGRU byte decoder
def scan(a, b, h0=None, P=None, C=16):
    """h_t = a_t h_{t-1} + b_t along axis 1. P: reset h = 0 at every multiple of P (h0 ignored)."""
    B, T, D = a.shape
    if P is not None:
        a4, b4 = a.reshape(B, T // P, P, D), b.reshape(B, T // P, P, D)
        h, hs = torch.zeros_like(a4[:, :, 0]), []
        for t in range(P):
            h = a4[:, :, t] * h + b4[:, :, t]
            hs.append(h)
        return torch.stack(hs, 2).reshape(B, T, D)
    if T % C:
        C = T
    n = T // C
    a4, b4 = a.reshape(B, n, C, D), b.reshape(B, n, C, D)
    h, p, hs, ps = torch.zeros_like(a4[:, :, 0]), torch.ones_like(a4[:, :, 0]), [], []
    for t in range(C):  # in-chunk scan, vectorised over chunks
        h, p = a4[:, :, t] * h + b4[:, :, t], p * a4[:, :, t]
        hs.append(h); ps.append(p)
    loc, cp = torch.stack(hs, 2), torch.stack(ps, 2)
    H = torch.zeros(B, D) if h0 is None else h0
    Hin = []
    for c in range(n):  # chunk carry (all factors <= 1: stable)
        Hin.append(H)
        H = cp[:, c, -1] * H + loc[:, c, -1]
    return (loc + cp * torch.stack(Hin, 1)[:, :, None]).reshape(B, T, D)


class LBlock(nn.Module):
    def __init__(self, d=DL):
        super().__init__()
        self.n1, self.n2 = nn.Parameter(torch.ones(d)), nn.Parameter(torch.ones(d))
        self.wfcg, self.wo = nn.Linear(d, 3 * d), nn.Linear(d, d, bias=False)
        self.w1, self.w2 = nn.Linear(d, 2 * d, bias=False), nn.Linear(2 * d, d, bias=False)
        s = d ** -0.5
        for l in (self.wfcg, self.wo, self.w1, self.w2):
            nn.init.uniform_(l.weight, -s, s)
        with torch.no_grad():
            self.wfcg.bias.zero_()
            self.wfcg.bias[:d] = 1.0  # forget-gate bias

    def forward(self, x, h0=None, P=None, step=False):
        f, c, g = self.wfcg(rms(x, self.n1, 1e-5)).chunk(3, -1)
        a = torch.clamp(torch.sigmoid(f), min=A_MIN)
        b = (1 - a) * F.silu(c)
        if step:  # x (B,1,D)
            hseq = (b if h0 is None else a * h0[:, None] + b)
            hl = hseq[:, -1]
        else:
            hseq = scan(a, b, h0, P)
            hl = hseq[:, -1]
        x = x + self.wo(torch.sigmoid(g) * hseq)
        return x + self.w2(F.silu(self.w1(rms(x, self.n2, 1e-5)))), hl


class PatchLM(nn.Module):
    """mode: 'fix' (repaired), 'old' (R6 wiring), 'local' (D: no global)."""

    def __init__(self, P, mode):
        super().__init__()
        self.P, self.mode = P, mode
        self.fix, self.glob_on = mode == "fix", mode != "local"
        if self.glob_on:
            self.emb_g = nn.Parameter(torch.randn(256, DG) * 0.02)
            self.enc = nn.Parameter(torch.randn(DG, P * DG) * (P * DG) ** -0.5)  # RMS(enc(patch)) ~ RMS(emb_g)
            self.start = nn.Parameter(torch.randn(DG) * 0.02)
            self.glob = Stack()
            if self.fix:
                self.gln = nn.LayerNorm(DG)
                # RMS(proj_j(gn)) = std * sqrt(DG) ~= RMS(emb_l) = DL^-0.5
                self.proj = nn.Parameter(torch.randn(P * DL, DG) * DL ** -0.5 / DG ** 0.5)
                self.res = nn.Parameter(torch.randn(P * DL, DG) * 0.1 / DG ** 0.5)  # RMS 0.1 vs unit normed h
            else:
                self.proj = nn.Parameter(torch.zeros(P * DL, DG))  # R6 zero-init saddle
        self.emb_l = nn.Parameter(torch.randn(257, DL) * DL ** -0.5)
        self.blocks = nn.ModuleList([LBlock() for _ in range(LL)])
        self.nf = nn.Parameter(torch.ones(DL))
        self.head = nn.Linear(DL, 256, bias=False)
        nn.init.uniform_(self.head.weight, -DL ** -0.5, DL ** -0.5)

    # ---- global path
    def enc_patches(self, x):  # (B, k*P) bytes -> (B, k, DG)
        B = x.shape[0]
        return self.emb_g[x].reshape(B, -1, self.P * DG) @ self.enc.T

    def gfeat(self, x):
        """(B,T) bytes -> g (B, T/P, DG); g_m sees completed patches < m only."""
        B, T = x.shape
        M = T // self.P
        u = torch.cat([self.start.expand(B, 1, DG), self.enc_patches(x[:, : (M - 1) * self.P])], 1)
        return self.glob(u)

    def cond(self, g):
        """g (B,M,DG) -> (cond, res) each (B, M*P, DL) or None."""
        B, M, _ = g.shape
        if not self.glob_on:
            return None, None
        if self.fix:
            gn = self.gln(g)
            return (gn @ self.proj.T).reshape(B, M * self.P, DL), (gn @ self.res.T).reshape(B, M * self.P, DL)
        return (g @ self.proj.T).reshape(B, M * self.P, DL), None

    # ---- local path
    def local_in(self, x):
        z = torch.cat([torch.full_like(x[:, :1], BOS), x[:, :-1]], 1)
        if self.fix:
            z[:, :: self.P] = BOS
        return z

    def local(self, x, cond, res):
        h = self.emb_l[self.local_in(x)]
        if cond is not None:
            h = h + cond
        for blk in self.blocks:
            h, _ = blk(h, None, self.P if self.fix else None)
        h = rms(h, self.nf, 1e-5)
        if res is not None:
            h = h + res
        return self.head(h)

    def forward(self, x, g=None):
        if self.glob_on and g is None:
            g = self.gfeat(x)
        return self.local(x, *self.cond(g)) if self.glob_on else self.local(x, None, None)


def nparams(m):
    return sum(p.numel() for p in m.parameters())


def build(arm, V=V_BPE):
    if arm == "A":
        return Dense(V)
    if arm == "D":
        return PatchLM(16, "local")
    P, mode = arm.split("-")
    return PatchLM(int(P[1:]), mode)


# ============================================================================ batch-1 stateful decoders
class PatchDec:
    """Streaming decoder. logits() predicts the byte at the current position; advance(b) commits it."""

    def __init__(self, m: PatchLM, ctx, Mg):
        self.m, P = m, m.P
        L = len(ctx)
        assert L % P == 0
        self.gpos, self.j, self.buf, self.hs = L // P + 1, 0, [], None
        self.prev = torch.tensor([BOS if L == 0 else int(ctx[-1])])
        x = torch.as_tensor(np.asarray(ctx, np.int64))[None]
        if m.glob_on:
            self.gc = m.glob.new_caches(Mg)
            u = torch.cat([m.start[None, None], m.enc_patches(x)], 1) if L else m.start[None, None]
            g = m.glob(u, 0, self.gc)
            self.set_cond(g[:, -1:])
        else:
            self.cond = self.res = None
        if not m.fix and L:  # continuous local state must absorb the whole context
            cond = None
            if m.glob_on:
                cond = m.cond(g[:, :-1])[0]
            h = m.emb_l[m.local_in(x)] + (0 if cond is None else cond)
            hs = [None] * LL
            for s in range(0, L, 1024):
                hh = h[:, s:s + 1024]
                for i, blk in enumerate(m.blocks):
                    hh, hs[i] = blk(hh, hs[i])
            self.hs = hs

    def set_cond(self, g1):
        c, r = self.m.cond(g1)
        self.cond, self.res = c[0], (None if r is None else r[0])

    def snapshot(self):
        s = copy.copy(self)
        s.buf = list(self.buf)
        if self.m.glob_on:
            s.gc = clone_caches(self.gc)
        return s

    def logits(self):
        m, j = self.m, self.j
        reset = m.fix and j == 0
        tok = torch.tensor([BOS]) if reset else self.prev
        hs = [None] * LL if (reset or self.hs is None) else self.hs
        h = m.emb_l[tok][None]
        if self.cond is not None:
            h = h + self.cond[j]
        new = []
        for i, blk in enumerate(m.blocks):
            h, hl = blk(h, hs[i], step=True)
            new.append(hl)
        self.hs = new
        h = rms(h, m.nf, 1e-5)
        if self.res is not None:
            h = h + self.res[j]
        return m.head(h)[0, -1]

    def advance(self, b):
        m = self.m
        self.prev = torch.tensor([int(b)])
        self.buf.append(int(b))
        self.j += 1
        if self.j == m.P:
            if m.glob_on:
                e = m.enc_patches(torch.tensor([self.buf]))
                self.set_cond(m.glob(e, self.gpos, self.gc))
                self.gpos += 1
            self.j, self.buf = 0, []


class DenseDec:
    def __init__(self, m: Dense, ctx_t, M):
        self.m = m
        self.c = m.stack.new_caches(M)
        z = torch.as_tensor(np.concatenate([[m.V], np.asarray(ctx_t, np.int64)]))[None]
        self.h = m.stack(m.emb[z], 0, self.c)[:, -1]
        self.pos = z.shape[1]

    def snapshot(self):
        s = copy.copy(self)
        s.c = clone_caches(self.c)
        return s

    def logits(self):
        return (self.h @ self.m.emb[: self.m.V].T)[0]

    def advance(self, t):
        self.h = self.m.stack(self.m.emb[torch.tensor([[int(t)]])], self.pos, self.c)[:, -1]
        self.pos += 1


# ============================================================================ data / eval
def byte_windows(data, T=T_BYTES):
    n = len(data)
    nw = -(-n // T)
    X = np.zeros(nw * T, np.int64)
    X[:n] = data
    Mk = np.zeros(nw * T, np.float32)
    Mk[:n] = 1
    return X.reshape(nw, T), Mk.reshape(nw, T)


def tok_windows(toks, T=256, V=V_BPE):
    n = len(toks)
    nw = -(-n // T)
    Y = np.zeros(nw * T, np.int64)
    Y[:n] = toks
    Y = Y.reshape(nw, T)
    Mk = np.zeros(nw * T, np.float32)
    Mk[:n] = 1
    Z = np.concatenate([np.full((nw, 1), V, np.int64), Y[:, :-1]], 1)
    return Z, Y, Mk.reshape(nw, T)


def derangement(n, seed):
    """Cyclic derangement over a random order: no window keeps its own g."""
    o = np.random.default_rng(seed).permutation(n)
    perm = np.empty(n, np.int64)
    perm[o] = np.roll(o, -1)
    return perm


@torch.inference_mode()
def eval_dense(m, split, bs=32, arrs=None, nbytes=None):
    """Bits per raw byte of the split (nbytes overrides the divisor, e.g. token count -> bits/token)."""
    Z, Y, Mk = arrs or tok_windows(np.load(f"{OUT}/tok_{split}.npy").astype(np.int64))
    tot = 0.0
    for i in range(0, len(Z), bs):
        lg = m(torch.from_numpy(Z[i:i + bs]))
        ce = F.cross_entropy(lg.transpose(1, 2), torch.from_numpy(Y[i:i + bs]), reduction="none")
        tot += float((ce * torch.from_numpy(Mk[i:i + bs])).sum())
    return tot / LN2 / (nbytes or SPLITS[split][1] - SPLITS[split][0])


@torch.inference_mode()
def eval_patch(m, split=None, shuffle=False, seed=0, bs=32, arrs=None, P_off=None):
    """Returns (bpb, per-offset bpb list). shuffle: g_m permuted across full windows (same patch index m);
    the single zero-padded tail window keeps its own g (its padded-region g is out of distribution)."""
    X, Mk = arrs or byte_windows(split_bytes(split))
    P = P_off or m.P
    full = np.where(Mk.sum(1) == X.shape[1])[0]
    G = None
    if m.glob_on:
        G = torch.cat([m.gfeat(torch.from_numpy(X[i:i + bs])) for i in range(0, len(X), bs)])
        if shuffle:
            idx = torch.arange(len(X))
            idx[torch.from_numpy(full)] = torch.from_numpy(full[derangement(len(full), seed)])
            G = G[idx]
    bits = np.zeros(X.shape, np.float64)
    for i in range(0, len(X), bs):
        x = torch.from_numpy(X[i:i + bs])
        lg = m(x, None if G is None else G[i:i + bs])
        bits[i:i + bs] = (F.cross_entropy(lg.transpose(1, 2), x, reduction="none") / LN2).double().numpy()
    bits *= Mk
    per = bits.reshape(len(X), -1, P).sum((0, 1)) / Mk.reshape(len(X), -1, P).sum((0, 1))
    return float(bits.sum() / Mk.sum()), [float(v) for v in per]


# ============================================================================ training
LOCAL_KEYS = ("emb_l", "blocks", "nf", "head")


def train(arm, raw_bytes, seed=0, B=32, lr=1.5e-3, lr_local=3e-3, tag=None, n_evals=8, max_steps=None,
          pilot=False):
    tag = tag or f"{arm}_s{seed}"
    torch.manual_seed(seed)
    m = build(arm)
    dense = arm == "A"
    raw = split_bytes("train")
    if dense:
        toks = np.load(f"{OUT}/tok_train.npy").astype(np.int64)
        toklen = get_bpe().toklen
        starts = np.concatenate([[0], np.cumsum(toklen[toks])[:-1]])
        bpt = SPLITS["train"][1] / len(toks)
        steps = math.ceil(raw_bytes / (B * 256 * bpt))
    else:
        steps = math.ceil(raw_bytes / (B * T_BYTES))
    steps = max_steps or steps
    loc = [p for n, p in m.named_parameters() if n.split(".")[0] in LOCAL_KEYS]
    glb = [p for n, p in m.named_parameters() if n.split(".")[0] not in LOCAL_KEYS]
    groups = [g for g in ({"params": glb, "lr": lr}, {"params": loc, "lr": lr_local}) if g["params"]]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.1)
    base = [g["lr"] for g in opt.param_groups]
    wu = max(1, steps // 20)

    def sched(i):
        if i < wu:
            return 0.01 + 0.99 * i / wu
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (i - wu) / max(1, steps - wu)))

    rng = np.random.default_rng(1000 + seed)  # identical raw-byte window offsets across arms for a seed
    res = {"arm": arm, "tag": tag, "seed": seed, "B": B, "steps": steps, "lr": lr, "lr_local": lr_local,
           "params": nparams(m), "threads": torch.get_num_threads(), "target_raw_bytes": raw_bytes}
    if not dense:
        res["params_local"] = sum(p.numel() for p in loc)
    print(json.dumps(res), flush=True)
    curve, wall, seen, step_t = [], 0.0, 0, []
    vcache = tok_windows(np.load(f"{OUT}/tok_val.npy").astype(np.int64)) if dense else byte_windows(split_bytes("val"))
    ev_at = set(int(round(k * steps / n_evals)) for k in range(n_evals + 1))

    def ev(i):
        t0 = time.time()
        m.eval()
        v = eval_dense(m, "val", arrs=vcache) if dense else \
            eval_patch(m, arrs=vcache)[0]
        m.train()
        rec = {"step": i, "wall_sec": round(wall, 1), "raw_bytes_seen": seen, "val_bpb": round(v, 4),
               "eval_sec": round(time.time() - t0, 1)}
        curve.append(rec)
        print(f"[{tag}] {json.dumps(rec)}", flush=True)

    m.train()
    for i in range(steps):
        if i in ev_at and not pilot:
            ev(i)
        off = rng.integers(0, len(raw) - T_BYTES - 1, size=B)
        if dense:
            ix = np.minimum(np.searchsorted(starts, off), len(toks) - 257)
            y = np.stack([toks[k:k + 256] for k in ix])
            x = np.concatenate([np.full((B, 1), V_BPE, np.int64), y[:, :-1]], 1)
            nb = int(toklen[y].sum())
        else:
            x = y = np.stack([raw[o:o + T_BYTES] for o in off]).astype(np.int64)
            nb = B * T_BYTES
        t0 = time.perf_counter()
        for g, b0 in zip(opt.param_groups, base):
            g["lr"] = b0 * sched(i)
        lg = m(torch.from_numpy(x))
        loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), torch.from_numpy(y).reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        dt = time.perf_counter() - t0
        wall += dt
        step_t.append(dt)
        seen += nb
        if i % 25 == 0 or pilot:
            print(f"[{tag}] step {i}/{steps} loss {loss.item():.4f} ({loss.item() / LN2 * (B * 256 if dense else B * T_BYTES) / nb:.3f} bpb) "
                  f"{dt:.3f}s/step wall {wall:.0f}s", flush=True)
    if pilot:
        w = step_t[5:]
        r = {"arm": arm, "B": B, "threads": torch.get_num_threads(), "warm_steps": len(w),
             "s_per_step": float(np.mean(w)), "raw_bytes_per_s": float(seen / len(step_t) / np.mean(w))}
        print("PILOT " + json.dumps(r), flush=True)
        json.dump(r, open(f"{OUT}/pilot_{arm}_t{torch.get_num_threads()}_B{B}.json", "w"))
        return
    ev(steps)
    m.eval()
    res.update({"curve": curve, "final_val_bpb": curve[-1]["val_bpb"], "train_wall_sec": round(wall, 1),
                "s_per_step": round(wall / steps, 4), "raw_bytes_seen": seen})
    if dense:
        res["test_bpb"] = round(eval_dense(m, "test"), 4)
    else:
        for sp in ("val", "test"):
            b, per = eval_patch(m, sp)
            res[f"{sp}_bpb_intact"], res[f"{sp}_per_offset_bpb"] = round(b, 4), per
            if m.glob_on:
                bs_, pers = eval_patch(m, sp, shuffle=True, seed=7)
                res[f"{sp}_bpb_shuffle_g"] = round(bs_, 4)
                res[f"{sp}_dbpb_shuffle_g"] = round(bs_ - b, 4)
                res[f"{sp}_per_offset_dbpb_shuffle"] = [s - p for s, p in zip(pers, per)]
        res["test_bpb"] = res["test_bpb_intact"]
        if m.glob_on:
            with torch.no_grad():
                X = torch.from_numpy(byte_windows(split_bytes("val"))[0][:8])
                c, r = m.cond(m.gfeat(X))
                res["rms_cond"] = float(c.pow(2).mean().sqrt())
                res["rms_res"] = None if r is None else float(r.pow(2).mean().sqrt())
                res["rms_emb_l"] = float(m.emb_l.pow(2).mean().sqrt())
    res["rss_peak_gb"] = rss_gb()
    torch.save(m.state_dict(), f"{OUT}/ckpt_{tag}.pt")
    json.dump(res, open(f"{OUT}/train_{tag}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "curve"}), flush=True)


# ============================================================================ decode benchmark
def med_time(fn, reps=3):
    fn()
    ts = sorted(fn() for _ in range(reps))
    return ts[reps // 2]


@torch.inference_mode()
def bench(n_bytes=256, reps=3):
    th = torch.get_num_threads()
    ctx_b = split_bytes("test")[:CTX]
    bpe = get_bpe()
    ctx_t = bpe.encode(ctx_b.tobytes()).astype(np.int64)
    bpt = 200_000 / len(np.load(f"{OUT}/tok_test.npy"))
    n_tok = int(round(n_bytes / bpt))
    res = {"threads": th, "ctx_bytes": CTX, "ctx_bpe_tokens": int(len(ctx_t)), "n_bytes": n_bytes,
           "dense_tokens": n_tok, "bytes_per_token_test": bpt, "runs": []}

    def gen(st0, n):
        def run():
            st = st0.snapshot()
            t0 = time.perf_counter()
            for _ in range(n):
                st.advance(int(torch.argmax(st.logits())))
            return time.perf_counter() - t0
        return run

    for name, arm, V in (("A_V4096", "A", 4096), ("A_V32768", "A", 32768), ("P16-fix", "P16-fix", 0),
                         ("P8-fix", "P8-fix", 0), ("P4-fix", "P4-fix", 0), ("D", "D", 0), ("P16-old", "P16-old", 0)):
        torch.manual_seed(0)
        m = build(arm, V or V_BPE).eval()
        ck = f"{OUT}/ckpt_{arm}_s0.pt"
        trained = V != 32768 and os.path.exists(ck)
        if trained:
            m.load_state_dict(torch.load(ck, weights_only=True))
        if arm == "A":
            st = DenseDec(m, ctx_t, len(ctx_t) + n_tok + 8)  # V=32768 control reuses the V=4096 context length
            t = med_time(gen(st, n_tok), reps)
            r = {"arm": name, "ms_per_tok": 1e3 * t / n_tok, "bytes_per_s": n_tok * bpt / t,
                 "ms_per_byte": 1e3 * t / (n_tok * bpt)}
        else:
            st = PatchDec(m, ctx_b, CTX // m.P + n_bytes // m.P + 4)
            t = med_time(gen(st, n_bytes), reps)
            r = {"arm": name, "P": m.P, "bytes_per_s": n_bytes / t, "ms_per_byte": 1e3 * t / n_bytes}
        r.update({"params": nparams(m), "trained_weights": trained})
        res["runs"].append(r)
        print(json.dumps(r), flush=True)
    a4 = next(r for r in res["runs"] if r["arm"] == "A_V4096")["bytes_per_s"]
    a32 = next(r for r in res["runs"] if r["arm"] == "A_V32768")["bytes_per_s"]
    for r in res["runs"]:
        r["x_vs_A4096"], r["x_vs_A32768"] = r["bytes_per_s"] / a4, r["bytes_per_s"] / a32
    res["rss_peak_gb"] = rss_gb()
    json.dump(res, open(f"{OUT}/bench_t{th}.json", "w"), indent=1)


# ============================================================================ self-test
def self_test():
    torch.manual_seed(0)
    ok = lambda c, msg: print(("PASS " if c else "FAIL ") + msg, flush=True) or c
    allok = True
    # 1. BPE roundtrip
    if os.path.exists(f"{OUT}/bpe4096.json"):
        bpe = get_bpe()
        cases = [b"", b" ", b"  ", b"a", b" a", b"a ", b"aaaaaaa", b"  the  quick ", b"zzqx zq", b"the" * 50,
                 bytes(np.random.default_rng(0).choice(list(b"abcdefghijklmnopqrstuvwxyz "), 5000))]
        for sp in ("val", "test"):
            cases.append(split_bytes(sp).tobytes())
        allok &= ok(all(bpe.decode(bpe.encode(c)) == c for c in cases), f"BPE-4096 roundtrip ({len(cases)} cases incl. val/test)")
        for sp in ("val", "test"):
            allok &= ok(bpe.decode(np.load(f"{OUT}/tok_{sp}.npy")) == split_bytes(sp).tobytes(), f"cached {sp} tokens decode to raw")
    else:
        allok &= ok(False, "BPE cache missing (run --prep first)")
    md = lambda a, b: float((a - b).abs().max())
    with torch.no_grad():
        # 2. global causality
        for arm in ("P16-old", "P16-fix", "P8-fix", "P4-fix"):
            m = build(arm).eval()
            P = m.P
            x = torch.randint(0, 256, (2, 8 * P))
            mm, j0 = 3, P // 2
            t = mm * P + j0
            x2 = x.clone(); x2[:, t] = (x2[:, t] + 1) % 256
            g1, g2 = m.gfeat(x), m.gfeat(x2)
            l1, l2 = m(x), m(x2)
            allok &= ok(md(g1[:, :mm + 1], g2[:, :mm + 1]) == 0.0 and md(l1[:, :t], l2[:, :t]) == 0.0
                        and md(g1[:, mm + 1:], g2[:, mm + 1:]) > 0,
                        f"{arm} causality: g_0..g_m & logits<t bit-identical (max diff {md(l1[:, :t], l2[:, :t])}); g_m+1 changes")
        m = build("A").eval()
        z = torch.randint(0, V_BPE, (2, 64)); t = 30
        z2 = z.clone(); z2[:, t] = (z2[:, t] + 1) % V_BPE
        allok &= ok(md(m(z)[:, :t], m(z2)[:, :t]) == 0.0, "A causality: logits<t bit-identical")
        m = build("D").eval()
        x = torch.randint(0, 256, (2, 128)); t = 70
        x2 = x.clone(); x2[:, t] = (x2[:, t] + 1) % 256
        allok &= ok(md(m(x)[:, :t + 1], m(x2)[:, :t + 1]) == 0.0, "D causality: logits<=t bit-identical (input shifted)")
        # 3. zero-local-shortcut (fix) / shortcut present (old)
        for arm in ("P16-fix", "P8-fix", "P4-fix", "P16-old"):
            m = build(arm).eval()
            P = m.P
            with torch.no_grad():
                if arm == "P16-old":
                    m.proj.normal_(0, 0.01)
            x = torch.randint(0, 256, (2, 8 * P))
            mm = 4
            g = m.gfeat(x)
            worst = 0.0
            for jj in (0, P // 2, P - 1):  # perturb bytes of patch m-1, hold g fixed
                x2 = x.clone(); x2[:, (mm - 1) * P + jj] = (x2[:, (mm - 1) * P + jj] + 7) % 256
                worst = max(worst, md(m(x, g)[:, mm * P:(mm + 1) * P], m(x2, g)[:, mm * P:(mm + 1) * P]))
            if arm.endswith("fix"):
                allok &= ok(worst == 0.0, f"{arm} zero-local-shortcut: patch-m logits bit-identical (max {worst})")
            else:
                print(f"INFO {arm} has local cross-patch shortcut as expected: max diff {worst:.3e}")
                allok &= ok(worst > 0, f"{arm} negative control: shortcut present")
        # 4. step decode == full forward
        for arm in ("A", "P16-fix", "P8-fix", "P4-fix", "D", "P16-old"):
            torch.manual_seed(1)
            m = build(arm).eval()
            if arm == "P16-old":
                m.proj.normal_(0, 0.02)
            if arm == "A":
                y = torch.randint(0, V_BPE, (1, 40))
                ctx, tail = y[0, :24].numpy(), y[0, 24:]
                full = m(torch.cat([torch.tensor([[V_BPE]]), y[:, :-1]], 1))[0, 24:]
                st = DenseDec(m, ctx, 64)
                out = []
                for b in tail:
                    out.append(st.logits()); st.advance(int(b))
                allok &= ok(md(torch.stack(out), full) < 1e-4, f"A KV-cached step == forward (max {md(torch.stack(out), full):.2e})")
                continue
            P = m.P
            x = torch.randint(0, 256, (1, 6 * P))
            full = m(x)[0]
            for L in (0, 2 * P):  # from empty context and after a prefilled context, crossing >=4 boundaries
                st = PatchDec(m, x[0, :L].numpy(), 16)
                out = []
                for b in x[0, L:]:
                    out.append(st.logits()); st.advance(int(b))
                d = md(torch.stack(out), full[L:])
                allok &= ok(d < 1e-4, f"{arm} recurrent/KV step == forward from ctx {L} B (max {d:.2e})")
        # 5. BPB accounting + shuffle harness
        m = build("P16-fix").eval()
        m.head.weight.zero_(); m.res.zero_()
        X, Mk = byte_windows(np.random.default_rng(0).integers(0, 256, 5000))
        b, per = eval_patch(m, arrs=(X, Mk))
        allok &= ok(abs(b - 8.0) < 1e-9 and max(abs(p - 8) for p in per) < 1e-9, f"uniform byte head -> 8.000 BPB (got {b:.6f})")
        md_ = build("A").eval()
        md_.emb.zero_()
        Z, Y, Mt = tok_windows(np.random.default_rng(0).integers(0, V_BPE, 700))
        bd = eval_dense(md_, None, arrs=(Z, Y, Mt), nbytes=float(Mt.sum()))
        allok &= ok(abs(bd - 12.0) < 1e-5, f"uniform dense head -> log2(4096)=12 bits/token (got {bd:.6f})")
        m = build("P16-old").eval()
        X, Mk = byte_windows(np.random.default_rng(1).integers(0, 256, 4 * 1024 + 300))
        b0, _ = eval_patch(m, arrs=(X, Mk)); b1, _ = eval_patch(m, arrs=(X, Mk), shuffle=True)
        allok &= ok(b0 == b1, "P16-old at init (proj=0): shuffle-g dBPB == 0 exactly")
        m = build("P16-fix").eval()
        b0, _ = eval_patch(m, arrs=(X, Mk)); b1, _ = eval_patch(m, arrs=(X, Mk), shuffle=True)
        allok &= ok(b0 != b1, f"P16-fix at init: shuffle-g changes BPB (d={b1 - b0:+.2e})")
        p = derangement(195, 7)
        allok &= ok(bool((p != np.arange(195)).all()) and sorted(p) == list(range(195)), "derangement has no fixed points")
    for arm in ARMS:
        m = build(arm)
        print(f"INFO params {arm}: {nparams(m):,}" + ("" if arm == "A" else
              f" (local {sum(p.numel() for n, p in m.named_parameters() if n.split('.')[0] in LOCAL_KEYS):,})"))
    print("SELF-TEST " + ("ALL PASS" if allok else "FAILED"), flush=True)
    sys.exit(0 if allok else 1)


# ============================================================================ summary
def summary():
    R = {}
    for arm in ARMS:
        for s in (0, 1):
            f = f"{OUT}/train_{arm}_s{s}.json"
            if os.path.exists(f):
                R[(arm, s)] = json.load(open(f))
    print("| Arm | seed | params | raw bytes | wall s | val BPB | test BPB | shuffle-g dBPB val | test |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for (arm, s), r in R.items():
        print(f"| {arm} | {s} | {r['params']:,} | {r['raw_bytes_seen'] / 1e6:.2f}M | {r['train_wall_sec']:.0f} | "
              f"{r['final_val_bpb']:.4f} | {r['test_bpb']:.4f} | {r.get('val_dbpb_shuffle_g', '—')} | {r.get('test_dbpb_shuffle_g', '—')} |")
    for (arm, s), r in R.items():
        if "fix" in arm:
            print(f"\n{arm} s{s} per-offset (j: val intact / val dShuf / test intact / test dShuf)")
            for j in range(len(r["val_per_offset_bpb"])):
                print(f"| {j} | {r['val_per_offset_bpb'][j]:.3f} | {r['val_per_offset_dbpb_shuffle'][j]:+.3f} | "
                      f"{r['test_per_offset_bpb'][j]:.3f} | {r['test_per_offset_dbpb_shuffle'][j]:+.3f} |")
    for th in (1, 4):
        f = f"{OUT}/bench_t{th}.json"
        if os.path.exists(f):
            print(f"\nbench threads={th}")
            for r in json.load(open(f))["runs"]:
                print(f"| {r['arm']} | {r['bytes_per_s']:.0f} | {r['ms_per_byte']:.3f} | {r['x_vs_A4096']:.2f}x | {r['x_vs_A32768']:.2f}x |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--pilot")
    ap.add_argument("--train")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--B", type=int, default=32)
    ap.add_argument("--raw-bytes", type=float, default=16e6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "8")))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(OUT, exist_ok=True)
    if a.prep:
        prep()
    if a.self_test:
        self_test()
    if a.pilot:
        train(a.pilot, 0, B=a.B, max_steps=a.steps, pilot=True, tag=f"pilot_{a.pilot}")
    if a.train:
        train(a.train, int(a.raw_bytes), seed=a.seed, B=a.B)
    if a.bench:
        bench()
    if a.summary:
        summary()


if __name__ == "__main__":
    main()
