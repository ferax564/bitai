#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Round 5 Bet B1 — exact 2x2x2 factorial ablation of the zero-multiply complementary shift-leak MLGRU (m3).

PyTorch (CPU) port of tools/bench_bet4_shift_mlgru_wht.py (Bet 4A). Every factorial arm uses the
complementary shift-leak h <- h + ((u - h) >> k), k in 1..8, and ternary {-1,0,+1} projections.

  Factor A  norm         0 = RMSNorm                   1 = L1 shift-norm (pow2 stat + pow2 gain)
  Factor B  nonlin/gate  0 = SiLU (u, MLP) + sigmoid   1 = clip(c,-2,2) / ReLU + pow2 output gate
  Factor C  proj scale   0 = fp absmean scale          1 = power-of-2 (shift) scale

  M1        = A0 B0 C0 with the fp sigmoid recurrence (Bet 4A m1 anchor)
  F000..F111= factorial arms; F111 == Bet 4A m3
  XA/XB/XC  = F111 + a zero-multiply fix for one factor (candidates for M3-fix):
     XA  norm: CSD shift-norm, stat refined by a x0.75 (= x - x>>2) half step, 2-term CSD gains
     XB  shift-SiLU  relu(x) - relu(1-|x+1|)>>2  for u and MLP + 9-level 2-term output gate
     XC  2-term CSD projection scales  2^a +- 2^b

  --self-test                    scan parity, factor isolation, threshold k, int ops, int32 parity
  --time-steps N --arm X --d D   time N training steps
  --run --arm X --task lm|recall --seed S   one run -> JSON in --outdir
  --report                       aggregate JSONs: 10-arm table, main effects / interactions, gates
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
TEXT8 = os.environ.get("TEXT8", "/tmp/t8/text8")
LN2 = math.log(2.0)
FRAC = 16  # Q16 fixed point
CH = 16
A_MIN = 2.0 ** -7


def sg(x):
    return x.detach()


# ============================================================================ arms
def arm_cfg(arm):
    if arm == "M1":
        return {"rec": "fp", "A": 0, "B": 0, "C": 0, "fix": ""}
    if arm.startswith("F"):  # F<ABC>[fixes], e.g. F000R
        return {"rec": "comp", "A": int(arm[1]), "B": int(arm[2]), "C": int(arm[3]), "fix": arm[4:]}
    if arm.startswith("X"):  # F111 + fixes, e.g. XA, XAC
        return {"rec": "comp", "A": 1, "B": 1, "C": 1, "fix": arm[1:]}
    raise ValueError(arm)


ARMS = ["M1", "F000", "F100", "F010", "F001", "F110", "F101", "F011", "F111"]
ZERO_MUL = lambda c: c["rec"] == "comp" and c["A"] == c["B"] == c["C"] == 1


# ============================================================================ quantizers (STE)
def pow2_round(x):
    return torch.pow(2.0, torch.round(torch.log2(torch.clamp(x, min=1e-12))))


def csd2(x, span=8):
    """Nearest 2-term CSD value 2^e1 + s*2^e2 (s in {-1,0,1}, e1-span <= e2 < e1) to x > 0. Returns (e1, s, e2)."""
    x = torch.clamp(x.double(), min=1e-12)
    a = torch.floor(torch.log2(x))
    cands = [(a, torch.zeros_like(a), a - 1), (a + 1, torch.zeros_like(a), a)]
    r = x - 2 ** a  # in [0, 2^a)
    b = torch.clamp(torch.round(torch.log2(torch.clamp(r, min=1e-30))), a - span, a - 1)
    cands.append((a, torch.ones_like(a), b))
    r2 = 2 ** (a + 1) - x  # in (0, 2^a]
    b2 = torch.clamp(torch.round(torch.log2(torch.clamp(r2, min=1e-30))), a - span, a)
    cands.append((a + 1, -torch.ones_like(a), b2))
    best, berr = None, None
    for e1, s, e2 in cands:
        err = (2 ** e1 + s * 2 ** e2 - x).abs()
        if best is None:
            best, berr = [e1, s, e2], err
        else:
            m = err < berr
            best = [torch.where(m, n, o) for n, o in zip((e1, s, e2), best)]
            berr = torch.where(m, err, berr)
    return best


def csd2_val(x):
    e1, s, e2 = csd2(x)
    return (2 ** e1 + s * 2 ** e2).to(x.dtype)


class TLinear(nn.Module):
    """Ternary STE linear. scale: absmean fp (C=0) | pow2 (C=1) | 2-term CSD (C=1 + fix C)."""

    def __init__(self, i, o, cfg, bias=False, bias_init=0.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(o, i).uniform_(-i ** -0.5, i ** -0.5))
        self.bias = nn.Parameter(torch.full((o,), bias_init)) if bias else None
        self.cfg = cfg

    def qweight(self):
        w = self.weight
        g = w.abs().mean() + 1e-8
        t = torch.clamp(torch.round(w / g), -1, 1)
        if self.cfg["C"] == 0:
            s = g
        elif "C" in self.cfg["fix"]:
            s = csd2_val(g)
        else:
            s = pow2_round(g)
        return w + sg(t * s - w)

    def forward(self, x):
        y = x @ self.qweight().T
        return y if self.bias is None else y + self.bias


class Norm(nn.Module):
    """A=0: RMSNorm (eps 1e-5, like MLX). A=1: L1 shift-norm; stat = sum|x| / 2^ceil(log2 d) (a shift)."""

    def __init__(self, d, cfg):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.cfg = cfg
        self.sh = 2 ** math.ceil(math.log2(d))

    def forward(self, x):
        if self.cfg["A"] == 0:
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * self.weight
        s = x.abs().sum(-1, keepdim=True) / self.sh + 1e-12
        p = torch.pow(2.0, torch.floor(torch.log2(s)))
        if "A" in self.cfg["fix"]:
            m = torch.where(s / p >= 4.0 / 3.0, 0.75, 1.0)  # x0.75 = x - (x>>2)
            gq = csd2_val(self.weight.abs())
        else:
            m = 1.0
            gq = pow2_round(self.weight.abs())
        g = self.weight + sg(gq - self.weight)
        return (x / s) * sg(s * m / p) * g


def psilu(x):  # zero-multiply piecewise-linear SiLU: dip of -1/4 at x=-1, 0 for x<=-2
    return F.relu(x) - 0.25 * F.relu(1 - (x + 1).abs())


def thr_k(kmin, kmax):  # f >= thr[m] <=> round(softplus(f)/ln2) >= m+1
    return [math.log(2.0 ** (m + 0.5) - 1.0) for m in range(kmin, kmax)]


# 2-term output-gate levels (fix B): (value, j, minus_quarter)
GATE_LV = sorted([(0.0, 0, 0)] + [(2.0 ** -j, j, 0) for j in range(4)] + [(0.75 * 2.0 ** -j, j, 1) for j in range(4)])
GATE_THR = [math.log(m / (1 - m)) for m in ((GATE_LV[i][0] + GATE_LV[i + 1][0]) / 2 for i in range(len(GATE_LV) - 1))]


# fix R: half-octave complementary leak. step delta in {2^-k (k=1..8), 0.75*2^-k = 2^-(k+1)+2^-(k+2) (k=0..7)}
# => h + ((u-h)>>k1) [+ ((u-h)>>k2)], a = 1-delta in [0.25, 0.996]. (delta, k1, k2; k2=0 means no 2nd term)
REC_LV = sorted([(2.0 ** -k, k, 0) for k in range(1, 9)] + [(0.75 * 2.0 ** -k, k + 1, k + 2) for k in range(8)],
                reverse=True)
_mid = [math.sqrt(REC_LV[i][0] * REC_LV[i + 1][0]) for i in range(len(REC_LV) - 1)]
REC_THR = [math.log((1 - m) / m) for m in _mid]  # f >= thr_i <=> sigmoid(-f) <= mid_i (nearest level in log2)


def scan(a, b, h0=None):
    """h_t = a_t*h_{t-1} + b_t along dim 1; chunked closed form (cumsum trick within CH steps)."""
    B, T, D = a.shape
    la = torch.log(torch.clamp(a, min=A_MIN))
    h = a.new_zeros(B, D) if h0 is None else h0
    out = []
    for s in range(0, T, CH):
        cl = torch.cumsum(la[:, s:s + CH], 1)
        n = cl.shape[1]
        c = cl - sg(cl[:, (n - 1) // 2:(n + 1) // 2])
        loc = torch.exp(c) * torch.cumsum(b[:, s:s + CH] * torch.exp(-c), 1)
        hs = loc + torch.exp(cl) * h[:, None]
        h = hs[:, -1]
        out.append(hs)
    return torch.cat(out, 1)


class Block(nn.Module):
    def __init__(self, d, hid, cfg):
        super().__init__()
        self.cfg = cfg
        self.n1, self.n2 = Norm(d, cfg), Norm(d, cfg)
        self.wf = TLinear(d, d, cfg, bias=True, bias_init=1.0)
        self.wc, self.wg, self.wo = TLinear(d, d, cfg), TLinear(d, d, cfg), TLinear(d, d, cfg)
        self.w1, self.w2 = TLinear(d, hid, cfg), TLinear(hid, d, cfg)

    def act(self, x):
        if self.cfg["B"] == 0:
            return F.silu(x)
        return psilu(x) if "B" in self.cfg["fix"] else F.relu(x)

    def kq(self, f):
        return torch.clamp(torch.round(F.softplus(f) / LN2), 1, 8)

    def delta(self, f):  # quantized leak step 1 - a
        if "R" in self.cfg["fix"]:
            return torch.tensor([v for v, _, _ in REC_LV])[sum((f >= t).long() for t in REC_THR)]
        return torch.pow(2.0, -self.kq(f))

    def gates(self, x):
        c = self.cfg
        f, cc, g = self.wf(x), self.wc(x), self.wg(x)
        ac = torch.clamp(torch.sigmoid(f), min=A_MIN)
        if c["rec"] == "fp":
            a = ac
        else:  # complementary: a = 1 - 2^-k, b = (1-a) u  <=>  h + (u - h) >> k
            a = ac + sg(1 - self.delta(f) - ac)
        if c["B"] == 0:
            u = F.silu(cc)
        else:
            u = torch.clamp(psilu(cc) if "B" in c["fix"] else cc, -2.0, 2.0)
        gc = torch.sigmoid(g)
        if c["B"] == 0:
            gq = gc
        elif "B" in c["fix"]:
            lv = torch.tensor([v for v, _, _ in GATE_LV])
            idx = sum((g >= t).long() for t in GATE_THR)
            gq = gc + sg(lv[idx] - gc)
        else:
            j = torch.round(F.softplus(-g) / LN2)
            gq = gc + sg(torch.where(j <= 3, torch.pow(2.0, -j), torch.zeros_like(j)) - gc)
        return a, (1 - a) * u, gq

    def forward(self, x):
        a, b, g = self.gates(self.n1(x))
        x = x + self.wo(g * scan(a, b))
        return x + self.w2(self.act(self.w1(self.n2(x))))


class LM(nn.Module):
    def __init__(self, cfg, d=256, layers=4, hid=None, vocab=256):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(vocab, d)
        nn.init.normal_(self.emb.weight, std=d ** -0.5)  # MLX nn.Embedding init
        self.blocks = nn.ModuleList([Block(d, hid or 2 * d, cfg) for _ in range(layers)])
        self.nf = Norm(d, cfg)
        self.head = TLinear(d, vocab, cfg)

    def forward(self, x):
        h = self.emb(x)
        for b in self.blocks:
            h = b(h)
        return self.head(self.nf(h))


def build(arm, d, seed):
    torch.manual_seed(seed)
    return LM(arm_cfg(arm), d=d)


def nparams(m):
    return sum(p.numel() for p in m.parameters())


# ============================================================================ data
def text8(lo, hi):
    with open(TEXT8, "rb") as f:
        f.seek(lo)
        return np.frombuffer(f.read(hi - lo), dtype=np.uint8).copy()


KEY, QRY, KEYS0, VALS0, FILL0 = 1, 2, 128, 160, 97
NPAIR, NVAL, NKEY = 1, 16, 8
LAGS = (32, 128, 256)
TREC = NPAIR * 3 + max(LAGS) + 2


def recall_batch(rng, n, lag):
    seq = rng.integers(FILL0, FILL0 + 26, size=(n, TREC + 1))
    p0 = TREC - 1 - lag - 3 * NPAIR
    keys = np.stack([rng.permutation(NKEY)[:NPAIR] for _ in range(n)]) + KEYS0
    vals = rng.integers(0, NVAL, size=(n, NPAIR)) + VALS0
    for i in range(NPAIR):
        seq[:, p0 + 3 * i], seq[:, p0 + 3 * i + 1], seq[:, p0 + 3 * i + 2] = KEY, keys[:, i], vals[:, i]
    w = rng.integers(0, NPAIR, size=n)
    seq[:, TREC - 1], seq[:, TREC] = QRY, keys[np.arange(n), w]
    return seq[:, 1:TREC + 1], vals[np.arange(n), w]


# ============================================================================ training
def train(arm, steps, task, seed=0, d=256, B=32, T=256, lr=2e-3, log=200, max_steps=None):
    rng = np.random.default_rng(seed)
    m = build(arm, d, seed)
    wu = min(100, steps // 4)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0)

    def lr_at(it):  # MLX join(linear 1e-5->lr over wu, cosine lr->1e-5)
        if it < wu:
            return 1e-5 + (lr - 1e-5) * it / wu
        p = min(1.0, (it - wu) / max(1, steps - wu))
        return 1e-5 + (lr - 1e-5) * 0.5 * (1 + math.cos(math.pi * p))

    tr = text8(0, 2_000_000) if task == "lm" else None
    t0 = time.time()
    for it in range(steps if max_steps is None else max_steps):
        if task == "lm":
            ix = rng.integers(0, len(tr) - T - 1, size=B)
            xb = torch.from_numpy(np.stack([tr[i:i + T + 1] for i in ix]).astype(np.int64))
            x, y = xb[:, :-1], xb[:, 1:]
        else:
            cur = int(8 + (max(LAGS) - 8) * min(1.0, it / (0.6 * steps)))
            s, t = recall_batch(rng, B, int(rng.integers(8, cur + 1)))
            x, y = torch.from_numpy(s.astype(np.int64)), torch.from_numpy(t.astype(np.int64))
        for gp in opt.param_groups:
            gp["lr"] = lr_at(it)
        lg = m(x)
        loss = F.cross_entropy(lg.reshape(-1, 256), y.reshape(-1)) if task == "lm" else F.cross_entropy(lg[:, -1], y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if it % log == 0 or it == steps - 1:
            print(f"  [{arm} {task} s{seed}] step {it} loss {loss.item():.4f}  {time.time() - t0:.0f}s", flush=True)
    return m, time.time() - t0


def val_windows(T=256, lo=90_000_000, hi=90_050_000):
    v = text8(lo, hi)
    n = (len(v) - 1) // T
    return v[: n * T + 1]


@torch.no_grad()
def eval_bpb(m, T=256, bs=64, v=None):
    v = val_windows(T) if v is None else v
    n = (len(v) - 1) // T
    X = torch.from_numpy(v[: n * T].reshape(n, T).astype(np.int64))
    Y = torch.from_numpy(v[1: n * T + 1].reshape(n, T).astype(np.int64))
    tot = 0.0
    for s in range(0, n, bs):
        tot += F.cross_entropy(m(X[s:s + bs]).reshape(-1, 256), Y[s:s + bs].reshape(-1), reduction="sum").item()
    return tot / (n * T) / LN2


@torch.no_grad()
def eval_recall(m, n=512, seed=123):
    rng = np.random.default_rng(seed)
    out = {}
    for lag in LAGS:
        s, t = recall_batch(rng, n, lag)
        pred = m(torch.from_numpy(s.astype(np.int64)))[:, -1].argmax(-1).numpy()
        out[f"lag{lag}"] = round(float((pred == t).mean()), 4)
    return out


@torch.no_grad()
def k_hist(m, T=256):
    if m.cfg["rec"] != "comp":
        return None
    v = val_windows(T)
    h = m.emb(torch.from_numpy(v[: 32 * T].reshape(32, T).astype(np.int64)))
    ks = []
    for b in m.blocks:
        ks.append(b.delta(b.wf(b.n1(h))).flatten().numpy())  # key = retention a = 1 - delta
        h = b(h)
    a = 1 - np.concatenate(ks)
    return {f"{v:.4f}": round(float((a == v).mean()), 4) for v in sorted(set(a.tolist()))}


# ============================================================================ pure-integer forward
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

    def shift(self, x, s):  # x * 2^s, integer s of either sign
        s = np.asarray(s, dtype=np.int64)
        return np.where(s >= 0, np.left_shift(x, np.maximum(s, 0)), self.rshift(x, np.maximum(-s, 0)))

    def csd(self, x, e1, s, e2):  # x * (2^e1 + s 2^e2), s in {-1,0,1}: two shifts + select add/sub
        lo = self.shift(x, e2)
        return self.shift(x, e1) + np.where(s > 0, lo, np.where(s < 0, -lo, 0))

    @staticmethod
    def floor_log2(s):  # comparisons + adds only
        return sum((s >= (np.int64(1) << i)).astype(np.int64) for i in range(1, 48))

    def tern(self, x, P, N):
        # masked add/sub. Evaluated with float64 BLAS as an exact adder: |x| < 2^31 and fan-in <= 512 keep
        # every partial sum < 2^53, so the result is bit-identical to the loop adder (self-test checks this).
        assert np.abs(x).max() < 2**31
        return self.chk(np.rint(x.astype(np.float64) @ (P - N).astype(np.float64)).astype(np.int64))

    def norm(self, x, G, fixA, d):
        s = np.right_shift(np.abs(x).sum(-1, keepdims=True), int(math.ceil(math.log2(d))))
        s = np.maximum(s, 1)
        e = self.floor_log2(s) - FRAC
        if not fixA:
            return self.chk(self.shift(x, G[None] - e))
        y = self.csd(x, G[0][None] - e, G[1][None], G[2][None] - e)
        big = (s + np.left_shift(s, 1)) >= np.left_shift(np.int64(1), e + FRAC + 2)  # 3s >= 4*2^floor(log2 s)
        return self.chk(np.where(big, y - self.rshift(y, 2), y))


def export_int(m):
    """Offline weight conversion (float allowed here): ternary masks, shift exponents, Q16 tables."""
    q = lambda a: np.round(a.detach().double().numpy() * 2**FRAC).astype(np.int64)
    fixA, fixC = "A" in m.cfg["fix"], "C" in m.cfg["fix"]

    def lin(L):
        w = L.weight.detach().double()
        gm = w.abs().mean() + 1e-8
        t = torch.clamp(torch.round(w / gm), -1, 1).long().numpy().T
        sc = tuple(int(v) for v in csd2(gm)) if fixC else (int(torch.round(torch.log2(gm))), 0, 0)
        return {"P": (t == 1).astype(np.int64), "N": (t == -1).astype(np.int64), "sc": sc,
                "b": None if L.bias is None else q(L.bias)}

    def gn(n):
        w = n.weight.detach().double().abs()
        if fixA:
            return tuple(v.long().numpy() for v in csd2(w))
        return torch.round(torch.log2(w + 1e-12)).long().numpy()

    return {"emb": q(m.emb.weight), "nf": gn(m.nf), "head": lin(m.head), "d": m.emb.weight.shape[1],
            "blocks": [{"n1": gn(b.n1), "n2": gn(b.n2), **{k: lin(getattr(b, k)) for k in
                        ("wf", "wc", "wg", "wo", "w1", "w2")}} for b in m.blocks]}


def int_forward(W, cfg, X, ops: IntOps):
    """X int tokens (n, T) -> int64 Q16 logits using only +, -, shifts, compares, selects."""
    assert ZERO_MUL(cfg)
    fixA, fixB = "A" in cfg["fix"], "B" in cfg["fix"]
    d = W["d"]
    one, two = 1 << FRAC, 2 << FRAC

    def lin(x, L):
        y = ops.tern(x, L["P"], L["N"])
        y = ops.csd(y, *L["sc"])
        return y if L["b"] is None else y + L["b"]

    def act(x):
        r = np.maximum(x, 0)
        return r - ops.rshift(np.maximum(one - np.abs(x + one), 0), 2) if fixB else r

    fixR = "R" in cfg["fix"]
    kthr = [np.int64(round(t * 2**FRAC)) for t in (REC_THR if fixR else thr_k(1, 8))]
    RK1 = np.array([k1 for _, k1, _ in REC_LV]); RK2 = np.array([k2 for _, _, k2 in REC_LV])
    gthr = [np.int64(round(-t * 2**FRAC)) for t in thr_k(0, 4)]
    lthr = [np.int64(round(t * 2**FRAC)) for t in GATE_THR]
    LJ = np.array([j for _, j, _ in GATE_LV]); LM_ = np.array([mq for _, _, mq in GATE_LV])
    LZ = np.array([v == 0 for v, _, _ in GATE_LV])
    h = ops.chk(W["emb"][X])
    n, T, _ = h.shape
    for Bk in W["blocks"]:
        xn = ops.norm(h, Bk["n1"], fixA, d)
        f, c, g = lin(xn, Bk["wf"]), lin(xn, Bk["wc"]), lin(xn, Bk["wg"])
        u = np.clip(act(c) if fixB else c, -two, two)
        k = sum((f >= t).astype(np.int64) for t in kthr) + (0 if fixR else 1)
        if fixR:
            k1, k2 = RK1[k], RK2[k]
        hs = np.zeros((n, d), dtype=np.int64)
        hseq = np.empty_like(u)
        for t in range(T):
            if fixR:
                dd = u[:, t] - hs
                hs = hs + ops.rshift(dd, k1[:, t]) + np.where(k2[:, t] > 0, ops.rshift(dd, k2[:, t]), 0)
            else:
                hs = hs + ops.rshift(u[:, t] - hs, k[:, t])
            hseq[:, t] = ops.chk(hs)
        if fixB:
            idx = sum((g >= t).astype(np.int64) for t in lthr)
            o = ops.rshift(hseq, LJ[idx])
            o = np.where(LZ[idx], 0, np.where(LM_[idx] == 1, o - ops.rshift(o, 2), o))
        else:
            j = sum((g <= t).astype(np.int64) for t in gthr)
            o = np.where(j <= 3, ops.rshift(hseq, np.minimum(j, 3)), 0)
        h = ops.chk(h + lin(o, Bk["wo"]))
        h = ops.chk(h + lin(act(lin(ops.norm(h, Bk["n2"], fixA, d), Bk["w1"])), Bk["w2"]))
    return lin(ops.norm(h, W["nf"], fixA, d), W["head"])


def nll_bits(lg, Y):
    lse = np.log(np.exp(lg - lg.max(-1, keepdims=True)).sum(-1)) + lg.max(-1)
    return float((lse - np.take_along_axis(lg, Y[..., None], -1)[..., 0]).sum()) / LN2


@torch.no_grad()
def int_bpb(m, T=256):
    v = val_windows(T)
    n = (len(v) - 1) // T
    X = v[: n * T].reshape(n, T).astype(np.int64)
    Y = v[1: n * T + 1].reshape(n, T)
    ops, W = IntOps(), export_int(m)
    tot, agree = 0.0, 0
    for s in range(0, n, 32):
        lg = int_forward(W, m.cfg, X[s:s + 32], ops).astype(np.float64) / 2**FRAC  # float only for scoring
        tot += nll_bits(lg, Y[s:s + 32])
        sim = m(torch.from_numpy(X[s:s + 32])).double().numpy()
        agree += int((sim.argmax(-1) == lg.argmax(-1)).sum())
    return tot / (n * T), agree / (n * T), ops.maxabs


# ============================================================================ run / report
def run_one(arm, task, seed, d, steps, rsteps, outdir):
    os.makedirs(outdir, exist_ok=True)
    out = f"{outdir}/{arm}_{task}_s{seed}.json"
    if task == "lm":
        m, dt = train(arm, steps, "lm", seed=seed, d=d)
        r = {"arm": arm, "task": task, "seed": seed, "d": d, "steps": steps, "params": nparams(m),
             "train_s": round(dt, 1), "val_bpb": round(eval_bpb(m), 4),
             "train_bpb_50k": round(eval_bpb(m, v=text8(0, 50_001)), 4), "k_hist": k_hist(m)}
        if ZERO_MUL(m.cfg):
            t = time.time()
            ib, ag, mxa = int_bpb(m)
            r.update({"int_bpb": round(ib, 4), "int_vs_sim_bpb": round(ib - r["val_bpb"], 5),
                      "int_argmax_agree": round(ag, 5), "int_max_abs": mxa, "int32_safe": mxa < 2**31,
                      "int_eval_s": round(time.time() - t, 1)})
        torch.save(m.state_dict(), out.replace(".json", ".pt"))
    else:
        m, dt = train(arm, rsteps, "recall", seed=seed, d=d, log=400)
        r = {"arm": arm, "task": task, "seed": seed, "d": d, "steps": rsteps, "train_s": round(dt, 1),
             "recall": eval_recall(m)}
    json.dump(r, open(out, "w"), indent=1)
    print(json.dumps(r), flush=True)


def report(outdir):
    R = {}
    for f in glob.glob(f"{outdir}/*.json"):
        r = json.load(open(f))
        R[(r["arm"], r["task"], r["seed"])] = r
    bpb = lambda a, s=0: R.get((a, "lm", s), {}).get("val_bpb")
    print("| arm | A norm | B nonlin/gate | C scale | val BPB s0 | s1 | mean | Δ vs M1 | train BPB | int BPB (Δ) | k hist |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    arms = sorted({k[0] for k in R}, key=lambda a: (ARMS.index(a) if a in ARMS else 99, a))
    mean = {}
    for a in arms:
        vs = [bpb(a, s) for s in (0, 1) if bpb(a, s) is not None]
        if not vs:
            continue
        mean[a] = sum(vs) / len(vs)
        c = arm_cfg(a)
        r0 = R[(a, "lm", 0)] if (a, "lm", 0) in R else R[(a, "lm", 1)]
        ib = f"{r0['int_bpb']:.4f} ({r0['int_vs_sim_bpb']:+.5f})" if "int_bpb" in r0 else "—"
        s1 = bpb(a, 1)
        print(f"| {a} | {'shift' if c['A'] else 'RMS'}{'+fixA' if 'A' in c['fix'] else ''} | "
              f"{'ReLU/pow2' if c['B'] else 'SiLU/σ'}{'+fixB' if 'B' in c['fix'] else ''} | "
              f"{'pow2' if c['C'] else 'fp'}{'+fixC' if 'C' in c['fix'] else ''}{' +fixR leak' if 'R' in c['fix'] else ''} | {bpb(a) if bpb(a) else '—'} | "
              f"{s1 if s1 else '—'} | {mean[a]:.4f} | {mean[a] - mean.get('M1', float('nan')):+.4f} | "
              f"{r0['train_bpb_50k']} | {ib} | {r0.get('k_hist')} |")
    # factorial effects on seed-0 BPB (all 8 F arms share seed 0)
    y = {a: bpb(a) for a in ARMS[1:]}
    if all(v is not None for v in y.values()):
        lv = lambda a: {k: 2 * int(a[1 + i]) - 1 for i, k in enumerate("ABC")}
        print("\nFactorial effects (seed 0, effect = mean(hi) − mean(lo)):")
        for term in ("A", "B", "C", "AB", "AC", "BC", "ABC"):
            e = sum(y[a] * math.prod(lv(a)[t] for t in term) for a in y) / 4
            print(f"  {term:>3}: {e:+.4f}")
        print(f"  F000 − M1 (pure comp-leak cost): {y['F000'] - bpb('M1'):+.4f}")
        print(f"  F111 − M1 (m3 gap reproduction): {y['F111'] - bpb('M1'):+.4f}")
        for i, k in enumerate("ABC"):  # one-factor-at-a-time removal from F111
            a = "F" + "".join("0" if j == i else "1" for j in range(3))
            print(f"  F111 − {a} (cost of {k} given the other two): {y['F111'] - y[a]:+.4f}")
    print("\nRecall (lag32/128/256):")
    for (a, t, s), r in sorted(R.items()):
        if t == "recall":
            print(f"  {a} s{s}: {r['recall']}  ({r['train_s']}s)")


# ============================================================================ self test
def self_test(d=64):
    rng = np.random.default_rng(0)
    # 1. chunked scan == sequential
    a = torch.from_numpy(rng.uniform(A_MIN, 1, (3, 37, 5)).astype(np.float32))
    b = torch.from_numpy(rng.standard_normal((3, 37, 5)).astype(np.float32))
    h, ref = np.zeros((3, 5)), []
    for t in range(37):
        h = a[:, t].numpy() * h + b[:, t].numpy()
        ref.append(h)
    assert np.allclose(scan(a, b).numpy(), np.stack(ref, 1), atol=1e-4), "scan != sequential"
    print("ok  chunked closed-form scan == sequential recurrence")

    # 2. threshold k == clip(round(softplus/ln2)); fix-B gate thresholds == nearest level
    f = rng.uniform(-8, 8, 20000)
    ref_k = np.clip(np.round(np.logaddexp(0, f) / LN2), 1, 8)
    assert np.array_equal(ref_k, 1 + sum((f >= t).astype(int) for t in thr_k(1, 8)))
    lv = np.array([v for v, _, _ in GATE_LV])
    near = np.abs(1 / (1 + np.exp(-f))[:, None] - lv[None]).argmin(1)
    assert (near == sum((f >= t).astype(int) for t in GATE_THR)).mean() > 0.9999
    rl = np.array([v for v, _, _ in REC_LV])
    nr = np.abs(np.log2(1 / (1 + np.exp(f)))[:, None] - np.log2(rl)[None]).argmin(1)
    assert (nr == sum((f >= t).astype(int) for t in REC_THR)).mean() > 0.9999
    assert all(abs(v - (2.0 ** -k1 + (2.0 ** -k2 if k2 else 0))) < 1e-15 for v, k1, k2 in REC_LV)
    print(f"ok  comparison thresholds == clip(round(softplus/ln2)); fix-B gate levels {lv.round(4).tolist()}")

    # 3. CSD 2-term rounding is exact-representable and no worse than pow2
    x = torch.from_numpy(rng.uniform(1e-3, 10, 5000))
    e1, s, e2 = csd2(x)
    v = 2 ** e1 + s * 2 ** e2
    assert ((v - x).abs() <= (pow2_round(x) - x).abs() + 1e-12).all() and (e2 < e1).all()
    print(f"ok  csd2: max rel err {float(((v - x).abs() / x).max()):.4f} vs pow2 {float(((pow2_round(x) - x).abs() / x).max()):.4f}")

    # 4. int ops: masked-sum ternary == loop adder; rounding shift
    ops = IntOps()
    xs = rng.integers(-1000, 1000, (3, 16)).astype(np.int64)
    tt = rng.integers(-1, 2, (16, 7))
    P, N = (tt == 1).astype(np.int64), (tt == -1).astype(np.int64)
    loop = np.zeros((3, 7), dtype=np.int64)
    for r in range(3):
        for o in range(7):
            for i in range(16):
                loop[r, o] += xs[r, i] if tt[i, o] == 1 else (-xs[r, i] if tt[i, o] == -1 else 0)
    assert np.array_equal(ops.tern(xs, P, N), loop)
    assert np.array_equal(IntOps.rshift(np.array([5, -5, 6, -6, 7]), 1), np.array([3, -2, 3, -3, 4]))
    print("ok  ternary masked-sum == loop adder; rounding shift correct")

    # 5. factor isolation. (a) every arm builds identical initial weights under one seed.
    all_arms = ARMS + ["XA", "XB", "XC", "XR", "F000R"]
    sd0 = build("M1", d, 3).state_dict()
    for arm in all_arms:
        sd = build(arm, d, 3).state_dict()
        assert sd.keys() == sd0.keys() and all(torch.equal(sd[k], sd0[k]) for k in sd), arm
    # (b) on the same weights, switching an arm's factor bits back to 0 (and rec back to fp) reproduces
    # the lower arm exactly, and each single bit changes the output: the 3 factors + recurrence are the
    # only differences between arms.
    X = torch.from_numpy(text8(90_000_000, 90_000_000 + 4 * 48).reshape(4, 48).astype(np.int64))
    m = build("F111", d, 3)
    with torch.no_grad():
        outs = {}
        for arm in all_arms:
            m.cfg.clear(); m.cfg.update(arm_cfg(arm))
            outs[arm] = m(X)
        for arm in ARMS:
            ref_out = build(arm, d, 3)(X)
            assert torch.equal(outs[arm], ref_out), arm
        for lo, hi in (("M1", "F000"), ("F000", "F100"), ("F000", "F010"), ("F000", "F001"),
                       ("F111", "XA"), ("F111", "XB"), ("F111", "XC"), ("F111", "XR"), ("F000", "F000R")):
            assert not torch.allclose(outs[lo], outs[hi]), (lo, hi)
    print("ok  factor isolation: identical init across 14 arms; cfg-switching on shared weights == fresh arm; "
          "each factor bit changes the output")

    # 6. int forward parity on random F111 / XA / XB / XC (d=64, power of 2) and d=192 F111
    v = text8(90_000_000, 90_000_000 + 8 * 64 + 1)
    Xn = v[:-1].reshape(8, 64).astype(np.int64)
    Y = v[1:].reshape(8, 64)
    for arm, dd in (("F111", 64), ("XA", 64), ("XB", 64), ("XC", 64), ("XR", 64), ("XRA", 64), ("F111", 192), ("XA", 192), ("XR", 192)):
        mm = build(arm, dd, 1)
        with torch.no_grad():
            sim = mm(torch.from_numpy(Xn)).double().numpy()
        ops = IntOps()
        lg = int_forward(export_int(mm), mm.cfg, Xn, ops) / 2**FRAC
        b_i, b_s = nll_bits(lg, Y) / Y.size, nll_bits(sim, Y) / Y.size
        agree = float((lg.argmax(-1) == sim.argmax(-1)).mean())
        close = float((np.abs(lg - sim).max(-1) < 0.05).mean())
        assert abs(b_i - b_s) < 0.005 and ops.maxabs < 2**31 and agree > 0.9, (arm, dd, b_i, b_s, agree)
        print(f"ok  {arm} d={dd} int forward ~ STE sim: bpb {b_i:.4f} vs {b_s:.4f}, argmax {agree:.3f}, "
              f"|dlogit|<0.05 {close:.3f}, max|int| {ops.maxabs} < 2^31")
    print("SELF-TEST PASS")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--time-steps", type=int, default=0)
    ap.add_argument("--arm", default="F111")
    ap.add_argument("--task", default="lm")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--recall-steps", type=int, default=1200)
    ap.add_argument("--outdir", default=os.path.expanduser("~/r5/out"))
    a = ap.parse_args()
    if a.self_test:
        self_test()
    if a.time_steps:
        m, dt = train(a.arm, a.steps, a.task, d=a.d, max_steps=a.time_steps, log=10**9)
        print(json.dumps({"arm": a.arm, "d": a.d, "params": nparams(m), "s_per_step": round(dt / a.time_steps, 3)}))
    if a.run:
        run_one(a.arm, a.task, a.seed, a.d, a.steps, a.recall_steps, a.outdir)
    if a.report:
        report(a.outdir)


if __name__ == "__main__":
    sys.exit(main())
