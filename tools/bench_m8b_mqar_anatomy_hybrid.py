#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""M8B (Gate A2): MQAR recall-gap anatomy, 0-multiply 4-tap conv4, 3:1 SWA hybrid falsifier, int16 block-exp state.

Protocol (MQAR generator V=257, curriculum {4,8}->{8,16}->{16,32}->{16,32,64}, tight lengths L(P), B=32,
AdamW + warmup/cosine, 1500 steps, lr 2e-3, eval n=256 seqs, seed 999+P) is imported READ-ONLY from
tools/bench_m4_int8_shift_deltanet.py exactly as M6 (tools/bench_m6_fair_mqar.py) uses it.

One flag-driven block (ABlock) covers Float-DN4 <-> 0-mul DN4. Each quantisation constraint is one flag:
  qk   : fixed-cardinality signed ternary top-K q,k (||k||^2 = K = 2^m)       [off: L2-normalised float q,k]
  ab   : shift-only gates: alpha in the fixR+no-decay level set (S - S>>k1 - S>>k2), beta = 2^-j or 0,
         pow2 output gate                                                    [off: float sigmoid alpha/beta/gate]
  act  : int8 pow2 per-token activation quantiser before every linear (+head) AND the L1 shift-norm
         (pow2 statistic, 2-term CSD gains)                                  [off: float RMSNorm, float activations]
  w    : ternary {-1,0,1} linear weights with 2-term CSD scale (all mixer/MLP/head linears) [off: float weights]
All four on == tools/bench_m4_int8_shift_deltanet.py DN4 (self-test: identical init + bit-identical logits).
All four off == M6 Float-DN4 (self-test: M6 FDNLM weights load and give the same logits).

Token mixers on the mixer input: "shift" (M4/M6 half-channel 1-token shift), or "conv" (GDN-style causal
depthwise 4-tap conv on the q/k/v projections, y[t,c] = sum_{j=0..3} w[c,j] x[t-j,c]); conv taps are ternary
{-1,0,+1} (STE, 0-mul: select/add/sub) when w-flag... no: when the arm is 0-mul (tern conv), float otherwise.

Integer forward (int_fwd): only +, -, shifts, compares, selects, table lookups. State modes:
  i32 : M4 int64-held Q16 state (reports max|S|, the int32 requirement)
  i16 : per-head block-exponent state: mantissa M (int16, |M| <= 2^14) and exponent e_h (int8), S = M << e_h.
        After each rank-1 write: if max|M_h| > 2^14 -> M_h >>= s, e_h += s (s by comparisons); if max|M_h| < 2^13
        and e_h > 0 -> M_h <<= u, e_h -= u (re-normalise up).  Reads/writes are aligned by shifts of e_h.

  --self-test
  --time --arm A
  --run --arm A --seed S [--steps 1500 --lr 2e-3] --outdir DIR
  --report --outdir DIR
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_m4_int8_shift_deltanet as m4  # noqa: E402  (read-only import)

r5, sg, FRAC = m4.r5, m4.sg, m4.FRAC
XC = m4.XCFG
FC = {"rec": "comp", "A": 0, "B": 0, "C": 0, "fix": ""}  # r5.Norm with A=0 == RMSNorm(eps 1e-5)
MQAR = m4.mqar_batch  # original generator (m4.train's global is swapped for the gap task)
FAIR_P = (8, 16, 32, 64, 128)
GAPS = (0, 1, 2, 4)
GAP_P = (16, 32, 64, 128)
GAP_LEN = {P: m4.MQ_LEN[P] + 4 * P for P in m4.MQ_LEN}  # room for 4 fillers/pair (P=128 fills 896 exactly)
SWA_W = 128
LIM16 = 1 << 14
N_INT = 128  # sequences in the integer audits (float accuracy always uses all 256)


# ============================================================================ building blocks
class Lin(r5.TLinear):
    """r5 ternary STE linear when tern, plain float linear otherwise (same init distribution as nn.Linear)."""

    def __init__(self, i, o, tern, bias=False, bias_init=0.0):
        super().__init__(i, o, XC, bias, bias_init)
        self.tern = tern

    def qweight(self):
        return super().qweight() if self.tern else self.weight


class Conv4(nn.Module):
    """Causal depthwise 4-tap conv: y[t,c] = sum_j w[c,j] x[t-j,c]. tern: w in {-1,0,1} (STE round), 0-multiply."""

    def __init__(self, init, tern):
        super().__init__()
        self.tern = tern
        self.w = nn.Parameter(init + 0.02 * torch.randn_like(init))

    def taps(self):
        if not self.tern:
            return self.w
        return self.w + sg(torch.clamp(torch.round(self.w), -1, 1) - self.w)

    def forward(self, x):
        T, w = x.shape[1], self.taps()
        xp = F.pad(x, (0, 0, 3, 0))
        return sum(w[:, j] * xp[:, 3 - j:3 - j + T] for j in range(4))


def tern_topk_safe(x, K):
    """m4.tern_topk with a zero-safe STE soft path. Ternary conv taps make k exactly 0 at t=0 (tap 1 reads the pad);
    F.normalize's gradient there is ~1/eps = 1e12, which swamps the global grad clip and freezes training.
    Hard (forward) values are identical to m4.tern_topk."""
    soft = x / x.norm(dim=-1, keepdim=True).clamp(min=1e-3)
    xd = x.detach()
    idx = xd.abs().topk(K, -1).indices
    sgn = torch.where(xd.gather(-1, idx) >= 0, 1.0, -1.0)
    hard = torch.zeros_like(xd).scatter(-1, idx, sgn) / math.sqrt(K)
    return soft + sg(hard - soft)


def conv_init(d):
    """q, v: identity tap; k: previous-token tap (k_t = key token when v_t arrives for gap 0)."""
    w = torch.zeros(3 * d, 4)
    w[:d, 0] = w[2 * d:, 0] = 1.0
    w[d:2 * d, 1] = 1.0
    return w


class ABlock(nn.Module):
    kind = "D"
    LIN = m4.DNBlock.LIN

    def __init__(self, d, hid, H, K, qk, ab, act, w, mixer="shift", conv_tern=False):
        super().__init__()
        self.H, self.K, self.dk, self.qk, self.ab, self.act, self.mixer = H, K, d // H, qk, ab, act, mixer
        self.cfg, self.q8on = XC, act
        nc = XC if act else FC
        self.n1, self.n2 = r5.Norm(d, nc), r5.Norm(d, nc)
        self.wq, self.wk, self.wv = (Lin(d, d, w) for _ in range(3))
        self.wa = Lin(d, H, w, bias=True, bias_init=3.0)
        self.wb = Lin(d, H, w, bias=True, bias_init=0.0)
        self.wg, self.wo = Lin(d, d, w), Lin(d, d, w)
        self.w1, self.w2 = Lin(d, hid, w), Lin(hid, d, w)
        if mixer == "conv":  # registered last: shift arms keep M4's exact RNG stream
            self.conv = Conv4(conv_init(d), conv_tern)

    def qa(self, x):
        return m4.q8(x) if self.act else x

    def mix(self, xq):
        B, T, d = xq.shape
        hd = lambda t: t.view(B, T, self.H, self.dk).transpose(1, 2)
        qr, kr, vr = self.wq(xq), self.wk(xq), self.wv(xq)
        if self.mixer == "conv":
            qr, kr, vr = self.conv(torch.cat([qr, kr, vr], -1)).split(d, -1)
        if self.qk:
            tk = tern_topk_safe if self.mixer == "conv" else m4.tern_topk
            q, k = tk(hd(qr), self.K), tk(hd(kr), self.K)
        else:
            q, k = F.normalize(hd(qr), dim=-1), F.normalize(hd(kr), dim=-1)
        v = hd(torch.clamp(vr, -2.0, 2.0))
        fa, fb, gg = self.wa(xq), self.wb(xq), self.wg(xq)
        ac = torch.clamp(torch.sigmoid(fa), min=m4.A_MIN)
        if self.ab:
            lv = torch.tensor([x for x, _, _ in m4.DN_LV])[sum((fa >= t).long() for t in m4.DN_THR)]
            gl = torch.log(ac + sg(1 - lv - ac))
            bc = torch.sigmoid(fb)
            j = torch.round(F.softplus(-fb) / m4.LN2)
            beta = bc + sg(torch.where(j <= 4, torch.pow(2.0, -j), torch.zeros_like(j)) - bc)
            gate = m4.pow2_gate(gg)
        else:
            gl, beta, gate = torch.log(ac), torch.sigmoid(fb), torch.sigmoid(gg)
        y = m4.gdr_chunk(q, k, v, gl.transpose(1, 2), beta.transpose(1, 2))
        return gate * y.transpose(1, 2).reshape(B, T, d)

    def forward(self, x):
        xn = self.n1(x)
        x = x + self.wo(self.qa(self.mix(self.qa(m4.tshift(xn) if self.mixer == "shift" else xn))))
        z = F.relu(self.w1(self.qa(self.n2(x))))
        return x + self.w2(self.qa(z))


class SWAttn(m4.FPAttn):
    """RoPE attention restricted to a causal sliding window: t attends to s iff 0 <= t - s <= W."""

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.H, d // self.H).permute(2, 0, 3, 1, 4)
        t = torch.arange(T)
        mask = (t[:, None] - t[None, :] >= 0) & (t[:, None] - t[None, :] <= SWA_W)
        y = F.scaled_dot_product_attention(m4.rope(q), m4.rope(k), v, attn_mask=mask)
        return self.o(y.transpose(1, 2).reshape(B, T, d))


def swa_block(d, H):
    b = m4.FPBlock(d, 2 * d, "A", H)
    b.mixer.__class__ = SWAttn
    return b


class ALM(nn.Module):
    def __init__(self, d, H, K, qk, ab, act, w, mixer="shift", conv_tern=False, layers=4, swa_last=False):
        super().__init__()
        self.pattern, self.q8on, self.relu2, self.cfg = "D" * layers, act, False, XC
        self.zero_mul = qk and ab and act and w and (mixer != "conv" or conv_tern) and not swa_last
        self.emb = nn.Embedding(m4.MQ_V, d)
        nn.init.normal_(self.emb.weight, std=d ** -0.5)
        self.blocks = nn.ModuleList([ABlock(d, 2 * d, H, K, qk, ab, act, w, mixer, conv_tern) for _ in range(layers)])
        self.nf = r5.Norm(d, XC if act else FC)
        self.head = Lin(d, m4.MQ_V, w)
        if swa_last:
            self.blocks[-1] = swa_block(d, H)
            self.pattern = "D" * (layers - 1) + "W"

    def forward(self, x):
        h = self.emb(x)
        for b in self.blocks:
            h = b(h)
        h = self.nf(h)
        return self.head(m4.q8(h) if self.q8on else h)


# ============================================================================ arms
ALL = dict(qk=1, ab=1, act=1, w=1)
NONE = dict(qk=0, ab=0, act=0, w=0)
ARMS = {
    # Part 1 (fair MQAR, gap 0) — M6 shape d=192, H=6, d_k=32, K=8, 1-token shift
    "Q0_float": dict(part=1, task="fair", d=192, H=6, K=8, **NONE),
    "Q1_tern_qk": dict(part=1, task="fair", d=192, H=6, K=8, **{**NONE, "qk": 1}),
    "Q2_shift_ab": dict(part=1, task="fair", d=192, H=6, K=8, **{**NONE, "ab": 1}),
    "Q3_i8_act": dict(part=1, task="fair", d=192, H=6, K=8, **{**NONE, "act": 1}),
    "Q4_tern_w": dict(part=1, task="fair", d=192, H=6, K=8, **{**NONE, "w": 1}),
    "Q_all_dn4": dict(part=1, task="fair", d=192, H=6, K=8, **ALL),
    # Part 2b (variable gap {0,1,2,4}) — d=192/H=6
    "G_DN4_shift": dict(part=2, task="gap", d=192, H=6, K=8, **ALL),
    "G_DN4_conv4": dict(part=2, task="gap", d=192, H=6, K=8, mixer="conv", conv_tern=True, **ALL),
    "G_FDN4_fconv4": dict(part=2, task="gap", d=192, H=6, K=8, mixer="conv", **NONE),
    "G_FPGDN_conv4": dict(part=2, task="gap", kind="FPGDN"),
    # Part 3 (variable gap) — 3:1 hybrids, SWA(W=128) on layer 3
    "HYB_DN4": dict(part=3, task="gap", d=192, H=6, K=8, mixer="conv", conv_tern=True, swa_last=True, **ALL),
    "HYB_FPGDN": dict(part=3, task="gap", kind="HYBFPGDN"),
}
# v2 gap protocol (added after every v1 gap arm, incl. the float GDN+SWA control, stayed on the ln(P) plateau):
# identical arms, but each training batch is standard gap-0 MQAR with prob. 0.5, else the {0,1,2,4}-gap batch.
for a in ("G_DN4_shift", "G_DN4_conv4", "HYB_DN4", "HYB_FPGDN"):
    ARMS["M" + a] = {**ARMS[a], "mix": 0.5}
for dk, H in ((64, 4), (128, 2)):  # Part 2a head width / cardinality sweep at d=256
    ARMS[f"FDN_dk{dk}"] = dict(part=2, task="fair", d=256, H=H, K=8, **NONE)
    ARMS[f"FDN_dk{dk}_fconv4"] = dict(part=2, task="fair", d=256, H=H, K=8, mixer="conv", **NONE)
    for K in (4, 8, 16, 32):
        ARMS[f"DN_dk{dk}_K{K}"] = dict(part=2, task="fair", d=256, H=H, K=K, **ALL)
        ARMS[f"DN_dk{dk}_K{K}_conv4"] = dict(part=2, task="fair", d=256, H=H, K=K, mixer="conv", conv_tern=True, **ALL)


def build(arm, seed):
    s = ARMS[arm]
    if s.get("kind") in ("FPGDN", "HYBFPGDN"):
        m = m4.build("FPGDN", "mqar", seed)  # standard GDN: float short conv4 on q/k/v (no extra shift)
        if s["kind"] == "HYBFPGDN":
            m.blocks[3] = swa_block(192, 6)
            m.pattern = "GGGW"
        m.zero_mul = False
        return m
    torch.manual_seed(seed)
    return ALM(s["d"], s["H"], s["K"], s["qk"], s["ab"], s["act"], s["w"], s.get("mixer", "shift"),
               s.get("conv_tern", False), swa_last=s.get("swa_last", False))


# ============================================================================ variable-gap MQAR (gaps {0,1,2,4})
def gap_batch(rng, n, P, ret_meta=False):
    L = GAP_LEN[P]
    keys = np.argsort(rng.random((n, 128)), 1)[:, :P]
    vals = rng.integers(128, 256, size=(n, P))
    gaps = np.asarray(GAPS)[rng.integers(0, len(GAPS), size=(n, P))]
    x = np.full((n, L), 256, dtype=np.int64)
    y = np.full((n, L), -100, dtype=np.int64)
    gq = np.full((n, L), -1, dtype=np.int64)
    dq = np.full((n, L), -1, dtype=np.int64)
    for i in range(n):
        kpos = np.concatenate([[0], np.cumsum(2 + gaps[i])[:-1]])
        vpos = kpos + 1 + gaps[i]
        x[i, kpos], x[i, vpos] = keys[i], vals[i]
        end = int(vpos[-1] + 1)
        pos = np.sort(rng.choice(np.arange(end, L), P, replace=False))
        perm = rng.permutation(P)
        x[i, pos], y[i, pos], gq[i, pos], dq[i, pos] = keys[i, perm], vals[i, perm], gaps[i, perm], pos - vpos[perm]
    return (x, y, gq, dq) if ret_meta else (x, y)


# ============================================================================ integer forward (0-mul arms)
def export(m):
    W = m4.export_v2(m)
    for b, e in zip(m.blocks, W["blocks"]):
        e["conv"] = (torch.clamp(torch.round(b.conv.w.detach()), -1, 1).long().numpy().T  # (4, 3d)
                     if b.mixer == "conv" else None)
    return W


def conv_i(x, taps):
    """x (n,T,C) int, taps (4,C) in {-1,0,1}: select + add/sub only."""
    T = x.shape[1]
    xp = np.pad(x, ((0, 0), (3, 0), (0, 0)))
    y = np.zeros_like(x)
    for j in range(4):
        xs = xp[:, 3 - j:3 - j + T]
        y = y + np.where(taps[j] > 0, xs, np.where(taps[j] < 0, -xs, 0))
    return y


def int_fwd(W, X, ops, st, state="i32", lim=LIM16):
    d, rs = W["d"], ops.rshift
    two = np.int64(2 << FRAC)
    Q = m4.q8i

    def L(xs, Lw):
        x, sh = xs
        y = ops.tern(x, Lw["P"], Lw["N"])
        e1, s, e2 = Lw["sc"]
        y = ops.csd(y, e1 + sh, s, e2 + sh)
        return y if Lw["b"] is None else y + Lw["b"]

    def gate(g, y):
        j = sum((g <= t).astype(np.int64) for t in m4.GTHR)
        return np.where(j <= 3, rs(y, np.minimum(j, 3)), 0)

    h = ops.chk(W["emb"][X])
    n, T, _ = h.shape
    for li, Bk in enumerate(W["blocks"]):
        hn = ops.norm(h, Bk["n1"], True, d)
        xs = Q(m4.tshift_i(hn) if Bk["conv"] is None else hn)
        H, K, dk = Bk["H"], Bk["K"], Bk["dk"]
        m = int(round(math.log2(K)))
        qr, kr, vr = L(xs, Bk["wq"]), L(xs, Bk["wk"]), L(xs, Bk["wv"])
        if Bk["conv"] is not None:
            qr, kr, vr = np.split(ops.chk(conv_i(np.concatenate([qr, kr, vr], -1), Bk["conv"])), 3, -1)
        qr, kr = qr.reshape(n, T, H, dk), kr.reshape(n, T, H, dk)
        v = np.clip(vr, -two, two).reshape(n, T, H, dk)
        fa, fb, g = L(xs, Bk["wa"]), L(xs, Bk["wb"]), L(xs, Bk["wg"])
        ki, ks = m4.topk_i(kr, K)
        qi, qs = m4.topk_i(qr, K)
        di = sum((fa >= t).astype(np.int64) for t in m4.DTHR)
        k1, k2 = m4.DK1[di], m4.DK2[di]
        bj = sum((fb <= t).astype(np.int64) for t in m4.BTHR)
        S = np.zeros((n, H, dk, dk), dtype=np.int64)
        e = np.zeros((n, H, 1, 1), dtype=np.int64)  # i16 block exponent (stays 0 in i32 mode)
        y = np.empty((n, T, H, dk), dtype=np.int64)
        smax, emax = 0, 0
        for t in range(T):
            a1, a2 = k1[:, t, :, None, None], k2[:, t, :, None, None]
            S = S - np.where(a1 > 0, rs(S, a1), 0) - np.where(a2 > 0, rs(S, a2), 0)
            ix = np.broadcast_to(ki[:, t][..., None], (n, H, K, dk))
            sgn = ks[:, t][..., None]
            rows = np.take_along_axis(S, ix, 2)
            acc = np.where(sgn > 0, rows, -rows).sum(2)
            vold = rs(acc, m) if state == "i32" else ops.shift(acc, e[..., 0] - m)
            err = v[:, t] - vold
            dl = np.where((bj[:, t] >= 5)[..., None], 0, rs(err, bj[:, t][..., None]))[:, :, None, :]
            if state == "i16":
                dl = rs(dl, e)  # align the update to the head's exponent
            np.put_along_axis(S, ix, rows + np.where(sgn > 0, dl, -dl), 2)
            if state == "i16":  # shift-normalise: |M| <= lim after every write; re-normalise up when < lim/2
                mx = np.abs(S).max((2, 3), keepdims=True)
                s = sum((mx > (np.int64(lim) << i)).astype(np.int64) for i in range(62 - int(lim).bit_length()))
                S, e = rs(S, s), e + s
                mx = np.abs(S).max((2, 3), keepdims=True)
                u = sum(((np.left_shift(mx, i) <= lim) & (e >= i)).astype(np.int64) for i in range(1, 40))
                S, e = np.left_shift(S, u), e - u
                emax = max(emax, int(e.max()))
            qx = np.broadcast_to(qi[:, t][..., None], (n, H, K, dk))
            qrow = np.take_along_axis(S, qx, 2)
            acc = np.where(qs[:, t][..., None] > 0, qrow, -qrow).sum(2)
            y[:, t] = rs(acc, m) if state == "i32" else ops.shift(acc, e[..., 0] - m)
            smax = max(smax, int(np.abs(S).max()))
        st[f"L{li}_maxS"] = max(st.get(f"L{li}_maxS", 0), smax)
        if state == "i16":
            st[f"L{li}_maxE"] = max(st.get(f"L{li}_maxE", 0), emax)
        o = gate(g, y.reshape(n, T, d))
        h = ops.chk(h + L(Q(o), Bk["wo"]))
        z = np.maximum(L(Q(ops.norm(h, Bk["n2"], True, d)), Bk["w1"]), 0)
        h = ops.chk(h + L(Q(z), Bk["w2"]))
    return L(Q(ops.norm(h, W["nf"], True, d)), W["head"])


def int_preds(m, x, state):
    ops, st, W = m4.Ops8(), {}, export(m)
    p = np.concatenate([int_fwd(W, x[s:s + 32], ops, st, state).argmax(-1) for s in range(0, len(x), 32)])
    return p, ops, st


def state_bytes(H, dk, mode):
    return H * dk * dk * (4 if mode == "i32" else 2) + (H if mode == "i16" else 0)


# ============================================================================ eval
def acc(p, y, mask):
    return round(float((p[mask] == y[mask]).mean()), 4) if mask.any() else None


@torch.no_grad()
def evaluate(m, P, task, n=256, seed=999, do_int=False):
    rng = np.random.default_rng(seed + P)
    if task == "fair":
        x, y = MQAR(rng, n, P)
        gq = dq = None
    else:
        x, y, gq, dq = gap_batch(rng, n, P, ret_meta=True)
    mask = y != -100
    pf = np.concatenate([m(torch.from_numpy(x[s:s + 64])).argmax(-1).numpy() for s in range(0, n, 64)])

    def breakdown(p, tag):
        r = {f"acc_{tag}": acc(p, y, mask)}
        if gq is not None:
            for g in GAPS:
                r[f"acc_{tag}_gap{g}"] = acc(p, y, mask & (gq == g))
            r[f"acc_{tag}_din"] = acc(p, y, mask & (dq <= SWA_W))
            r[f"acc_{tag}_dout"] = acc(p, y, mask & (dq > SWA_W))
            for g in GAPS:
                r[f"acc_{tag}_gap{g}_din"] = acc(p, y, mask & (gq == g) & (dq <= SWA_W))
                r[f"acc_{tag}_gap{g}_dout"] = acc(p, y, mask & (gq == g) & (dq > SWA_W))
        return r

    r = breakdown(pf, "float")
    if gq is not None:
        r["n_din"], r["n_dout"] = int((mask & (dq <= SWA_W)).sum()), int((mask & (dq > SWA_W)).sum())
    if do_int and getattr(m, "zero_mul", False):  # integer audit on the first N_INT sequences (cost)
        ni = N_INT
        y, mask = y[:ni], mask[:ni]
        gq, dq = (None, None) if gq is None else (gq[:ni], dq[:ni])
        r.update(breakdown(pf[:ni], "fsub"))
        for mode in ("i32", "i16"):
            pi, ops, st = int_preds(m, x[:ni], mode)
            r.update(breakdown(pi, mode))
            r[f"{mode}_float_agree"] = acc(pi, pf[:ni], mask)
            r[f"{mode}_int_max_abs"] = ops.maxabs
            r.update({f"{mode}_{k}": v for k, v in st.items()})
    return r


# ============================================================================ run / time / report
def run_one(arm, seed, steps, lr, outdir, ckdir):
    s = ARMS[arm]
    os.makedirs(outdir, exist_ok=True)
    out = f"{outdir}/{arm}_s{seed}" + ("" if lr == 2e-3 else f"_lr{lr:g}") + ".json"
    m4.mqar_batch = gap_batch if s["task"] == "gap" else MQAR  # m4.train draws batches through this global
    if s.get("mix"):
        m4.mqar_batch = lambda rng, n, P: MQAR(rng, n, P) if rng.random() < s["mix"] else gap_batch(rng, n, P)
    m = build(arm, seed)
    dt = m4.train(m, steps, "mqar", seed, lr=lr, log=100)
    r = {"arm": arm, "spec": s, "seed": seed, "steps": steps, "lr": lr, "params": m4.nparams(m),
         "pattern": getattr(m, "pattern", "?"), "zero_mul": getattr(m, "zero_mul", False),
         "train_s": round(dt, 1), "torch": torch.__version__, "threads": torch.get_num_threads()}
    if "d" in s:
        r["state_bytes"] = {mo: state_bytes(s["H"], s["d"] // s["H"], mo) * 4 for mo in ("i32", "i16")}  # 4 layers
    m.eval()
    t = time.time()
    Ps = FAIR_P if s["task"] == "fair" else GAP_P
    intP = (16, 32, 64, 128) if s["task"] == "fair" else (16, 32, 64)
    r["eval"] = {str(P): evaluate(m, P, s["task"], do_int=P in intP) for P in Ps}
    r["eval_s"] = round(time.time() - t, 1)
    if s["task"] == "gap" and s["part"] == 3:  # honesty probe: the same model with the SWA layer's mixer zeroed
        blk = m.blocks[3]
        fwd = blk.mixer.forward
        blk.mixer.forward = lambda x: torch.zeros_like(x)
        r["eval_noswa"] = {str(P): evaluate(m, P, "gap") for P in (32, 64)}
        blk.mixer.forward = fwd
    if ckdir:
        os.makedirs(ckdir, exist_ok=True)
        torch.save(m.state_dict(), f"{ckdir}/{arm}_s{seed}.pt")
    json.dump(r, open(out, "w"), indent=1)
    print(json.dumps(r), flush=True)


def mr(v):
    v = [x for x in v if x is not None]
    if not v:
        return "—"
    a = np.asarray(v, dtype=float) * 100
    return f"{a.mean():.1f}" + (f" [{a.min():.1f}, {a.max():.1f}]" if len(a) > 1 else "")


def report(outdir):
    R = [json.load(open(f)) for f in sorted(glob.glob(f"{outdir}/*.json")) if os.path.basename(f)[0] in "QGHFDM"]
    G = {}
    for r in R:  # non-default lr runs are their own row, e.g. "HYB_DN4@lr0.001"
        key = r["arm"] + ("" if r["lr"] == 2e-3 else f"@lr{r['lr']:g}")
        ARMS.setdefault(key, ARMS[r["arm"]])
        G.setdefault(key, []).append(r)
    order = [a for a in ARMS if a in G]
    E = lambda a, P, k: [r["eval"][str(P)].get(k) for r in G[a]]
    print("## float accuracy % (fair MQAR, gap 0): mean [min, max] over seeds\n| arm | seeds | params | train s | "
          + " | ".join(f"P={P}" for P in FAIR_P) + " |\n|" + "---|" * (4 + len(FAIR_P)))
    for a in order:
        if ARMS[a]["task"] == "fair":
            rs = G[a]
            print(f"| {a} | {sorted(r['seed'] for r in rs)} | {rs[0]['params']:,} | {np.mean([r['train_s'] for r in rs]):.0f} | "
                  + " | ".join(mr(E(a, P, "acc_float")) for P in FAIR_P) + " |")
    print("\n## integer audit (fair): acc int32 / int16 block-exp, |Δ| vs each other, max|S| int32, max e int16\n"
          "| arm | P | float | int32 | int16 | |i16-i32| pp | i32/float agree | max|S| i32 (L0..3) | max|M| i16 | max e |\n"
          "|" + "---|" * 10)
    for a in order:
        if ARMS[a]["task"] != "fair" or not G[a][0]["zero_mul"]:
            continue
        for P in (16, 32, 64, 128):
            i32, i16 = E(a, P, "acc_i32"), E(a, P, "acc_i16")
            dd = [abs(p - q) * 100 for p, q in zip(i16, i32) if p is not None]
            S = [max(r["eval"][str(P)].get(f"i32_L{i}_maxS", 0) for r in G[a]) for i in range(4)]
            M = max(r["eval"][str(P)].get(f"i16_L{i}_maxS", 0) for r in G[a] for i in range(4))
            Ex = max(r["eval"][str(P)].get(f"i16_L{i}_maxE", 0) for r in G[a] for i in range(4))
            print(f"| {a} | {P} | {mr(E(a, P, 'acc_float'))} | {mr(i32)} | {mr(i16)} | "
                  f"{max(dd or [float('nan')]):.2f} | {mr(E(a, P, 'i32_float_agree'))} | {S} | {M} | {Ex} |")
    print("\n## variable-gap MQAR (gaps {0,1,2,4}), float accuracy % by gap of the queried pair\n"
          "| arm | P | all | gap0 | gap1 | gap2 | gap4 | dist<=128 | dist>128 | n(d<=128/d>128) |\n|" + "---|" * 10)
    for a in order:
        if ARMS[a]["task"] != "gap":
            continue
        for P in GAP_P:
            e0 = G[a][0]["eval"][str(P)]
            print(f"| {a} | {P} | {mr(E(a, P, 'acc_float'))} | "
                  + " | ".join(mr(E(a, P, f"acc_float_gap{g}")) for g in GAPS)
                  + f" | {mr(E(a, P, 'acc_float_din'))} | {mr(E(a, P, 'acc_float_dout'))} | {e0['n_din']}/{e0['n_dout']} |")
    print("\n## gap x distance (float %), dist<=128 / dist>128\n| arm | P | " + " | ".join(f"gap{g} in / out" for g in GAPS)
          + " |\n|" + "---|" * (2 + len(GAPS)))
    for a in order:
        if ARMS[a]["task"] == "gap":
            for P in (32, 64, 128):
                print(f"| {a} | {P} | " + " | ".join(f"{mr(E(a, P, f'acc_float_gap{g}_din'))} / {mr(E(a, P, f'acc_float_gap{g}_dout'))}"
                                                     for g in GAPS) + " |")
    print("\n## gap-task integer audit (0-mul arms)\n| arm | P | float all | int32 all | int16 all | int32 gap0/1/2/4 | max|S| i32 |\n|---|---|---|---|---|---|---|")
    for a in order:
        if ARMS[a]["task"] == "gap" and G[a][0]["zero_mul"]:
            for P in (16, 32, 64):
                S = max(r["eval"][str(P)].get(f"i32_L{i}_maxS", 0) for r in G[a] for i in range(4))
                print(f"| {a} | {P} | {mr(E(a, P, 'acc_float'))} | {mr(E(a, P, 'acc_i32'))} | {mr(E(a, P, 'acc_i16'))} | "
                      + " / ".join(mr(E(a, P, f"acc_i32_gap{g}")) for g in GAPS) + f" | {S} |")
    print("\n## hybrid honesty probe: SWA mixer zeroed at eval (float %)\n| arm | P | all | gap0 | gap2 | dist<=128 | dist>128 |\n|---|---|---|---|---|---|---|")
    for a in order:
        if "eval_noswa" in G[a][0]:
            for P in (32, 64):
                F_ = lambda k: mr([r["eval_noswa"][str(P)].get(k) for r in G[a]])
                print(f"| {a} | {P} | {F_('acc_float')} | {F_('acc_float_gap0')} | {F_('acc_float_gap2')} | "
                      f"{F_('acc_float_din')} | {F_('acc_float_dout')} |")
    print("\n## per-seed fair P=64 float\n" + "\n".join(
        f"- {a}: " + ", ".join(f"s{r['seed']}={r['eval']['64']['acc_float']:.4f}" for r in sorted(G[a], key=lambda r: r['seed']))
        for a in order if ARMS[a]["task"] == "fair"))


# ============================================================================ self test
def self_test():
    torch.manual_seed(0)
    X = torch.from_numpy(MQAR(np.random.default_rng(0), 4, 16)[0])
    # 1. all-on corner == M4 DN4 (same init, same logits)
    a, b = build("Q_all_dn4", 3), m4.build("DN4", "mqar", 3)
    assert list(a.state_dict()) == list(b.state_dict())
    assert all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values()))
    with torch.no_grad():
        assert torch.equal(a(X), b(X))
    print("ok  Q_all_dn4 == M4/M6 DN4 (+shift): identical init, bit-identical logits")
    # 2. all-off corner == M6 Float-DN4 (load M6 FDNLM weights)
    import bench_m6_fair_mqar as m6  # read-only
    f = m6.build("FDN4S", 5)
    sd = {k.replace(".w", ".weight") if k.endswith((".n1.w", ".n2.w")) or k == "nf.w" else k: v
          for k, v in f.state_dict().items()}
    q0 = build("Q0_float", 0)
    q0.load_state_dict(sd)
    with torch.no_grad():
        e = (q0(X) - f(X)).abs().max().item()
    assert e < 1e-4, e
    print(f"ok  Q0_float == M6 Float-DN4 FDNLM on the same weights (max |Δlogit| {e:.1e})")
    # 3. each single-flag arm differs from Q0 only by its flag (same param names/shapes), all arms run
    for arm in ARMS:
        m = build(arm, 0)
        with torch.no_grad():
            assert m(X).shape == (4, X.shape[1], m4.MQ_V)
    print(f"ok  all {len(ARMS)} arms build + forward")
    # 4. causality: conv4 (tern + float), SWA hybrids — output at t<5 independent of tokens >= 5
    X2 = X.clone()
    X2[:, 5:] = 256
    for arm in ("G_DN4_conv4", "G_FDN4_fconv4", "HYB_DN4", "HYB_FPGDN", "G_FPGDN_conv4"):
        m = build(arm, 1)
        with torch.no_grad():
            assert torch.allclose(m(X)[:, :5], m(X2)[:, :5], atol=1e-5), arm
    c = Conv4(torch.randn(6, 4), True)
    xx = torch.randn(2, 9, 6)
    yy = c(xx)
    xx2 = xx.clone()
    xx2[:, 4:] = 7.0
    assert torch.allclose(c(xx2)[:, :4], yy[:, :4])
    print("ok  causal: conv4 (ternary + float), SWA hybrids")
    # 5. SWA window: position t must not see s < t - W
    att = swa_block(16, 2).mixer
    xa = torch.randn(1, 300, 16)
    xb = xa.clone()
    xb[:, :100] = torch.randn(1, 100, 16)
    with torch.no_grad():
        ya, yb = att(xa), att(xb)
    assert torch.allclose(ya[:, 100 + SWA_W:], yb[:, 100 + SWA_W:], atol=1e-5) and not torch.allclose(ya[:, 100:110], yb[:, 100:110])
    print(f"ok  SWA: t sees exactly s in [t-{SWA_W}, t]")
    # 6. conv4 integer parity: ternary taps on Q16 ints == float STE conv on the same values, exactly
    rng = np.random.default_rng(0)
    xi = rng.integers(-2 ** 18, 2 ** 18, size=(3, 20, 12))
    c = Conv4(torch.randn(12, 4), True)
    taps = torch.clamp(torch.round(c.w.detach()), -1, 1).long().numpy().T
    with torch.no_grad():
        yf = c(torch.from_numpy(xi).double()).numpy()
    assert np.array_equal(conv_i(xi, taps), yf.astype(np.int64)) and set(np.unique(taps)) <= {-1, 0, 1}
    print("ok  0-mul conv4 integer == STE float, taps in {-1,0,+1}")
    # 7. my int forward == M4 int_forward_v2 bit-exact on DN4 (+shift); int16 with lim=inf == int32 bit-exact
    vv = MQAR(np.random.default_rng(3), 4, 32)[0]
    m = build("Q_all_dn4", 1)
    for blk in m.blocks:  # larger v / beta so the state gets big
        blk.wb.bias.data.fill_(3.0)
    W = export(m)
    ref = m4.int_forward_v2(m4.export_v2(m), vv, m4.Ops8(), {})
    st = {}
    mine = int_fwd(W, vv, m4.Ops8(), st, "i32")
    assert np.array_equal(ref, mine)
    big = int_fwd(W, vv, m4.Ops8(), {}, "i16", lim=1 << 60)
    assert np.array_equal(ref, big)
    st16 = {}
    lo = int_fwd(W, vv, m4.Ops8(), st16, "i16")
    assert max(st16[f"L{i}_maxS"] for i in range(4)) <= LIM16
    ag = float((lo.argmax(-1) == ref.argmax(-1)).mean())
    print(f"ok  int_fwd(i32) == M4 int_forward_v2 bit-exact; i16(lim=inf) == i32 bit-exact; i16(2^14): stored "
          f"|M| <= 2^14, max|S| i32 {max(st[f'L{i}_maxS'] for i in range(4))}, max e {max(st16[f'L{i}_maxE'] for i in range(4))}, "
          f"argmax agree vs i32 {ag:.3f}")
    # 8. conv4 0-mul DN4: integer forward vs float STE sim
    mc = build("G_DN4_conv4", 2)
    xg = gap_batch(np.random.default_rng(4), 4, 16)[0]
    with torch.no_grad():
        sim = mc(torch.from_numpy(xg)).double().numpy()
    li = int_fwd(export(mc), xg, m4.Ops8(), {}, "i32") / 2 ** FRAC
    ag = float((li.argmax(-1) == sim.argmax(-1)).mean())
    print(f"{'ok ' if ag > 0.8 else 'WARN'} conv4 DN4 random-init int vs STE argmax agree {ag:.3f} "
          f"(max |Δlogit| {np.abs(li - sim).max():.3f}; trained-model audit decides)")
    # 9. gap generator: labels bound; gaps in {0,1,2,4}; dist = query pos - value pos
    for P in GAP_P:
        x, y, gq, dq = gap_batch(np.random.default_rng(P), 4, P, ret_meta=True)
        assert x.shape[1] == GAP_LEN[P]
        for i in range(4):
            kv, vp, p = {}, {}, 0
            while len(kv) < P:
                g = next(j for j in range(5) if x[i, p + 1 + j] != 256)
                assert g in GAPS and x[i, p] < 128 <= x[i, p + 1 + g] < 256
                kv[x[i, p]], vp[x[i, p]] = (x[i, p + 1 + g], g), p + 1 + g
                p += 2 + g
            pos = np.where(y[i] != -100)[0]
            assert len(pos) == P and pos.min() >= p
            assert all(kv[x[i, q]][0] == y[i, q] and kv[x[i, q]][1] == gq[i, q] and q - vp[x[i, q]] == dq[i, q] for q in pos)
    x, y, gq, dq = gap_batch(np.random.default_rng(9), 64, 64, ret_meta=True)
    print(f"ok  gap generator {{0,1,2,4}}: labels/gaps/dist verified; P=64 queries dist<=128: "
          f"{int(((dq <= 128) & (y != -100)).sum())}, >128: {int((dq > 128).sum())}")
    print(f"ok  state bytes/layer d_k=32,H=6: i32 {state_bytes(6, 32, 'i32')} B, i16 {state_bytes(6, 32, 'i16')} B "
          f"(ratio {state_bytes(6, 32, 'i32') / state_bytes(6, 32, 'i16'):.4f}x); bf16 {6 * 32 * 32 * 2} B")
    print("SELF-TEST PASS")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--arm", default="Q0_float")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--outdir", default="results/m8b_mqar_anatomy/runs")
    ap.add_argument("--ckdir", default=os.path.expanduser("~/m8b_ckpt"))
    a = ap.parse_args()
    if a.self_test:
        self_test()
    if a.time:  # s/step at the curriculum's last stage (P mix 16/32/64) + one P=64 int eval batch
        s = ARMS[a.arm]
        m4.mqar_batch = gap_batch if s["task"] == "gap" else MQAR
        m = build(a.arm, 0)
        m4.MQ_FIX = 32
        dt = m4.train(m, 1500, "mqar", 0, max_steps=5, log=10 ** 9)
        m4.MQ_FIX = None
        out = {"arm": a.arm, "params": m4.nparams(m), "s_per_step_P32": round(dt / 5, 3), "threads": torch.get_num_threads()}
        if getattr(m, "zero_mul", False):
            t = time.time()
            x = (MQAR if s["task"] == "fair" else gap_batch)(np.random.default_rng(0), 32, 64)[0]
            int_preds(m, x, "i32")
            out["int_s_per_32seq_P64"] = round(time.time() - t, 1)
        print(json.dumps(out), flush=True)
    if a.run:
        run_one(a.arm, a.seed, a.steps, a.lr, a.outdir, a.ckdir)
    if a.report:
        report(a.outdir)


if __name__ == "__main__":
    sys.exit(main())
