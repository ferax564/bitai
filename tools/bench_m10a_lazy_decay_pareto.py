#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""M10a: lazy-decay block-exponent O(K) DN4 state, iso-recall Pareto (d_k in {32,64,128}), bit-exact dense-replay
vs sparse-schedule audit, and a frozen hostile pass-fused 16-bit dense GDN transaction model.

MQAR protocol, models, curriculum, training, integer forward building blocks are imported READ-ONLY from
tools/bench_m4_int8_shift_deltanet.py and tools/bench_m8b_mqar_anatomy_hybrid.py. One process-level patch:
m4.tern_topk := m8b.tern_topk_safe, so every DN4 arm (shift AND conv4) uses the same zero-safe STE (hard values are
identical to m4.tern_topk; only the soft-path epsilon differs).

Families x d_k (d=192/H=6 for d_k=32, d=256/H=4 for 64, d=256/H=2 for 128; K=8; 4 layers; 1500 steps; lr 2e-3):
  S<dk>  DN4_shift        0-mul DN4 + 1-token half-channel shift
  C<dk>  DN4_conv4        0-mul DN4 + ternary (0-mul) causal 4-tap conv on q/k/v
  F<dk>  FloatDN4_conv4   Float-DN4 + float conv4 (unconfounded float control)
  G<dk>  NativeGDN_conv4  float Gated DeltaNet (m4.FPGDN: float short conv4 + SiLU, continuous sigmoid gates)
  Q<dk>  QGateGDN_conv4   same GDN, gates trained with DN4's STE quantisers (alpha in fixR levels + exact 1, beta = 2^-j or exact 0)
  H<dk>  G + M6's half-channel 1-token shift on the normalised mixer input (== M6 FPGDNS, the GDN that learns MQAR)
  J<dk>  Q + the same shift (quantised-gate GDN that learns MQAR)
  (G/Q replicate M6's FPGDNN failure: without the shift, float GDN does not learn MQAR in 1500 steps.)
Eval: fresh draws, rng seed 7777+P, 256 seqs (float), first 128 seqs for integer / 16-bit modes, P in {16,32,64,128}.

DN state arithmetics (integer forward, only + - shifts compares selects table lookups):
  i32    eager decay, int64-held Q16 state (== m8b.int_fwd 'i32', bit-exact; self-test)
  e16    M8B eager block-exponent int16 (m8b.int_fwd 'i16', read-only reuse; full-head max scan every step)
  lazy   S = M * 2^(lambda), M int16 (|M| <= 2^14), lambda an int32 Q.16 log2 accumulator per head.
         decay: lambda += LOG2A[level] (17-entry ROM, 0 row accesses). Gains applied at read / write time:
         lambda rounded to a 1/B-octave grid -> (e, f); read  y = rs(sum_K +-M rows * g(f) * 2^(e-m)),
         write delta' = delta * g^-1(f) * 2^-e, g / g^-1 = optimal NT-term signed-power-of-two (CSD) constants.
         Overflow trigger is O(K): only freshly written rows can exceed 2^14. On overflow: whole-head rescale
         M >>= s (+headroom), lambda += s  (d_k reads + d_k writes, COUNTED). Tracked bound B_h = monotone max of
         written-row maxima (1 x 16b register/head), reset to the exact max at each rescale; dense replay asserts
         max|M| <= B_h <= 2^14 on every step (0 uncounted clips). Pre-rescale when -e > ECAP (lambda underflow
         guard, also COUNTED).

  --self-test
  --part1 base|grid|synth|g2 [--bins B --terms NT --headroom h --e0 E]
  --time --arm A
  --run --arm A --seed S
  --report
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import itertools
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_m4_int8_shift_deltanet as m4  # noqa: E402  (read-only import)
import bench_m8b_mqar_anatomy_hybrid as m8b  # noqa: E402  (read-only import)
import bench_m6_fair_mqar as m6  # noqa: E402  (read-only import: FPBlockS = GDN block + M6 1-token shift)

m4.tern_topk = m8b.tern_topk_safe  # consistent zero-safe STE across ALL DN4 arms (hard values identical)

OUT = "results/m10a_lazy_decay"
M6_CKPT = "results/m6_mqar_dn_rtl/mqar/fair_DN4S_s0_n1500_lr0.002.pt"
MQAR = m8b.MQAR
FRAC = m4.FRAC
rs = m4.r5.IntOps.rshift
SHAPE = {32: (192, 6), 64: (256, 4), 128: (256, 2)}
FAMS = {"S": "DN4_shift", "C": "DN4_conv4", "F": "FloatDN4_conv4", "G": "NativeGDN_conv4", "Q": "QGateGDN_conv4",
        "H": "NativeGDN_conv4+shift", "J": "QGateGDN_conv4+shift"}
GDNF = "GQHJ"
EVAL_P = (16, 32, 64, 128)
EVAL_SEED = 7777
N_EVAL, N_INT = 256, 128
LIM = 1 << 14
LF, PP, ECAP = 16, 20, 30
NODECAY = len(m4.DN_LV) - 1
LOG2A = np.array([0 if dl == 0 else int(round(math.log2(1 - dl) * 2 ** LF)) for dl, _, _ in m4.DN_LV], dtype=np.int64)
UNITY_EPS = 2.0 ** -17  # a 16-bit gate register rounds 1-alpha < 2^-17 to exact unity, beta < 2^-17 to exact zero


# ============================================================================ models
class QFPGDN(m4.FPGDN):
    """m4.FPGDN with DN4's gate quantisers (STE): alpha in the fixR level set + exact 1 ("no decay"), beta = 2^-j or 0."""

    def forward(self, x):
        B, T, d = x.shape
        y = F.conv1d(F.pad(self.qkv(x).transpose(1, 2), (3, 0)), self.conv, groups=3 * d)
        q, k, v = (t.reshape(B, self.H, self.dk, T).transpose(-1, -2) for t in F.silu(y).split(d, 1))
        fa, fb = self.a(x), self.b(x)
        ac = torch.clamp(torch.sigmoid(fa), min=m4.A_MIN)
        lv = torch.tensor([z for z, _, _ in m4.DN_LV])[sum((fa >= t).long() for t in m4.DN_THR)]
        gl = torch.log(ac + m4.sg(1 - lv - ac))
        bc = torch.sigmoid(fb)
        j = torch.round(F.softplus(-fb) / m4.LN2)
        beta = bc + m4.sg(torch.where(j <= 4, torch.pow(2.0, -j), torch.zeros_like(j)) - bc)
        o = m4.gdr_chunk(F.normalize(q, dim=-1), F.normalize(k, dim=-1), v, gl.transpose(1, 2), beta.transpose(1, 2))
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-6) * self.nw
        return self.o(o.transpose(1, 2).reshape(B, T, d) * F.silu(self.g(x)))


def parse(arm):
    return arm[0], int(arm.split("@")[0][1:])


def build(arm, seed):
    fam, dk = parse(arm)
    d, H = SHAPE[dk]
    torch.manual_seed(seed)
    if fam in GDNF:
        m = m4.FPLM("G", d=d, vocab=m4.MQ_V, H=H)
        for b in m.blocks:
            if fam in "QJ":
                b.mixer.__class__ = QFPGDN
            if fam in "HJ":
                b.__class__ = m6.FPBlockS
        m.zero_mul = False
        return m
    fl = dict(qk=1, ab=1, act=1, w=1) if fam in "SC" else dict(qk=0, ab=0, act=0, w=0)
    return m8b.ALM(d, H, 8, mixer="shift" if fam == "S" else "conv", conv_tern=(fam == "C"), **fl)


ARMS = [f + str(dk) for dk in (128, 64, 32) for f in "CGQHJSF"]


def state_bytes(H, dk):  # per layer
    return {"i32": H * dk * dk * 4, "e16_bexp": H * dk * dk * 2 + H, "lazy_i16": H * dk * dk * 2 + H * (4 + 2),
            "gdn_fp32": H * dk * dk * 4, "gdn16_bexp": H * dk * dk * 2 + H}


# ============================================================================ CSD gain tables
def best_spt(x, nt, pmin=-1, pmax=12):
    """Optimal <= nt-term signed-power-of-two approximation of x: list of (sign, p) with value sum sign*2^-p."""
    best, bt = abs(x), []
    ps = range(pmin, pmax + 1)
    for n in range(1, nt + 1):
        for combo in itertools.combinations(ps, n):
            for sg in itertools.product((1, -1), repeat=n):
                err = abs(x - sum(s * 2.0 ** -p for s, p in zip(sg, combo)))
                if err < best - 1e-15:
                    best, bt = err, list(zip(sg, combo))
    return bt + [(0, 0)] * (nt - len(bt)), best


class Cfg:
    def __init__(self, bins=16, terms=3, headroom=1, e0=4):
        self.bins, self.terms, self.h, self.e0 = bins, terms, headroom, e0
        self.lb = int(round(math.log2(bins)))
        assert 1 << self.lb == bins
        g = [best_spt(2.0 ** (f / bins), terms) for f in range(bins)]
        gi = [best_spt(2.0 ** (-f / bins), terms) for f in range(bins)]
        self.Gs = np.array([[s for s, _ in t] for t, _ in g], dtype=np.int64)
        self.Gp = np.array([[p for _, p in t] for t, _ in g], dtype=np.int64)
        self.GIs = np.array([[s for s, _ in t] for t, _ in gi], dtype=np.int64)
        self.GIp = np.array([[p for _, p in t] for t, _ in gi], dtype=np.int64)
        self.gerr = max(e / 2.0 ** (f / bins) for f, (_, e) in enumerate(g))
        self.gierr = max(e / 2.0 ** (-f / bins) for f, (_, e) in enumerate(gi))

    def d(self):
        return {"bins": self.bins, "terms": self.terms, "headroom": self.h, "e0": self.e0,
                "max_rel_err_g": self.gerr, "max_rel_err_ginv": self.gierr}

    def ef(self, lam):
        lq = rs(lam, LF - self.lb)
        return lq >> self.lb, lq & (self.bins - 1)

    def scale(self, x, f, sh, inv=False):
        """round(x * gain(f) * 2^sh): shifts + one rounding. x (..., dv); f, sh broadcast over x[..., 0]."""
        Ts, Tp = (self.GIs, self.GIp) if inv else (self.Gs, self.Gp)
        z = 0
        for j in range(self.terms):
            z = z + np.asarray(Ts[f, j])[..., None] * np.left_shift(x, PP - np.asarray(Tp[f, j])[..., None])
        k = np.asarray(sh - PP)[..., None]
        return np.where(k >= 0, np.left_shift(z, np.clip(k, 0, 40)), rs(z, np.clip(-k, 0, 62)))


def nbits_over(mx, lim=LIM):  # smallest s with mx <= lim << s (comparisons only)
    return sum((mx > (np.int64(lim) << i)).astype(np.int64) for i in range(48))


# ============================================================================ DN mixers (vectorised over (n, H))
def gate_stats(ki, qi, di, bj, K):
    dec, act = di != NODECAY, bj < 5
    U = 2 * K - (ki[..., :, None] == qi[..., None, :]).sum((-1, -2))
    cnt = [[int(((dec == a) & (act == b)).sum()) for b in (0, 1)] for a in (0, 1)]
    usum = [[int(U[(dec == a) & (act == b)].sum()) for b in (0, 1)] for a in (0, 1)]
    return {"N": int(dec.size), "cnt": cnt, "usum": usum}


def mix_i32(ki, ks, qi, qs, v, di, bj, dk, K, st):
    """Eager int32 DN mixer == m8b.int_fwd 'i32' (decay applied only to decaying heads; same arithmetic)."""
    n, T, H, _ = ki.shape
    m = int(round(math.log2(K)))
    k1, k2 = m4.DK1[di], m4.DK2[di]
    S = np.zeros((n, H, dk, dk), dtype=np.int64)
    y = np.empty((n, T, H, dk), dtype=np.int64)
    smax = 0
    for t in range(T):
        dm = k1[:, t] > 0
        if dm.any():
            a, b = np.nonzero(dm)
            Ss = S[a, b]
            a1, a2 = k1[a, t, b][:, None, None], k2[a, t, b][:, None, None]
            S[a, b] = Ss - rs(Ss, a1) - np.where(a2 > 0, rs(Ss, a2), 0)
        ix = np.broadcast_to(ki[:, t][..., None], (n, H, K, dk))
        sgn = ks[:, t][..., None]
        rows = np.take_along_axis(S, ix, 2)
        err = v[:, t] - rs(np.where(sgn > 0, rows, -rows).sum(2), m)
        dl = np.where((bj[:, t] >= 5)[..., None], 0, rs(err, bj[:, t][..., None]))[:, :, None, :]
        new = rows + np.where(sgn > 0, dl, -dl)
        np.put_along_axis(S, ix, new, 2)
        smax = max(smax, int(np.abs(new).max()))
        qx = np.broadcast_to(qi[:, t][..., None], (n, H, K, dk))
        qrow = np.take_along_axis(S, qx, 2)
        y[:, t] = rs(np.where(qs[:, t][..., None] > 0, qrow, -qrow).sum(2), m)
    st["maxS"] = max(st.get("maxS", 0), smax)
    return y


def mix_lazy(ki, ks, qi, qs, v, di, bj, dk, K, cfg, st, lim=LIM):
    n, T, H, _ = ki.shape
    m = int(round(math.log2(K)))
    M = np.zeros((n, H, dk, dk), dtype=np.int64)
    lam = np.full((n, H), np.int64(cfg.e0) << LF, dtype=np.int64)
    Bh = np.zeros((n, H), dtype=np.int64)
    y = np.empty((n, T, H, dk), dtype=np.int64)
    L2A = LOG2A[di]
    act = bj < 5
    resc = pre = 0
    svals, gaps_ = [], []
    last = np.full((n, H), -1)
    maxM, emin, emax = 0, 10 ** 9, -10 ** 9
    for t in range(T):
        lam = lam + L2A[:, t]
        e, f = cfg.ef(lam)
        at = act[:, t]
        pm = at & (-e > ECAP)
        if pm.any():  # lambda-underflow guard: whole-head shift, counted
            s0 = np.where(pm, -e - ECAP, 0)
            a, b = np.nonzero(pm)
            M[a, b] = rs(M[a, b], s0[a, b][:, None, None])
            lam = lam + (s0 << LF)
            e, f = cfg.ef(lam)
            Bh[a, b] = np.abs(M[a, b]).max((1, 2))
            pre += int(pm.sum())
        ix = np.broadcast_to(ki[:, t][..., None], (n, H, K, dk))
        sgn = ks[:, t][..., None]
        rows = np.take_along_axis(M, ix, 2)
        acc = np.where(sgn > 0, rows, -rows).sum(2)
        err = v[:, t] - cfg.scale(acc, f, e - m)
        dl = np.where(at[..., None], rs(err, np.where(at, bj[:, t], 0)[..., None]), 0)
        dlp = cfg.scale(dl, f, -e, inv=True)
        new = rows + np.where(sgn > 0, dlp[:, :, None, :], -dlp[:, :, None, :])
        mx = np.abs(new).max((2, 3))
        np.put_along_axis(M, ix, new, 2)
        ov = at & (mx > lim)
        if ov.any():
            s = np.where(ov, nbits_over(mx, lim) + cfg.h, 0)
            a, b = np.nonzero(ov)
            Mo = rs(M[a, b], s[a, b][:, None, None])
            M[a, b] = Mo
            lam = lam + (s << LF)
            e, f = cfg.ef(lam)
            Bh[a, b] = np.abs(Mo).max((1, 2))
            resc += int(ov.sum())
            svals += s[a, b].tolist()
            gaps_ += (t - last[a, b]).tolist()
            last[a, b] = t
        upd = at & ~ov
        Bh = np.where(upd, np.maximum(Bh, mx), Bh)
        maxM = max(maxM, int(Bh.max()))
        qx = np.broadcast_to(qi[:, t][..., None], (n, H, K, dk))
        qrow = np.take_along_axis(M, qx, 2)
        y[:, t] = cfg.scale(np.where(qs[:, t][..., None] > 0, qrow, -qrow).sum(2), f, e - m)
        emin, emax = min(emin, int(e.min())), max(emax, int(e.max()))
    assert maxM <= lim, maxM  # B_h bounds every stored mantissa; never clipped
    st["resc"] = st.get("resc", 0) + resc
    st["pre"] = st.get("pre", 0) + pre
    st["maxM"] = max(st.get("maxM", 0), maxM)
    st["emin"], st["emax"] = min(st.get("emin", 10 ** 9), emin), max(st.get("emax", -10 ** 9), emax)
    st.setdefault("s_hist", {})
    for s in svals:
        st["s_hist"][str(s)] = st["s_hist"].get(str(s), 0) + 1
    st["gap_sum"] = st.get("gap_sum", 0) + int(sum(gaps_))
    return y


def int_fwd2(W, X, ops, st, mode, cfg=None, cap=None):
    """m8b.int_fwd with the state mixer swapped (i32 eager / lazy i16). st[f'L{li}'] collects ledger stats."""
    d = W["d"]
    two = np.int64(2 << FRAC)
    Q = m4.q8i

    def L(xs, Lw):
        x, sh = xs
        yy = ops.tern(x, Lw["P"], Lw["N"])
        e1, s, e2 = Lw["sc"]
        yy = ops.csd(yy, e1 + sh, s, e2 + sh)
        return yy if Lw["b"] is None else yy + Lw["b"]

    def gate(g, yy):
        j = sum((g <= t).astype(np.int64) for t in m4.GTHR)
        return np.where(j <= 3, rs(yy, np.minimum(j, 3)), 0)

    h = ops.chk(W["emb"][X])
    n, T, _ = h.shape
    for li, Bk in enumerate(W["blocks"]):
        hn = ops.norm(h, Bk["n1"], True, d)
        xs = Q(m4.tshift_i(hn) if Bk["conv"] is None else hn)
        H, K, dk = Bk["H"], Bk["K"], Bk["dk"]
        qr, kr, vr = L(xs, Bk["wq"]), L(xs, Bk["wk"]), L(xs, Bk["wv"])
        if Bk["conv"] is not None:
            qr, kr, vr = np.split(ops.chk(m8b.conv_i(np.concatenate([qr, kr, vr], -1), Bk["conv"])), 3, -1)
        qr, kr = qr.reshape(n, T, H, dk), kr.reshape(n, T, H, dk)
        v = np.clip(vr, -two, two).reshape(n, T, H, dk)
        fa, fb, g = L(xs, Bk["wa"]), L(xs, Bk["wb"]), L(xs, Bk["wg"])
        ki, ks = m4.topk_i(kr, K)
        qi, qs = m4.topk_i(qr, K)
        di = sum((fa >= t).astype(np.int64) for t in m4.DTHR)
        bj = sum((fb <= t).astype(np.int64) for t in m4.BTHR)
        sl = st.setdefault(f"L{li}", {})
        gs = gate_stats(ki, qi, di, bj, K)
        if "N" in sl:
            sl["N"] += gs["N"]
            sl["cnt"] = (np.array(sl["cnt"]) + gs["cnt"]).tolist()
            sl["usum"] = (np.array(sl["usum"]) + gs["usum"]).tolist()
        else:
            sl.update(gs)
        sl.update(H=H, dk=dk, K=K)
        y = mix_i32(ki, ks, qi, qs, v, di, bj, dk, K, sl) if mode == "i32" else \
            mix_lazy(ki, ks, qi, qs, v, di, bj, dk, K, cfg, sl)
        if cap is not None:
            cap.append(dict(ki=ki[0], ks=ks[0], qi=qi[0], qs=qs[0], v=v[0], di=di[0], bj=bj[0], y=y[0], dk=dk, K=K))
        o = gate(g, y.reshape(n, T, d))
        h = ops.chk(h + L(Q(o), Bk["wo"]))
        z = np.maximum(L(Q(ops.norm(h, Bk["n2"], True, d)), Bk["w1"]), 0)
        h = ops.chk(h + L(Q(z), Bk["w2"]))
    return L(Q(ops.norm(h, W["nf"], True, d)), W["head"])


def int_preds(W, x, mode, cfg=None, bs=32):
    ops, st = m4.Ops8(), {}
    p = np.concatenate([int_fwd2(W, x[s:s + bs], ops, st, mode, cfg).argmax(-1) for s in range(0, len(x), bs)])
    return p, st, ops


# ============================================================================ G2: dense replay vs sparse row-SRAM schedule
class SRAM:
    def __init__(self, dk, dv):
        self.m, self.R, self.W = np.zeros((dk, dv), dtype=np.int64), 0, 0

    def rd(self, i):
        self.R += 1
        return self.m[i].copy()

    def wr(self, i, r):
        self.W += 1
        self.m[i] = r


def _digest(*arrs):
    h = hashlib.blake2b(digest_size=8)
    for a in arrs:
        h.update(np.ascontiguousarray(a, dtype=np.int64).tobytes())
    return h.digest()


def fnv64(chunks):
    h = 0xcbf29ce484222325
    for c in chunks:
        for byte in c:
            h = ((h ^ byte) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def head_trace(c, h):
    return {k: c[k][:, h] for k in ("ki", "ks", "qi", "qs", "v", "di", "bj")} | {"y": c["y"][:, h]}


def dense_head(tr, dk, K, mode, cfg):
    """Dense replay: every step touches all d_k rows (dense ternary k/q vectors, full-matrix update)."""
    m = int(round(math.log2(K)))
    S = np.zeros((dk, dk), dtype=np.int64)
    lam, Bh = np.int64((cfg.e0 if cfg else 0)) << LF, np.int64(0)
    ys, sts, resc = [], [], 0
    T = len(tr["di"])
    for t in range(T):
        kd = np.zeros(dk, dtype=np.int64)
        kd[tr["ki"][t]] = tr["ks"][t]
        qd = np.zeros(dk, dtype=np.int64)
        qd[tr["qi"][t]] = tr["qs"][t]
        act = tr["bj"][t] < 5
        if mode == "i32":
            k1, k2 = m4.DK1[tr["di"][t]], m4.DK2[tr["di"][t]]
            if k1 > 0:
                S = S - rs(S, k1) - (rs(S, k2) if k2 > 0 else 0)
            err = tr["v"][t] - rs((kd[:, None] * S).sum(0), m)
            dl = rs(err, tr["bj"][t]) if act else np.zeros(dk, dtype=np.int64)
            S = S + kd[:, None] * dl[None, :]
            y = rs((qd[:, None] * S).sum(0), m)
            ys.append(y)
            sts.append(_digest(S))
            continue
        lam = lam + LOG2A[tr["di"][t]]
        e, f = cfg.ef(lam)
        if act and -e > ECAP:
            S = rs(S, -e - ECAP)
            lam = lam + (np.int64(-e - ECAP) << LF)
            e, f = cfg.ef(lam)
            Bh = np.abs(S).max()
            resc += 1
        if act:
            err = tr["v"][t] - cfg.scale((kd[:, None] * S).sum(0), f, e - m)
            dlp = cfg.scale(rs(err, tr["bj"][t]), f, -e, inv=True)
            Sn = S + kd[:, None] * dlp[None, :]
            if np.abs(Sn).max() > LIM:  # full-matrix max (== written-row max: other rows are unchanged)
                s = int(nbits_over(np.abs(Sn).max())) + cfg.h
                Sn = rs(Sn, s)
                lam = lam + (np.int64(s) << LF)
                e, f = cfg.ef(lam)
                Bh = np.abs(Sn).max()
                resc += 1
            else:
                Bh = max(Bh, np.abs(Sn[tr["ki"][t]]).max())
            S = Sn
        assert np.abs(S).max() <= Bh <= LIM or not S.any()  # anti-clip audit on the dense side
        y = cfg.scale((qd[:, None] * S).sum(0), f, e - m)
        ys.append(y)
        sts.append(_digest(S, [lam, Bh]))
    return np.array(ys), sts, resc


def sparse_head(tr, dk, K, mode, cfg):
    """Sparse schedule on an explicit row SRAM with counters. K-row on-chip buffer for k rows + y accumulator."""
    m = int(round(math.log2(K)))
    mem = SRAM(dk, dk)
    lam, Bh = np.int64((cfg.e0 if cfg else 0)) << LF, np.int64(0)
    ys, sts, led, resc = [], [], [], 0
    T = len(tr["di"])
    for t in range(T):
        R0, W0 = mem.R, mem.W
        kl, ksg = list(tr["ki"][t]), dict(zip(tr["ki"][t], tr["ks"][t]))
        qsg = dict(zip(tr["qi"][t], tr["qs"][t]))
        act = bool(tr["bj"][t] < 5)
        dec = tr["di"][t] != NODECAY
        yacc = np.zeros(dk, dtype=np.int64)
        pre_f = ov_f = 0
        if mode == "i32":
            k1, k2 = m4.DK1[tr["di"][t]], m4.DK2[tr["di"][t]]
            buf = {}
            if k1 > 0:  # decay pass: every row RMW once; k rows held in the buffer, written once at the end
                for i in range(dk):
                    r = mem.rd(i)
                    r = r - rs(r, k1) - (rs(r, k2) if k2 > 0 else 0)
                    if i in ksg:
                        buf[i] = r
                    else:
                        if i in qsg:
                            yacc += qsg[i] * r
                        mem.wr(i, r)
            elif act:  # one pass over k u q: k rows -> buffer, q\k rows -> y accumulator
                for i in kl + [i for i in qsg if i not in ksg]:
                    r = mem.rd(i)
                    if i in ksg:
                        buf[i] = r
                    else:
                        yacc += qsg[i] * r
            else:  # beta = 0, no decay: read the q rows only
                for i in qsg:
                    yacc += qsg[i] * mem.rd(i)
            if buf:
                acc = sum(ksg[i] * buf[i] for i in kl)
                dl = rs(tr["v"][t] - rs(acc, m), tr["bj"][t]) if act else np.zeros(dk, dtype=np.int64)
                for i in kl:
                    nr = buf[i] + ksg[i] * dl
                    mem.wr(i, nr)
                    if i in qsg:
                        yacc += qsg[i] * nr
            y = rs(yacc, m)
            ys.append(y)
            sts.append(_digest(mem.m))
            led.append((mem.R - R0, mem.W - W0, int(dec), int(act), 0, 0))
            continue
        lam = lam + LOG2A[tr["di"][t]]
        e, f = cfg.ef(lam)
        if act and -e > ECAP:
            s0 = -e - ECAP
            mx = 0
            for i in range(dk):
                r = rs(mem.rd(i), s0)
                mem.wr(i, r)
                mx = max(mx, int(np.abs(r).max()))
            lam, Bh = lam + (np.int64(s0) << LF), np.int64(mx)
            e, f = cfg.ef(lam)
            pre_f = 1
            resc += 1
        if act:
            buf = {}
            for i in kl + [i for i in qsg if i not in ksg]:
                r = mem.rd(i)
                if i in ksg:
                    buf[i] = r
                else:
                    yacc += qsg[i] * r
            acc = sum(ksg[i] * buf[i] for i in kl)
            err = tr["v"][t] - cfg.scale(acc, f, e - m)
            dlp = cfg.scale(rs(err, tr["bj"][t]), f, -e, inv=True)
            new = {i: buf[i] + ksg[i] * dlp for i in kl}
            mx = max(int(np.abs(r).max()) for r in new.values())  # O(K) trigger: only written rows can grow
            if mx > LIM:  # whole-head rescale pass, d_k reads + d_k writes, counted
                s = int(nbits_over(np.int64(mx))) + cfg.h
                yacc[:] = 0
                bmax = 0
                for i in range(dk):
                    r = mem.rd(i)
                    r = rs(new[i] if i in new else r, s)
                    mem.wr(i, r)
                    bmax = max(bmax, int(np.abs(r).max()))
                    if i in qsg:
                        yacc += qsg[i] * r
                lam, Bh = lam + (np.int64(s) << LF), np.int64(bmax)
                e, f = cfg.ef(lam)
                ov_f = 1
                resc += 1
            else:
                for i in kl:
                    mem.wr(i, new[i])
                    if i in qsg:
                        yacc += qsg[i] * new[i]
                Bh = max(Bh, np.int64(mx))
        else:
            for i in qsg:
                yacc += qsg[i] * mem.rd(i)
        y = cfg.scale(yacc, f, e - m)
        ys.append(y)
        sts.append(_digest(mem.m, [lam, Bh]))
        led.append((mem.R - R0, mem.W - W0, int(dec), int(act), pre_f, ov_f))
    return np.array(ys), sts, led, resc


def analytic_step(dk, K, U, dec, act, pre, ov, mode):
    """Frozen per-step ledger (rows) for the sparse DN schedules, K-row buffer. pre / ov = underflow-guard /
    overflow whole-head passes (d_k R + d_k W each); on an overflow step the K row writes are subsumed by the pass."""
    if mode == "i32":
        if dec:
            return dk, dk
        return (U, K) if act else (K, 0)
    if not act:
        return K, 0
    return U + dk * (pre + ov), dk * (pre + ov) + (0 if ov else K)


def g2_audit(caps, mode, cfg, max_heads=None):
    """caps: per-layer captured mixer inputs/outputs of sequence 0. Returns mismatch counts + ledger checks."""
    res = {"head_steps": 0, "y_mismatch_dense_vs_sparse": 0, "state_mismatch_dense_vs_sparse": 0,
           "y_mismatch_vs_vectorised": 0, "ledger_mismatch_steps": 0, "rescales": 0, "R": 0, "W": 0}
    hd, hs = [], []
    for c in caps:
        H = c["ki"].shape[1]
        for h in range(H if max_heads is None else min(H, max_heads)):
            tr = head_trace(c, h)
            yd, sd, rd_ = dense_head(tr, c["dk"], c["K"], mode, cfg)
            ysp, ssp, led, rsp = sparse_head(tr, c["dk"], c["K"], mode, cfg)
            T = len(tr["di"])
            res["head_steps"] += T
            res["y_mismatch_dense_vs_sparse"] += int((yd != ysp).any(1).sum())
            res["state_mismatch_dense_vs_sparse"] += int(sum(a != b for a, b in zip(sd, ssp)))
            res["y_mismatch_vs_vectorised"] += int((ysp != tr["y"]).any(1).sum())
            res["rescales"] += rsp
            assert rd_ == rsp
            for t, (r, w, dec, act, pre, ov) in enumerate(led):
                U = len(set(tr["ki"][t]) | set(tr["qi"][t]))
                ar, aw = analytic_step(c["dk"], c["K"], U, dec, act, pre, ov, mode)
                res["ledger_mismatch_steps"] += int((r, w) != (ar, aw))
                res["R"] += r
                res["W"] += w
            hd += [_digest(yd)] + sd
            hs += [_digest(ysp)] + ssp
    res["fnv64_dense"], res["fnv64_sparse"] = fnv64(hd), fnv64(hs)
    return res


# ============================================================================ GDN transaction schedules (frozen) + proof
def gdn_ledger(c, dk):
    """c: {'N', 'cnt'[dec][act]} where dec = alpha != 1 (exact), act = beta != 0 (exact). Rows per head-step."""
    N, cnt = c["N"], c["cnt"]
    Nact = cnt[0][1] + cnt[1][1]
    return {
        # FROZEN pre-registered gdn_head_tile_v2: b=0&a=1: dk R | b=0&a<1: fused RMW dk R + dk W | b>0: read pass + RMW
        "gdn_v2": ((dk * N + dk * Nact) / N, dk * (cnt[1][0] + Nact) / N),
        # stricter (post-hoc) exact schedule: step t's rank-1 write deferred into step t+1's single RMW pass
        "gdn_v2_LA": (dk, dk * (N - cnt[0][0]) / N),
        # + lazy scalar decay in GDN too (writes only when beta>0). Analytic only (changes rounding).
        "gdn_v2_LA_lazy": (dk, dk * Nact / N),
    }


def dn_ledger(c, dk, K, resc=0, pre=0):
    N, cnt, us = c["N"], c["cnt"], c["usum"]
    Nact, Ndec = cnt[0][1] + cnt[1][1], cnt[1][0] + cnt[1][1]
    Uact = us[0][1] + us[1][1]
    full = resc + pre
    lazy_b = ((Uact + K * (N - Nact) + dk * full) / N, (K * (Nact - resc) + dk * full) / N)
    return {
        "dn_lazy_buf": lazy_b,
        "dn_lazy_nobuf": (lazy_b[0] + K * (Nact - resc) / N, lazy_b[1]),
        "dn_eager": ((dk * Ndec + us[0][1] + K * cnt[0][0]) / N, (dk * Ndec + K * cnt[0][1]) / N),
        "dn_dense_replay": ((dk * N + dk * Nact + dk * full) / N, (dk * Nact + dk * full) / N),
    }


def gdn_fixed_ref(k, q, v, al, be, F_=14):
    T, dk = k.shape
    S = np.zeros((dk, v.shape[1]), dtype=np.int64)
    ys = []
    for t in range(T):
        Sd = rs(al[t] * S, F_)
        u = rs(be[t] * (v[t] - rs((k[t][:, None] * Sd).sum(0), F_)), F_)
        S = Sd + rs(k[t][:, None] * u[None, :], F_)
        ys.append(rs((q[t][:, None] * S).sum(0), F_))
    return np.array(ys), S


def gdn_sched_v2(k, q, v, al, be, F_=14):
    T, dk = k.shape
    one = 1 << F_
    mem = SRAM(dk, v.shape[1])
    ys, led = [], []
    for t in range(T):
        R0, W0 = mem.R, mem.W
        ya = 0
        if be[t] == 0 and al[t] == one:
            for i in range(dk):
                ya = ya + q[t, i] * mem.rd(i)
        elif be[t] == 0:
            for i in range(dk):
                r = rs(al[t] * mem.rd(i), F_)
                mem.wr(i, r)
                ya = ya + q[t, i] * r
        else:
            vo = 0
            for i in range(dk):
                vo = vo + k[t, i] * rs(al[t] * mem.rd(i), F_)
            u = rs(be[t] * (v[t] - rs(vo, F_)), F_)
            for i in range(dk):
                r = rs(al[t] * mem.rd(i), F_) + rs(k[t, i] * u, F_)
                mem.wr(i, r)
                ya = ya + q[t, i] * r
        ys.append(rs(ya, F_))
        led.append((mem.R - R0, mem.W - W0))
    return np.array(ys), mem.m.copy(), led


def gdn_sched_la(k, q, v, al, be, F_=14):
    """One RMW pass per step: apply step t-1's pending (alpha, k, u) to each row on the fly, write it back, and
    accumulate step t's k^T(alpha S) and q^T(alpha S) from the same row. y_t adds q^T rs(k u^T) from registers."""
    T, dk = k.shape
    one = 1 << F_
    mem = SRAM(dk, v.shape[1])
    pend = None
    ys, led = [], []
    for t in range(T):
        R0, W0 = mem.R, mem.W
        vo, ya = 0, 0
        for i in range(dk):
            r = mem.rd(i)
            if pend is not None:
                pa, pk, pu = pend
                r = rs(pa * r, F_) + rs(pk[i] * pu, F_)
                mem.wr(i, r)
            sd = rs(al[t] * r, F_)
            vo, ya = vo + k[t, i] * sd, ya + q[t, i] * sd
        u = rs(be[t] * (v[t] - rs(vo, F_)), F_)
        corr = (q[t][:, None] * rs(k[t][:, None] * u[None, :], F_)).sum(0)
        ys.append(rs(ya + corr, F_))
        pend = (al[t], k[t], u) if (al[t] != one or be[t] != 0) else None
        led.append((mem.R - R0, mem.W - W0))
    R0, W0 = mem.R, mem.W
    if pend is not None:  # end-of-sequence flush
        for i in range(dk):
            mem.wr(i, rs(pend[0] * mem.rd(i), F_) + rs(pend[1][i] * pend[2], F_))
    return np.array(ys), mem.m.copy(), led, (mem.R - R0, mem.W - W0)


def gdn_sched_verify(dk=32, T=400, seed=0):
    rng = np.random.default_rng(seed)
    F_ = 14
    one = 1 << F_
    k = np.round(rng.standard_normal((T, dk)) / math.sqrt(dk) * one).astype(np.int64)
    q = np.round(rng.standard_normal((T, dk)) / math.sqrt(dk) * one).astype(np.int64)
    v = rng.integers(-2 << 16, 2 << 16, size=(T, dk))
    al = np.where(rng.random(T) < 0.4, one, rng.integers(one // 4, one, size=T)).astype(np.int64)
    be = np.where(rng.random(T) < 0.4, 0, rng.integers(1, one + 1, size=T)).astype(np.int64)
    yr, Sr = gdn_fixed_ref(k, q, v, al, be)
    y2, S2, l2 = gdn_sched_v2(k, q, v, al, be)
    yl, Sl, ll, fl = gdn_sched_la(k, q, v, al, be)
    exp2 = [(dk, 0) if b == 0 and a == one else (dk, dk) if b == 0 else (2 * dk, dk) for a, b in zip(al, be)]
    prev = [False] + [bool(a != one or b != 0) for a, b in zip(al[:-1], be[:-1])]
    expl = [(dk, dk if p else 0) for p in prev]
    out = {"dk": dk, "T": T, "frac_alpha1": float((al == one).mean()), "frac_beta0": float((be == 0).mean()),
           "v2_y_bit_exact": bool(np.array_equal(yr, y2)), "v2_state_bit_exact": bool(np.array_equal(Sr, S2)),
           "v2_ledger_matches_formula": l2 == exp2,
           "LA_y_bit_exact": bool(np.array_equal(yr, yl)), "LA_state_bit_exact_after_flush": bool(np.array_equal(Sr, Sl)),
           "LA_ledger_matches_formula": ll == expl, "LA_flush": fl,
           "v2_rows_per_step": sum(r + w for r, w in l2) / T, "LA_rows_per_step": sum(r + w for r, w in ll) / T,
           "naive_4pass_rows_per_step": 4 * dk}
    return out


# ============================================================================ GDN 16-bit state + gate traces
GSTAT = {"on": False, "calls": 0, "layers": 4, "acc": {}}
_GDR_CHUNK = m4.gdr_chunk
Q16 = {"on": False}


def _record_gates(g, beta):
    li = GSTAT["calls"] % GSTAT["layers"]
    GSTAT["calls"] += 1
    unity = (g > math.log1p(-UNITY_EPS))
    zero = beta < UNITY_EPS
    dec, act = ~unity, ~zero
    a = GSTAT["acc"].setdefault(f"L{li}", {"N": 0, "cnt": [[0, 0], [0, 0]]})
    a["N"] += int(g.numel())
    for x in (0, 1):
        for y_ in (0, 1):
            a["cnt"][x][y_] += int(((dec == bool(x)) & (act == bool(y_))).sum())


def bexp16(S):
    mx = S.abs().amax((-1, -2), keepdim=True)
    e = torch.ceil(torch.log2(torch.clamp(mx, min=1e-300) / LIM))
    sc = torch.pow(2.0, e)
    return torch.where(mx > 0, torch.clamp(torch.round(S / sc), -LIM, LIM) * sc, S)


def gdr_patched(q, k, v, g, beta, C=32):
    if GSTAT["on"]:
        _record_gates(g.detach(), beta.detach())
    if not Q16["on"]:
        return _GDR_CHUNK(q, k, v, g, beta, C)
    q, k, v, g, beta = (t.double() for t in (q, k, v, g, beta))
    B, H, T, K = q.shape
    S = q.new_zeros(B, H, K, v.shape[-1])
    out = []
    for t in range(T):
        S = S * g[:, :, t].exp()[..., None, None]
        u = beta[:, :, t, None] * (v[:, :, t] - torch.einsum("bhk,bhkv->bhv", k[:, :, t], S))
        S = bexp16(S + torch.einsum("bhk,bhv->bhkv", k[:, :, t], u))
        out.append(torch.einsum("bhk,bhkv->bhv", q[:, :, t], S))
    return torch.stack(out, 2).float()


m4.gdr_chunk = gdr_patched  # only changes behaviour while GSTAT/Q16 flags are on (default: original chunk form)


# ============================================================================ evaluation
def acc_(p, y, mask):
    return round(float((p[mask] == y[mask]).mean()), 4)


@torch.no_grad()
def fpreds(m, x, bs=64):
    return np.concatenate([m(torch.from_numpy(x[s:s + bs])).argmax(-1).numpy() for s in range(0, len(x), bs)])


def sum_layers(st):
    tot = {"N": 0, "cnt": np.zeros((2, 2), dtype=np.int64), "usum": np.zeros((2, 2), dtype=np.int64)}
    for k, v in st.items():
        if k.startswith("L") and isinstance(v, dict) and "N" in v:
            tot["N"] += v["N"]
            tot["cnt"] += np.array(v["cnt"])
            if "usum" in v:
                tot["usum"] += np.array(v["usum"])
    return {"N": int(tot["N"]), "cnt": tot["cnt"].tolist(), "usum": tot["usum"].tolist()}


def evaluate(m, arm, P, cfg, eager_P=(64,)):
    fam, dk = parse(arm)
    x, y = MQAR(np.random.default_rng(EVAL_SEED + P), N_EVAL, P)
    mask = y != -100
    r = {}
    if fam in GDNF:
        GSTAT.update(on=True, calls=0, acc={})
        pf = fpreds(m, x)
        r["acc_float"] = acc_(pf, y, mask)
        r["gates_float"] = GSTAT["acc"]
        GSTAT.update(calls=0, acc={})
        Q16["on"] = True
        try:
            p16 = fpreds(m, x[:N_INT])
        finally:
            Q16["on"] = False
            GSTAT["on"] = False
        r["acc_fsub"] = acc_(pf[:N_INT], y[:N_INT], mask[:N_INT])
        r["acc_gdn16"] = acc_(p16, y[:N_INT], mask[:N_INT])
        r["gdn16_float_agree"] = acc_(p16, pf[:N_INT], mask[:N_INT])
        r["gates_gdn16"] = GSTAT["acc"]
        return r
    pf = fpreds(m, x)
    r["acc_float"] = acc_(pf, y, mask)
    if fam == "F":
        return r
    W = m8b.export(m)
    xi, yi, mi = x[:N_INT], y[:N_INT], mask[:N_INT]
    r["acc_fsub"] = acc_(pf[:N_INT], yi, mi)
    t0 = time.time()
    p32, st32, ops = int_preds(W, xi, "i32")
    r["t_i32"] = round(time.time() - t0, 1)
    pl, stl, _ = int_preds(W, xi, "lazy", cfg)
    r["t_lazy"] = round(time.time() - t0 - r["t_i32"], 1)
    r.update(acc_i32=acc_(p32, yi, mi), acc_lazy=acc_(pl, yi, mi), i32_float_agree=acc_(p32, pf[:N_INT], mi),
             lazy_i32_agree=acc_(pl, p32, mi), int_max_abs=ops.maxabs)
    r["st_i32"] = {k: v for k, v in st32.items()}
    r["st_lazy"] = {k: v for k, v in stl.items()}
    if fam == "C" and P in eager_P:
        t0 = time.time()
        ops2, st2 = m4.Ops8(), {}
        pe = np.concatenate([m8b.int_fwd(W, xi[s:s + 32], ops2, st2, "i16").argmax(-1) for s in range(0, N_INT, 32)])
        r["acc_e16"] = acc_(pe, yi, mi)
        r["e16_max_e"] = max(v for k, v in st2.items() if k.endswith("_maxE"))
        r["t_e16"] = round(time.time() - t0, 1)
    return r


def g2_for_model(m, cfg, P=64, nseq=1):
    W = m8b.export(m)
    x, _ = MQAR(np.random.default_rng(EVAL_SEED + P), nseq, P)
    out = {}
    for mode in ("i32", "lazy"):
        caps = []
        int_fwd2(W, x, m4.Ops8(), {}, mode, cfg, cap=caps)
        t0 = time.time()
        out[mode] = g2_audit(caps, mode, cfg)
        out[mode]["t"] = round(time.time() - t0, 1)
    return out


def cfg_from(a):
    return Cfg(a.bins, a.terms, a.headroom, a.e0)


def run_one(arm, seed, steps, lr, cfg, outdir, ckdir):
    os.makedirs(outdir, exist_ok=True)
    m4.mqar_batch = MQAR  # fair task (m4.train draws through this global)
    m = build(arm, seed)
    dt = m4.train(m, steps, "mqar", seed, lr=lr, log=100)
    fam, dk = parse(arm)
    d, H = SHAPE[dk]
    r = {"arm": arm, "family": FAMS[fam], "dk": dk, "d": d, "H": H, "K": 8, "seed": seed, "steps": steps, "lr": lr,
         "params": m4.nparams(m), "train_s": round(dt, 1), "torch": torch.__version__, "threads": torch.get_num_threads(),
         "cfg": cfg.d(), "state_bytes_layer": state_bytes(H, dk), "eval_seed": f"{EVAL_SEED}+P"}
    m.eval()
    if ckdir:
        os.makedirs(ckdir, exist_ok=True)
        torch.save(m.state_dict(), f"{ckdir}/{arm}_s{seed}.pt")
    t = time.time()
    r["eval"] = {}
    for P in EVAL_P:
        r["eval"][str(P)] = evaluate(m, arm, P, cfg)
        print(f"  eval P={P}: " + json.dumps({k: v for k, v in r["eval"][str(P)].items() if k.startswith(("acc", "t_"))}),
              flush=True)
    if fam in "SC":
        r["g2"] = g2_for_model(m, cfg)
    r["eval_s"] = round(time.time() - t, 1)
    json.dump(r, open(f"{outdir}/{arm}_s{seed}.json", "w"), indent=1)
    print("DONE", arm, seed, flush=True)


# ============================================================================ Part 1
def load_m6():
    m = build("S32", 0)
    m.load_state_dict(torch.load(M6_CKPT, map_location="cpu", weights_only=True))
    m.eval()
    return m


def synth_trace(rng, n, T, H, dk, K, p_decay, levels, p_beta0=0.5):
    def topk():
        idx = np.argsort(rng.random((n, T, H, dk)), -1)[..., :K]
        return idx, rng.choice([-1, 1], size=(n, T, H, K))
    ki, ks = topk()
    qi, qs = topk()
    v = rng.integers(-(2 << FRAC), 2 << FRAC, size=(n, T, H, dk))
    di = np.where(rng.random((n, T, H)) < p_decay, rng.choice(levels, size=(n, T, H)), NODECAY)
    bj = np.where(rng.random((n, T, H)) < p_beta0, 5, rng.integers(0, 5, size=(n, T, H)))
    return ki, ks, qi, qs, v, di, bj


def real_ref(ki, ks, qi, qs, v, di, bj, dk, K):
    """Exact real-arithmetic recurrence (alpha = 1 - delta_level, beta = 2^-j or 0) in float64, Q16 units."""
    n, T, H, _ = ki.shape
    S = np.zeros((n, H, dk, dk))
    y = np.empty((n, T, H, dk))
    al = 1.0 - m4.DDELTA[di]
    be = np.where(bj >= 5, 0.0, 2.0 ** -np.minimum(bj, 5).astype(np.float64))
    for t in range(T):
        S *= al[:, t][..., None, None]
        ix = np.broadcast_to(ki[:, t][..., None], (n, H, K, dk))
        sg = ks[:, t][..., None]
        rows = np.take_along_axis(S, ix, 2)
        u = be[:, t][..., None] * (v[:, t] - (sg * rows).sum(2) / K)
        np.put_along_axis(S, ix, rows + sg * u[:, :, None, :], 2)
        qx = np.broadcast_to(qi[:, t][..., None], (n, H, K, dk))
        y[:, t] = (qs[:, t][..., None] * np.take_along_axis(S, qx, 2)).sum(2) / K
    return y


def part1(a):
    od = f"{OUT}/part1"
    os.makedirs(od, exist_ok=True)
    cfg = cfg_from(a)
    tag = f"B{a.bins}_t{a.terms}_h{a.headroom}_e{a.e0}"
    if a.part1 == "base":  # float + i32 + e16 on the M6 checkpoint (fresh eval draws)
        m = load_m6()
        W = m8b.export(m)
        r = {}
        for P in EVAL_P:
            x, y = MQAR(np.random.default_rng(EVAL_SEED + P), N_INT, P)
            mk = y != -100
            pf = fpreds(m, x)
            p32, st, _ = int_preds(W, x, "i32")
            r[str(P)] = {"acc_float": acc_(pf, y, mk), "acc_i32": acc_(p32, y, mk), "gates": sum_layers(st)}
            print(P, r[str(P)], flush=True)
        json.dump(r, open(f"{od}/m6_base.json", "w"), indent=1)
    elif a.part1 == "grid":
        m = load_m6()
        W = m8b.export(m)
        r = {"cfg": cfg.d()}
        for P in EVAL_P:
            x, y = MQAR(np.random.default_rng(EVAL_SEED + P), N_INT, P)
            mk = y != -100
            pl, st, _ = int_preds(W, x, "lazy", cfg)
            L = [st[f"L{i}"] for i in range(4)]
            r[str(P)] = {"acc_lazy": acc_(pl, y, mk), "resc": sum(l["resc"] for l in L), "pre": sum(l["pre"] for l in L),
                         "N": sum(l["N"] for l in L), "maxM": max(l["maxM"] for l in L),
                         "emin": min(l["emin"] for l in L), "emax": max(l["emax"] for l in L)}
            print(tag, P, r[str(P)], flush=True)
        json.dump(r, open(f"{od}/grid_{tag}.json", "w"), indent=1)
    elif a.part1 == "g2":
        r = {"cfg": cfg.d(), "m6_DN4S_dk32": g2_for_model(load_m6(), cfg)}
        print(json.dumps(r), flush=True)
        json.dump(r, open(f"{od}/g2_m6_{tag}.json", "w"), indent=1)
    elif a.part1 == "synth":
        rng = np.random.default_rng(1)
        lv_all = list(range(NODECAY))
        lv_mild = [i for i, (dl, _, _) in enumerate(m4.DN_LV) if 0 < dl <= 1 / 16]
        rows = []
        for dk in (32, 64, 128):
            for pd in (0.0, 0.5, 1.0):
                for lvn, lvs in (("all16", lv_all), ("mild_le1/16", lv_mild)):
                    if pd == 0 and lvn != "all16":
                        continue
                    n, T, H, K = 16, 512, 2, 8
                    tr = synth_trace(rng, n, T, H, dk, K, pd, lvs)
                    yr = real_ref(*tr, dk, K)
                    st32, stl = {}, {}
                    y32 = mix_i32(*tr, dk, K, st32)
                    yl = mix_lazy(*tr, dk, K, cfg, stl)
                    sc = np.sqrt((yr ** 2).mean())
                    gs = gate_stats(tr[0], tr[2], tr[5], tr[6], K)
                    led = dn_ledger(gs, dk, K, stl["resc"], stl["pre"])
                    gl = gdn_ledger(gs, dk)
                    N = gs["N"]
                    row = {"dk": dk, "p_decay": pd, "levels": lvn, "head_steps": N,
                           "rel_rms_err_i32": float(np.sqrt(((y32 - yr) ** 2).mean()) / sc),
                           "rel_rms_err_lazy": float(np.sqrt(((yl - yr) ** 2).mean()) / sc),
                           "lazy_vs_i32_rel_rms": float(np.sqrt(((yl - y32) ** 2).mean()) / sc),
                           "rescale_per_headstep": (stl["resc"] + stl["pre"]) / N,
                           "steps_between_rescales": N / max(1, stl["resc"] + stl["pre"]),
                           "maxM": stl["maxM"], "emin": stl["emin"], "emax": stl["emax"], "s_hist": stl["s_hist"],
                           "rows": {k: sum(v) for k, v in {**led, **gl}.items()}}
                    rows.append(row)
                    print(json.dumps({k: v for k, v in row.items() if k != "s_hist"}), flush=True)
        json.dump({"cfg": cfg.d(), "rows": rows}, open(f"{od}/synth_{tag}.json", "w"), indent=1)


# ============================================================================ break-even (analytic, frozen formulas)
def break_even():
    out = []
    for dk in (32, 64, 128):
        for K in (4, 8, 16, 32, 64, 128):
            if K > dk:
                continue
            U = 2 * K - K * K / dk  # E|k u q| for independent uniformly placed rows
            for pa1 in (0.0, 0.5, 0.83):
                for pb in (0.33, 1.0):
                    for pr in (0.0, 0.01, 0.05, 0.10, 0.25):
                        lazy = pb * (U + K) + (1 - pb) * K + pr * (2 * dk - K)  # rescale step: K W subsumed
                        eager = (1 - pa1) * 2 * dk + pa1 * (pb * (U + K) + (1 - pb) * K)
                        v2 = pa1 * (1 - pb) * dk + (1 - pa1) * (1 - pb) * 2 * dk + pb * 3 * dk
                        la = dk + dk * (1 - pa1 * (1 - pb))
                        lal = dk + dk * pb
                        out.append({"dk": dk, "K": K, "K/dk": K / dk, "P(a=1)": pa1, "P(b>0)": pb, "P(rescale)": pr,
                                    "lazy": lazy, "eager": eager, "gdn_v2": v2, "gdn_v2_LA": la, "gdn_v2_LA_lazy": lal,
                                    "r_v2": v2 / lazy, "r_LA": la / lazy, "r_LAlazy": lal / lazy, "r_eager": eager / lazy,
                                    "pr_star_v2": (v2 - (lazy - pr * (2 * dk - K))) / (2 * dk - K),
                                    "pr_star_LAlazy": (lal - (lazy - pr * (2 * dk - K))) / (2 * dk - K)})
    return out


# ============================================================================ report
def mr(v, scale=100):
    v = [x for x in v if x is not None]
    if not v:
        return "—"
    a = np.asarray(v, dtype=float) * scale
    return f"{a.mean():.1f}" + (f" [{a.min():.1f}, {a.max():.1f}]" if len(a) > 1 else "") + f" n={len(a)}"


def report(rundir=f"{OUT}/runs"):
    od = os.path.dirname(os.path.abspath(rundir))
    R = [json.load(open(f)) for f in sorted(glob.glob(f"{rundir}/*.json"))]
    G = {}
    for r in R:
        G.setdefault(r["arm"], []).append(r)
    order = [a for a in sorted(G, key=lambda a: (parse(a)[1], "CSFHJGQ".index(a[0])))]
    L = []
    P_ = lambda *s: L.append(" ".join(str(x) for x in s))
    E = lambda a, P, k: [r["eval"][str(P)].get(k) for r in G[a]]
    P_("## A. Recall % (fresh eval draws seed 7777+P): mean [min, max] n=seeds\n")
    P_("| arm | family | d_k | seeds | params | mode | " + " | ".join(f"P={P}" for P in EVAL_P) + " |")
    P_("|" + "---|" * (6 + len(EVAL_P)))
    for a in order:
        rs0 = G[a]
        fam = a[0]
        modes = [("float (256)", "acc_float")]
        if fam in "SC":
            modes += [("float sub128", "acc_fsub"), ("int32", "acc_i32"), ("lazy-i16", "acc_lazy"), ("eager-i16 (P=64)", "acc_e16")]
        if fam in GDNF:
            modes += [("float sub128", "acc_fsub"), ("16-bit bexp state", "acc_gdn16")]
        for mn, k in modes:
            if k == "acc_e16" and fam != "C":
                continue
            P_(f"| {a} | {FAMS[fam]} | {rs0[0]['dk']} | {sorted(r['seed'] for r in rs0)} | {rs0[0]['params']:,} | {mn} | "
               + " | ".join(mr(E(a, P, k)) for P in EVAL_P) + " |")
    P_("\n## B. G1 lazy-i16 vs int32 (same 128 seqs): max over seeds |Δ| pp, rescale rate, max|M|, e range\n")
    P_("| arm | P | max |lazy-i32| pp | lazy/i32 argmax agree % | rescales / head-step | pre-rescales | max |M| (<=16384) | e range |")
    P_("|---|---|---|---|---|---|---|---|")
    g1 = {"max_abs_pp": 0.0, "worst": None, "max_M": 0}
    for a in order:
        if a[0] not in "SC":
            continue
        for P in EVAL_P:
            dd = [abs(x - y) * 100 for x, y in zip(E(a, P, "acc_lazy"), E(a, P, "acc_i32"))]
            sts = [r["eval"][str(P)]["st_lazy"] for r in G[a]]
            N = sum(s[f"L{i}"]["N"] for s in sts for i in range(4))
            rc = sum(s[f"L{i}"]["resc"] for s in sts for i in range(4))
            pr_ = sum(s[f"L{i}"]["pre"] for s in sts for i in range(4))
            mM = max(s[f"L{i}"]["maxM"] for s in sts for i in range(4))
            er = (min(s[f"L{i}"]["emin"] for s in sts for i in range(4)), max(s[f"L{i}"]["emax"] for s in sts for i in range(4)))
            P_(f"| {a} | {P} | {max(dd):.2f} | {mr(E(a, P, 'lazy_i32_agree'))} | {rc / N:.5f} | {pr_} | {mM} | {er} |")
            if a[0] == "C" and max(dd) > g1["max_abs_pp"]:
                g1.update(max_abs_pp=max(dd), worst=f"{a} P={P}")
            if a[0] == "C":
                g1["max_M"] = max(g1["max_M"], mM)
    P_("\n## C. G2 bit-exact dense replay vs sparse row-SRAM schedule (sequence 0, P=64, all layers/heads)\n")
    P_("| arm | seed | mode | head-steps | y mismatch | state mismatch | sparse vs vectorised fwd y mismatch | ledger≠formula steps | rescales | FNV-64 dense | FNV-64 sparse |")
    P_("|---|---|---|---|---|---|---|---|---|---|---|")
    g2 = {"head_steps": {"i32": 0, "lazy": 0}, "mismatch": 0}
    for a in order:
        for r in G[a]:
            for mode in ("i32", "lazy"):
                if "g2" in r:
                    g = r["g2"][mode]
                    mm = g["y_mismatch_dense_vs_sparse"] + g["state_mismatch_dense_vs_sparse"]
                    g2["head_steps"][mode] += g["head_steps"]
                    g2["mismatch"] += mm + g["y_mismatch_vs_vectorised"] + g["ledger_mismatch_steps"]
                    P_(f"| {a} | {r['seed']} | {mode} | {g['head_steps']} | {g['y_mismatch_dense_vs_sparse']} | "
                       f"{g['state_mismatch_dense_vs_sparse']} | {g['y_mismatch_vs_vectorised']} | {g['ledger_mismatch_steps']} | "
                       f"{g['rescales']} | {g['fnv64_dense']} | {g['fnv64_sparse']} |")
    # ---------------------------------------------------------------- ledgers
    P_("\n## D. Transaction ledger per head-step (rows; 16-bit rows = 2·d_v B, eager-i32 rows = 4·d_v B), P=64 and P=128\n")
    P_("Trace A = the DN4 model's own gate trace (lazy forward). Trace B = trained GDN gate traces (16-bit eval). "
       "Gate fractions: P(a=1) exact unity, P(b=0) exact zero.\n")
    P_("| arm | P | trace | P(a=1) | P(b=0) | mean U=|k∪q| (b>0) | design | R | W | rows | bytes/head-step | bytes/layer-token |")
    P_("|---|---|---|---|---|---|---|---|---|---|---|---|")
    LED = {}
    for a in order:
        fam, dk = parse(a)
        H = SHAPE[dk][1]
        for P in (64, 128):
            if fam in "SC":
                for r in G[a]:
                    st = r["eval"][str(P)]["st_lazy"]
                    c = sum_layers(st)
                    resc = sum(st[f"L{i}"]["resc"] for i in range(4))
                    pre = sum(st[f"L{i}"]["pre"] for i in range(4))
                    led = {**dn_ledger(c, dk, 8, resc, pre), **gdn_ledger(c, dk)}
                    LED.setdefault((a, P, "A"), []).append((c, led, resc + pre))
            if fam in GDNF:
                for r in G[a]:
                    gt = r["eval"][str(P)]["gates_gdn16"]
                    c = {"N": sum(v["N"] for v in gt.values()),
                         "cnt": np.sum([v["cnt"] for v in gt.values()], 0).tolist()}
                    LED.setdefault((a, P, "B"), []).append((c, gdn_ledger(c, dk), 0))
    for (a, P, trn), lst in LED.items():
        fam, dk = parse(a)
        H = SHAPE[dk][1]
        N = sum(c["N"] for c, _, _ in lst)
        cnt = np.sum([c["cnt"] for c, _, _ in lst], 0)
        pa1 = (cnt[0][0] + cnt[0][1]) / N
        pb0 = (cnt[0][0] + cnt[1][0]) / N
        uu = "—"
        if trn == "A":
            us = np.sum([c["usum"] for c, _, _ in lst], 0)
            uu = f"{(us[0][1] + us[1][1]) / max(1, cnt[0][1] + cnt[1][1]):.2f}"
        for des in lst[0][1]:
            Rv = np.mean([l[des][0] for _, l, _ in lst])
            Wv = np.mean([l[des][1] for _, l, _ in lst])
            rb = dk * (4 if des == "dn_eager" else 2)
            P_(f"| {a} | {P} | {trn} | {pa1:.3f} | {pb0:.3f} | {uu} | {des} | {Rv:.2f} | {Wv:.2f} | {Rv + Wv:.2f} | "
               f"{(Rv + Wv) * rb:,.0f} | {(Rv + Wv) * rb * H:,.0f} |")
    # ---------------------------------------------------------------- Pareto + gates
    P_("\n## E. Iso-recall Pareto frontier (P=64 / P=128 recall, state bytes/layer, bytes/head-step, bytes/layer-token)\n")
    P_("| family/design | d_k | H | recall P=64 | recall P=128 | state B/layer | R/hs | W/hs | B/head-step | B/layer-token | rescale/hs |")
    P_("|---|---|---|---|---|---|---|---|---|---|---|")
    PAR = {}

    def ledmean(a, P, trn, des):
        lst = LED.get((a, P, trn))
        if not lst:
            return None
        return (np.mean([l[des][0] for _, l, _ in lst]), np.mean([l[des][1] for _, l, _ in lst]),
                sum(rc for _, _, rc in lst) / sum(c["N"] for c, _, _ in lst))

    for dk in (32, 64, 128):
        H = SHAPE[dk][1]
        sb = state_bytes(H, dk)
        rows_ = []
        for a, key, des, trn, sbk, rb in (
                (f"C{dk}", "acc_lazy", "dn_lazy_buf", "A", "lazy_i16", 2),
                (f"C{dk}", "acc_lazy", "dn_lazy_nobuf", "A", "lazy_i16", 2),
                (f"C{dk}", "acc_i32", "dn_eager", "A", "i32", 4),
                (f"C{dk}", "acc_lazy", "dn_dense_replay", "A", "lazy_i16", 2),
                (f"S{dk}", "acc_lazy", "dn_lazy_buf", "A", "lazy_i16", 2),
                (f"G{dk}", "acc_gdn16", "gdn_v2", "B", "gdn16_bexp", 2),
                (f"G{dk}", "acc_gdn16", "gdn_v2_LA", "B", "gdn16_bexp", 2),
                (f"G{dk}", "acc_gdn16", "gdn_v2_LA_lazy", "B", "gdn16_bexp", 2),
                (f"Q{dk}", "acc_gdn16", "gdn_v2", "B", "gdn16_bexp", 2),
                (f"Q{dk}", "acc_gdn16", "gdn_v2_LA", "B", "gdn16_bexp", 2),
                (f"Q{dk}", "acc_gdn16", "gdn_v2_LA_lazy", "B", "gdn16_bexp", 2),
                (f"H{dk}", "acc_gdn16", "gdn_v2", "B", "gdn16_bexp", 2),
                (f"H{dk}", "acc_gdn16", "gdn_v2_LA", "B", "gdn16_bexp", 2),
                (f"H{dk}", "acc_gdn16", "gdn_v2_LA_lazy", "B", "gdn16_bexp", 2),
                (f"J{dk}", "acc_gdn16", "gdn_v2", "B", "gdn16_bexp", 2),
                (f"J{dk}", "acc_gdn16", "gdn_v2_LA", "B", "gdn16_bexp", 2),
                (f"J{dk}", "acc_gdn16", "gdn_v2_LA_lazy", "B", "gdn16_bexp", 2),
                (f"F{dk}", "acc_float", None, None, "gdn_fp32", 4)):
            if a not in G:
                continue
            r64, r128 = E(a, 64, key), E(a, 128, key)
            lm = ledmean(a, 64, trn, des) if des else None
            if lm:
                Rv, Wv, rr = lm
                PAR[(a, des)] = {"rec64": float(np.mean(r64)), "rec128": float(np.mean(r128)), "R": Rv, "W": Wv,
                                 "Bhs": (Rv + Wv) * dk * rb, "Blt": (Rv + Wv) * dk * rb * H, "resc": rr}
            P_(f"| {FAMS[a[0]]} / {des or 'float (no HW ledger)'} | {dk} | {H} | {mr(r64)} | {mr(r128)} | {sb[sbk]:,} | "
               + (f"{Rv:.2f} | {Wv:.2f} | {(Rv + Wv) * dk * rb:,.0f} | {(Rv + Wv) * dk * rb * H:,.0f} | {rr:.5f} |" if lm else "— | — | — | — | — |"))
    # Trace A GDN-v2 on the DN gate trace at the same d_k
    gates = {"G1": g1, "G2": g2}

    def best(fams, dk):  # hostile baseline: the best-recalling (16-bit, P=64) GDN variant at this d_k
        c = [f"{f}{dk}" for f in fams if f"{f}{dk}" in G]
        return max(c, key=lambda a: float(np.mean(E(a, 64, "acc_gdn16")))) if c else None

    sel = None
    for dk in (32, 64, 128):
        gc = best("HG", dk)
        if f"C{dk}" in G and gc:
            dn = float(np.mean(E(f"C{dk}", 64, "acc_lazy")))
            gd = float(np.mean(E(gc, 64, "acc_gdn16")))
            if dn >= gd - 0.015 or dn >= 0.95:
                sel = dk
                break
    g3 = {"selected_dk": sel, "baselines": {dk: (best("HG", dk), best("JQ", dk)) for dk in (32, 64, 128)}}
    if sel:
        dn = PAR[(f"C{sel}", "dn_lazy_buf")]
        dnu = PAR[(f"C{sel}", "dn_lazy_nobuf")]
        trA = ledmean(f"C{sel}", 64, "A", "gdn_v2")
        trA_la = ledmean(f"C{sel}", 64, "A", "gdn_v2_LA")
        trA_lal = ledmean(f"C{sel}", 64, "A", "gdn_v2_LA_lazy")
        bA = (trA[0] + trA[1]) * sel * 2
        g3.update(dn_lazy_Bhs=dn["Bhs"], dn_lazy_nobuf_Bhs=dnu["Bhs"], traceA_gdn_v2_Bhs=bA,
                  ratio_traceA=bA / dn["Bhs"], ratio_traceA_nobuf=bA / dnu["Bhs"],
                  ratio_traceA_LA=(trA_la[0] + trA_la[1]) * sel * 2 / dn["Bhs"],
                  ratio_traceA_LA_lazy=(trA_lal[0] + trA_lal[1]) * sel * 2 / dn["Bhs"])
        for a in (best("HG", sel), best("JQ", sel)):
            for des in ("gdn_v2", "gdn_v2_LA", "gdn_v2_LA_lazy"):
                k = (a, des)
                if k in PAR:
                    g3[f"ratio_traceB_{a}_{des}"] = PAR[k]["Bhs"] / dn["Bhs"]
                    g3[f"ratio_traceB_{a}_{des}_nobuf"] = PAR[k]["Bhs"] / dnu["Bhs"]
        frozen = [g3["ratio_traceA"]] + [g3[k] for k in g3 if k.startswith("ratio_traceB") and k.endswith("gdn_v2")]
        g3["min_frozen_ratio"] = min(frozen)
        g3["verdict_frozen"] = "PASS" if min(frozen) >= 2.0 else ("KILL" if min(frozen) < 1.5 else "BETWEEN (no pass, no kill)")
        if ("C128", "dn_lazy_buf") in PAR and best("HG", 128):
            d128 = PAR[("C128", "dn_lazy_buf")]["Bhs"]
            st_ = [ledmean("C128", 64, "A", "gdn_v2")] + [ledmean(a, 64, "B", "gdn_v2") for a in (best("HG", 128), best("JQ", 128)) if a]
            g3["stretch_dk128_min_ratio"] = min((x[0] + x[1]) * 128 * 2 for x in st_) / d128
            g3["stretch_verdict"] = "PASS" if g3["stretch_dk128_min_ratio"] >= 4.0 else "FAIL"
    gates["G3"] = g3
    P_("\n## F. Gates (machine summary)\n```json\n" + json.dumps(gates, indent=1, default=float) + "\n```")
    # ---------------------------------------------------------------- break-even
    be = break_even()
    P_("\n## G. Break-even (analytic, frozen formulas; rows/head-step, 16-bit rows). ratio = dense / lazy (<1: dense wins)\n")
    P_("| d_k | K | K/d_k | P(a=1) | P(b>0) | P(resc) | lazy | eager | gdn_v2 | LA | LA_lazy | v2/lazy | LA/lazy | LA_lazy/lazy | P(resc)* vs v2 | P(resc)* vs LA_lazy |")
    P_("|" + "---|" * 16)
    for b in be:
        if b["P(a=1)"] in (0.0, 0.83) and b["P(rescale)"] in (0.0, 0.05, 0.25) and b["K"] in (8, 16, 32, 64, 128):
            P_(f"| {b['dk']} | {b['K']} | {b['K/dk']:.3f} | {b['P(a=1)']} | {b['P(b>0)']} | {b['P(rescale)']} | {b['lazy']:.1f} | "
               f"{b['eager']:.1f} | {b['gdn_v2']:.1f} | {b['gdn_v2_LA']:.1f} | {b['gdn_v2_LA_lazy']:.1f} | {b['r_v2']:.2f} | "
               f"{b['r_LA']:.2f} | {b['r_LAlazy']:.2f} | {b['pr_star_v2']:.3f} | {b['pr_star_LAlazy']:.3f} |")
    json.dump({"gates": gates, "pareto": {f"{a}|{d}": v for (a, d), v in PAR.items()}, "break_even": be},
              open(f"{od}/summary.json", "w"), indent=1, default=float)
    open(f"{od}/report_tables.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


# ============================================================================ self test
def self_test():
    res = {}
    rng = np.random.default_rng(0)
    cfg = Cfg(16, 3, 1, 4)
    print(f"gain tables B=16 NT=3: max rel err g {cfg.gerr:.2e} g^-1 {cfg.gierr:.2e}")
    for B_ in (4, 8, 16):
        for nt in (2, 3):
            c = Cfg(B_, nt)
            res[f"csd_B{B_}_t{nt}"] = (c.gerr, c.gierr)
    # 1. int_fwd2 'i32' == m8b.int_fwd 'i32' bit-exact on random-init conv4 and shift DN4 (strong beta)
    for arm in ("C32", "S64", "C128"):
        m = build(arm, 1)
        for b in m.blocks:
            b.wb.bias.data.fill_(3.0)
        W = m8b.export(m)
        x = MQAR(np.random.default_rng(3), 3, 32)[0]
        ref = m8b.int_fwd(W, x, m4.Ops8(), {}, "i32")
        mine = int_fwd2(W, x, m4.Ops8(), {}, "i32")
        assert np.array_equal(ref, mine), arm
        print(f"ok  {arm}: int_fwd2 i32 == m8b.int_fwd i32 bit-exact")
    # 2. lazy mixer with no decay, e0=0 and an unbounded mantissa == eager i32 mixer bit-exact (gain f=0 is exact 1)
    for dk in (32, 128):
        tr = synth_trace(rng, 4, 200, 2, dk, 8, 0.0, [0])
        assert np.array_equal(mix_lazy(*tr, dk, 8, Cfg(16, 3, 1, 0), {}, lim=1 << 60), mix_i32(*tr, dk, 8, {}))
    print("ok  lazy mixer (no decay, e0=0, unbounded M) == eager i32 mixer bit-exact")
    # 3. G2 on random-init models with real decay mix: dense == sparse (i32 + lazy), ledger == formula
    for arm in ("C32", "S128"):
        m = build(arm, 2)
        for b in m.blocks:
            b.wb.bias.data.fill_(2.0)
            b.wa.bias.data.uniform_(-2, 6)
        g2 = g2_for_model(m, cfg, P=16)
        for mode in ("i32", "lazy"):
            g = g2[mode]
            assert g["y_mismatch_dense_vs_sparse"] == 0 and g["state_mismatch_dense_vs_sparse"] == 0, (arm, mode, g)
            assert g["y_mismatch_vs_vectorised"] == 0 and g["ledger_mismatch_steps"] == 0, (arm, mode, g)
            assert g["fnv64_dense"] == g["fnv64_sparse"]
        res[f"g2_selftest_{arm}"] = g2
        print(f"ok  G2 self-test {arm}: i32 {g2['i32']['head_steps']} steps, lazy {g2['lazy']['head_steps']} steps "
              f"({g2['lazy']['rescales']} rescales): 0 mismatches, ledger == formula, FNV equal")
    # 4. lazy accuracy sanity on a synthetic high-decay trace vs exact real recurrence
    tr = synth_trace(rng, 4, 256, 2, 32, 8, 1.0, list(range(NODECAY)))
    yr = real_ref(*tr, 32, 8)
    st = {}
    yl = mix_lazy(*tr, 32, 8, cfg, st)
    y3 = mix_i32(*tr, 32, 8, {})
    sc = np.sqrt((yr ** 2).mean())
    e_l, e_3 = np.sqrt(((yl - yr) ** 2).mean()) / sc, np.sqrt(((y3 - yr) ** 2).mean()) / sc
    print(f"ok  synthetic 100%-decay trace: rel RMS err lazy {e_l:.4f}, i32 {e_3:.4f}, rescales/step "
          f"{(st['resc'] + st['pre']) / (4 * 256 * 2):.3f}, max|M| {st['maxM']}")
    assert e_l < 0.1
    # 5. GDN schedules: frozen v2 and lookahead bit-exact vs dense fixed-point reference, ledgers match formulas
    for dk in (32, 64):
        g = gdn_sched_verify(dk=dk, T=300, seed=dk)
        assert g["v2_y_bit_exact"] and g["v2_state_bit_exact"] and g["v2_ledger_matches_formula"], g
        assert g["LA_y_bit_exact"] and g["LA_state_bit_exact_after_flush"] and g["LA_ledger_matches_formula"], g
        res[f"gdn_sched_dk{dk}"] = g
        print(f"ok  GDN schedules d_k={dk}: v2 & LA bit-exact (y, state); rows/step v2 {g['v2_rows_per_step']:.1f}, "
              f"LA {g['LA_rows_per_step']:.1f}, naive 4-pass {g['naive_4pass_rows_per_step']}")
    # 6. every arm builds + forwards; QGDN emits exact unity/zero gates when pushed there; GDN 16-bit ~ float
    X = torch.from_numpy(MQAR(np.random.default_rng(0), 2, 16)[0])
    for arm in ARMS:
        m = build(arm, 0)
        with torch.no_grad():
            assert m(X).shape == (2, X.shape[1], m4.MQ_V)
    m = build("Q32", 0)
    for b in m.blocks:
        b.mixer.a.bias.data.fill_(40.0)
        b.mixer.b.bias.data.fill_(-40.0)
    GSTAT.update(on=True, calls=0, acc={})
    with torch.no_grad():
        m(X)
    GSTAT["on"] = False
    c = GSTAT["acc"]["L0"]["cnt"]
    assert c[0][0] == GSTAT["acc"]["L0"]["N"], c
    m = build("G32", 0)
    with torch.no_grad():
        a = m(X)
        Q16["on"] = True
        b = m(X)
        Q16["on"] = False
    dlt = (a - b).abs().max().item()
    assert dlt < 1.0, dlt  # random-init head RMSNorm amplifies 2^-15 mantissa rounding; trained audit decides
    print(f"ok  all {len(ARMS)} arms build; QGDN exact unity/zero gates detected; GDN 16-bit vs float max |Δlogit| {dlt:.2e}")
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(f"{OUT}/selftest.json", "w"), indent=1, default=float)
    print("SELF-TEST PASS")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--part1", default=None, choices=("base", "grid", "synth", "g2"))
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--arm", default="C32")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--bins", type=int, default=16)
    ap.add_argument("--terms", type=int, default=3)
    ap.add_argument("--headroom", type=int, default=1)
    ap.add_argument("--e0", type=int, default=4)
    ap.add_argument("--outdir", default=f"{OUT}/runs")
    ap.add_argument("--ckdir", default=os.path.expanduser("~/m10a_ckpt"))
    a = ap.parse_args()
    if a.self_test:
        self_test()
    if a.part1:
        part1(a)
    if a.time:
        m4.mqar_batch = MQAR
        m = build(a.arm, 0)
        m4.MQ_FIX = 32
        dt = m4.train(m, 1500, "mqar", 0, max_steps=5, log=10 ** 9)
        m4.MQ_FIX = None
        out = {"arm": a.arm, "params": m4.nparams(m), "s_per_step_P32": round(dt / 5, 3), "threads": torch.get_num_threads()}
        m.eval()
        global N_INT
        N_INT = 32  # pilot: cost of one 32-seq integer batch
        t = time.time()
        evaluate(m, a.arm, 64, cfg_from(a), eager_P=())
        out["eval_P64_s"] = round(time.time() - t, 1)
        print(json.dumps(out), flush=True)
    if a.run:
        run_one(a.arm, a.seed, a.steps, a.lr, cfg_from(a), a.outdir, a.ckdir)
    if a.report:
        report(a.outdir)


if __name__ == "__main__":
    sys.exit(main())
