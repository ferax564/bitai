#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""M10b-pre: pre-route qualification of the two frozen state tiles (no place-and-route).

Everything model-side is imported READ-ONLY: M10a (tools/bench_m10a_lazy_decay_pareto.py: arms C128 / H128, MQAR
protocol, i32 mixer, CSD gain tables), M8A (FineWeb-Edu data, DN4 LM, trainer, long-doc eval), M9 (A4 BitNet-GDN LM,
integer LM body), M4/M8B helpers. Importing M10a applies its two process-level patches (zero-safe top-K STE for DN4,
inactive gdr hook); this file adds one more inactive gdr hook (GDN fixed-point recurrence, on only while evaluating).

Part 1  DN4 lazy-i16 v2 ("B16"): B=16 bins, 3-term CSD gains, headroom 6, e0=4, signed 32-bit SATURATING Q.16 lambda,
        state-dead flag (exact, read-lossless), per-row valid bits (lazy zero), extrema overflow test (0 retained rows).
        Three implementations of the SAME arithmetic: vectorised (mix_b16), dn_dense_b16 (all rows every step),
        dn_unbuf_b16 (beat-level 4-bank SRAM simulator, int16 storage, per-bank counters).
Part 2  GDN 16-bit fixed-point / block-exponent recurrence: q,k Q1.14, v Q8.7, alpha/beta Q0.15 with exact unity /
        zero, int16 mantissa |M| <= 2^14 + per-head exponent, bound-chosen shift fused into the write pass.
        Three implementations: vectorised float64-exact (gdn_vec), gdn_dense_ref (numpy int64 two-pass),
        gdn_la_i16 (beat-level single-pass lookahead + drain).
Part 3  C128 / H128 x seeds {0,1,2}, M10a protocol, fresh eval draw seed 9001+P, 128 seqs at P in {64,128}.
Part 4  FineWeb-Edu: M8A DN4 + M9 A4 trained fresh; lazy-B16 LM portability; paired full-vs-256-history suffix NLL.

  --self-test                      directed edge cases + equivalences (Gate P1 evidence)
  --mq-train --arm C128 --seed S   train (checkpoint -> --ckdir, never results/)
  --mq-eval  --arm C128 --seed S   deployed eval + executable ledgers (+ RTL vectors for seed 0)
  --lm-pilot / --lm-train / --lm-eval --arm DN4|A4_bitnet_gdn
  --augment-rtl                    add physical-state/pending hashes to H128 NPZs + export directed edge NPZs + replay
  --report                         summary.json + report_tables.md (strict completeness + live RTL replay)
  --manifest / --verify-manifest   generate/verify manifest.json AFTER all log writers have exited
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_m4_int8_shift_deltanet as _m4  # noqa: E402  (read-only import)

M4_TERN_TOPK = _m4.tern_topk  # original M4/M8A STE, restored for the FineWeb-Edu DN4 (exact M8A protocol)
import bench_m10a_lazy_decay_pareto as m10a  # noqa: E402  (read-only import; applies M10a's documented patches)
import bench_m8a_token_survival as m8a  # noqa: E402  (read-only import)
import bench_m9_lm_ablation as m9  # noqa: E402  (read-only import; registers A4 into m8a.ARMS)

m4, m8b, m5b, r5 = m10a.m4, m10a.m8b, m8a.m5b, m8a.r5

OUT = "results/m10b_preroute"
CKDIR = os.path.expanduser("~/m10b_ckpt")
DATA = os.path.expanduser("~/m10b_data")
EVAL_SEED = 9001
EVAL_P = (64, 128)
N_EVAL, N_INT, N_RTL = 256, 128, 4
LM_LR = {"DN4": 3e-3, "A4_bitnet_gdn": 4e-3}  # == M8A DN4 pick, == M9 A4 pick


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jdump(o, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(o, open(p, "w"), indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))


# ============================================================================ training (exact M10a / M8A protocols)
def mq_train(arm, seed, steps=1500, lr=2e-3):
    m4.mqar_batch = m10a.MQAR  # fair task (m4.train draws through this global) == m10a.run_one
    m = m10a.build(arm, seed)
    dt = m4.train(m, steps, "mqar", seed, lr=lr, log=100)
    os.makedirs(CKDIR, exist_ok=True)
    ck = f"{CKDIR}/{arm}_s{seed}.pt"
    torch.save(m.state_dict(), ck)
    jdump({"arm": arm, "seed": seed, "steps": steps, "lr": lr, "train_s": round(dt, 1), "params": m4.nparams(m),
           "torch": torch.__version__, "threads": torch.get_num_threads(), "ckpt_sha256": sha256_file(ck)},
          f"{OUT}/mq/train_{arm}_s{seed}.json")
    print("TRAINED", arm, seed, round(dt, 1), flush=True)


def lm_build(arm, seed=0):
    m4.tern_topk = M4_TERN_TOPK  # LM processes never build MQAR arms: undo M10a's STE swap (M8A trained with this one)
    return m8a.build(arm, seed)  # "DN4" == M8A DN4; "A4_bitnet_gdn" registered by the m9 import


def lm_pilot(arm, data):
    dat = m8a.load(data)
    m = lm_build(arm)
    m8a.train(m, dat, 1000, 1e-3, 0, max_steps=1, log=10 ** 9)
    dt, _, _ = m8a.train(m, dat, 1000, 1e-3, 0, max_steps=8, log=10 ** 9)
    r = {"arm": arm, "s_per_step": round(dt / 8, 3), "threads": torch.get_num_threads()}
    jdump(r, f"{OUT}/lm/pilot_{arm}.json")
    print(json.dumps(r), flush=True)


def lm_train(arm, data, steps):
    dat = m8a.load(data)
    m = lm_build(arm)
    lr = LM_LR[arm]
    dt, curve, traj = m8a.train(m, dat, steps, lr, 0, ckpt=True)
    os.makedirs(CKDIR, exist_ok=True)
    ck = f"{CKDIR}/lm_{arm}.pt"
    torch.save(m.state_dict(), ck)
    jdump({"arm": arm, "seed": 0, "steps": steps, "lr": lr, "train_tokens": steps * m8a.B * m8a.T_TRAIN,
           "params": m8a.nparams(m), "train_s": round(dt, 1), "s_per_step": round(dt / steps, 3), "curve": curve,
           "trajectory": traj, "torch": torch.__version__, "threads": torch.get_num_threads(),
           "ckpt_sha256": sha256_file(ck)}, f"{OUT}/lm/train_{arm}.json")
    print("TRAINED", arm, round(dt, 1), flush=True)


# ============================================================================ shared integer helpers
rs = m10a.rs  # round-half-up arithmetic shift (r5.IntOps.rshift). numpy is undefined for shifts >= 64 -> rsg guards
LIM, LF, PP = m10a.LIM, m10a.LF, m10a.PP
NODECAY, LOG2A = m10a.NODECAY, m10a.LOG2A
I32_MIN, I32_MAX = -(1 << 31), (1 << 31) - 1
CFG = m10a.Cfg(16, 3, 6, 4)  # B=16 bins, 3-term CSD, headroom 6, e0=4
CANON = np.int64(CFG.e0) << LF  # canonical lambda of an empty / dead state
DEAD_NE = 17  # -e >= 17 => dead for any B_h <= 2^14 (implied by the exact rule below)
LANES, NBANKS = 8, 4  # 8 x 16-bit value lanes = 128-bit beat = 4 x 32-bit single-port banks
BEAT_BYTES = LANES * 2


def rsg(x, k):
    k = np.asarray(k, dtype=np.int64)
    assert k.size == 0 or (k.min() >= 0 and k.max() <= 62), "shift outside [0, 62]"
    return rs(x, k)


def shi(x, n):
    """x * 2^n for integer n of either sign (round-half-up on right shifts), guarded."""
    n = int(n)
    if n >= 0:
        assert n <= 40
        return np.left_shift(x, n)
    return rsg(x, -n)


def scale(x, f, sh, inv=False):
    k = np.asarray(sh, dtype=np.int64) - PP
    assert k.min() >= -62 and k.max() <= 40, ("CSD scale shift out of range", int(k.min()), int(k.max()))
    return CFG.scale(x, f, sh, inv)


def sat32(x):
    return np.clip(x, I32_MIN, I32_MAX), int(((x < I32_MIN) | (x > I32_MAX)).sum())


def dead_rule(e, Bh):
    """Exact, read-lossless death: every read of a head with B_h * 4 <= 2^-e rounds to exactly 0
    (|y| <= K*B_h*g*2^(e-m) < 2*B_h*2^e <= 1/2, g < 2). -e >= 17 is always dead because B_h <= 2^14."""
    ne = -np.asarray(e, dtype=np.int64)
    Bh = np.asarray(Bh, dtype=np.int64)
    return (Bh > 0) & ((ne >= DEAD_NE) | ((ne >= 0) & ((Bh << 2) <= np.left_shift(np.int64(1), np.clip(ne, 0, DEAD_NE)))))


def h8(*arrs):
    """RTL hash: int64 little-endian bytes of each array, concatenated, SHA-256, first 8 bytes as big-endian uint64."""
    h = hashlib.sha256()
    for a in arrs:
        h.update(np.ascontiguousarray(a, dtype="<i8").tobytes())
    return int.from_bytes(h.digest()[:8], "big")


def bits_of(v):
    v = int(v)
    return v.bit_length() + 1  # signed two's-complement width


def mm(d, k, v):
    d[k] = max(d.get(k, 0), int(v))


def mn(d, k, v):
    d[k] = min(d.get(k, 10 ** 18), int(v))


# ============================================================================ Part 1: DN4 lazy-i16 "B16" (vectorised)
def mix_b16(ki, ks, qi, qs, v, di, bj, dk, K, lim=LIM):
    """Vectorised over (n, H). Same arithmetic as dn_dense_b16 / dn_unbuf_b16 (asserted bit-exact in G2)."""
    n, T, H, _ = ki.shape
    m = int(round(math.log2(K)))
    M = np.zeros((n, H, dk, dk), dtype=np.int64)
    lam = np.full((n, H), CANON, dtype=np.int64)
    Bh = np.zeros((n, H), dtype=np.int64)
    y = np.empty((n, T, H, dk), dtype=np.int64)
    L2A = LOG2A[di]
    act = bj < 5
    c = {"N": n * T * H, "nact": int(act.sum()), "resc": 0, "deaths": 0, "dead_drop_nz": 0, "uflow_nz": 0, "sat": 0,
         "maxM": 0, "s_hist": {}}
    for t in range(T):
        alive = Bh > 0
        l2, ns = sat32(np.where(alive, lam + L2A[:, t], CANON))
        c["sat"] += ns
        lam = l2
        e, f = CFG.ef(lam)
        dead = dead_rule(e, Bh)
        if dead.any():
            a, b = np.nonzero(dead)
            c["deaths"] += len(a)
            c["dead_drop_nz"] += int((M[a, b] != 0).sum())
            M[a, b] = 0
            Bh[a, b] = 0
            lam = np.where(dead, CANON, lam)
            e, f = CFG.ef(lam)
        at = act[:, t]
        ix = np.broadcast_to(ki[:, t][..., None], (n, H, K, dk))
        sgn = ks[:, t][..., None]
        rows = np.take_along_axis(M, ix, 2)
        acc = np.where(sgn > 0, rows, -rows).sum(2)
        err = v[:, t] - scale(acc, f, e - m)
        dl = np.where(at[..., None], rsg(err, np.where(at, bj[:, t], 0)[..., None]), 0)
        dlp = scale(dl, f, -e, inv=True)
        mm(c, "max_abs_dlp", np.abs(dlp).max())
        new = rows + np.where(sgn > 0, dlp[:, :, None, :], -dlp[:, :, None, :])
        mx = np.abs(new).max((2, 3))
        np.put_along_axis(M, ix, new, 2)
        ov = at & (mx > lim)
        if ov.any():
            s = np.where(ov, m10a.nbits_over(mx, lim) + CFG.h, 0)
            a, b = np.nonzero(ov)
            Mo = M[a, b]
            Mn = rsg(Mo, s[a, b][:, None, None])
            wr = np.zeros(Mo.shape[:2], dtype=bool)
            np.put_along_axis(wr, ki[a, t, b], True, 1)
            c["uflow_nz"] += int(((Mo != 0) & (Mn == 0) & ~wr[..., None]).sum())
            M[a, b] = Mn
            l2, ns = sat32(lam + (s << LF))
            c["sat"] += ns
            lam = l2
            e, f = CFG.ef(lam)
            Bh[a, b] = np.abs(Mn).max((1, 2))
            c["resc"] += len(a)
            for sv in s[a, b].tolist():
                c["s_hist"][str(sv)] = c["s_hist"].get(str(sv), 0) + 1
        Bh = np.where(at & ~ov, np.maximum(Bh, mx), Bh)
        c["maxM"] = max(c["maxM"], int(Bh.max()))
        qx = np.broadcast_to(qi[:, t][..., None], (n, H, K, dk))
        qrow = np.take_along_axis(M, qx, 2)
        y[:, t] = scale(np.where(qs[:, t][..., None] > 0, qrow, -qrow).sum(2), f, e - m)
        mn(c, "emin", e.min())
        mm(c, "emax", e.max())
        mn(c, "lam_min", lam.min())
        mm(c, "lam_max", lam.max())
    assert c["maxM"] <= lim, c["maxM"]
    return y, c


def merge_stats(dst, c):
    for k, v in c.items():
        if k == "s_hist":
            h = dst.setdefault(k, {})
            for a, b in v.items():
                h[a] = h.get(a, 0) + b
        elif k in ("emin", "lam_min"):
            mn(dst, k, v)
        elif k in ("emax", "lam_max", "maxM", "max_abs_dlp", "maxS"):
            mm(dst, k, v)
        else:
            dst[k] = dst.get(k, 0) + v


# ---------------------------------------------------------------- integer forwards with the mixer swapped
def int_fwd3(W, X, ops, st, mode, cap=None, ncap=0):
    """== m10a.int_fwd2 (MQAR ALM body), mixer 'i32' (m10a.mix_i32) or 'b16' (mix_b16); optional capture."""
    d = W["d"]
    two = np.int64(2 << m4.FRAC)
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
        if mode == "i32":
            y = m10a.mix_i32(ki, ks, qi, qs, v, di, bj, dk, K, sl)
        else:
            y, c = mix_b16(ki, ks, qi, qs, v, di, bj, dk, K)
            merge_stats(sl, c)
        if cap is not None and ncap:
            cap.append(dict(ki=ki[:ncap], ks=ks[:ncap], qi=qi[:ncap], qs=qs[:ncap], v=v[:ncap], di=di[:ncap],
                            bj=bj[:ncap], y=y[:ncap], dk=dk, K=K))
        o = gate(g, y.reshape(n, T, d))
        h = ops.chk(h + L(Q(o), Bk["wo"]))
        z = np.maximum(L(Q(ops.norm(h, Bk["n2"], True, d)), Bk["w1"]), 0)
        h = ops.chk(h + L(Q(z), Bk["w2"]))
    return L(Q(ops.norm(h, W["nf"], True, d)), W["head"])


def int_body_lm(W, X, ops, st, mode, cap=None, ncap=0):
    """== m9.int_body (M8A DN4 LM body: shift, ReLU^2 LUT MLP) with the state mixer swapped ('i32' | 'b16')."""
    d = W["d"]
    two = np.int64(2 << m4.FRAC)
    Q = m4.q8i

    def L(xs, Lw):
        x, sh = xs
        y = ops.csd(ops.tern(x, Lw["P"], Lw["N"]), Lw["sc"][0] + sh, Lw["sc"][1], Lw["sc"][2] + sh)
        return y if Lw["b"] is None else y + Lw["b"]

    def gate(g, y):
        j = sum((g <= t).astype(np.int64) for t in m4.GTHR)
        return np.where(j <= 3, ops.rshift(y, np.minimum(j, 3)), 0)

    h = ops.chk(W["emb"][X])
    n, T, _ = h.shape
    for li, Bk in enumerate(W["blocks"]):
        hn = ops.norm(h, Bk["n1"], True, d)
        xs = Q(m4.tshift_i(hn) if Bk.get("conv") is None else hn)
        Hh, K, dk = Bk["H"], Bk["K"], Bk["dk"]
        qr, kr, vr = L(xs, Bk["wq"]), L(xs, Bk["wk"]), L(xs, Bk["wv"])
        if Bk.get("conv") is not None:
            qr, kr, vr = np.split(ops.chk(m8b.conv_i(np.concatenate([qr, kr, vr], -1), Bk["conv"])), 3, -1)
        qr, kr = qr.reshape(n, T, Hh, dk), kr.reshape(n, T, Hh, dk)
        v = np.clip(vr, -two, two).reshape(n, T, Hh, dk)
        fa, fb, g = L(xs, Bk["wa"]), L(xs, Bk["wb"]), L(xs, Bk["wg"])
        ki, ks = m4.topk_i(kr, K)
        qi, qs = m4.topk_i(qr, K)
        di = sum((fa >= t).astype(np.int64) for t in m4.DTHR)
        bj = sum((fb <= t).astype(np.int64) for t in m4.BTHR)
        sl = st.setdefault(f"L{li}", {})
        if mode == "i32":
            y = m10a.mix_i32(ki, ks, qi, qs, v, di, bj, dk, K, sl)
        else:
            y, c = mix_b16(ki, ks, qi, qs, v, di, bj, dk, K)
            merge_stats(sl, c)
        if cap is not None and ncap:
            cap.append(dict(ki=ki[:ncap], ks=ks[:ncap], qi=qi[:ncap], qs=qs[:ncap], v=v[:ncap], di=di[:ncap],
                            bj=bj[:ncap], y=y[:ncap], dk=dk, K=K))
        o = gate(g, y.reshape(n, T, d))
        h = ops.chk(h + L(Q(o), Bk["wo"]))
        z = np.maximum(L(Q(ops.norm(h, Bk["n2"], True, d)), Bk["w1"]), 0)
        zq, shz = Q(z)
        q2, s2 = Q(m4.SQ_LUT[zq])
        h = ops.chk(h + L((q2, s2 + 2 * shz - m4.FRAC), Bk["w2"]))
    return Q(ops.norm(h, W["nf"], True, d))


# ---------------------------------------------------------------- dense replay (touches every row, every step)
def dn_dense_b16(tr, dk, K, track=False):
    """Full-matrix replay of the B16 arithmetic. Returns ys, per-step digests, per-step analytic-unbuf rows, stats.
    The overflow candidate max is taken DIRECTLY over the written rows of the full matrix (no extrema)."""
    m = int(round(math.log2(K)))
    S = np.zeros((dk, dk), dtype=np.int64)
    lam, Bh = CANON, 0
    valid = np.zeros(dk, dtype=bool)
    lastw = np.full(dk, -1)
    ys, dig, led = [], [], []
    st = {"deaths": 0, "resc": 0, "drop_nz": 0, "drop_ages": [], "uflow_nz": 0, "uflow_ages": [], "ties_pos": 0,
          "ties_neg": 0, "sat": 0}
    T = len(tr["di"])
    for t in range(T):
        kl, ksg = [int(i) for i in tr["ki"][t]], [int(s) for s in tr["ks"][t]]
        assert len(set(kl)) == K, "top-K key indices must be distinct"
        qd = np.zeros(dk, dtype=np.int64)
        qd[tr["qi"][t]] = tr["qs"][t]
        act = bool(tr["bj"][t] < 5)
        if Bh == 0:
            lam = CANON
            valid[:] = False
        else:
            l2, ns = sat32(np.int64(lam + LOG2A[tr["di"][t]]))
            lam, st["sat"] = int(l2), st["sat"] + ns
        e, f = CFG.ef(np.int64(lam))
        dead = bool(dead_rule(e, Bh))
        if dead:
            if track:  # the read the dead state would have produced is exactly 0 (asserted)
                assert not scale((qd[:, None] * S).sum(0), f, e - m).any()
                nzr = np.nonzero((S != 0).any(1))[0]
                st["drop_nz"] += int((S != 0).sum())
                st["drop_ages"] += [int(t - lastw[i]) for i in nzr]
            st["deaths"] += 1
            S[:] = 0
            Bh, lam = 0, int(CANON)
            valid[:] = False
            e, f = CFG.ef(np.int64(lam))
        Vb = valid.copy()
        ovf = False
        if act:
            kd = np.zeros(dk, dtype=np.int64)
            kd[kl] = ksg
            acc = (kd[:, None] * S).sum(0)
            err = tr["v"][t] - scale(acc, f, e - m)
            dlp = scale(rsg(err, int(tr["bj"][t])), f, -e, inv=True)
            Sn = S + kd[:, None] * dlp[None, :]
            cand = int(np.abs(Sn[kl]).max())
            if cand > LIM:
                s = int(m10a.nbits_over(np.int64(cand))) + CFG.h
                if track:
                    low = Sn & ((1 << s) - 1)
                    tie = low == (1 << (s - 1))
                    st["ties_pos"] += int((tie & (Sn > 0)).sum())
                    st["ties_neg"] += int((tie & (Sn < 0)).sum())
                S2 = rsg(Sn, s)
                if track:
                    um = (Sn != 0) & (S2 == 0)
                    um[kl] = False
                    st["uflow_nz"] += int(um.sum())
                    st["uflow_ages"] += [int(t - lastw[i]) for i in np.nonzero(um.any(1))[0]]
                l2, ns = sat32(np.int64(lam + (s << LF)))
                lam, st["sat"] = int(l2), st["sat"] + ns
                e, f = CFG.ef(np.int64(lam))
                Bh = int(np.abs(S2).max())
                S = S2
                ovf = True
                st["resc"] += 1
            else:
                Bh = max(Bh, cand)
                S = Sn
            valid[kl] = True
            lastw[kl] = t
        assert np.abs(S).max() <= Bh <= LIM
        y = scale((qd[:, None] * S).sum(0), f, e - m)
        ys.append(y)
        dig.append(h8(S, [lam, Bh]))
        kset, qset, vset = set(kl), set(int(i) for i in tr["qi"][t]), set(np.nonzero(Vb)[0].tolist())
        if not act:
            R, Wr = len(qset & vset), 0
        elif not ovf:
            R, Wr = 2 * len(kset & vset) + len((qset - kset) & vset), K
        else:
            R, Wr = len(kset & vset) + len(vset), len(vset | kset)
        led.append((R, Wr, int(act), int(ovf), int(dead)))
    return np.array(ys), dig, led, st


# ---------------------------------------------------------------- executable unbuffered extrema tile (beat-level)
class Banks:
    """Physical state memory: rows x (dv/8 beats); each beat = 8 x int16 lanes = 4 x 32-bit single-port banks.
    Storage is a real int16 array: any write outside [-32768, 32767] raises (no silent wrap)."""

    def __init__(self, rows, dv):
        assert dv % LANES == 0
        self.bpr = dv // LANES
        self.mem = np.zeros((rows * self.bpr, NBANKS, LANES // NBANKS), dtype=np.int16)
        self.rb = self.wb = 0
        self.ren = np.zeros(NBANKS, dtype=np.int64)
        self.wen = np.zeros(NBANKS, dtype=np.int64)

    def rd(self, i):
        self.rb += self.bpr
        self.ren += self.bpr  # every beat enables all 4 banks
        return self.mem[i * self.bpr:(i + 1) * self.bpr].reshape(-1).astype(np.int64)

    def wr(self, i, row):
        assert row.min() >= -32768 and row.max() <= 32767, "int16 store overflow"
        self.wb += self.bpr
        self.wen += self.bpr
        self.mem[i * self.bpr:(i + 1) * self.bpr] = row.astype(np.int16).reshape(self.bpr, NBANKS, -1)

    def peek(self):  # testbench back-door (not counted)
        return self.mem.reshape(-1, self.bpr * LANES).astype(np.int64)


def dn_unbuf_b16(tr, dk, K, init_mem=None):
    """dn_unbuf_b16: pass 1 reads the K rows once, accumulating v_old AND per-column min/max of sign_i*row_i
    (2 x d_v x 16-bit registers). |old_i + sign_i d| = |sign_i old_i + d| is convex in sign_i old_i, so
    max_col max(|cmin + d|, |cmax + d|) is the EXACT candidate max of all K written rows before any write.
    No overflow: pass 2 re-reads + commits the K rows, reads q\\k rows. Overflow: ONE fused whole-head pass.
    Valid bits (d_k per head) implement the dead-state zero: invalid rows are never read and read as 0."""
    m = int(round(math.log2(K)))
    mem = Banks(dk, dk)
    if init_mem is not None:
        mem.mem[...] = np.asarray(init_mem, dtype=np.int16).reshape(mem.mem.shape)
    lam, Bh = int(CANON), 0
    valid = np.zeros(dk, dtype=bool)
    ys, dig, led = [], [], []
    zero = np.zeros(dk, dtype=np.int64)
    T = len(tr["di"])
    for t in range(T):
        r0, w0 = mem.rb, mem.wb
        kl, ksg = [int(i) for i in tr["ki"][t]], [int(s) for s in tr["ks"][t]]
        kset = dict(zip(kl, ksg))
        assert len(kset) == K, "top-K key indices must be distinct"
        qsg = {int(i): int(s) for i, s in zip(tr["qi"][t], tr["qs"][t])}
        act = bool(tr["bj"][t] < 5)
        if Bh == 0:
            lam = int(CANON)
            valid[:] = False
        else:
            lam = int(np.clip(lam + int(LOG2A[tr["di"][t]]), I32_MIN, I32_MAX))
        e, f = CFG.ef(np.int64(lam))
        if bool(dead_rule(e, Bh)):
            Bh, lam = 0, int(CANON)
            valid[:] = False
            e, f = CFG.ef(np.int64(lam))
        yacc = np.zeros(dk, dtype=np.int64)
        if act:
            acc = np.zeros(dk, dtype=np.int64)
            cmin = np.full(dk, 1 << 40, dtype=np.int64)
            cmax = np.full(dk, -(1 << 40), dtype=np.int64)
            for i, s in zip(kl, ksg):  # pass 1
                x = s * (mem.rd(i) if valid[i] else zero)
                acc += x
                np.minimum(cmin, x, out=cmin)
                np.maximum(cmax, x, out=cmax)
            err = tr["v"][t] - scale(acc, f, e - m)
            dlp = scale(rsg(err, int(tr["bj"][t])), f, -e, inv=True)
            cand = int(max(np.abs(cmin + dlp).max(), np.abs(cmax + dlp).max()))
            if cand <= LIM:  # pass 2: re-read + commit K rows, read q\k rows for y
                for i, s in zip(kl, ksg):
                    nr = (mem.rd(i) if valid[i] else zero) + s * dlp
                    mem.wr(i, nr)
                    valid[i] = True
                    if i in qsg:
                        yacc += qsg[i] * nr
                for i, s in qsg.items():
                    if i not in kset and valid[i]:
                        yacc += s * mem.rd(i)
                Bh = max(Bh, cand)
            else:  # fused whole-head rescale pass, K updates folded in, y accumulated
                sh = int(m10a.nbits_over(np.int64(cand))) + CFG.h
                bmax = 0
                for i in range(dk):
                    if not valid[i] and i not in kset:
                        continue
                    r = mem.rd(i) if valid[i] else zero
                    if i in kset:
                        r = r + kset[i] * dlp
                    r = rsg(r, sh)
                    mem.wr(i, r)
                    valid[i] = True
                    bmax = max(bmax, int(np.abs(r).max()))
                    if i in qsg:
                        yacc += qsg[i] * r
                lam = int(np.clip(lam + (sh << LF), I32_MIN, I32_MAX))
                e, f = CFG.ef(np.int64(lam))
                Bh = bmax
        else:
            for i, s in qsg.items():
                if valid[i]:
                    yacc += s * mem.rd(i)
        y = scale(yacc, f, e - m)
        ys.append(y)
        logical = np.where(valid[:, None], mem.peek(), 0)
        dig.append(h8(logical, [lam, Bh]))
        led.append((mem.rb - r0, mem.wb - w0))
    return np.array(ys), dig, led, mem, valid


def head_trace(c, s, h):
    return {k: c[k][s, :, h] for k in ("ki", "ks", "qi", "qs", "v", "di", "bj")} | {"y": c["y"][s, :, h]}


def dn_g2(caps, rtl=None):
    """G2 over every (layer, seq, head) of the captured native traces: dense vs unbuffered vs vectorised forward,
    unbuffered bank counters vs the analytic ledger derived from the dense replay's own state."""
    res = {"head_steps": 0, "y_mismatch_dense_vs_unbuf": 0, "state_mismatch_dense_vs_unbuf": 0,
           "y_mismatch_unbuf_vs_vectorised": 0, "bank_ledger_mismatch_steps": 0, "rescales": 0, "deaths": 0,
           "R_beats": 0, "W_beats": 0, "drain_beats": 0, "bank_enables": 0, "multiplies": 0, "uflow_nz": 0,
           "drop_nz": 0, "sat": 0}
    for li, c in enumerate(caps):
        S_, T, H = c["ki"].shape[:3]
        bpr = c["dk"] // LANES
        for s in range(S_):
            for h in range(H):
                tr = head_trace(c, s, h)
                yd, dd, ld, sd = dn_dense_b16(tr, c["dk"], c["K"], track=True)
                yu, du, lu, mem, valid = dn_unbuf_b16(tr, c["dk"], c["K"])
                res["head_steps"] += T
                res["y_mismatch_dense_vs_unbuf"] += int((yd != yu).any(1).sum())
                res["state_mismatch_dense_vs_unbuf"] += int(sum(a != b for a, b in zip(dd, du)))
                res["y_mismatch_unbuf_vs_vectorised"] += int((yu != tr["y"]).any(1).sum())
                res["bank_ledger_mismatch_steps"] += int(sum((R * bpr, W * bpr) != (r, w) for (R, W, *_), (r, w) in zip(ld, lu)))
                res["rescales"] += sd["resc"]
                res["deaths"] += sd["deaths"]
                res["uflow_nz"] += sd["uflow_nz"]
                res["drop_nz"] += sd["drop_nz"]
                res["sat"] += sd["sat"]
                res["R_beats"] += mem.rb
                res["W_beats"] += mem.wb
                res["bank_enables"] += int(mem.ren.sum() + mem.wen.sum())
                if rtl is not None:
                    rtl.setdefault("y_hash", {})[(li, h, s)] = [h8(x) for x in yu]
                    rtl.setdefault("state_hash", {})[(li, h, s)] = du
                    rtl.setdefault("beats", {})[(li, h, s)] = lu
    res["total_bytes"] = (res["R_beats"] + res["W_beats"] + res["drain_beats"]) * BEAT_BYTES
    res["cycles_model"] = res["R_beats"] + res["W_beats"]  # single-port: one beat per cycle, R and W serialised
    res["bytes_per_head_step"] = res["total_bytes"] / max(1, res["head_steps"])
    return res


# ============================================================================ Part 2: GDN 16-bit lookahead
QK_F, V_F, G_F = 14, 7, 15  # q,k Q1.14 ; v Q8.7 ; alpha, beta Q0.15 (unity 1<<15 = explicit 1-bit unity flag)
ONE_G = 1 << G_F
E0, E_MIN, E_MAX = 0, -4, 40  # state real value = M * 2^(E-14); E >= -4 bounds every datapath width (see widths)
VQ = 14 - V_F  # v (Q.7) -> internal Q.14


def choose_s_np(bound, E, ident):
    """Block-exponent shift chosen BEFORE the (fused) write from an exact bound: down so bound >> s <= 2^14 - 1,
    else up (exact left shift) while bound << u <= 2^14 - 1 and E - u >= E_MIN. Identity steps: 0."""
    if ident:
        return 0
    lim = LIM - 1
    down = sum(int(bound > (lim << i)) for i in range(48))
    if down:
        return down
    return -sum(int((bound << u) <= lim and E - u >= E_MIN) for u in range(1, 64))


def gdn_dense_ref(tr):
    """Naive two-pass fixed-point dense reference (numpy int64). tr: k,q (T,dk) Q1.14; v (T,dv) Q8.7; a,b (T,) Q0.15."""
    T, dk = tr["k"].shape
    dv = tr["v"].shape[1]
    M = np.zeros((dk, dv), dtype=np.int64)
    E = E0
    ys, dig, Es = [], [], []
    for t in range(T):
        a, b = int(tr["a"][t]), int(tr["b"][t])
        k, q = tr["k"][t], tr["q"][t]
        ident = a == ONE_G and b == 0
        Md = rsg(a * M, G_F)  # pass 1
        acck = (k[:, None] * Md).sum(0)
        err = (tr["v"][t] << VQ) - shi(acck, E - 14)
        u = rsg(b * err, G_F)
        W = Md + shi(k[:, None] * u[None, :], -(14 + E))  # pass 2
        ys.append(shi((q[:, None] * W).sum(0), E - 14))
        bound = int(np.abs(Md).max()) + int(shi(np.int64(int(np.abs(k).max()) * int(np.abs(u).max())), -(14 + E)))
        s = choose_s_np(bound, E, ident)
        M = shi(W, -s)
        E += s
        assert np.abs(M).max() <= LIM and E_MIN <= E <= E_MAX
        dig.append(h8(M, [E]))
        Es.append(E)
    return np.array(ys), dig, M, Es


def gdn_la_i16(tr, extra=None):
    """gdn_head_tile lookahead: ONE pass per step. Row i: read, apply step t-1's pending (alpha, k, u, s, E) and write
    back, then form alpha_t * row for k^T and q^T accumulation. y_t adds q^T round(k u^T) (correction MACs).
    Identity steps (alpha == 1 exactly and beta == 0 exactly) leave no pending. End of sequence: one drain pass.
    If extra dict is provided, records per-step phys_state_hash, pend_hash, and final flushed_phys_hash."""
    T, dk = tr["k"].shape
    dv = tr["v"].shape[1]
    mem = Banks(dk, dv)
    E, pend = E0, None
    ys, dig, led, macs = [], [], [], []
    phys_dig, pend_dig = [], []
    kq = dk * dv

    def apply(r, kk, p):  # r: one row (kk = k_i scalar) or the whole matrix (kk = k[:, None])
        pa, pk, pu, ps, pE = p[:5]
        return shi(rsg(pa * r, G_F) + shi(kk * pu, -(14 + pE)), -ps)

    for t in range(T):
        r0, w0 = mem.rb, mem.wb
        a, b = int(tr["a"][t]), int(tr["b"][t])
        k, q = tr["k"][t], tr["q"][t]
        ident = a == ONE_G and b == 0
        acck = np.zeros(dv, dtype=np.int64)
        accq = np.zeros(dv, dtype=np.int64)
        mxd = 0
        for i in range(dk):
            r = mem.rd(i)
            if pend is not None:
                r = apply(r, pend[1][i], pend)
                mem.wr(i, r)
            md = rsg(a * r, G_F)
            mxd = max(mxd, int(np.abs(md).max()))
            acck += k[i] * md
            accq += q[i] * md
        err = (tr["v"][t] << VQ) - shi(acck, E - 14)
        u = rsg(b * err, G_F)
        corr = (q[:, None] * shi(k[:, None] * u[None, :], -(14 + E))).sum(0)
        ys.append(shi(accq + corr, E - 14))
        bound = mxd + int(shi(np.int64(int(np.abs(k).max()) * int(np.abs(u).max())), -(14 + E)))
        s = choose_s_np(bound, E, ident)
        nm = 0
        if pend is not None:
            nm += kq * (int(pend[0] != ONE_G) + int(pend[5]))
        nm += kq * (int(a != ONE_G) + int(b != 0)) + kq + 2 * kq * int(b != 0) + dv * int(b != 0)
        macs.append(nm)
        pend = None if ident else (a, k, u, s, E, int(b != 0))
        E += s
        phys = mem.peek()
        logical = apply(phys, pend[1][:, None], pend) if pend is not None else phys
        dig.append(h8(logical, [E]))
        if extra is not None:
            phys_dig.append(h8(phys, [E]))
            pend_dig.append(h8([0]) if pend is None else h8([1, pend[0], pend[3], pend[4], pend[5]], pend[1], pend[2]))
        led.append((mem.rb - r0, mem.wb - w0))
    r0, w0 = mem.rb, mem.wb
    if pend is not None:  # drain / flush
        for i in range(dk):
            mem.wr(i, apply(mem.rd(i), pend[1][i], pend))
        macs.append(kq * (int(pend[0] != ONE_G) + int(pend[5])))
    drain = (mem.rb - r0, mem.wb - w0)
    if extra is not None:
        extra["phys_state_hash"] = phys_dig
        extra["pend_hash"] = pend_dig
        extra["flushed_phys_hash"] = h8(mem.peek(), [E])
    return np.array(ys), dig, led, drain, mem, E, macs


# ---------------------------------------------------------------- vectorised float64-exact GDN recurrence (recall)
def _rsf(x, s):
    p = torch.exp2(s)
    return torch.floor((x + 0.5 * p) / p)


def _shf(x, n):
    return torch.where(n >= 0, x * torch.exp2(n.clamp(min=0)), _rsf(x, (-n).clamp(min=0)))


def gdn_quant(q, k, v, g, beta):
    qi = torch.clamp(torch.round(q.double() * 2 ** QK_F), -2 ** QK_F, 2 ** QK_F)
    ki = torch.clamp(torch.round(k.double() * 2 ** QK_F), -2 ** QK_F, 2 ** QK_F)
    vr = torch.round(v.double() * 2 ** V_F)
    vclip = int(((vr < -32768) | (vr > 32767)).sum())
    vi = torch.clamp(vr, -32768, 32767)
    ai = torch.clamp(torch.round(torch.exp(g.double()) * ONE_G), 0, ONE_G)
    bi = torch.clamp(torch.round(beta.double() * ONE_G), 0, ONE_G)
    return qi, ki, vi, ai, bi, vclip


def gdn_vec(qi, ki, vi, ai, bi):
    """(B,H,T,*) integer-valued float64 tensors -> y (Q.14 integers). Every value stays < 2^53: exact."""
    B, H, T, dk = qi.shape
    dv = vi.shape[-1]
    M = qi.new_zeros(B, H, dk, dv)
    E = qi.new_full((B, H), float(E0))
    Y = qi.new_empty(B, H, T, dv)
    c = {"N": B * H * T, "ident": 0, "a_unity": 0, "b_zero": 0, "down": 0, "up": 0, "ovf16": 0}
    lim = float(LIM - 1)
    f15 = torch.tensor(float(G_F), dtype=torch.float64)
    for t in range(T):
        a, b = ai[:, :, t], bi[:, :, t]
        ident = (a == ONE_G) & (b == 0)
        kt, qt = ki[:, :, t], qi[:, :, t]
        Md = _rsf(a[..., None, None] * M, f15)
        acck = torch.einsum("bhk,bhkv->bhv", kt, Md)
        err = vi[:, :, t] * 2 ** VQ - _shf(acck, (E - 14)[..., None])
        be = b[..., None] * err
        u = _rsf(be, f15)
        ku = kt[..., :, None] * u[..., None, :]
        W = Md + _shf(ku, -(14 + E)[..., None, None])
        yacc = torch.einsum("bhk,bhkv->bhv", qt, W)
        Y[:, :, t] = _shf(yacc, (E - 14)[..., None])
        bound = Md.abs().amax((-1, -2)) + _shf(kt.abs().amax(-1) * u.abs().amax(-1), -(14 + E))
        down = sum((bound > lim * 2.0 ** i).double() for i in range(48))
        up = sum(((bound * 2.0 ** u_ <= lim) & (E - u_ >= E_MIN)).double() for u_ in range(1, 64))
        s = torch.where(ident, torch.zeros_like(down), torch.where(down > 0, down, -up))
        M = _shf(W, -s[..., None, None])
        E = E + s
        c["ident"] += int(ident.sum())
        c["a_unity"] += int((a == ONE_G).sum())
        c["b_zero"] += int((b == 0).sum())
        c["down"] += int((s > 0).sum())
        c["up"] += int((s < 0).sum())
        c["ovf16"] += int((M.abs() > LIM).sum())
        for nm, x in (("acck", acck), ("err", err), ("beta_err", be), ("ku", ku), ("W", W), ("yacc", yacc)):
            mm(c, "max_abs_" + nm, x.abs().max())
        mn(c, "Emin", E.min())
        mm(c, "Emax", E.max())
    assert c["ovf16"] == 0 and max(c[k] for k in c if k.startswith("max_abs")) < 2 ** 52  # float64 stays exact
    return Y, c


GQ = {"on": False, "calls": 0, "ncap": 0, "cap": [], "st": {}}
_PREV_GDR = m4.gdr_chunk  # m10a.gdr_patched (inactive unless M10a's flags are on)


def gdr_i16(q, k, v, g, beta, C=32):
    if not GQ["on"]:
        return _PREV_GDR(q, k, v, g, beta, C)
    li = GQ["calls"] % 4
    GQ["calls"] += 1
    qi, ki, vi, ai, bi, vclip = gdn_quant(q, k, v, g, beta)
    Y, c = gdn_vec(qi, ki, vi, ai, bi)
    c["vclip"] = vclip
    sl = GQ["st"].setdefault(f"L{li}", {})
    for kk, vv in c.items():
        if kk.startswith("max_abs") or kk == "Emax":
            mm(sl, kk, vv)
        elif kk == "Emin":
            mn(sl, kk, vv)
        else:
            sl[kk] = sl.get(kk, 0) + vv
    if GQ["ncap"]:
        n = GQ["ncap"]
        GQ["cap"].append({nm: x[:n].numpy().astype(np.int64) for nm, x in
                          (("q", qi), ("k", ki), ("v", vi), ("a", ai), ("b", bi), ("y", Y))})
    return (Y / 2.0 ** 14).float()


m4.gdr_chunk = gdr_i16  # inactive unless GQ["on"] (only during H128 deployed evaluation)


def gdn_trace(c, s, h):
    return {nm: c[nm][s, h] for nm in ("q", "k", "v", "a", "b", "y")}


def gdn_g2(caps, rtl=None):
    res = {"head_steps": 0, "y_mismatch_la_vs_dense": 0, "y_mismatch_la_vs_vectorised": 0,
           "logical_state_mismatch_la_vs_dense": 0, "physical_flushed_state_mismatch": 0, "E_mismatch": 0,
           "bank_ledger_mismatch_steps": 0, "drain_ledger_mismatch_seqs": 0, "R_beats": 0, "W_beats": 0,
           "drain_beats": 0, "bank_enables": 0, "multiplies": 0, "drain_passes": 0}
    for li, c in enumerate(caps):
        S_, H = c["q"].shape[:2]
        for s in range(S_):
            for h in range(H):
                tr = gdn_trace(c, s, h)
                T, dk = tr["k"].shape
                bpr = tr["v"].shape[1] // LANES
                yd, dd, Mf, Es = gdn_dense_ref(tr)
                ex = {} if rtl is not None else None
                yl, dl, led, drain, mem, E, macs = gdn_la_i16(tr, extra=ex)
                exp_drain = (0, 0) if (int(tr["a"][-1]) == ONE_G and int(tr["b"][-1]) == 0) else (dk * bpr, dk * bpr)
                res["head_steps"] += T
                res["y_mismatch_la_vs_dense"] += int((yd != yl).any(1).sum())
                res["y_mismatch_la_vs_vectorised"] += int((yl != tr["y"]).any(1).sum())
                res["logical_state_mismatch_la_vs_dense"] += int(sum(a != b for a, b in zip(dd, dl)))
                res["physical_flushed_state_mismatch"] += int(not np.array_equal(mem.peek(), Mf))
                res["E_mismatch"] += int(E != Es[-1])
                prev = [False] + [not (int(a) == ONE_G and int(b) == 0) for a, b in zip(tr["a"][:-1], tr["b"][:-1])]
                res["bank_ledger_mismatch_steps"] += int(sum((r, w) != (dk * bpr, dk * bpr * p) for (r, w), p in zip(led, prev)))
                res["drain_ledger_mismatch_seqs"] += int(drain != exp_drain)
                res["R_beats"] += mem.rb
                res["W_beats"] += mem.wb
                res["drain_beats"] += drain[0] + drain[1]
                res["drain_passes"] += int(drain != (0, 0))
                res["bank_enables"] += int(mem.ren.sum() + mem.wen.sum())
                res["multiplies"] += int(sum(macs))
                if rtl is not None:
                    rtl.setdefault("y_hash", {})[(li, h, s)] = [h8(x) for x in yl]
                    rtl.setdefault("state_hash", {})[(li, h, s)] = dl
                    rtl.setdefault("phys_state_hash", {})[(li, h, s)] = ex["phys_state_hash"]
                    rtl.setdefault("pend_hash", {})[(li, h, s)] = ex["pend_hash"]
                    rtl.setdefault("flushed_phys_hash", {})[(li, h, s)] = ex["flushed_phys_hash"]
                    rtl.setdefault("beats", {})[(li, h, s)] = led
                    rtl.setdefault("drain", {})[(li, h, s)] = drain
                    rtl.setdefault("macs", {})[(li, h, s)] = macs
    res["total_bytes"] = (res["R_beats"] + res["W_beats"]) * BEAT_BYTES  # R/W beats already include the drain pass
    res["cycles_model"] = res["R_beats"] + res["W_beats"] + math.ceil(res["multiplies"] / (LANES * 5))
    res["bytes_per_head_step"] = res["total_bytes"] / max(1, res["head_steps"])
    return res


# ============================================================================ Part 3: MQAR evaluation
def cnt(p, y, mask):
    return [int((p[mask] == y[mask]).sum()), int(mask.sum())]


def load_mq(arm, seed):
    m = m10a.build(arm, seed)
    m.load_state_dict(torch.load(f"{CKDIR}/{arm}_s{seed}.pt", map_location="cpu", weights_only=True))
    return m.eval()


def save_rtl(arm, seed, P, x, caps, rtl, kind):
    od = f"{OUT}/rtl_vectors"
    os.makedirs(od, exist_ok=True)
    L_, H = len(caps), (caps[0]["ki"].shape[2] if kind == "dn" else caps[0]["q"].shape[1])
    keys = sorted(rtl["y_hash"])
    arr = {"tokens": x[:N_RTL].astype(np.int16)}
    if kind == "dn":
        for nm, dt in (("ki", np.uint8), ("ks", np.int8), ("qi", np.uint8), ("qs", np.int8), ("v", np.int32),
                       ("di", np.uint8), ("bj", np.uint8)):
            arr[nm] = np.stack([c[nm].astype(dt) for c in caps])  # (L, S, T, H, ...)
    else:
        for nm, dt in (("q", np.int16), ("k", np.int16), ("v", np.int16), ("a", np.int32), ("b", np.int32)):
            arr[nm] = np.stack([c[nm].astype(dt) for c in caps])  # (L, S, H, T, ...)
        arr["drain_beats"] = np.array([[rtl["drain"][k] for k in keys]], dtype=np.int32)[0]
        arr["multiplies"] = np.array([sum(rtl["macs"][k]) for k in keys], dtype=np.int64)
        arr["phys_state_hash"] = np.array([rtl["phys_state_hash"][k] for k in keys], dtype=np.uint64)
        arr["pend_hash"] = np.array([rtl["pend_hash"][k] for k in keys], dtype=np.uint64)
        arr["flushed_phys_hash"] = np.array([rtl["flushed_phys_hash"][k] for k in keys], dtype=np.uint64)
    arr["order_lhs"] = np.array(keys, dtype=np.int16)
    arr["y_hash"] = np.array([rtl["y_hash"][k] for k in keys], dtype=np.uint64)
    arr["state_hash"] = np.array([rtl["state_hash"][k] for k in keys], dtype=np.uint64)
    arr["beats_rw"] = np.array([rtl["beats"][k] for k in keys], dtype=np.int16)
    p = f"{od}/{arm}_s{seed}_P{P}.npz"
    np.savez_compressed(p, **arr)
    return p


def replay_rtl(path, kind):
    """Self-consistency of the exported package: rebuild every head trace from the .npz alone and re-run the tile.
    Verifies y_hash, state_hash, beats_rw, and for GDN also drain_beats, expected drain formula, multiplies,
    phys_state_hash, pend_hash, and flushed_phys_hash."""
    z = np.load(path)
    bad = 0
    for j, (li, h, s) in enumerate(z["order_lhs"]):
        if kind == "dn":
            tr = {nm: z[nm][li, s, :, h].astype(np.int64) for nm in ("ki", "ks", "qi", "qs", "v", "di", "bj")}
            init_mem = z["init_mem"][j] if "init_mem" in z.files else None
            ys, dg, led, _, _ = dn_unbuf_b16(tr, tr["v"].shape[1], tr["ki"].shape[1], init_mem=init_mem)
        else:
            tr = {nm: z[nm][li, s, h].astype(np.int64) for nm in ("q", "k", "v", "a", "b")}
            ex = {}
            ys, dg, led, drain, _, _, macs = gdn_la_i16(tr, extra=ex)
            dk, bpr = tr["k"].shape[1], tr["v"].shape[1] // LANES
            exp_drain = (0, 0) if (int(tr["a"][-1]) == ONE_G and int(tr["b"][-1]) == 0) else (dk * bpr, dk * bpr)
            bad += int(list(drain) != z["drain_beats"][j].tolist())
            bad += int(drain != exp_drain)
            bad += int(int(sum(macs)) != int(z["multiplies"][j]))
            for fld in ("phys_state_hash", "pend_hash"):
                if fld not in z.files:
                    bad += 1
                else:
                    bad += int(ex[fld] != z[fld][j].tolist())
            if "flushed_phys_hash" not in z.files:
                bad += 1
            else:
                bad += int(int(ex["flushed_phys_hash"]) != int(z["flushed_phys_hash"][j]))
        bad += int([h8(y) for y in ys] != z["y_hash"][j].tolist()) + int(dg != z["state_hash"][j].tolist())
        bad += int(not np.array_equal(np.array(led), z["beats_rw"][j]))
    return bad


def mq_eval(arm, seed):
    fam = arm[0]
    m = load_mq(arm, seed)
    tj = json.load(open(f"{OUT}/mq/train_{arm}_s{seed}.json"))
    r = {**tj, "family": m10a.FAMS[fam], "eval_seed": f"{EVAL_SEED}+P", "n_float": N_EVAL, "n_int": N_INT,
         "n_rtl": N_RTL, "eval": {}, "m10a_repro_float_7777": {}}
    t0 = time.time()
    for P in (64, 128):  # retrained checkpoint vs M10a's float recall on M10a's own eval draw
        x, y = m10a.MQAR(np.random.default_rng(m10a.EVAL_SEED + P), N_EVAL, P)
        r["m10a_repro_float_7777"][str(P)] = cnt(m10a.fpreds(m, x), y, y != -100)
    for P in EVAL_P:
        x, y = m10a.MQAR(np.random.default_rng(EVAL_SEED + P), N_EVAL, P)
        mk = y != -100
        e = {"draw_sha256": hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest()}
        pf = m10a.fpreds(m, x)
        e["float256"] = cnt(pf, y, mk)
        e["float128"] = cnt(pf[:N_INT], y[:N_INT], mk[:N_INT])
        xi, yi, mi = x[:N_INT], y[:N_INT], mk[:N_INT]
        if fam == "C":
            W = m8b.export(m)
            preds, sts, caps = {}, {}, []
            for mode in ("i32", "b16"):
                ops, st, ps = m4.Ops8(), {}, []
                t1 = time.time()
                for s0 in range(0, N_INT, 32):
                    ps.append(int_fwd3(W, xi[s0:s0 + 32], ops, st, mode, cap=caps if (mode == "b16" and s0 == 0) else None,
                                       ncap=N_RTL).argmax(-1))
                preds[mode], sts[mode] = np.concatenate(ps), st
                e[f"t_{mode}"] = round(time.time() - t1, 1)
            e["i32"], e["b16"] = cnt(preds["i32"], yi, mi), cnt(preds["b16"], yi, mi)
            e["b16_i32_argmax_agree"] = cnt(preds["b16"], preds["i32"], mi)
            e["st_b16"] = sts["b16"]
            e["maxS_i32"] = max(v.get("maxS", 0) for v in sts["i32"].values())
            t1 = time.time()
            rtl = {} if seed == 0 else None
            e["g2"] = dn_g2(caps, rtl)
            e["t_g2"] = round(time.time() - t1, 1)
            if rtl is not None:
                p = save_rtl(arm, seed, P, x, caps, rtl, "dn")
                e["rtl_vectors"] = {"path": p, "replay_mismatches": replay_rtl(p, "dn")}
        else:
            GQ.update(on=True, calls=0, cap=[], st={})
            try:
                ps = []
                for s0 in range(0, N_INT, 32):
                    GQ["ncap"] = N_RTL if s0 == 0 else 0
                    ps.append(m10a.fpreds(m, xi[s0:s0 + 32], bs=32))
            finally:
                GQ.update(on=False, ncap=0)
            p16 = np.concatenate(ps)
            caps = GQ["cap"]
            e["la16"] = cnt(p16, yi, mi)
            e["la16_float_argmax_agree"] = cnt(p16, pf[:N_INT], mi)
            e["st_la16"] = GQ["st"]
            t1 = time.time()
            rtl = {} if seed == 0 else None
            e["g2"] = gdn_g2(caps, rtl)
            e["t_g2"] = round(time.time() - t1, 1)
            if rtl is not None:
                p = save_rtl(arm, seed, P, x, caps, rtl, "gdn")
                e["rtl_vectors"] = {"path": p, "replay_mismatches": replay_rtl(p, "gdn")}
        r["eval"][str(P)] = e
        print(f"  {arm} s{seed} P={P}: " + json.dumps({k: v for k, v in e.items() if k in
                                                       ("float256", "float128", "i32", "b16", "la16", "t_g2")}), flush=True)
        print("   g2 " + json.dumps(e["g2"]), flush=True)
    r["eval_s"] = round(time.time() - t0, 1)
    jdump(r, f"{OUT}/mq/eval_{arm}_s{seed}.json")
    print("EVAL DONE", arm, seed, flush=True)


# ============================================================================ Part 4: FineWeb-Edu LM
def rowbits(lg, Y):
    mx = lg.max(-1, keepdims=True)
    lse = np.log(np.exp(lg - mx).sum(-1)) + mx[..., 0]
    return (lse - np.take_along_axis(lg, Y[..., None], -1)[..., 0]).sum(-1) / m4.LN2


def boot_ci(num, den, n=10000, seed=0):
    """Paired document bootstrap of sum(num)/sum(den): 95% percentile interval."""
    rng = np.random.default_rng(seed)
    num, den = np.asarray(num, float), np.asarray(den, float)
    idx = rng.integers(0, len(num), size=(n, len(num)))
    s = num[idx].sum(1) / den[idx].sum(1)
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def lm_int_audit(m, X, Y, tl, bs, ncap):
    W = m4.export_v2(m)
    out, bits, am = {}, {}, {}
    byt = tl[Y].sum(1).astype(float)
    bl, al = [], []
    with torch.no_grad():
        for s in range(0, len(X), bs):
            lg = m(torch.from_numpy(X[s:s + bs])).double().numpy()
            bl.append(rowbits(lg, Y[s:s + bs]))
            al.append(lg.argmax(-1))
    bits["sim"], am["sim"] = np.concatenate(bl), np.concatenate(al)
    caps = []
    for mode in ("i32", "i16pre", "b16"):
        ops, st, bl, al, t1 = m4.Ops8(), {}, [], [], time.time()
        for s in range(0, len(X), bs):
            if mode == "b16":
                xs = int_body_lm(W, X[s:s + bs], ops, st, "b16", cap=caps if s == 0 else None, ncap=ncap)
            else:
                xs = m9.int_body(W, X[s:s + bs], ops, st, mode)
            lg = m9.heads(W, xs, ops, ("tern",))["tern"]
            bl.append(rowbits(lg, Y[s:s + bs]))
            al.append(lg.argmax(-1))
        bits[mode], am[mode] = np.concatenate(bl), np.concatenate(al)
        q = {"bpb": float(bits[mode].sum() / byt.sum()), "eval_s": round(time.time() - t1, 1),
             "int_max_abs": int(ops.maxabs)}
        if mode == "i16pre":
            q["clip_total_m9_predicate"] = sum(st.get(f"L{i}_clip", 0) for i in range(4))
            q["maxE"] = max(st.get(f"L{i}_maxE", 0) for i in range(4))
        if mode == "b16":
            agg = {}
            for v in st.values():
                merge_stats(agg, v)
            q["stats"] = agg
            q["rescale_per_head_step"] = agg["resc"] / agg["N"]
            q["deaths_per_head_step"] = agg["deaths"] / agg["N"]
            q["clips"] = 0  # int16 store bound asserted (maxM <= 2^14) in every mix_b16 call
        out[mode] = q
    for mode in ("i16pre", "b16", "sim"):
        d = bits[mode] - bits["i32"]
        out[f"{mode}_minus_i32"] = {"dbpb": float(d.sum() / byt.sum()), "ci95": boot_ci(d, byt),
                                    "argmax_agree": float((am[mode] == am["i32"]).mean())}
    out["n_rows"], out["tokens"], out["bytes"] = int(len(X)), int(Y.size), int(byt.sum())
    out["per_row_bits"] = {k: [round(float(v), 4) for v in b] for k, b in bits.items()}
    t1 = time.time()
    out["g2"] = dn_g2(caps)
    out["g2"]["t"] = round(time.time() - t1, 1)
    return out


@torch.no_grad()
def suffix_nll(m, Ld, tl, bs=64):
    """Paired suffix NLL on the identical targets [1024, 2048): full [0,2048) history vs a fresh state that sees
    exactly the preceding 256 tokens (rolling; recurrent state AND conv/shift history reset per target).
    Secondary: one chunk reset at 768 (targets see 256..1279 tokens)."""
    X, Y = Ld[:, :-1], Ld[:, 1:]
    full = m5b.per_tok_nll(m, X, Y, 1)[:, 1024:2048]
    roll = np.empty_like(full)
    for d in range(len(X)):
        win = np.stack([X[d, t - 255:t + 1] for t in range(1024, 2048)])
        for s in range(0, len(win), bs):
            lg = m(torch.from_numpy(win[s:s + bs]))[:, -1]
            roll[d, s:s + bs] = F.cross_entropy(lg, torch.from_numpy(Y[d, 1024 + s:1024 + s + bs]), reduction="none").double().numpy()
    c768 = m5b.per_tok_nll(m, X[:, 768:], Y[:, 768:], 1)[:, 256:]
    byt = tl[Y[:, 1024:2048]].sum(1).astype(float)
    r = {}
    for tag, alt in (("h256_rolling", roll), ("reset768", c768)):
        dn = full.mean(1) - alt.mean(1)  # nats/token, per document
        r[tag] = {"nll_full_nats": float(full.mean()), "nll_alt_nats": float(alt.mean()),
                  "full_minus_alt_nats_mean": float(dn.mean()), "ci95_nats": boot_ci(dn, np.ones_like(dn)),
                  "full_minus_alt_bpb": float((full.sum(1) - alt.sum(1)).sum() / m4.LN2 / byt.sum()),
                  "ci95_bpb": boot_ci((full.sum(1) - alt.sum(1)) / m4.LN2, byt),
                  "per_doc_full_minus_alt_nats": [round(float(v), 5) for v in dn],
                  "docs_full_better": int((dn < 0).sum())}
    return r


def lm_eval(arm, data):
    dat = m8a.load(data)
    tl = dat["toklen"]
    m = lm_build(arm)
    m.load_state_dict(torch.load(f"{CKDIR}/lm_{arm}.pt", map_location="cpu", weights_only=True))
    m.eval()
    r = json.load(open(f"{OUT}/lm/train_{arm}.json"))
    t0 = time.time()
    Xt, Yt = m5b.windows(dat["test"], m8a.T_TRAIN)
    Ld = dat["long_test"]
    r["test_T256"] = m8a.evaluate(m, Xt, Yt, tl)
    r["long"] = m8a.long_eval(m, Ld, tl)
    r["suffix"] = suffix_nll(m, Ld, tl)
    print(json.dumps({"test": r["test_T256"], "suffix": {k: v["full_minus_alt_nats_mean"] for k, v in r["suffix"].items()}}), flush=True)
    if arm == "DN4":
        r["int_T256"] = lm_int_audit(m, Xt, Yt, tl, 16, ncap=4)
        print("int T256", json.dumps({k: v for k, v in r["int_T256"].items() if k.endswith("i32")}), flush=True)
        r["int_T2048"] = lm_int_audit(m, Ld[:, :-1], Ld[:, 1:], tl, 2, ncap=2)
        print("int T2048", json.dumps({k: v for k, v in r["int_T2048"].items() if k.endswith("i32")}), flush=True)
    r["eval_s"] = round(time.time() - t0, 1)
    jdump(r, f"{OUT}/lm/eval_{arm}.json")
    print("LM EVAL DONE", arm, flush=True)


# ============================================================================ self-test (Gate P1 directed evidence)
STRONG = int(np.argmax(m4.DDELTA[:NODECAY]))  # strongest decay level
MILD = int(np.argmin(np.where(m4.DDELTA[:NODECAY] > 0, m4.DDELTA[:NODECAY], 9)))  # weakest nonzero decay level


def one_head(tr):
    return {k: x[0, :, 0] for k, x in zip(("ki", "ks", "qi", "qs", "v", "di", "bj"), tr)}


def directed_dn(L, level, seed, dk=128, K=8):
    """64 active no-decay writes | L steps beta=0 at `level` | 1 read-only step | 32 active steps (mixed decay)."""
    rng = np.random.default_rng(seed)
    T = 64 + L + 33
    tr = list(m10a.synth_trace(rng, 1, T, 1, dk, K, 0.0, [0]))
    ki, ks, qi, qs, v, di, bj = tr
    bj[:, :64] = rng.integers(0, 3, size=(1, 64, 1))
    di[:, :64] = NODECAY
    bj[:, 64:64 + L], di[:, 64:64 + L] = 5, level
    bj[:, 64 + L], di[:, 64 + L] = 5, NODECAY
    bj[:, 64 + L + 1:] = rng.integers(0, 5, size=(1, 32, 1))
    di[:, 64 + L + 1:] = rng.integers(0, NODECAY + 1, size=(1, 32, 1))
    yv, cv = mix_b16(ki, ks, qi, qs, v, di, bj, dk, K)
    h = one_head(tr)
    yd, dd, ld, sd = dn_dense_b16(h, dk, K, track=True)
    yu, du, lu, mem, _ = dn_unbuf_b16(h, dk, K)
    yr = m10a.real_ref(ki, ks, qi, qs, v, di, bj, dk, K)[0, :, 0]
    bpr = dk // LANES
    c0 = 64 + L  # read step, then the first active write at c0 + 1
    err = yd[c0:] - yr[c0:]
    lam_old = int(CANON) + L * int(LOG2A[level])  # M10a arithmetic: the beta=0 run's drift alone (lambda unguarded)
    e_old = lam_old >> LF
    res = {"L": L, "level": level, "delta": float(m4.DDELTA[level]), "log2a_q16": int(LOG2A[level]),
           "bit_exact_vec_dense_unbuf_y": bool(np.array_equal(yv[0, :, 0], yd) and np.array_equal(yd, yu)),
           "bit_exact_dense_unbuf_state": dd == du,
           "bank_ledger_equal": all((R * bpr, W * bpr) == x for (R, W, *_), x in zip(ld, lu)),
           "deaths": sd["deaths"], "dead_drop_nonzero_mantissas": sd["drop_nz"],
           "dead_drop_row_ages_minmax": [min(sd["drop_ages"]), max(sd["drop_ages"])] if sd["drop_ages"] else None,
           "rescale_old_row_underflow_nonzero": sd["uflow_nz"],
           "rescale_underflow_row_ages_minmax": [min(sd["uflow_ages"]), max(sd["uflow_ages"])] if sd["uflow_ages"] else None,
           "signed_ties_pos_neg": [sd["ties_pos"], sd["ties_neg"]], "rescales": sd["resc"], "lambda_sat": sd["sat"],
           "lam_min_max": [cv["lam_min"], cv["lam_max"]], "e_min_max": [cv["emin"], cv["emax"]],
           "read_after_decay_y_lazy_maxabs": int(np.abs(yd[c0]).max()), "read_after_decay_y_real_maxabs_q16": float(np.abs(yr[c0]).max()),
           "first_write_max_signed_err_q16": float(err[1][np.argmax(np.abs(err[1]))]),
           "phaseC_max_signed_err_q16": float(err.flat[np.argmax(np.abs(err))]),
           "phaseC_rel_rms_err": float(np.sqrt((err ** 2).mean()) / max(1e-12, np.sqrt((yr[c0:] ** 2).mean()))),
           "m10a_arith_lambda_after_run": lam_old, "m10a_arith_e_after_run": e_old,
           "m10a_arith_preshift_bits_at_next_write": max(0, -e_old - m10a.ECAP),
           "m10a_arith_steps_to_int32_wrap_at_this_level": int(math.ceil((2 ** 31 + int(CANON)) / -int(LOG2A[level])))}
    assert res["bit_exact_vec_dense_unbuf_y"] and res["bit_exact_dense_unbuf_state"] and res["bank_ledger_equal"], res
    assert res["lambda_sat"] == 0
    return res


def gdn_synth(T, dk, seed, vmax=1 << 10, end_ident=False):
    rng = np.random.default_rng(seed)
    unit = lambda: (lambda z: np.clip(np.round(z / np.linalg.norm(z, axis=1, keepdims=True) * 2 ** 14), -2 ** 14, 2 ** 14))(rng.standard_normal((T, dk)))
    tr = {"k": unit().astype(np.int64), "q": unit().astype(np.int64),
          "v": rng.integers(-vmax, vmax + 1, size=(T, dk)).astype(np.int64),
          "a": np.where(rng.random(T) < 0.4, ONE_G, rng.integers(ONE_G // 2, ONE_G, size=T)).astype(np.int64),
          "b": np.where(rng.random(T) < 0.4, 0, rng.integers(1, ONE_G + 1, size=T)).astype(np.int64)}
    s0 = T // 3  # 30 identity steps, then 30 decay-only steps (beta = 0 exactly, alpha < 1): exercises up-shifts
    tr["a"][s0:s0 + 30], tr["b"][s0:s0 + 30] = ONE_G, 0
    tr["a"][s0 + 30:s0 + 60], tr["b"][s0 + 30:s0 + 60] = ONE_G // 2, 0
    if end_ident:
        tr["a"][-1], tr["b"][-1] = ONE_G, 0
    else:
        tr["a"][-1], tr["b"][-1] = ONE_G - 1, max(1, int(tr["b"][-1]))
    return tr


def gdn_check(tr):
    T, dk = tr["k"].shape
    tt = {k: torch.from_numpy(v.astype(np.float64))[None, None] for k, v in tr.items()}
    Yv, cv = gdn_vec(tt["q"], tt["k"], tt["v"], tt["a"], tt["b"])
    yd, dd, Mf, Es = gdn_dense_ref(tr)
    ex = {}
    yl, dl, led, drain, mem, E, macs = gdn_la_i16(tr, extra=ex)
    prev = [False] + [not (a == ONE_G and b == 0) for a, b in zip(tr["a"][:-1], tr["b"][:-1])]
    bpr = dk // LANES
    exp_drain = (0, 0) if (int(tr["a"][-1]) == ONE_G and int(tr["b"][-1]) == 0) else (dk * bpr, dk * bpr)
    # float reference on the dequantised inputs (quality of the 16-bit arithmetic, not a bit-exactness check)
    f = lambda x, s: torch.from_numpy(x.astype(np.float64) / 2 ** s)[None, None]
    yf = m4.gdr_seq(f(tr["q"], 14), f(tr["k"], 14), f(tr["v"], 7), torch.log(f(tr["a"], 15).clamp(min=1e-30)),
                    f(tr["b"], 15))[0, 0].numpy()
    ylf = yl / 2.0 ** 14
    r = {"T": T, "dk": dk, "final_identity": bool(int(tr["a"][-1]) == ONE_G and int(tr["b"][-1]) == 0),
         "y_vec_eq_dense": bool(np.array_equal(Yv[0, 0].numpy().astype(np.int64), yd)),
         "y_la_eq_dense": bool(np.array_equal(yl, yd)), "logical_state_la_eq_dense": dl == dd,
         "flushed_physical_eq_dense": bool(np.array_equal(mem.peek(), Mf)), "E_eq": E == Es[-1],
         "ledger_eq_formula": [x for x in led] == [(dk * bpr, dk * bpr * p) for p in prev],
         "drain_eq_formula": drain == exp_drain,
         "drain_beats": list(drain), "E_range": [min(Es), max(Es)], "renorm_down_up": [cv["down"], cv["up"]],
         "max_bits": {k[8:]: bits_of(v) for k, v in cv.items() if k.startswith("max_abs")},
         "rel_rms_err_vs_float": float(np.sqrt(((ylf - yf) ** 2).mean()) / np.sqrt((yf ** 2).mean())),
         "multiplies_per_step": float(np.mean(macs[:T]))}
    assert r["y_vec_eq_dense"] and r["y_la_eq_dense"] and r["logical_state_la_eq_dense"] and r["flushed_physical_eq_dense"], r
    assert r["E_eq"] and r["ledger_eq_formula"] and r["drain_eq_formula"], r
    return r


def make_directed_dn_edge(dk=128, K=8):
    """Build 2 directed DN edge sequences (T=96):
    seq 0: stale nonzero SRAM + mixed valid/invalid K + death on an active-write step + first write after death.
    seq 1: stale nonzero SRAM + death on a read-only step followed by active write + rescales with both tie signs."""
    T = 96
    rng = np.random.default_rng(20261202)
    tr = list(m10a.synth_trace(rng, 2, T, 1, dk, K, 0.0, [0]))
    ki, ks, qi, qs, v, di, bj = tr
    # Seq 0: 12 active writes, then strong beta=0 decays up to the exact step where dead_rule fires,
    # and make THAT exact step an active write (bj=0) so death + valid-clear + first write happen on one step.
    bj[0, :12] = rng.integers(0, 3, size=(12, 1))
    di[0, :12] = NODECAY
    bj[0, 12:40], di[0, 12:40] = 5, STRONG
    h0_probe = {nm: arr[0, :40, 0] for nm, arr in zip(("ki", "ks", "qi", "qs", "v", "di", "bj"), tr)}
    _, _, ld_probe, _ = dn_dense_b16(h0_probe, dk, K, track=False)
    death_steps = [t for t, (_, _, _, _, dead) in enumerate(ld_probe) if dead]
    assert death_steps, "expected a death within 28 strong decays"
    td = death_steps[0]
    bj[0, td], di[0, td] = 0, STRONG  # active write on the exact death step!
    bj[0, td + 1:], di[0, td + 1:] = rng.integers(0, 5, size=(T - td - 1, 1)), rng.integers(0, NODECAY + 1, size=(T - td - 1, 1))
    # Seq 1: 12 active writes, 28 strong beta=0 decays (death on read-only step), then active writes & rescales
    bj[1, :12] = rng.integers(0, 3, size=(12, 1))
    di[1, :12] = NODECAY
    bj[1, 12:40], di[1, 12:40] = 5, STRONG
    bj[1, 40:], di[1, 40:] = rng.integers(0, 4, size=(T - 40, 1)), rng.integers(0, NODECAY + 1, size=(T - 40, 1))
    init_mem = rng.integers(-16000, 16000, size=(2, dk, dk), dtype=np.int16)
    init_mem[init_mem == 0] = 7777  # guarantee nonzero stale SRAM in every cell
    return (ki, ks, qi, qs, v, di, bj), init_mem


def dn_edge_tests(dk=128, K=8):
    """Directed edge-case tests requested in M10b-pre audit: death boundary == and +-1, death on same active-write step,
    stale nonzero SRAM behind valid=0, both tie signs, distinct-K assert, and sat32 saturation bounds."""
    # 1. Exact death boundary: 4*Bh <= 2^-e
    boundary_ok = (
        bool(dead_rule(-10, 256)) is True          # 4*256 = 1024 == 2^10 -> dead
        and bool(dead_rule(-10, 257)) is False     # 4*257 = 1028 > 2^10 -> alive
        and bool(dead_rule(-10, 255)) is True      # 4*255 = 1020 < 2^10 -> dead
        and bool(dead_rule(-17, 16384)) is True    # 4*16384 = 65536 <= 2^17 -> dead
        and bool(dead_rule(-16, 16384)) is True    # 4*16384 = 65536 == 2^16 -> dead
        and bool(dead_rule(-15, 16384)) is False   # 4*16384 = 65536 > 2^15 -> alive
        and bool(dead_rule(-10, 0)) is False       # Bh == 0 -> empty, not dead trigger
    )
    # 2. Both signs of round-half-up ties: +0.5 -> +1, -0.5 -> 0
    ties_ok = (
        int(rsg(np.int64(1), 1)) == 1 and int(rsg(np.int64(-1), 1)) == 0
        and int(rsg(np.int64(3), 1)) == 2 and int(rsg(np.int64(-3), 1)) == -1
        and int(rsg(np.int64(4), 3)) == 1 and int(rsg(np.int64(-4), 3)) == 0
    )
    # 3. Duplicate key index guard
    dup_raised = False
    try:
        tr_dup = {"ki": np.zeros((1, K), dtype=np.int64), "ks": np.ones((1, K), dtype=np.int64),
                  "qi": np.arange(K, dtype=np.int64)[None], "qs": np.ones((1, K), dtype=np.int64),
                  "v": np.zeros((1, dk), dtype=np.int64), "di": np.array([NODECAY], dtype=np.int64),
                  "bj": np.array([0], dtype=np.int64)}
        dn_unbuf_b16(tr_dup, dk, K)
    except AssertionError:
        dup_raised = True
    # 4. Saturating int32 lambda test (both poles) + live-state lower-bound proof check
    svals, scnt = sat32(np.array([I32_MAX + 5, I32_MIN - 5, 0], dtype=np.int64))
    sat_ok = (svals.tolist() == [I32_MAX, I32_MIN, 0] and scnt == 2
              and -(DEAD_NE << LF) > I32_MIN)
    # 5. Stale nonzero SRAM + death on active-write step + valid-clear + first-write-after-death
    tr_tup, init_mem = make_directed_dn_edge(dk, K)
    ki, ks, qi, qs, v, di, bj = tr_tup
    yv, _ = mix_b16(ki, ks, qi, qs, v, di, bj, dk, K)
    bpr = dk // LANES
    same_step_death_active = False
    seq_ok = True
    deaths_total = 0
    for s in range(2):
        h = {nm: arr[s, :, 0] for nm, arr in zip(("ki", "ks", "qi", "qs", "v", "di", "bj"), tr_tup)}
        yd, dd, ld, sd = dn_dense_b16(h, dk, K, track=True)
        yu, du, lu, _, _ = dn_unbuf_b16(h, dk, K, init_mem=init_mem[s])
        deaths_total += sd["deaths"]
        if any(act == 1 and dead == 1 for (_, _, act, _, dead) in ld):
            same_step_death_active = True
        ok = (np.array_equal(yv[s, :, 0], yd) and np.array_equal(yd, yu) and dd == du
              and all((R * bpr, W * bpr) == x for (R, W, *_), x in zip(ld, lu)))
        seq_ok = seq_ok and ok
    all_pass = bool(boundary_ok and ties_ok and dup_raised and sat_ok and seq_ok and same_step_death_active and deaths_total >= 2)
    out = {"boundary_eq_pm1_ok": boundary_ok, "ties_both_signs_ok": ties_ok, "distinct_k_guard_ok": dup_raised,
           "lambda_sat_directed_ok": sat_ok, "stale_sram_and_death_active_write_ok": seq_ok,
           "same_step_death_on_active_write_observed": same_step_death_active,
           "deaths_observed": deaths_total, "all_pass": all_pass}
    assert all_pass, out
    return out


def augment_rtl():
    """Augment existing H128 seed-0 NPZs with phys_state_hash / pend_hash / flushed_phys_hash (verifying 0 mismatches
    against all existing fields first), export compact directed edge-case NPZs for both tiles, and replay-verify all 6."""
    od = f"{OUT}/rtl_vectors"
    os.makedirs(od, exist_ok=True)
    # 1. Augment H128_s0_P{64,128}.npz from saved stimulus (checkpoint-independent; preserves all existing fields)
    for P in EVAL_P:
        p = f"{od}/H128_s0_P{P}.npz"
        z = np.load(p)
        d = {k: z[k] for k in z.files}
        N = len(d["order_lhs"])
        phys_all, pend_all, flush_all = [], [], []
        for j, (li, h, s) in enumerate(d["order_lhs"]):
            tr = {nm: d[nm][li, s, h].astype(np.int64) for nm in ("q", "k", "v", "a", "b")}
            ex = {}
            ys, dg, led, drain, _, _, macs = gdn_la_i16(tr, extra=ex)
            assert [h8(y) for y in ys] == d["y_hash"][j].tolist(), (p, j, "y_hash")
            assert dg == d["state_hash"][j].tolist(), (p, j, "state_hash")
            assert np.array_equal(np.array(led), d["beats_rw"][j]), (p, j, "beats_rw")
            assert list(drain) == d["drain_beats"][j].tolist(), (p, j, "drain_beats")
            assert int(sum(macs)) == int(d["multiplies"][j]), (p, j, "multiplies")
            phys_all.append(ex["phys_state_hash"])
            pend_all.append(ex["pend_hash"])
            flush_all.append(ex["flushed_phys_hash"])
        d["phys_state_hash"] = np.array(phys_all, dtype=np.uint64)
        d["pend_hash"] = np.array(pend_all, dtype=np.uint64)
        d["flushed_phys_hash"] = np.array(flush_all, dtype=np.uint64)
        np.savez_compressed(p, **d)
        assert replay_rtl(p, "gdn") == 0, f"replay failed after augment: {p}"
        print(f"ok  augmented + replayed {p} (N={N}, 0 mismatches)", flush=True)
    # 2. Verify C128_s0_P{64,128}.npz
    for P in EVAL_P:
        p = f"{od}/C128_s0_P{P}.npz"
        assert replay_rtl(p, "dn") == 0, f"replay failed: {p}"
        print(f"ok  replayed {p} (0 mismatches)", flush=True)
    # 3. Export directed_dn_edge.npz (stale SRAM + death on active write + read-only death + ties)
    dk, K = 128, 8
    tr_tup, init_mem = make_directed_dn_edge(dk, K)
    ki, ks, qi, qs, v, di, bj = tr_tup
    dn_arr = {
        "order_lhs": np.array([[0, 0, 0], [0, 0, 1]], dtype=np.int16),
        "init_mem": init_mem.astype(np.int16),
        "ki": ki[None].astype(np.uint8), "ks": ks[None].astype(np.int8),
        "qi": qi[None].astype(np.uint8), "qs": qs[None].astype(np.int8),
        "v": v[None].astype(np.int32), "di": di[None].astype(np.uint8), "bj": bj[None].astype(np.uint8),
    }
    yh, sh, brw = [], [], []
    for s in range(2):
        h = {nm: arr[s, :, 0] for nm, arr in zip(("ki", "ks", "qi", "qs", "v", "di", "bj"), tr_tup)}
        yu, du, lu, _, _ = dn_unbuf_b16(h, dk, K, init_mem=init_mem[s])
        yh.append([h8(y) for y in yu])
        sh.append(du)
        brw.append(lu)
    dn_arr["y_hash"] = np.array(yh, dtype=np.uint64)
    dn_arr["state_hash"] = np.array(sh, dtype=np.uint64)
    dn_arr["beats_rw"] = np.array(brw, dtype=np.int16)
    p_dn = f"{od}/directed_dn_edge.npz"
    np.savez_compressed(p_dn, **dn_arr)
    assert replay_rtl(p_dn, "dn") == 0, f"replay failed: {p_dn}"
    print(f"ok  exported + replayed {p_dn} (0 mismatches)", flush=True)
    # 4. Export directed_gdn_edge.npz (seq 0: 30-step identity + 30-step decay-only + drain; seq 1: final-identity drain=(0,0))
    trs = [gdn_synth(120, 128, seed=101, vmax=1 << 10, end_ident=False),
           gdn_synth(120, 128, seed=102, vmax=1 << 10, end_ident=True)]
    gdn_arr = {"order_lhs": np.array([[0, 0, 0], [0, 0, 1]], dtype=np.int16)}
    for nm, dt in (("q", np.int16), ("k", np.int16), ("v", np.int16), ("a", np.int32), ("b", np.int32)):
        gdn_arr[nm] = np.stack([t[nm].astype(dt) for t in trs])[None, :, None, ...]  # (L=1, S=2, H=1, T, ...)
    yh, sh, ph, pndh, fph, brw, drn, mcs = [], [], [], [], [], [], [], []
    for t in trs:
        ex = {}
        yl, dl, led, drain, _, _, macs = gdn_la_i16(t, extra=ex)
        yh.append([h8(y) for y in yl])
        sh.append(dl)
        ph.append(ex["phys_state_hash"])
        pndh.append(ex["pend_hash"])
        fph.append(ex["flushed_phys_hash"])
        brw.append(led)
        drn.append(drain)
        mcs.append(sum(macs))
    gdn_arr["y_hash"] = np.array(yh, dtype=np.uint64)
    gdn_arr["state_hash"] = np.array(sh, dtype=np.uint64)
    gdn_arr["phys_state_hash"] = np.array(ph, dtype=np.uint64)
    gdn_arr["pend_hash"] = np.array(pndh, dtype=np.uint64)
    gdn_arr["flushed_phys_hash"] = np.array(fph, dtype=np.uint64)
    gdn_arr["beats_rw"] = np.array(brw, dtype=np.int16)
    gdn_arr["drain_beats"] = np.array(drn, dtype=np.int32)
    gdn_arr["multiplies"] = np.array(mcs, dtype=np.int64)
    p_gdn = f"{od}/directed_gdn_edge.npz"
    np.savez_compressed(p_gdn, **gdn_arr)
    assert replay_rtl(p_gdn, "gdn") == 0, f"replay failed: {p_gdn}"
    print(f"ok  exported + replayed {p_gdn} (0 mismatches)", flush=True)


def self_test(data):
    res = {"cfg": CFG.d(), "strong_level": STRONG, "mild_level": MILD}
    print(f"B16/3-term CSD max rel err g {CFG.gerr:.2e} g^-1 {CFG.gierr:.2e}; bin step 2^(1/16) -> +-{100 * (2 ** (1 / 32) - 1):.2f}%")
    # 0. guards
    try:
        rsg(np.int64(5), 63)
        raise SystemExit("rsg guard failed")
    except AssertionError:
        pass
    assert sat32(np.array([2 ** 33, -2 ** 33, 7]))[0].tolist() == [I32_MAX, I32_MIN, 7]
    print("ok  shift guard (k > 62 raises), saturating int32 lambda")
    # 1. forward copies == originals
    m = m10a.build("C128", 1)
    for b in m.blocks:
        b.wb.bias.data.fill_(3.0)
        b.wa.bias.data.uniform_(-2, 6)
    W = m8b.export(m)
    x = m10a.MQAR(np.random.default_rng(3), 3, 32)[0]
    assert np.array_equal(m10a.int_fwd2(W, x, m4.Ops8(), {}, "i32"), int_fwd3(W, x, m4.Ops8(), {}, "i32"))
    caps = []
    int_fwd3(W, x, m4.Ops8(), {}, "b16", cap=caps, ncap=2)
    g = dn_g2(caps)
    assert g["y_mismatch_dense_vs_unbuf"] == g["state_mismatch_dense_vs_unbuf"] == g["y_mismatch_unbuf_vs_vectorised"] == 0, g
    assert g["bank_ledger_mismatch_steps"] == 0, g
    res["g2_random_C128"] = g
    print(f"ok  int_fwd3 i32 == m10a.int_fwd2; random-init C128 b16 G2: {g['head_steps']} head-steps, 0 mismatches, "
          f"{g['rescales']} rescales, {g['deaths']} deaths, bank ledger == analytic")
    dn = lm_build("DN4", 2).eval()
    for b in dn.blocks:
        b.wb.bias.data.fill_(3.0)
    Wd = m4.export_v2(dn)
    Xs = np.random.default_rng(0).integers(0, m8a.V, size=(2, 96))
    a1 = m9.int_body(Wd, Xs, m4.Ops8(), {}, "i32")
    a2 = int_body_lm(Wd, Xs, m4.Ops8(), {}, "i32")
    assert all(np.array_equal(p, q) for p, q in zip(a1, a2))
    int_body_lm(Wd, Xs, m4.Ops8(), {}, "b16")
    print("ok  int_body_lm i32 == m9.int_body i32 (M8A DN4 shift + ReLU^2 LUT body), b16 runs")
    # 2. synthetic heavy-decay equivalence (vectorised == dense == unbuffered) + accuracy vs float64 real recurrence
    rng = np.random.default_rng(1)
    res["synth"] = []
    for dk in (64, 128):
        tr = m10a.synth_trace(rng, 2, 300, 2, dk, 8, 0.7, list(range(NODECAY)), p_beta0=0.6)
        yv, cv = mix_b16(*tr, dk, 8)
        yr = m10a.real_ref(*tr, dk, 8)
        cap = [dict(ki=tr[0], ks=tr[1], qi=tr[2], qs=tr[3], v=tr[4], di=tr[5], bj=tr[6], y=yv, dk=dk, K=8)]
        g = dn_g2(cap)
        assert g["y_mismatch_dense_vs_unbuf"] == g["state_mismatch_dense_vs_unbuf"] == g["y_mismatch_unbuf_vs_vectorised"] == 0, g
        assert g["bank_ledger_mismatch_steps"] == 0
        row = {"dk": dk, "head_steps": g["head_steps"], "rescales": g["rescales"], "deaths": g["deaths"],
               "rel_rms_err_vs_real": float(np.sqrt(((yv - yr) ** 2).mean()) / np.sqrt((yr ** 2).mean())),
               "lam_min_max": [cv["lam_min"], cv["lam_max"]], "e_min_max": [cv["emin"], cv["emax"]], "sat": cv["sat"]}
        res["synth"].append(row)
        print("ok  synth", json.dumps(row))
    # 3. directed: long beta=0 decay-only runs then read + first active write, vs float64 real arithmetic
    res["directed"] = []
    for L, lv in ((100, STRONG), (5000, STRONG), (100, MILD), (5000, MILD)):
        d = directed_dn(L, lv, seed=L + lv)
        res["directed"].append(d)
        print("ok  directed", json.dumps(d))
    # 3b. directed DN edge cases (death boundary ==/+-1, death on active-write step, stale SRAM, ties, distinct-K, sat32)
    res["dn_edge_cases"] = dn_edge_tests()
    print("ok  dn_edge_cases", json.dumps(res["dn_edge_cases"]))
    # 4. GDN: vectorised == two-pass dense == lookahead (y, logical state incl. pending, flushed physical, E, ledger, drain)
    res["gdn"] = []
    for T, dk, vmax, sd, ei in ((240, 128, 1 << 10, 0, False), (240, 128, 32767, 1, False),
                                (200, 64, 1 << 12, 2, False), (200, 128, 1 << 10, 3, True)):
        r = gdn_check(gdn_synth(T, dk, sd, vmax, end_ident=ei))
        res["gdn"].append(r)
        print("ok  gdn", json.dumps(r))
    # 5. corpus == M8A prep (6 prep metadata fields)
    if os.path.exists(f"{data}/prep.json"):
        mine, ref = json.load(open(f"{data}/prep.json")), json.load(open("results/m8a_token_survival/prep.json"))
        same = {k: mine[k] == ref[k] for k in ("val", "test", "long_test", "train", "bytes", "tok_train_bytes")}
        res["prep_equals_m8a"] = same
        assert all(same.values()), same
        print("ok  FineWeb-Edu prep == M8A prep.json (6 metadata fields match)")
    elif os.path.exists(f"{OUT}/selftest.json"):
        prev_st = json.load(open(f"{OUT}/selftest.json"))
        if "prep_equals_m8a" in prev_st:
            res["prep_equals_m8a"] = prev_st["prep_equals_m8a"]
            res["prep_equals_m8a_note"] = "carried from training VM bx_s2f6n2cu (see logs/selftest.log)"
            print("ok  preserved prep_equals_m8a from training VM selftest.log")
    jdump(res, f"{OUT}/selftest.json")
    print("SELF-TEST PASS")


# ============================================================================ report / gates / manifest
def pct(c):
    return 100.0 * c[0] / c[1]


def report():
    L = []
    P_ = lambda *s: L.append(" ".join(str(x) for x in s))
    R = {(r["arm"], r["seed"]): r for r in (json.load(open(f)) for f in sorted(glob.glob(f"{OUT}/mq/eval_*.json")))}
    expected_mq = {(a, s) for a in ("C128", "H128") for s in (0, 1, 2)}
    mq_complete = (set(R.keys()) == expected_mq and all(str(P) in r.get("eval", {}) for r in R.values() for P in EVAL_P))
    seeds = sorted({s for _, s in R})
    S = {"mq": {}, "gates": {}}
    # ---------------------------------------------------------------- A. recall
    P_("## A. MQAR recall, fresh draw seed 9001+P (raw correct/total; float on 256 seqs, deployed on the first 128)\n")
    P_("| arm | seed | P | float256 | float128 | int32 | B16 lazy-i16 | B16 vs i32 argmax agree | H128 LA-i16 | LA vs float agree |")
    P_("|---|---|---|---|---|---|---|---|---|---|")
    acc = {}
    for (a, s), r in sorted(R.items()):
        for P in EVAL_P:
            e = r["eval"][str(P)]
            f = lambda k: f"{e[k][0]}/{e[k][1]} = {pct(e[k]):.2f}%" if k in e else "—"
            P_(f"| {a} | {s} | {P} | {f('float256')} | {f('float128')} | {f('i32')} | {f('b16')} | {f('b16_i32_argmax_agree')} | "
               f"{f('la16')} | {f('la16_float_argmax_agree')} |")
            for k in ("float256", "float128", "i32", "b16", "la16"):
                if k in e:
                    acc.setdefault((a, P, k), []).append(pct(e[k]))
    P_("\n3-seed means (pp): " + ", ".join(f"{a} P={P} {k} {np.mean(v):.2f} {np.round(v, 2).tolist()}" for (a, P, k), v in sorted(acc.items())))
    S["mq"]["acc"] = {f"{a}|{P}|{k}": v for (a, P, k), v in acc.items()}
    P_("\n## A2. Retrained checkpoints vs M10a (float recall on M10a's draw 7777+P, 256 seqs)\n")
    P_("| arm | seed | P | M10a float | M10b retrain float |")
    P_("|---|---|---|---|---|")
    for (a, s), r in sorted(R.items()):
        p10 = f"results/m10a_lazy_decay/runs/{a}_s{s}.json"
        old = json.load(open(p10))["eval"] if os.path.exists(p10) else {}
        for P in EVAL_P:
            c = r["m10a_repro_float_7777"][str(P)]
            P_(f"| {a} | {s} | {P} | {100 * old.get(str(P), {}).get('acc_float', float('nan')):.2f}% | {pct(c):.2f}% |")
    # ---------------------------------------------------------------- B. G2
    P_("\n## B. Bit-exactness on native traces (first 4 seqs of the saved draw, all 4 layers x 2 heads, every token)\n")
    P_("| arm | seed | P | head-steps | y mism | state mism | vs vectorised fwd | bank-ledger mism | rescales | deaths | λ sat | extra |")
    P_("|---|---|---|---|---|---|---|---|---|---|---|---|")
    p1 = {"mismatches": 0, "head_steps": 0, "rtl_replay_mismatches": 0, "rtl_files_verified": 0,
          "mq_matrix_complete": mq_complete}
    for (a, s), r in sorted(R.items()):
        for P in EVAL_P:
            g = r["eval"][str(P)]["g2"]
            if a[0] == "C":
                mms = [g["y_mismatch_dense_vs_unbuf"], g["state_mismatch_dense_vs_unbuf"], g["y_mismatch_unbuf_vs_vectorised"], g["bank_ledger_mismatch_steps"]]
                ex = f"old-row underflow {g['uflow_nz']}, dead-drop {g['drop_nz']}"
                P_(f"| {a} | {s} | {P} | {g['head_steps']} | {mms[0]} | {mms[1]} | {mms[2]} | {mms[3]} | {g['rescales']} | {g['deaths']} | {g['sat']} | {ex} |")
            else:
                mms = [g["y_mismatch_la_vs_dense"], g["logical_state_mismatch_la_vs_dense"], g["y_mismatch_la_vs_vectorised"],
                       g["bank_ledger_mismatch_steps"], g["physical_flushed_state_mismatch"], g["E_mismatch"],
                       g.get("drain_ledger_mismatch_seqs", 0)]
                ex = f"flushed-physical mism {mms[4]}, E mism {mms[5]}, drain passes {g['drain_passes']}"
                P_(f"| {a} | {s} | {P} | {g['head_steps']} | {mms[0]} | {mms[1]} | {mms[2]} | {mms[3]} | — | — | — | {ex} |")
            p1["mismatches"] += sum(mms)
            p1["head_steps"] += g["head_steps"]
    # Live replay verification of all 4 trained seed-0 NPZs + both directed edge NPZs
    req_rtl = [
        (f"{OUT}/rtl_vectors/C128_s0_P64.npz", "dn"),
        (f"{OUT}/rtl_vectors/C128_s0_P128.npz", "dn"),
        (f"{OUT}/rtl_vectors/H128_s0_P64.npz", "gdn"),
        (f"{OUT}/rtl_vectors/H128_s0_P128.npz", "gdn"),
        (f"{OUT}/rtl_vectors/directed_dn_edge.npz", "dn"),
        (f"{OUT}/rtl_vectors/directed_gdn_edge.npz", "gdn"),
    ]
    rtl_detail = {}
    for rp, rk in req_rtl:
        if os.path.exists(rp):
            mm_cnt = replay_rtl(rp, rk)
            rtl_detail[os.path.basename(rp)] = mm_cnt
            p1["rtl_files_verified"] += 1
            p1["rtl_replay_mismatches"] += mm_cnt
        else:
            rtl_detail[os.path.basename(rp)] = "MISSING"
    p1["rtl_replay_detail"] = rtl_detail
    st_exists = os.path.exists(f"{OUT}/selftest.json")
    st = json.load(open(f"{OUT}/selftest.json")) if st_exists else {}
    dirs = st.get("directed", [])
    req_dir_pairs = {(100, STRONG), (5000, STRONG), (100, MILD), (5000, MILD)}
    got_dir_pairs = {(d.get("L"), d.get("level")) for d in dirs}
    gdns = st.get("gdn", [])
    p1["selftest_present"] = st_exists
    p1["directed_tests"] = len(dirs)
    p1["directed_complete"] = (req_dir_pairs <= got_dir_pairs)
    p1["directed_all_bit_exact"] = bool(dirs) and all(
        d["bit_exact_vec_dense_unbuf_y"] and d["bit_exact_dense_unbuf_state"] and d["bank_ledger_equal"]
        and d.get("lambda_sat", 1) == 0 for d in dirs
    )
    p1["dn_edge_cases_pass"] = bool(st.get("dn_edge_cases", {}).get("all_pass", False))
    p1["gdn_synth_tests"] = len(gdns)
    p1["gdn_synth_complete"] = (len(gdns) >= 4 and any(g.get("final_identity") and g.get("drain_beats") == [0, 0] for g in gdns))
    p1["gdn_synth_all_exact"] = bool(gdns) and all(
        g["y_vec_eq_dense"] and g["y_la_eq_dense"] and g["logical_state_la_eq_dense"]
        and g["flushed_physical_eq_dense"] and g["E_eq"] and g["ledger_eq_formula"]
        and g.get("drain_eq_formula", False) for g in gdns
    )
    clips = sum(r["eval"][str(P)]["st_b16"][l].get("sat", 0) for (a, s), r in R.items() if a[0] == "C" for P in EVAL_P for l in r["eval"][str(P)]["st_b16"])
    ovf = sum(r["eval"][str(P)]["st_la16"][l].get("ovf16", 0) for (a, s), r in R.items() if a[0] == "H" for P in EVAL_P for l in r["eval"][str(P)]["st_la16"])
    vclips = sum(r["eval"][str(P)]["st_la16"][l].get("vclip", 0) for (a, s), r in R.items() if a[0] == "H" for P in EVAL_P for l in r["eval"][str(P)]["st_la16"])
    p1.update(lambda_saturations=clips, gdn_int16_overflows=ovf, gdn_v_clips=vclips)
    expected_hs = 3 * 2 * 4 * 8 * (256 + 384)  # 122,880 trained head-steps
    p1["expected_head_steps"] = expected_hs
    p1["verdict"] = "PASS" if (
        mq_complete and p1["head_steps"] == expected_hs and p1["mismatches"] == 0
        and p1["rtl_files_verified"] == len(req_rtl) and p1["rtl_replay_mismatches"] == 0
        and st_exists and p1["directed_complete"] and p1["directed_all_bit_exact"]
        and p1["dn_edge_cases_pass"] and p1["gdn_synth_complete"] and p1["gdn_synth_all_exact"]
        and clips == 0 and ovf == 0 and vclips == 0
    ) else "FAIL"
    S["gates"]["P1"] = p1
    # ---------------------------------------------------------------- C. ledgers
    P_("\n## C. Executable bank-transaction ledgers (same 4 seqs; 16-bit rows, 8 lanes, 128-bit beats, 4 x 32-bit banks)\n")
    P_("| arm | seed | P | head-steps | R beats | W beats | drain beats | bank enables | bytes | B/head-step | multiplies | cycles (model) |")
    P_("|---|---|---|---|---|---|---|---|---|---|---|---|")
    LG = {}
    for (a, s), r in sorted(R.items()):
        for P in EVAL_P:
            g = r["eval"][str(P)]["g2"]
            P_(f"| {a} | {s} | {P} | {g['head_steps']} | {g['R_beats']:,} | {g['W_beats']:,} | {g['drain_beats']:,} | {g['bank_enables']:,} | "
               f"{g['total_bytes']:,} | {g['bytes_per_head_step']:.1f} | {g['multiplies']:,} | {g['cycles_model']:,} |")
            LG[(a, s, P)] = g
    p3 = {}
    for P in EVAL_P:
        rat = {s: LG[("H128", s, P)]["total_bytes"] / LG[("C128", s, P)]["total_bytes"] for s in seeds if ("H128", s, P) in LG and ("C128", s, P) in LG}
        pooled = (sum(LG[("H128", s, P)]["total_bytes"] for s in rat) / max(1, sum(LG[("C128", s, P)]["total_bytes"] for s in rat))) if rat else None
        p3[str(P)] = {"per_seed_ratio_LA_over_DN": rat, "pooled_ratio": pooled, "min_seed_ratio": min(rat.values()) if rat else None,
                      "n_paired_seeds": len(rat),
                      "cycle_ratio_pooled": (sum(LG[("H128", s, P)]["cycles_model"] for s in rat) / max(1, sum(LG[("C128", s, P)]["cycles_model"] for s in rat))) if rat else None}
    p3["verdict"] = "PASS" if (
        mq_complete and all(p3[str(P)]["n_paired_seeds"] == 3 for P in EVAL_P)
        and p3["64"]["pooled_ratio"] is not None and p3["64"]["pooled_ratio"] >= 2.0 and p3["64"]["min_seed_ratio"] >= 2.0
    ) else "FAIL"
    S["gates"]["P3"] = p3
    P_("\nLA/DN physical byte ratio: " + json.dumps({k: v for k, v in p3.items() if k != "verdict"}, default=float))
    # ---------------------------------------------------------------- P2
    p2 = {}
    for P in EVAL_P:
        dd = [abs(pct(R[("C128", s)]["eval"][str(P)]["b16"]) - pct(R[("C128", s)]["eval"][str(P)]["i32"])) for s in seeds if ("C128", s) in R]
        c_list = acc.get(("C128", P, "b16"), [])
        h_list = acc.get(("H128", P, "la16"), [])
        c, h = (float(np.mean(c_list)) if c_list else float("nan")), (float(np.mean(h_list)) if h_list else float("nan"))
        thr = 99.0 if P == 64 else 93.0
        p2[str(P)] = {"max_seed_abs_b16_minus_i32_pp": max(dd) if dd else None, "C128_b16_mean": c, "H128_la16_mean": h,
                      "C_minus_H_pp": c - h, "floor_pct": thr, "n_seeds_c": len(c_list), "n_seeds_h": len(h_list)}
    p2["complete_3_seeds"] = mq_complete and all(p2[str(P)]["n_seeds_c"] == 3 and p2[str(P)]["n_seeds_h"] == 3 for P in EVAL_P)
    p2["parity_ok"] = p2["complete_3_seeds"] and all(p2[str(P)]["max_seed_abs_b16_minus_i32_pp"] is not None and p2[str(P)]["max_seed_abs_b16_minus_i32_pp"] <= 0.5 for P in EVAL_P)
    p2["c_within_1p5_of_h"] = p2["complete_3_seeds"] and all(p2[str(P)]["C_minus_H_pp"] >= -1.5 for P in EVAL_P)
    p2["floors_ok"] = p2["complete_3_seeds"] and all(min(p2[str(P)]["C128_b16_mean"], p2[str(P)]["H128_la16_mean"]) >= p2[str(P)]["floor_pct"] for P in EVAL_P)
    p2["verdict"] = "PASS" if p2["parity_ok"] and p2["c_within_1p5_of_h"] and p2["floors_ok"] else "FAIL"
    S["gates"]["P2"] = p2
    # ---------------------------------------------------------------- D/E. LM
    LMR = {r["arm"]: r for r in (json.load(open(f)) for f in sorted(glob.glob(f"{OUT}/lm/eval_*.json")))}
    p4 = {"complete": False}
    if "DN4" in LMR and "int_T256" in LMR["DN4"] and "int_T2048" in LMR["DN4"]:
        r = LMR["DN4"]
        p4["complete"] = True
        P_("\n## D. FineWeb-Edu LM portability (M8A DN4, trained fresh; state recurrence swapped only)\n")
        P_("| length | rows | sim BPB | i32 BPB | i16pre BPB | B16 lazy BPB | B16−i32 ΔBPB [95% CI] | i16pre−i32 | B16/i32 argmax agree | rescale/hs | deaths/hs | λ range | e range | old-row underflow | dead-drop |")
        P_("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for tag in ("T256", "T2048"):
            a = r[f"int_{tag}"]
            sb = a["b16"]["stats"]
            d = a["b16_minus_i32"]
            sim_bpb = a["i32"]["bpb"] + a["sim_minus_i32"]["dbpb"]
            P_(f"| {tag} | {a['n_rows']} | {sim_bpb:.5f} | {a['i32']['bpb']:.5f} | {a['i16pre']['bpb']:.5f} | {a['b16']['bpb']:.5f} | "
               f"{d['dbpb']:+.5f} [{d['ci95'][0]:+.5f}, {d['ci95'][1]:+.5f}] | {a['i16pre_minus_i32']['dbpb']:+.5f} | {100 * d['argmax_agree']:.2f}% | "
               f"{a['b16']['rescale_per_head_step']:.4f} | {a['b16']['deaths_per_head_step']:.4f} | [{sb['lam_min']}, {sb['lam_max']}] | "
               f"[{sb['emin']}, {sb['emax']}] | {sb['uflow_nz']} | {sb['dead_drop_nz']} |")
            g = a["g2"]
            P_(f"\n  {tag} G2 on {g['head_steps']} native LM head-steps: y mism {g['y_mismatch_dense_vs_unbuf']}, state mism "
               f"{g['state_mismatch_dense_vs_unbuf']}, vs vectorised {g['y_mismatch_unbuf_vs_vectorised']}, bank-ledger mism "
               f"{g['bank_ledger_mismatch_steps']}; unbuffered {g['bytes_per_head_step']:.1f} B/head-step (d_k=64: 8 beats/row)\n")
            p4[tag] = {"dbpb": d["dbpb"], "ci95": d["ci95"], "i16pre_dbpb": a["i16pre_minus_i32"]["dbpb"],
                       "i16pre_clips_m9_predicate": a["i16pre"]["clip_total_m9_predicate"], "b16_lambda_sat": sb["sat"],
                       "b16_store_bound_max": sb["maxM"], "lm_g2_head_steps": g["head_steps"],
                       "lm_g2_mismatches": g["y_mismatch_dense_vs_unbuf"] + g["state_mismatch_dense_vs_unbuf"]
                       + g["y_mismatch_unbuf_vs_vectorised"] + g["bank_ledger_mismatch_steps"]}
        p4["verdict"] = "PASS" if all(
            abs(p4[t]["dbpb"]) <= 0.002 and p4[t]["b16_lambda_sat"] == 0 and p4[t]["b16_store_bound_max"] <= LIM
            and p4[t]["i16pre_clips_m9_predicate"] == 0 and p4[t]["lm_g2_mismatches"] == 0 and p4[t]["lm_g2_head_steps"] > 0
            for t in ("T256", "T2048")
        ) else "NARROW-TO-MQAR"
    else:
        p4["verdict"] = "FAIL"
    S["gates"]["P4"] = p4
    P_("\n## E. Paired suffix NLL on identical targets [1024, 2048), 16 FineWeb-Edu docs (negative = distant context helps)\n")
    P_("| arm | steps | test PPL T256 | variant | NLL full (nats) | NLL alt | full − alt (nats/token) [95% doc-bootstrap CI] | full − alt BPB [CI] | docs where full better |")
    P_("|---|---|---|---|---|---|---|---|---|")
    p5 = {}
    for a, r in sorted(LMR.items()):
        for tag, v in r["suffix"].items():
            P_(f"| {a} | {r['steps']} | {r['test_T256']['ppl']} | {tag} | {v['nll_full_nats']:.4f} | {v['nll_alt_nats']:.4f} | "
               f"{v['full_minus_alt_nats_mean']:+.4f} [{v['ci95_nats'][0]:+.4f}, {v['ci95_nats'][1]:+.4f}] | "
               f"{v['full_minus_alt_bpb']:+.4f} [{v['ci95_bpb'][0]:+.4f}, {v['ci95_bpb'][1]:+.4f}] | {v['docs_full_better']}/16 |")
            p5[f"{a}|{tag}"] = {"mean_nats": v["full_minus_alt_nats_mean"], "ci95": v["ci95_nats"],
                                "distant_context_helps": v["ci95_nats"][1] < 0}
    req_p5 = {"A4_bitnet_gdn|h256_rolling", "A4_bitnet_gdn|reset768", "DN4|h256_rolling", "DN4|reset768"}
    p5["verdict"] = "REPORTED" if (req_p5 <= set(p5.keys())) else "OPEN"
    S["gates"]["P5"] = p5
    S["lm"] = {a: {k: r.get(k) for k in ("steps", "lr", "params", "train_s", "s_per_step", "test_T256", "long", "suffix", "ckpt_sha256")} for a, r in LMR.items()}
    for a, r in LMR.items():
        for tag in ("int_T256", "int_T2048"):
            if tag in r:
                S["lm"][a][tag] = {k: v for k, v in r[tag].items() if k != "per_row_bits"}
    S["mq"]["runs"] = {f"{a}_s{s}": {"train_s": r["train_s"], "eval_s": r["eval_s"], "ckpt_sha256": r["ckpt_sha256"],
                                     "params": r["params"]} for (a, s), r in R.items()}
    S["mq"]["ledgers"] = {f"{a}_s{s}_P{P}": g for (a, s, P), g in LG.items()}
    P_("\n## F. Gates (machine summary)\n```json\n" + json.dumps(S["gates"], indent=1, default=float) + "\n```")
    jdump(S, f"{OUT}/summary.json")
    open(f"{OUT}/report_tables.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def manifest():
    """Generate manifest.json AFTER every log writer and artifact generator has exited."""
    files = sorted(p for p in glob.glob(f"{OUT}/**/*", recursive=True) if os.path.isfile(p) and not p.endswith("manifest.json"))
    man = {"tool": {"path": "tools/bench_m10b_preroute_qual.py", "sha256": sha256_file("tools/bench_m10b_preroute_qual.py")},
           "files": {p: {"sha256": sha256_file(p), "bytes": os.path.getsize(p)} for p in files},
           "checkpoints_not_committed": {}}
    for p in sorted(glob.glob(f"{OUT}/mq/train_*.json") + glob.glob(f"{OUT}/lm/train_*.json")):
        j = json.load(open(p))
        man["checkpoints_not_committed"][os.path.basename(p)[6:-5]] = j.get("ckpt_sha256")
    jdump(man, f"{OUT}/manifest.json")
    print(f"MANIFEST WRITTEN: {len(files)} files")


def verify_manifest():
    """Verify tool SHA-256, every listed file SHA-256 and byte count, and exact file coverage."""
    man = json.load(open(f"{OUT}/manifest.json"))
    bad = []
    tp = man["tool"]["path"]
    if sha256_file(tp) != man["tool"]["sha256"]:
        bad.append(f"TOOL MISMATCH: {tp}")
    disk_files = sorted(p for p in glob.glob(f"{OUT}/**/*", recursive=True) if os.path.isfile(p) and not p.endswith("manifest.json"))
    listed_files = sorted(man["files"].keys())
    if disk_files != listed_files:
        bad.append(f"FILE SET MISMATCH: extra={set(disk_files) - set(listed_files)} missing={set(listed_files) - set(disk_files)}")
    for p, meta in sorted(man["files"].items()):
        if not os.path.exists(p):
            bad.append(f"MISSING: {p}")
            continue
        if os.path.getsize(p) != meta["bytes"] or sha256_file(p) != meta["sha256"]:
            bad.append(f"HASH/SIZE MISMATCH: {p}")
    if bad:
        for b in bad:
            print("FAIL:", b)
        raise SystemExit(1)
    print(f"MANIFEST VERIFIED OK: tool + {len(listed_files)} files match SHA-256 & byte size")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in ("self-test", "mq-train", "mq-eval", "lm-pilot", "lm-train", "lm-eval", "augment-rtl", "report", "manifest", "verify-manifest"):
        ap.add_argument(f"--{f}", action="store_true")
    ap.add_argument("--arm", default="C128")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--data", default=DATA)
    a = ap.parse_args()
    if a.self_test:
        self_test(a.data)
    if a.mq_eval:
        mq_eval(a.arm, a.seed)
    if a.lm_eval:
        lm_eval(a.arm, a.data)
    if a.augment_rtl:
        augment_rtl()
    if a.report:
        report()
    if a.manifest:
        manifest()
    if a.verify_manifest:
        verify_manifest()
    if a.mq_train:
        mq_train(a.arm, a.seed, a.steps or 1500)
    if a.lm_pilot:
        lm_pilot(a.arm, a.data)
    if a.lm_train:
        lm_train(a.arm, a.data, a.steps or 4000)


if __name__ == "__main__":
    sys.exit(main())
