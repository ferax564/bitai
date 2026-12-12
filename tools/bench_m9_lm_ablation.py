#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""M9: LM quantizer ablation on the exact M8A FineWeb-Edu setup (conv4, non-ternary head, Float-DN4, BitNet-GDN).

Data / tokenizer / splits / seed-0 zero-repetition window stream / schedule / val marks: imported READ-ONLY from
tools/bench_m8a_token_survival.py (its --prep regenerates the identical corpus; self-test checks prep stats).
Conv4 + tern_topk_safe + flag-driven DN4 block: imported READ-ONLY from tools/bench_m8b_mqar_anatomy_hybrid.py.

Arms (d=256, L=4, H=4, d_k=64, V=4096 untied, T=256, B=16, N=8000 steps = 32.77M tokens):
  A1_fdn4_conv4        Float-DN4 (L2 q/k, sigmoid a/b/gate, RMSNorm, float W) + float conv4 + float ReLU^2 FFN + float head
  A2_dn4_conv4_fphead  0-mul DN4-I8R2 body + 0-mul ternary conv4 + FLOAT head on int8 pow2 input (also: int8 per-row head)
  A3_dn4_conv4_ternhead  0-mul end to end: A2 with the ternary CSD head (== M8A DN4 with shift -> ternary conv4)
  A4_bitnet_gdn        M8A FPGDN (+shift, short conv, L2 q/k, sigmoid a/b, head RMSNorm, SiLU gate) with BitNet b1.58
                       absmean-ternary W + per-token absmax int8 A (STE) on qkv/g/o + SubLN before o; ReLU^2-GLU FFN
                       (BitNet linears, SubLN before down); float emb/head/norms/a/b/conv.

Integer audit (A2, A3): exact integer forward (+,-,shifts,compares,selects,LUT; head = ternary CSD, or float / int8
weights on the int8 code) with three state modes:
  i32     int64-held Q16 state (reports max|S|)
  i16post M8A probe: int16 mantissa + per-head exponent, write, CLIP to int16, then shift down if max|M| > 2^14
  i16pre  pre-write headroom renorm: if max|M_h| + max|delta >> e_h| > 2^14 -> M_h >>= s, e_h += s BEFORE the add;
          shift back up after the write when max|M_h| << u <= 2^14 and e_h >= u. Clip counter must stay 0.

  --self-test --data D
  --sweep --arm A --lrs x,y --steps 300      (M8A cmd_sweep)
  --run --arm A --lr X|auto --steps N        train + full eval -> OUT/lm_A.json (weights -> --ckdir, not OUT)
  --eval --arm A                             re-run full eval from --ckdir weights
  --report                                   summary.json + gates G1..G4
"""
from __future__ import annotations

import argparse
import copy
import glob
import hashlib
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
import bench_m8a_token_survival as m8a  # noqa: E402  (read-only import)
import bench_m8b_mqar_anatomy_hybrid as m8b  # noqa: E402  (read-only import)

m5b, m4, r5 = m8a.m5b, m8a.m4, m8a.r5
V, D, NL, H, T_TRAIN, FRAC = m8a.V, m8a.D, m8a.NL, m8a.H, m8a.T_TRAIN, m4.FRAC
XC, FC = m8b.XC, m8b.FC
LIM16 = 1 << 14
M8A_TEST_PPL = {"FPTF": 45.82, "FPGDN": 45.87, "BITNET": 52.72, "DN4": 62.08}  # verbatim M8A baselines


# ============================================================================ arms
class CBlock(m8b.ABlock):
    """M8B ABlock with the conv4 mixer (tern_topk_safe when qk) + the I8R2 ReLU^2 MLP (LUT STE path when act)."""

    def __init__(self, d, hid, flags, conv_tern):
        super().__init__(d, hid, H, 8, *flags, mixer="conv", conv_tern=conv_tern)
        self.relu2 = True

    def forward(self, x):
        x = x + self.wo(self.qa(self.mix(self.qa(self.n1(x)))))
        if self.act:
            return x + m4.XBlock.mlp(self, x)
        return x + self.w2(F.relu(self.w1(self.n2(x))).square())


class CLM(nn.Module):
    def __init__(self, flags, head_tern, hid=3 * D // 2):
        super().__init__()
        act = bool(flags[2])
        self.pattern, self.q8on, self.relu2, self.cfg = "CCCC", act, True, XC
        self.zero_mul = all(flags) and head_tern
        self.emb = nn.Embedding(V, D)
        nn.init.normal_(self.emb.weight, std=D ** -0.5)
        self.blocks = nn.ModuleList([CBlock(D, hid, flags, conv_tern=bool(flags[3])) for _ in range(NL)])
        self.nf = r5.Norm(D, XC if act else FC)
        self.head = m8b.Lin(D, V, head_tern)

    def forward(self, x):
        h = self.emb(x)
        for b in self.blocks:
            h = b(h)
        h = self.nf(h)
        return self.head(m4.q8(h) if self.q8on else h)


QL = lambda i, o: m5b.QLinear(i, o, True)  # BitNet b1.58: absmean ternary W + per-token absmax int8 A, STE


class BGDN(nn.Module):
    """m4.FPGDN with BitNet linears on qkv / g / o and SubLN before o (alpha/beta/conv/head-norm stay float)."""

    def __init__(self, d, H):
        super().__init__()
        self.H, self.dk = H, d // H
        self.qkv, self.g, self.o = QL(d, 3 * d), QL(d, d), QL(d, d)
        self.a, self.b = nn.Linear(d, H), nn.Linear(d, H)
        nn.init.constant_(self.a.bias, 3.0)
        self.conv = nn.Parameter(torch.randn(3 * d, 1, 4) * 0.02)
        self.conv.data[:, 0, -1] += 1.0
        self.nw = nn.Parameter(torch.ones(self.dk))
        self.sa = m4.RMS(d)

    def forward(self, x):
        B, T, d = x.shape
        y = F.conv1d(F.pad(self.qkv(x).transpose(1, 2), (3, 0)), self.conv, groups=3 * d)
        q, k, v = (t.reshape(B, self.H, self.dk, T).transpose(-1, -2) for t in F.silu(y).split(d, 1))
        o = m4.gdr_chunk(F.normalize(q, dim=-1), F.normalize(k, dim=-1), v,
                         F.logsigmoid(self.a(x)).transpose(1, 2), torch.sigmoid(self.b(x)).transpose(1, 2))
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-6) * self.nw
        return self.o(self.sa(o.transpose(1, 2).reshape(B, T, d) * F.silu(self.g(x))))


class BGDNBlock(nn.Module):
    def __init__(self, d, hid):
        super().__init__()
        self.n1, self.n2 = m4.RMS(d), m4.RMS(d)
        self.mixer = BGDN(d, H)
        self.gu, self.dn, self.sf = QL(d, 2 * hid), QL(hid, d), m4.RMS(hid)

    def forward(self, x):
        x = x + self.mixer(m4.tshift(self.n1(x)))
        g, u = self.gu(self.n2(x)).chunk(2, -1)
        return x + self.dn(self.sf(F.relu(g).square() * u))


class BGDNLM(nn.Module):
    def __init__(self, hid=252):
        super().__init__()
        self.pattern = "BITGDNx4"
        self.emb = nn.Embedding(V, D)
        nn.init.normal_(self.emb.weight, std=D ** -0.5)
        self.blocks = nn.ModuleList([BGDNBlock(D, hid) for _ in range(NL)])
        self.nf, self.head = m4.RMS(D), nn.Linear(D, V, bias=False)

    def forward(self, x):
        h = self.emb(x)
        for b in self.blocks:
            h = b(h)
        return self.head(self.nf(h))


ARMS = {"A1_fdn4_conv4": lambda: CLM((0, 0, 0, 0), False),
        "A2_dn4_conv4_fphead": lambda: CLM((1, 1, 1, 1), False),
        "A3_dn4_conv4_ternhead": lambda: CLM((1, 1, 1, 1), True),
        "A4_bitnet_gdn": lambda: BGDNLM()}
INT_ARMS = ("A2_dn4_conv4_fphead", "A3_dn4_conv4_ternhead")
m8a.ARMS.update(ARMS)  # runtime registration so m8a.build / cmd_sweep / pick_lr drive these arms unchanged
m8a.DEFAULT_LR["A3_dn4_conv4_ternhead"] = 3e-3  # == M8A DN4 pick, not re-swept (spec)
build = m8a.build


# ============================================================================ integer forward (A2/A3 body)
def export(m):
    W = m8b.export(m)  # m4.export_v2 + ternary conv taps
    hw = m.head.weight.detach().double().numpy()
    sc = np.abs(hw).max(1, keepdims=True) / 127.0
    W["head_f"], W["head_i8"], W["head_i8_scale"] = hw, np.round(hw / sc), sc
    return W


def int_body(W, X, ops, st, state="i32", lim=LIM16):
    """Integer body; returns the int8 pow2 head input (xq, sh). Conv blocks (Bk['conv']) or M4 shift (conv None)."""
    d, rs = W["d"], ops.rshift
    two = np.int64(2 << FRAC)
    Q = m4.q8i

    def L(xs, Lw):
        x, sh = xs
        y = ops.csd(ops.tern(x, Lw["P"], Lw["N"]), Lw["sc"][0] + sh, Lw["sc"][1], Lw["sc"][2] + sh)
        return y if Lw["b"] is None else y + Lw["b"]

    def gate(g, y):
        j = sum((g <= t).astype(np.int64) for t in m4.GTHR)
        return np.where(j <= 3, rs(y, np.minimum(j, 3)), 0)

    h = ops.chk(W["emb"][X])
    n, T, _ = h.shape
    for li, Bk in enumerate(W["blocks"]):
        hn = ops.norm(h, Bk["n1"], True, d)
        xs = Q(m4.tshift_i(hn) if Bk.get("conv") is None else hn)
        Hh, K, dk = Bk["H"], Bk["K"], Bk["dk"]
        mm = int(round(math.log2(K)))
        qr, kr, vr = L(xs, Bk["wq"]), L(xs, Bk["wk"]), L(xs, Bk["wv"])
        if Bk.get("conv") is not None:
            qr, kr, vr = np.split(ops.chk(m8b.conv_i(np.concatenate([qr, kr, vr], -1), Bk["conv"])), 3, -1)
        qr, kr = qr.reshape(n, T, Hh, dk), kr.reshape(n, T, Hh, dk)
        v = np.clip(vr, -two, two).reshape(n, T, Hh, dk)
        fa, fb, g = L(xs, Bk["wa"]), L(xs, Bk["wb"]), L(xs, Bk["wg"])
        ki, ks = m4.topk_i(kr, K)
        qi, qs = m4.topk_i(qr, K)
        di = sum((fa >= t).astype(np.int64) for t in m4.DTHR)
        k1, k2 = m4.DK1[di], m4.DK2[di]
        bj = sum((fb <= t).astype(np.int64) for t in m4.BTHR)
        S = np.zeros((n, Hh, dk, dk), dtype=np.int64)
        e = np.zeros((n, Hh, 1, 1), dtype=np.int64)
        y = np.empty((n, T, Hh, dk), dtype=np.int64)
        smax = emax = clip = pre_shifts = 0
        for t in range(T):
            a1, a2 = k1[:, t, :, None, None], k2[:, t, :, None, None]
            S = S - np.where(a1 > 0, rs(S, a1), 0) - np.where(a2 > 0, rs(S, a2), 0)
            ix = np.broadcast_to(ki[:, t][..., None], (n, Hh, K, dk))
            sgn = ks[:, t][..., None]
            rows = np.take_along_axis(S, ix, 2)
            acc = np.where(sgn > 0, rows, -rows).sum(2)
            vold = rs(acc, mm) if state == "i32" else ops.shift(acc, e[..., 0] - mm)
            err = v[:, t] - vold
            dl = np.where((bj[:, t] >= 5)[..., None], 0, rs(err, bj[:, t][..., None]))[:, :, None, :]  # true Q16
            if state == "i16pre":  # headroom check BEFORE the add: compare + shift only
                need = np.abs(S).max((2, 3), keepdims=True) + np.abs(rs(dl, e)).max((2, 3), keepdims=True)
                s = sum((need > (np.int64(lim) << i)).astype(np.int64) for i in range(62 - int(lim).bit_length()))
                if s.any():
                    S, e = rs(S, s), e + s
                    rows = np.take_along_axis(S, ix, 2)
                    pre_shifts += int(s.sum())
            if state != "i32":
                dl = rs(dl, e)  # align the update to the head exponent
            new = rows + np.where(sgn > 0, dl, -dl)
            if state != "i32" and lim < 32768:  # lim >= 2^15 only in the self-test equivalence check
                clip += int((np.abs(new) > 32767).sum())
                new = np.clip(new, -32768, 32767)  # saturating int16 store
            np.put_along_axis(S, ix, new, 2)
            if state == "i16post":  # M8A probe: shift down after the write, never back up
                mx = np.abs(S).max((2, 3), keepdims=True)
                s = sum((mx > (np.int64(lim) << i)).astype(np.int64) for i in range(17))
                S, e = rs(S, s), e + s
            elif state == "i16pre":  # re-normalise up (keeps |M| <= lim)
                mx = np.abs(S).max((2, 3), keepdims=True)
                u = sum(((np.left_shift(mx, i) <= lim) & (e >= i)).astype(np.int64) for i in range(1, 40))
                S, e = np.left_shift(S, u), e - u
            if state != "i32":
                emax = max(emax, int(e.max()))
            qx = np.broadcast_to(qi[:, t][..., None], (n, Hh, K, dk))
            qrow = np.take_along_axis(S, qx, 2)
            acc = np.where(qs[:, t][..., None] > 0, qrow, -qrow).sum(2)
            y[:, t] = rs(acc, mm) if state == "i32" else ops.shift(acc, e[..., 0] - mm)
            smax = max(smax, int(np.abs(S).max()))
        for k, val in (("maxS", smax), ("maxE", emax)):
            st[f"L{li}_{k}"] = max(st.get(f"L{li}_{k}", 0), val)
        for k, val in (("clip", clip), ("preshift", pre_shifts)):
            st[f"L{li}_{k}"] = st.get(f"L{li}_{k}", 0) + val
        o = gate(g, y.reshape(n, T, d))
        h = ops.chk(h + L(Q(o), Bk["wo"]))
        z = np.maximum(L(Q(ops.norm(h, Bk["n2"], True, d)), Bk["w1"]), 0)
        zq, shz = Q(z)
        q2, s2 = Q(m4.SQ_LUT[zq])  # zero-multiply square: LUT on the int8 code
        h = ops.chk(h + L((q2, s2 + 2 * shz - FRAC), Bk["w2"]))
    return Q(ops.norm(h, W["nf"], True, d))


def heads(W, xs, ops, kinds):
    """Real-valued logits per head kind from the int8 head input (xq, sh). Float64 BLAS is exact for int8 x int8."""
    xq, sh = xs
    out = {}
    for k in kinds:
        if k == "tern":
            e1, s, e2 = W["head"]["sc"]
            out[k] = ops.csd(ops.tern(xq, W["head"]["P"], W["head"]["N"]), e1 + sh, s, e2 + sh) / 2 ** FRAC
        elif k == "fp":
            out[k] = (xq.astype(np.float64) @ W["head_f"].T) * 2.0 ** (sh - FRAC)
        else:  # int8 per-row weights: exact int32 dot, one per-row rescale
            out[k] = (xq.astype(np.float64) @ W["head_i8"].T) * W["head_i8_scale"][:, 0] * 2.0 ** (sh - FRAC)
    return out


def int_audit(m, X, Y, tl, bs, kinds, sims):
    """sims: {kind: float model whose logits are the STE reference for that head}."""
    W, ch, r = export(m), tl[Y].sum(), {}
    sim_bits = {k: 0.0 for k in kinds}
    for s in range(0, len(X), bs):
        with torch.no_grad():
            for k in kinds:
                sim_bits[k] += r5.nll_bits(sims[k](torch.from_numpy(X[s:s + bs])).double().numpy(), Y[s:s + bs])
    for k in kinds:
        r[f"sim_bpb_{k}"] = round(sim_bits[k] / ch, 5)
    for state in ("i32", "i16post", "i16pre"):
        ops, st, bits, agree, t = m4.Ops8(), {}, {k: 0.0 for k in kinds}, 0, time.time()
        for s in range(0, len(X), bs):
            lg = heads(W, int_body(W, X[s:s + bs], ops, st, state), ops, kinds)
            for k in kinds:
                bits[k] += r5.nll_bits(lg[k], Y[s:s + bs])
            with torch.no_grad():
                agree += int((lg[kinds[0]].argmax(-1) == sims[kinds[0]](torch.from_numpy(X[s:s + bs])).numpy().argmax(-1)).sum())
        q = {f"bpb_{k}": round(bits[k] / ch, 5) for k in kinds}
        q.update({f"minus_sim_bpb_{k}": round((bits[k] - sim_bits[k]) / ch, 5) for k in kinds})
        q.update(argmax_agree_vs_sim=round(agree / Y.size, 5), int_max_abs=ops.maxabs, int32_safe=ops.maxabs < 2 ** 31,
                 eval_s=round(time.time() - t, 1), **st)
        q["clip_total"] = sum(st.get(f"L{i}_clip", 0) for i in range(NL))
        q["maxS_all"] = max(st[f"L{i}_maxS"] for i in range(NL))
        r[state] = q
    for state in ("i16post", "i16pre"):
        for k in kinds:
            r[state][f"minus_i32_bpb_{k}"] = round(r[state][f"bpb_{k}"] - r["i32"][f"bpb_{k}"], 5)
    r["state_writes_total"] = int(len(X) * X.shape[1] * NL * H * 8 * (D // H))  # K rows x d_k per head per token
    return r


def int8_head_copy(m):
    c = copy.deepcopy(m)
    w = c.head.weight.data
    sc = w.abs().amax(1, keepdim=True) / 127.0
    w.copy_(torch.round(w / sc) * sc)
    return c


# ============================================================================ eval / run
def full_eval(m, arm, dat):
    tl, r, t = dat["toklen"], {}, time.time()
    Xt, Yt = m5b.windows(dat["test"], T_TRAIN)
    for split in ("val", "test"):
        X, Y = m5b.windows(dat[split], T_TRAIN)
        r[f"{split}_T256"] = m8a.evaluate(m, X, Y, tl)
    r["long"] = m8a.long_eval(m, dat["long_test"], tl)
    if arm == "A2_dn4_conv4_fphead":
        m8 = int8_head_copy(m).eval()
        r["int8head_test_T256"] = m8a.evaluate(m8, Xt, Yt, tl)
        r["int8head_long"] = m8a.long_eval(m8, dat["long_test"], tl)
        r["int8head_minus_fp_test_bpb"] = round(r["int8head_test_T256"]["bpb"] - r["test_T256"]["bpb"], 4)
    r["float_eval_s"] = round(time.time() - t, 1)
    if arm in INT_ARMS:
        m.eval()
        kinds, sims = (("tern",), {"tern": m}) if arm == "A3_dn4_conv4_ternhead" else (("fp", "i8"), {"fp": m, "i8": m8})
        L = dat["long_test"][:m8a.N_LONG_SPEC]
        r["int_test_T256"] = int_audit(m, Xt, Yt, tl, 16, kinds, sims)
        r["int_long_T2048_4win"] = int_audit(m, L[:, :-1], L[:, 1:], tl, 2, kinds, sims)
    return r


def cmd_run(arm, data, lr, steps, seed, out, ckdir, eval_only=False):
    lr = m8a.pick_lr(arm, out) if lr == "auto" else float(lr)
    dat = m8a.load(data)
    m = build(arm, seed)
    os.makedirs(out, exist_ok=True)
    os.makedirs(ckdir, exist_ok=True)
    if eval_only:
        m.load_state_dict(torch.load(f"{ckdir}/lm_{arm}.pt", weights_only=True))
        r = json.load(open(f"{out}/traj_{arm}.json"))
    else:
        dt, curve, traj = m8a.train(m, dat, steps, lr, seed, ckpt=True)
        r = {"arm": arm, "seed": seed, "steps": steps, "B": m8a.B, "T": T_TRAIN, "train_tokens": steps * m8a.B * T_TRAIN,
             "lr": lr, "params": m8a.nparams(m), "tokens_per_param": round(steps * m8a.B * T_TRAIN / m8a.nparams(m), 2),
             "pattern": m.pattern, "train_s": round(dt, 1), "s_per_step": round(dt / steps, 3), "curve": curve,
             "trajectory": traj, "torch": torch.__version__, "threads": torch.get_num_threads()}
        torch.save(m.state_dict(), f"{ckdir}/lm_{arm}.pt")  # outside results/: weights are not synced
        json.dump(r, open(f"{out}/traj_{arm}.json", "w"), indent=1)
    m.eval()
    r.update(full_eval(m, arm, dat))
    json.dump(r, open(f"{out}/lm_{arm}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in r.items() if k not in ("curve", "trajectory")}), flush=True)


# ============================================================================ self test
def self_test(data, m8a_prep):
    dat = m8a.load(data)
    tl = dat["toklen"]
    mine, ref = json.load(open(f"{data}/prep.json")), json.load(open(m8a_prep))
    for k in ("val", "test", "long_test", "train"):
        assert mine[k] == ref[k], (k, mine[k], ref[k])
    assert mine["bytes"] == ref["bytes"] and mine["tok_train_bytes"] == ref["tok_train_bytes"]
    assert dat["val"].size == 50_000 and dat["test"].size == 50_000 and dat["long_test"].shape == (16, 2049)
    hs = {k: hashlib.sha256(dat[k].astype(np.uint16).tobytes()).hexdigest()[:16] for k in ("val", "test", "long_test", "train")}
    hs["bpe4096.json"] = hashlib.sha256(open(f"{data}/bpe4096.json", "rb").read()).hexdigest()[:16]
    print(f"ok  corpus == M8A prep.json (token + byte counts of val/test/long/train, fetch bytes, tokenizer bytes); sha256 {hs}")
    P = {a: m8a.nparams(build(a, 0)) for a in ARMS}
    allp = {**P, "M8A_DN4": 4_204_832, "M8A_FPGDN": 4_205_088, "M8A_BITNET": 4_207_200, "M8A_FPTF": 4_204_800}
    lo, hi = min(allp.values()), max(allp.values())
    assert hi / lo <= 1.03, allp
    print(f"ok  param match within {100 * (hi / lo - 1):.3f}% (incl. M8A arms): {P}")
    x = torch.from_numpy(dat["val"][:2 * 64].reshape(2, 64))
    for a in ARMS:
        m = build(a, 1).eval()
        with torch.no_grad():
            y0 = m(x)
            x2 = x.clone()
            x2[:, 41:] = (x2[:, 41:] + 7) % V
            y1 = m(x2)
        assert torch.allclose(y0[:, :41], y1[:, :41], atol=1e-5) and not torch.allclose(y0[:, 41:], y1[:, 41:]), a
    print("ok  causality: perturbing tokens >= 41 leaves logits <= 40 unchanged for all 4 arms")
    st = m8a.window_order(len(dat["train"]), 8000, 0)
    assert len(np.unique(st)) == st.size and np.all(np.diff(np.sort(st)) >= T_TRAIN) and st.size == 8000 * 16
    print("ok  8000-step seed-0 window stream: 128,000 non-overlapping windows, each used once")
    # integer path 1: my int_body (+ternary head, conv None -> shift) == M4 int_forward_v2 bit-exact on M8A DN4
    dn = m8a.build("DN4", 2).eval()
    for blk in dn.blocks:
        blk.wb.bias.data.fill_(3.0)  # big writes so the state is exercised
    Wd = m4.export_v2(dn)
    Xs = dat["val"][:4 * 64].reshape(4, 64)
    ref = m4.int_forward_v2(Wd, Xs, m4.Ops8(), {})
    ops = m4.Ops8()
    mine = heads(Wd, int_body(Wd, Xs, ops, {}, "i32"), ops, ("tern",))["tern"] * 2 ** FRAC
    assert np.array_equal(ref, mine.astype(np.int64)), np.abs(ref - mine).max()
    print("ok  int_body(i32)+ternary head == M4 int_forward_v2 bit-exact on M8A DN4 (shift, ReLU^2 LUT MLP)")
    # integer path 2: conv arms. i16pre with lim=2^60 == i32 bit-exact; real lim: 0 clips; int vs STE sim
    X, Y = m5b.windows(dat["val"], 64, nmax=8)
    for a in INT_ARMS:
        m = build(a, 1).eval()
        for blk in m.blocks:
            blk.wb.bias.data.fill_(3.0)
        W = export(m)
        o1, o2 = m4.Ops8(), m4.Ops8()
        b32 = int_body(W, X[:4], o1, {}, "i32")
        bbig = int_body(W, X[:4], o2, {}, "i16pre", lim=1 << 60)
        assert all(np.array_equal(p, q) for p, q in zip(b32, bbig)), a
        kinds, sims = (("tern",), {"tern": m}) if a.startswith("A3") else (("fp", "i8"), {"fp": m, "i8": int8_head_copy(m).eval()})
        r = int_audit(m, X, Y, tl, 4, kinds, sims)
        k0 = kinds[0]
        print(f"ok  {a} random init: i16pre(lim=inf)==i32 bit-exact; int-sim BPB {r['i32'][f'minus_sim_bpb_{k0}']:+.5f}, "
              f"i16pre-i32 {r['i16pre'][f'minus_i32_bpb_{k0}']:+.5f} clips {r['i16pre']['clip_total']}, "
              f"i16post clips {r['i16post']['clip_total']}, max|S| i32 {r['i32']['maxS_all']}")
        assert r["i16pre"]["clip_total"] == 0, r["i16pre"]
    print("SELF-TEST PASS")


# ============================================================================ report / gates
def rel(a, b):
    return round(100 * (a / b - 1), 2)


def report(out, data, m8a_summary):
    R = {r["arm"]: r for r in (json.load(open(f)) for f in sorted(glob.glob(f"{out}/lm_*.json")))}
    S = {"m8a_test_ppl": M8A_TEST_PPL, "arms": {}, "gates": {}}
    for a, r in R.items():
        S["arms"][a] = {k: r.get(k) for k in ("params", "lr", "steps", "train_tokens", "tokens_per_param", "train_s", "s_per_step",
                                              "val_T256", "test_T256", "long", "trajectory", "int8head_test_T256",
                                              "int8head_long", "int8head_minus_fp_test_bpb", "int_test_T256", "int_long_T2048_4win")
                        if k in r}
    print("| arm | params | lr | s/step | val PPL | test BPB | test PPL | vs FPGDN 45.87 | vs BITNET 52.72 | vs DN4 62.08 | extrap all16 | extrap spec4 |")
    for a, r in R.items():
        p = r["test_T256"]["ppl"]
        ex = {t: round(100 * (r["long"][t]["ppl_ratio_last_over_first"] - 1), 2) for t in ("all16", "spec4")}
        print(f"| {a} | {r['params']:,} | {r['lr']:g} | {r['s_per_step']} | {r['val_T256']['ppl']} | {r['test_T256']['bpb']} | {p} | "
              f"{rel(p, 45.87):+} % | {rel(p, 52.72):+} % | {rel(p, 62.08):+} % | {ex['all16']:+} % | {ex['spec4']:+} % |")
    # trajectory vs M8A
    m8 = {}
    if os.path.exists(m8a_summary):
        m8 = {row["tokens"]: row for row in json.load(open(m8a_summary))["trajectory_table"]}
    tj = {a: {p["mark"]: p["ppl"] for p in R[a]["trajectory"]} for a in R}
    marks = sorted(set().union(*(set(v) for v in tj.values())))
    S["trajectory_table"] = [{"tokens": t, **{a: tj[a].get(t) for a in R},
                              **{f"M8A_{k}": m8.get(t, {}).get(k) for k in ("FPTF", "FPGDN", "BITNET", "DN4")}} for t in marks]
    print("\n| tokens | " + " | ".join(R) + " | M8A FPTF | M8A FPGDN | M8A BITNET | M8A DN4 |")
    for row in S["trajectory_table"]:
        print(f"| {row['tokens']:,} | " + " | ".join(str(row[a]) for a in R) + " | "
              + " | ".join(str(row[f"M8A_{k}"]) for k in ("FPTF", "FPGDN", "BITNET", "DN4")) + " |")
    tp = {a: R[a]["test_T256"]["ppl"] for a in R}
    if "A2_dn4_conv4_fphead" in tp:
        p = tp["A2_dn4_conv4_fphead"]
        S["gates"]["G1"] = {"A2_test_ppl": p, "vs_FPGDN_pct": rel(p, 45.87), "vs_BITNET_pct": rel(p, 52.72),
                            "verdict": "PASS" if p <= 50.5 and p < 52.72 else ("KILL" if p > 52.72 else "NO PASS / NO KILL (50.5 < A2 <= 52.72)")}
    if all(a in tp for a in ("A1_fdn4_conv4", "A2_dn4_conv4_fphead", "A3_dn4_conv4_ternhead")):
        chain = [("FPGDN (M8A)", 45.87), ("A1 Float-DN4+conv4", tp["A1_fdn4_conv4"]), ("A2 0-mul body + FP head", tp["A2_dn4_conv4_fphead"]),
                 ("A3 0-mul body + ternary head", tp["A3_dn4_conv4_ternhead"]), ("DN4 (M8A, shift, ternary head)", 62.08)]
        names = ["architecture/FFN (FPGDN->A1)", "0-mul body quantization (A1->A2)", "ternary lm_head (A2->A3)", "missing 0-mul conv4 (A3->DN4)"]
        S["gates"]["G2"] = {"chain": chain, "steps": [{"step": n, "d_ppl": round(b[1] - a[1], 2), "pct_of_prev": rel(b[1], a[1]),
                                                       "share_of_total_gap_pct": round(100 * (b[1] - a[1]) / (62.08 - 45.87), 1)}
                                                      for n, a, b in zip(names, chain, chain[1:])],
                            "A2_int8_head_minus_fp_test_bpb": R["A2_dn4_conv4_fphead"].get("int8head_minus_fp_test_bpb"),
                            "A2_int8_head_test_ppl": R["A2_dn4_conv4_fphead"].get("int8head_test_T256", {}).get("ppl")}
    if "A4_bitnet_gdn" in tp:
        r = R["A4_bitnet_gdn"]
        ex = round(100 * (r["long"]["all16"]["ppl_ratio_last_over_first"] - 1), 2)
        S["gates"]["G3"] = {"A4_test_ppl": tp["A4_bitnet_gdn"], "vs_BITNET_pct": rel(tp["A4_bitnet_gdn"], 52.72),
                            "extrap_all16_pct": ex,
                            "extrap_spec4_pct": round(100 * (r["long"]["spec4"]["ppl_ratio_last_over_first"] - 1), 2),
                            "verdict": "PASS" if tp["A4_bitnet_gdn"] <= 52.72 and ex <= 5 else "FAIL"}
    g4 = {}
    for a in INT_ARMS:
        if a not in R or "int_test_T256" not in R[a]:
            continue
        k = "tern" if a.startswith("A3") else "fp"
        i1, i2 = R[a]["int_test_T256"], R[a]["int_long_T2048_4win"]
        d1, d2 = i1["i16pre"][f"minus_i32_bpb_{k}"], i2["i16pre"][f"minus_i32_bpb_{k}"]
        clips = i1["i16pre"]["clip_total"] + i2["i16pre"]["clip_total"]
        g4[a] = {"head": k, "i16pre_clips": clips, "i16pre_minus_i32_bpb_T256": d1, "i16pre_minus_i32_bpb_T2048": d2,
                 "i16post_clips_T256": i1["i16post"]["clip_total"], "i16post_clips_T2048": i2["i16post"]["clip_total"],
                 "i16post_minus_i32_bpb_T256": i1["i16post"][f"minus_i32_bpb_{k}"],
                 "i16post_minus_i32_bpb_T2048": i2["i16post"][f"minus_i32_bpb_{k}"],
                 "i32_minus_sim_bpb_T256": i1["i32"][f"minus_sim_bpb_{k}"], "i32_minus_sim_bpb_T2048": i2["i32"][f"minus_sim_bpb_{k}"],
                 "verdict": "PASS" if clips == 0 and max(abs(d1), abs(d2)) <= 0.002 else "FAIL"}
    if g4:
        S["gates"]["G4"] = g4
    print("\n" + json.dumps(S["gates"], indent=1))
    json.dump(S, open(f"{out}/summary.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in ("self-test", "sweep", "run", "eval", "report"):
        ap.add_argument(f"--{f}", action="store_true")
    ap.add_argument("--data", default=os.path.expanduser("~/m9_data"))
    ap.add_argument("--out", default="results/m9_lm_ablation")
    ap.add_argument("--ckdir", default=os.path.expanduser("~/m9_ckpt"))
    ap.add_argument("--m8a", default="results/m8a_token_survival")
    ap.add_argument("--arm", default="A3_dn4_conv4_ternhead")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", default="auto")
    ap.add_argument("--lrs", default="3e-3")
    a = ap.parse_args()
    if a.self_test:
        self_test(a.data, f"{a.m8a}/prep.json")
    if a.sweep:
        m8a.cmd_sweep(a.arm, a.data, [float(v) for v in a.lrs.split(",")], a.steps, a.out)
    if a.run or a.eval:
        cmd_run(a.arm, a.data, a.lr, a.steps, a.seed, a.out, a.ckdir, eval_only=a.eval)
    if a.report:
        report(a.out, a.data, f"{a.m8a}/summary.json")


if __name__ == "__main__":
    sys.exit(main())
