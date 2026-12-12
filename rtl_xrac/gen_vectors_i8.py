#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Milestone 5A golden-vector generator for the xrac_tile_i8 (int8 pow2 activation) co-simulation.

Loads a REAL trained text8 checkpoint of arm "I8" (tools/bench_m4_int8_shift_deltanet.py, d=192, 4 layers,
hid=384, per-token pow2 int8 quantizer before every ternary projection), imported read-only, and writes
into --out:

  model.bin          int32 stream: emb, per-block fixA gains, ternary weights + fixC CSD scales + Q16 biases,
                     final norm, head (same layout as gen_vectors.py minus the INT8-tile latent weights)
  tokens.bin / targets.bin   uint8 val windows (text8[90M:90.05M], T=256, the reference val set)
  golden_logits.bin  int32 Q16 logits of the reference int_forward_v2 for EVERY val token
  golden_taps.bin    int32, 17 taps per layer (incl. the three int8 vectors) + final norm, final int8
                     vector, logits, for the first --tap-windows windows, token-major
  meta.json          widths certificate + reference int BPB

Certifies (asserts) on all 49,920 tokens: ternary accumulator < 2^23 (tern_lane_i8 is 24-bit), int8
inputs in [-127, 127], qmax < 2^31 and qsh <= 25 (5-bit), every CSD term < 2^32 (33-bit), every Q16 value
< 2^31, MV_OUT shift amounts inside the RTL 9-bit / 6-bit left-shift range; and that the tapped
re-implementation equals the reference int_forward_v2 bit-for-bit. The fixR / gate constants are the
model-independent tables already in gen/xrac_consts.svh (checked, not rewritten).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--tools", required=True, help="dir with bench_m4_int8_shift_deltanet.py + bench_r5_m3_ablation.py")
ap.add_argument("--ckpt", required=True)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "vec_i8"))
ap.add_argument("--tap-windows", type=int, default=4)
ap.add_argument("--expect-bpb", type=float, default=None, help="int BPB recorded by the training run")
a = ap.parse_args()
sys.path.insert(0, a.tools)
import bench_m4_int8_shift_deltanet as M4  # noqa: E402  (read-only reference)

R = M4.r5
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(a.out, exist_ok=True)
FRAC = R.FRAC
TWO = 2 << FRAC
I31, B33 = 1 << 31, 1 << 32

# ------------------------------------------------------------------ model
m = M4.build("I8", "lm", a.seed)
m.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True))
m.eval()
assert isinstance(m, M4.LMv2) and m.pattern == "XXXX" and m.q8on and not m.relu2
W = M4.export_v2(m)
d, nl = W["d"], len(W["blocks"])
hid = W["blocks"][0]["w1"]["P"].shape[1]
assert d == 192 and hid == 384

# ------------------------------------------------------------------ RTL constants: identical tables as M2
kthr = [int(round(t * 2**FRAC)) for t in R.REC_THR]
gthr = [int(round(-t * 2**FRAC)) for t in R.thr_k(0, 4)]
RK1 = [k1 for _, k1, _ in R.REC_LV]
RK2 = [k2 for _, _, k2 in R.REC_LV]
assert kthr == [int(v) for v in M4.KTHR] and gthr == [int(v) for v in M4.GTHR]


def packed(name, vals, w):
    hexs = ", ".join(f"{w}'h{(v & ((1 << w) - 1)):0{(w + 3) // 4}x}" for v in reversed(vals))
    return f"localparam logic [{w * len(vals) - 1}:0] {name} = {{{hexs}}};\n"


want = (f"localparam logic signed [31:0] TWO_Q16 = 32'sd{TWO};\n" + packed("REC_THR", kthr, 32)
        + packed("GATE_THR", gthr, 32) + packed("REC_K1", RK1, 4) + packed("REC_K2", RK2, 4))
have = open(os.path.join(HERE, "gen", "xrac_consts.svh")).read()
assert want in have, "gen/xrac_consts.svh differs from the I8 model's fixR/gate tables"

# ------------------------------------------------------------------ model.bin
LINS = ("wf", "wc", "wg", "wo", "w1", "w2")


def tern_of(L):
    return (L["P"] - L["N"]).astype(np.int64)  # [in][out] in {-1,0,1}


buf = [np.array([d, hid, nl, 256], dtype=np.int64), W["emb"].reshape(-1)]


def put_gain(G):
    for v in G:
        v = np.asarray(v, dtype=np.int64).reshape(-1)
        assert v.min() >= -128 and v.max() <= 127
        buf.append(v)


def put_lin(L):
    t = tern_of(L)
    e1, s, e2 = L["sc"]
    assert -128 <= e2 <= 127 and -128 <= e1 <= 127 and s in (-1, 0, 1)
    buf.append(np.array([t.shape[0], t.shape[1], e1, s, e2, 0 if L["b"] is None else 1], dtype=np.int64))
    buf.append(t.reshape(-1))
    if L["b"] is not None:
        buf.append(L["b"].astype(np.int64))


for Bk in W["blocks"]:
    put_gain(Bk["n1"]); put_gain(Bk["n2"])
    for k in LINS:
        put_lin(Bk[k])
put_gain(W["nf"])
put_lin(W["head"])
allv = np.concatenate(buf)
assert np.abs(allv).max() < I31
allv.astype("<i4").tofile(os.path.join(a.out, "model.bin"))


# ------------------------------------------------------------------ tapped int forward with RTL-width certification
class Cert:
    def __init__(self):
        self.mx = {}

    def __call__(self, name, x, lim):
        v = int(np.abs(x).max()) if np.size(x) else 0
        self.mx[name] = max(self.mx.get(name, 0), v)
        assert v < lim, (name, v, lim)
        return x


cert = Cert()
ops = R.IntOps()
rshift, shift = R.IntOps.rshift, ops.shift


def csd(x, e1, s, e2, tag):
    t1 = cert(tag + ".t1", shift(x, e1), B33)
    t2 = cert(tag + ".t2", shift(x, e2), B33)
    return t1 + np.where(s > 0, t2, np.where(s < 0, -t2, 0))


def q8(x, tag):
    cert(tag + ".qmax", np.abs(x).max(-1), I31)
    xq, sh = M4.q8i(x)
    cert(tag + ".qsh", sh, 26)                          # RTL qsh is 5 bits, priority encoder i = 0..24
    assert np.abs(xq).max() <= 127
    return xq, sh


def lin(xs, L, tag):
    x, sh = xs
    assert np.abs(x).max() <= 127
    acc = cert(tag + ".acc", np.rint(x.astype(np.float64) @ tern_of(L).astype(np.float64)).astype(np.int64), 1 << 23)
    e1, s, e2 = L["sc"]
    E1, E2 = e1 + sh, e2 + sh
    E = np.concatenate([E1, E2], -1)
    assert E.min() >= -256 and E.max() + 1 <= 63, (tag, int(E.min()), int(E.max()))   # 9-bit signed; bshq t[5:0]
    cert(tag + ".shamt", E, 257)
    y = csd(acc, E1, s, E2, tag)
    y = y if L["b"] is None else y + L["b"]
    return cert(tag, y, I31)


def norm(x, G, tag):
    tot = cert(tag + ".l1", np.abs(x).sum(-1, keepdims=True), 1 << 40)
    s = np.maximum(np.right_shift(tot, 8), 1)
    cert(tag + ".s", s, 1 << 32)
    e = ops.floor_log2(s) - FRAC
    sh1, sh2 = G[0][None] - e, G[2][None] - e
    assert int(np.concatenate([sh1, sh2], -1).max()) <= 63
    y = cert(tag + ".y", csd(x, sh1, G[1][None], sh2, tag), I31)
    big = (s + np.left_shift(s, 1)) >= np.left_shift(np.int64(1), e + FRAC + 2)
    return cert(tag, np.where(big, y - rshift(y, 2), y), I31)


RK1a, RK2a = np.array(RK1), np.array(RK2)


def tapped_forward(X):
    """Re-implementation of M4.int_forward_v2 for pattern XXXX, q8 on, relu2 off, keeping every tap."""
    h = W["emb"][X]
    taps = []
    n, T, _ = h.shape
    for li, Bk in enumerate(W["blocks"]):
        p = f"L{li}."
        xn = norm(h, Bk["n1"], p + "xn1")
        xs = q8(xn, p + "q_xn1")
        f, c, g = lin(xs, Bk["wf"], p + "f"), lin(xs, Bk["wc"], p + "c"), lin(xs, Bk["wg"], p + "g")
        u = np.clip(c, -TWO, TWO)
        k = sum((f >= t).astype(np.int64) for t in kthr)
        k1, k2 = RK1a[k], RK2a[k]
        hs = np.zeros((n, d), dtype=np.int64)
        hseq = np.empty_like(u)
        for t in range(T):
            dd = cert(p + "dd", u[:, t] - hs, B33)
            hs = hs + rshift(dd, k1[:, t]) + np.where(k2[:, t] > 0, rshift(dd, k2[:, t]), 0)
            hseq[:, t] = cert(p + "h", hs, I31)
        j = sum((g <= t).astype(np.int64) for t in gthr)
        o = np.where(j <= 3, rshift(hseq, np.minimum(j, 3)), 0)
        os_ = q8(o, p + "q_o")
        r = lin(os_, Bk["wo"], p + "wo")
        h1 = cert(p + "h1", h + r, I31)
        xn2 = norm(h1, Bk["n2"], p + "xn2")
        xs2 = q8(xn2, p + "q_xn2")
        z = lin(xs2, Bk["w1"], p + "w1")
        ac = np.maximum(z, 0)
        as_ = q8(ac, p + "q_relu")
        r2 = lin(as_, Bk["w2"], p + "w2")
        h2 = cert(p + "h2", h1 + r2, I31)
        taps += [xn, xs[0], f, c, g, hseq, o, os_[0], r, h1, xn2, xs2[0], z, ac, as_[0], r2, h2]
        h = h2
    xnf = norm(h, W["nf"], "nf")
    xsf = q8(xnf, "q_nf")
    lg = lin(xsf, W["head"], "head")
    taps += [xnf, xsf[0], lg]
    return lg, taps


# ------------------------------------------------------------------ data + golden
v = R.val_windows(256)
T = 256
nwin = (len(v) - 1) // T
X = v[: nwin * T].reshape(nwin, T).astype(np.int64)
Y = v[1: nwin * T + 1].reshape(nwin, T)
X.astype(np.uint8).tofile(os.path.join(a.out, "tokens.bin"))
Y.astype(np.uint8).tofile(os.path.join(a.out, "targets.bin"))

ref_logits = np.empty((nwin, T, 256), dtype=np.int64)
tot_bits = 0.0
for s in range(0, nwin, 32):
    lg = M4.int_forward_v2(W, X[s:s + 32], M4.Ops8(), {})
    ref_logits[s:s + 32] = lg
    tot_bits += R.nll_bits(lg.astype(np.float64) / 2**FRAC, Y[s:s + 32])
int_bpb = tot_bits / (nwin * T)
assert np.abs(ref_logits).max() < I31
ref_logits.astype("<i4").tofile(os.path.join(a.out, "golden_logits.bin"))

taps_out = None
for s in range(0, nwin, 16):
    lg, taps = tapped_forward(X[s:s + 16])
    assert np.array_equal(lg, ref_logits[s:s + 16]), "tapped re-implementation != reference int_forward_v2"
    if s == 0:
        tw = a.tap_windows
        taps_out = np.concatenate([t[:tw].reshape(tw, T, -1) for t in taps], -1)
TAPN = nl * (14 * d + 3 * hid) + 2 * d + 256
assert taps_out.shape[-1] == TAPN
taps_out.astype("<i4").tofile(os.path.join(a.out, "golden_taps.bin"))

meta = {"ckpt": os.path.basename(a.ckpt), "nwin": nwin, "T": T, "tokens": nwin * T, "tap_windows": a.tap_windows,
        "tap_ints_per_token": TAPN, "int_bpb_reference": round(int_bpb, 5),
        "rtl_width_maxabs": {k: v for k, v in sorted(cert.mx.items())}}
json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
print(json.dumps({k: meta[k] for k in ("nwin", "tokens", "tap_ints_per_token", "int_bpb_reference")}))
for suf, lim in ((".acc", "2^23"), (".qsh", "26"), (".t1", "2^32"), (".h", "2^31")):
    ks = [k for k in cert.mx if k.endswith(suf)]
    print(f"max over *{suf}: {max(cert.mx[k] for k in ks)} (< {lim})")
if a.expect_bpb is not None:
    assert abs(int_bpb - a.expect_bpb) < 5e-4, (int_bpb, a.expect_bpb)
print("GEN PASS: tapped == reference int_forward_v2 on all", nwin * T, "tokens; widths certified; int BPB", round(int_bpb, 4))
