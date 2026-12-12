#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""M6 Part 3 stimulus: real layer-0 head traces (all 6 heads) of the TRAINED DN4 + shift MQAR checkpoint.

For held-out MQAR sequences (P=64: T=256, P=128: T=384) this recomputes the layer-0 Shift-DeltaNet inputs with the
M4 integer primitives (fixA norm, 1-token shift, int8 pow2 quantiser, ternary CSD linears, top-8, fixR/beta
thresholds), runs a streaming per-head reference, and ASSERTS that the reference state S equals the state captured
from M4's own int_forward_v2 (tools/export_dn4_c.int_forward_capture) after EVERY token. Only then are the stim
lines written, so every golden v_old / y / S-hash is the trained model's integer forward.

Writes (one line per head-step, lanes packed lane 0 = LSBs, hex):
  dn_full.stim  / dn_gl.stim   : rst dec_idx beta_j q_raw k_raw v v_old y fnv64(S)
  gdn_full.stim / gdn_gl.stim  : rst alpha beta q16 k16 v v_old y fnv64(S)  (fixed-point GDN control reference,
                                 driven by the same tokens: dense L2-normalised q/k in Q1.14, alpha = 1 - delta
                                 level in Q0.15, beta = 2^-j in Q0.15)
  trace_stats.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tools", required=True, help="dir with bench_m4_int8_shift_deltanet.py and export_dn4_c.py")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gl-tokens", type=int, default=48, help="gate-level subset: first seq, all heads, first N tokens")
    a = ap.parse_args()
    sys.path.insert(0, a.tools)
    import bench_m4_int8_shift_deltanet as m4
    import export_dn4_c as ex

    rs = m4.r5.IntOps.rshift
    os.makedirs(a.out, exist_ok=True)
    W = m4.export_v2(ex.load_dn4(a.ckpt))
    B0 = W["blocks"][0]
    d, H, K, dk = W["d"], B0["H"], B0["K"], B0["dk"]
    two = np.int64(2 << m4.FRAC)
    rng = np.random.default_rng(777)
    hexv = lambda arr, bits: format(sum((int(x) & ((1 << bits) - 1)) << (bits * c) for c, x in enumerate(arr)),
                                    f"0{bits * len(arr) // 4}x")
    wrap = lambda x: ((x + 2 ** 31) & 0xFFFFFFFF) - 2 ** 31
    rq = lambda x, k: (x + (1 << (k - 1))) >> k
    files = {k: open(f"{a.out}/{k}.stim", "w") for k in ("dn_full", "dn_gl", "gdn_full", "gdn_gl")}
    st = {"tokens_per_head": 0, "head_steps": 0, "nodecay_steps": 0, "union_rows_hist": {}, "beta0_steps": 0,
          "groups": []}
    first = True
    for P, n in ((64, 4), (128, 2)):
        X, _ = m4.mqar_batch(rng, n, P)
        T = X.shape[1]
        cap = []
        ex.int_forward_capture(W, X, lambda S: cap.append(S.copy()) if len(cap) < T else None)
        ops = m4.Ops8()

        def L(xs, Lw):  # == int_forward_v2's L
            x, sh = xs
            y = ops.tern(x, Lw["P"], Lw["N"])
            e1, s, e2 = Lw["sc"]
            y = ops.csd(y, e1 + sh, s, e2 + sh)
            return y if Lw["b"] is None else y + Lw["b"]

        hn = ops.norm(ops.chk(W["emb"][X]), B0["n1"], True, d)
        xs = m4.q8i(m4.tshift_i(hn))
        qr, kr = L(xs, B0["wq"]).reshape(n, T, H, dk), L(xs, B0["wk"]).reshape(n, T, H, dk)
        v = np.clip(L(xs, B0["wv"]), -two, two).reshape(n, T, H, dk)
        fa, fb = L(xs, B0["wa"]), L(xs, B0["wb"])
        ki, ks = m4.topk_i(kr, K)
        qi, qs = m4.topk_i(qr, K)
        di = sum((fa >= t).astype(np.int64) for t in m4.DTHR)
        bj = sum((fb <= t).astype(np.int64) for t in m4.BTHR)
        k1, k2 = m4.DK1[di], m4.DK2[di]
        assert np.abs(qr).max() < 2 ** 31 and np.abs(kr).max() < 2 ** 31
        # ---- DN streaming reference, checked against the captured int_forward_v2 state at every token
        S = np.zeros((n, H, dk, dk), dtype=np.int64)
        VO, YY, SH = (np.zeros((n, T, H, dk), dtype=np.int64), np.zeros((n, T, H, dk), dtype=np.int64),
                      np.zeros((n, T, H), dtype=np.uint64))
        for t in range(T):
            a1, a2 = k1[:, t, :, None, None], k2[:, t, :, None, None]
            S = S - np.where(a1 > 0, rs(S, a1), 0) - np.where(a2 > 0, rs(S, a2), 0)
            ix = np.broadcast_to(ki[:, t][..., None], (n, H, K, dk))
            sg = ks[:, t][..., None]
            rows = np.take_along_axis(S, ix, 2)
            VO[:, t] = rs(np.where(sg > 0, rows, -rows).sum(2), 3)
            err = v[:, t] - VO[:, t]
            dl = np.where((bj[:, t] >= 5)[..., None], 0, rs(err, bj[:, t][..., None]))[:, :, None, :]
            np.put_along_axis(S, ix, rows + np.where(sg > 0, dl, -dl), 2)
            qx = np.broadcast_to(qi[:, t][..., None], (n, H, K, dk))
            qrow = np.take_along_axis(S, qx, 2)
            YY[:, t] = rs(np.where(qs[:, t][..., None] > 0, qrow, -qrow).sum(2), 3)
            assert np.array_equal(S, cap[t]), f"trace state != int_forward_v2 state at t={t}"
            SH[:, t] = ex.fnv_rows(S.reshape(n * H, -1)).reshape(n, H)
        # ---- GDN fixed-point control reference on the same tokens
        nq = lambda x: np.clip(np.round(x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9) * 2 ** 14),
                               -32767, 32767).astype(np.int64)
        q16, k16 = nq(qr.astype(np.float64)), nq(kr.astype(np.float64))
        al = np.clip(np.round((1.0 - m4.DDELTA[di]) * 2 ** 15), 0, 32767).astype(np.int64)
        be = np.where(bj >= 5, 0, np.clip(np.round(2.0 ** (15 - np.minimum(bj, 4))), 0, 32767)).astype(np.int64)
        G = np.zeros((n, H, dk, dk), dtype=np.int64)
        GV, GY, GS = np.zeros_like(VO), np.zeros_like(YY), np.zeros_like(SH)
        for t in range(T):
            sd = wrap(rq(al[:, t, :, None, None] * G, 15))
            GV[:, t] = wrap(rq((k16[:, t][..., :, None] * sd).sum(-2), 14))
            err = wrap(v[:, t] - GV[:, t])
            dl = wrap(rq(be[:, t, :, None] * err, 15))
            G = wrap(sd + wrap(rq(k16[:, t][..., :, None] * dl[..., None, :], 14)))
            GY[:, t] = wrap(rq((q16[:, t][..., :, None] * G).sum(-2), 14))
            GS[:, t] = ex.fnv_rows(G.reshape(n * H, -1)).reshape(n, H)
        # ---- write stim
        for i in range(n):
            for h in range(H):
                for t in range(T):
                    dn = (f"{int(t == 0):x} {int(di[i, t, h]):x} {int(bj[i, t, h]):x} {hexv(qr[i, t, h], 32)} "
                          f"{hexv(kr[i, t, h], 32)} {hexv(v[i, t, h], 32)} {hexv(VO[i, t, h], 32)} "
                          f"{hexv(YY[i, t, h], 32)} {int(SH[i, t, h]):016x}\n")
                    gd = (f"{int(t == 0):x} {int(al[i, t, h]):x} {int(be[i, t, h]):x} {hexv(q16[i, t, h], 16)} "
                          f"{hexv(k16[i, t, h], 16)} {hexv(v[i, t, h], 32)} {hexv(GV[i, t, h], 32)} "
                          f"{hexv(GY[i, t, h], 32)} {int(GS[i, t, h]):016x}\n")
                    files["dn_full"].write(dn)
                    files["gdn_full"].write(gd)
                    if first and i == 0 and t < a.gl_tokens:
                        files["dn_gl"].write(dn)
                        files["gdn_gl"].write(gd)
                    u = len(set(ki[i, t, h]) | set(qi[i, t, h]))
                    st["union_rows_hist"][u] = st["union_rows_hist"].get(u, 0) + 1
        st["head_steps"] += n * T * H
        st["tokens_per_head"] += n * T
        st["nodecay_steps"] += int((di >= 16).sum())
        st["beta0_steps"] += int((bj >= 5).sum())
        st["groups"].append({"P": P, "n": n, "T": T, "max_abs_S_dn": int(np.abs(S).max()),
                             "max_abs_q_raw": int(np.abs(qr).max()), "max_abs_S_gdn": int(np.abs(G).max())})
        first = False
        print(json.dumps(st["groups"][-1]), flush=True)
    for f in files.values():
        f.close()
    st["nodecay_frac"] = round(st["nodecay_steps"] / st["head_steps"], 4)
    st["mean_union_rows"] = round(sum(k * v for k, v in st["union_rows_hist"].items()) / st["head_steps"], 3)
    st["gl_head_steps"] = H * a.gl_tokens
    st["state_checked_vs_int_forward_v2"] = True
    json.dump(st, open(f"{a.out}/trace_stats.json", "w"), indent=1)
    print(json.dumps(st))


if __name__ == "__main__":
    sys.exit(main())
