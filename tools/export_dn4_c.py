#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""M6 Part 2: export a trained DN4 + shift MQAR checkpoint (integer weights, 20 held-out MQAR P=32/64 sequences,
golden per-token int32 logit hashes and per-token per-layer state-S hashes) to a standalone C header for
tools/dn4_zero_mul_verify.c.

Goldens come from the M4 Python integer forward (tools/bench_m4_int8_shift_deltanet.int_forward_v2) itself:
the per-token state S of every Shift-DeltaNet layer is captured by routing that function's numpy calls through a
proxy whose put_along_axis records S right after the scatter-add (the only write to S per token and layer).
The proxied run is checked bit-identical to an unproxied run.

Hash (identical in Python, x86 C and bare-metal rv32ic): FNV-1a-64 over int32 words (two's complement, xor the
32-bit word, multiply by 0x100000001b3 mod 2^64). Per token: H_logit = FNV(257 logits), H_S[l] = FNV(S[l] as
[head][row][col], 6144 words). Global = FNV over [lo, hi] of (H_logit, H_S[0..3]) for every token of every
sequence in order.

  python tools/export_dn4_c.py --ckpt results/.../fair_DN4S_s0_n1500_lr0.002.pt --out build/dn4_model.h
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_m4_int8_shift_deltanet as m4  # noqa: E402  (read-only import)

FNV_OFF, FNV_P = np.uint64(0xCBF29CE484222325), np.uint64(0x100000001B3)
M64 = (1 << 64) - 1


def fnv_rows(A):
    """FNV-1a-64 over the int32 words of each row of A (n, m). Vectorised over rows."""
    u = (np.asarray(A, dtype=np.int64) & 0xFFFFFFFF).astype(np.uint64)
    h = np.full(u.shape[0], FNV_OFF, dtype=np.uint64)
    for j in range(u.shape[1]):
        h = (h ^ u[:, j]) * FNV_P
    return h


def fnv_words(h, words):
    for w in words:
        h = ((h ^ (int(w) & 0xFFFFFFFF)) * 0x100000001B3) & M64
    return h


def load_dn4(ckpt):
    m = m4.build("DN4", "mqar", 0)
    m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    return m.eval()


class _NPProxy:
    """numpy stand-in for m4.int_forward_v2: identical behaviour, plus a callback after every put_along_axis."""

    def __init__(self, cb):
        self.cb = cb

    def __getattr__(self, k):
        return getattr(np, k)

    def put_along_axis(self, arr, ix, val, axis):
        np.put_along_axis(arr, ix, val, axis)
        self.cb(arr)


def int_forward_capture(W, X, cb):
    """Run M4's int_forward_v2 with cb(S) called after every per-token state update (layer-major, then token)."""
    ops = m4.Ops8()
    m4.np = _NPProxy(cb)
    try:
        lg = m4.int_forward_v2(W, X, ops, {})
    finally:
        m4.np = np
    return lg, ops


def golden(W, X):
    n, T = X.shape
    hs = []
    lg, ops = int_forward_capture(W, X, lambda S: hs.append(fnv_rows(S.reshape(n, -1))))
    ref = m4.int_forward_v2(W, X, m4.Ops8(), {})
    assert np.array_equal(lg, ref), "proxied int_forward differs from plain int_forward"
    nD = sum(b["type"] == "D" for b in W["blocks"])
    assert len(hs) == nD * T
    SH = np.stack(hs).reshape(nD, T, n).transpose(2, 1, 0)  # (n, T, layer)
    LH = fnv_rows(lg.reshape(n * T, -1)).reshape(n, T)
    return lg, LH, SH, ops


def carr(name, ctype, a, per=16):
    a = [int(v) for v in np.asarray(a).ravel()]
    body = ",\n".join("  " + ",".join(str(v) for v in a[i:i + per]) for i in range(0, len(a), per))
    return f"static const {ctype} {name}[{max(len(a), 1)}] = {{\n{body if a else '  0'}\n}};\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default=None)
    ap.add_argument("--nseq", type=int, default=10, help="sequences per P (P=32 and P=64)")
    ap.add_argument("--seed", type=int, default=4242)
    a = ap.parse_args()
    m = load_dn4(a.ckpt)
    W = m4.export_v2(m)
    assert W["q8"] and not W["relu2"] and all(b["type"] == "D" for b in W["blocks"])
    d, H, K, dk = W["d"], W["blocks"][0]["H"], W["blocks"][0]["K"], W["blocks"][0]["dk"]
    rng = np.random.default_rng(a.seed)  # held out: training used default_rng(train seed), eval 999+P
    groups = []
    for P in (32, 64):
        X, Y = m4.mqar_batch(rng, a.nseq, P)
        lg, LH, SH, ops = golden(W, X)
        mask = Y != -100
        acc = float((lg.argmax(-1)[mask] == Y[mask]).mean())
        groups.append((P, X, lg, LH, SH, ops, acc))
        print(f"P={P}: {a.nseq} seqs x T={X.shape[1]}, int acc {acc:.4f}, max|int| {ops.maxabs}", flush=True)

    # ---- global hash in C order: for each sequence, for each token: [LH lo, hi, SH0 lo, hi, ..., SH3 lo, hi]
    gh, seq_h, toks, tlen, LHs, SHs = int(FNV_OFF), [], [], [], [], []
    for P, X, lg, LH, SH, ops, acc in groups:
        for i in range(X.shape[0]):
            sh = int(FNV_OFF)
            for t in range(X.shape[1]):
                ws = []
                for v in [LH[i, t]] + list(SH[i, t]):
                    ws += [int(v) & 0xFFFFFFFF, int(v) >> 32]
                gh, sh = fnv_words(gh, ws), fnv_words(sh, ws)
                LHs.append(LH[i, t])
                SHs += list(SH[i, t])
            seq_h.append(sh)
            toks += list(X[i])
            tlen.append(X.shape[1])

    # ---- weights: ternary matrices as per-output-row +index / -index lists (adds and subtracts only)
    LIN = ("wq", "wk", "wv", "wa", "wb", "wg", "wo", "w1", "w2")
    mats = [b[k] for b in W["blocks"] for k in LIN] + [W["head"]]
    cnt, idx, bias, meta = [], [], [], []
    for L in mats:
        nin, nout = L["P"].shape
        mrow = [len(cnt), len(idx), nin, nout, *L["sc"], -1 if L["b"] is None else len(bias)]
        for o in range(nout):
            pl, mn = np.nonzero(L["P"][:, o])[0], np.nonzero(L["N"][:, o])[0]
            cnt += [len(pl), len(mn)]
            idx += list(pl) + list(mn)
        if L["b"] is not None:
            bias += list(L["b"])
        meta.append(mrow)
    norms = [b[k] for b in W["blocks"] for k in ("n1", "n2")] + [W["nf"]]
    ng = np.stack([np.stack(g) for g in norms])  # (9, 3, d)
    assert max(idx) < 65536 and max(cnt) < 65536 and np.abs(W["emb"]).max() < 2 ** 31
    for v in list(m4.GTHR) + list(m4.DTHR) + list(m4.BTHR) + bias:
        assert abs(int(v)) < 2 ** 31

    full0 = groups[0][2][0]  # exact int32 logits of sequence 0 (element-exact check in C)
    assert np.abs(full0).max() < 2 ** 31
    u32 = lambda vs: [int(v) & 0xFFFFFFFF for v in vs]
    lohi = lambda vs: [w for v in vs for w in (int(v) & 0xFFFFFFFF, int(v) >> 32)]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        f.write("// Generated by tools/export_dn4_c.py from a trained DN4 + shift MQAR checkpoint. Integers only.\n")
        f.write(f"// ckpt: {os.path.basename(a.ckpt)}\n#include <stdint.h>\n")
        for k, v in dict(D=d, H=H, DK=dk, KTOP=K, HID=W["blocks"][0]["w1"]["P"].shape[1], VOC=W["head"]["P"].shape[1],
                         NL=len(W["blocks"]), NMAT=len(mats), NSEQ=len(tlen), NTOK=len(toks),
                         SEQ0_T=full0.shape[0]).items():
            f.write(f"#define {k} {v}\n")
        f.write(carr("GTHR", "int32_t", m4.GTHR) + carr("DTHR", "int32_t", m4.DTHR) + carr("BTHR", "int32_t", m4.BTHR))
        f.write(carr("DK1", "int32_t", m4.DK1) + carr("DK2", "int32_t", m4.DK2))
        f.write(f"#define NGTHR {len(m4.GTHR)}\n#define NDTHR {len(m4.DTHR)}\n#define NBTHR {len(m4.BTHR)}\n")
        f.write(carr("EMB", "int32_t", W["emb"]))
        f.write(carr("NG_E1", "int32_t", ng[:, 0]) + carr("NG_S", "int32_t", ng[:, 1]) + carr("NG_E2", "int32_t", ng[:, 2]))
        f.write("// per matrix: cnt offset, idx offset, nin, nout, e1, s, e2, bias offset (-1 = none)\n")
        f.write(carr("MAT", "int32_t", meta, per=8))
        f.write(carr("LCNT", "uint16_t", cnt) + carr("LIDX", "uint16_t", idx) + carr("LBIAS", "int32_t", bias))
        f.write(carr("SEQ_T", "int32_t", tlen) + carr("TOK", "uint16_t", toks))
        f.write(carr("GL_LH", "uint32_t", lohi(LHs)) + carr("GL_SH", "uint32_t", lohi(SHs)))
        f.write(carr("GL_SEQ", "uint32_t", lohi(seq_h)))
        f.write(f"#define GL_ALL_LO 0x{gh & 0xFFFFFFFF:08x}u\n#define GL_ALL_HI 0x{gh >> 32:08x}u\n")
        f.write(carr("GL_LOGIT0", "uint32_t", u32(full0.ravel())))
    info = {"ckpt": os.path.basename(a.ckpt), "nseq": len(tlen), "ntok": len(toks), "global_fnv64": f"{gh:016x}",
            "seq_fnv64": [f"{h:016x}" for h in seq_h], "header_bytes": os.path.getsize(a.out),
            "groups": [{"P": P, "T": int(X.shape[1]), "n": int(X.shape[0]), "int_acc": round(acc, 4),
                        "int_max_abs": int(ops.maxabs)} for P, X, lg, LH, SH, ops, acc in groups],
            "ternary_nonzeros": len(idx), "matrices": len(mats)}
    if a.json:
        json.dump(info, open(a.json, "w"), indent=1)
    print(json.dumps(info))


if __name__ == "__main__":
    sys.exit(main())
