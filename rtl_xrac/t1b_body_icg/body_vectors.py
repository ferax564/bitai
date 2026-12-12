#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""T1-B real MQAR body matmul streams for the post-route body tiles (boat VM only; needs torch + the frozen checkpoints).

Input provenance (frozen M10b-pre protocol, tools/bench_m10b_preroute_qual.py, imported read-only):
  checkpoints  ~/m10b_ckpt/{C128,H128}_s0.pt, regenerated on the VM with the exact `--mq-train --arm X --seed 0`
               protocol; their SHA-256 must equal results/m10b_preroute/manifest.json `checkpoints_not_committed`
               (asserted here) -> bit-identical to the frozen checkpoints the RTL archives were cut from.
  workload     the frozen held-out draw MQAR(default_rng(9001 + P), 256, P), sequence 0 (the first sequence of the
               rtl_vectors archives), P in {64, 128}; two tokens per P: the last value token of the key/value
               region (t = 2P - 1) and the first query token (first y != -100).
C128 (xrac_tile_i8): the deployed integer body forward int_fwd3(W, x, Ops8, 'b16') - every ternary projection is
  ops.tern(x_int8, P, N) then ops.csd(acc, e1 + sh, s, e2 + sh) (+ bias). The stream replays exactly those calls
  (int8 pow2 activations, trained ternary weights, the per-token CSD scale exponents). Golden = the recorded
  int_fwd3 csd output (asserted equal to an independent python model of the tile's MV_OUT). Bias add is outside the
  tile's matvec path here (va = 0): golden excludes it.
  Cross-check: the mixer inputs captured in the same forward equal the frozen C128_s0_P<P>.npz ki/ks/qi/qs/v/di/bj
  of sequence 0 (layer by layer) -> the replayed activations are the RTL-archive activations.
H128 (int8_tile): the H128 body is a float model (FPLM GDN). Every nn.Linear input of the same forward is captured
  (pre-hook) and post-training quantized the standard way for an INT8 MAC array: weights per output row symmetric
  absmax int8, activations per token symmetric absmax int8 (labelled PTQ in the report). MV_OUT requant
  y = rs(acc * sm, 15 - se) with one (sm, se) per (matrix, token) from s_x * median(s_w) (Q16 output). Golden =
  exact python integer model of int8_tile MV_OUT (== tb_stim.cpp Ref, M5A-verified).
Stim record (tb_body.cpp): {u8 op; u32 x_in; u32 ps; u8 w[2*WB]}; x_in = the int8 element zero-extended (bits 31:8 = 0
on both tiles); MV_CLR x[0], MV_ACC x[1..din-1], MV_OUT (ps) per 16-row pass, no bubbles. gold: int32[16] per MV_OUT.
Outputs: <out>/{xrac,int8}/<ARCH>_<P>_t<t>.{stim,gold}, <out>/body_vectors_meta.json"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tools"))
import bench_m10b_preroute_qual as g  # noqa: E402

m4, m8b, m10a = g.m4, g.m8b, g.m10a
LANES = 16
OP_CLR, OP_ACC, OP_OUT = 1, 2, 3


def sha(p):
    return g.sha256_file(p)


def wrap(v, bits):
    v &= (1 << bits) - 1
    return v - (1 << bits) if v >> (bits - 1) else v


def rsh(x, k):  # round-half-up arithmetic right shift (== RTL rsh / IntOps.rshift)
    return x if k == 0 else (x + (1 << (k - 1))) >> k


def bsh(x, s):  # IntOps.shift
    return x << s if s >= 0 else rsh(x, -s)


def tokens_of(P):
    x, y = m10a.MQAR(np.random.default_rng(g.EVAL_SEED + P), g.N_EVAL, P)
    tq = int(np.nonzero(y[0] != -100)[0][0])
    return x, y, [2 * P - 1, tq]   # last value token of the key/value region, first query token


class RecOps(m4.Ops8):
    """Ops8 that records every ternary matvec (tern -> csd) of the integer forward, arithmetic untouched."""

    def __init__(self):
        super().__init__()
        self.rec, self.pend = [], None

    def tern(self, x, P, N):
        y = super().tern(x, P, N)
        self.pend = (np.array(x), (P - N).astype(np.int8), np.array(y))
        return y

    def csd(self, x, e1, s, e2):
        y = super().csd(x, e1, s, e2)
        if self.pend is not None and self.pend[2].shape == np.shape(x):
            xx, Wt, acc = self.pend
            self.rec.append(dict(x=xx, W=Wt, acc=acc, e1=np.broadcast_to(e1, acc.shape[:-1] + (1,)).copy(),
                                 e2=np.broadcast_to(e2, acc.shape[:-1] + (1,)).copy(), s=int(np.asarray(s).reshape(-1)[0]),
                                 y=np.array(y)))
            self.pend = None
        return y


def emit(path, recs, golds):
    open(path + ".stim", "wb").write(b"".join(recs))
    np.asarray(golds, dtype="<i4").reshape(-1, LANES).tofile(path + ".gold")


def stream_xrac(mats, t):
    """mats: recorded C128 matvecs; t: token index. Returns (records, gold rows, stats)."""
    recs, golds, useful, slots, outs = [], [], 0, 0, 0
    for mv in mats:
        xv = mv["x"][0, t].astype(np.int64)
        Wt = mv["W"]                                     # (din, dout) in {-1, 0, 1}
        din, dout = Wt.shape
        e1, e2, s = int(mv["e1"][0, t, 0]), int(mv["e2"][0, t, 0]), mv["s"]
        assert -128 <= e1 < 128 and -128 <= e2 < 128 and np.abs(xv).max() <= 127
        acc_all = xv @ Wt.astype(np.int64)
        assert np.array_equal(acc_all, mv["acc"][0, t])
        scode = 1 if s > 0 else (2 if s < 0 else 0)
        ps = (scode << 16) | ((e2 & 0xFF) << 8) | (e1 & 0xFF)
        for r0 in range(0, dout, LANES):
            rows = range(r0, min(r0 + LANES, dout))
            for j in range(din):
                code = 0
                for li, r in enumerate(rows):
                    w = int(Wt[j, r])
                    code |= (1 if w == 1 else 2 if w == -1 else 0) << (2 * li)
                recs.append(bytes([OP_CLR if j == 0 else OP_ACC]) + int(xv[j] & 0xFF).to_bytes(4, "little") +
                            (0).to_bytes(4, "little") + code.to_bytes(4, "little"))
            recs.append(bytes([OP_OUT]) + (0).to_bytes(4, "little") + ps.to_bytes(4, "little") + (0).to_bytes(4, "little"))
            for li in range(LANES):
                r = r0 + li
                a = wrap(int(acc_all[r]), 24) if r < dout else 0
                yv = wrap(bsh(a, e1) + (bsh(a, e2) if s > 0 else -bsh(a, e2) if s < 0 else 0), 32)
                if r < dout:
                    assert yv == int(mv["y"][0, t, r]), ("xrac golden != int_fwd3 csd", r, yv, int(mv["y"][0, t, r]))
                golds.append(yv)
            useful += din * len(rows)
            slots += din * LANES
            outs += 1
    return recs, golds, {"useful_macs": useful, "mac_slots": slots, "mv_out": outs, "cycles": len(recs)}


def int8_ps(s_out):
    k = 0
    while k < 60 and s_out * (1 << (k + 1)) < 32768:
        k += 1
    sm = int(round(s_out * (1 << k)))
    sm = max(1, min(sm, 65535))
    se = 15 - k
    assert -128 <= se < 128
    return sm, se, k


def stream_int8(lins, t):
    recs, golds, useful, slots, outs = [], [], 0, 0, 0
    for li in lins:
        x = li["x"][0, t].astype(np.float64)
        Wf = li["W"].astype(np.float64)                  # (dout, din)
        dout, din = Wf.shape
        s_w = np.abs(Wf).max(1) / 127.0
        s_w[s_w == 0] = 1.0
        Wq = np.clip(np.rint(Wf / s_w[:, None]), -127, 127).astype(np.int64)
        s_x = float(np.abs(x).max()) / 127.0 or 1.0
        xq = np.clip(np.rint(x / s_x), -127, 127).astype(np.int64)
        sm, se, k = int8_ps(s_x * float(np.median(s_w)) * 65536.0)
        ps = ((se & 0xFF) << 16) | sm
        acc_all = Wq @ xq
        for r0 in range(0, dout, LANES):
            rows = range(r0, min(r0 + LANES, dout))
            for j in range(din):
                wb = bytearray(LANES)
                for lj, r in enumerate(rows):
                    wb[lj] = int(Wq[r, j]) & 0xFF
                recs.append(bytes([OP_CLR if j == 0 else OP_ACC]) + int(xq[j] & 0xFF).to_bytes(4, "little") +
                            (0).to_bytes(4, "little") + bytes(wb))
            recs.append(bytes([OP_OUT]) + (0).to_bytes(4, "little") + ps.to_bytes(4, "little") + bytes(LANES))
            for lj in range(LANES):
                r = r0 + lj
                a = wrap(int(acc_all[r]), 32) if r < dout else 0
                ma = wrap(a * sm, 49)
                golds.append(wrap(wrap(rsh(ma, k), 33), 32))
            useful += din * len(rows)
            slots += din * LANES
            outs += 1
    return recs, golds, {"useful_macs": useful, "mac_slots": slots, "mv_out": outs, "cycles": len(recs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckdir", default=os.path.expanduser("~/m10b_ckpt"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    man = json.load(open(os.path.join(REPO, "results", "m10b_preroute", "manifest.json")))["checkpoints_not_committed"]
    meta = {"protocol": __doc__.split("\n")[0], "checkpoints": {}, "shards": {}, "model_macs_per_token": {}}
    for arm in ("C128", "H128"):
        p = os.path.join(a.ckdir, f"{arm}_s0.pt")
        h = sha(p)
        meta["checkpoints"][arm] = {"sha256": h, "frozen_sha256": man[f"{arm}_s0"], "identical": h == man[f"{arm}_s0"]}
        assert h == man[f"{arm}_s0"], f"{arm}_s0 checkpoint is not the frozen one"
    g.CKDIR = a.ckdir
    # ------------------------------------------------------------------ C128 -> xrac_tile_i8
    m = g.load_mq("C128", 0)
    W = m8b.export(m)
    os.makedirs(os.path.join(a.out, "xrac"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "int8"), exist_ok=True)
    for P in (64, 128):
        x, y, toks = tokens_of(P)
        ops, caps = RecOps(), []
        g.int_fwd3(W, x[:1], ops, {}, "b16", cap=caps, ncap=1)
        z = np.load(os.path.join(REPO, "results", "m10b_preroute", "rtl_vectors", f"C128_s0_P{P}.npz"))
        bad = 0
        for li, c in enumerate(caps):
            for nm in ("ki", "ks", "qi", "qs", "v", "di", "bj"):
                bad += int(not np.array_equal(np.asarray(c[nm][0]).astype(np.int64), z[nm][li, 0].astype(np.int64)))
        assert bad == 0, f"C128 P{P}: captured mixer inputs differ from the frozen archive ({bad} fields)"
        meta["model_macs_per_token"]["C128"] = int(sum(r["W"].shape[0] * r["W"].shape[1] for r in ops.rec))
        for t in toks:
            recs, golds, st = stream_xrac(ops.rec, t)
            nm = f"C128_P{P}_t{t}"
            emit(os.path.join(a.out, "xrac", nm), recs, golds)
            meta["shards"]["xrac/" + nm] = {**st, "matvecs": len(ops.rec), "token_id": int(x[0, t]), "P": P, "t": t,
                                           "archive_crosscheck_fields_bad": bad}
            print("xrac", nm, st, flush=True)
    # ------------------------------------------------------------------ H128 -> int8_tile
    m = g.load_mq("H128", 0)
    lins = [mod for mod in m.modules() if isinstance(mod, torch.nn.Linear)]
    for P in (64, 128):
        x, y, toks = tokens_of(P)
        cap = []
        hs = [mod.register_forward_pre_hook(lambda mod, inp: cap.append(dict(x=inp[0].detach().numpy().copy(),
                                                                             W=mod.weight.detach().numpy().copy(),
                                                                             name=type(mod).__name__))) for mod in lins]
        with torch.no_grad():
            m(torch.from_numpy(x[:1]))
        for hh in hs:
            hh.remove()
        meta["model_macs_per_token"]["H128"] = int(sum(c["W"].shape[0] * c["W"].shape[1] for c in cap))
        for t in toks:
            recs, golds, st = stream_int8(cap, t)
            nm = f"H128_P{P}_t{t}"
            emit(os.path.join(a.out, "int8", nm), recs, golds)
            meta["shards"]["int8/" + nm] = {**st, "matvecs": len(cap), "token_id": int(x[0, t]), "P": P, "t": t,
                                           "shapes": sorted({tuple(c["W"].shape) for c in cap})}
            print("int8", nm, st, flush=True)
    for k, v in meta["shards"].items():
        for ext in ("stim", "gold"):
            v[f"{ext}_sha256"] = sha(os.path.join(a.out, k + "." + ext))
    json.dump(meta, open(os.path.join(a.out, "body_vectors_meta.json"), "w"), indent=1, default=str)
    print("BODYVEC DONE", json.dumps(meta["model_macs_per_token"]))


if __name__ == "__main__":
    main()
