#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exact integer reference + memory images for rtl/int8_serial_core.sv (the single-multiplier INT8 control).

  gen <dir> <small|dscnn64>   write int8_desc.hex, int8_wmem.hex, int8_amem.hex, int8_expect.json
  check <dir> <tb.log>        compare the TB output dump with the reference (bit-exact)
DESC (24 x 16-bit words / layer): flags(dw, relu, last<<15), IH, IW, IC, OH, OW, OC, KH, KW, SY, SX, PY, PX,
  DY = IW*IC, WB, QB, IB, OB, WSZ = KH*KW*ICE, DXS = SX*IC, DYS = SY*DY - (OW-1)*SX*IC, RPI = -PY*DY - PX*IC,
  ICE = 1 (depthwise) | IC, PRE | SHR << 8.     Params at QB + 4*oc: bias lo, bias hi, M (int16), 0.
"""
import json
import sys

import numpy as np


def layers_for(net):
    # (IH, IW, IC, OC, KH, KW, SY, SX, PY, PX, dw, relu, weights=None|'ones')
    if net == "small":
        return [(10, 6, 4, 16, 4, 3, 2, 2, 1, 1, 0, 1), (5, 3, 16, 16, 3, 3, 1, 1, 1, 1, 1, 1),
                (5, 3, 16, 16, 1, 1, 1, 1, 0, 0, 0, 1), (5, 3, 16, 16, 5, 3, 1, 1, 0, 0, 1, 0, "ones"),
                (1, 1, 16, 12, 1, 1, 1, 1, 0, 0, 0, 0)]
    C = 64  # MLPerf-Tiny DS-CNN (C = 64) on a 49 x 10 MFCC map
    L = [(49, 10, 1, C, 10, 4, 2, 2, 5, 1, 0, 1)]
    for _ in range(4):
        L += [(25, 5, C, C, 3, 3, 1, 1, 1, 1, 1, 1), (25, 5, C, C, 1, 1, 1, 1, 0, 0, 0, 1)]
    return L + [(25, 5, C, C, 25, 5, 1, 1, 0, 0, 1, 0, "ones"), (1, 1, C, 12, 1, 1, 1, 1, 0, 0, 0, 0)]


def run_ref(layers, W, P, x):
    acts = x
    for li, (L, w, (bias, M, PRE, SHR)) in enumerate(zip(layers, W, P)):
        IH, IW, IC, OC, KH, KW, SY, SX, PY, PX, dw, relu = L[:12]
        OH, OW = (IH + 2 * PY - KH) // SY + 1, (IW + 2 * PX - KW) // SX + 1
        out = np.zeros((OH, OW, OC), dtype=np.int64)
        a = acts.reshape(IH, IW, IC)
        for oy in range(OH):
            for ox in range(OW):
                for oc in range(OC):
                    acc = int(bias[oc])
                    wi = 0
                    for ky in range(KH):
                        for kx in range(KW):
                            for ic in ([oc] if dw else range(IC)):
                                iy, ix = oy * SY - PY + ky, ox * SX - PX + kx
                                if 0 <= iy < IH and 0 <= ix < IW:
                                    acc += int(w[oc][wi]) * int(a[iy, ix, ic])
                                wi += 1
                    y16 = max(-32768, min(32767, acc >> PRE))
                    y = (y16 * int(M[oc])) >> SHR
                    out[oy, ox, oc] = max(0 if relu else -128, min(127, y))
        acts = out
    return acts.reshape(-1), (OH, OW)


def gen(d, net):
    rng = np.random.default_rng(1)
    layers = layers_for(net)
    wbytes, words, desc, W, P = [], [], [], [], []
    QBASE = 0x6000  # parameter words after the weight bytes (weights < 48 KB)
    IB, OB = 0, 8192
    act_bytes = None
    for li, L in enumerate(layers):
        IH, IW, IC, OC, KH, KW, SY, SX, PY, PX, dw, relu = L[:12]
        ones = len(L) > 12
        OH, OW = (IH + 2 * PY - KH) // SY + 1, (IW + 2 * PX - KW) // SX + 1
        ICE = 1 if dw else IC
        wsz = KH * KW * ICE
        w = np.ones((OC, wsz), dtype=np.int64) if ones else rng.integers(-40, 41, (OC, wsz))
        bias = rng.integers(-2000, 2001, OC) if not ones else np.zeros(OC, dtype=np.int64)
        M = rng.integers(1500, 4000, OC) if not ones else np.full(OC, 3000)
        PRE, SHR = (4, 12) if not ones else (0, 14)
        WB = len(wbytes)
        wbytes += [int(v) & 255 for v in w.reshape(-1)]
        QB = QBASE + len(words)
        for oc in range(OC):
            b = int(bias[oc]) & 0xFFFFFFFF
            words += [b & 0xFFFF, b >> 16, int(M[oc]) & 0xFFFF, 0]
        DY = IW * IC
        flags = dw | (relu << 1) | ((li == len(layers) - 1) << 15)
        desc += [flags, IH, IW, IC, OH, OW, OC, KH, KW, SY, SX, PY, PX, DY, WB, QB, IB, OB, wsz, SX * IC,
                 (SY * DY - (OW - 1) * SX * IC) & 0xFFFF, (-PY * DY - PX * IC) & 0xFFFF, ICE, PRE | (SHR << 8)]
        W.append(w)
        P.append((bias, M, PRE, SHR))
        IB, OB = OB, IB
        if li == 0:
            act_bytes = IH * IW * IC
    assert len(wbytes) < 2 * QBASE
    x = rng.integers(-100, 101, act_bytes)
    exp, _ = run_ref(layers, W, P, x)
    wmem = np.zeros(65536 // 2 * 2, dtype=np.int64)
    wb = np.array(wbytes + [0] * (len(wbytes) & 1))
    wmem[:len(wb) // 2] = wb[0::2] | (wb[1::2] << 8)
    wmem[QBASE:QBASE + len(words)] = words
    xa = np.array([int(v) & 255 for v in x] + [0] * (len(x) & 1))
    amem = np.zeros(32768, dtype=np.int64)
    amem[:len(xa) // 2] = xa[0::2] | (xa[1::2] << 8)
    open(f"{d}/int8_desc.hex", "w").write("\n".join(f"{v & 0xFFFF:04x}" for v in desc + [0] * (512 - len(desc))) + "\n")
    open(f"{d}/int8_wmem.hex", "w").write("\n".join(f"{int(v):04x}" for v in wmem[:32768]) + "\n")
    open(f"{d}/int8_amem.hex", "w").write("\n".join(f"{int(v):04x}" for v in amem) + "\n")
    macs = sum((((L[0] + 2 * L[8] - L[4]) // L[6] + 1) * ((L[1] + 2 * L[9] - L[5]) // L[7] + 1)) * L[3] * L[4] * L[5] *
               (1 if L[10] else L[2]) for L in layers)
    outs = sum((((L[0] + 2 * L[8] - L[4]) // L[6] + 1) * ((L[1] + 2 * L[9] - L[5]) // L[7] + 1)) * L[3] for L in layers)
    json.dump({"net": net, "out_base": OB if len(layers) % 2 == 0 else IB, "final_base": IB, "expect": [int(v) for v in exp],
               "macs": int(macs), "outputs": int(outs), "weight_bytes": len(wbytes), "layers": len(layers)},
              open(f"{d}/int8_expect.json", "w"))
    print(json.dumps({"net": net, "macs": int(macs), "outputs": int(outs), "weight_bytes": len(wbytes)}))


def check(d, log):
    e = json.load(open(f"{d}/int8_expect.json"))
    t = open(log).read()
    got = [int(v) for v in t.split("OUT ")[1].split()[:len(e["expect"])]]
    cyc = int(t.split("CYCLES ")[1].split()[0])
    ok = got == e["expect"]
    print(json.dumps({"net": e["net"], "bit_exact": ok, "n_out": len(got), "cycles": cyc, "macs": e["macs"],
                      "cycles_per_mac": round(cyc / e["macs"], 3), "weight_bytes": e["weight_bytes"]}))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    gen(sys.argv[2], sys.argv[3]) if sys.argv[1] == "gen" else check(sys.argv[2], sys.argv[3])
