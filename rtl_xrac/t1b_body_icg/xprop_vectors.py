#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""M10b-route-v2 4-state X-prop helper (boat VM only).
  xprop_vectors.py gen <archive.npz> <kind dn|gdn> <nstep> <out_prefix>   -> <out>_ctrl.hex, <out>_data.hex (trace j=0)
  xprop_vectors.py check <archive.npz> <kind> <nstep> <vvp_log> <out.json> -> X/Z verdict + y_hash comparison per step
y_hash = first 8 bytes (big-endian) of SHA-256 over the 128 int64 little-endian y values of a step (tb_v2_common.h H8)."""
import hashlib
import json
import re
import sys

import numpy as np


def order(z):
    li, h, s = (int(x) for x in z["order_lhs"][0])
    return li, h, s


def gen(npz, kind, nstep, out):
    z = np.load(npz)
    li, h, s = order(z)
    ctrl, data = [], []
    if kind == "dn":
        for t in range(nstep):
            ki, ks, qi, qs = z["ki"][li, s, t, h], z["ks"][li, s, t, h], z["qi"][li, s, t, h], z["qs"][li, s, t, h]
            w = 0
            for m in range(8):
                w |= int(ki[m]) << (7 * m)
                w |= int(ks[m] < 0) << (56 + m)
                w |= int(qi[m]) << (64 + 7 * m)
                w |= int(qs[m] < 0) << (120 + m)
            w |= int(z["di"][li, s, t, h]) << 128
            w |= int(z["bj"][li, s, t, h]) << 133
            ctrl.append(f"{w:040x}")
            v = z["v"][li, s, t, h]
            for b in range(16):
                x = 0
                for l in range(8):
                    x |= (int(v[b * 8 + l]) & 0xFFFFF) << (20 * l)
                data.append(f"{x:040x}")
    else:
        for t in range(nstep):
            a, b = int(z["a"][li, s, h, t]), int(z["b"][li, s, h, t])
            ctrl.append(f"{(b << 17) | a:09x}")
            for arr in ("q", "k", "v"):
                row = z[arr][li, s, h, t]
                for bt in range(16):
                    x = 0
                    for l in range(8):
                        x |= (int(row[bt * 8 + l]) & 0xFFFF) << (16 * l)
                    data.append(f"{x:032x}")
    open(out + "_ctrl.hex", "w").write("\n".join(ctrl) + "\n")
    open(out + "_data.hex", "w").write("\n".join(data) + "\n")
    print(out, "trace", (li, h, s), "steps", nstep)


def h8(vals):
    d = hashlib.sha256(np.asarray(vals, dtype="<i8").tobytes()).digest()
    return int.from_bytes(d[:8], "big")


def check(npz, kind, nstep, log, out_json):
    z = np.load(npz)
    yh = z["y_hash"].astype(np.int64)
    T = z["y_hash"].shape[-1] if z["y_hash"].ndim > 1 else None
    txt = open(log, errors="replace").read()
    m = re.search(r"XPROP_SUMMARY (\{.*\})", txt)
    summ = json.loads(m.group(1)) if m else {"error": "no XPROP_SUMMARY (simulation did not finish)"}
    ys = {}
    for ln in txt.splitlines():
        if ln.startswith("Y "):
            p = ln.split()
            ys.setdefault(int(p[1]), []).extend(int(x) for x in p[2:10])
    flat = yh.reshape(-1)
    bad = 0
    for t in range(nstep):
        got = h8(ys.get(t, [])) if len(ys.get(t, [])) == 128 else None
        bad += got is None or got != (int(flat[t]) & (2**64 - 1))
    summ.update({"kind": kind, "archive": npz.split("/")[-1], "trace_j": 0, "steps_compared": nstep,
                 "y_hash_mismatch": bad, "xbad_lines": [ln for ln in txt.splitlines() if ln.startswith("XBAD")][:20],
                 "pass": bool(m) and summ.get("x_or_z_cycles", 1) == 0 and bad == 0})
    json.dump(summ, open(out_json, "w"), indent=1)
    print(json.dumps(summ)[:600])
    return 0 if summ["pass"] else 1


if __name__ == "__main__":
    if sys.argv[1] == "gen":
        gen(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5])
    else:
        sys.exit(check(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], sys.argv[6]))
