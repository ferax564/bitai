#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Vectors for dn_head32k (tb_head32k.cpp). Golden = frozen dn_unbuf_b16; a silent tick is one oracle step with di=17, bj=5 (the T1-A definition).
usage: head32k_vectors.py <repo_root> <out_dir>
active.bin: first 64 steps of C128_s0_P64 trace 0, no gaps (hashes must equal the archive's y_hash).
wake.bin:   48 steps with silent gaps (0 .. 14,000 ticks, incl. idle death), forced exponent rescales, di=17 used as an event.
record (int64): gap, ki[8], ks[8], qi[8], qs[8], di, bj, v[128], y_hash"""
import json
import os
import sys

import numpy as np

root, out = sys.argv[1:3]
sys.path.insert(0, os.path.join(root, "tools"))
import bench_m10b_preroute_qual as g  # noqa: E402

g.LOG2A = np.append(np.asarray(g.LOG2A)[:17], -128)
z = np.load(os.path.join(root, "results/m10b_preroute/rtl_vectors/C128_s0_P64.npz"))
li, h, s = (int(x) for x in z["order_lhs"][0])
NM = ("ki", "ks", "qi", "qs", "v", "di", "bj")
base = {n: z[n][li, s, :, h].astype(np.int64) for n in NM}


def rec(tr, t, gap, y):
    hsh = g.h8(y)
    return [int(gap), *tr["ki"][t], *tr["ks"][t], *tr["qi"][t], *tr["qs"][t], int(tr["di"][t]), int(tr["bj"][t]), *tr["v"][t],
            hsh - (1 << 64) if hsh >> 63 else hsh]


def run(tr, gaps):
    rows, idx = {n: [] for n in NM}, []
    tickrow = {"ki": np.arange(8), "ks": np.ones(8, int), "qi": np.arange(8), "qs": np.ones(8, int), "v": np.zeros(128, int), "di": 17, "bj": 5}
    for t, gp in enumerate(gaps):
        for _ in range(gp):
            for n in NM:
                rows[n].append(tickrow[n])
        idx.append(len(rows["di"]))
        for n in NM:
            rows[n].append(tr[n][t])
    big = {n: np.array(rows[n], dtype=np.int64) for n in NM}
    ys, *_ = g.dn_unbuf_b16(big, 128, 8)
    return [rec(tr, t, gp, ys[i]) for t, (gp, i) in enumerate(zip(gaps, idx))], [ys[i] for i in idx]


os.makedirs(out, exist_ok=True)
act, _ = run(base, [0] * 64)
want = z["y_hash"][0, :64].astype(np.uint64)
assert all((r[-1] & (2**64 - 1)) == int(w) for r, w in zip(act, want)), "active golden != archive y_hash"
w = {n: base[n][:48].copy() for n in NM}
gaps = [0, 0, 0, 1, 5, 0, 37, 300, 0, 2000, 0, 0, 14000, 0, 0, 3, 0, 128, 129, 0, 4000, 0, 0, 2, 0, 900, 0, 0, 0, 12000] + [0, 7] * 9
w["di"][[5, 17, 31]] = 17
w["v"][20:24] = np.clip(w["v"][20:24] * 40, -(1 << 19), (1 << 19) - 1)   # large values: exponent rescales
w["bj"][20:24] = 0
lams = []
wk, ys = run(w, gaps)
# the gaps must matter: without them the outputs differ
ng, ys0 = run(w, [0] * 48)
changed = sum(a[-1] != b[-1] for a, b in zip(wk, ng))
assert changed > 10, changed
for n, r in (("active", act), ("wake", wk)):
    np.array(r, dtype=np.int64).tofile(os.path.join(out, n + ".bin"))
st = {"active_steps": len(act), "wake_steps": len(wk), "silent_ticks": sum(gaps), "max_gap": max(gaps), "steps_changed_by_gaps": changed,
      "all_zero_outputs_after_gap": sum(1 for gp, y in zip(gaps, ys) if gp >= 4000 and not np.any(y))}
json.dump(st, open(os.path.join(out, "vectors.json"), "w"), indent=1)
print(st)
