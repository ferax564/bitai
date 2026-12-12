#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Golden per-step bank ADDRESS digests (read sequence, write sequence) from the frozen Python tiles, plus the DN
dense-vs-sparse control (dn_dense_b16 per-step state / y digests). Instruments Banks only; arithmetic untouched."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import bench_m10b_preroute_qual as g  # noqa: E402

LOG = {"r": [], "w": []}


class RecBanks(g.Banks):
    def rd(self, i):
        LOG["r"].extend(range(i * self.bpr, (i + 1) * self.bpr))
        return super().rd(i)

    def wr(self, i, row):
        LOG["w"].extend(range(i * self.bpr, (i + 1) * self.bpr))
        return super().wr(i, row)


g.Banks = RecBanks
src, dst, name = sys.argv[1], sys.argv[2], sys.argv[3]
z = np.load(os.path.join(src, name + ".npz"))
N, T = z["y_hash"].shape
ah = np.zeros((N, T, 2), dtype=np.uint64)
dense = np.zeros((N, T, 2), dtype=np.uint64)
drain_ah = np.zeros((N, 2), dtype=np.uint64)
bad = 0
for j, (li, h, s) in enumerate(z["order_lhs"]):
    LOG["r"].clear(); LOG["w"].clear()
    if "ki" in z.files:
        tr = {nm: z[nm][li, s, :, h].astype(np.int64) for nm in ("ki", "ks", "qi", "qs", "v", "di", "bj")}
        im = z["init_mem"][j] if "init_mem" in z.files else None
        ys, dg, led, _, _ = g.dn_unbuf_b16(tr, 128, 8, init_mem=im)
        yd, dd, _, _ = g.dn_dense_b16(tr, 128, 8)
        dense[j, :, 0] = [g.h8(y) for y in yd]
        dense[j, :, 1] = dd
        bad += int([g.h8(y) for y in ys] != z["y_hash"][j].tolist())
    else:
        tr = {nm: z[nm][li, s, h].astype(np.int64) for nm in ("q", "k", "v", "a", "b")}
        ys, dg, led, drain, _, _, _ = g.gdn_la_i16(tr)
        bad += int([g.h8(y) for y in ys] != z["y_hash"][j].tolist())
    ri = wi = 0
    for t, (r, w) in enumerate(led):
        ah[j, t, 0] = g.h8(LOG["r"][ri:ri + r]); ah[j, t, 1] = g.h8(LOG["w"][wi:wi + w])
        ri += r; wi += w
    if "ki" not in z.files:
        drain_ah[j] = (g.h8(LOG["r"][ri:]), g.h8(LOG["w"][wi:]))
    assert ri <= len(LOG["r"]) and wi <= len(LOG["w"])
os.makedirs(os.path.join(dst, name), exist_ok=True)
ah.view(np.int64).tofile(os.path.join(dst, name, "addr_hash.bin"))
if "ki" in z.files:
    dense.view(np.int64).tofile(os.path.join(dst, name, "dense_hash.bin"))
else:
    drain_ah.view(np.int64).tofile(os.path.join(dst, name, "drain_addr_hash.bin"))
print(name, "golden addr digests:", N, "x", T, "self-replay y mismatches:", bad)
assert bad == 0
