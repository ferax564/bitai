#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Convert the six frozen .npz RTL archives into raw little-endian int64 arrays + meta.txt for the C++ testbenches,
validating every stimulus precondition the RTL relies on (distinct K/Q indices, unit signs, operand ranges)."""
import os
import sys

import numpy as np

src, dst = sys.argv[1], sys.argv[2]
for name in ("C128_s0_P64", "C128_s0_P128", "directed_dn_edge", "H128_s0_P64", "H128_s0_P128", "directed_gdn_edge"):
    z = np.load(os.path.join(src, name + ".npz"))
    od = os.path.join(dst, name)
    os.makedirs(od, exist_ok=True)
    meta = []
    for k in z.files:
        a = np.ascontiguousarray(z[k])
        a64 = a.view(np.int64) if a.dtype == np.uint64 else a.astype(np.int64)
        a64.tofile(os.path.join(od, k + ".bin"))
        meta.append(f"{k} {a.ndim} " + " ".join(str(d) for d in a.shape))
    open(os.path.join(od, "meta.txt"), "w").write("\n".join(meta) + "\n")
    if "ki" in z.files:  # DN preconditions
        ki, qi = z["ki"].astype(np.int64), z["qi"].astype(np.int64)
        assert all((np.sort(x, -1)[..., 1:] != np.sort(x, -1)[..., :-1]).all() for x in (ki, qi)), "duplicate K/Q"
        assert set(np.unique(z["ks"])) <= {-1, 1} and set(np.unique(z["qs"])) <= {-1, 1}, "non-unit sign"
        assert ki.max() < 128 and qi.max() < 128 and z["di"].max() <= 16 and z["bj"].max() < 16
        assert np.abs(z["v"]).max() < (1 << 19), "v exceeds 20-bit lane"
    else:  # GDN preconditions
        for k in ("q", "k", "v"):
            assert z[k].dtype == np.int16
        assert np.abs(z["q"].astype(np.int64)).max() <= 16384 and np.abs(z["k"].astype(np.int64)).max() <= 16384
        assert z["a"].min() >= 0 and z["a"].max() <= 32768 and z["b"].min() >= 0 and z["b"].max() <= 32768
    print(name, "ok:", ", ".join(meta))
