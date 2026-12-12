#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""T1-B body X-prop vectors / check for tb_body_xprop.sv.
gen   <stim> <gold> <wb> <n> <prefix>  -> <prefix>_stim.hex (first n records), <prefix>_gold.hex, <prefix>_meta.json
check <vvp.log> <meta.json> <out.json> -> pass iff all expected outputs checked, 0 X/Z cycles, 0 y0 mismatches"""
import json
import re
import sys

import numpy as np

if sys.argv[1] == "gen":
    stim, gold, wb, n, pfx = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
    rec = 9 + 2 * wb
    raw = open(stim, "rb").read()
    n = min(n, len(raw) // rec)
    W = 16 * wb
    lines, nout = [], 0
    for i in range(n):
        r = raw[i * rec:(i + 1) * rec]
        op, x, ps, w = r[0], int.from_bytes(r[1:5], "little"), int.from_bytes(r[5:9], "little"), int.from_bytes(r[9:], "little")
        nout += op == 3
        lines.append(f"{(op << (64 + W)) | (x << (32 + W)) | (ps << W) | w:x}")
    g = np.fromfile(gold, dtype="<i4").reshape(-1, 16)[:nout]
    open(pfx + "_stim.hex", "w").write("\n".join(lines) + "\n")
    open(pfx + "_gold.hex", "w").write("\n".join(f"{sum((int(v) & 0xFFFFFFFF) << (32 * l) for l, v in enumerate(row)):x}" for row in g) + "\n")
    json.dump({"stim": stim, "records": n, "expected_outputs": nout}, open(pfx + "_meta.json", "w"))
    print(n, nout)
else:
    log, meta, out = sys.argv[2], sys.argv[3], sys.argv[4]
    m = json.load(open(meta))
    r = [json.loads(l) for l in open(log) if l.startswith("{")]
    res = {**m, **(r[-1] if r else {"error": "no result line"})}
    res["pass"] = bool(r) and res["xz_cycles"] == 0 and res["y0_mismatches"] == 0 and res["outputs_checked"] == m["expected_outputs"]
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res))
