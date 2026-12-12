#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Merge SAIF files of independent shards of one window (same model, hence identical SAIF layout) into one SAIF:
per net T0/T1/TZ/TX/TB/TC and DURATION are summed position by position (layout identity is asserted).
usage: merge_saif.py out.saif in1.saif in2.saif ..."""
import re
import sys

NET = re.compile(r"^(\s*)\((\S+) \(T0 (\d+)\) \(T1 (\d+)\) \(TZ (\d+)\) \(TX (\d+)\) \(TB (\d+)\) \(TC (\d+)\)\)\s*$")
DUR = re.compile(r"^(\s*)\(DURATION (\d+)\)")
out, ins = sys.argv[1], sys.argv[2:]
layout, acc, dur = None, None, 0
for p in ins:
    lines = open(p).read().splitlines()
    nets = [(i, NET.match(ln)) for i, ln in enumerate(lines)]
    nets = [(i, m) for i, m in nets if m]
    if layout is None:
        layout, acc = lines, [[0] * 6 for _ in nets]
        ref = [(i, m.group(2)) for i, m in nets]
    assert [(i, m.group(2)) for i, m in nets] == ref, f"layout mismatch in {p}"
    for k, (_, m) in enumerate(nets):
        for t in range(6):
            acc[k][t] += int(m.group(3 + t))
    dur += int(next(DUR.match(ln).group(2) for ln in lines if DUR.match(ln)))
res, k = [], 0
for ln in layout:
    m, d = NET.match(ln), DUR.match(ln)
    if d:
        res.append(f"{d.group(1)}(DURATION {dur})")
    elif m:
        a = acc[k]
        k += 1
        res.append(f"{m.group(1)}({m.group(2)} (T0 {a[0]}) (T1 {a[1]}) (TZ {a[2]}) (TX {a[3]}) (TB {a[4]}) (TC {a[5]}))")
    else:
        res.append(ln)
open(out, "w").write("\n".join(res) + "\n")
print(out, "shards", len(ins), "nets", k, "duration_ps", dur)
