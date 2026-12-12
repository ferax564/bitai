#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Re-scope a SAIF recorded on the flattened gate-level model: Yosys flatten keeps cell-port aliases as wires named
'<cell>.<PIN>' (e.g. _085076_.A2), which Verilator writes as top-scope nets. OpenSTA resolves those only as instance
pins, so every '<cell>.<PIN>' net is moved into '(INSTANCE <cell> (NET (<PIN> ...)))' under the design scope; all
other nets are left untouched. Activity values are copied verbatim. usage: saif_pinscope.py in.saif out.saif"""
import re
import sys

src, dst = sys.argv[1], sys.argv[2]
lines = open(src).read().splitlines()
start = next(i for i, ln in enumerate(lines) if re.match(r"\s*\(INSTANCE (?!TOP\b)\S+", ln))
# design-scope NET block: from start+1 '(NET' to its closing ')'
assert lines[start + 1].strip() == "(NET", lines[start + 1]
end = start + 2
while lines[end].strip() != ")":
    end += 1
keep, cells = [], {}
pat = re.compile(r"^(\s*)\((\S+)\.([A-Za-z_][A-Za-z0-9_]*) (\(T0 .*)$")
for ln in lines[start + 2:end]:
    m = pat.match(ln)
    if m and "." not in m.group(2):
        cells.setdefault(m.group(2), []).append(f"     ({m.group(3)} {m.group(4)}")
    else:
        keep.append(ln)
out = lines[:start + 2] + keep + [lines[end]]
for c, pins in cells.items():
    out += [f"   (INSTANCE {c}", "    (NET"] + pins + ["    )", "   )"]
out += lines[end + 1:]
open(dst, "w").write("\n".join(out) + "\n")
print(dst, "design nets kept", len(keep), "cell scopes", len(cells), "cell pins", sum(len(v) for v in cells.values()))
