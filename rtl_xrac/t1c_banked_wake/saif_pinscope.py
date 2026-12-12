#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Re-scope a SAIF recorded on the flattened gate-level model: Yosys flatten keeps cell-port aliases as wires named
'<cell>.<PIN>' (e.g. _085076_.A2), which Verilator writes as top-scope nets. OpenSTA resolves those only as instance
pins, so every '<cell>.<PIN>' net is moved into '(INSTANCE <cell> (NET (<PIN> ...)))' under the design scope; all
other nets are left untouched. Activity values are copied verbatim.
T1-B: with the routed netlist given, cells whose (escaped) instance names contain '.' / '[ ]' (RTL ICGs such as
g_beat[0].icg_acc and their CTS copies splitgate_g_beat[0].icg_acc_123) are re-scoped too - only when the prefix is a
real instance of the netlist, so generate-scope nets like g_beat[0].gk_acc stay nets - with '[' ']' SAIF-escaped.
usage: saif_pinscope.py in.saif out.saif [routed.v]"""
import re
import sys

src, dst = sys.argv[1], sys.argv[2]
inst = None
if len(sys.argv) > 3:  # instance names of the routed netlist: "<celltype> <name> (.PIN(..." with <name> possibly \escaped
    # (the first pin connection follows "(" on the same line; requiring "(" at end of line matched nothing, which left
    # int8_tile's pins unscoped -> 24 % activity coverage; dn_cg/gdn40_cg reach 99.8 % without re-scoping)
    inst = set(m.group(1) for m in re.finditer(r"^\s*(?:sky130_fd_sc_hd__\w+|\w+_ASAP7_75t_\w+)\s+\\?(\S+)\s*\(", open(sys.argv[3]).read(), re.M))
    assert inst, "no instances parsed from " + sys.argv[3]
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
    c = m.group(2) if m else None
    if m and (c in inst if inst is not None else "." not in c):
        cells.setdefault(c, []).append(f"     ({m.group(3)} {m.group(4)}")
    else:
        keep.append(ln)
out = lines[:start + 2] + keep + [lines[end]]
for c, pins in cells.items():
    out += [f"   (INSTANCE {c.replace('[', chr(92) + '[').replace(']', chr(92) + ']')}", "    (NET"] + pins + ["    )", "   )"]
out += lines[end + 1:]
open(dst, "w").write("\n".join(out) + "\n")
print(dst, "design nets kept", len(keep), "cell scopes", len(cells), "cell pins", sum(len(v) for v in cells.values()))
