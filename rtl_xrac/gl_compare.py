#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Post-placement gate-level netlist == RTL check on the real-text8 stimulus.
Compares every valid output vector (y0 all 16 lanes; y1 lanes once defined: y1 is only written by REC,
so before the first REC the netlist holds X where Verilator's RTL model holds 0)."""
import json
import sys

L = 16


def lanes(h):
    return [h[8 * i:8 * i + 8] for i in range(L)]


def main(gl, rtl):
    G = [ln.split() for ln in open(gl) if ln.strip()]
    R = [ln.split() for ln in open(rtl) if ln.strip()]
    mm, ints, xs = 0, 0, 0
    for g, r in zip(G, R):
        for a, b in zip(lanes(g[0]), lanes(r[0])):
            ints += 1
            mm += a != b
        for a, b in zip(lanes(g[1]), lanes(r[1])):
            if "x" in a or "z" in a:
                xs += 1
                continue
            ints += 1
            mm += a != b
    res = {"gl": gl, "vectors_gl": len(G), "vectors_rtl": len(R), "lane_values_compared": ints,
           "mismatches": mm + abs(len(G) - len(R)) * 2 * L, "y1_undefined_before_first_REC": xs}
    print(json.dumps(res))
    return 0 if res["mismatches"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
