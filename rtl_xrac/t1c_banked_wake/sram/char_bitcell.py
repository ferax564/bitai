#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""T1-C S0.1: sky130 6T bitcell (sram_sp_cell_opt1 device sizes) hold leakage and hold SNM vs VDD, ngspice. Boat VM only.
Bit lines precharged to VDD (worst case) or left floating; also checks that instance multiplier m=127 scales exactly.
usage: char_bitcell.py <out.json>"""
import json
import os
import re
import subprocess
import sys
import tempfile

LIB = os.path.expanduser("~/sram_work/pdk/sky130A/libs.tech/ngspice/sky130.lib.spice")
SUB = """.subckt cell BL BR VDD VSS WL Q QB
X0 QB WL BR VSS sky130_fd_pr__special_nfet_pass l=0.15 w=0.14
X1 Q QB VSS VSS sky130_fd_pr__special_nfet_latch l=0.15 w=0.21
X2 BL WL Q VSS sky130_fd_pr__special_nfet_pass l=0.15 w=0.14
X5 VDD Q QB VDD sky130_fd_pr__special_pfet_pass l=0.15 w=0.14
X6 Q QB VDD VDD sky130_fd_pr__special_pfet_pass l=0.15 w=0.14
X7 VSS Q QB VSS sky130_fd_pr__special_nfet_latch l=0.15 w=0.21
.ends
.subckt inv A Y BL VDD
Xn Y A 0 0 sky130_fd_pr__special_nfet_latch l=0.15 w=0.21
Xp Y A VDD VDD sky130_fd_pr__special_pfet_pass l=0.15 w=0.14
Xa Y 0 BL 0 sky130_fd_pr__special_nfet_pass l=0.15 w=0.14
.ends
"""


def spice(body, corner, temp, ctl):
    with tempfile.TemporaryDirectory() as d:
        open(d + "/a.sp", "w").write(f'* t\n.lib "{LIB}" {corner}\n.temp {temp}\n.options gmin=1e-18 abstol=1e-18 reltol=1e-5\n'
                                     f"{SUB}{body}\n.control\n{ctl}\nquit\n.endc\n.end\n")
        return subprocess.run(["ngspice", "-b", d + "/a.sp"], capture_output=True, text=True, cwd=d).stdout, \
            (open(d + "/o.txt").read() if os.path.exists(d + "/o.txt") else "")


VS = [1.8, 1.5, 1.2, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]


def leak(corner, temp):
    body = """Vd vdd 0 1.8
Vm vm 0 0
Vp vdd p 0
Vf vdd f 0
Vl vdd l 0
Xp p p p 0 0 q1 qb1 cell
Xf fb fr f 0 0 q2 qb2 cell
Cf fb 0 1f
Cg fr 0 1f
Xl l l l 0 0 q3 qb3 cell m=127
.nodeset v(q1)=1.8 v(qb1)=0 v(q2)=1.8 v(qb2)=0 v(q3)=1.8 v(qb3)=0
"""
    ctl = "dc Vd 1.8 0.35 -0.05\nset wr_singlescale\nwrdata o.txt i(Vp) i(Vf) i(Vl) v(q1) v(qb1)"
    out, txt = spice(body, corner, temp, ctl)
    rows = [list(map(float, l.split())) for l in txt.splitlines() if l.strip()]
    if not rows:
        return {"error": out[-800:]}
    r = {}
    for v in VS:
        x = min(rows, key=lambda y: abs(y[0] - v))
        r[f"{v}"] = {"P_hold_BLprecharged_pW": x[1] * v * 1e12, "P_hold_BLfloating_pW": x[2] * v * 1e12,
                     "m127_over_127x": x[3] / 127 / x[1], "q": x[4], "qb": x[5]}
    return r


def snm(corner, temp, v):
    """hold SNM: largest square inside the butterfly of the half-cell inverter with its off access device, BL = VDD."""
    body = f"Vd vdd 0 {v}\nVi a 0 0\nX1 a y vdd vdd inv\n"
    out, txt = spice(body, corner, temp, f"dc Vi 0 {v} {v/400}\nset wr_singlescale\nwrdata o.txt v(y)")
    xs, ys = zip(*[tuple(map(float, l.split()[:2])) for l in txt.splitlines() if l.strip()])
    best = 0.0   # symmetric cell: noise n on both inputs; find the largest n with 3 crossings (bistable)

    def f(x):
        x = min(max(x, xs[0]), xs[-1])
        i = min(int(x / v * 400), len(xs) - 2)
        return ys[i] + (ys[i + 1] - ys[i]) * (x - xs[i]) / (xs[i + 1] - xs[i])
    for k in range(1, 400):
        n = k * v / 800
        hi = v            # iterate the loop from the stored 1 with adverse series noise
        for _ in range(300):
            lo = f(hi - n)
            hi = f(lo + n)
        if hi - lo < 0.1 * v:
            break
        best = n
    return best


res = {"cell": "6T sky130_fd_bd_sram sram_sp_cell_opt1 sizes", "models": "sky130A libs.tech/ngspice (ciel e8294524e5f67c533c5d0c3afa0bcc5b2a5fa066)",
       "leak": {}, "hold_snm_V": {}}
for c, t in (("tt", 25), ("ff", 25), ("ss", 25), ("tt", 85)):
    res["leak"][f"{c}_{t}C"] = leak(c, t)
for c in ("tt", "sf", "fs"):
    for v in (1.8, 1.0, 0.8, 0.6, 0.5, 0.4):
        res["hold_snm_V"][f"{c}_25C_{v}"] = snm(c, 25, v)
json.dump(res, open(sys.argv[1], "w"), indent=1)
