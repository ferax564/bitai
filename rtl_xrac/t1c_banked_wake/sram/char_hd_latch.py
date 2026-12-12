#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""T1-C S0.1 cross-calibration: the retention BASELINE (sky130_fd_sc_hd__dlxtp_1 latch, hd Liberty leakage) re-simulated with
the SAME ngspice models used for the SRAM, so that SRAM-vs-latch leakage is compared on one model basis. Boat VM only.
usage: char_hd_latch.py <liberty> <out.json>"""
import json
import os
import re
import subprocess
import sys
import tempfile

LIB = os.path.expanduser("~/sram_work/pdk/sky130A/libs.tech/ngspice/sky130.lib.spice")
HD = os.path.expanduser("~/sram_work/pdk/sky130A/libs.ref/sky130_fd_sc_hd/spice/sky130_fd_sc_hd.spice")
sub = re.search(r"^\.subckt sky130_fd_sc_hd__dlxtp_1 .*?^\.ends", open(HD).read(), re.M | re.S | re.I).group(0)
ports = re.sub(r"\n\+", " ", sub).splitlines()[0].split()[2:]
res = {"ports": ports, "spice_nW": {}, "devices": sorted(set(re.findall(r"sky130_fd_pr__\w+", sub)))}
with tempfile.TemporaryDirectory() as d:
    body, meas = [], []
    for q in (0, 1):
        for dd in (0, 1):
            n = f"q{q}d{dd}"
            net = {"D": f"d{n}", "GATE": "g", "VGND": "0", "VNB": "0", "VPB": f"p{n}", "VPWR": f"p{n}", "Q": f"o{n}"}
            body += [f"V{n} p{n} 0 1.8", f"Vd{n} d{n} 0 PWL(0 {1.8*q} 6n {1.8*q} 6.1n {1.8*dd})",
                     f"X{n} " + " ".join(net[p] for p in ports) + " sky130_fd_sc_hd__dlxtp_1"]
            meas += [f"meas tran i{n} AVG i(V{n}) from=1u to=2u", f"meas tran s{n} FIND v(o{n}) AT=2u"]
    open(d + "/.spiceinit", "w").write("set ngbehavior=hsa\nset ng_nomodcheck\n")
    open(d + "/a.sp", "w").write(f'* t\n.lib "{LIB}" tt\n.temp 25\n.options gmin=1e-18 abstol=1e-16 chgtol=1e-18 method=gear\n{sub}\n' + "\n".join(body) +
                                 "\nVg g 0 PWL(0 0 1n 0 1.1n 1.8 4n 1.8 4.1n 0)\n.control\ntran 1n 2u\n" + "\n".join(meas) + "\nquit\n.endc\n.end\n")
    o = subprocess.run(["ngspice", "-b", d + "/a.sp"], capture_output=True, text=True, cwd=d).stdout
    g = {m.group(1): float(m.group(2)) for m in re.finditer(r"^(\w+)\s*=\s*([-+.eE\d]+)", o, re.M)}
    for q in (0, 1):
        for dd in (0, 1):
            n = f"q{q}d{dd}"
            res["spice_nW"][f"GATE=0,D={dd},Q={q}"] = {"P_nW": -g[f"i{n}"] * 1.8e9, "v_q": g[f"s{n}"]}
lib = open(sys.argv[1]).read()
c = lib[lib.index('cell ("sky130_fd_sc_hd__dlxtp_1")'):]
c = c[:c.index("pg_pin")] if "pg_pin" in c[:6000] else c[:6000]
res["liberty_nW"] = {re.sub(r"\s+", " ", w): float(v) for v, w in re.findall(r"leakage_power \(\) \{\s*value : ([0-9.eE+-]+);\s*when : \"([^\"]+)\"", c)}
m = re.search(r"cell_leakage_power : ([0-9.eE+-]+)", lib[lib.index('cell ("sky130_fd_sc_hd__dlxtp_1")'):])
res["liberty_cell_leakage_nW"] = float(m.group(1))
json.dump(res, open(sys.argv[2], "w"), indent=1)
print(json.dumps(res, indent=1))
