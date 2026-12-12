#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""T1-C S0.1: transistor-level ngspice characterization of an OpenRAM sky130 1rw bank (boat VM only).
usage: char_openram.py <sram.sp> <out_dir> <vdd> [wirecap 0|1]
The full periphery (decoder, 129 row drivers, precharge, mux, sense, write, control, flops) is simulated as generated.
Array rows 0 and 1 are kept cell by cell; the other rows are lumped column-wise into two cells per column (one holding 0, one 1)
whose devices carry m, on the never selected word lines 2 and 3. All bit-line devices and all leaking devices are kept (exact for DC and for BL
capacitance). Nothing is scaled up from a smaller bank.
wirecap=1 adds ESTIMATED bit-line (wire + diffusion) and word-line wire capacitance that the schematic netlist lacks."""
import os
import re
import subprocess
import sys

src, out, V = sys.argv[1], sys.argv[2], float(sys.argv[3])
WC = int(sys.argv[4]) if len(sys.argv) > 4 else 1
os.makedirs(out, exist_ok=True)
LIB = os.path.expanduser("~/sram_work/pdk/sky130A/libs.tech/ngspice/sky130.lib.spice")
CORNER, TEMP = os.environ.get("CORNER", "tt"), os.environ.get("TEMP_C", "25")

lines = []
for ln in open(src):
    ln = ln.rstrip("\n")
    if ln.startswith("*") or not ln.strip():
        continue
    if ln.startswith("+") and lines:
        lines[-1] += " " + ln[1:].strip()
    else:
        lines.append(ln)
top = [l.split()[1] for l in lines if l.upper().startswith(".SUBCKT")][-1]
ports = [l.split()[2:] for l in lines if l.upper().startswith(".SUBCKT")][-1]
arr, keep, nlump, ncell, nrows, cells = False, [], 0, 0, 0, []
rows = max(int(m.group(1)) for l in lines if "bitcell_array" in l and l.upper().startswith(".SUBCKT") and "replica" not in l
           for m in re.finditer(r"\bwl_0_(\d+)\b", l)) + 1
for l in lines:
    if l.upper().startswith(".SUBCKT"):
        n = l.split()[1]
        arr = n.endswith("sky130_bitcell_array")
        cols = len(re.findall(r"\bbl_0_\d+\b", l)) if arr else 0
        keep.append(l)
        if arr:
            ncol = cols
        continue
    t = l.split()
    if arr and t[0][0] in "xX" and "sram_sp_cell_opt1" in t[-1]:
        ncell += 1
        r = int([x for x in t if x.startswith("wl_0_")][0].split("_")[-1])
        if r > 3:
            continue
        if r >= 2:   # half of the idle rows hold 1, half hold 0, so both bit lines of a floating pair leak
            keep.append(re.sub(r"\S+$", f"t1c_lump{r}", l))
            cells.append((t[0], r))
            nlump += 1
            continue
        cells.append((t[0], r))
        keep.append(l)
        if WC and r == 0:   # word-line wire on the exercised rows, once per cell (1.2 um pitch)
            keep.append(f"Cw{ncell}_0 wl_0_0 gnd 0.24f")
            keep.append(f"Cw{ncell}_1 wl_0_1 gnd 0.24f")
        continue
    if arr and l.upper().startswith(".ENDS"):
        if WC:
            for c in range(ncol):
                cap = rows * (1.58 * 0.20 + 0.15)   # wire 0.20 fF/um + 0.15 fF/cell diffusion (netlist has AD=PD=0)
                keep += [f"Cbl{c} bl_0_{c} gnd {cap:.2f}f", f"Cbr{c} br_0_{c} gnd {cap:.2f}f"]
        arr = False
    keep.append(l)
# ngspice-42 silently ignores m= on a nested subckt instance (checked: char_bitcell.py m127_over_127x = 1/127) but honours
# it on the device line, so the lumped cell carries m on each of its six devices.
M = {2: (rows - 2) // 2, 3: rows - 2 - (rows - 2) // 2}
for r, m in M.items():
    keep.insert(0, "\n".join([f".subckt t1c_lump{r} BL BR VGND VPWR VPB VNB WL"] + [x + f" m={m}" for x in (
        "X0 Q_bar WL BR VNB sky130_fd_pr__special_nfet_pass w=0.14 l=0.15",
        "X1 Q Q_bar VGND VNB sky130_fd_pr__special_nfet_latch w=0.21 l=0.15",
        "X2 BL WL Q VNB sky130_fd_pr__special_nfet_pass w=0.14 l=0.15",
        "X5 VPWR Q Q_bar VPB sky130_fd_pr__special_pfet_pass w=0.14 l=0.15",
        "X6 Q Q_bar VPWR VPB sky130_fd_pr__special_pfet_pass w=0.14 l=0.15",
        "X7 VGND Q Q_bar VNB sky130_fd_pr__special_nfet_latch w=0.21 l=0.15")] + [".ends"]))
# OpenRAM's sp_lib view of the "noblcon" dummy cell (no bit-line contact, by name) still wires BL/BR to its pass gates. The
# dummy row sits on the replica word line, so it was selected on EVERY access and overwrote rows holding other data.
nb, hit = False, 0
for i, l in enumerate(keep):
    if l.lower().startswith(".subckt"):
        nb = "noblcon" in l.split()[1]
    elif nb and l[0] in "xX":
        k = re.sub(r"\b(BL|BR)\b", r"\1_open", l)
        hit += k != l
        keep[i] = k
assert hit in (2, 4), hit
print(f"top={top} rows={rows} cols={ncol} array_cells={ncell} lumped={nlump} m={M} wirecap={WC}")
assert ncell == rows * ncol and nlump == 2 * ncol, (ncell, rows, ncol, nlump)

T = 40.0
ARR = "xs.xbank0.xbitcell_array.xreplica_bitcell_array.xbitcell_array."
VR = float(os.environ.get("VRET", "0.8"))
D0, D1 = 0x155555555, 0x0AAAAAAAA
NB, NA = len([p for p in ports if p.startswith("din0")]), len([p for p in ports if p.startswith("addr0")])
# name, op (I idle / W / R), addr, din, expected read data
ops = [("idle0", "I", 0, D0, None), ("w_first", "W", 0, D0, None), ("w_flip", "W", 0, D1, None), ("r_D1", "R", 0, 0, D1), ("r_same", "R", 0, 0, D1),
       ("w_row1", "W", 4, D0, None), ("r_flip_a", "R", 4, 0, D0), ("r_flip_b", "R", 0, 0, D1), ("r_flip_c", "R", 4, 0, D0), ("r_flip_d", "R", 0, 0, D1),
       ("idle_clk", "I", 0, 0, None), ("idle_clk_bus_toggle", "I", (1 << NA) - 1, (1 << NB) - 1, None), ("idle_clk_bus_toggle2", "I", 0, 0, None)]
n1 = len(ops)
t1 = T * n1 + 20               # clock stops low here
tA, tB = t1 + 5e6, t1 + 5e6 + 1000  # 5 ms standby at VDD (floating bit lines drift for ms), 1 us ramp to VR
tC, tD = tB + 2e6, tB + 2e6 + 1000  # 2 ms at VR, 1 us ramp back
post = [("r_after_vret_row0", "R", 0, 0, D1), ("r_after_vret_row1", "R", 4, 0, D0), ("idle_end", "I", 0, 0, None)]
t0s = [T * k + 20 for k in range(n1)] + [tD + 100 + T * k for k in range(len(post))]   # posedge times, ns
ops += post
tend = t0s[-1] + T
def pwl(bits):
    """bits[k] applied 5 ns before posedge k."""
    s, cur = f"0 {bits[0]*V}", bits[0]
    for k in range(1, len(bits)):
        if bits[k] != cur:
            t = t0s[k] - 5
            s += f" {t}n {cur*V} {t+0.2}n {bits[k]*V}"
            cur = bits[k]
    return s
src_l = []
for p in ports:
    q = re.sub(r"[\[\]]", "_", p)
    i = int(re.search(r"\[(\d+)\]", p).group(1)) if "[" in p else 0
    if p.startswith("din0"):
        src_l.append(f"V{q} {p} 0 PWL({pwl([(o[3] >> i) & 1 for o in ops])})")
    elif p.startswith("addr0"):
        src_l.append(f"V{q} {p} 0 PWL({pwl([(o[2] >> i) & 1 for o in ops])})")
    elif p == "csb0":   # idles high, so it must follow VDD during the retention dip
        src_l.append(f"Vcsb csbx 0 PWL({pwl([0 if o[1] in 'RW' else 1 for o in ops])})")
        src_l.append(f"Bcsb csb0 0 V=v(csbx)*v(vccd1)/{V}")
    elif p == "web0":
        src_l.append(f"Vweb web0 0 PWL({pwl([0 if o[1] != 'R' else 1 for o in ops])})")
    elif p.startswith("spare_wen"):
        src_l.append(f"V{q} {p} 0 0")
    elif p == "clk0":
        src_l.append("Vclk clk0 0 PWL(0 0" + "".join(f" {t}n 0 {t+0.2}n {V} {t+20}n {V} {t+20.2}n 0" for t in t0s) + ")")
    elif p.startswith("dout"):
        src_l.append(f"C{q} {p} 0 10f")
if WC:   # the replica bit line times precharge and sensing: it must carry the same estimated wire load as a data bit line
    src_l.append(f"Crbl xs.rbl_bl0 0 {rows * (1.58 * 0.20 + 0.15):.2f}f")
meas = [f"meas tran e{k} INTEG i(Vvdd) from={t0s[k]}n to={t0s[k]+T}n" for k in range(len(ops))]
for nm, a, b in (("s1", t1 + 400, t1 + 1000), ("s2", t1 + 1e4, t1 + 2e4), ("s3", t1 + 1e5, t1 + 2e5), ("s4", t1 + 1e6, t1 + 2e6), ("s5", tA - 1e6, tA - 10), ("v1", tB + 1e5, tB + 2e5), ("v2", tC - 1e6, tC - 10)):
    meas.append(f"meas tran {nm} AVG i(Vvdd) from={a}n to={b}n")
reads = [k for k, o in enumerate(ops) if o[1] == "R"]
for k in reads:
    meas += [f"meas tran d{k}_{b} FIND v(dout0[{b}]) AT={t0s[k]+39}n" for b in range(NB - 1)]
deck = f"""* T1-C S0.1 {top} V={V}
.lib "{LIB}" {CORNER}
.temp {TEMP}
.options klu method=gear reltol=1e-3 abstol=1e-14 vntol=1e-6 chgtol=1e-16 gmin=1e-15 itl4=100
.include "{out}/models.sp"
.include "{out}/net.sp"
Vvdd vccd1 0 PWL(0 {V} {tA}n {V} {tB}n {VR} {tC}n {VR} {tD}n {V})
Vvss vssd1 0 0
{chr(10).join(src_l)}
Xs {' '.join(ports)} {top}
{chr(10).join(f".nodeset v({ARR}{n.lower()}.q)={0 if r == 2 else V} v({ARR}{n.lower()}.q_bar)={V if r == 2 else 0}" for n, r in cells)}
.save i(Vvdd) v(clk0) v(xs.p_en_bar0) v(xs.s_en0) v(xs.wl_en0) v(xs.w_en0) v(xs.rbl_bl0) v(xs.xbank0.bl_0_0) v(xs.xbank0.br_0_0) v({ARR}xbit_r2_c0.q) v({ARR}xbit_r3_c0.q) {' '.join(f'v({p})' for p in ports if p.startswith('dout'))}
.control
set num_threads=2
tran 0.5n {tend}n 0 20u
{chr(10).join(meas)}
wrdata {out}/wave.txt i(Vvdd) v(clk0) v(xs.p_en_bar0) v(xs.s_en0) v(xs.wl_en0) v(xs.w_en0) v(xs.rbl_bl0) v(xs.xbank0.bl_0_0) v(xs.xbank0.br_0_0) v({ARR}xbit_r2_c0.q) v({ARR}xbit_r3_c0.q)
quit
.endc
.end
"""
import sky130_flat_models as fm
fm.models(CORNER, f"{out}/models.sp")
keep = [fm.convert(x) for l in keep for x in l.split("\n")]
open(f"{out}/net.sp", "w").write("\n".join(keep) + "\n")
open(f"{out}/tran.sp", "w").write(deck)
if os.environ.get("DECK_ONLY"):
    sys.exit()
open(f"{out}/.spiceinit", "w").write("set ngbehavior=hsa\nset ng_nomodcheck\n")
with open(f"{out}/tran.log", "w") as lf:
    subprocess.run(["ngspice", "-b", f"{out}/tran.sp"], stdout=lf, stderr=lf, cwd=out)
class r: stdout = open(f"{out}/tran.log").read()
g = {m.group(1): float(m.group(2)) for m in re.finditer(r"^(\w+)\s*=\s*([-+.eE\d]+)", r.stdout, re.M)}
res = {"vdd": V, "vret": VR, "corner": CORNER, "temp_C": TEMP, "wirecap": WC, "rows": rows, "cols": ncol}
for k, o in enumerate(ops):
    res[f"E_pJ_{o[0]}"] = -g[f"e{k}"] * V * 1e12 if f"e{k}" in g else None
for nm, v in (("s1", V), ("s2", V), ("s3", V), ("s4", V), ("s5", V), ("v1", VR), ("v2", VR)):
    res[f"P_standby_nW_{nm}"] = -g[nm] * v * 1e9 if nm in g else None
for k in reads:
    got = [g.get(f"d{k}_{b}", -1) for b in range(NB - 1)]
    res[f"ok_{ops[k][0]}"] = all((v > V * 0.9) if (ops[k][4] >> b) & 1 else (-.1 < v < V * 0.1) for b, v in enumerate(got))
import json
json.dump(res, open(f"{out}/tran.json", "w"), indent=1)
print(json.dumps(res, indent=1))
