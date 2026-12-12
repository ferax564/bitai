#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""T1-C Phase 2 step 1: ngspice on the shipped SRAM22 512x128m4w8 transistor netlist (boat VM only).
usage: char_sram22.py <out_dir> [probe]      env: CORNER (tt|ff) TEMP_C WC(1|0)
The shipped netlist is flattened and reduced by SYMMETRY only, with multiplicity (m) on every device, so device count and
all gate / junction / leakage loads are those of the full macro:
 * the test data alternate bit by bit, so the 128 data slices are 2 classes of 64 electrically identical slices (same inputs, same internal
   voltages): slices 0 and 1 are simulated with m = 64; likewise 1 of the 16 identical byte-write drivers with m = 16;
 * two exercised rows are explicit, the other 126 become two never-selected rows with m = 63 (one holds 0, one holds 1);
 * parallel fingers with identical terminals are merged (m summed). Devices with drain == source (straps, capacitance only) are dropped.
Netlist has AD=PD=0: WC=1 adds estimated wire + diffusion capacitance.
probe: short run that reports which word line each test address raises."""
import json
import os
import re
import subprocess
import sys

import sky130_flat_models as fm

out = os.path.abspath(sys.argv[1])
PROBE = len(sys.argv) > 2
WC = int(os.environ.get("WC", "1"))
CORNER, TEMP, V = os.environ.get("CORNER", "tt"), os.environ.get("TEMP_C", "25"), 1.8
ROWS, COLS, NB = 128, 512, 128
KEEP = [int(x) for x in os.environ.get("KEEP_ROWS", "0,1").split(",")]   # word lines of addresses 0 and 4
LUMP = [r for r in (60, 61, 62) if r not in KEEP][:2]
os.makedirs(out, exist_ok=True)
SRC = os.path.expanduser("~/sram_work/sram22/sram22_512x128m4w8/sram22_512x128m4w8.spice")
CELL = ["X0 QB WL BR VNB sky130_fd_pr__special_nfet_pass l=0.150 w=0.140", "X1 Q QB VSS VNB sky130_fd_pr__special_nfet_latch l=0.150 w=0.210",
        "X2 BL WL Q VNB sky130_fd_pr__special_nfet_pass l=0.150 w=0.140", "X5 VDD Q QB VPB sky130_fd_pr__special_pfet_pass l=0.150 w=0.140",
        "X6 Q QB VDD VPB sky130_fd_pr__special_pfet_pass l=0.150 w=0.140", "X7 VSS Q QB VNB sky130_fd_pr__special_nfet_latch l=0.150 w=0.210"]
lines = []
for ln in open(SRC):
    ln = ln.rstrip("\n")
    if not ln.strip() or ln.startswith("*"):
        continue
    if ln.startswith("+"):
        lines[-1] += " " + ln[1:].strip()
    else:
        lines.append(ln.strip())
subs, cur = {}, None
for l in lines:
    t = l.split()
    if t[0].upper() == ".SUBCKT":
        cur = t[1]
        subs[cur] = (t[2:], [])
    elif t[0].upper() == ".ENDS":
        cur = None
    elif cur:
        subs[cur][1].append(t)
TOP = "sram22_512x128m4w8"
ports = [p for p in subs[TOP][0] if not re.match(r"(din|dout)\[(?!0\]|1\])|wmask\[(?!0\])", p)]
NS, NBYTE = 64, 16
GLOB, dev, stats = {"vdd": "vdd", "vss": "0"}, {}, {"prim": 0, "dropped": 0}


def flat(sub, conn, pre, mult):
    for t in subs[sub][1]:
        name, kid = t[0], t[-1]
        m = mult
        prim = next((x for x in t if x.startswith("sky130_fd_pr__")), None)
        if prim:
            k = t.index(prim)
            d, g, so, bk = (conn.get(x, f"{pre}{x}") for x in t[1:k])
            if d == so:
                stats["dropped"] += m
                continue
            par = dict(x.split("=") for x in t[k + 1:])
            key = (*sorted((d, so)), g, bk, prim, par["w"], par["l"], par.get("nf", "1"))
            dev[key] = dev.get(key, 0) + m
            stats["prim"] += m
            continue
        if re.search(r"strap|colend|rowtap", kid):
            continue
        if sub == "col_peripherals":
            q = re.match(r"Xcol_group_(\d+)$", name)
            if q:
                if int(q.group(1)) > 1:
                    continue
                m *= NS
            q = re.match(r"Xwmask_and_(\d+)$", name)
            if q:
                if int(q.group(1)):
                    continue
                m *= NBYTE
        if sub.startswith("dff_array_16"):
            if name != "Xdff_0":
                continue
            m *= NBYTE
        if sub == "sp_cell_array":
            blk = next((x for x in t if re.match(r"bl\[\d+\]$", x)), None)
            if blk:
                if int(blk[3:-1]) > 7:
                    continue
                m *= NS
            q = re.match(r"Xcell_\d+_(\d+)$", name)
            if q:
                wl = int(next(x for x in t if x.startswith("wl["))[3:-1])
                if wl in LUMP:
                    m *= M[wl]
                elif wl not in KEEP:
                    continue
                cells.append((f"c{wl}_{q.group(1)}_", wl))
                nm = cells[-1][0]
                sp, _ = subs["sram_sp_cell"]
                c = dict(zip(sp, (conn.get(x, f"{pre}{x}") for x in t[1:-1])))
                for x in CELL:
                    xt = x.split()
                    n4 = [c.get(y, nm + y.lower()) for y in xt[1:5]]
                    dev[(*sorted((n4[0], n4[2])), n4[1], n4[3], xt[5], xt[7][2:], xt[6][2:], "1")] = m
                    stats["prim"] += m
                continue
        cp = subs[kid][0]
        assert len(cp) == len(t) - 2, (sub, name)
        flat(kid, {p: conn.get(x, f"{pre}{x}") for p, x in zip(cp, t[1:-1])}, f"{pre}{name[1:] if sub not in (TOP,) else ''}.", m)


san = lambda n: re.sub(r"[^A-Za-z0-9_]", "_", n)
M = {LUMP[0]: (ROWS - 2) // 2, LUMP[1]: ROWS - 2 - (ROWS - 2) // 2}
cells = []
flat("sram22_inner", {**{p: p for p in subs["sram22_inner"][0]}, "vdd": "vdd", "vss": "0"}, "", 1)
keep = []
for i, ((a, b, g, bk, mod, w, l, nf), m) in enumerate(dev.items()):
    nft = "" if nf == "1" or "special" in mod else f" nf={nf}"
    keep.append(f"M{i} {san(a) if a != '0' else 0} {san(g) if g != '0' else 0} {san(b) if b != '0' else 0} {san(bk) if bk != '0' else 0} {mod}__model l={l} w={w}{nft} m={m}")
if WC:
    blc, wlc = ROWS * (1.58 * 0.20 + 0.15), COLS * 1.2 * 0.20
    for c in range(8):
        keep += [f"Cb{c} bl_{c}_ 0 {blc*NS:.1f}f", f"Cr{c} br_{c}_ 0 {blc*NS:.1f}f"]
    keep += [f"Cw{r} wl_{r}_ 0 {wlc:.0f}f" for r in range(ROWS)]
    keep += [f"Cq{i} {n} 0 {wlc:.0f}f" for i, n in enumerate(["pc_b", "sense_en", "write_driver_en", *[f"col_sel_{i}_" for i in range(4)], *[f"col_sel_b_{i}_" for i in range(4)]])]
    keep += [f"Crb rbl 0 {blc:.1f}f"]
assert len(cells) == 4 * 8, len(cells)
names = {x for l in keep for x in l.split()[1:5]}
for n in ("wl_0_", "pc_b", "sense_en", "write_driver_en", "bl_0_", "rbl", "din_1_", "dout_1_", "wmask_0_", "col_sel_b_3_"):
    assert n in names, n
print(f"full-macro transistors represented={stats['prim']} simulated devices={len(dev)} dropped_ds_tied={stats['dropped']} wirecap={WC}", flush=True)
fm.models(CORNER, f"{out}/models.sp")
open(f"{out}/net.sp", "w").write("\n".join(keep) + "\n")

T, PU = 40.0, 100.0   # PU: 20 ns supply ramp from 0 V (transient power-up; the DC operating point of the full macro does not converge)
A5, B5 = int("5" * 32, 16), int("A" * 32, 16)
# name, ce, we, addr, din, expected dout
ops = [("rst", 0, 0, 0, A5, None), ("w_first", 1, 1, 0, A5, None), ("w_flip", 1, 1, 0, B5, None), ("r_B5", 1, 0, 0, B5, B5), ("r_same", 1, 0, 0, B5, B5),
       ("w_row1", 1, 1, 4, A5, None), ("r_flip_a", 1, 0, 4, A5, A5), ("r_flip_b", 1, 0, 0, A5, B5), ("r_flip_c", 1, 0, 4, A5, A5),
       ("idle_clk", 0, 0, 4, A5, None), ("idle_bus_toggle_a", 0, 0, 507, B5, None), ("idle_bus_toggle_b", 0, 0, 4, A5, None)]
if PROBE:
    ops = ops[:1] + [("w_first", 1, 1, 0, A5, None), ("w_row1", 1, 1, 4, A5, None)]
n1 = len(ops)
t1 = T * n1 + PU
tA = t1 + 5e6
post = [] if PROBE else [("r_after_5ms_row0", 1, 0, 0, A5, B5), ("r_after_5ms_row1", 1, 0, 4, A5, A5)]
t0s = [T * k + PU for k in range(n1)] + [tA + T * k for k in range(len(post))]
ops += post
tend = t0s[-1] + T


def pwl(bits):
    s, cur = f"0 {bits[0]*V}", bits[0]
    for k in range(1, len(bits)):
        if bits[k] != cur:
            t = t0s[k] - 8
            s += f" {t}n {cur*V} {t+0.2:.1f}n {bits[k]*V}"
            cur = bits[k]
    return s


src = []
for i, p in enumerate(ports):
    m = re.match(r"(\w+)\[(\d+)\]", p)
    b, k = (m.group(1), int(m.group(2))) if m else (p, 0)
    p = san(p)
    if b == "dout":
        src.append(f"Cd{k} {p} 0 {10*NS}f")
    elif b in ("vdd", "vss"):
        pass
    elif b == "clk":
        src.append("Vclk clk 0 PWL(0 0" + "".join(f" {t}n 0 {t+.2:.1f}n {V} {t+20}n {V} {t+20.2:.1f}n 0" for t in t0s) + ")")
    elif b == "rstb":
        src.append(f"Vrstb rstb 0 PWL(0 0 {PU+25}n 0 {PU+25.2:.1f}n {V})")
    else:
        bits = [{"ce": o[1], "we": o[2], "addr": (o[3] >> k) & 1, "din": (o[4] >> k) & 1, "wmask": 1}[b] for o in ops]
        src.append(f"Vi{i} {p} 0 PWL({pwl(bits)})")
# The macro is self-timed by ~100 ps pulses on fF nodes (charge < chgtol), which ngspice may step over: a dummy source with
# breakpoints every 25 ps for 4 ns after each clock edge forces the time step down there.
bp = [t + .05 + .025 * i for a in t0s for t, n in ((a, 160), (a + 20, 80)) for i in range(n)]
src.append("Vbp bp 0 PWL(0 0\n+ " + "\n+ ".join(" ".join(f"{t:.3f}n {1e-6 * (i % 2):g}" for i, t in list(enumerate(bp))[j:j + 8]) for j in range(0, len(bp), 8)) + ")\nRbp bp 0 1k")
meas = [f"meas tran e{k} INTEG i(Vvdd) from={t0s[k]-10}n to={t0s[k]+T-10}n" for k in range(len(ops))]
win = [("s1", t1 + 400, t1 + 1000), ("s2", t1 + 1e4, t1 + 2e4), ("s3", t1 + 1e5, t1 + 2e5), ("s4", t1 + 1e6, t1 + 2e6), ("s5", tA - 1e6, tA - 100)]
if not PROBE:
    meas += [f"meas tran {n} AVG i(Vvdd) from={a}n to={b}n" for n, a, b in win]
reads = [k for k, o in enumerate(ops) if o[5] is not None]
for k in reads:
    meas += [f"meas tran d{k}_{b} FIND v(dout_{b}_) AT={t0s[k]+30}n" for b in range(2)]
if PROBE:
    meas += [f"meas tran w{k}_{r} MAX v(wl_{r}_) from={t0s[k]}n to={t0s[k]+30}n" for k in (1, 2) for r in range(ROWS)]
ns = [f".ic v({n}{'qb' if r == LUMP[0] else 'q'})=0.3" for n, r in cells]
mon = ["v(pc_b)", "v(sense_en)", "v(bl_0_)", "v(br_0_)", "v(rbl)", f"v(c{KEEP[0]}_0_q)", f"v(c{LUMP[0]}_0_q)"]
save = ["i(Vvdd)", "v(clk)"] + mon + ["v(dout_0_)", "v(dout_1_)"] + ([f"v(wl_{r}_)" for r in range(ROWS)] if PROBE else [])
deck = f"""* T1-C SRAM22 512x128m4w8 {CORNER} {V} V
.lib "{fm.LIB}" {CORNER}
.temp {TEMP}
.options klu method=gear reltol=2e-3 abstol=1e-12 vntol=1e-5 chgtol=1e-14 trtol=7 gmin=1e-15 itl1=500 itl4=100
.include "{out}/models.sp"
.include "{out}/net.sp"
Vvdd vdd 0 PWL(0 0 20n {V})
{chr(10).join(src)}
{chr(10).join(ns)}
.save {' '.join(save)}
.control
set num_threads={os.environ.get('NT', '3')}
tran 0.5n {tend}n 0 20u uic
{chr(10).join(meas)}
wrdata {out}/wave.txt i(Vvdd) v(clk) {' '.join(mon)}
quit
.endc
.end
"""
open(f"{out}/tran.sp", "w").write(deck)
open(f"{out}/.spiceinit", "w").write(f"set ngbehavior=hsa\nset ng_nomodcheck\nset num_threads={os.environ.get('NT', '4')}\n")
with open(f"{out}/tran.log", "w") as lf:
    subprocess.run(["ngspice", "-b", f"{out}/tran.sp"], stdout=lf, stderr=lf, cwd=out)
g = {m.group(1): float(m.group(2)) for m in re.finditer(r"^(\w+)\s*=\s*([-+.eE\d]+)", open(f"{out}/tran.log").read(), re.M)}
if PROBE:
    for k in (1, 2):
        print("addr", ops[k][3], "raises wl", [r for r in range(ROWS) if g.get(f"w{k}_{r}", 0) > 0.9])
    sys.exit()
res = {"macro": "sram22_512x128m4w8", "vdd": V, "corner": CORNER, "temp_C": TEMP, "wirecap": WC, "macros_per_32KiB_head": 4}
for k, o in enumerate(ops):
    res[f"E_pJ_{o[0]}"] = -g[f"e{k}"] * V * 1e12 if f"e{k}" in g else None
for n, a, b in win:
    res[f"P_standby_uW_per_macro_{n}"] = -g[n] * V * 1e6 if n in g else None
for k in reads:
    got = [g.get(f"d{k}_{b}", -1) for b in range(2)]
    res[f"ok_{ops[k][0]}"] = all((v > V * .9) if (ops[k][5] >> b) & 1 else (-.1 < v < V * .1) for b, v in enumerate(got))
json.dump(res, open(f"{out}/tran.json", "w"), indent=1)
print(json.dumps(res, indent=1))
