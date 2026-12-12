#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""M6 Part 3 memory-inclusive accounting: 1-head Shift-DeltaNet tile vs fixed-point multiply GDN head tile.

MEASURED (this directory's rpt/): Yosys coarse cells ($mul) and sky130hd mapped area, OpenROAD post-placement
slack / area, RTL co-sim cycles and SRAM row reads/writes per head-step on the trained-DN4 trace, Icarus
gate-level VCD + OpenSTA report_power (logic power of the placed netlist, tt 25C 1.8V).
MODELED (every constant labeled): state-SRAM energy per row access (Horowitz ISSCC'14 45 nm, CV^2-scaled to
130 nm / 7 nm, same constants as rtl_xrac/system_model.py) and logic 130 nm -> 7 nm scaling.
Writes rpt/dn_system.json and rpt/dn_system_tables.md.
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "rpt")
PERIOD_NS = float(os.environ.get("PERIOD_NS", 20))
TILES = {"dn": "dn_head_tile", "gdn": "gdn_head_tile"}
ROW_BYTES = 32 * 4  # one SRAM row = 32 int32 lanes = 1024 bits

# ------------------------------------------------------------------ MODELED constants (labeled)
HOROWITZ_45_PJ_PER_B = 10.0 / 8  # Horowitz ISSCC'14 45nm 0.9V, 8 KB SRAM, 64-bit access (state bank is 4 KB)
NODES = {"130nm": {"V": 1.8, "nm": 130}, "7nm": {"V": 0.75, "nm": 7}}
LOGIC_7NM_FROM_130 = (0.75 / 1.8) ** 2 * (7 / 130)  # first-order CV^2 logic energy scaling


def kscale(node):
    n = NODES[node]
    return (n["V"] / 0.9) ** 2 * (n["nm"] / 45.0)


def rd(p):
    return open(p).read() if os.path.exists(p) else ""


def jl(p):
    s = rd(p).strip().splitlines()
    return json.loads(s[-1]) if s else {}


def coarse(top):
    s = rd(f"{R}/{top}_coarse_stat.txt")
    g = lambda c: sum(int(x) for x in re.findall(r"\s%s(?:_\d+)?\s+(\d+)" % re.escape(c), s))
    return {"$mul": g("$mul"), "$macc": g("$macc"), "$add/$sub": g("$add") + g("$sub"),
            "$shl/$shr/$sshr/$shift/$shiftx": g("$shl") + g("$shr") + g("$sshr") + g("$shift") + g("$shiftx"),
            "$lt/$le/$gt/$ge": g("$lt") + g("$le") + g("$gt") + g("$ge")}


def mapped(top):
    s = rd(f"{R}/{top}_mapped_stat.txt")
    a = re.search(r"Chip area for (?:top )?module '\\?%s': ([0-9.]+)" % top, s)
    c = re.findall(r"Number of cells:\s+(\d+)", s)
    ff = sum(int(x) for x in re.findall(r"sky130_fd_sc_hd__\w*df\w*\s+(\d+)", s))
    return {"area_um2": float(a.group(1)) if a else None, "cells": int(c[-1]) if c else None, "flops": ff}


def pnr(top):
    s = rd(f"{R}/pnr_{top}.log")
    s = s[s.find("=== POST-PLACEMENT"):] if "=== POST-PLACEMENT" in s else ""
    sl = [float(x) for x in re.findall(r"([-0-9.]+)\s+slack \((?:MET|VIOLATED)\)", s)]
    w = re.findall(r"^wns ([-0-9.]+)", s, re.M)
    m = re.search(r"Design area ([0-9.]+) u\^2", s)
    slack = float(w[-1]) if w and float(w[-1]) < 0 else (min(sl) if sl else None)  # wns = worst setup slack
    return {"pp_slack_ns": slack, "pp_area_um2": float(m.group(1)) if m else None,
            "fmax_MHz": round(1000.0 / (PERIOD_NS - slack), 1) if slack is not None else None}


def power(top):
    s = rd(f"{R}/sta_{top}.txt")
    m = re.search(r"^Total\s+([-0-9.e+]+)\s+([-0-9.e+]+)\s+([-0-9.e+]+)\s+([-0-9.e+]+)", s, re.M)
    a = re.search(r"Annotated (\d+) pin activities", s)
    out = dict(zip(("P_int_W", "P_sw_W", "P_leak_W", "P_tot_W"), map(float, m.groups()))) if m else {}
    if a:
        out["annotated_pins"] = int(a.group(1))
    return out


def per_step(t):
    """RTL per-step log on the full trace: step, a(dec_idx | alpha), cycles, reads, writes, ok, hash."""
    rows = [ln.split() for ln in rd(f"{R}/rtl_{t}_full.out").splitlines() if ln.strip()]
    out = {"steps": len(rows)}
    if not rows:
        return out
    cyc, rr, ww = (sum(int(r[i]) for r in rows) for i in (2, 3, 4))
    out.update(cycles=cyc / len(rows), reads=rr / len(rows), writes=ww / len(rows))
    if t == "dn":
        for name, sel in (("decay", lambda r: int(r[1]) < 16), ("nodecay", lambda r: int(r[1]) >= 16)):
            sub = [r for r in rows if sel(r)]
            out[f"{name}_steps"] = len(sub)
            if sub:
                out[f"{name}_cycles"] = sum(int(r[2]) for r in sub) / len(sub)
                out[f"{name}_reads"] = sum(int(r[3]) for r in sub) / len(sub)
                out[f"{name}_writes"] = sum(int(r[4]) for r in sub) / len(sub)
    return out


def main():
    M = {"period_ns_sim": PERIOD_NS, "trace": json.load(open(f"{R}/trace_stats.json")) if os.path.exists(f"{R}/trace_stats.json") else {}}
    for t, top in TILES.items():
        e = {"coarse": coarse(top), "mapped": mapped(top), "pnr": pnr(top), "power": power(top),
             "rtl_full": jl(f"{R}/rtl_{t}_full.json"), "gl": jl(f"{R}/gl_{t}.json"), "per_step": per_step(t)}
        gl, P = e["gl"], e["power"]
        if gl.get("steps") and P.get("P_tot_W"):
            # MEASURED logic energy: VCD-average power x simulated time / head-steps (sim time includes idle
            # cycles between steps: the tb spends 1 extra cycle per step loading the next stim line)
            t_s = gl["sim_ns"] * 1e-12  # tb prints $time with %0t in the 1 ps precision unit
            n = gl.get("steps_window", gl["steps"])  # partial GL run: head-steps covered by the VCD window
            e["logic_pJ_per_step_130nm"] = P["P_tot_W"] * t_s / n * 1e12
            e["logic_dyn_pJ_per_step_130nm"] = (P["P_int_W"] + P["P_sw_W"]) * t_s / n * 1e12
            e["logic_pJ_per_cycle_130nm"] = P["P_tot_W"] * PERIOD_NS * 1e-9 * 1e12
        ps = e["per_step"]
        if ps.get("steps"):
            for node in NODES:
                row_pJ = HOROWITZ_45_PJ_PER_B * ROW_BYTES * kscale(node)
                e[f"sram_row_pJ_{node}"] = row_pJ
                e[f"sram_pJ_per_step_{node}"] = (ps["reads"] + ps["writes"]) * row_pJ
            if "logic_pJ_per_step_130nm" in e:
                e["total_pJ_per_step_130nm"] = e["logic_pJ_per_step_130nm"] + e["sram_pJ_per_step_130nm"]
                e["logic_pJ_per_step_7nm"] = e["logic_pJ_per_step_130nm"] * LOGIC_7NM_FROM_130
                e["total_pJ_per_step_7nm"] = e["logic_pJ_per_step_7nm"] + e["sram_pJ_per_step_7nm"]
            if e["pnr"].get("fmax_MHz"):
                e["ns_per_step_at_fmax"] = ps["cycles"] * 1000.0 / e["pnr"]["fmax_MHz"]
        M[t] = e
    json.dump(M, open(f"{R}/dn_system.json", "w"), indent=1)

    f = lambda v, p=1: "—" if v is None else (f"{v:,.{p}f}" if isinstance(v, float) else f"{v:,}")
    d, g = M["dn"], M["gdn"]
    rows = [
        ("Yosys coarse `$mul` / `$macc`", f"{d['coarse']['$mul']} / {d['coarse']['$macc']}", f"{g['coarse']['$mul']} / {g['coarse']['$macc']}"),
        ("sky130hd mapped logic area (µm²)", f(d["mapped"]["area_um2"]), f(g["mapped"]["area_um2"])),
        ("mapped cells / flops", f"{f(d['mapped']['cells'])} / {f(d['mapped']['flops'])}", f"{f(g['mapped']['cells'])} / {f(g['mapped']['flops'])}"),
        ("placed cell area (µm², 15% util, repaired)", f(d["pnr"]["pp_area_um2"]), f(g["pnr"]["pp_area_um2"])),
        ("post-placement worst slack @20 ns (ns)", f(d["pnr"]["pp_slack_ns"], 2), f(g["pnr"]["pp_slack_ns"], 2)),
        ("f_max (MHz, post-placement, ideal clock)", f(d["pnr"]["fmax_MHz"]), f(g["pnr"]["fmax_MHz"])),
        ("cycles / head-step (full trace mean)", f(d["per_step"].get("cycles"), 2), f(g["per_step"].get("cycles"), 2)),
        ("SRAM row reads / head-step", f(d["per_step"].get("reads"), 2), f(g["per_step"].get("reads"), 2)),
        ("SRAM row writes / head-step", f(d["per_step"].get("writes"), 2), f(g["per_step"].get("writes"), 2)),
        ("ns / head-step at f_max", f(d.get("ns_per_step_at_fmax")), f(g.get("ns_per_step_at_fmax"))),
        ("logic power (mW, VCD, 50 MHz sim)", f(d["power"].get("P_tot_W", 0) * 1e3, 3), f(g["power"].get("P_tot_W", 0) * 1e3, 3)),
        ("**logic energy / head-step (pJ, MEASURED 130 nm)**", f(d.get("logic_pJ_per_step_130nm")), f(g.get("logic_pJ_per_step_130nm"))),
        ("SRAM energy / head-step (pJ, MODELED 130 nm)", f(d.get("sram_pJ_per_step_130nm")), f(g.get("sram_pJ_per_step_130nm"))),
        ("**total / head-step (pJ, 130 nm)**", f(d.get("total_pJ_per_step_130nm")), f(g.get("total_pJ_per_step_130nm"))),
        ("logic / head-step (pJ, MODELED 7 nm)", f(d.get("logic_pJ_per_step_7nm"), 2), f(g.get("logic_pJ_per_step_7nm"), 2)),
        ("SRAM / head-step (pJ, MODELED 7 nm)", f(d.get("sram_pJ_per_step_7nm"), 2), f(g.get("sram_pJ_per_step_7nm"), 2)),
        ("**total / head-step (pJ, MODELED 7 nm)**", f(d.get("total_pJ_per_step_7nm"), 2), f(g.get("total_pJ_per_step_7nm"), 2)),
    ]
    md = ["| metric | `dn_head_tile` (0-mul Shift-DeltaNet) | `gdn_head_tile` (fixed-point GDN) |", "|---|---|---|"]
    md += [f"| {a} | {b} | {c} |" for a, b, c in rows]
    ps = d["per_step"]
    if ps.get("decay_steps") is not None:
        md += ["", "DN per-step split (full trace): "
               f"decay steps {ps['decay_steps']:,} ({f(ps.get('decay_cycles'), 2)} cyc, {f(ps.get('decay_reads'), 2)} R / "
               f"{f(ps.get('decay_writes'), 2)} W), no-decay steps {ps['nodecay_steps']:,} "
               f"({f(ps.get('nodecay_cycles'), 2)} cyc, {f(ps.get('nodecay_reads'), 2)} R / {f(ps.get('nodecay_writes'), 2)} W)."]
    md += ["", f"MODELED SRAM row energy (128 B row): 130 nm {d.get('sram_row_pJ_130nm', 0):.0f} pJ, 7 nm "
               f"{d.get('sram_row_pJ_7nm', 0):.1f} pJ (Horowitz 45 nm 1.25 pJ/B, CV² scaled)."]
    open(f"{R}/dn_system_tables.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
