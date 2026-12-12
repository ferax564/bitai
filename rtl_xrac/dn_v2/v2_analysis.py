#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""M10b-route-v2 analyses (boat VM; reads the work dir $W, default ~/m10b2; writes JSON into --out, default
results/m10b_route_v2). Run after collect_m10b.py --out ... (which writes power/measured.json).
  netlist_audit   every routed cell instance is sky130_fd_sc_hd__* (no generic / unmapped cell), per tile
  endpoints       top-5 setup / hold endpoints at 25 MHz mapped to RTL register names (flop Q nets keep RTL names)
  anchors         phase-separated GDN steady-state anchors -> phase watts, P_unbiased (full-window RTL cycle weights)
  dn_prefix       DN 32 x 8-step prefix SAIF power vs FULL-window SAIF power (prefix bias, measured on DN)
  xchk            equal-coverage SAIF-vs-VCD (flattened + pin rescoping vs hierarchical native SAIF / VCD)
  cg              matched internal clock-gating bound per register bank (enable duty from the gate-level SAIF DE pins)
  icg_upstream    upstream head / slice ICG tree pricing for the 1,024 latch_bank_slice sub-arrays
usage: v2_analysis.py [--out DIR] [step ...]   (default: all steps)"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

W = os.path.expanduser(os.environ.get("W", "~/m10b2"))
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
args = sys.argv[1:]
OUT = os.path.join(ROOT, "results", "m10b_route_v2")
if "--out" in args:
    i = args.index("--out")
    OUT = os.path.abspath(os.path.join(ROOT, args[i + 1]) if not os.path.isabs(args[i + 1]) else args[i + 1])
    del args[i:i + 2]
STEPS = args or ["netlist_audit", "endpoints", "anchors", "dn_prefix", "xchk", "cg", "icg_upstream"]
NAMES = {"dn": "dn_head_tile_v2", "gdn40": "gdn_head_tile_v2", "gdn8": "gdn_head_tile_v2_m8", "slice": "latch_bank_slice"}
F = 25e6
os.makedirs(os.path.join(OUT, "power"), exist_ok=True)
NET = re.compile(r"^\s*\((\S+) \(T0 (\d+)\) \(T1 (\d+)\) \(TZ \d+\) \(TX \d+\) \(TB \d+\) \(TC (\d+)\)\)\s*$")


def jline(p):
    for ln in open(p, errors="replace"):
        if ln.startswith("{"):
            return json.loads(ln)
    return None


def power_rpt(p):
    txt = open(p, errors="replace").read()
    g = {}
    for grp in ("Sequential", "Combinational", "Clock", "Macro", "Pad", "Total"):
        m = re.search(rf"^{grp}\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", txt, re.M)
        if m:
            g[grp] = dict(zip(("internal", "switching", "leakage", "total"), map(float, m.groups())))
    ann = {k: int(v) for k, v in re.findall(r"^(saif|vcd|unannotated|clock|constant|input|default|user)\s+(\d+)\s*$", txt, re.M)}
    tot = sum(ann.values())
    act = ann.get("saif", 0) + ann.get("vcd", 0)
    return {**g.get("Total", {}), "groups": {k: v for k, v in g.items() if k != "Total"}, "annotation": ann,
            "coverage_pct": 100.0 * act / tot if tot else None}


def save(name, obj):
    sub = "" if name in ("netlist_audit", "sta_endpoints") else "power"
    json.dump(obj, open(os.path.join(OUT, sub, name + ".json"), "w"), indent=1)
    print(f"== {name}: written")


# ------------------------------------------------------------------ routed netlist parsing
def parse_netlist(d):
    """instances {name: (cell, {pin: net})} of the routed top module"""
    txt = open(f"{W}/pnr/{d}.routed.v", errors="replace").read()
    body = txt[txt.index("module " + NAMES[d]):]
    body = body[:body.index("endmodule")]
    inst = {}
    for m in re.finditer(r"^\s*(\\?\S+)\s+(\\?\S+)\s*\((.*?)\);", body, re.M | re.S):
        cell, nm, conns = m.group(1), m.group(2), m.group(3)
        if cell in ("module", "input", "output", "wire", "assign", "inout", "reg"):
            continue
        pins = {pm.group(1): pm.group(2).strip() for pm in re.finditer(r"\.(\w+)\s*\(\s*(.*?)\s*\)\s*(?:,|$)", conns, re.S)}
        inst[nm.lstrip("\\")] = (cell, pins)
    return inst


def rtl_name(net):
    n = net.lstrip("\\").strip()
    return n


def bank_of(net):
    n = rtl_name(net)
    return re.sub(r"(\[\d+\])+\s*(\[\d+\])*$", "", n).strip() or n


def netlist_audit():
    out = {}
    for d in ("dn", "gdn40", "gdn8", "slice"):
        p = f"{W}/pnr/{d}.routed.v"
        if not os.path.exists(p):
            continue
        inst = parse_netlist(d)
        cells = defaultdict(int)
        for c, _ in inst.values():
            cells[c] += 1
        bad = {c: n for c, n in cells.items() if not c.startswith("sky130_fd_sc_hd__")}
        out[d] = {"instances": len(inst), "distinct_cell_types": len(cells), "non_sky130_cell_instances": sum(bad.values()),
                  "non_sky130_cell_types": bad, "all_instances_sky130_fd_sc_hd": not bad,
                  "generic_arith_cells": sum(n for c, n in cells.items() if re.search(r"\$(mul|macc|div|mod)", c))}
    save("netlist_audit", out)
    return out


def endpoints():
    out = {}
    for d in ("dn", "gdn40", "gdn8", "slice"):
        p = f"{W}/sta/{d}_timing.rpt"
        if not os.path.exists(p) or not os.path.exists(f"{W}/pnr/{d}.routed.v"):
            continue
        inst = parse_netlist(d)
        txt = open(p, errors="replace").read()

        def qnet(i):
            c = inst.get(i)
            if not c:
                return None
            for pin in ("Q", "Q_N", "GCLK"):
                if pin in c[1]:
                    return rtl_name(c[1][pin])
            return None
        # first full path whose endpoint is a data check (skip async recovery/removal paths on RESET_B)
        sp = next((m for m in re.finditer(r"Startpoint: (\S+)[^\n]*\nEndpoint: (\S+)( \([^\n]*\))?", txt)
                   if not re.search(r"recovery|removal", m.group(3) or "")), None)
        rec = {"worst_setup_path": None, "top5_setup": [], "top5_hold": []}
        if sp:
            s, e = sp.group(1), sp.group(2)
            rec["worst_setup_path"] = {"launch": s, "launch_rtl": qnet(s), "capture": e, "capture_rtl": qnet(e.split("/")[0])}
        for sec, key in (("TOP5_SETUP_ENDPOINTS", "top5_setup"), ("TOP5_HOLD_ENDPOINTS", "top5_hold")):
            if f"=== {sec} ===" not in txt:
                continue
            blk = txt.split(f"=== {sec} ===")[-1].split("===")[0]
            # summary rows "start [(cell)]  end [(cell)]  slack"; data checks only (async RESET_B/SET_B rows dropped)
            rows = []
            for m in re.finditer(r"^(\S+)(?: \(\S+\))?\s+(\S+)(?: \(\S+\))?\s+(-?[0-9]+\.[0-9]+)\s*$", blk, re.M):
                st_, en, sl = m.group(1), m.group(2), float(m.group(3))
                if st_ in ("Startpoint",) or re.search(r"/(RESET_B|SET_B)$", en):
                    continue
                rows.append({"startpoint": st_, "start_rtl": qnet(st_.split("/")[0]) if "/" in st_ else st_,
                             "endpoint": en, "end_rtl": qnet(en.split("/")[0]) if "/" in en else en, "slack_ns": sl})
            rec[key] = sorted(rows, key=lambda r: r["slack_ns"])[:5]
        rec["spef_annotation_report"] = [ln for ln in txt.splitlines() if re.search(r"(?i)annotat|unannotated", ln)][:6]
        rec["spef_read_errors"] = len(re.findall(r"(?m)^Error", txt))
        out[d] = rec
    save("sta_endpoints", out)
    return out


# ------------------------------------------------------------------ phase-weighted GDN anchors
def rtl_phase_cycles(d, arch):
    """exact full-window RTL cycle split: CLEAR, t=0 steps, steady steps t>=1, DRAIN (+ reset/trailing -> clear)"""
    import numpy as np
    j = jline(f"{W}/rtl2/{d}_{arch}.out")
    cyc = np.fromfile(f"{W}/rtl2/{d}_{arch}_cycles.bin", dtype=np.int32)
    T = 256 if arch.endswith("P64") else 384
    cyc = cyc.reshape(-1, T)
    c_t0 = int(cyc[:, 0].sum())
    c_steady = int(cyc[:, 1:].sum())
    assert c_t0 + c_steady == j["step_cycles"], "per-step cycles do not add up"
    other = j["total_cycles"] - j["clear_cycles"] - j["step_cycles"] - j["drain_cycles"]
    return {"clear": j["clear_cycles"] + other, "t0": c_t0, "steady": c_steady, "drain": j["drain_cycles"],
            "total": j["total_cycles"], "reset_and_trailing_cycles_in_clear": other}


ANCHORS = {"gdn40": [("H128_s0_P64", 0), ("H128_s0_P64", 19), ("H128_s0_P128", 9), ("H128_s0_P128", 28)],
           "gdn8": [("H128_s0_P64", 0)]}
PH = ("clear", "t0", "s1", "s2", "s3", "drain")


def anchors():
    meas = json.load(open(os.path.join(OUT, "power", "measured.json")))
    out = {}
    for d, lst in ANCHORS.items():
        recs = []
        for arch, j in lst:
            base = f"{W}/gl/anchors/{d}_{arch}_j{j}"
            o = jline(base + ".out") if os.path.exists(base + ".out") else None
            if not o:
                continue
            ph = {}
            for p in PH:
                r = f"{W}/power/anchor_{d}_{arch}_j{j}_{p}.rpt"
                if os.path.exists(r):
                    pw = power_rpt(r)
                    ph[p] = {"cycles": o["phase_cycles"][p][0], "W_total": pw["total"], "W_dyn": pw["internal"] + pw["switching"],
                             "W_leak": pw["leakage"], "groups": pw["groups"], "coverage_pct": pw["coverage_pct"]}
            mism = sum(v for k, v in o.items() if (k.endswith("mismatch") or k.endswith("violations")) and isinstance(v, int))
            ovf = sum("M10B_OVF" in ln for ln in open(base + ".out", errors="replace"))
            st = [ph[p] for p in ("s1", "s2", "s3") if p in ph]
            cs = sum(x["cycles"] for x in st)
            steady = {"cycles": cs, "W_total": sum(x["W_total"] * x["cycles"] for x in st) / cs if cs else None}
            recs.append({"archive": arch, "j": j, "phases": ph, "steady": steady, "mismatches": mism, "M10B_OVF_lines": ovf,
                         "head_steps": o["head_steps"], "total_cycles": o["total_cycles"], "drains": o["drains"],
                         "drain_beats_mismatch": o["drain_beats_mismatch"], "flushed_phys_hash_mismatch": o["flushed_phys_hash_mismatch"],
                         "complete_trace": o["head_steps"] in (256, 384)})
        if not recs:
            continue
        res = {"anchors": recs, "by_archive": {}}
        for arch in sorted({r["archive"] for r in recs}):
            rs = [r for r in recs if r["archive"] == arch and len(r["phases"]) == len(PH)]
            if not rs:
                continue
            C = rtl_phase_cycles(d, arch)
            Wp = {"clear": sum(r["phases"]["clear"]["W_total"] for r in rs) / len(rs),
                  "t0": sum(r["phases"]["t0"]["W_total"] for r in rs) / len(rs),
                  "steady": sum(r["steady"]["W_total"] for r in rs) / len(rs),
                  "drain": sum(r["phases"]["drain"]["W_total"] for r in rs) / len(rs)}
            p_unb = sum(Wp[k] * C[k] for k in ("clear", "t0", "steady", "drain")) / C["total"]
            P = "P64" if arch.endswith("P64") else "P128"
            w = meas["designs"].get(d, {}).get("windows", {}).get(P)
            p_pref = w["power_W"]["total"] if w else None
            res["by_archive"][arch] = {"anchors_used": [r["j"] for r in rs], "phase_W_mean": Wp, "rtl_phase_cycles": C,
                                       "P_unbiased_W": p_unb, "P_prefix_32x8_W": p_pref,
                                       "unbiased_vs_prefix_pct": 100.0 * (p_unb / p_pref - 1.0) if p_pref else None,
                                       "steady_spread_pct": 100.0 * (max(r["steady"]["W_total"] for r in rs) /
                                                                     min(r["steady"]["W_total"] for r in rs) - 1.0)}
        # pooled steady watts over every anchor (both P) applied to each archive's cycle split
        allr = [r for r in recs if len(r["phases"]) == len(PH)]
        if allr:
            pooled = {k: sum((r["steady"]["W_total"] if k == "steady" else r["phases"][k]["W_total"]) for r in allr) / len(allr)
                      for k in ("clear", "t0", "steady", "drain")}
            res["pooled_phase_W_mean"] = pooled
            res["pooled_by_archive"] = {}
            for arch in ("H128_s0_P64", "H128_s0_P128"):   # pooled anchor watts x this archive's exact RTL phase cycles
                C = rtl_phase_cycles(d, arch)
                res["pooled_by_archive"][arch] = {"P_unbiased_pooled_W": sum(pooled[k] * C[k] for k in pooled) / C["total"],
                                                  "rtl_phase_cycles": C, "anchors_pooled": len(allr)}
        out[d] = res
    save("anchors_phase_power", out)
    return out


def dn_prefix():
    meas = json.load(open(os.path.join(OUT, "power", "measured.json")))
    out = {}
    for P, a in (("P64", "C128_s0_P64"), ("P128", "C128_s0_P128")):
        r = f"{W}/power/dn_{P}_prefix8.rpt"
        o = f"{W}/gl/dn_{a}_prefix8.out"
        if not (os.path.exists(r) and os.path.exists(o)):
            continue
        pp, full = power_rpt(r), meas["designs"]["dn"]["windows"][P]["power_W"]
        oo = jline(o)
        out[P] = {"prefix_W": pp["total"], "full_W": full["total"], "prefix_vs_full_pct": 100.0 * (pp["total"] / full["total"] - 1.0),
                  "prefix_groups": pp["groups"], "full_groups": full["groups"], "prefix_cycles": oo["total_cycles"],
                  "prefix_head_steps": oo["head_steps"], "prefix_mismatches": sum(v for k, v in oo.items() if k.endswith("mismatch") and isinstance(v, int)),
                  "coverage_pct": pp["coverage_pct"]}
    save("dn_prefix_vs_full", out)
    return out


def xchk():
    out = {}
    for d in ("dn", "gdn40"):
        rows = {}
        for tag, f in (("flat_saif_pinscoped", "xchk_flat_saif_pin"), ("flat_saif_unrescoped", "xchk_flat_saif"),
                       ("flat_vcd_unrescoped", "xchk_flat_vcd"), ("hier_saif_native", "xchk_hier_saif"), ("hier_vcd_native", "xchk_hier_vcd")):
            p = f"{W}/power/{d}_{f}.rpt"
            if os.path.exists(p):
                pw = power_rpt(p)
                rows[tag] = {"coverage_pct": pw["coverage_pct"], "annotation": pw["annotation"],
                             **{k: pw.get(k) for k in ("internal", "switching", "leakage", "total")}, "groups": pw["groups"]}
        if not rows:
            continue
        ref = rows.get("hier_vcd_native")
        if ref:
            for tag, r in rows.items():
                r["delta_vs_hier_vcd_pct"] = {k: (100.0 * (r[k] / ref[k] - 1.0) if ref.get(k) else None)
                                              for k in ("total", "internal", "switching")}
                r["group_delta_vs_hier_vcd_pct"] = {g: 100.0 * (r["groups"][g]["total"] / ref["groups"][g]["total"] - 1.0)
                                                    for g in ("Sequential", "Combinational", "Clock")
                                                    if g in r["groups"] and ref["groups"].get(g, {}).get("total")}
        out[d] = {"window": "C128_s0_P64 cycles [0,1000)" if d == "dn" else "H128_s0_P64 trace 0 cycles [10000,11000) (step-1 compute)",
                  "init": "+verilator+rand+reset+0 in every model", "rows": rows}
    save("saif_vcd_xchk_summary", out)
    return out


# ------------------------------------------------------------------ clock-gating bound
def read_inst_power(p):
    ip = {}
    for ln in open(p, errors="replace"):
        m = re.match(r"^\s*([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+(\S+)\s*$", ln)
        if m:
            ip[m.group(5)] = tuple(float(m.group(i)) for i in range(1, 5))
    return ip


def read_saif_nets(p):
    """design-scope net (T1, DURATION) from a flat SAIF (net names as in the routed netlist)"""
    dur, nets, depth = None, {}, 0
    for ln in open(p, errors="replace"):
        if dur is None:
            m = re.match(r"\s*\(DURATION (\d+)\)", ln)
            if m:
                dur = int(m.group(1))
            continue
        m = NET.match(ln)
        if m:
            nets[m.group(1).replace("\\", "")] = (int(m.group(3)), int(m.group(4)))
    return dur, nets


def cg_one(d, saif, inst_rpt, inst, e_icg):
    dur, nets = read_saif_nets(saif)
    ip = read_inst_power(inst_rpt)
    n_flops = n_en = 0
    sum_d = 0.0
    banks = defaultdict(lambda: {"flops": 0, "duty_sum": 0.0, "P_int_W": 0.0, "P_int_gated_W": 0.0})
    de_nets = set()
    p_tot = sum(v[3] for v in ip.values())
    p_clk = p_flop_int = p_flop_int_g = 0.0
    for nm, (cell, pins) in inst.items():
        if nm not in ip:
            continue
        pi = ip[nm]
        if re.search(r"__(clkbuf|clkinv|clkinvlp|clkdlybuf)", cell) and (nm.startswith("clkbuf") or nm.startswith("clkload") or "CTS" in nm or nm.startswith("clk")):
            p_clk += pi[0] + pi[1]
            continue
        if re.search(r"__(df|edf|sdf|dl[xr])", cell):
            n_flops += 1
            q = pins.get("Q") or pins.get("Q_N") or ""
            b = bank_of(q)
            de = pins.get("DE")
            if de is not None:
                dn = rtl_name(de)
                t1 = nets.get(dn, (None,))[0]
                duty = (t1 / dur) if (t1 is not None and dur) else 1.0
                de_nets.add(dn)
                n_en += 1
            else:
                duty = 1.0
            sum_d += duty
            banks[b]["flops"] += 1
            banks[b]["duty_sum"] += duty
            banks[b]["P_int_W"] += pi[0]
            banks[b]["P_int_gated_W"] += duty * pi[0]
            p_flop_int += pi[0]
            p_flop_int_g += duty * pi[0]
    mean_sink = sum_d / n_flops if n_flops else 1.0
    p_clk_g = p_clk * mean_sink
    p_icg = len(de_nets) * e_icg * F
    p_g = p_tot - p_clk - p_flop_int + p_clk_g + p_flop_int_g + p_icg
    top = sorted(banks.items(), key=lambda kv: -kv[1]["P_int_W"])[:16]
    return {"P_ungated_W": p_tot, "P_gated_bound_W": p_g, "gated_over_ungated": p_g / p_tot,
            "clock_tree_W": p_clk, "clock_tree_gated_W": p_clk_g, "flop_internal_W": p_flop_int, "flop_internal_gated_W": p_flop_int_g,
            "icg_cells": len(de_nets), "icg_overhead_W": p_icg, "flops": n_flops, "enable_flops": n_en,
            "mean_sink_clock_duty": mean_sink,
            "banks_top16": {b: {"flops": v["flops"], "mean_enable_duty": v["duty_sum"] / v["flops"], "P_int_W": v["P_int_W"],
                                "P_int_gated_W": v["P_int_gated_W"]} for b, v in top}}


def icg_energy():
    """per-ICG clock-pin energy per cycle with GATE low: slice-level ICG instances in the idle slice replay (internal) +
    CLK pin switching (Liberty pin cap x V^2, doubled for local wire)"""
    p = f"{W}/power/slice_idle.inst.rpt"
    if not os.path.exists(p):
        return None, None
    ip = read_inst_power(p)
    inst = parse_netlist("slice")
    icgs = [nm for nm, (c, pins) in inst.items() if "dlclkp" in c and nm in ip]
    lvl = sorted(((ip[nm][0], nm) for nm in icgs), reverse=True)[:2]   # the two slice-level ICGs (CLK always toggling)
    e_int = sum(x[0] for x in lvl) / len(lvl) / F if lvl else 0.0
    txt = open(os.path.join(os.path.expanduser(os.environ.get("PDK", "~/pdk")), "sky130_fd_sc_hd__tt_025C_1v80.lib")).read()
    m = re.search(r'cell \("?sky130_fd_sc_hd__dlclkp_1"?\).*?pin \("?CLK"?\)\s*\{.*?capacitance\s*:\s*([0-9.]+)', txt, re.S)
    cap = float(m.group(1)) * 1e-12 if m else 0.0018e-12
    return e_int + 2 * cap * 1.8 ** 2, {"slice_level_icg_instances": [x[1] for x in lvl], "E_int_J": e_int, "CLK_pin_cap_F": cap}


def cg():
    e_icg, info = icg_energy()
    if e_icg is None:
        print("cg: slice_idle.inst.rpt missing"); return None
    out = {"E_icg_per_cycle_J": e_icg, "icg_source": info, "model": (
        "ideal enable-based clock gating per register bank: every enable flop (edfxtp, DE pin) clocked only on cycles with "
        "DE=1 (duty = T1/DURATION of its DE net in the same gate-level SAIF); flop internal power x duty; CTS buffer power "
        "x mean sink duty (ideal leaf gating); + one ICG per distinct DE net at E_icg per cycle; switching/combinational/"
        "leakage unchanged. Reset/control flops without an enable stay ungated."), "designs": {}}
    jobs = {"dn": [("P64", "dn_P64"), ("P128", "dn_P128"), ("idle", "dn_idle")],
            "gdn40": [("P64_prefix", "gdn40_P64"), ("P128_prefix", "gdn40_P128"), ("idle", "gdn40_idle")] +
                     [(f"anchor_{a}_j{j}_{p}", f"anchor_gdn40_{a}_j{j}_{p}") for a, j in ANCHORS["gdn40"] for p in PH]}
    for d, lst in jobs.items():
        if not os.path.exists(f"{W}/pnr/{d}.routed.v"):
            continue
        inst = parse_netlist(d)
        res = {}
        for tag, stem in lst:
            ir, rp = f"{W}/power/{stem}.inst.rpt", f"{W}/power/{stem}.rpt"
            sa = open(rp, errors="replace").read() if os.path.exists(rp) else ""
            m = re.search(r"read_saif -scope \S+ (\S+)", sa)
            saif = (m.group(1) if m else None) or _saif_for(stem)
            if os.path.exists(ir) and saif and os.path.exists(saif):
                res[tag] = cg_one(d, saif, ir, inst, e_icg)
        out["designs"][d] = res
    # phase-weighted GDN-40 gated/ungated factor per archive (same weights as P_unbiased)
    try:
        anc = json.load(open(os.path.join(OUT, "power", "anchors_phase_power.json")))["gdn40"]["by_archive"]
        g = out["designs"]["gdn40"]
        for arch, a in anc.items():
            C = a["rtl_phase_cycles"]
            def phw(p, key):
                v = [g[f"anchor_{arch}_j{j}_{p}"][key] for j in a["anchors_used"] if f"anchor_{arch}_j{j}_{p}" in g]
                return sum(v) / len(v) if v else None
            Wu = {"clear": phw("clear", "P_ungated_W"), "t0": phw("t0", "P_ungated_W"), "drain": phw("drain", "P_ungated_W")}
            Wg = {"clear": phw("clear", "P_gated_bound_W"), "t0": phw("t0", "P_gated_bound_W"), "drain": phw("drain", "P_gated_bound_W")}
            su = [phw(p, "P_ungated_W") for p in ("s1", "s2", "s3")]
            sg = [phw(p, "P_gated_bound_W") for p in ("s1", "s2", "s3")]
            Wu["steady"], Wg["steady"] = sum(su) / 3, sum(sg) / 3
            pu = sum(Wu[k] * C[k] for k in Wu) / C["total"]
            pg = sum(Wg[k] * C[k] for k in Wg) / C["total"]
            out["designs"]["gdn40"][f"phase_weighted_{arch}"] = {"P_ungated_W": pu, "P_gated_bound_W": pg, "gated_over_ungated": pg / pu}
    except (FileNotFoundError, KeyError, ZeroDivisionError, TypeError) as e:
        out["phase_weighting_error"] = repr(e)
    save("clock_gating_bound", out)
    return out


def _saif_for(stem):
    m = {"dn_P64": "dn_C128_s0_P64", "dn_P128": "dn_C128_s0_P128", "dn_idle": "dn_idle", "gdn40_P64": "gdn40_H128_s0_P64",
         "gdn40_P128": "gdn40_H128_s0_P128", "gdn40_idle": "gdn40_idle"}
    if stem in m:
        return f"{W}/gl/{m[stem]}.pin.saif"
    a = re.match(r"anchor_(\w+?)_(H128_s0_P\d+)_j(\d+)_(\w+)$", stem)
    if a:
        return f"{W}/gl/anchors/{a.group(1)}_{a.group(2)}_j{a.group(3)}_{a.group(4)}.fix.pin.saif"
    return None


def icg_upstream():
    meas = json.load(open(os.path.join(OUT, "power", "measured.json")))
    e_icg, info = icg_energy()
    sl = meas["slice"]
    e_idle_slice = sl["E_idle_cycle_J"]
    # head-level ICG (8, CLK toggles every active engine cycle) -> active head's 128 per-slice ICGs (address-decoded,
    # CLK toggles every active cycle) -> the 4 selected slices (one per enabled bank) get clock on access cycles only
    # (their slice-level ICG/access energy is already inside the characterized per-access E_read/E_write).
    e_up_cycle = (8 + 128) * e_icg
    # sensitivity: bank-level gating only (no per-slice ICG): the 31 deselected slices of each of the 4 enabled banks idle-clocked
    e_bank_only_cycle = 8 * e_icg + 4 * e_icg + 4 * 31 * e_idle_slice
    out = {"E_icg_per_cycle_J": e_icg, "icg_source": info, "E_idle_slice_per_cycle_J": e_idle_slice,
           "P_idle_slice_ungated_W": e_idle_slice * F, "ungated_all_1024_slices_W": 1024 * e_idle_slice * F,
           "primary_per_active_engine_cycle_J": e_up_cycle,
           "primary_tree": "8 head ICGs + 128 per-slice ICGs of the active head toggle every active engine cycle; idle engine: root clock gated (CG_RET)",
           "sensitivity_bank_level_only_per_active_cycle_J": e_bank_only_cycle, "per_design": {}}
    for d in ("dn", "gdn40", "gdn8"):
        for P, w in meas["designs"].get(d, {}).get("windows", {}).items():
            cyc_tok = w["cycles"] / w["tokens"]
            out["per_design"][f"{d}|{P}"] = {"cycles_per_token": cyc_tok, "E_up_per_token_J": cyc_tok * e_up_cycle,
                                            "E_bank_only_per_token_J": cyc_tok * e_bank_only_cycle,
                                            "E_up_per_head_step_J": w["cycles"] / w["head_steps"] * e_up_cycle}
    save("upstream_slice_icg", out)
    return out


if __name__ == "__main__":
    for s in STEPS:
        globals()[s]()
