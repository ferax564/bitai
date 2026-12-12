#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Transparent full-system edge model. MEASURED inputs (this repo's rpt/): Yosys mapped area, OpenSTA
timing + VCD-annotated power of each tile at L=16, co-sim cycles/token, stim cycle counts.
MODELED inputs (every constant below is labeled): SRAM energy/area, node scaling, leakage.
Writes rpt/system.json and rpt/system_tables.md."""
import glob
import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "rpt")
TILES = ("xrac_tile", "m1_tile", "int8_tile")
SHORT = {"xrac_tile": "xrac", "m1_tile": "m1", "int8_tile": "int8"}

# ------------------------------------------------------------------ MODELED constants (labeled)
HOROWITZ_45 = {"sram32k_pJ_per_B": 20.0 / 8, "rf8k_pJ_per_B": 10.0 / 8}   # Horowitz ISSCC'14, 45nm 0.9V, 64-bit reads
NODES = {  # first-order CV^2 scaling from 45nm/0.9V (C ~ feature size)
    "130nm": {"V": 1.8, "nm": 130, "bit_um2": 6.162 / 0.7,   # OpenRAM sky130 1RW1R bitcell 6.162um^2, 70% array eff.
              "sram_leak_pW_bit": 5.0},                      # ASSUMED LP retention leakage
    "7nm": {"V": 0.75, "nm": 7, "bit_um2": 0.027 / 0.6,      # N7 HD 6T bitcell 0.027um^2, 60% array eff.
            "sram_leak_pW_bit": 20.0},                       # ASSUMED HD retention leakage
}


def kscale(node):
    n = NODES[node]
    return (n["V"] / 0.9) ** 2 * (n["nm"] / 45.0)


LOGIC_7NM_FROM_130 = (0.75 / 1.8) ** 2 * (7 / 130)   # first-order CV^2 logic energy scaling (labeled MODELED)


# ------------------------------------------------------------------ MEASURED parsing
def rd(p):
    return open(p).read() if os.path.exists(p) else ""


def area(tile, L=16):
    m = re.search(r"Chip area for (?:top )?module '\\?%s': ([0-9.]+)" % tile, rd(f"{R}/{tile}_L{L}_mapped_stat.txt"))
    return float(m.group(1)) if m else None


def cells(tile, L=16, kind="mapped"):
    m = re.findall(r"Number of cells:\s+(\d+)", rd(f"{R}/{tile}_L{L}_{kind}_stat.txt"))
    return int(m[-1]) if m else None


def coarse(tile, L=16):
    s = rd(f"{R}/{tile}_L{L}_coarse_stat.txt")
    g = lambda c: sum(int(x) for x in re.findall(r"\s%s\s+(\d+)" % re.escape(c), s))
    return {"$mul": g("$mul"), "$macc": g("$macc"), "$shl/$shr/$sshr": g("$shl") + g("$shr") + g("$sshr"),
            "$add/$sub": g("$add") + g("$sub")}


def sta(tile, L=16):
    s = rd(f"{R}/sta_{tile}_L{L}.txt")
    out = {}
    m = re.search(r"([-0-9.]+)\s+slack \((MET|VIOLATED)\)", s)
    if m:
        out["slack_ns"] = float(m.group(1))
    m = re.search(r"^Total\s+([-0-9.e+]+)\s+([-0-9.e+]+)\s+([-0-9.e+]+)\s+([-0-9.e+]+)", s, re.M)
    if m:
        out.update(dict(zip(("P_int_W", "P_sw_W", "P_leak_W", "P_tot_W"), map(float, m.groups()))))
    return out


def pnr(tile, L=16):
    s = rd(f"{R}/pnr_{tile}_L{L}.log")
    s = s[s.find("=== POST-PLACEMENT"):] if "=== POST-PLACEMENT" in s else ""
    sl = [float(x) for x in re.findall(r"([-0-9.]+)\s+slack \((?:MET|VIOLATED)\)", s)]
    m = re.search(r"Design area ([0-9.]+) u\^2", s)
    return {"pp_slack_ns": min(sl) if sl else None, "pp_area_um2": float(m.group(1)) if m else None}


def psplit(short):
    """Sum MEASURED per-instance power of always-active vs gateable flops (power_split.tcl)."""
    s = rd(f"{R}/psplit_{short}.txt")
    out, cur = {}, None
    for ln in s.splitlines():
        if ln.startswith("=== ALWAYS-ACTIVE"):
            cur = "act"
        elif ln.startswith("=== GATEABLE"):
            cur = "gat"
        else:
            f = ln.split()
            if cur and len(f) == 5:
                try:
                    out[cur] = out.get(cur, 0.0) + float(f[3])
                    out[cur + "_n"] = out.get(cur + "_n", 0) + 1
                except ValueError:
                    pass
    return out


def jl(p):
    return json.loads(open(p).read().strip().splitlines()[-1]) if os.path.exists(p) else {}


def main():
    period = float(os.environ.get("PERIOD_NS", 20))
    f = 1e9 / period
    cos = [jl(p) for p in sorted(glob.glob(f"{R}/cosim_shard*.json"))]
    cyc_tok_x = sum(c["cycles"] for c in cos) / sum(c["tokens"] for c in cos) if cos else 79321
    stim = {t: jl(f"{R}/stim_rtl_{SHORT[t]}.json").get("cycles") for t in TILES}
    M = {}
    for t in TILES:
        s = sta(t)
        cyc_tok = cyc_tok_x * (stim[t] / stim["xrac_tile"] if stim[t] and stim["xrac_tile"] else 1.0)
        pdyn = s.get("P_int_W", 0) + s.get("P_sw_W", 0)
        sp = psplit(SHORT[t])
        h = jl(f"{R}/stim_rtl_{SHORT[t]}.json").get("op_hist", [0] * 12)
        busy = sum(h) - h[0] - h[1] - h[2]          # cycles that load any non-accumulator register
        duty = min(1.0, 2.0 * busy / max(1, sum(h)))   # x2: ICG overhead + multi-stage loads (conservative)
        # MODELED: ideal clock gating of the gateable flops (enable duty `duty`), from MEASURED per-flop power
        pdyn_cg = pdyn - sp.get("gat", 0.0) * (1 - duty)
        pp = pnr(t)
        fmax = 1e3 / (period - pp["pp_slack_ns"]) if pp["pp_slack_ns"] is not None else None
        lanes = {L: area(t, L) for L in (1, 4, 16) if area(t, L)}
        slope = (lanes[16] - lanes[4]) / 12 if 4 in lanes and 16 in lanes else None
        M[t] = {"area_um2": area(t), "cells": cells(t), "coarse": coarse(t), **s, **pp,
                "fmax_MHz": fmax, "f_run_MHz": min(f / 1e6, fmax) if fmax else f / 1e6,
                "area_by_lanes": lanes, "area_per_lane_um2": slope,
                "area_fixed_um2": lanes[16] - 16 * slope if slope else None,
                "area_L256_um2_linear": lanes[16] + 240 * slope if slope else None,
                "cycles_per_token": cyc_tok, "E_logic_dyn_uJ_tok": pdyn * cyc_tok / f * 1e6,
                "E_logic_dyn_pJ_cycle": pdyn / f * 1e12,
                "P_flops_always_active_W": sp.get("act"), "P_flops_gateable_W": sp.get("gat"),
                "n_flops_always_active": sp.get("act_n"), "n_flops_gateable": sp.get("gat_n"), "gate_duty": duty,
                "P_dyn_clockgated_W": pdyn_cg, "E_logic_cg_uJ_tok": pdyn_cg * cyc_tok / f * 1e6}
        for L in (32, 64, 256):
            if area(t, L):
                M[t][f"area_um2_L{L}"] = area(t, L)

    # ---------------------------------------------- model family (ternary matvec params dominate)
    def fam(d, nl, V=256):
        hid = 2 * d
        mats = nl * (4 * d * d + 2 * d * hid) + d * V
        return {"d": d, "layers": nl, "mat_params": mats, "params": mats + V * d + (2 * nl + 1) * d,
                "macs_tok": mats, "act_reads_words_L16": mats / 16, "state_B": nl * d * 4,
                "out_words": nl * (6 * d + hid + d) + V}
    models = {"1.3M (trained d=192)": fam(192, 4), "10M": fam(384, 8), "50M": fam(704, 12)}
    m13 = models["1.3M (trained d=192)"]["macs_tok"]
    E_mac = {t: M[t]["E_logic_dyn_uJ_tok"] / m13 * 1e6 for t in TILES}        # pJ per MAC-slot, ungated (MEASURED)
    E_mac_cg = {t: M[t]["E_logic_cg_uJ_tok"] / m13 * 1e6 for t in TILES}     # ideal clock gating (MODELED from measured)

    BPW = {"xrac_tile": 2.0, "m1_tile": 2.0, "int8_tile": 8.0}
    ACT_B = {"xrac_tile": 4, "m1_tile": 4, "int8_tile": 1}
    sysrows = []
    for mname, mm in models.items():
        for node in ("130nm", "7nm"):
            k = kscale(node)
            e_w, e_rf = HOROWITZ_45["sram32k_pJ_per_B"] * k, HOROWITZ_45["rf8k_pJ_per_B"] * k
            for t in TILES:
                wB = mm["mat_params"] * BPW[t] / 8 + mm["d"] * 2     # all matrices once + one int16 embedding row
                aB = mm["macs_tok"] / 16 * ACT_B[t] + 2 * mm["state_B"] + mm["out_words"] * 4
                ks = 1.0 if node == "130nm" else LOGIC_7NM_FROM_130
                logic = E_mac[t] * mm["macs_tok"] * 1e-6 * ks
                logic_cg = E_mac_cg[t] * mm["macs_tok"] * 1e-6 * ks
                e_tok = (wB * e_w + aB * e_rf) * 1e-6 + logic   # uJ
                e_tok_cg = (wB * e_w + aB * e_rf) * 1e-6 + logic_cg
                bits = mm["mat_params"] * BPW[t] + 256 * mm["d"] * 16
                sram_mm2 = bits * NODES[node]["bit_um2"] * 1e-6
                leak_uW = bits * NODES[node]["sram_leak_pW_bit"] * 1e-6
                cyc = M[t]["cycles_per_token"] * mm["macs_tok"] / models["1.3M (trained d=192)"]["macs_tok"]  # L=16, matvec-bound
                sysrows.append({"model": mname, "node": node, "tile": t, "weight_KB": wB / 1024,
                                "sram_mm2": sram_mm2, "state_B": mm["state_B"], "E_weight_uJ": wB * e_w * 1e-6,
                                "E_act_uJ": aB * e_rf * 1e-6, "E_logic_uJ": logic, "E_tok_uJ": e_tok,
                                "E_logic_cg_uJ": logic_cg, "E_tok_cg_uJ": e_tok_cg,
                                "tok_s_L16": M[t]["f_run_MHz"] * 1e6 / cyc, "tok_s_L256": M[t]["f_run_MHz"] * 1e6 / (cyc / 16),
                                "P20_dyn_uW": 20 * e_tok, "P20_cg_uW": 20 * e_tok_cg, "P20_cg_with_sram_leak_uW": 20 * e_tok_cg + leak_uW})
    out = {"period_ns": period, "measured": M, "cosim_cycles_per_token": cyc_tok_x, "models": models, "system": sysrows,
           "E_logic_pJ_per_MAC_slot": E_mac, "E_logic_cg_pJ_per_MAC_slot": E_mac_cg,
           "modeled_constants": {"horowitz_45nm": HOROWITZ_45, "nodes": NODES, "logic_7nm_from_130nm": LOGIC_7NM_FROM_130,
                                 "sram_kscale": {n: kscale(n) for n in NODES}}}
    json.dump(out, open(f"{R}/system.json", "w"), indent=1, default=str)

    # ---------------------------------------------- markdown
    L = []
    L.append("| tile (L=16, sky130_fd_sc_hd tt 25C 1.8V) | coarse `$mul` | coarse `$macc` | mapped cells | logic area, Yosys-mapped (µm²) | logic area, post-placement incl. repair buffers (µm²) | post-placement worst slack @%.0f ns | f_max post-placement (MHz) | P_dyn (mW) @%.0f MHz, real-text VCD | P_leak (µW) | E_logic / token (µJ) | cycles / token |" % (period, f / 1e6))
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for t in TILES:
        m = M[t]
        pd = (m.get("P_int_W", 0) + m.get("P_sw_W", 0)) * 1e3
        L.append(f"| `{t}` | {m['coarse']['$mul']} | {m['coarse']['$macc']} | {m['cells']} | {m['area_um2']:.0f} | "
                 f"{m['pp_area_um2'] or float('nan'):.0f} | {m['pp_slack_ns'] if m['pp_slack_ns'] is not None else float('nan'):+.2f} | "
                 f"{m['fmax_MHz'] or float('nan'):.1f} | {pd:.3f} | "
                 f"{m.get('P_leak_W', 0) * 1e6:.2f} | {m['E_logic_dyn_uJ_tok']:.3f} | {m['cycles_per_token']:.0f} |")
    L.append("")
    L.append("| tile | area L=1 (µm²) | L=4 | L=16 | per-lane slope | fixed part | linear L=256 (mm²) |")
    L.append("|---|---|---|---|---|---|---|")
    for t in TILES:
        m = M[t]; a = m["area_by_lanes"]
        L.append(f"| `{t}` | {a.get(1, 0):.0f} | {a.get(4, 0):.0f} | {a.get(16, 0):.0f} | {m['area_per_lane_um2']:.0f} | {m['area_fixed_um2']:.0f} | {m['area_L256_um2_linear'] / 1e6:.2f} |")
    x = M["xrac_tile"]
    L.append("")
    L.append("| tile | always-active flops | P (mW) | gateable flops | P (mW) | gate duty (modeled) | P_dyn measured (mW) | P_dyn ideal clock gating (mW) | E_logic/token gated (µJ) |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for t in TILES:
        m = M[t]
        L.append(f"| `{t}` | {m['n_flops_always_active']} | {(m['P_flops_always_active_W'] or 0) * 1e3:.3f} | {m['n_flops_gateable']} | "
                 f"{(m['P_flops_gateable_W'] or 0) * 1e3:.3f} | {m['gate_duty']:.3f} | {(m.get('P_int_W', 0) + m.get('P_sw_W', 0)) * 1e3:.3f} | "
                 f"{m['P_dyn_clockgated_W'] * 1e3:.3f} | {m['E_logic_cg_uJ_tok']:.3f} |")
    L.append("")
    for t in ("m1_tile", "int8_tile"):
        L.append(f"- `xrac` vs `{t}`: logic area {M[t]['area_um2'] / x['area_um2']:.2f}x smaller (mapped), "
                 f"{(M[t]['pp_area_um2'] or 0) / (x['pp_area_um2'] or 1):.2f}x (post-placement), "
                 f"logic energy/token {M[t]['E_logic_dyn_uJ_tok'] / x['E_logic_dyn_uJ_tok']:.2f}x lower (measured, ungated), "
                 f"{M[t]['E_logic_cg_uJ_tok'] / x['E_logic_cg_uJ_tok']:.2f}x (ideal clock gating)")
    L.append("")
    L.append("| model | node | tile | weight bytes/tok (KB) | weight SRAM (mm²) | state (B) | E_weights (µJ) | E_act/state (µJ) | E_logic ungated (µJ) | E_logic clock-gated (µJ) | **E/token ungated (µJ)** | **E/token clock-gated (µJ)** | tok/s L16 @min(50MHz,f_max) | tok/s L256 | P @20 tok/s, clock-gated (µW) | + SRAM leak (µW) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in sysrows:
        L.append(f"| {r['model']} | {r['node']} | `{SHORT[r['tile']]}` | {r['weight_KB']:.0f} | {r['sram_mm2']:.2f} | {r['state_B']} | "
                 f"{r['E_weight_uJ']:.3f} | {r['E_act_uJ']:.3f} | {r['E_logic_uJ']:.3f} | {r['E_logic_cg_uJ']:.3f} | **{r['E_tok_uJ']:.3f}** | **{r['E_tok_cg_uJ']:.3f}** | "
                 f"{r['tok_s_L16']:.0f} | {r['tok_s_L256']:.0f} | {r['P20_cg_uW']:.1f} | {r['P20_cg_with_sram_leak_uW']:.1f} |")
    L.append("")
    L.append("Energy ratios (system, incl. SRAM model):")
    for mname in models:
        for node in ("130nm", "7nm"):
            e = {r["tile"]: r["E_tok_uJ"] for r in sysrows if r["model"] == mname and r["node"] == node}
            g = {r["tile"]: r["E_tok_cg_uJ"] for r in sysrows if r["model"] == mname and r["node"] == node}
            L.append(f"- {mname} @{node}: ungated M1/XRAC = {e['m1_tile'] / e['xrac_tile']:.2f}x, INT8/XRAC = {e['int8_tile'] / e['xrac_tile']:.2f}x"
                     f" | clock-gated M1/XRAC = {g['m1_tile'] / g['xrac_tile']:.2f}x, INT8/XRAC = {g['int8_tile'] / g['xrac_tile']:.2f}x")
    open(f"{R}/system_tables.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
