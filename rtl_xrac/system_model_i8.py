#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Milestone 5A system model: xrac_tile_i8 vs the three M2 tiles, SAME formulas and MODELED constants as
system_model.py (imported, not copied). MEASURED inputs: rpt/system.json (M2: xrac_tile, m1_tile, int8_tile,
untouched) + rpt_i8/ (this milestone: Yosys area, OpenROAD post-placement slack, OpenSTA VCD power + per-flop
split, co-sim cycles/token, stim op histogram). Only difference in the memory model: xrac_tile_i8 reads
1-byte activations per matvec cycle (vs 4 B for xrac/m1) and pays the explicit q8 quantizer traffic
(2 Q16 reads + 1 int8 write per quantized element). Writes rpt_i8/system_i8.json + rpt_i8/system_tables_i8.md."""
import glob
import json
import os

import system_model as SM

HERE = os.path.dirname(os.path.abspath(__file__))
RI8 = os.path.join(HERE, "rpt_i8")
T8, S8 = "xrac_tile_i8", "xrac_i8"
TILES = (T8, "xrac_tile", "m1_tile", "int8_tile")
SHORT = {**SM.SHORT, T8: S8}
NAME = {T8: "xrac_tile_i8 (M5A, int8)", "xrac_tile": "xrac_tile (M2, Q16)", "m1_tile": "m1_tile", "int8_tile": "int8_tile"}


def measure_i8(period):
    f = 1e9 / period
    SM.R = RI8
    cos = [SM.jl(p) for p in sorted(glob.glob(f"{RI8}/cosim_shard*.json"))]
    cyc_tok = sum(c["cycles"] for c in cos) / sum(c["tokens"] for c in cos)
    s, pp, sp = SM.sta(T8), SM.pnr(T8), SM.psplit(S8)
    pdyn = s.get("P_int_W", 0) + s.get("P_sw_W", 0)
    h = SM.jl(f"{RI8}/stim_rtl_{S8}.json")["op_hist"]
    busy = sum(h) - h[0] - h[1] - h[2]                 # identical duty rule to system_model.py
    duty = min(1.0, 2.0 * busy / max(1, sum(h)))
    pdyn_cg = pdyn - sp.get("gat", 0.0) * (1 - duty)
    fmax = 1e3 / (period - pp["pp_slack_ns"]) if pp["pp_slack_ns"] is not None else None
    lanes = {L: SM.area(T8, L) for L in (1, 4, 16) if SM.area(T8, L)}
    slope = (lanes[16] - lanes[4]) / 12
    return {"area_um2": SM.area(T8), "cells": SM.cells(T8), "coarse": SM.coarse(T8), **s, **pp,
            "fmax_MHz": fmax, "f_run_MHz": min(f / 1e6, fmax) if fmax else f / 1e6,
            "area_by_lanes": lanes, "area_per_lane_um2": slope, "area_fixed_um2": lanes[16] - 16 * slope,
            "area_L256_um2_linear": lanes[16] + 240 * slope, "cycles_per_token": cyc_tok,
            "E_logic_dyn_uJ_tok": pdyn * cyc_tok / f * 1e6, "E_logic_dyn_pJ_cycle": pdyn / f * 1e12,
            "P_flops_always_active_W": sp.get("act"), "P_flops_gateable_W": sp.get("gat"),
            "n_flops_always_active": sp.get("act_n"), "n_flops_gateable": sp.get("gat_n"), "gate_duty": duty,
            "P_dyn_clockgated_W": pdyn_cg, "E_logic_cg_uJ_tok": pdyn_cg * cyc_tok / f * 1e6,
            "cosim_tokens": sum(c["tokens"] for c in cos), "cosim_mismatches": sum(c["mismatches"] for c in cos)}


def main():
    period = float(os.environ.get("PERIOD_NS", 20))
    m2 = json.load(open(os.path.join(HERE, "rpt", "system.json")))
    M = {t: m2["measured"][t] for t in ("xrac_tile", "m1_tile", "int8_tile")}
    M[T8] = measure_i8(period)

    def fam(d, nl, V=256):
        r = dict(m2["models"][next(k for k, v in m2["models"].items() if v["d"] == d)])
        r["q8_words"] = nl * (3 * d + 2 * d) + d     # quantized vectors/token: xn1, o, xn2 (d each), relu (hid=2d); + head input
        return r

    models = {"1.3M (trained d=192)": fam(192, 4), "10M": fam(384, 8), "50M": fam(704, 12)}
    m13 = models["1.3M (trained d=192)"]["macs_tok"]
    E_mac = {t: M[t]["E_logic_dyn_uJ_tok"] / m13 * 1e6 for t in TILES}
    E_mac_cg = {t: M[t]["E_logic_cg_uJ_tok"] / m13 * 1e6 for t in TILES}
    BPW = {T8: 2.0, "xrac_tile": 2.0, "m1_tile": 2.0, "int8_tile": 8.0}
    ACT_B = {T8: 1, "xrac_tile": 4, "m1_tile": 4, "int8_tile": 1}
    rows = []
    for mname, mm in models.items():
        for node in ("130nm", "7nm"):
            k = SM.kscale(node)
            e_w, e_rf = SM.HOROWITZ_45["sram32k_pJ_per_B"] * k, SM.HOROWITZ_45["rf8k_pJ_per_B"] * k
            ks = 1.0 if node == "130nm" else SM.LOGIC_7NM_FROM_130
            for t in TILES:
                wB = mm["mat_params"] * BPW[t] / 8 + mm["d"] * 2
                aB = mm["macs_tok"] / 16 * ACT_B[t] + 2 * mm["state_B"] + mm["out_words"] * 4
                if t == T8:
                    aB += mm["q8_words"] * (2 * 4 + 1)       # Q8_ACC + Q8_OUT read the Q16 vector, write int8
                logic, logic_cg = E_mac[t] * mm["macs_tok"] * 1e-6 * ks, E_mac_cg[t] * mm["macs_tok"] * 1e-6 * ks
                mem = (wB * e_w + aB * e_rf) * 1e-6
                bits = mm["mat_params"] * BPW[t] + 256 * mm["d"] * 16
                cyc = M[t]["cycles_per_token"] * mm["macs_tok"] / m13
                rows.append({"model": mname, "node": node, "tile": t, "weight_KB": wB / 1024,
                             "sram_mm2": bits * SM.NODES[node]["bit_um2"] * 1e-6, "E_weight_uJ": wB * e_w * 1e-6,
                             "E_act_uJ": aB * e_rf * 1e-6, "E_logic_uJ": logic, "E_logic_cg_uJ": logic_cg,
                             "E_tok_uJ": mem + logic, "E_tok_cg_uJ": mem + logic_cg,
                             "tok_s_L16": M[t]["f_run_MHz"] * 1e6 / cyc,
                             "P20_cg_with_sram_leak_uW": 20 * (mem + logic_cg) + bits * SM.NODES[node]["sram_leak_pW_bit"] * 1e-6})
    out = {"period_ns": period, "measured": M, "models": models, "system": rows,
           "E_logic_pJ_per_MAC_slot": E_mac, "E_logic_cg_pJ_per_MAC_slot": E_mac_cg}
    json.dump(out, open(f"{RI8}/system_i8.json", "w"), indent=1, default=str)

    L = ["| tile (L=16, sky130hd tt) | `$mul` | `$macc` | mapped cells | logic area, Yosys-mapped (µm²) | post-placement area (µm²) | slack @%.0f ns | f_max (MHz) | P_dyn (mW) | E_logic/tok measured (µJ) | E_logic/tok clock-gated (µJ) | cycles/tok |" % period,
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in TILES:
        m = M[t]
        L.append(f"| {NAME[t]} | {m['coarse']['$mul']} | {m['coarse']['$macc']} | {m['cells']} | {m['area_um2']:.0f} | "
                 f"{m['pp_area_um2']:.0f} | {m['pp_slack_ns']:+.2f} | {m['fmax_MHz']:.1f} | "
                 f"{(m.get('P_int_W', 0) + m.get('P_sw_W', 0)) * 1e3:.2f} | {m['E_logic_dyn_uJ_tok']:.2f} | {m['E_logic_cg_uJ_tok']:.2f} | {m['cycles_per_token']:.0f} |")
    x = M[T8]
    L.append("")
    for t in ("xrac_tile", "m1_tile", "int8_tile"):
        L.append(f"- {NAME[t]} / i8: logic area {M[t]['area_um2'] / x['area_um2']:.2f}x, post-placement {M[t]['pp_area_um2'] / x['pp_area_um2']:.2f}x, "
                 f"f_max i8/{SHORT[t]} {x['fmax_MHz'] / M[t]['fmax_MHz']:.2f}x, logic E/tok {M[t]['E_logic_dyn_uJ_tok'] / x['E_logic_dyn_uJ_tok']:.2f}x measured, "
                 f"{M[t]['E_logic_cg_uJ_tok'] / x['E_logic_cg_uJ_tok']:.2f}x clock-gated")
    L += ["", "| model | node | tile | weight KB | E_weights (µJ) | E_act+state (µJ) | E_logic meas / gated (µJ) | **E/tok meas / gated (µJ)** | tok/s L16 | P @20 tok/s gated + SRAM leak (µW) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['model']} | {r['node']} | `{SHORT[r['tile']]}` | {r['weight_KB']:.0f} | {r['E_weight_uJ']:.3f} | {r['E_act_uJ']:.3f} | "
                 f"{r['E_logic_uJ']:.3f} / {r['E_logic_cg_uJ']:.3f} | **{r['E_tok_uJ']:.3f} / {r['E_tok_cg_uJ']:.3f}** | {r['tok_s_L16']:.0f} | {r['P20_cg_with_sram_leak_uW']:.1f} |")
    L += ["", "System energy ratios (vs xrac_tile_i8; measured / clock-gated):"]
    for mname in models:
        for node in ("130nm", "7nm"):
            e = {r["tile"]: (r["E_tok_uJ"], r["E_tok_cg_uJ"]) for r in rows if r["model"] == mname and r["node"] == node}
            L.append(f"- {mname} @{node}: " + ", ".join(
                f"{SHORT[t]}/i8 = {e[t][0] / e[T8][0]:.2f}x / {e[t][1] / e[T8][1]:.2f}x" for t in ("int8_tile", "m1_tile", "xrac_tile")))
    open(f"{RI8}/system_tables_i8.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
