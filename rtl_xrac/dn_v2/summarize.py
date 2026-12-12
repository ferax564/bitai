#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Evaluate the pre-registered M10b-route gates R1-R4 verbatim from the collected evidence and write
results/m10b_route/summary.json + report_tables.md. Run after collect_m10b.py and whole_model_mqar_ledger.py."""
import json
import os
import re

import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
R = os.path.join(ROOT, "results", "m10b_route")
if "--out" in sys.argv:  # M10b-route-v2: e.g. --out results/m10b_route_v2
    _o = sys.argv[sys.argv.index("--out") + 1]
    R = _o if os.path.isabs(_o) else os.path.join(ROOT, _o)
V2 = os.path.basename(R.rstrip("/")) != "m10b_route"
J = lambda p: json.load(open(os.path.join(R, p)))
JO = lambda p: json.load(open(os.path.join(R, p))) if os.path.exists(os.path.join(R, p)) else None
rtl, gl = J("verilator_rtl_summary.json"), J("gate_level_replay_summary.json")
meas, led = J("power/measured.json"), J("power/whole_model_ledger.json")
pnr, sta = meas["pnr"], meas["sta"]
TILES = ("dn", "gdn40", "gdn8")
NAME = {"dn": "dn_head_tile_v2", "gdn40": "gdn_head_tile_v2 (40-mul)", "gdn8": "gdn_head_tile_v2_m8 (8-mul)"}


def coarse_ops(d):
    txt = open(os.path.join(R, "synth", f"{d}_coarse_stat.txt")).read()
    return {k: sum(int(n) for n, kk in re.findall(r"^\s+(\d+)\s+\$(\w+?)(?:_\d+)?\s*$", txt, re.M) if kk == k)
            for k in ("mul", "macc", "div", "mod", "divfloor", "modfloor", "pow")}


def mism(summary):
    return sum(v for r in summary.values() if isinstance(r, dict) for k, v in r.items()
               if (k.endswith("mismatch") or k.endswith("violations")) and isinstance(v, int))


def ann(d, P):
    a = meas["designs"][d]["windows"][P]["power_W"]["annotation"]
    tot = sum(a.values())
    return {"saif_pins": a.get("saif", 0), "unannotated": a.get("unannotated", 0), "total_pins_reported": tot,
            "coverage_pct": 100.0 * a.get("saif", 0) / tot if tot else 0.0}


ops = {d: coarse_ops(d) for d in TILES}
EXPECTED_RUNS = {
    "dn|C128_s0_P64", "dn|C128_s0_P128", "dn|directed_dn_edge",
    "gdn40|H128_s0_P64", "gdn40|H128_s0_P128", "gdn40|directed_gdn_edge",
    "gdn8|H128_s0_P64", "gdn8|H128_s0_P128", "gdn8|directed_gdn_edge",
}
rtl_keys = {k for k in rtl if "|" in k}
gl_keys = {k for k in gl if "|" in k and not k.endswith("_prefix8")}
gl_sampled = {}
for k, v in gl.items():
    if isinstance(v, dict) and k in rtl and k in gl_keys and v.get("head_steps", 0) < rtl[k].get("head_steps", 0):
        ht = v.get("head_traces") or 1
        gl_sampled[k] = {
            "gl_head_steps": v.get("head_steps"),
            "rtl_head_steps": rtl[k].get("head_steps"),
            "steps_per_trace": v.get("head_steps", 0) // ht,
        }
replayed_checks_pass = (
    rtl_keys == EXPECTED_RUNS and gl_keys == EXPECTED_RUNS and
    mism(rtl) == 0 and mism(gl) == 0 and
    sum(r.get("width_audit_M10B_OVF_lines", 0) for r in rtl.values() if isinstance(r, dict)) == 0 and
    sum(r.get("width_audit_M10B_OVF_lines", 0) for r in gl.values() if isinstance(r, dict)) == 0 and
    sum(ops["dn"].values()) == 0 and pnr["dn"].get("generic_mul_div_cells_in_routed_netlist") == 0
)
naud = JO("netlist_audit.json") or {}
anc = JO("power/anchors_phase_power.json") or {}
anc_recs = [r for d in anc.values() for r in d.get("anchors", [])]
EXPECTED_ANCHORS_V2 = {("H128_s0_P64", 0), ("H128_s0_P64", 19), ("H128_s0_P128", 9), ("H128_s0_P128", 28)}
obs_anchors = {(r.get("archive"), r.get("j")) for r in anc_recs}
anchors_clean = (obs_anchors == EXPECTED_ANCHORS_V2 and
                 all(r["mismatches"] == 0 and r["M10B_OVF_lines"] == 0 and r["complete_trace"] for r in anc_recs))
shard_logs = [os.path.join(R, "logs", f) for f in os.listdir(os.path.join(R, "logs")) if f.startswith("gl_") and f.endswith(".log")]
stopiter = [os.path.basename(p) for p in shard_logs if "StopIteration" in open(p, errors="replace").read() or "Traceback" in open(p, errors="replace").read()]
shard_outs = sorted(os.listdir(os.path.join(R, "logs", "gl", "shards"))) if os.path.isdir(os.path.join(R, "logs", "gl", "shards")) else []
if V2:
    replayed_checks_pass = (replayed_checks_pass and not stopiter and len(shard_outs) == 28 and len(shard_logs) == 10 and
                            anchors_clean and all(naud.get(d, {}).get("all_instances_sky130_fd_sc_hd") for d in TILES))
frozen_full_window_met = not gl_sampled
r1 = {"rtl_runs": len(rtl_keys), "gl_runs": len(gl_keys),
      "expected_archives_present": (rtl_keys == EXPECTED_RUNS and gl_keys == EXPECTED_RUNS),
      "rtl_mismatches": mism(rtl), "gl_mismatches": mism(gl),
      "rtl_width_audit_lines": sum(r.get("width_audit_M10B_OVF_lines", 0) for r in rtl.values() if isinstance(r, dict)),
      "gl_width_audit_lines": sum(r.get("width_audit_M10B_OVF_lines", 0) for r in gl.values() if isinstance(r, dict)),
      "dn_coarse_ops": ops["dn"], "gdn40_coarse_mul": ops["gdn40"]["mul"], "gdn8_coarse_mul": ops["gdn8"]["mul"],
      "dn_routed_generic_mul_div_cells": pnr["dn"].get("generic_mul_div_cells_in_routed_netlist"),
      "replayed_checks_pass": replayed_checks_pass,
      "gate_level_sampled_windows": gl_sampled,
      "frozen_full_window_gate_level_met": frozen_full_window_met,
      "truncated_gdn_drain_flush_comparisons": "SKIPPED (0 comparisons performed on truncated trained GDN traces; covered on directed_gdn_edge + full RTL)",
      "provenance_defects_v1": [
          "results/m10b_route/logs/gl_gdn8_P64.log ended in StopIteration during shard merge; gdn8|H128_s0_P64 summary record lacks a logged merge transcript and must be regenerated cleanly in M10b-route-v2."
      ] if not V2 else [],
      "pass": replayed_checks_pass and frozen_full_window_met}
if V2:
    r1.update({"routed_netlist_audit": naud, "merge_transcripts": sorted(os.path.basename(p) for p in shard_logs),
               "merge_transcripts_with_StopIteration_or_Traceback": stopiter, "individual_shard_records_saved": len(shard_outs),
               "gdn_steady_state_anchor_traces": [{k: r[k] for k in ("archive", "j", "head_steps", "mismatches", "M10B_OVF_lines",
                                                   "drains", "drain_beats_mismatch", "flushed_phys_hash_mismatch", "complete_trace")}
                                                  for r in anc_recs],
               "anchors_complete_and_bit_exact": anchors_clean})
r2 = {}
for d in TILES:
    s25 = sta[d]["by_MHz"].get("25", {})
    cov = [ann(d, P)["coverage_pct"] for P in ("P64", "P128")]
    setup_wns = s25.get("setup_wns_ns")
    hold_wns = s25.get("hold_wns_ns")
    ep = (JO("sta_endpoints.json") or {}).get(d, {})
    r2[d] = {"droute_violations": pnr[d]["droute_violations_final"], "setup_wns_25MHz_ns": setup_wns,
             "hold_wns_25MHz_ns": hold_wns, "fmax_MHz": sta[d].get("fmax_MHz"),
             "spef_in_excluded_inventory": f"pnr/{d}.spef" in J("excluded_intermediates.json"),
             "spef_annotation_report": ep.get("spef_annotation_report"), "spef_read_errors": ep.get("spef_read_errors"),
             "worst_setup_path_rtl": ep.get("worst_setup_path"), "saif_coverage_pct": cov}
    spef_ok = r2[d]["spef_in_excluded_inventory"] and (not V2 or (ep.get("spef_read_errors") == 0 and bool(ep.get("spef_annotation_report"))))
    r2[d]["pass"] = (r2[d]["droute_violations"] == 0 and
                     setup_wns is not None and setup_wns >= 0.0 and
                     hold_wns is not None and hold_wns >= 0.0 and
                     spef_ok and min(cov) > 95.0)
if "slice" in sta and "slice" in pnr:
    hs = sta["slice"]["by_MHz"].get("25", {}).get("hold_wns_ns")
    r2["slice"] = {"droute_violations": pnr["slice"]["droute_violations_final"], "hold_wns_25MHz_ns": hs,
                   "setup_wns_25MHz_ns": sta["slice"]["by_MHz"].get("25", {}).get("setup_wns_ns"),
                   "note": "latch array: setup slack is latch time-borrowing (0.0 is legitimate); gated on DRC + hold only"}
    r2["slice"]["pass"] = r2["slice"]["droute_violations"] == 0 and hs is not None and hs >= 0.0
r2_pass = all(r2[d]["pass"] for d in r2)
r1_verdict = ("FAIL" if not r1["replayed_checks_pass"] else "PASS" if frozen_full_window_met else
              "PARTIAL: 0 mismatches on every replayed vector (all RTL; gate-level DN full windows + GDN directed full); "
              "GDN trained windows replayed at gate level only as 32-trace x 8-step samples (drain/flush comparisons skipped" +
              ("; gdn8 P64 shard-merge log had StopIteration" if not V2 or stopiter else "") +
              (f"; {len(anc_recs)} full-length gdn40 anchor traces bit-exact incl. drain/flush" if V2 and anchors_clean else "") +
              ") -> frozen full-window clause NOT met")
summary = {"milestone": "M10b-route", "R1": r1, "R1_verdict": r1_verdict,
           "R2": r2, "R2_verdict": "PASS" if r2_pass else "FAIL",
           "R3": led["R3_ratio"], "R3_verdict": led["R3_verdict"],
           "R4_min_robust_10ms_CG_RET": led["R4_min_robust_10ms_CG_RET"], "R4_verdict": led["R4_verdict"],
           "x_propagation": "4-state X-propagation: UNTESTED. Verilator is 2-state; gate-level replays ran with "
                            "+verilator+rand+reset+2 (concrete random initial flop/latch values) and matched frozen hashes, "
                            "which does not prove absence of 4-state X propagation."}
if V2:
    xp = {d: JO(f"xprop/{d}_xprop.json") for d in TILES}
    summary["milestone"] = "M10b-route-v2"
    summary["x_propagation"] = {"tool": "Icarus iverilog/vvp 4-state, routed netlist with Liberty-function cell models, all-X flops + all-X SRAM",
                                "per_tile": xp, "pass": all(x and x.get("pass") for x in xp.values())}
    led_v = led.get("R3_variants", {})
    summary["R3_variants"] = led_v
    summary["power_basis"] = led.get("power_basis")
    summary["anchors"] = {d: {a: {k: v for k, v in rec.items() if k in ("P_unbiased_W", "P_prefix_32x8_W", "unbiased_vs_prefix_pct",
                                                                          "steady_spread_pct", "anchors_used")}
                              for a, rec in x.get("by_archive", {}).items()} for d, x in anc.items()}
    summary["dn_prefix_vs_full"] = JO("power/dn_prefix_vs_full.json")
    summary["saif_vcd_xchk"] = {d: {t: {k: r.get(k) for k in ("coverage_pct", "total", "delta_vs_hier_vcd_pct", "group_delta_vs_hier_vcd_pct")}
                                    for t, r in x["rows"].items()} for d, x in (JO("power/saif_vcd_xchk_summary.json") or {}).items()}
    cgb = JO("power/clock_gating_bound.json") or {}
    summary["clock_gating_bound"] = {d: {k: {kk: v[kk] for kk in ("P_ungated_W", "P_gated_bound_W", "gated_over_ungated")}
                                         for k, v in x.items() if isinstance(v, dict) and "gated_over_ungated" in v}
                                     for d, x in cgb.get("designs", {}).items()}
    summary["R4_variants_10ms_CG_RET"] = {P: {v: led["R4_ratio_H_over_C"][P][v]["10"]["CG_RET"] for v in led["R4_ratio_H_over_C"][P]}
                                          for P in led["R4_ratio_H_over_C"]}
    up = JO("power/upstream_slice_icg.json")
    summary["upstream_slice_icg"] = {k: up[k] for k in ("E_icg_per_cycle_J", "primary_per_active_engine_cycle_J",
                                                       "P_idle_slice_ungated_W", "ungated_all_1024_slices_W")} if up else None
json.dump(summary, open(os.path.join(R, "summary.json"), "w"), indent=1)

T = [f"# {summary['milestone']} report tables (generated by rtl_xrac/dn_v2/summarize.py)", "",
     "## Synthesis (Yosys + yosys-slang, sky130_fd_sc_hd TT 1.8 V 25 C)", "",
     "| tile | coarse $mul | $macc | $div | $mod | mapped cells | mapped area um^2 |", "|---|---|---|---|---|---|---|"]
for d in TILES:
    txt = open(os.path.join(R, "synth", f"{d}_mapped_stat.txt")).read()
    area = re.search(r"Chip area for module .*?: ([0-9.]+)", txt)
    cells = re.search(r"^\s+(\d+)\s+\S+\s+cells\s*$", txt, re.M)
    T.append(f"| {NAME[d]} | {ops[d]['mul']} | {ops[d]['macc']} | {ops[d]['div']} | {ops[d]['mod']} | "
             f"{cells.group(1) if cells else '?'} | {float(area.group(1)) if area else float('nan'):.0f} |")
T += ["", "## Place & route (OpenROAD from the openroad/orfs image (v2: pinned digest), CTS + global + detailed route, OpenRCX)", "",
      "| tile | die um^2 | core um^2 | std-cell area um^2 | util % | routed cells | CTS clkbuf | wirelength um | vias | DRC after droute |",
      "|---|---|---|---|---|---|---|---|---|---|"]
for d in TILES + ("slice",):
    p = pnr.get(d, {})
    T.append(f"| {d} | {p.get('die_area_um2', 0):.0f} | {p.get('core_area_um2', 0):.0f} | {p.get('design_area_um2') or 0:.0f} | "
             f"{p.get('utilization_pct')} | {p.get('routed_cells')} | {p.get('cts_clkbuf_cells')} | {p.get('wirelength_um', 0):.0f} | "
             f"{p.get('vias')} | {p.get('droute_violations_final')} |")
T += ["", "## Post-route STA (OpenSTA 3.2.0, OpenRCX SPEF, propagated clock, I/O delay 0.2 T, 0.25 ns uncertainty)", "",
      "| tile | setup/hold WNS @10 MHz | @20 MHz | @25 MHz | f_max MHz (hold WNS there) |", "|---|---|---|---|---|"]
for d in TILES + ("slice",):
    s = sta.get(d, {})
    b = s.get("by_MHz", {})
    cell = lambda m: f"{b[m]['setup_wns_ns']:+.2f} / {b[m]['hold_wns_ns']:+.3f}" if m in b else "-"
    if d == "slice":
        fmax_str = f"n/a (latch borrowing; setup-only {s.get('fmax_MHz', float('nan')):.1f} MHz has hold {s.get('hold_wns_at_fmax_ns', float('nan')):+.3f} ns)"
    else:
        fmax_str = f"{s.get('fmax_MHz', float('nan')):.2f} ({s.get('hold_wns_at_fmax_ns', float('nan')):+.3f})"
    T.append(f"| {d} | {cell('10')} | {cell('20')} | {cell('25')} | {fmax_str} |")
T += ["", "## Post-route power (25 MHz, SPEF + SAIF, W). DN: full-window SAIF. GDN: SAIF of the gate-level sample (32 traces x first 8 steps; v2 energy uses the phase-weighted anchors instead, see ledger power basis); cycles = exact full-window RTL count", "",
      "| tile | window | cycles | internal | switching | leakage | total | seq / comb / clock total | SAIF coverage |", "|---|---|---|---|---|---|---|---|---|"]
for d in TILES:
    for P in ("P64", "P128"):
        w = meas["designs"][d]["windows"][P]
        p, g = w["power_W"], w["power_W"]["groups"]
        a = ann(d, P)
        T.append(f"| {d} | {P} | {w['cycles']} | {p['internal']:.4e} | {p['switching']:.4e} | {p['leakage']:.4e} | {p['total']:.4e} | "
                 f"{g['Sequential']['total']:.3e} / {g['Combinational']['total']:.3e} / {g['Clock']['total']:.3e} | "
                 f"{a['coverage_pct']:.2f}% ({a['saif_pins']}/{a['total_pins_reported']}) |")
T += ["", open(os.path.join(R, "power", "ledger_tables.md")).read()]
T += ["", "## Gates", "", f"- R1 (RTL + post-route gate-level bit-exactness, DN 0-mul): **{summary['R1_verdict']}** — {json.dumps(r1)}",
      f"- R2 (physical closure): **{summary['R2_verdict']}** — {json.dumps(r2)}",
      f"- R3 (>= 2.5x head-step energy): **{summary['R3_verdict']}** — {json.dumps(led['R3_ratio'])}",
      f"- R4 (whole-model, 10 ms, robust over memory sensitivity): **{summary['R4_verdict']}** (min ratio {summary['R4_min_robust_10ms_CG_RET']})"]
open(os.path.join(R, "report_tables.md"), "w").write("\n".join(T) + "\n")
print(json.dumps({k: v for k, v in summary.items() if k.endswith("verdict") or k.startswith("R4_min")}, indent=1))
