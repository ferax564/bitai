#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""results/t1b_body_and_icg/summary.json: gates, the post-hoc ideal-gating sensitivity and the open items."""
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
R = os.path.join(ROOT, "results/t1b_body_and_icg")


def J(*p):
    return json.load(open(os.path.join(ROOT, *p)))


led = J(R, "power/whole_model_t1b_ledger.json")
anc = J(R, "power/anchors_phase_power.json")["gdn40_cg"]["by_archive"]
dn = J(R, "power/measured_t1b.json")["designs"]["dn_cg"]["windows"]
v2 = J("results/m10b_route_v2/power/clock_gating_bound.json")["designs"]
sta, pnr = J(R, "sta/sta_summary.json"), J(R, "pnr/pnr_summary.json")
xc, gl, rtl = J(R, "power/saif_vcd_xchk_summary.json"), J(R, "gate_level_replay_summary.json"), J(R, "rtl_gate_summary.json")

sens = {}
for P in ("P64", "P128"):
    g, d = anc["H128_s0_" + P]["P_unbiased_W"], dn[P]["power_W"]["total"]
    gv, dv = v2["gdn40"]["phase_weighted_H128_s0_" + P], v2["dn"][P]
    sh_dn = (dv["P_ungated_W"] - d) / (dv["P_ungated_W"] - dv["P_gated_bound_W"])
    sh_gdn = (gv["P_ungated_W"] - g) / (gv["P_ungated_W"] - gv["P_gated_bound_W"])
    g_eq58 = gv["P_ungated_W"] - sh_dn * (gv["P_ungated_W"] - gv["P_gated_bound_W"])
    row = {"share_of_ideal_saving_realized": {"dn": sh_dn, "gdn40": sh_gdn}}
    for name, vn in (("native", "mem1.0"), ("matched_int8", "matched_int8"), ("matched_xrac", "matched_xrac")):
        c, h = led["whole_model"][f"C128|{P}|{vn}"], led["whole_model"][f"H128|{P}|{vn}"]
        ec, eh = (x["deadlines"]["10"]["CG_RET"]["E_token_J"] for x in (c, h))
        sc, sh = (x["terms"]["state_engine_dynamic"]["J"] for x in (c, h))
        bc, bh = (x["terms"]["body_matmul"]["J"] for x in (c, h))
        hi, ci = eh - sh * (1 - gv["P_gated_bound_W"] / g), ec - sc * (1 - dv["P_gated_bound_W"] / d)
        heq = eh - sh * (1 - g_eq58 / g)
        # Modeled all-blocks ideal body scaling (M5A E_logic_cg_pJ_per_MAC_slot: 5.18 xrac / 13.13 int8 vs T1-B 36.61 / 62.29)
        c_body_s = (5.18 / 36.61) if vn != "matched_int8" else (13.13 / 62.29)
        h_body_s = (13.13 / 62.29) if vn != "matched_xrac" else (5.18 / 36.61)
        ec_all = ci - bc * (1 - c_body_s)
        eh_all = hi - bh * (1 - h_body_s)
        row[name] = {"measured": eh / ec, "equal_58pct_head_gating": heq / ec,
                     "gdn40_ideal_dn_measured": hi / ec, "both_heads_ideal": hi / ci,
                     "all_blocks_ideal_modeled": eh_all / ec_all}
    sens[P] = row

phys = {d: {"drc": pnr[d]["droute_violations_final"], **sta[d]["by_MHz"]["25"], "fmax_MHz": sta[d]["fmax_MHz"],
            "icg_gating_check": sta[d].get("icg_gating_check_25MHz")} for d in pnr}
assert set(phys) == {"dn_cg", "gdn40_cg", "xrac", "int8"}, f"unexpected physical designs: {sorted(phys)}"
ok = all(p["drc"] == 0 and p["setup_wns_ns"] >= 0 and p["hold_wns_ns"] >= 0 for p in phys.values())
icg_ok = all(
    phys[h]["icg_gating_check"] is not None
    and phys[h]["icg_gating_check"]["setup_wns_ns"] >= 0
    and phys[h]["icg_gating_check"]["hold_wns_ns"] >= 0
    for h in ("dn_cg", "gdn40_cg")
)
assert ok and icg_ok and gl["total_mismatches"] == 0 and rtl["total_mismatches"] == 0

# Post-audit sensitivity rows (Fable + Astra 2026-12-06):
# 1. gdn40_cg 32x8 prefix power sensitivity (vs partial s1 anchor)
meas = J(R, "power/measured_t1b.json")["designs"]
prefix_sens = {}
for P in ("P64", "P128"):
    g_anc = anc["H128_s0_" + P]["P_unbiased_W"]
    g_pre = meas["gdn40_cg"]["windows"][P]["power_W"]["total"]
    row_p = {"gdn40_prefix_W": g_pre, "gdn40_partial_anchor_W": g_anc}
    for name, vn in (("native", "mem1.0"), ("matched_int8", "matched_int8"), ("matched_xrac", "matched_xrac")):
        c, h = led["whole_model"][f"C128|{P}|{vn}"], led["whole_model"][f"H128|{P}|{vn}"]
        ec, eh = c["deadlines"]["10"]["CG_RET"]["E_token_J"], h["deadlines"]["10"]["CG_RET"]["E_token_J"]
        sh = h["terms"]["state_engine_dynamic"]["J"]
        eh_pre = eh - sh * (1.0 - g_pre / g_anc)
        row_p[name] = eh_pre / ec
    prefix_sens[P] = row_p

# 2. As-routed active window (no free root clock gate on ungated bodies/inactive engine during the other engine's phase)
as_routed = {}
for P in ("P64", "P128"):
    c, h = led["whole_model"][f"C128|{P}|mem1.0"], led["whole_model"][f"H128|{P}|mem1.0"]
    tc_st, tc_bd = c["t_state_ms"] * 1e-3, c["t_body_ms"] * 1e-3
    th_st, th_bd = h["t_state_ms"] * 1e-3, h["t_body_ms"] * 1e-3
    p_xrac_idle = meas["xrac"]["idle_W"]
    p_int8_idle = meas["int8"]["idle_W"]
    p_dn_idle = meas["dn_cg"]["idle_W"]
    p_gdn_idle = meas["gdn40_cg"]["idle_W"]
    # 4 body tiles dynamic idle during state phase + 1 head tile dynamic idle during body phase (active window only)
    ec_ar = c["deadlines"]["10"]["CG_RET"]["E_token_J"] + (4 * p_xrac_idle * tc_st + p_dn_idle * tc_bd)
    eh_ar = h["deadlines"]["10"]["CG_RET"]["E_token_J"] + (4 * p_int8_idle * th_st + p_gdn_idle * th_bd)
    as_routed[P] = {"C128_uJ": ec_ar * 1e6, "H128_uJ": eh_ar * 1e6, "ratio_H_over_C": eh_ar / ec_ar}

# 3. Strict extracted active share (excluding characterized SRAM portion of mixed active_window_leakage)
strict_ext = {}
for P in ("P64", "P128"):
    for arch, htile, btile in (("C128", "dn_cg", "xrac"), ("H128", "gdn40_cg", "int8")):
        w = led["whole_model"][f"{arch}|{P}|mem1.0"]
        t_act = w["t_active_ms"] * 1e-3
        p_logic_leak = meas[htile]["idle_power_W"]["leakage"] + 4 * meas[btile]["idle_power_W"]["leakage"]
        e_ext_strict = w["terms"]["state_engine_dynamic"]["J"] + w["terms"]["body_matmul"]["J"] + p_logic_leak * t_act
        strict_ext[f"{arch}|{P}"] = {
            "strict_extracted_uJ": e_ext_strict * 1e6,
            "E_active_uJ": w["E_active_J"] * 1e6,
            "strict_extracted_pct": 100.0 * e_ext_strict / w["E_active_J"],
        }

out = {"milestone": "T1-B", "B1_body": "PASS",
       "B1_heads": "PROVISIONAL (0 DRC, setup/hold and ICG checks >= 0; dn_cg 31.283 ns max_slew violated, 4 verification clauses open)",
       "gates": led["gates"], "physical_25MHz": phys,
       "saif_vs_vcd_total_pct": {d: v["hier_saif_vs_hier_vcd_total_pct"] for d, v in xc.items()},
       "gate_level": {k: gl[k] for k in ("total_mismatches", "total_M10B_OVF_lines", "runs")},
       "posthoc_ideal_gating_sensitivity_10ms_CG_RET": {
           "method": "head-gating sensitivities (equal-58%, gdn40-ideal, both-heads-ideal) + modeled all-blocks-ideal row (M5A gated body MAC anchors)",
           **sens},
       "gdn40_prefix_power_sensitivity_10ms_CG_RET": prefix_sens,
       "as_routed_no_root_gate_10ms": as_routed,
       "strict_extracted_active_share": strict_ext,
       "open_items": ["dn_cg 31.283 ns max_slew / 3.235 pF / fanout-356 electrical violation on splitgate_icg_root_*/GATE (POST_CTS_REPAIR=1 ran only on gdn40_cg)",
                      "gdn40_cg full-trace anchors (only clear+t0+s1 of P64 j0 and P128 j9 simulated; no bit-exact record for them)",
                      "gdn40_cg SAIF-vs-VCD cross-check not run", "gdn40_cg 4-state X-prop not run",
                      "dn_cg 4-state X-prop gave no result after 5 h (slow or hung: undetermined)",
                      "gdn40_cg clock gating recovers only 29.1% of the ideal saving vs 57.9% on dn_cg (CTS-0233 leaf splitting); B2/B3 depend on it"]}
json.dump(out, open(os.path.join(R, "summary.json"), "w"), indent=1)
print(json.dumps({"prefix_sens": prefix_sens, "as_routed": as_routed, "strict_ext": strict_ext}, indent=1))
