#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""T1-B composed whole-model batch-1 MQAR energy ledger (C128 vs H128, d=256, L=4, H=2, d_k=128, 25 MHz).

Same accounting skeleton as M10b-route-v2 (rtl_xrac/dn_v2/whole_model_mqar_ledger.py, read-only), with two blocks swapped:
  * state engine: the v2 UNGATED head tiles (+ the optimistic ideal clock-gating bound) -> the T1-B post-route RTL-ICG
    gated head tiles dn_cg / gdn40_cg (OpenRCX SPEF + SAIF; gdn40_cg = phase-weighted full-trace anchors when present)
  * body matmuls: the modeled M5A per-MAC energies -> post-route xrac_tile_i8 (C128) / int8_tile (H128) energies from
    real MQAR body matmul streams (OpenRCX SPEF + merged gate-level SAIF), per useful MAC, dynamic part; tile leakage and
    clock-running idle power also extracted.
Every term is tagged:
  extracted       post-route Sky130HD tile, OpenRCX SPEF + gate-level SAIF, OpenSTA 3.2.0 report_power
  characterized   v2 latch_bank_slice (routed, gate-level SAIF on recorded SRAM streams) - reused from v2 measured.json
  modeled         op counts x per-op energy (M5A per-MAC energy for the non-matmul glue; per-bit slice energies for
                  weight fetch / activation buffers / context switch)
Policies (as v2): CG_RET (primary), ALWAYS_ON (clock-running idle of state AND body tiles, serial wait charged: the
state tile idles while the body runs and vice versa), PG_RET. Deadlines 5 / 10 (primary) / 20 ms.
Gates (pre-registered in the T1-B spec):
  B2         native  H128(gdn40_cg + int8_tile) / C128(dn_cg + xrac_tile_i8) E/token, 10 ms CG_RET: >= 3.0x (floor 2.0x)
  B2-matched both recurrences on the SAME post-route body (int8_tile, and xrac_tile_i8):     >= 2.5x (floor 2.0x)
  B3         gated head-step gdn40_cg / dn_cg:                                               >= 5.0x
Inputs: results/t1b_body_and_icg/power/{measured_t1b.json, anchors_phase_power.json},
        results/m10b_route_v2/power/{measured.json, anchors_phase_power.json, clock_gating_bound.json,
        upstream_slice_icg.json, head_step_ledger.json, whole_model_ledger.json}, rtl_xrac/rpt_i8/system_i8.json.
Outputs: results/t1b_body_and_icg/power/{whole_model_t1b_ledger.json, head_step_t1b.json, ledger_t1b_tables.md}."""
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT = os.path.join(ROOT, "results", "t1b_body_and_icg", "power")
V2D = os.path.join(ROOT, "results", "m10b_route_v2", "power")


def J(p, opt=False):
    if opt and not os.path.exists(p):
        return None
    return json.load(open(p))


T = J(os.path.join(OUT, "measured_t1b.json"))
TANC = (J(os.path.join(OUT, "anchors_phase_power.json"), True) or {}).get("gdn40_cg", {})
V2 = J(os.path.join(V2D, "measured.json"))
V2ANC = (J(os.path.join(V2D, "anchors_phase_power.json")) or {}).get("gdn40", {})
V2CGB = J(os.path.join(V2D, "clock_gating_bound.json"))
V2UPI = J(os.path.join(V2D, "upstream_slice_icg.json"))
V2HS = J(os.path.join(V2D, "head_step_ledger.json"))
V2WM = J(os.path.join(V2D, "whole_model_ledger.json"))
M5A = J(os.path.join(ROOT, "rtl_xrac", "rpt_i8", "system_i8.json"))

F = 25e6
D, L, H, DK, VOCAB, HID = 256, 4, 2, 128, 257, 512
SEQ = {"P64": (64, 256), "P128": (128, 384)}
ARCH_OF = {"P64": "H128_s0_P64", "P128": "H128_s0_P128"}
RECALL = {"C128": {"P64": 0.9997, "P128": 0.9541}, "H128": {"P64": 0.9997, "P128": 0.9509}}  # deployed, 3-seed means (v2)
DEADLINES = ("5", "10", "20")
POLICIES = ("CG_RET", "ALWAYS_ON", "PG_RET")
N_BODY_TILES = 4                                   # 4 x L16 body tiles = 64 lanes (same as v2 BODY_LANES)
BODY_LANES = 16 * N_BODY_TILES
HEAD = {"t1b": {"C128": "dn_cg", "H128": "gdn40_cg"}, "v2": {"C128": "dn", "H128": "gdn40"}}
BODY = {"C128": "xrac", "H128": "int8"}
UPI_J = V2UPI["primary_per_active_engine_cycle_J"] if V2UPI else 0.0


def tagged(v, tag, note=""):
    return {"J": v, "tag": tag, "note": note}


# ------------------------------------------------------------------ head (state) tiles
def head_rec(src, fam):
    d = HEAD[src][fam]
    return d, (T if src == "t1b" else V2)["designs"][d]


def head_power(src, fam, P):
    """(total W, leakage W, provenance) of the state tile over the full window P."""
    d, rec = head_rec(src, fam)
    w = rec["windows"][P]
    tot, tag = w["power_W"]["total"], "full-window SPEF+SAIF"
    if w.get("activity_window", {}).get("sampled"):
        tag = f"32x{w['activity_window']['tmax_steps']}-step prefix SPEF+SAIF x full RTL cycles"
    anc = TANC if src == "t1b" else V2ANC
    if fam == "H128" and ARCH_OF[P] in anc.get("by_archive", {}):
        a = anc["by_archive"][ARCH_OF[P]]
        tot, tag = a["P_unbiased_W"], f"phase-weighted {a.get('anchor_kind', 'full-trace')} anchor(s) j={a['anchors_used']} x full RTL phase cycles"
    elif fam == "H128" and src == "v2" and ARCH_OF[P] in anc.get("pooled_by_archive", {}):
        tot, tag = anc["pooled_by_archive"][ARCH_OF[P]]["P_unbiased_pooled_W"], "v2 pooled anchors"
    return tot, w["power_W"]["leakage"], f"{rec['name']} {tag}"


def head_step(src, fam, P):
    d, rec = head_rec(src, fam)
    w = rec["windows"][P]
    sl = V2["slice"]
    kind = "dn" if fam == "C128" else "gdn"
    hs = w["head_steps"]
    p_tot, _, tag = head_power(src, fam, P)
    e_tile = p_tot * w["sim_time_s"]
    e_mem = 4 * (w["R_beats"] * sl["E_read_J"][kind] + w["W_beats"] * sl["E_write_J"][kind])
    e_leak = sl["P_leak_W"] * 128 * w["sim_time_s"]
    e_up = w["cycles"] * UPI_J
    return {"design": rec["name"], "src": src, "P": P, "head_steps": hs, "cycles": w["cycles"], "cycles_per_head_step": w["cycles"] / hs,
            "tile_power_W": p_tot, "tile_power_tag": tag, "E_tile_J": e_tile / hs, "E_mem_J": e_mem / hs,
            "E_mem_leak_J": e_leak / hs, "E_upstream_icg_J": e_up / hs, "E_head_step_J": (e_tile + e_mem + e_leak + e_up) / hs}


# ------------------------------------------------------------------ body tiles (extracted) + glue (modeled)
def body_tile(fam, P):
    """extracted per-useful-MAC dynamic energy / cycles of the post-route body tile on its NATIVE MQAR stream of window P"""
    d = BODY[fam]
    rec = T["designs"][d]
    w = rec["windows"].get(P) or rec["windows"]["all"]
    return {"tile": rec["name"], "E_dyn_per_mac_J": w["E_dyn_J"] / w["useful_macs"], "E_tot_per_mac_J": w["E_total_J"] / w["useful_macs"],
            "cycles_per_mac": w["cycles"] / w["useful_macs"], "P_leak_W": rec["leak_W"], "P_idle_dyn_W": rec["idle_W"],
            "window": P if P in rec["windows"] else "all", "pJ_per_MAC_slot": w["pJ_per_MAC_slot"], "pJ_per_useful_MAC": w["pJ_per_useful_MAC"]}


def m5a_glue_e():
    """M5A per-MAC-slot logic energy, used ONLY for the modeled non-matmul glue (as v2's body)"""
    return {"C128": M5A["E_logic_pJ_per_MAC_slot"]["xrac_tile_i8"] * 1e-12, "H128": M5A["E_logic_pJ_per_MAC_slot"]["int8_tile"] * 1e-12}


def glue_ops(fam):
    """per-token non-matmul op inventory (MAC-equivalents), identical to v2 body_ops() minus the matmul entry"""
    ops = {"conv4": L * 3 * D * 4, "norms_n1_n2_nf": (2 * L + 1) * 2 * D, "output_gating": L * 2 * D, "ffn_relu": L * HID,
           "argmax_257": VOCAB}
    if fam == "C128":
        ops["topk_q_k_K8"] = L * H * 2 * DK * 3
    else:
        ops["l2norm_q_k"] = L * H * 2 * (2 * DK + 32)
        ops["mixer_rmsnorm"] = L * 2 * D
        ops["gate_nonlin_exp_softplus"] = L * H * 2 * 32
    return ops


def v2_matmul_maceq():
    return L * (3 * D * D + 2 * 2 * D + D * D + D * D + 2 * D * HID) + VOCAB * D


def weight_bits(fam, bpp_c=2.0, bpp_h=8.0):
    mat = v2_matmul_maceq()
    small = L * (3 * D * 4 + 2 * D + 2 * 2) + D
    bpp = bpp_c if fam == "C128" else bpp_h
    return {"stored": (mat + VOCAB * D) * bpp + small * 16, "fetched": mat * bpp + D * 8 + small * 16}


def act_buffer_bits(fam):
    per_layer = (D + D + 3 * D + 3 * 3 * D + D + D + D + HID + D) + (2 * D if fam == "H128" else 0)
    return 2 * L * per_layer * (8 if fam == "C128" else 16)


def ledger(arch, P, head_src="t1b", body_fam=None, mem_scale=1.0, macro=False):
    fam = arch
    bfam = body_fam or fam
    hd, hrec = head_rec(head_src, fam)
    w = hrec["windows"][P]
    sl = V2["slice"]
    nq, Tn = SEQ[P]
    tokens = w["tokens"]
    kind = "dn" if fam == "C128" else "gdn"
    # ---- state engine (extracted)
    p_tot, p_leak_state, htag = head_power(head_src, fam, P)
    e_state_dyn = (p_tot - p_leak_state) * w["sim_time_s"] / tokens
    cycles_tok = w["cycles"] / tokens
    t_state = cycles_tok / F
    # ---- state memory (characterized v2 latch slice) / macro sensitivity
    if macro:
        mac = V2["macro_2k"]
        e_rd = e_wr = mac["E_access_J_per_32b"] * mem_scale
        p_mem_leak = mac["P_leak_W_per_2KiB"] * (256 * 1024 / 2048) * mem_scale
        bit_leak = mac["P_leak_W_per_2KiB"] / (2048 * 8) * mem_scale
        bit_rd = bit_wr = mac["E_access_J_per_32b"] / 32 * mem_scale
    else:
        e_rd, e_wr = sl["E_read_J"][kind] * mem_scale, sl["E_write_J"][kind] * mem_scale
        p_mem_leak = sl["P_leak_W"] * (256 * 1024 * 8 / (32 * 64)) * mem_scale
        bit_leak = sl["P_leak_W"] / (32 * 64) * mem_scale
        bit_rd, bit_wr = sl["E_read_J"]["gdn"] / 32 * mem_scale, sl["E_write_J"]["gdn"] / 32 * mem_scale
    e_mem_dyn = 4 * (w["R_beats"] / tokens * e_rd + w["W_beats"] / tokens * e_wr)
    ctx_bits = 175 if kind == "dn" else (128 * 16 + 128 * 34 + 17 + 7 + 7 + 1 + 7 + 1)
    e_ctx = L * H * ctx_bits * (bit_rd + bit_wr)
    p_ctx_leak = 7 * ctx_bits * bit_leak
    e_up = cycles_tok * UPI_J
    # ---- body: extracted matmul energy on the post-route body tile of bfam; the MAC count is this arch's real count
    bt = body_tile(bfam, P)
    macs = T["body_model_macs_per_token"][fam]
    e_body_mm = bt["E_dyn_per_mac_J"] * macs
    native = bfam == fam
    t_body_mm = bt["cycles_per_mac"] * macs / N_BODY_TILES / F
    gops = glue_ops(fam)
    e_g = m5a_glue_e()[bfam]
    glue_terms = {"glue_" + k: tagged(v * e_g, "modeled", f"{v} MAC-eq x {e_g * 1e12:.2f} pJ (M5A {bfam} tile)") for k, v in gops.items()}
    t_glue = sum(gops.values()) / BODY_LANES / F
    t_body = t_body_mm + t_glue
    wb = weight_bits(bfam)
    e_wfetch = wb["fetched"] * bit_rd
    p_wleak = wb["stored"] * bit_leak
    e_act = act_buffer_bits(bfam) * (bit_rd + bit_wr) / 2
    p_body_leak = N_BODY_TILES * bt["P_leak_W"]
    p_body_idle = N_BODY_TILES * bt["P_idle_dyn_W"]          # extracted clock-running idle (ALWAYS_ON)
    t_active = t_state + t_body
    p_logic_leak = p_leak_state + p_body_leak
    p_sram_leak = p_mem_leak + p_wleak + p_ctx_leak
    p_state_idle = hrec["idle_W"]
    terms = {
        "state_engine_dynamic": tagged(e_state_dyn, "extracted", f"{htag}, {cycles_tok:.0f} cycles/token"),
        "state_memory_RW": tagged(e_mem_dyn, "characterized" if not macro else "macro-analytical",
                                  f"{w['R_beats'] / tokens:.0f} R + {w['W_beats'] / tokens:.0f} W beats/token x 4 banks"),
        "state_memory_upstream_icg": tagged(e_up, "characterized+modeled", "v2 upstream head/slice ICG CLK pins per active engine cycle"),
        "body_matmul": tagged(e_body_mm, "extracted",
                              f"{macs} MACs/token x {bt['E_dyn_per_mac_J'] * 1e12:.4f} pJ dyn/useful MAC ({bt['tile']} post-route, "
                              f"{'native' if native else fam + ' MACs on the ' + bfam + ' body stream'} window {bt['window']})"),
        **glue_terms,
        "context_switch_8_heads": tagged(e_ctx, "modeled", f"{ctx_bits} bits/head-step R+W"),
        "weight_fetch": tagged(e_wfetch, "modeled", f"{wb['fetched']:.0f} bits x characterized per-bit read"),
        "activation_buffers": tagged(e_act, "modeled", f"{act_buffer_bits(bfam)} bits R+W x characterized per-bit"),
        "active_window_leakage": tagged((p_logic_leak + p_sram_leak) * t_active, "extracted+characterized",
                                        f"(logic {p_logic_leak * 1e6:.3f} + SRAM {p_sram_leak * 1e6:.3f} uW) x {t_active * 1e3:.4f} ms"),
    }
    e_active = sum(t["J"] for t in terms.values())
    by_tag = {}
    for t in terms.values():
        by_tag[t["tag"]] = by_tag.get(t["tag"], 0.0) + t["J"]
    res = {"arch": arch, "P": P, "head_src": head_src, "body": BODY[bfam], "mem_scale": mem_scale, "macro": macro,
           "t_active_ms": t_active * 1e3, "t_state_ms": t_state * 1e3, "t_body_ms": t_body * 1e3, "t_body_matmul_ms": t_body_mm * 1e3,
           "E_active_J": e_active, "E_active_by_tag_J": by_tag, "terms": terms, "P_logic_leak_W": p_logic_leak, "P_sram_leak_W": p_sram_leak,
           "P_state_idle_dyn_W": p_state_idle, "P_body_idle_dyn_W": p_body_idle, "deadlines": {}}
    for dl in DEADLINES:
        t_idle = float(dl) * 1e-3 - t_active
        ti = max(t_idle, 0.0)
        e_idle = {"CG_RET": ti * (p_logic_leak + p_sram_leak),
                  "ALWAYS_ON": p_state_idle * (t_body + ti) + p_body_idle * (t_state + ti) + (p_logic_leak + p_sram_leak) * ti,
                  "PG_RET": ti * p_sram_leak}
        res["deadlines"][dl] = {"met": t_idle >= 0, "t_idle_ms": t_idle * 1e3, **{
            pol: {"E_idle_J": e, "E_token_J": e_active + e, "E_sequence_J": Tn * (e_active + e),
                  "E_correct_query_J": Tn * (e_active + e) / (nq * RECALL[fam][P])} for pol, e in e_idle.items()}}
    return res


def main():
    hs = {src: {fam: {P: head_step(src, fam, P) for P in SEQ} for fam in ("C128", "H128")} for src in ("t1b", "v2")}
    b3 = {P: hs["t1b"]["H128"][P]["E_head_step_J"] / hs["t1b"]["C128"][P]["E_head_step_J"] for P in SEQ}
    v2r3 = {P: hs["v2"]["H128"][P]["E_head_step_J"] / hs["v2"]["C128"][P]["E_head_step_J"] for P in SEQ}
    v2r3_logged = V2HS["R3_ratio"] if V2HS else None
    v2_cg_bound = {P: V2HS["R3_variants"]["cg_both"][P]["gdn40/dn"] for P in SEQ} if V2HS and "cg_both" in V2HS.get("R3_variants", {}) else None
    saving = {fam: {P: 1.0 - hs["t1b"][fam][P]["E_head_step_J"] / hs["v2"][fam][P]["E_head_step_J"] for P in SEQ} for fam in ("C128", "H128")}
    led = {}
    variants = {"mem1.0": {}, "mem0.5": {"mem_scale": 0.5}, "mem2.0": {"mem_scale": 2.0}, "macro": {"macro": True},
                "matched_int8": {"body_fam": "H128"}, "matched_xrac": {"body_fam": "C128"}, "ungated_v2_heads": {"head_src": "v2"},
                "ungated_v2_heads_matched_int8": {"head_src": "v2", "body_fam": "H128"}}
    for arch in ("C128", "H128"):
        for P in SEQ:
            for v, kw in variants.items():
                led[f"{arch}|{P}|{v}"] = ledger(arch, P, **kw)

    def ratio(v, P, dl="10", pol="CG_RET"):
        a, b = led[f"H128|{P}|{v}"], led[f"C128|{P}|{v}"]
        if not (a["deadlines"][dl]["met"] and b["deadlines"][dl]["met"]):
            return None
        return a["deadlines"][dl][pol]["E_token_J"] / b["deadlines"][dl][pol]["E_token_J"]

    R = {P: {v: {dl: {pol: ratio(v, P, dl, pol) for pol in POLICIES} for dl in DEADLINES} for v in variants} for P in SEQ}
    mn = lambda xs: None if any(x is None for x in xs) else min(xs)
    b2 = mn([R[P]["mem1.0"]["10"]["CG_RET"] for P in SEQ])
    b2_robust = mn([R[P][v]["10"]["CG_RET"] for P in SEQ for v in ("mem0.5", "mem1.0", "mem2.0", "macro")])
    b2m = {v: mn([R[P][v]["10"]["CG_RET"] for P in SEQ]) for v in ("matched_int8", "matched_xrac")}
    b2m_min = mn(list(b2m.values()))
    b3_min = min(b3.values())
    ao_gated = mn([R[P]["mem1.0"]["10"]["ALWAYS_ON"] for P in SEQ])
    ao_ungated = mn([R[P]["ungated_v2_heads"]["10"]["ALWAYS_ON"] for P in SEQ])
    verdict = lambda x, g, fl: ("n/a (deadline missed)" if x is None else "PASS" if x >= g else
                                f"BELOW TARGET, ABOVE FLOOR ({fl}x)" if x >= fl else "FAIL (below hard floor)")
    gates = {"B2": {"value": b2, "target": 3.0, "floor": 2.0, "verdict": verdict(b2, 3.0, 2.0),
                    "definition": "min over P64/P128 of H128(gdn40_cg+int8_tile)/C128(dn_cg+xrac_tile_i8) E/token, 10 ms, CG_RET, 1x memory"},
             "B2_robust_min_mem_macro": b2_robust,
             "B2_matched": {"value": b2m_min, "by_body": b2m, "target": 2.5, "floor": 2.0, "verdict": verdict(b2m_min, 2.5, 2.0),
                            "definition": "min over P and over the two shared bodies (int8_tile, xrac_tile_i8), 10 ms CG_RET, 1x memory"},
             "B3": {"value": b3_min, "by_P": b3, "target": 5.0, "verdict": "PASS" if b3_min >= 5.0 else "FAIL",
                    "definition": "gated head-step energy gdn40_cg / dn_cg (tile extracted + characterized state memory + "
                                  "active-head leakage + upstream ICG), min over P",
                    "v2_ungated_recomputed": v2r3, "v2_ungated_logged": v2r3_logged, "v2_ideal_cg_bound_logged": v2_cg_bound,
                    "head_step_saving_vs_v2_ungated": saving},
             "ALWAYS_ON_10ms": {"gated_t1b": ao_gated, "ungated_v2_heads": ao_ungated,
                                "gated_rescues_above_2x": (ao_gated is not None and ao_gated >= 2.0)}}
    out = {"head_step": hs, "gates": gates, "ratios_H_over_C": R, "whole_model": led,
           "notes": {"body_matmul_per_MAC": {f"{fam}|{P}": body_tile(fam, P) for fam in ("C128", "H128") for P in SEQ},
                     "body_model_macs_per_token": T["body_model_macs_per_token"], "v2_matmul_maceq_per_token": v2_matmul_maceq(),
                     "N_BODY_TILES": N_BODY_TILES, "f_Hz": F,
                     "v2_whole_model_R4_min_robust": (V2WM or {}).get("R4_min_robust_10ms_CG_RET")}}
    json.dump(out, open(os.path.join(OUT, "whole_model_t1b_ledger.json"), "w"), indent=1)
    json.dump({"head_step": hs, "B3": gates["B3"]}, open(os.path.join(OUT, "head_step_t1b.json"), "w"), indent=1)
    # ---------------------------------------------------------------- markdown tables
    f2 = lambda v: "miss" if v is None else f"{v:.2f}x"
    Tb = ["## Head-step energy, gated (T1-B) vs ungated (v2), 25 MHz", "",
          "| src | design | P | head-steps | cycles/head-step | tile nJ | state mem R/W nJ | active-head leak nJ | upstream ICG nJ | **total nJ/head-step** | tile power basis |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for src in ("t1b", "v2"):
        for fam in ("C128", "H128"):
            for P in SEQ:
                h = hs[src][fam][P]
                Tb.append(f"| {src} | {h['design']} | {P} | {h['head_steps']} | {h['cycles_per_head_step']:.1f} | {h['E_tile_J'] * 1e9:.4f} | "
                          f"{h['E_mem_J'] * 1e9:.4f} | {h['E_mem_leak_J'] * 1e9:.5f} | {h['E_upstream_icg_J'] * 1e9:.4f} | "
                          f"**{h['E_head_step_J'] * 1e9:.4f}** | {h['tile_power_tag']} |")
    Tb += ["", "B3 gated head-step ratio gdn40_cg / dn_cg: " + ", ".join(f"{P} {b3[P]:.2f}x" for P in SEQ) +
           f" -> **{gates['B3']['verdict']}** (target >= 5.0x). v2 ungated (recomputed): " + ", ".join(f"{P} {v2r3[P]:.2f}x" for P in SEQ) +
           (("; v2 ideal-CG bound: " + ", ".join(f"{P} {v2_cg_bound[P]:.2f}x" for P in SEQ)) if v2_cg_bound else ""), "",
           "Head-step energy saved by real RTL ICG vs v2 ungated: " +
           "; ".join(f"{fam} {P} {100 * saving[fam][P]:.1f}%" for fam in saving for P in SEQ), ""]
    Tb += ["## Whole-model batch-1 MQAR energy per token (25 MHz, 1x memory, gated heads + post-route bodies)", "",
           "| arch | P | t_active ms (state + body) | E_active uJ | extracted uJ | characterized uJ | modeled uJ | E/token @5 ms CG_RET | @10 ms | @20 ms | E/correct query @10 ms uJ |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for arch in ("C128", "H128"):
        for P in SEQ:
            r = led[f"{arch}|{P}|mem1.0"]
            bt = r["E_active_by_tag_J"]
            ext = sum(v for k, v in bt.items() if k.startswith("extracted"))
            chz = sum(v for k, v in bt.items() if k.startswith("characterized") or k.startswith("macro"))
            mod = bt.get("modeled", 0.0)
            cells = [f"{r['deadlines'][dl]['CG_RET']['E_token_J'] * 1e6:.3f}" + ("" if r["deadlines"][dl]["met"] else " (MISSED)") for dl in DEADLINES]
            Tb.append(f"| {arch} | {P} | {r['t_active_ms']:.3f} ({r['t_state_ms']:.3f} + {r['t_body_ms']:.3f}) | {r['E_active_J'] * 1e6:.3f} | "
                      f"{ext * 1e6:.3f} | {chz * 1e6:.3f} | {mod * 1e6:.3f} | {' | '.join(cells)} | "
                      f"{r['deadlines']['10']['CG_RET']['E_correct_query_J'] * 1e6:.3f} |")
    Tb += ["", "## Ratio H128 / C128 (E/token): deadline x policy x variant (miss = a deadline was missed)", "",
           "| P | variant | 5 ms CG/AON/PG | 10 ms CG/AON/PG | 20 ms CG/AON/PG |", "|---|---|---|---|---|"]
    for P in SEQ:
        for v in variants:
            Tb.append(f"| {P} | {v} | " + " | ".join("/".join(f2(R[P][v][dl][pol]) for pol in POLICIES) for dl in DEADLINES) + " |")
    Tb += ["", f"- **B2** (native, 10 ms CG_RET, min over P): {f2(b2)} -> **{gates['B2']['verdict']}** (target 3.0x, floor 2.0x); "
           f"robust min over memory 0.5x/1x/2x + macro: {f2(b2_robust)}",
           f"- **B2-matched** (min over P; int8_tile body {f2(b2m['matched_int8'])}, xrac_tile_i8 body {f2(b2m['matched_xrac'])}): "
           f"{f2(b2m_min)} -> **{gates['B2_matched']['verdict']}** (target 2.5x, floor 2.0x)",
           f"- **B3** (gated head-step, min over P): {b3_min:.2f}x -> **{gates['B3']['verdict']}** (target 5.0x)",
           f"- ALWAYS_ON 10 ms (min over P): gated heads {f2(ao_gated)} vs v2 ungated heads {f2(ao_ungated)}"
           f" -> gated {'rescues' if gates['ALWAYS_ON_10ms']['gated_rescues_above_2x'] else 'does NOT rescue'} ALWAYS_ON above 2.0x", ""]
    Tb += ["## Term-by-term ledger, P64, 10 ms, 1x memory (uJ/token)", "", "| term | tag | C128 | H128 |", "|---|---|---|---|"]
    rc, rh = led["C128|P64|mem1.0"], led["H128|P64|mem1.0"]
    for k in list(rh["terms"]) + [k for k in rc["terms"] if k not in rh["terms"]]:
        tc, th = rc["terms"].get(k), rh["terms"].get(k)
        tag = (th or tc)["tag"]
        Tb.append(f"| {k} | {tag} | {tc['J'] * 1e6 if tc else 0:.4f} | {th['J'] * 1e6 if th else 0:.4f} |")
    for pol in POLICIES:
        Tb.append(f"| idle to 10 ms ({pol}) | mixed | {rc['deadlines']['10'][pol]['E_idle_J'] * 1e6:.4f} | {rh['deadlines']['10'][pol]['E_idle_J'] * 1e6:.4f} |")
    open(os.path.join(OUT, "ledger_t1b_tables.md"), "w").write("\n".join(Tb) + "\n")
    print("\n".join(Tb))


if __name__ == "__main__":
    sys.exit(main())
