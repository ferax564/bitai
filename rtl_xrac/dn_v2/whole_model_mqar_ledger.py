#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""M10b-route head-step and whole-model batch-1 MQAR energy ledger (C128 vs H128, d=256, L=4, H=2, d_k=128).

Inputs (repo-relative): results/m10b_route/power/measured.json (written by collect_m10b.py on the VM: post-route
SPEF+SAIF tile power per full window, idle/clock power, routed leakage, cycles, beats; characterized latch-array
slice energies) and rtl_xrac/rpt_i8/system_i8.json (M5A sky130hd measured per-MAC energies of xrac_tile_i8 and
int8_tile, used ONLY for the modeled surrounding layers). Every term carries a tag:
  extracted     post-route Sky130HD tile, OpenRCX SPEF + full-window SAIF, OpenSTA report_power
  characterized latch_bank_slice routed in the same flow, gate-level SAIF on real recorded SRAM streams
  modeled       op counts x calibrated per-op energies (M5A), or counts x characterized per-bit energies
Pre-declared idle-leakage policy (frozen before reading power results, see the M10b-route spec):
  CG_RET (primary)  idle: clocks gated, logic leakage + ALL resident SRAM retention leakage for the idle time
  ALWAYS_ON         idle: clock tree + ungated register clocking running + logic leakage + SRAM leakage
  PG_RET            idle: logic power-gated (0 leakage), SRAM retention leakage only
Deadlines 5 / 10 (primary) / 20 ms per token. Macro energy charged once (state memory = latch slices only).
Outputs: results/m10b_route/power/{head_step_ledger,whole_model_ledger}.json and ledger tables markdown."""
import json
import math
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT = os.path.join(ROOT, "results", "m10b_route", "power")
if "--out" in sys.argv:  # M10b-route-v2: e.g. --out results/m10b_route_v2 (reads/writes <out>/power)
    _o = sys.argv[sys.argv.index("--out") + 1]
    OUT = os.path.join(_o if os.path.isabs(_o) else os.path.join(ROOT, _o), "power")
M = json.load(open(os.path.join(OUT, "measured.json")))


def _opt(name):
    p = os.path.join(OUT, name)
    return json.load(open(p)) if os.path.exists(p) else None


# M10b-route-v2 inputs (absent for v1): phase-weighted steady-state GDN anchors, clock-gating bound, upstream slice ICG
ANC, CGB, UPI = _opt("anchors_phase_power.json"), _opt("clock_gating_bound.json"), _opt("upstream_slice_icg.json")
ARCH_OF = {"P64": "H128_s0_P64", "P128": "H128_s0_P128"}


def tile_power(design, P, mode="primary"):
    """(total W, dynamic W, leakage W, provenance tag) of a state tile for window P.
    primary: DN = full-window SAIF; GDN = phase-weighted unbiased anchors (v2) when available, else the 32x8 prefix.
    prefix : the 32 x 8-step gate-level SAIF (v1 method) for GDN. cg_both / cg_gdn: x ideal clock-gating factor."""
    w = M["designs"][design]["windows"][P]
    p = w["power_W"]
    leak = p["leakage"]
    tot, tag = p["total"], ("full-window SPEF+SAIF" if not w.get("activity_window", {}).get("sampled") else
                            f"32x{w['activity_window'].get('tmax_steps')}-step prefix SPEF+SAIF x full RTL cycles")
    if design != "dn" and mode != "prefix" and ANC and design in ANC:
        a = ANC[design]
        arch = ARCH_OF[P]
        if arch in a.get("by_archive", {}):
            tot, tag = a["by_archive"][arch]["P_unbiased_W"], f"phase-weighted anchors {a['by_archive'][arch]['anchors_used']} x full RTL phase cycles"
        elif arch in a.get("pooled_by_archive", {}):
            tot, tag = a["pooled_by_archive"][arch]["P_unbiased_pooled_W"], "pooled phase-weighted anchor watts x this archive's full RTL phase cycles"
    dyn = tot - leak
    if mode in ("cg_both", "cg_gdn") and CGB:
        if design == "dn" and mode == "cg_both":
            f = CGB["designs"]["dn"][P]["gated_over_ungated"]
            dyn, tag = dyn * f, tag + f" x DN ideal-CG factor {f:.3f}"
        elif design != "dn":
            g = CGB["designs"].get(design, {})
            rec = g.get(f"phase_weighted_{ARCH_OF[P]}") or g.get(f"{P}_prefix")
            if rec:
                f = rec["gated_over_ungated"]
                dyn, tag = dyn * f, tag + f" x GDN ideal-CG factor {f:.3f}"
    return dyn + leak, dyn, leak, tag


def e_upstream_cycle():
    return UPI["primary_per_active_engine_cycle_J"] if UPI else 0.0
M5A = json.load(open(os.path.join(ROOT, "rtl_xrac", "rpt_i8", "system_i8.json")))

D, L, H, DK, VOCAB, HID = 256, 4, 2, 128, 257, 512
SEQ = {"P64": (64, 256), "P128": (128, 384)}            # (queries P, tokens T) per MQAR sequence
RECALL = {"C128": {"P64": 0.9997, "P128": 0.9541}, "H128": {"P64": 0.9997, "P128": 0.9509}}  # deployed, 3-seed means
DEADLINES_MS = (5.0, 10.0, 20.0)
POLICIES = ("CG_RET", "ALWAYS_ON", "PG_RET")
BODY_LANES = 64                                          # 4 x L16 M5A tiles, same for both arms (modeled)
STATE_DESIGN = {"C128": "dn", "H128": "gdn40", "H128_m8": "gdn8"}
FAMILY = {"C128": "C128", "H128": "H128", "H128_m8": "H128"}


def tagged(v, tag, note=""):
    return {"J": v, "tag": tag, "note": note}


# ------------------------------------------------------------------ calibrated body per-op energies (modeled)
def m5a_tile(t):
    m = M5A["measured"][t]
    mods = M5A["models"]["1.3M (trained d=192)"]
    e_u = M5A["E_logic_pJ_per_MAC_slot"][t] * 1e-12
    e_g = M5A["E_logic_cg_pJ_per_MAC_slot"][t] * 1e-12
    clk_overhead_per_cycle = (e_u - e_g) * mods["macs_tok"] / m["cycles_per_token"]   # ungated clocking, per tile-cycle
    return {"E_mac_J": e_u, "E_mac_cg_J": e_g, "P_leak_W": m.get("P_leak_W", 0.0), "clk_idle_J_per_cycle": clk_overhead_per_cycle,
            "macs_per_cycle": mods["macs_tok"] / m["cycles_per_token"]}


BODY_TILE = {"C128": m5a_tile("xrac_tile_i8"), "H128": m5a_tile("int8_tile")}
N_BODY_TILES = BODY_LANES // 16


def body_ops(fam):
    """Per-token op inventory (MAC-equivalents) of everything outside the state recurrence."""
    mat = L * (3 * D * D + 2 * 2 * D + D * D + D * D + 2 * D * HID) + VOCAB * D    # q,k,v | a,b | g | o | w1,w2 | head
    ops = {"qkv_ab_g_o_ffn_head_matmul": mat,
           "conv4": L * 3 * D * 4,
           "norms_n1_n2_nf": (2 * L + 1) * 2 * D,
           "output_gating": L * 2 * D,
           "ffn_relu": L * HID,
           "argmax_257": VOCAB}
    if fam == "C128":
        ops["topk_q_k_K8"] = L * H * 2 * DK * 3                 # top-8 of 128 per head for q and k (compare tree)
    else:
        ops["l2norm_q_k"] = L * H * 2 * (2 * DK + 32)           # squares + scale + rsqrt (32 MAC-eq)
        ops["mixer_rmsnorm"] = L * 2 * D
        ops["gate_nonlin_exp_softplus"] = L * H * 2 * 32
    return ops


def weight_bits(fam, bpp_c=2.0, bpp_h=8.0):
    mat = L * (3 * D * D + 2 * 2 * D + D * D + D * D + 2 * D * HID) + VOCAB * D
    small = L * (3 * D * 4 + 2 * D + 2 * 2) + D             # conv taps, norm gains, gate biases, nf
    bpp = bpp_c if fam == "C128" else bpp_h
    return {"stored": (mat + VOCAB * D) * bpp + small * 16,  # matrices + embedding table (+16-bit small params)
            "fetched": mat * bpp + D * 8 + small * 16}       # every matrix weight once + one embedding row (int8)


def act_buffer_bits(fam):
    per_layer = (D + D + 3 * D + 3 * 3 * D + D + D + D + HID + D) + (2 * D if fam == "H128" else 0)  # R+W element traffic
    bits = 8 if fam == "C128" else 16
    return 2 * L * per_layer * bits                          # one write + one read of each element


def ledger(arch, P, mem_scale=1.0, macro=False, matched_body=None, logic_cg=False, f_hz=None, bpp_c=2.0, pmode="primary"):
    fam = FAMILY[arch]
    des = M["designs"][STATE_DESIGN[arch]]
    w = des["windows"][P]
    sl = M["slice"]
    f = f_hz or M["f_hz"]
    nq, T = SEQ[P]
    tokens = w["tokens"]
    kind = "dn" if STATE_DESIGN[arch] == "dn" else "gdn"
    # ---- state engine (extracted): full-window dynamic energy per token at the measured 25 MHz activity
    _, p_dyn, _, saif_tag = tile_power(STATE_DESIGN[arch], P, pmode)
    e_dyn_window = p_dyn * w["sim_time_s"]
    cycles_tok = w["cycles"] / tokens
    t_state = cycles_tok / f
    e_state_dyn = e_dyn_window / tokens
    p_state_leak = des["leak_W"]
    # ---- state memory (characterized slice, x4 banks per beat); macro sensitivity uses the analytical Liberty view
    if macro:
        mac = M["macro_2k"]
        e_rd = e_wr = mac["E_access_J_per_32b"] * mem_scale
        p_mem_leak = mac["P_leak_W_per_2KiB"] * (256 * 1024 / 2048) * mem_scale
        bit_leak = mac["P_leak_W_per_2KiB"] / (2048 * 8) * mem_scale
        bit_rd = bit_wr = mac["E_access_J_per_32b"] / 32 * mem_scale
    else:
        e_rd = sl["E_read_J"][kind] * mem_scale
        e_wr = sl["E_write_J"][kind] * mem_scale
        p_mem_leak = sl["P_leak_W"] * (256 * 1024 * 8 / (32 * 64)) * mem_scale     # 1024 slices = 256 KiB resident
        bit_leak = sl["P_leak_W"] / (32 * 64) * mem_scale
        bit_rd = (sl["E_read_J"]["gdn"] / 32) * mem_scale                         # sequential-stream per-bit read
        bit_wr = (sl["E_write_J"]["gdn"] / 32) * mem_scale
    rbeats, wbeats = w["R_beats"] / tokens, (w["W_beats"]) / tokens               # W includes zero-init + drain
    e_mem_dyn = 4 * (rbeats * e_rd + wbeats * e_wr)
    # ---- context switching of the 8 time-multiplexed heads (modeled from characterized per-bit energies)
    ctx_bits = 175 if kind == "dn" else (128 * 16 + 128 * 34 + 17 + 7 + 7 + 1 + 7 + 1)
    e_ctx = L * H * ctx_bits * (bit_rd + bit_wr)
    p_ctx_leak = 7 * ctx_bits * bit_leak
    # ---- surrounding layers (modeled; matched_body forces both arms onto one body)
    bfam = matched_body or fam
    bt = BODY_TILE[bfam]
    ops = body_ops(fam)
    e_mac = bt["E_mac_cg_J"] if logic_cg else bt["E_mac_J"]
    body_terms = {k: tagged(v * e_mac, "modeled", f"{v} MAC-eq x {e_mac * 1e12:.2f} pJ ({bfam} M5A tile)") for k, v in ops.items()}
    body_maceq = sum(ops.values())
    wb = weight_bits(bfam if matched_body else fam, bpp_c=bpp_c)
    e_wfetch = wb["fetched"] * bit_rd
    p_wleak = wb["stored"] * bit_leak
    e_act = act_buffer_bits(bfam if matched_body else fam) * (bit_rd + bit_wr) / 2
    t_body = body_maceq / BODY_LANES / f
    p_body_leak = N_BODY_TILES * bt["P_leak_W"]
    p_body_clk = N_BODY_TILES * bt["clk_idle_J_per_cycle"] * f
    # ---- timing
    t_active = t_state + t_body
    p_logic_leak = p_state_leak + p_body_leak
    p_sram_leak = p_mem_leak + p_wleak + p_ctx_leak
    e_active_leak = (p_logic_leak + p_sram_leak) * t_active
    p_state_idle_dyn = des["idle_W"] * (f / M["f_hz"])
    e_up = cycles_tok * e_upstream_cycle()
    terms = {
        "state_engine_dynamic": tagged(e_state_dyn, "extracted", f"{des['name']} {saif_tag}, {cycles_tok:.0f} cycles/token"),
        "state_memory_RW": tagged(e_mem_dyn, "characterized" if not macro else "macro-analytical",
                                  f"{rbeats:.0f} R + {wbeats:.0f} W beats/token x 4 banks (deselected slices gated upstream; priced in state_memory_upstream_icg)"),
        "state_memory_upstream_icg": tagged(e_up, "characterized+modeled", "head ICG (8) + per-slice ICG (128 of the active head) "
                                            "CLK pins toggling every active engine cycle (upstream gating of the 1,024 slices)"),
        "context_switch_8_heads": tagged(e_ctx, "modeled", f"{ctx_bits} bits/head-step R+W"),
        **{"body_" + k: v for k, v in body_terms.items()},
        "weight_fetch": tagged(e_wfetch, "modeled", f"{wb['fetched']:.0f} bits x characterized per-bit read"),
        "activation_buffers": tagged(e_act, "modeled", f"{act_buffer_bits(fam)} bits R+W x characterized per-bit"),
        "active_window_leakage": tagged(e_active_leak, "extracted+characterized+modeled",
                                        f"(logic {p_logic_leak * 1e6:.3f} + SRAM {p_sram_leak * 1e6:.3f} uW) x {t_active * 1e3:.4f} ms"),
    }
    e_active = sum(t["J"] for t in terms.values())
    res = {"arch": arch, "P": P, "f_MHz": f / 1e6, "mem_scale": mem_scale, "macro": macro, "matched_body": matched_body,
           "logic_cg": logic_cg, "t_active_ms": t_active * 1e3, "t_state_ms": t_state * 1e3, "t_body_ms": t_body * 1e3,
           "E_active_J": e_active, "terms": terms, "P_logic_leak_W": p_logic_leak, "P_sram_leak_W": p_sram_leak,
           "P_idle_alwayson_W": p_state_idle_dyn + p_body_clk + p_logic_leak, "deadlines": {}}
    for dl in DEADLINES_MS:
        t_idle = dl * 1e-3 - t_active
        met = t_idle >= 0
        t_idle_pos = max(t_idle, 0.0)
        # ALWAYS_ON charges ungated clock dynamic during BOTH post-active idle AND serial wait (state idle during t_body, body idle during t_state)
        e_idle_by_pol = {
            "CG_RET": t_idle_pos * (p_logic_leak + p_sram_leak),
            "ALWAYS_ON": (p_state_idle_dyn * (t_body + t_idle_pos) + p_body_clk * (t_state + t_idle_pos) +
                          (p_logic_leak + p_sram_leak) * t_idle_pos),
            "PG_RET": t_idle_pos * p_sram_leak,
        }
        res["deadlines"][str(int(dl))] = {"met": met, "t_idle_ms": t_idle * 1e3, **{
            pol: {"E_idle_J": e_id, "E_token_J": e_active + e_id,
                  "E_sequence_J": T * (e_active + e_id),
                  "E_correct_query_J": T * (e_active + e_id) / (nq * RECALL[fam][P])}
            for pol, e_id in e_idle_by_pol.items()}}
    return res


def head_step(design, P, pmode="primary"):
    des = M["designs"][design]
    w = des["windows"][P]
    sl = M["slice"]
    kind = "dn" if design == "dn" else "gdn"
    hs = w["head_steps"]
    p_tot, _, _, tag = tile_power(design, P, pmode)
    e_tile = p_tot * w["sim_time_s"]                                          # extracted (dyn + tile leakage)
    e_mem = 4 * (w["R_beats"] * sl["E_read_J"][kind] + w["W_beats"] * sl["E_write_J"][kind])
    e_leak_head = sl["P_leak_W"] * 128 * w["sim_time_s"]                      # the active head's 32 KiB (128 slices)
    e_up = w["cycles"] * e_upstream_cycle()                                   # upstream head/slice ICG clock pins
    return {"design": des["name"], "P": P, "head_steps": hs, "cycles_per_head_step": w["cycles"] / hs, "power_mode": pmode,
            "tile_power_W": p_tot, "tile_power_tag": tag,
            "E_tile_J": e_tile / hs, "E_mem_J": e_mem / hs, "E_mem_leak_J": e_leak_head / hs, "E_upstream_icg_J": e_up / hs,
            "E_head_step_J": (e_tile + e_mem + e_leak_head + e_up) / hs,
            "groups_W": w["power_W"].get("groups", {}), "tags": {"tile": "extracted", "mem": "characterized"}}


def main():
    hsl = {d: {P: head_step(d, P) for P in SEQ} for d in ("dn", "gdn40", "gdn8")}
    r3 = {P: {"gdn40/dn": hsl["gdn40"][P]["E_head_step_J"] / hsl["dn"][P]["E_head_step_J"],
              "gdn8/dn": hsl["gdn8"][P]["E_head_step_J"] / hsl["dn"][P]["E_head_step_J"]} for P in SEQ}
    # v2 R3 variants: (prefix) v1 32x8 sampling method; (cg_both) ideal bank clock gating on BOTH engines;
    # (cg_gdn) asymmetric worst case for DN: GDN-40 gated, DN ungated
    r3_var = {}
    for mode, gmode, dmode in (("prefix", "prefix", "primary"), ("cg_both", "cg_both", "cg_both"), ("cg_gdn", "cg_gdn", "primary")):
        if mode.startswith("cg") and not CGB:
            continue
        g = {P: head_step("gdn40", P, gmode) for P in SEQ}
        dn_ = {P: head_step("dn", P, dmode) for P in SEQ}
        r3_var[mode] = {P: {"gdn40/dn": g[P]["E_head_step_J"] / dn_[P]["E_head_step_J"],
                            "gdn40_nJ": g[P]["E_head_step_J"] * 1e9, "dn_nJ": dn_[P]["E_head_step_J"] * 1e9} for P in SEQ}
    led = {}
    for arch in ("C128", "H128", "H128_m8"):
        for P in SEQ:
            for ms in (0.5, 1.0, 2.0):
                led[f"{arch}|{P}|mem{ms}"] = ledger(arch, P, mem_scale=ms)
            led[f"{arch}|{P}|macro"] = ledger(arch, P, macro=True)
            led[f"{arch}|{P}|matchedC"] = ledger(arch, P, matched_body="C128")
            led[f"{arch}|{P}|matchedH"] = ledger(arch, P, matched_body="H128")
            led[f"{arch}|{P}|logicCG"] = ledger(arch, P, logic_cg=True)
            led[f"{arch}|{P}|bpp1.6"] = ledger(arch, P, bpp_c=1.6)
            led[f"{arch}|{P}|prefix"] = ledger(arch, P, pmode="prefix")
            if CGB:
                led[f"{arch}|{P}|cg_both"] = ledger(arch, P, pmode="cg_both")
                led[f"{arch}|{P}|cg_gdn"] = ledger(arch, P, pmode=("cg_gdn" if arch != "C128" else "primary"))
            for fm in M.get("f_sweep_MHz", []):
                led[f"{arch}|{P}|f{fm:g}"] = ledger(arch, P, f_hz=fm * 1e6)

    def ratio(variant, P, dl="10", pol="CG_RET", h="H128"):
        a, b = led[f"{h}|{P}|{variant}"], led[f"C128|{P}|{variant}"]
        if not (a["deadlines"][dl]["met"] and b["deadlines"][dl]["met"]):
            return None
        return a["deadlines"][dl][pol]["E_token_J"] / b["deadlines"][dl][pol]["E_token_J"]

    r4 = {P: {v: {dl: {pol: ratio(v, P, dl, pol) for pol in POLICIES} for dl in ("5", "10", "20")}
              for v in ("mem0.5", "mem1.0", "mem2.0", "macro", "matchedC", "matchedH", "logicCG", "bpp1.6", "prefix") +
              (("cg_both", "cg_gdn") if CGB else ())} for P in SEQ}
    r4_m8 = {P: {v: {dl: {pol: ratio(v, P, dl, pol, h="H128_m8") for pol in POLICIES} for dl in ("5", "10", "20")}
                 for v in ("mem0.5", "mem1.0", "mem2.0")} for P in SEQ}
    robust = [r4[P][v]["10"]["CG_RET"] for P in SEQ for v in ("mem0.5", "mem1.0", "mem2.0", "macro")]
    rmin = None if (not robust or any(x is None for x in robust)) else min(robust)
    verdict = ("HEADLINE PASS" if rmin is not None and rmin >= 2.0 else
               "BOTTLENECK PUBLISHED HONESTLY" if rmin is not None and rmin > 1.0 else "RETIRE WHOLE-MODEL ENERGY CLAIM")
    out = {"head_step": hsl, "R3_ratio": r3, "R3_variants": r3_var,
           "power_basis": {d: {P: tile_power(d, P)[3] for P in SEQ} for d in ("dn", "gdn40", "gdn8")},
           "R3_verdict": "PASS" if min(r3[P]["gdn40/dn"] for P in SEQ) >= 2.5 else "FAIL",
           "whole_model": led, "R4_ratio_H_over_C": r4, "R4_ratio_Hm8_over_C": r4_m8, "R4_min_robust_10ms_CG_RET": rmin,
           "R4_verdict": verdict}
    json.dump(out, open(os.path.join(OUT, "whole_model_ledger.json"), "w"), indent=1)
    json.dump({"head_step": hsl, "R3_ratio": r3, "R3_variants": r3_var, "R3_verdict": out["R3_verdict"]},
              open(os.path.join(OUT, "head_step_ledger.json"), "w"), indent=1)
    # ---- markdown tables
    T = ["## Head-step energy (25 MHz, post-route SPEF + SAIF; tile power basis per design below; characterized latch-array state memory + upstream ICG)", "",
         "Power basis: " + "; ".join(f"{d} {P}: {out['power_basis'][d][P]}" for d in ("dn", "gdn40", "gdn8") for P in SEQ), "",
         "| design | P | head-steps | cycles/head-step | tile (extracted) nJ | state memory R/W (characterized) nJ | active head 32 KiB leakage nJ | upstream ICG nJ | **total nJ/head-step** |",
         "|---|---|---|---|---|---|---|---|---|"]
    for d in ("dn", "gdn40", "gdn8"):
        for P in SEQ:
            h = hsl[d][P]
            T.append(f"| {h['design']} | {P} | {h['head_steps']} | {h['cycles_per_head_step']:.1f} | {h['E_tile_J'] * 1e9:.3f} | "
                     f"{h['E_mem_J'] * 1e9:.3f} | {h['E_mem_leak_J'] * 1e9:.5f} | {h['E_upstream_icg_J'] * 1e9:.4f} | **{h['E_head_step_J'] * 1e9:.3f}** |")
    T += ["", "R3 head-step ratio GDN-40 / DN: " + ", ".join(f"{P} {r3[P]['gdn40/dn']:.2f}x" for P in SEQ) +
          f" (GDN-8 / DN: " + ", ".join(f"{P} {r3[P]['gdn8/dn']:.2f}x" for P in SEQ) + f") -> **{out['R3_verdict']}** (gate >= 2.5x)", ""]
    for mode, lab in (("prefix", "v1 method (GDN 32x8 prefix SAIF)"), ("cg_both", "ideal bank clock gating on BOTH engines"),
                      ("cg_gdn", "asymmetric: GDN-40 gated, DN ungated")):
        if mode in r3_var:
            T.append(f"- R3 variant {lab}: " + ", ".join(f"{P} {r3_var[mode][P]['gdn40/dn']:.2f}x" for P in SEQ))
    T.append("")
    T += ["## Whole-model batch-1 MQAR energy per token (25 MHz, 1x memory, CG_RET primary policy)", "",
          "| arch | P | t_active ms | E_active uJ | E/token @5 ms | @10 ms | @20 ms | E/sequence @10 ms (uJ) | E/correct query @10 ms (uJ) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for arch in ("C128", "H128", "H128_m8"):
        for P in SEQ:
            r = led[f"{arch}|{P}|mem1.0"]
            cells = []
            for dl in ("5", "10", "20"):
                x = r["deadlines"][dl]
                cells.append(f"{x['CG_RET']['E_token_J'] * 1e6:.3f}" + ("" if x["met"] else " (MISSED)"))
            x = r["deadlines"]["10"]["CG_RET"]
            T.append(f"| {arch} | {P} | {r['t_active_ms']:.3f} | {r['E_active_J'] * 1e6:.3f} | {' | '.join(cells)} | "
                     f"{x['E_sequence_J'] * 1e6:.1f} | {x['E_correct_query_J'] * 1e6:.3f} |")
    T += ["", "## R4 whole-model ratio H128 / C128 (E/token), deadline x policy x sensitivity (None = a deadline was missed)", "",
          "| P | variant | 5 ms CG/AON/PG | 10 ms CG/AON/PG | 20 ms CG/AON/PG |", "|---|---|---|---|---|"]
    fmt = lambda v: "miss" if v is None else f"{v:.2f}x"
    for P in SEQ:
        for v in r4[P]:
            T.append(f"| {P} | {v} | " + " | ".join("/".join(fmt(r4[P][v][dl][pol]) for pol in POLICIES) for dl in ("5", "10", "20")) + " |")
    T += ["", f"R4 robust minimum (10 ms, CG_RET, memory 0.5x/1x/2x + macro, both P): "
          f"{'n/a' if rmin is None else f'{rmin:.2f}x'} -> **{verdict}**", ""]
    T += ["## Term-by-term ledger, P=64, 10 ms, CG_RET, 1x memory (uJ/token)", "", "| term | tag | C128 | H128 | H128 8-mul |", "|---|---|---|---|---|"]
    rc, rh, rm = (led[f"{a}|P64|mem1.0"] for a in ("C128", "H128", "H128_m8"))
    for k in rh["terms"]:
        tc = rc["terms"].get(k, {"J": 0.0, "tag": "-"})
        T.append(f"| {k} | {rh['terms'][k]['tag']} | {tc['J'] * 1e6:.4f} | {rh['terms'][k]['J'] * 1e6:.4f} | {rm['terms'][k]['J'] * 1e6:.4f} |")
    for k in rc["terms"]:
        if k not in rh["terms"]:
            T.append(f"| {k} | {rc['terms'][k]['tag']} | {rc['terms'][k]['J'] * 1e6:.4f} | 0 | 0 |")
    for pol in POLICIES:
        T.append(f"| idle to 10 ms ({pol}) | mixed | {rc['deadlines']['10'][pol]['E_idle_J'] * 1e6:.4f} | "
                 f"{rh['deadlines']['10'][pol]['E_idle_J'] * 1e6:.4f} | {rm['deadlines']['10'][pol]['E_idle_J'] * 1e6:.4f} |")
    open(os.path.join(OUT, "ledger_tables.md"), "w").write("\n".join(T) + "\n")
    print("\n".join(T))


if __name__ == "__main__":
    sys.exit(main())
