#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Collect T1-B evidence from the VM work dir ($W, default ~/t1b) into results/t1b_body_and_icg/ (run ON THE VM).
synth/ pnr/ sta/ (compact reports only), logs/, xprop/, power/*.rpt (no per-instance dumps), power/measured_t1b.json,
power/anchors_phase_power.json, power/saif_vcd_xchk_summary.json, rtl_gate_summary.json, gate_level_replay_summary.json,
body_vectors_meta.json. Giant intermediates (.spef/.def/.routed.v/.saif/.vcd/.odb/flat .v/.inst.rpt/.stim) stay on the
VM; their SHA-256 + size go to excluded_intermediates.json. Parsers are imported read-only from rtl_xrac/dn_v2."""
import glob
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "rtl_xrac", "dn_v2"))
from collect_m10b import sha, jline  # noqa: E402  (read-only reuse)
from v2_analysis import power_rpt  # noqa: E402  (adds coverage_pct)

W = os.path.expanduser(os.environ.get("W", "~/t1b"))
R = os.path.join(ROOT, "results", "t1b_body_and_icg")
NAMES = {"dn_cg": "dn_head_tile_cg", "gdn40_cg": "gdn_head_tile_cg", "xrac": "xrac_tile_i8", "int8": "int8_tile"}
HEAD_ARCH = {"dn_cg": ("C128_s0_P64", "C128_s0_P128", "directed_dn_edge"), "gdn40_cg": ("H128_s0_P64", "H128_s0_P128", "directed_gdn_edge")}
T_OF = {"P64": 256, "P128": 384}
ANCHORS = [("H128_s0_P64", 0), ("H128_s0_P128", 9)]
PH = ("clear", "t0", "s1", "s2", "s3", "drain")
GIANT = (".spef", ".def", ".routed.v", ".saif", ".vcd", ".odb", ".flat.v", ".inst.rpt", ".stim", ".route.guide", ".vvp")
EXCL = {}


def excl(p):
    EXCL[os.path.relpath(p, W)] = {"sha256": sha(p), "bytes": os.path.getsize(p)}


def cp(src, sub, name=None):
    if os.path.exists(src):
        assert not src.endswith(GIANT), src
        os.makedirs(os.path.join(R, sub), exist_ok=True)
        dst = os.path.join(R, sub, name or os.path.basename(src))
        if os.path.getsize(src) > 500_000:  # compact: .rpt keeps everything but the long unannotated-pin list; logs keep head+tail
            el = open(src, errors="replace").read().splitlines()
            if src.endswith(".rpt") and "Unannotated pins:" in el:
                i = el.index("Unannotated pins:")
                j = i + 1
                while j < len(el) and el[j].startswith(" "):
                    j += 1
                el = el[:i + 51] + [f" ... [{j - i - 51} more unannotated pins omitted; full report hashed on the VM]"] + el[j:]
                excl(src)
            if sum(len(x) + 1 for x in el) > 500_000:
                el = el[:60] + ["...", f"[{len(el)} lines total; full file hashed in excluded_intermediates.json]", "..."] + el[-200:]
                excl(src)
            open(dst, "w").write("\n".join(el) + "\n")
        else:
            shutil.copy(src, dst)
        return True
    return False


def compact_log(src, dst, keep_tail=4000):
    if os.path.exists(src):
        keep = [ln for ln in open(src, errors="replace").read().splitlines()
                if not re.match(r"\s*(Completing|\[NesterovSolve\]|elapsed time|\[INFO GRT-0096\])", ln)]
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        open(dst, "w").write("\n".join(keep[-keep_tail:]) + "\n")


def synth():
    out = {}
    for d in NAMES:
        for k in ("coarse", "generic", "mapped"):
            cp(f"{W}/synth/{d}_{k}_stat.txt", "synth")
        cp(f"{W}/synth/{d}.ys", "synth")
        p = f"{W}/synth/{d}_coarse_stat.txt"
        if not os.path.exists(p):
            continue
        ct = open(p).read()
        ar = re.findall(r"^\s*(\d+)\s+\$(mul|macc|div|mod|divfloor|modfloor|pow)(?:_(\d+))?\s*$", ct, re.M)
        mt = open(f"{W}/synth/{d}_mapped_stat.txt").read()
        cells = re.search(r"^\s*(\d+)\s+[0-9.E+]+\s+cells\s*$", mt, re.M)
        area = re.search(r"Chip area for module .*?: ([0-9.]+)", mt)
        icg = sum(int(n) for n, _ in re.findall(r"^\s*(\d+)\s+[0-9.E+]+\s+(sky130_fd_sc_hd__dlclkp_\d)\s*$", mt, re.M))
        out[d] = {"top": NAMES[d], "coarse_arith": [{"count": int(n), "op": "$" + op, "width": int(w) if w else None} for n, op, w in ar],
                  "coarse_mul_macc_div_mod_cells": sum(int(n) for n, _, _ in ar),
                  "mapped_cells": int(cells.group(1)) if cells else None, "chip_area_um2": float(area.group(1)) if area else None,
                  "mapped_dlclkp_icg_cells": icg, "unmapped_mem_cells": len(re.findall(r"\$mem", mt))}
    json.dump(out, open(f"{R}/synth/synth_summary.json", "w"), indent=1)
    return out


def pnr():
    out = {}
    for d in NAMES:
        lp = f"{W}/logs/pnr_{d}.log"
        if not os.path.exists(lp):
            continue
        txt = open(lp, errors="replace").read()
        fp = f"{W}/logs/pnr_{d}_post.log"
        if os.path.exists(fp):
            txt += "\n=== POST-ROUTE (post_route.tcl resume) ===\n" + open(fp, errors="replace").read()
            compact_log(fp, f"{R}/logs/pnr_{d}_post.log")
        viol = [int(x) for x in re.findall(r"Number of violations = (\d+)", txt)]
        da = re.search(r"Design area ([0-9.]+) um\^2 ([0-9.]+)% utilization", txt.split("POST-ROUTE")[-1])
        env = open(f"{W}/logs/pnr_env_{d}.txt").read().split() if os.path.exists(f"{W}/logs/pnr_env_{d}.txt") else []
        out[d] = {"die_area_um2": float((re.search(r"DIE_AREA_UM2 ([0-9.eE+-]+)", txt) or [0, "nan"])[1]),
                  "core_area_um2": float((re.search(r"CORE_AREA_UM2 ([0-9.eE+-]+)", txt) or [0, "nan"])[1]),
                  "design_area_um2": float(da.group(1)) if da else None, "utilization_pct": float(da.group(2)) if da else None,
                  "droute_violations_final": viol[-1] if viol else None, "droute_iterations": len(viol),
                  "wirelength_um": float((re.findall(r"Total wire length = ([0-9.]+) um", txt) or ["nan"])[-1]),
                  "vias": int((re.findall(r"Total number of vias = (\d+)", txt) or ["0"])[-1]),
                  "route_done": "ROUTE_DONE" in txt, "pnr_env": env,
                  "placement_seed": "OpenROAD default (global_placement / detailed_placement are deterministic; no seed option set)",
                  "failed_pin_attempts": sorted(os.path.basename(p) for p in glob.glob(f"{W}/logs/pnr_{d}_pmd*_failed.log"))}
        compact_log(lp, f"{R}/logs/pnr_{d}.log")
        for p in glob.glob(f"{W}/logs/pnr_{d}_pmd*_failed.log"):
            compact_log(p, f"{R}/logs/{os.path.basename(p)}", 400)
        for ext in ("spef", "routed.def", "routed.v", "route.guide", "droute.odb", "odb"):
            p = f"{W}/pnr/{d}.{ext}"
            if os.path.exists(p):
                excl(p)
        drc = f"{W}/pnr/{d}.drc.rpt"
        if os.path.exists(drc) and os.path.getsize(drc) < 2_000_000:
            cp(drc, "pnr")
        nv = f"{W}/pnr/{d}.routed.v"
        if os.path.exists(nv):
            t = open(nv, errors="replace").read()
            # instance lines: "<cell> <inst> (" with the first pin connection usually on the same line; <inst> may be an
            # escaped identifier ("\g_beat[0].icg_acc "). Declarations (module/wire/input/...) are excluded.
            inst = [c for c in re.findall(r"^\s*(\\?\$?[A-Za-z_][\w$]*)\s+(?:\\\S+|[A-Za-z_][\w$\[\]]*)\s*\(", t, re.M)
                    if c not in ("module", "input", "output", "inout", "wire", "reg", "assign", "supply0", "supply1")]
            out[d]["routed_instances"] = len(inst)
            out[d]["routed_non_sky130_instances"] = sum(not c.startswith("sky130_fd_sc_hd__") for c in inst)
            out[d]["routed_dlclkp_icg_cells"] = sum(c.startswith("sky130_fd_sc_hd__dlclkp") for c in inst)
            out[d]["routed_clkbuf_cells"] = sum(c.startswith("sky130_fd_sc_hd__clkbuf") for c in inst)
            out[d]["routed_generic_mul_div_cells"] = sum(c.lstrip("\\").startswith("$") for c in inst)
            assert inst and inst.count("module") == 0, f"routed-netlist audit parsed no instances for {d}"
    json.dump(out, open(f"{R}/pnr/pnr_summary.json", "w"), indent=1)
    return out


def sta():
    out = {}
    for d in NAMES:
        p = f"{W}/sta/{d}_timing.rpt"
        if not os.path.exists(p):
            continue
        cp(p, "sta")
        txt = open(p).read()
        out[d] = {"by_MHz": {m[0]: {"period_ns": float(m[1]), "setup_wns_ns": float(m[2]), "hold_wns_ns": float(m[3])}
                             for m in re.findall(r"TIMING f=(\d+) MHz period=([0-9.]+) ns setup_wns=([0-9.eE+-]+) hold_wns=([0-9.eE+-]+)", txt)}}
        m = re.search(r"FMAX period=([0-9.]+) ns f_max=([0-9.]+) MHz setup_wns=([0-9.eE+-]+) hold_wns=([0-9.eE+-]+)", txt)
        if m:
            out[d].update(fmax_MHz=float(m.group(2)), fmax_period_ns=float(m.group(1)), hold_wns_at_fmax_ns=float(m.group(4)))
        m = re.search(r"ICG_COUNT (\d+)", txt)
        out[d]["icg_count_sta"] = int(m.group(1)) if m else 0
        m = re.search(r"ICG_GATING_CHECK f=25 MHz setup_wns=([0-9.eE+-]+) hold_wns=([0-9.eE+-]+)", txt)
        if m:
            out[d]["icg_gating_check_25MHz"] = {"setup_wns_ns": float(m.group(1)), "hold_wns_ns": float(m.group(2))}
        m = re.search(r"Annotated (\d+) .*?nets|annotated\s+(\d+)", txt)
        out[d]["spef_annotation_lines"] = [ln for ln in txt.splitlines() if "nnotat" in ln][:6]
    json.dump(out, open(f"{R}/sta/sta_summary.json", "w"), indent=1)
    return out


def nbad(j):
    return sum(v for k, v in j.items() if (k.endswith("mismatch") or k.endswith("violations") or k.endswith("mismatches"))
               and isinstance(v, int))


def replays():
    rtl, gl = {}, {}
    for d, archs in HEAD_ARCH.items():
        for a in archs:
            for sub, dst in (("rtl", rtl), ("gl", gl)):
                p = f"{W}/{sub}/{d}_{a}.out"
                if os.path.exists(p) and (j := jline(p)):
                    j["width_audit_M10B_OVF_lines"] = sum("M10B_OVF" in ln for ln in open(p, errors="replace"))
                    dst[f"{d}|{a}"] = j
        for tag in ("directed_dn_edge", "idle") if d == "dn_cg" else ("idle",):
            p = f"{W}/gl/{d}_{tag}.out"
            if tag == "idle" and os.path.exists(p) and (j := jline(p)):
                gl[f"{d}|idle"] = j
    for d in ("xrac", "int8"):
        for sub, dst in (("rtl", rtl), ("gl/shards", gl)):
            for p in sorted(glob.glob(f"{W}/{sub}/{d}_*.json")):
                b = os.path.basename(p)[:-5]
                if b.endswith(("_idle",)):
                    continue
                dst[f"{d}|{b[len(d) + 1:]}"] = json.load(open(p))
        p = f"{W}/gl/{d}_idle.json"
        if os.path.exists(p):
            gl[f"{d}|idle"] = json.load(open(p))
    for name, dct in (("rtl_gate_summary", rtl), ("gate_level_replay_summary", gl)):
        dct["total_mismatches"] = sum(nbad(r) for r in dct.values() if isinstance(r, dict))
        dct["total_M10B_OVF_lines"] = sum(r.get("width_audit_M10B_OVF_lines", 0) for r in dct.values() if isinstance(r, dict))
        dct["runs"] = len([k for k in dct if "|" in k])
        json.dump(dct, open(f"{R}/{name}.json", "w"), indent=1)
    # every shard record / merge transcript / RTL record
    for pat, sub in ((f"{W}/gl/shards/*.out", "logs/gl/shards"), (f"{W}/gl/shards/*.json", "logs/gl/shards"),
                     (f"{W}/gl/*.out", "logs/gl"), (f"{W}/gl/*.json", "logs/gl"), (f"{W}/gl/*_merge.log", "logs/gl"),
                     (f"{W}/gl/anchors/*.out", "logs/gl/anchors"), (f"{W}/gl/xchk/*.out", "logs/gl/xchk"),
                     (f"{W}/gl/xchk/*.json", "logs/gl/xchk"), (f"{W}/rtl/*.out", "logs/rtl"), (f"{W}/rtl/*.json", "logs/rtl")):
        for p in glob.glob(pat):
            cp(p, sub)
    return rtl, gl


def power():
    for p in glob.glob(f"{W}/power/*.rpt"):
        if p.endswith(".inst.rpt"):
            excl(p)
        else:
            cp(p, "power")
    meas = {"f_hz": 25e6, "milestone": "t1b_body_and_icg", "designs": {}}
    for d, archs in HEAD_ARCH.items():
        rec = {"name": NAMES[d], "windows": {}}
        for P in ("P64", "P128"):
            a = archs[0 if P == "P64" else 1]
            g, r, pr = f"{W}/gl/{d}_{a}.out", f"{W}/rtl/{d}_{a}.out", f"{W}/power/{d}_{P}.rpt"
            if not (os.path.exists(g) and os.path.exists(r) and os.path.exists(pr)):
                continue
            j, jr, pw = jline(g), jline(r), power_rpt(pr)
            sampled = (j.get("tmax") or -1) > 0
            rec["windows"][P] = {"head_steps": jr["head_steps"], "tokens": 4 * T_OF[P], "cycles": jr["total_cycles"],
                                 "sim_time_s": jr["total_cycles"] * 40e-9, "R_beats": jr["R_beats"], "W_beats": jr["W_beats"],
                                 "init_clear_W_beats": jr.get("init_clear_W_beats", 0), "drain_W_beats": jr.get("drain_W_beats", 0),
                                 "power_W": pw, "activity_window": {"sampled": sampled,
                                 "tmax_steps": j["head_steps"] // j["head_traces"] if sampled else None,
                                 "gl_head_steps": j["head_steps"], "gl_cycles": j["total_cycles"],
                                 "gl_vs_rtl_cycle_fraction": j["total_cycles"] / jr["total_cycles"]}}
            rec["leak_W"] = pw.get("leakage")
        if os.path.exists(f"{W}/power/{d}_idle.rpt"):
            pw = power_rpt(f"{W}/power/{d}_idle.rpt")
            rec["idle_W"], rec["idle_power_W"] = pw["internal"] + pw["switching"], pw
        meas["designs"][d] = rec
    meta = json.load(open(f"{W}/bodyvec/body_vectors_meta.json")) if os.path.exists(f"{W}/bodyvec/body_vectors_meta.json") else {}
    for d in ("xrac", "int8"):
        rec = {"name": NAMES[d], "windows": {}}
        for P in ("P64", "P128", "all"):
            pr = f"{W}/power/{d}_{P}.rpt"
            sh = [k for k in meta.get("shards", {}) if k.startswith(d + "/") and (P == "all" or f"_{P}_" in k)]
            if not (os.path.exists(pr) and sh):
                continue
            js = [json.load(open(f"{W}/gl/shards/{d}_{k.split('/')[1]}.json")) for k in sh]
            pw = power_rpt(pr)
            t_s = sum(x["sim_time_ps"] for x in js) * 1e-12          # merged SAIF window = sum of shard windows
            cyc = sum(x["total_cycles"] for x in js)
            um = sum(meta["shards"][k]["useful_macs"] for k in sh)
            sl = sum(meta["shards"][k]["mac_slots"] for k in sh)
            e_tot, e_dyn = pw["total"] * t_s, (pw["internal"] + pw["switching"]) * t_s
            rec["windows"][P] = {"shards": sorted(sh), "tokens": len(sh), "cycles": cyc, "stream_cycles": sum(x["stream_cycles"] for x in js),
                                 "sim_time_s": t_s, "useful_macs": um, "mac_slots": sl, "power_W": pw,
                                 "E_total_J": e_tot, "E_dyn_J": e_dyn, "E_per_token_J": e_tot / len(sh),
                                 "E_dyn_per_token_J": e_dyn / len(sh), "cycles_per_token": cyc / len(sh),
                                 "pJ_per_useful_MAC": e_tot / um * 1e12, "pJ_per_MAC_slot": e_tot / sl * 1e12,
                                 "pJ_dyn_per_MAC_slot": e_dyn / sl * 1e12,
                                 "outputs_checked": sum(x["outputs_checked"] for x in js),
                                 "output_mismatches": sum(x["output_mismatches"] for x in js)}
            rec["leak_W"] = pw["leakage"]
        if os.path.exists(f"{W}/power/{d}_idle.rpt"):
            pw = power_rpt(f"{W}/power/{d}_idle.rpt")
            rec["idle_W"], rec["idle_power_W"] = pw["internal"] + pw["switching"], pw
        meas["designs"][d] = rec
    meas["body_model_macs_per_token"] = meta.get("model_macs_per_token")
    json.dump(meas, open(f"{R}/power/measured_t1b.json", "w"), indent=1)
    if meta:
        json.dump(meta, open(f"{R}/body_vectors_meta.json", "w"), indent=1)
    for p in glob.glob(f"{W}/bodyvec/*/*.stim") + glob.glob(f"{W}/bodyvec/*/*.gold"):
        excl(p)
    return meas


def rtl_phase_cycles(d, arch):
    import numpy as np
    j = jline(f"{W}/rtl/{d}_{arch}.out")
    cyc = np.fromfile(f"{W}/rtl/{d}_{arch}_cycles.bin", dtype=np.int32).reshape(-1, T_OF["P64" if arch.endswith("P64") else "P128"])
    c_t0, c_st = int(cyc[:, 0].sum()), int(cyc[:, 1:].sum())
    assert c_t0 + c_st == j["step_cycles"], "per-step cycles do not add up"
    other = j["total_cycles"] - j["clear_cycles"] - j["step_cycles"] - j["drain_cycles"]
    return {"clear": j["clear_cycles"] + other, "t0": c_t0, "steady": c_st, "drain": j["drain_cycles"],
            "total": j["total_cycles"], "reset_and_trailing_cycles_in_clear": other}


def anchors():
    d, recs, res = "gdn40_cg", [], {"by_archive": {}}
    for arch, j in ANCHORS:
        base = f"{W}/gl/anchors/{d}_{arch}_j{j}"
        o = jline(base + ".out") if os.path.exists(base + ".out") and os.path.getsize(base + ".out") else None
        # partial anchor (time budget): the run was stopped after the s1 window closed, so there is no result record;
        # phase cycles come from the SAIF DURATION headers (absolute end time, 40 ns clock)
        dur = {}
        for p in PH:
            f = f"{base}_{p}.saif"
            if os.path.exists(f) and os.path.getsize(f):
                dur[p] = int(re.search(r"\(DURATION (\d+)\)", open(f).read(4096)).group(1))
        ph, prev = {}, 0
        for p in PH:
            r = f"{W}/power/anchor_{d}_{arch}_j{j}_{p}.rpt"
            if os.path.exists(r):
                pw = power_rpt(r)
                cyc = o["phase_cycles"][p][0] if o else (dur[p] - prev) // 40000
                ph[p] = {"cycles": cyc, "W_total": pw["total"], "W_dyn": pw["internal"] + pw["switching"],
                         "W_leak": pw["leakage"], "groups": pw["groups"], "coverage_pct": pw["coverage_pct"]}
            prev = dur.get(p, prev)
        st = [ph[p] for p in ("s1", "s2", "s3") if p in ph]
        cs = sum(x["cycles"] for x in st)
        recs.append({"archive": arch, "j": j, "phases": ph, "mismatches": nbad(o) if o else None,
                     "steady": {"cycles": cs, "W_total": sum(x["W_total"] * x["cycles"] for x in st) / cs if cs else None},
                     "M10B_OVF_lines": sum("M10B_OVF" in ln for ln in open(base + ".out", errors="replace")),
                     "head_steps": o["head_steps"] if o else None, "total_cycles": o["total_cycles"] if o else None,
                     "complete_trace": bool(o) and o["head_steps"] in (256, 384),
                     "simulated_phases": sorted(ph, key=PH.index)})
        if all(p in ph for p in ("clear", "t0", "s1")):
            C = rtl_phase_cycles(d, arch)
            full = len(ph) == len(PH)
            Wp = {"clear": ph["clear"]["W_total"], "t0": ph["t0"]["W_total"], "steady": recs[-1]["steady"]["W_total"],
                  "drain": ph["drain"]["W_total"] if full else recs[-1]["steady"]["W_total"]}
            res["by_archive"][arch] = {"anchors_used": [j], "phase_W_mean": Wp, "rtl_phase_cycles": C,
                                       "P_unbiased_W": sum(Wp[k] * C[k] for k in Wp) / C["total"],
                                       "anchor_kind": "full-trace" if full else
                                       "partial-trace (clear+t0+s1 simulated; steady = s1, the first third of the "
                                       "trace's steady state; drain not simulated, charged at steady W)"}
    res["anchors"] = recs
    json.dump({d: res}, open(f"{R}/power/anchors_phase_power.json", "w"), indent=1)
    for p in glob.glob(f"{W}/gl/anchors/*.saif"):
        excl(p)
    return res


def xchk():
    out = {}
    for d in NAMES:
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
            for r in rows.values():
                r["delta_vs_hier_vcd_pct"] = {k: (100.0 * (r[k] / ref[k] - 1.0) if ref.get(k) else None) for k in ("total", "internal", "switching")}
        h = rows.get("hier_saif_native", {}).get("delta_vs_hier_vcd_pct", {}).get("total")
        out[d] = {"window": {"dn_cg": "C128_s0_P64 cycles [0,1000)", "gdn40_cg": "H128_s0_P64 trace 0 cycles [10000,11000)",
                             "xrac": "first body shard, cycles [0,2000)", "int8": "first body shard, cycles [0,2000)"}[d],
                  "init": "+verilator+rand+reset+0 in every model", "rows": rows,
                  "hier_saif_vs_hier_vcd_total_pct": h, "gate_le_1pct": (abs(h) <= 1.0) if h is not None else None}
    json.dump(out, open(f"{R}/power/saif_vcd_xchk_summary.json", "w"), indent=1)
    for p in glob.glob(f"{W}/gl/xchk/*.saif") + glob.glob(f"{W}/gl/xchk/*.vcd"):
        excl(p)
    return out


def misc():
    for p in glob.glob(f"{W}/xprop/*.json") + glob.glob(f"{W}/xprop/*.log"):
        cp(p, "xprop")
    for p in glob.glob(f"{W}/xprop/*.hex") + glob.glob(f"{W}/xprop/*.vvp"):
        excl(p)
    for p in (glob.glob(f"{W}/logs/phase.log") + glob.glob(f"{W}/logs/pnr_env_*.txt") + glob.glob(f"{W}/logs/build_rtl_*.log") +
              glob.glob(f"{W}/logs/gl_*.log") + glob.glob(f"{W}/logs/glbuild_*.log") + glob.glob(f"{W}/logs/flatten_*.log") +
              glob.glob(f"{W}/logs/rtlgate*.out") + glob.glob(f"{W}/logs/synth*.out") + glob.glob(f"{W}/logs/body_*.log") +
              glob.glob(f"{W}/logs/bodyvec.log") + glob.glob(f"{W}/logs/mq/*.log") + glob.glob(f"{W}/logs/npz2bin.log") +
              glob.glob(f"{W}/logs/golden_ref.log")):
        cp(p, "logs/mq" if "/mq/" in p else "logs")
    for p in glob.glob(f"{W}/synth/*.yosys.log"):  # multi-MB: keep head + tail only
        el = open(p, errors="replace").read().splitlines()
        os.makedirs(f"{R}/synth", exist_ok=True)
        open(f"{R}/synth/{os.path.basename(p)}", "w").write("\n".join(el[:40] + ["...", f"[{len(el)} lines total]", "..."] + el[-80:]) + "\n")
    for p in glob.glob(f"{W}/synth/*_netlist.v") + glob.glob(f"{W}/gl/*.flat.v") + glob.glob(f"{W}/gl/*.saif") + glob.glob(f"{W}/gl/*.vcd") + \
            glob.glob(f"{W}/gl/shards/*.saif"):
        excl(p)


def scrub():
    pat = re.compile(r"/(home|Users)/[A-Za-z0-9._-]+/")
    for dp, _, fs in os.walk(R):
        for f in fs:
            q = os.path.join(dp, f)
            try:
                t = open(q, encoding="utf-8").read()
            except (UnicodeDecodeError, OSError):
                continue
            if pat.search(t):
                open(q, "w", encoding="utf-8").write(pat.sub("~/", t))


def main():
    for sub in ("synth", "pnr", "sta", "power", "logs", "xprop"):
        os.makedirs(os.path.join(R, sub), exist_ok=True)
    s = synth(); p = pnr(); t = sta(); rtl, gl = replays(); m = power(); a = anchors(); x = xchk(); misc()
    json.dump(EXCL, open(f"{R}/excluded_intermediates.json", "w"), indent=1, sort_keys=True)
    scrub()
    print(json.dumps({"synth": {d: (v["mapped_cells"], v["coarse_mul_macc_div_mod_cells"], v["mapped_dlclkp_icg_cells"]) for d, v in s.items()},
                      "pnr": {d: (v["droute_violations_final"], v.get("routed_non_sky130_instances"), v.get("routed_dlclkp_icg_cells")) for d, v in p.items()},
                      "sta25": {d: (v["by_MHz"].get("25"), v.get("icg_gating_check_25MHz")) for d, v in t.items()},
                      "rtl": (rtl["runs"], rtl["total_mismatches"], rtl["total_M10B_OVF_lines"]),
                      "gl": (gl["runs"], gl["total_mismatches"], gl["total_M10B_OVF_lines"]),
                      "power_windows": {d: list(v["windows"]) for d, v in m["designs"].items()},
                      "anchors": list(a["by_archive"]), "xchk": {d: v["hier_saif_vs_hier_vcd_total_pct"] for d, v in x.items()},
                      "excluded": len(EXCL)}, indent=1, default=str))


if __name__ == "__main__":
    sys.exit(main())
