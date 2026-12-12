#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Collect M10b-route evidence from the VM work dir ($W, default ~/m10b) into results/m10b_route/ (or --out DIR, v2):
synth/ pnr/ (compact reports only), power/measured.json, power/*.rpt, verilator_rtl_summary.json,
gate_level_replay_summary.json. Giant intermediates (.spef/.def/.saif/.vcd/routed .v) stay on the VM; their SHA-256
are recorded in results/m10b_route/excluded_intermediates.json for the manifest."""
import glob
import hashlib
import json
import os
import re
import shutil
import sys

W = os.path.expanduser(os.environ.get("W", "~/m10b"))
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
R = os.path.join(ROOT, "results", "m10b_route")
if "--out" in sys.argv:  # M10b-route-v2: collect into e.g. results/m10b_route_v2 (v1 results stay untouched)
    _o = sys.argv[sys.argv.index("--out") + 1]
    R = _o if os.path.isabs(_o) else os.path.join(ROOT, _o)
V2 = os.path.basename(R.rstrip("/")) != "m10b_route"
NAMES = {"dn": "dn_head_tile_v2", "gdn40": "gdn_head_tile_v2", "gdn8": "gdn_head_tile_v2_m8", "slice": "latch_bank_slice"}
ARCH = {"dn": ("C128_s0_P64", "C128_s0_P128", "directed_dn_edge"), "gdn40": ("H128_s0_P64", "H128_s0_P128", "directed_gdn_edge"),
        "gdn8": ("H128_s0_P64", "H128_s0_P128", "directed_gdn_edge")}
T_OF = {"P64": 256, "P128": 384}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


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
    tot = g.get("Total", {})
    return {**tot, "groups": {k: v for k, v in g.items() if k != "Total"}, "annotation": ann,
            "annotated_pin_activities": int((re.search(r"Annotated (\d+) pin activities", txt) or [0, 0])[1])}


def main():
    for d in ("synth", "pnr", "power", "logs", "sta"):
        os.makedirs(os.path.join(R, d), exist_ok=True)
    excluded = {}
    meas = {"f_hz": 25e6, "f_sweep_MHz": [10.0, 20.0], "designs": {}, "slice": {}, "milestone": os.path.basename(R.rstrip("/"))}
    # ---- synth stats
    for d in NAMES:
        for k in ("coarse", "generic", "mapped"):
            p = f"{W}/synth/{d}_{k}_stat.txt"
            if os.path.exists(p):
                shutil.copy(p, f"{R}/synth/{d}_{k}_stat.txt")
        for p in glob.glob(f"{W}/synth/{d}.ys"):
            shutil.copy(p, f"{R}/synth/{d}.ys")
    # ---- pnr: compact logs + reports; giant files hashed only
    pnr = {}
    for d in NAMES:
        lp = f"{W}/logs/pnr_{d}.log"
        if not os.path.exists(lp):
            continue
        txt = open(lp, errors="replace").read()
        fp = f"{W}/logs/pnr_{d}_finish.log"  # post-droute finish re-run from the saved odb (see finish_from_odb.tcl)
        if not os.path.exists(fp):  # v2: post_route.tcl resume (report_clock_skew segfault after read_spef)
            fp = f"{W}/logs/pnr_{d}_post.log"
        if os.path.exists(fp):
            txt += "\n=== POST-ROUTE (finish_from_odb) ===\n" + open(fp, errors="replace").read()
            shutil.copy(fp, f"{R}/logs/{os.path.basename(fp)}")
        viol = [int(x) for x in re.findall(r"Number of violations = (\d+)", txt)]
        da = re.search(r"Design area ([0-9.]+) um\^2 ([0-9.]+)% utilization", txt.split("POST-ROUTE")[-1])
        pnr[d] = {"die_area_um2": float((re.search(r"DIE_AREA_UM2 ([0-9.eE+-]+)", txt) or [0, "nan"])[1]),
                  "core_area_um2": float((re.search(r"CORE_AREA_UM2 ([0-9.eE+-]+)", txt) or [0, "nan"])[1]),
                  "design_area_um2": float(da.group(1)) if da else None, "utilization_pct": float(da.group(2)) if da else None,
                  "droute_violations_final": viol[-1] if viol else None, "droute_iterations": len(viol),
                  "wirelength_um": float((re.findall(r"Total wire length = ([0-9.]+) um", txt) or ["nan"])[-1]),
                  "vias": int((re.findall(r"Total number of vias = (\d+)", txt) or ["0"])[-1]),
                  "route_done": "ROUTE_DONE" in txt}
        # keep a compact log: drop per-iteration progress noise
        keep = [ln for ln in txt.splitlines() if not re.match(r"\s*(Completing|\[NesterovSolve\]|elapsed time)", ln)]
        open(f"{R}/logs/pnr_{d}.log", "w").write("\n".join(keep[-4000:]) + "\n")
        for ext in ("spef", "routed.def", "routed.v", "route.guide", "drc.rpt"):
            p = f"{W}/pnr/{d}.{ext}"
            if os.path.exists(p):
                if ext == "drc.rpt" and os.path.getsize(p) < 2_000_000:
                    shutil.copy(p, f"{R}/pnr/{d}.drc.rpt")
                excluded[f"pnr/{d}.{ext}"] = {"sha256": sha(p), "bytes": os.path.getsize(p)}
        nv = f"{W}/pnr/{d}.routed.v"
        if os.path.exists(nv):
            cells = re.findall(r"^\s*(sky130_fd_sc_hd__\w+)\s", open(nv, errors="replace").read(), re.M)
            pnr[d]["routed_cells"] = len(cells)
            pnr[d]["cts_clkbuf_cells"] = sum(c.startswith("sky130_fd_sc_hd__clkbuf") for c in cells)
            gen = sum(1 for _ in re.finditer(r"\\\$(mul|macc|div|mod)\b|\$(mul|macc|div|mod)\b", open(nv, errors="replace").read()))
            pnr[d]["generic_mul_div_cells_in_routed_netlist"] = gen
    json.dump(pnr, open(f"{R}/pnr/pnr_summary.json", "w"), indent=1)
    # ---- STA timing
    sta = {}
    for d in NAMES:
        p = f"{W}/sta/{d}_timing.rpt"
        if os.path.exists(p):
            shutil.copy(p, f"{R}/sta/{d}_timing.rpt")
            txt = open(p).read()
            sta[d] = {"by_MHz": {m[0]: {"period_ns": float(m[1]), "setup_wns_ns": float(m[2]), "hold_wns_ns": float(m[3])}
                                 for m in re.findall(r"TIMING f=(\d+) MHz period=([0-9.]+) ns setup_wns=([0-9.eE+-]+) hold_wns=([0-9.eE+-]+)", txt)}}
            m = re.search(r"FMAX period=([0-9.]+) ns f_max=([0-9.]+) MHz setup_wns=([0-9.eE+-]+) hold_wns=([0-9.eE+-]+)", txt)
            if m:
                sta[d]["fmax_MHz"] = float(m.group(2))
                sta[d]["fmax_period_ns"] = float(m.group(1))
                sta[d]["hold_wns_at_fmax_ns"] = float(m.group(4))
    json.dump(sta, open(f"{R}/sta/sta_summary.json", "w"), indent=1)
    # ---- RTL + gate-level replay summaries
    for tag, sub in (("verilator_rtl_summary", "rtl2"), ("gate_level_replay_summary", "gl")):
        out = {}
        for d, archs in ARCH.items():
            for a in archs + ((tuple(x + "_prefix8" for x in archs[:2]) if (V2 and sub == "gl" and d == "dn") else ())):
                p = f"{W}/{sub}/{d}_{a}.out"
                if os.path.exists(p):
                    j = jline(p)
                    if j:
                        j["width_audit_M10B_OVF_lines"] = sum("M10B_OVF" in ln for ln in open(p, errors="replace"))
                        out[f"{d}|{a}"] = j
        out["total_mismatches"] = sum(v for r in out.values() if isinstance(r, dict) for k, v in r.items()
                                      if k.endswith("mismatch") or k.endswith("violations"))
        json.dump(out, open(f"{R}/{tag}.json", "w"), indent=1)
    if V2:  # every individual shard record, every merge transcript, every RTL / gate-level record
        os.makedirs(f"{R}/logs/gl/shards", exist_ok=True)
        os.makedirs(f"{R}/logs/rtl", exist_ok=True)
        os.makedirs(f"{R}/logs/gl/anchors", exist_ok=True)
        for p in glob.glob(f"{W}/gl/shards/*.out"):
            shutil.copy(p, f"{R}/logs/gl/shards/{os.path.basename(p)}")
        for p in glob.glob(f"{W}/gl/*.out"):
            shutil.copy(p, f"{R}/logs/gl/{os.path.basename(p)}")
        for p in glob.glob(f"{W}/gl/anchors/*.out"):
            shutil.copy(p, f"{R}/logs/gl/anchors/{os.path.basename(p)}")
        for p in glob.glob(f"{W}/rtl2/*.out"):
            shutil.copy(p, f"{R}/logs/rtl/{os.path.basename(p)}")
        # superseded gdn8 route attempts (v2a, v2e: 0 DRC, setup < 0 at 25 MHz) - compact logs + timing reports kept
        for tag in ("v2a", "v2e"):
            lp = f"{W}/logs/pnr_gdn8_{tag}.log"
            if os.path.exists(lp):
                keep = [ln for ln in open(lp, errors="replace").read().splitlines()
                        if not re.match(r"\s*(Completing|\[NesterovSolve\]|elapsed time)", ln)]
                open(f"{R}/logs/pnr_gdn8_{tag}.log", "w").write("\n".join(keep[-4000:]) + "\n")
            if os.path.exists(f"{W}/sta/gdn8_timing_{tag}.rpt"):
                shutil.copy(f"{W}/sta/gdn8_timing_{tag}.rpt", f"{R}/sta/gdn8_timing_{tag}.rpt")
            for p in glob.glob(f"{W}/pnr/gdn8_{tag}/*"):
                if p.endswith((".spef", ".def", ".routed.v", ".odb", ".route.guide")):
                    excluded[os.path.relpath(p, W)] = {"sha256": sha(p), "bytes": os.path.getsize(p)}
        for p in glob.glob(f"{W}/logs/phase.log") + glob.glob(f"{W}/logs/pnr_env_*.txt") + \
                glob.glob(f"{W}/logs/build_rtl_*.log") + glob.glob(f"{W}/logs/power_slice.log") + glob.glob(f"{W}/logs/pnr_*_post*.log"):
            shutil.copy(p, f"{R}/logs/{os.path.basename(p)}")
        for p in glob.glob(f"{W}/logs/gl_*.log") + glob.glob(f"{W}/logs/glbuild_*.log") + glob.glob(f"{W}/logs/*.driver.log") + \
                glob.glob(f"{W}/logs/synth*.log") + glob.glob(f"{W}/logs/place_sta_*.log") + glob.glob(f"{W}/logs/mem_monitor.log") + \
                glob.glob(f"{W}/logs/saif_phase_selftest.log") + glob.glob(f"{W}/logs/flatten_*.log"):
            shutil.copy(p, f"{R}/logs/{os.path.basename(p)}")
        shard_stop = [p for p in glob.glob(f"{W}/logs/gl_*.log") if "StopIteration" in open(p, errors="replace").read()]
        if shard_stop:
            raise RuntimeError(f"StopIteration in merge transcripts: {shard_stop}")
        for p in glob.glob(f"{W}/gl/anchors/*.saif") + glob.glob(f"{W}/gl/shards/*.saif") + glob.glob(f"{W}/gl/xchk/*.saif") + \
                glob.glob(f"{W}/gl/xchk/*.vcd") + glob.glob(f"{W}/xprop/*.vvp"):
            excluded[os.path.relpath(p, W)] = {"sha256": sha(p), "bytes": os.path.getsize(p)}
        os.makedirs(f"{R}/xprop", exist_ok=True)  # 4-state iverilog X-prop on routed netlists (Step 5)
        for p in glob.glob(f"{W}/xprop/*.json") + glob.glob(f"{W}/xprop/*.log") + glob.glob(f"{W}/xprop/*.hex"):
            shutil.copy(p, f"{R}/xprop/{os.path.basename(p)}")
        for d in NAMES:
            for p in (f"{W}/gl/{d}.flat.v", f"{W}/pnr/{d}.droute.odb"):
                if os.path.exists(p):
                    excluded[os.path.relpath(p, W)] = {"sha256": sha(p), "bytes": os.path.getsize(p)}
        if os.path.exists(f"{W}/logs/equiv_gdn40.log"):  # 200k+ lines: head (commands) + tail (status) only
            el = open(f"{W}/logs/equiv_gdn40.log", errors="replace").read().splitlines()
            open(f"{R}/logs/equiv_gdn40.log", "w").write("\n".join(el[:60] + ["...", f"[{len(el)} lines total]", "..."] + el[-60:]) + "\n")
    # ---- power
    for p in glob.glob(f"{W}/power/*.rpt"):
        if p.endswith(".inst.rpt"):  # per-instance power dumps stay on the VM (hashed); parsed by v2_analysis.py
            excluded[f"power/{os.path.basename(p)}"] = {"sha256": sha(p), "bytes": os.path.getsize(p)}
            continue
        shutil.copy(p, f"{R}/power/{os.path.basename(p)}")
    for p in glob.glob(f"{W}/gl/*.saif") + glob.glob(f"{W}/gl/*.vcd"):
        excluded[f"gl/{os.path.basename(p)}"] = {"sha256": sha(p), "bytes": os.path.getsize(p)}
    for d in ("dn", "gdn40", "gdn8"):
        rec = {"name": NAMES[d], "windows": {}}
        for P in ("P64", "P128"):
            a = ARCH[d][0 if P == "P64" else 1]
            j = jline(f"{W}/gl/{d}_{a}.out") if os.path.exists(f"{W}/gl/{d}_{a}.out") else None
            jr = jline(f"{W}/rtl2/{d}_{a}.out")  # exact full-window RTL counts (identical schedule to the netlist)
            pr = f"{W}/power/{d}_{P}.rpt"
            if not (j and jr and os.path.exists(pr)):
                continue
            pw = power_rpt(pr)
            nsh = j.get("shards", 1)
            sampled = (j.get("tmax") or -1) > 0          # tmax is per-trace (not summed by the v2 shard merger)
            tmax_steps = j["head_steps"] // j["head_traces"] if sampled else None  # steps per trace replayed
            # full-window cycles/beats from RTL; activity (power) from the gate-level SAIF window. For DN the gate-level
            # window IS the full window (counts identical); for GDN it is the sampled prefix (32 traces x tmax steps)
            # and energy = sampled-window power x full-window duration (energy-per-cycle scaling).
            rec["windows"][P] = {"head_steps": jr["head_steps"], "tokens": 4 * T_OF[P], "cycles": jr["total_cycles"],
                                 "sim_time_s": jr["total_cycles"] * 40e-9, "R_beats": jr["R_beats"], "W_beats": jr["W_beats"],
                                 "init_clear_W_beats": jr.get("init_clear_W_beats", 0), "drain_W_beats": jr.get("drain_W_beats", 0),
                                 "power_W": pw, "activity_window": {"sampled": sampled, "tmax_steps": tmax_steps,
                                 "gl_head_steps": j["head_steps"], "gl_cycles": j["total_cycles"],
                                 "gl_vs_rtl_cycle_fraction": j["total_cycles"] / jr["total_cycles"]}}
            rec["leak_W"] = pw.get("leakage")
        pi = f"{W}/power/{d}_idle.rpt"
        if os.path.exists(pi):
            pw = power_rpt(pi)
            rec["idle_W"] = pw["internal"] + pw["switching"]
            rec["idle_power_W"] = pw
        meas["designs"][d] = rec
    # ---- latch slice characterization: E_r / E_w per access (dynamic only), idle per cycle, leakage
    sl = {"E_read_J": {}, "E_write_J": {}, "runs": {}}
    def slice_run(tag):
        j, pr = f"{W}/gl/slice_{tag}.out", f"{W}/power/slice_{tag}.rpt"
        if not (os.path.exists(j) and os.path.exists(pr)):
            return None
        r, pw = jline(j), power_rpt(pr)
        r["E_dyn_J"] = (pw["internal"] + pw["switching"]) * r["sim_time_ps"] * 1e-12
        r["power_W"] = pw
        sl["runs"][tag] = r
        return r
    idle = slice_run("idle")
    if idle:
        e_idle = idle["E_dyn_J"] / idle["cycles"]
        sl["E_idle_cycle_J"] = e_idle
        sl["P_leak_W"] = idle["power_W"]["leakage"]
        for kind, src in (("dn", "dn"), ("gdn", "gdn40")):
            a, w = slice_run(f"{src}_all"), slice_run(f"{src}_wonly")
            if a and w:
                sl["E_read_J"][kind] = (a["E_dyn_J"] - w["E_dyn_J"]) / a["reads"] + e_idle
                sl["E_write_J"][kind] = (w["E_dyn_J"] - (w["cycles"] - w["writes"]) * e_idle) / w["writes"]
    sl["area_um2"] = pnr.get("slice", {}).get("design_area_um2")
    meas["slice"] = sl
    au_p = f"{R}/sram_liberty_audit.json" if os.path.exists(f"{R}/sram_liberty_audit.json") else os.path.join(ROOT, "results", "m10b_route", "sram_liberty_audit.json")
    au = json.load(open(au_p)) if os.path.exists(au_p) else None
    if au:
        m2 = au["macros"]["sky130_sram_2kbyte_1rw1r_32x512_8"]
        meas["macro_2k"] = {"E_access_J_per_32b": m2["distinct_clk0_internal_power_values"][0] * 1e-12,
                            "P_leak_W_per_2KiB": m2["cell_leakage_power_mW"] * 1e-3, "tag": "analytical (OpenRAM), NOT credible"}
    meas["pnr"] = pnr
    meas["sta"] = sta
    json.dump(meas, open(f"{R}/power/measured.json", "w"), indent=1)
    json.dump(excluded, open(f"{R}/excluded_intermediates.json", "w"), indent=1)
    if V2:  # deliverables must not embed the VM home path (logs echo absolute command lines)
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
    print(json.dumps({"designs": {d: list(v["windows"]) for d, v in meas["designs"].items()}, "slice": {k: v for k, v in sl.items() if k != "runs"}}, indent=1, default=str))


if __name__ == "__main__":
    sys.exit(main())
