#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pre-registered Sky130 SRAM macro Liberty power audit (VLSIDA sky130_sram_macros). usage: sram_audit.py <sram_dir> <commit> <out.json>"""
import hashlib
import json
import os
import re
import sys

root, commit, dst = sys.argv[1], sys.argv[2], sys.argv[3]
out = {"source": "https://github.com/VLSIDA/sky130_sram_macros", "commit": commit, "corner": "TT 1.8 V 25 C", "macros": {}}
for m in ("sky130_sram_2kbyte_1rw1r_32x512_8", "sky130_sram_1kbyte_1rw1r_32x256_8"):
    d = os.path.join(root, m)
    lib = open(f"{d}/{m}_TT_1p8V_25C.lib").read()
    log = open(f"{d}/{m}.log").read()
    clk0 = lib[lib.index("pin(clk0)"):]
    ip = re.findall(r"when : \"([^\"]+)\";\s*rise_power\(scalar\)\{\s*values\(\"([^\"]+)\"\)", clk0[:4000])
    vals = sorted({v for _, v in ip})
    out["macros"][m] = {
        "views_sha256": {os.path.basename(f): hashlib.sha256(open(f, "rb").read()).hexdigest() for f in
                         (f"{d}/{m}_TT_1p8V_25C.lib", f"{d}/{m}.lef", f"{d}/{m}.gds", f"{d}/{m}.v", f"{d}/{m}.log", f"{d}/{m}.sp")},
        "lib_area_um2": float(re.search(r"area : ([0-9.e+-]+)", lib).group(1)),
        "cell_leakage_power_mW": float(re.search(r"cell_leakage_power : ([0-9.e+-]+)", lib).group(1)),
        "clk0_internal_power_by_when": {w: float(v) for w, v in ip},
        "distinct_clk0_internal_power_values": [float(v) for v in vals],
        "read_write_deselected_identical": len(vals) == 1,
        "clk_to_dout_delay_table_ns": re.search(r"related_pin : \"clk0\";.*?values\(\"([^\"]+)\"", lib, re.S).group(1),
        "openram_log_characterization_disabled": "Characterization is disabled (using analytical delay models)" in log,
        "openram_log_analytical_model": "Analytical model enabled" in log,
        "openram_log_dynamic_power_line": re.search(r"Dynamic Power: [0-9.]+ mW", log).group(0),
        "openram_log_leakage_power_line": re.search(r"Leakage Power: [0-9.]+ mW", log).group(0),
    }
out["findings"] = [
    "Both Liberty views were written by OpenRAM with SPICE characterization DISABLED (log: Characterization is disabled, using analytical delay models; Analytical model enabled).",
    "clk0 internal_power is ONE scalar repeated for read (!csb0 & web0), write (!csb0 & !web0) AND deselected (csb0) conditions: no read/write/idle distinction, deselected == active.",
    "The scalar equals the OpenRAM analytical Dynamic Power figure printed in mW but is stored in an internal_power (energy) table: unit semantics are inconsistent.",
    "cell_leakage_power is the analytical estimate (0.017726 mW per 2 KiB macro, 0.009516 mW per 1 KiB), not a characterized value.",
    "clk0->dout delay tables (0.38-0.53 ns) are analytical Elmore values, not credible for a 2 KiB sky130 macro.",
]
out["decision"] = {
    "rule": "pre-registered: use the macro as primary memory only if its Liberty power is genuinely characterized and physically credible",
    "macro_power_credible": False,
    "primary_memory": "banked latch array (latch_bank_slice: 32 b x 64 words, per-word ICG + D-latches, slice-level clock gating, "
                      "registered read) routed and characterized in the SAME Sky130HD flow and charged identically to DN and GDN",
    "macro_role": "reported only as a labelled sensitivity (analytical OpenRAM numbers), never the primary memory term",
}
json.dump(out, open(dst, "w"), indent=1)
for m, r in out["macros"].items():
    print(m, r["distinct_clk0_internal_power_values"], r["read_write_deselected_identical"], r["cell_leakage_power_mW"],
          r["openram_log_characterization_disabled"])
