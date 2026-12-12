#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""T1-C S0.2 audit of the ASAP7 views in the pinned ORFS image (run inside the container). prints JSON."""
import glob
import gzip
import hashlib
import json
import os
import re

P = "/OpenROAD-flow-scripts/flow/platforms/asap7/"
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
out = {"views_sha256": {}, "stdcell_libs_TT_RVT": {}, "fakeram": {}}
for f in sorted(glob.glob(P + "lib/NLDM/*_RVT_TT_*") + [P + x for x in ("lef/asap7_tech_1x_201209.lef", "lef/asap7sc7p5t_28_R_1x_220121a.lef",
                "config.mk", "setRC.tcl", "rcx_patterns.rules", "fakeram.cfg")]):
    out["views_sha256"][os.path.relpath(f, P)] = sha(f)
for f in sorted(glob.glob(P + "lib/NLDM/*_RVT_TT_*")):
    t = (gzip.open(f, "rt") if f.endswith("gz") else open(f)).read()
    out["stdcell_libs_TT_RVT"][os.path.basename(f)] = {k: re.search(k + r"\s*:\s*\"?([^;\"]+)", t).group(1) for k in
                                                     ("nom_voltage", "nom_temperature", "leakage_power_unit", "time_unit") if re.search(k + r"\s*:", t)}
for f in sorted(glob.glob(P + "lib/NLDM/fake*.lib")):
    t = open(f).read()
    cell = t[t.index("cell("):] if "cell(" in t else t[t.index("cell ("):]
    num = lambda pat: sorted(set(re.findall(pat, cell)))
    blocks = re.findall(r"(?:rise|fall)_power\([^)]*\)\s*\{.*?values\s*\(\s*\"([^\"]+)\"", cell, re.S)
    out["fakeram"][os.path.basename(f)] = {
        "sha256": sha(f), "area": num(r"\barea\s*:\s*([0-9.]+)")[:1], "cell_leakage_power": num(r"cell_leakage_power\s*:\s*([0-9.eE+-]+)"),
        "leakage_unit": re.findall(r"leakage_power_unit\s*:\s*\"?([^;\"]+)", t)[:1], "distinct_power_values": sorted(set(blocks)),
        "clk_to_q_first_values": re.findall(r"cell_rise\([^)]*\)\s*\{.*?values\s*\(\s*\\?\s*\"([^\"]+)\"", cell, re.S)[:1],
        "when_conditions": num(r"when\s*:\s*\"([^\"]+)\"")}
fr = out["fakeram"]
key = lambda r: json.dumps([r["cell_leakage_power"], r["distinct_power_values"], r["clk_to_q_first_values"]])
out["fakeram_distinct_electrical_signatures"] = len({key(r) for r in fr.values()})
out["fakeram_count"] = len(fr)
out["fakeram_cfg_says_not_realistic"] = "VALUES NOT REALISTIC" in open(P + "fakeram.cfg").read()
print(json.dumps(out, indent=1))
