#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""M7 DATASHEET-ESTIMATE power / battery projection (no board measured). Inputs: measured cycles/frame from the
Verilator log. Datasheet anchors: iCE40UP5K static core current 75 uA (Lattice product table); MP34DT01 0.6 mA
normal mode (ST datasheet). ASSUMED (not in a datasheet we could cite): iCE40UP5K dynamic core current bracket
40 / 100 / 200 uA per MHz at this utilisation, HFOSC 48 MHz ~100 uA, SPRAM standby leakage within the static figure.
usage: power_m7.py <verilator.log> <out.json>"""
import json
import re
import sys

log = open(sys.argv[1]).read()
core = float(re.search(r"core_cycles_per_frame mean ([0-9.]+)", log).group(1))
fe = float(re.search(r"frontend_cycles_per_frame mean ([0-9.]+)", log).group(1))
F_CLK, HOP_S, V_CORE, V_IO = 12e6, 0.016, 1.2, 3.3
duty_core, duty_fe = core / (F_CLK * HOP_S), fe / (F_CLK * HOP_S)
STATIC_UA, HFOSC_UA = 75.0, 100.0
MICS = {"MP34DT01 (0.6 mA)": 600.0, "low-power PDM mic (~150 uA class)": 150.0}
BATT = {"CR2032 (225 mAh)": 225.0, "2xAAA (1000 mAh)": 1000.0}
rows = []
for k in (40.0, 100.0, 200.0):
    # clock runs continuously (FSMs idle-gated only by enables): dynamic ~ k uA/MHz x 12 MHz x activity, where
    # activity = 0.25 baseline (clock tree + idle FFs) + 0.75 x busy duty of the larger engine
    act = 0.25 + 0.75 * max(duty_core, duty_fe)
    fpga_ua = STATIC_UA + HFOSC_UA + k * 12 * act
    for mic, mua in MICS.items():
        tot_ua = fpga_ua + mua
        p_mw = (fpga_ua * V_CORE + mua * 1.8) / 1000.0     # core rail 1.2 V, mic at 1.8 V (regulator losses ignored)
        rows.append({"dyn_uA_per_MHz": k, "mic": mic, "fpga_uA": round(fpga_ua, 1), "mic_uA": mua,
                     "total_uA": round(tot_ua, 1), "power_mW_ideal_rails": round(p_mw, 3),
                     **{f"hours_{b}": round(cap * 1000 / tot_ua, 1) for b, cap in BATT.items()},
                     "dominant": "mic" if mua > fpga_ua else "FPGA (static+osc+dynamic)"})
res = {"label": "DATASHEET ESTIMATE, pending physical board measurement", "core_cycles_per_frame": core,
       "frontend_cycles_per_frame": fe, "core_duty_at_12MHz": round(duty_core, 3), "frontend_duty_at_12MHz": round(duty_fe, 3),
       "rows": rows, "caveats": ["CR2032 cannot source ~1 mA continuously without large capacity loss (rated ~0.2 mA);",
                                 "current is drawn from each rail through regulators (UPduino LDOs ~ tens of uA Iq) - not included;",
                                 "dynamic uA/MHz is an assumed bracket, not a datasheet value."]}
json.dump(res, open(sys.argv[2], "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "rows"}))
for r in rows:
    print(r)
