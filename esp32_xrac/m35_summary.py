#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""M3.5: exact derived numbers from results_m35/ raw logs -> results_m35/summary.json + summary.md (run on the VM)."""
import json
import os
import re

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_m35")
MHZ = 160e6  # ESP32-C3 max clock; tok/s below are CPI *assumptions*, not silicon measurements


def run(tag):
    t = open(os.path.join(R, f"run_{tag}.txt")).read()
    m = re.search(r"INSTRET tokens=(\w+) total_hi=(\w+) total_lo=(\w+) min=(\w+) max=(\w+)", t)
    tok, hi, lo, mn, mx = (int(x, 16) for x in m.groups())
    out = {"tokens": tok, "instr_total": (hi << 32) | lo, "instr_min": mn, "instr_max": mx,
           "stack_used": int(re.search(r"STACK_USED (\w+)", t).group(1), 16),
           "state_bytes": int(re.search(r"STATE_BYTES (\w+)", t).group(1), 16)}
    out["instr_per_token"] = out["instr_total"] / tok
    mc = re.search(r"MICRO build=(\w+) lin_reuse=(\w+) lin_build=(\w+) in=(\w+) out=(\w+)", t)
    if mc:
        b, lr, lb, i, o = (int(x, 16) for x in mc.groups())
        out["micro"] = {"build": b, "lin_reuse": lr, "lin_reuse_per_trit": lr / (i * o), "in": i, "out": o}
    a = open(os.path.join(R, f"audit_{tag}.txt")).read()
    out["sections"] = {k: int(v) for k, v in re.findall(r"^\.(text|rodata|data|bss)\s+(\d+)", a, re.M)}
    out["footprint"] = int(re.search(r"text\+rodata\+data\+bss = (\d+)", a).group(1))
    w = re.search(r"whole binary: (\d+) instructions, mul = (\d+), mul/div/rem/float = (\d+), helper-call sites = (\d+)", a)
    out["elf_instr"], out["elf_mul"], out["elf_bad"], out["elf_helpers"] = (int(x) for x in w.groups())
    out["undef_syms"] = int(re.search(r"count: (\d+)", a).group(1))
    out["arch"] = re.search(r'Tag_RISCV_arch: "([^"]+)"', a).group(1)
    return out


def metrics_xrac(tag):
    c = json.load(open(os.path.join(R, f"smarthome_check_{tag}.json")))
    return c["qemu_int_all"], c["qemu_int_held_pairs"], c["bit_exact"]


rows, S = [], {}
TRITS = {"A": 1228800, "B": 409600}
for D in "AB":
    for K, name in ((0, "XRAC-BRANCH"), (1, "XRAC-LUT16"), (2, "XRAC-LUT81")):
        tag = f"{D}_k{K}"
        r = run(tag)
        r["weights_per_token"] = TRITS[D]
        r["instr_per_weight"] = r["instr_per_token"] / TRITS[D]
        if D == "B":
            r["acc_all"], r["acc_held"], r["bit_exact"] = metrics_xrac(tag)
        r["name"] = name
        S[tag] = r
for d in (76, 128):
    tag = f"G_d{d}"
    r = run(tag)
    tr = json.load(open(os.path.join(R, f"gru_d{d}_train.json")))
    r["weights_per_token"] = tr["bytes"]["int8_weights"]
    r["instr_per_weight"] = r["instr_per_token"] / r["weights_per_token"]
    r["acc_all"], r["acc_held"], r["params"] = tr["int_all"], tr["int_held_pairs"], tr["params"]
    r["bit_exact"] = json.loads(open(os.path.join(R, f"check_{tag}.txt")).readline())
    r["name"] = f"INT8-GRU d={d}"
    S[tag] = r
base = S["B_k0"]["instr_per_token"]
md = ["| Demo B engine | ISA | footprint B (text+rodata+data+bss) | .bss B | stack B | weights/token | instr/token "
      "(exact) | instr/weight | vs BRANCH | exact-match 500 | exact unseen-pair 125 | valid JSON | hw mul in ELF | "
      "est. C3 tok/s @160 MHz, CPI 1.0 / 1.5 |", "|" + "---|" * 14]
for tag in ("B_k0", "B_k1", "B_k2", "G_d76", "G_d128"):
    r = S[tag]
    ipt = r["instr_per_token"]
    md.append(f"| {r['name']} | {r['arch']} | {r['footprint']:,} | {r['sections']['bss']:,} | {r['stack_used']} | "
              f"{r['weights_per_token']:,} | {ipt:,.0f} | {r['instr_per_weight']:.3f} | {base / ipt:.2f}x | "
              f"{r['acc_all']['exact']:.1%} | {r['acc_held']['exact']:.1%} | {r['acc_all']['valid_json']:.0%} | "
              f"{r['elf_mul']} | {MHZ / ipt:.0f} / {MHZ / ipt / 1.5:.0f} |")
md += ["", "| Demo A (text8, d=192) | footprint B | .bss B | instr/token | instr/trit | vs BRANCH | build instr (d inputs) | "
       "matvec instr/trit (d x d, table reused) |", "|" + "---|" * 7]
for K in range(3):
    r = S[f"A_k{K}"]
    mi = r["micro"]
    md.append(f"| {r['name']} | {r['footprint']:,} | {r['sections']['bss']:,} | {r['instr_per_token']:,.0f} | "
              f"{r['instr_per_weight']:.3f} | {S['A_k0']['instr_per_token'] / r['instr_per_token']:.2f}x | "
              f"{mi['build'] if K else 0:,} | {mi['lin_reuse_per_trit']:.3f} |")
md += ["", "| Demo B micro (layer-0 wf, 128x128) | table build instr | matvec instr (table reused) | matvec instr/trit |",
       "|---|---|---|---|"]
for K in range(3):
    mi = S[f"B_k{K}"]["micro"]
    md.append(f"| {S[f'B_k{K}']['name']} | {mi['build'] if K else 0:,} | {mi['lin_reuse']:,} | {mi['lin_reuse_per_trit']:.3f} |")
json.dump(S, open(os.path.join(R, "summary.json"), "w"), indent=1)
open(os.path.join(R, "summary.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
