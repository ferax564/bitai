#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Make the sky130 BSIM bins global. The PDK wraps each FET in a subckt holding all its .model bins (180 for nfet_01v8),
so ngspice copies every bin once per transistor and large netlists never finish loading. The bins depend on l/w only
through the mismatch terms, which are multiplied by MC_MM_SWITCH = 0, so one global copy is equivalent.
models(corner, path) writes the global bins; convert(line) turns an X...sky130_fd_pr__* line into a plain M line.
selftest: python3 sky130_flat_models.py  (PDK subckt vs global-bin current, ngspice, every device type used)."""
import os
import re
import subprocess
import tempfile

PR = os.path.expanduser("~/sram_work/pdk/sky130A/libs.ref/sky130_fd_pr/spice/")
LIB = os.path.expanduser("~/sram_work/pdk/sky130A/libs.tech/ngspice/sky130.lib.spice")
DEV = ("nfet_01v8", "pfet_01v8", "nfet_01v8_lvt", "pfet_01v8_hvt", "special_nfet_pass", "special_nfet_latch", "special_pfet_pass")


def models(corner, path):
    out = [".param l=1 w=1 nf=1 mult=1"]
    for d in DEV:
        f = PR + f"sky130_fd_pr__{d}" + (".pm3.spice" if d.startswith("special") else f"__{corner}.pm3.spice")
        t = open(f).read().splitlines()
        i = next(k for k, l in enumerate(t) if l.lower().startswith(".model"))
        j = next(k for k, l in enumerate(t) if l.lower().startswith(".ends"))
        out += t[i:j]
    open(path, "w").write("\n".join(out) + "\n")


def convert(l):
    m = re.search(r"\bsky130_fd_pr__(\w+)\b", l)
    if not m or l[0] not in "xXmM" or m.group(1) not in DEV:
        return l
    l = l[:m.end()] + "__model" + l[m.end():]
    l = re.sub(r"\b(a[sd])=([0-9.]+)u\b", r"\1=\2", l)   # OpenRAM writes um^2 areas with a 'u' suffix: junctions would vanish
    return "M" + l


if __name__ == "__main__":
    cases = [("nfet_01v8", "w=0.74 l=0.15"), ("nfet_01v8", "w=1 l=0.15"), ("pfet_01v8", "w=1.12 l=0.15"), ("pfet_01v8", "w=3 l=0.15"), ("pfet_01v8", "w=0.7 l=0.15"), ("pfet_01v8", "w=1.4 l=0.15"),
             ("special_nfet_pass", "w=0.14 l=0.15"), ("special_nfet_latch", "w=0.21 l=0.15"), ("special_pfet_pass", "w=0.14 l=0.15"),
             ("special_nfet_pass", "w=0.14 l=0.15 m=127")]
    with tempfile.TemporaryDirectory() as d:
        models("tt", d + "/m.sp")
        b, pr = [], []
        for i, (dev, wl) in enumerate(cases):
            s = -1.8 if "pfet" in dev else 1.8
            for on in (0, 1):
                for k in (0, 1):
                    n = f"{i}_{on}_{k}"
                    x = f"X{n} d{n} g{n} 0 0 sky130_fd_pr__{dev} {wl}"
                    b += [f"V{n} d{n} 0 {s}", f"Vg{n} g{n} 0 {s*on}", convert(x) if k else x]
                    pr.append(f"print i(V{n})")
        open(d + "/a.sp", "w").write(f'* t\n.lib "{LIB}" tt\n.include "{d}/m.sp"\n.temp 25\n.options gmin=1e-18 abstol=1e-18\n' + "\n".join(b) +
                                     "\n.control\nop\n" + "\n".join(pr) + "\nquit\n.endc\n.end\n")
        o = subprocess.run(["ngspice", "-b", d + "/a.sp"], capture_output=True, text=True, cwd=d)
        g = {m.group(1): float(m.group(2)) for m in re.finditer(r"i\(v(\S+)\) = (\S+)", o.stdout)}
        if not g:
            print(o.stdout[-1500:], o.stderr[-1500:])
        for i, (dev, wl) in enumerate(cases):
            for on in (0, 1):
                a, c = g[f"{i}_{on}_0"], g[f"{i}_{on}_1"]
                print(f"{dev:20s} {wl:24s} {'on ' if on else 'off'} pdk={a:.6e} flat={c:.6e} ratio={c/a:.6f}")
                assert abs(c / a - 1) < 1e-3 or abs(c - a) < 2e-14   # 20 fA: solver floor of an off current
    print("SELFTEST PASS")
