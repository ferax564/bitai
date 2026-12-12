#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exact window correction for the phase SAIFs of tb_gdn_v2.cpp (M10B_PHASE_SAIF=1).

Verilator's SAIF writer measures every file from time 0 and assumes each net starts at 0: a file opened at t_start
credits [0, t_start) to T0 and counts one spurious toggle for every net whose first sample is 1. The testbench
gives each new phase file a first sample at t_start = the previous file's last sample time (identical model state),
so for phase k >= 1 the exact correction is
    DURATION -= t_start;  T0 -= t_start;  TC -= v_prev
where v_prev, the net's value at t_start, is the parity of the previous phase's recorded TC (recorded toggles count
from an assumed 0, so their parity is the final value; nets are 2-state). Phase 0 starts at t = 0 and is unchanged.
usage: saif_window_fix.py <t_start_ps,...> <in0.saif> <in1.saif> ... -> writes <in>.fix.saif for every input and
prints per-file duration. Self-check: summing the corrected phase files position by position reproduces a single
full-window SAIF exactly (validated on a toy design and reported in logs).
VCD mode: saif_window_fix.py --vcd <t_start_ps> <in.vcd> <out.vcd> shifts every #time by -t_start so a window VCD opened
mid-run (M10B_WIN, TRACE_VCD) starts at 0 like its SAIF counterpart (the baseline dump at t_start becomes #0)."""
import re
import sys

NET = re.compile(r"^(\s*)\((\S+) \(T0 (\d+)\) \(T1 (\d+)\) \(TZ (\d+)\) \(TX (\d+)\) \(TB (\d+)\) \(TC (\d+)\)\)\s*$")
DUR = re.compile(r"^(\s*)\(DURATION (\d+)\)")


def vcd_shift(ts, src, dst):
    n = 0
    with open(src) as f, open(dst, "w") as g:
        for ln in f:
            if ln.startswith("#"):
                t = int(ln[1:]) - ts
                assert t >= 0, f"time {ln.strip()} before t_start {ts}"
                ln = f"#{t}\n"; n += 1
            g.write(ln)
    print(dst, "timestamps", n, "t_start_ps", ts)


def main():
    if sys.argv[1] == "--vcd":
        return vcd_shift(int(sys.argv[2]), sys.argv[3], sys.argv[4])
    starts = [int(x) for x in sys.argv[1].split(",")]
    files = sys.argv[2:]
    assert len(starts) == len(files) and starts[0] == 0, "need one t_start per file; first phase starts at 0"
    prev_par = None
    for ts, p in zip(starts, files):
        out, par, nbad = [], [], 0
        k = 0
        for ln in open(p).read().splitlines():
            m, d = NET.match(ln), DUR.match(ln)
            if d:
                out.append(f"{d.group(1)}(DURATION {int(d.group(2)) - ts})")
            elif m:
                t0, t1, tz, tx, tb, tc = (int(m.group(i)) for i in range(3, 9))
                assert tz == 0 and tx == 0, f"X/Z time in {p}: {ln}"
                vp = prev_par[k] if prev_par is not None else 0
                t0c, tcc = t0 - ts, tc - vp
                if t0c < 0 or tcc < 0:
                    nbad += 1
                par.append(tc & 1)
                out.append(f"{m.group(1)}({m.group(2)} (T0 {t0c}) (T1 {t1}) (TZ 0) (TX 0) (TB {tb}) (TC {tcc}))")
                k += 1
            else:
                out.append(ln)
        assert prev_par is None or len(prev_par) == k, f"net layout differs in {p}"
        assert nbad == 0, f"{nbad} nets would go negative in {p} (wrong t_start or file order)"
        prev_par = par
        q = re.sub(r"\.saif$", "", p) + ".fix.saif"
        open(q, "w").write("\n".join(out) + "\n")
        print(q, "nets", k, "t_start_ps", ts)


if __name__ == "__main__":
    main()
