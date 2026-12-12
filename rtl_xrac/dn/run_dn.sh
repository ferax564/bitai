#!/usr/bin/env bash
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# M6 Part 3 flow (boat VM only, never the laptop). Files live in rtl_xrac/dn/ only; the generic M2 scripts
# ../pnr.tcl and ../sta.tcl are used read-only.
#   gen    real layer-0 head traces of the trained DN4 + shift checkpoint (gen_dn_vectors.py)
#   rtl    Verilator --binary co-sim of dn_head_tile / gdn_head_tile on the full trace (Gate 3A: 0 mismatches)
#   synth  Yosys coarse stat ($mul gate) + sky130_fd_sc_hd ABC mapping
#   pnr    OpenROAD floorplan + placement + repair_design / repair_timing (post-placement timing)
#   gl     Icarus gate-level sim of the placed netlists on the GL trace subset (+ VCD), RTL on the same subset
#   power  OpenSTA read_vcd + report_power on the placed netlists
#   model  dn_system_model.py (memory-inclusive accounting)
# Usage: ./run_dn.sh [stage...]   (default: all)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-$HOME/venv/bin/python}
TOOLS=${TOOLS:-$(cd ../../tools && pwd)}
CKPT=${CKPT:-$(cd ../.. && pwd)/results/m6_mqar_dn_rtl/mqar/fair_DN4S_s0_n1500_lr0.002.pt}
LIB=${LIB:-$HOME/pdk/sky130_fd_sc_hd__tt_025C_1v80.lib}
LEFD=${LEFD:-$HOME/pdk/lef}
OPENROAD=${OPENROAD:-$HOME/or/bin/openroad}
STA=${STA:-$HOME/OpenSTA/build/sta}
PERIOD_NS=${PERIOD_NS:-20}
STAGES=${*:-gen rtl synth pnr gl power model}
mkdir -p vec rpt net pnr
has() { [[ " $STAGES " == *" $1 "* ]]; }
VFLAGS="--binary --timing -O3 -j 4 -Wno-fatal -Wno-WIDTH -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL -Wno-INITIALDLY -Wno-BLKSEQ"
def() { [ "$1" = gdn ] && echo "-DGDN" || true; }

if has gen; then
  OMP_NUM_THREADS=2 $PY gen_dn_vectors.py --tools "$TOOLS" --ckpt "$CKPT" --out vec | tail -1 | tee rpt/gen.log
  cp vec/trace_stats.json rpt/trace_stats.json
fi

if has rtl; then
  for T in dn gdn; do
    verilator $VFLAGS $(def $T) --top-module tb -DSTIM="\"vec/${T}_full.stim\"" -DOUT="\"rpt/rtl_${T}_full.out\"" \
      tb_dn.v ${T}_head_tile.sv -Mdir obj_rtl_${T} -o Vtb > rpt/verilator_${T}.log 2>&1
    ./obj_rtl_${T}/Vtb | grep '^{' | tee rpt/rtl_${T}_full.json
    # same binary build on the gate-level subset, for the RTL-vs-netlist comparison
    verilator $VFLAGS $(def $T) --top-module tb -DSTIM="\"vec/${T}_gl.stim\"" -DOUT="\"rpt/rtl_${T}_gl.out\"" \
      tb_dn.v ${T}_head_tile.sv -Mdir obj_rtlgl_${T} -o Vtb > /dev/null 2>&1
    ./obj_rtlgl_${T}/Vtb | grep '^{' > rpt/rtl_${T}_gl.json
  done
  $PY - <<'EOF'
import json
for t in ("dn", "gdn"):
    r = json.load(open(f"rpt/rtl_{t}_full.json"))
    ok = r["bad_y"] == r["bad_vold"] == r["bad_S"] == 0 and r["steps"] > 0
    print(f"GATE 3A {t}_head_tile RTL co-sim: {r['steps']} head-steps, mismatches y/v_old/S = "
          f"{r['bad_y']}/{r['bad_vold']}/{r['bad_S']} -> {'PASS' if ok else 'FAIL'}")
    assert ok
EOF
fi

if has synth; then
  yosys -q -p "read_liberty -ignore_miss_func -ignore_miss_dir -ignore_miss_data_latch $LIB; write_verilog -noattr net/sky130_cells.v"
  for TOP in dn_head_tile gdn_head_tile; do
    O=rpt/$TOP
    sed -e "s#@TOP@#$TOP#g" -e "s#@LIB@#$LIB#g" -e "s#@OUT@#$O#g" -e "s#@DPS@#$((PERIOD_NS * 1000))#g" synth_dn.ys > $O.ys
    yosys -q -l $O.yosys.log -s $O.ys
    mv ${O}_netlist.v net/
  done
  echo "--- \$mul / \$macc (coarse RTL cells):"
  grep -H '\$mul\|\$macc' rpt/*_coarse_stat.txt || true
  n=$(grep -c '\$mul\|\$macc' rpt/dn_head_tile_coarse_stat.txt || true)
  [ "$n" = 0 ] && echo "ZERO-MUL GATE PASS: dn_head_tile has 0 \$mul/\$macc cells" || { echo "ZERO-MUL GATE FAIL"; exit 1; }
fi

if has pnr; then
  for TOP in dn_head_tile gdn_head_tile; do
    TLEF=$LEFD/sky130_fd_sc_hd.tlef LEF=$LEFD/sky130_fd_sc_hd_merged.lef LIB=$LIB NET=net/${TOP}_netlist.v TOP=$TOP \
      PERIOD_NS=$PERIOD_NS SETRC=$LEFD/setRC.tcl OUTNET=pnr/${TOP}_placed.v UTIL=${UTIL:-15} DENS=0.5 \
      $OPENROAD -no_init -exit ../pnr.tcl > rpt/pnr_${TOP}.log 2>&1
    grep -E "^wns|^tns|Design area" rpt/pnr_${TOP}.log
  done
fi

if has gl; then
  for T in dn gdn; do
    iverilog -g2005 $(def $T) -DSTIM="\"vec/${T}_gl.stim\"" -DOUT="\"rpt/gl_${T}.out\"" -DVCD="\"vec/gl_${T}.vcd\"" \
      -o obj_iv_${T}.vvp tb_dn.v pnr/${T}_head_tile_placed.v net/sky130_cells.v 2> rpt/iv_${T}_build.log
    vvp -n obj_iv_${T}.vvp | grep '^{' | tee rpt/gl_${T}.json
    rm -f obj_iv_${T}.vvp
    if cmp -s rpt/gl_${T}.out rpt/rtl_${T}_gl.out; then echo "GL == RTL ($T): identical per-step log"; else echo "GL != RTL ($T)"; exit 1; fi
  done
fi

if has power; then
  for T in dn gdn; do
    LIB=$LIB NET=pnr/${T}_head_tile_placed.v TOP=${T}_head_tile PERIOD_NS=$PERIOD_NS VCD=vec/gl_${T}.vcd SCOPE=tb/dut \
      $STA -no_init -exit ../sta.tcl > rpt/sta_${T}_head_tile.txt 2>&1 || true
    grep -A12 "=== POWER" rpt/sta_${T}_head_tile.txt | head -14
  done
fi

if has model; then
  $PY dn_system_model.py
fi
echo "run_dn: done ($STAGES)"
