#!/usr/bin/env bash
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# Milestone 2 end-to-end flow (run on the boat.dev VM, NOT on the laptop):
#   1. golden vectors from the real trained XRAC_lm_s1.pt          (gen_vectors.py)
#   2. Verilator bit-exact co-sim of the full model on all 49,920 text8 val tokens (4 shards)
#   3. Yosys coarse stat ($mul gate) + sky130_fd_sc_hd mapping for xrac / m1 / int8 tiles
#   4. OpenROAD floorplan + placement + repair_design/repair_timing (post-placement timing, pnr.tcl)
#   5. RTL stim runs (M1/INT8 vs bit-exact C++ model) + Icarus gate-level sims of the placed
#      netlists on the same real-text8 port traffic (netlist == RTL check) with VCD dump
#   6. OpenSTA VCD-annotated power on the repaired netlists
# Usage: ./run_all.sh [stage...]   stages: gen cosim synth pnr stim power   (default: all)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-$HOME/venv/bin/python}
TOOLS=${TOOLS:-$HOME}                       # dir holding bench_r5_m3_ablation.py (read-only copy of tools/)
CKPT=${CKPT:-$HOME/XRAC_lm_s1.pt}
LIB=${LIB:-$HOME/pdk/sky130_fd_sc_hd__tt_025C_1v80.lib}
STA=${STA:-$HOME/OpenSTA/build/sta}
LANES_LIST=${LANES_LIST:-1 4 16}
PERIOD_NS=${PERIOD_NS:-20}
STAGES=${*:-gen cosim synth pnr stim power}
OPENROAD=${OPENROAD:-$HOME/or/bin/openroad}
LEFD=${LEFD:-$HOME/pdk/lef}
mkdir -p rpt stim net pnr
VFLAGS="-O3 --x-assign fast --x-initial fast -Wno-fatal -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM"
has() { [[ " $STAGES " == *" $1 "* ]]; }

if has gen; then
  OMP_NUM_THREADS=4 TEXT8=${TEXT8:-/tmp/t8/text8} $PY gen_vectors.py --tools "$TOOLS" --ckpt "$CKPT" --out vec | tee rpt/gen.log
fi

if has cosim; then
  verilator --cc --exe --build -j 4 $VFLAGS --trace --top-module xrac_tile -I. -Igen -GL=16 \
    xrac_tile.sv tern_lane.sv tb_xrac_cosim.cpp -CFLAGS "-O2 -DLANES=16 -I.." -o Vxrac_cosim -Mdir obj_cosim
  # stimulus capture (token 100 of window 0, layer 0) + 2000-cycle real-text RTL VCD
  ./obj_cosim/Vxrac_cosim --vec vec --win-begin 0 --win-end 1 --trace-win 0 --trace-tok 100 \
    --stim-prefix stim/w0t100L0 --vcd stim/rtl_xrac_real_text8.vcd --vcd-cycles 2000 > rpt/cosim_trace_run.json
  pids=()
  for s in 0 1 2 3; do
    a=$((s * 49)); b=$(((s + 1) * 49)); [ $s = 3 ] && b=195
    ./obj_cosim/Vxrac_cosim --vec vec --win-begin $a --win-end $b > rpt/cosim_shard$s.json & pids+=($!)
  done
  rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
  cat rpt/cosim_shard*.json
  [ $rc = 0 ] || { echo "CO-SIM MISMATCH"; exit 1; }
fi

if has synth; then
  # functional Verilog models of every Liberty cell (for gate-level Verilator simulation)
  yosys -q -p "read_liberty -ignore_miss_func -ignore_miss_dir -ignore_miss_data_latch $LIB; write_verilog -noattr net/sky130_cells.v"
  for L in $LANES_LIST; do
    for TOP in xrac_tile m1_tile int8_tile; do
      O=rpt/${TOP}_L$L
      sed -e "s#@TOP@#$TOP#g" -e "s#@L@#$L#g" -e "s#@LIB@#$LIB#g" -e "s#@OUT@#$O#g" \
          -e "s#@DPS@#$((PERIOD_NS * 1000))#g" synth.ys > $O.ys
      yosys -q -l $O.yosys.log -s $O.ys    # sequential: ABC on the multiplier tiles peaks > 2 GB
    done
    for TOP in xrac_tile m1_tile int8_tile; do mv rpt/${TOP}_L${L}_netlist.v net/; done
  done
  echo "--- \$mul gate (coarse RTL cells):"
  grep -H '\$mul\|\$macc' rpt/*_coarse_stat.txt || true
  n=$(grep -c '\$mul\|\$macc' rpt/xrac_tile_L16_coarse_stat.txt || true)
  [ "$n" = 0 ] && echo "ZERO-MUL GATE PASS: xrac_tile has 0 \$mul/\$macc cells" || { echo "ZERO-MUL GATE FAIL"; exit 1; }
fi

if has pnr; then
  for TOP in xrac_tile m1_tile int8_tile; do
    TLEF=$LEFD/sky130_fd_sc_hd.tlef LEF=$LEFD/sky130_fd_sc_hd_merged.lef LIB=$LIB NET=net/${TOP}_L16_netlist.v TOP=$TOP \
      PERIOD_NS=$PERIOD_NS SETRC=$LEFD/setRC.tcl OUTNET=pnr/${TOP}_L16_placed.v UTIL=35 DENS=0.5 \
      $OPENROAD -no_init -exit pnr.tcl > rpt/pnr_${TOP}_L16.log 2>&1
    grep -E "^wns|^tns|Design area" rpt/pnr_${TOP}_L16.log
  done
fi

if has stim; then
  for TOP in xrac_tile m1_tile int8_tile; do
    case $TOP in xrac_tile) S=xrac; WB=2; SRC="xrac_tile.sv tern_lane.sv"; REF="";;
                 m1_tile)   S=m1;   WB=2; SRC="m1_tile.sv m1_post.sv tern_lane.sv"; REF="--ref m1";;
                 int8_tile) S=int8; WB=8; SRC="int8_tile.sv m1_post.sv int8_lane.sv"; REF="--ref int8";; esac
    # RTL (Verilator): per-cycle real-text8 port traffic; M1/INT8 checked against their bit-exact C++ model
    verilator --cc --exe --build -j 4 $VFLAGS --trace --top-module $TOP -I. -Igen -GL=16 $SRC tb_stim.cpp \
      -CFLAGS "-O2 -DLANES=16 -DWB=$WB -DTOPC=V$TOP -I.." -o Vstim -Mdir obj_rtl_$S > /dev/null
    ./obj_rtl_$S/Vstim --stim stim/w0t100L0_$S.stim --out stim/rtl_$S.out $REF | tee rpt/stim_rtl_$S.json
    # gate level (Icarus; Verilator cannot flatten the 300K-cell M1/INT8 netlists in 8 GB): the
    # post-placement repaired netlist + Liberty-derived cell models, same stim, VCD for power.
    # Strictly sequential: one build/run at a time (the VM kills >8 GB RSS).
    iverilog -g2005 -DTOP=$TOP -DWB=$WB -DSTIM=\"stim/w0t100L0_$S.stim\" -DOUT=\"stim/gl_$S.out\" \
      -DVCD=\"stim/gl_$S.vcd\" -o obj_iv_$S.vvp tb_gl.v pnr/${TOP}_L16_placed.v net/sky130_cells.v
    vvp -n obj_iv_$S.vvp > rpt/iv_${S}_run.log && rm -f obj_iv_$S.vvp
    $PY gl_compare.py stim/gl_$S.out stim/rtl_$S.out | tee rpt/gl_compare_$S.json
  done
fi

if has power; then
  for TOP in xrac_tile m1_tile int8_tile; do
    case $TOP in xrac_tile) S=xrac;; m1_tile) S=m1;; int8_tile) S=int8;; esac
    LIB=$LIB NET=pnr/${TOP}_L16_placed.v TOP=$TOP PERIOD_NS=$PERIOD_NS VCD=stim/gl_$S.vcd SCOPE=tb/dut \
      $STA -no_init -exit sta.tcl > rpt/sta_${TOP}_L16.txt 2>&1 || true
    grep -A12 "=== POWER" rpt/sta_${TOP}_L16.txt | head -14
    # measured per-flop power split (always-active vs gateable) for the clock-gating projection
    LIB=$LIB NET=pnr/${TOP}_L16_placed.v TOP=$TOP PERIOD_NS=$PERIOD_NS VCD=stim/gl_$S.vcd SCOPE=tb/dut \
      OUT=rpt/psplit_$S.cnt $STA -no_init -exit power_split.tcl > rpt/psplit_$S.txt 2>&1 || true
  done
fi
[ -f system_model.py ] && $PY system_model.py > rpt/system_model.log
echo "run_all: done ($STAGES)"
