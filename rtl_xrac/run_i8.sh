#!/usr/bin/env bash
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# Milestone 5A flow for xrac_tile_i8 (run on a boat.dev VM, NOT on the laptop). Same tools, PDK, scripts and
# methodology as run_all.sh (M2); outputs go to rpt_i8/ so the M2 evidence in rpt/ is untouched.
#   gen     golden vectors from the real trained lm_I8_s1.pt                      (gen_vectors_i8.py)
#   cosim   Verilator bit-exact co-sim of the full I8 model on all 49,920 text8 val tokens (4 shards)
#   synth   Yosys coarse stat ($mul gate) + sky130_fd_sc_hd mapping, L = 1 / 4 / 16
#   pnr     OpenROAD floorplan + placement + repair_design / repair_timing (pnr.tcl, UTIL 35, DENS 0.5)
#   stim    RTL stim run + Icarus gate-level sim of the placed netlist on the same real-text8 traffic + compare
#   power   OpenSTA VCD-annotated power + per-flop split (sta.tcl, power_split.tcl)
#   calib   re-synthesize + re-place the M2 xrac_tile on THIS toolchain (reproduces rpt/ area + slack?)
#   system  system_model_i8.py -> rpt_i8/system_i8.json, rpt_i8/system_tables_i8.md
# Usage: ./run_i8.sh [stage...]
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-$HOME/venv/bin/python}
TOOLS=${TOOLS:-$HOME/BitAi/tools}
CKPT=${CKPT:-$HOME/m5a/ckpt/lm_I8_s1.pt}
LIB=${LIB:-$HOME/pdk/sky130_fd_sc_hd__tt_025C_1v80.lib}
STA=${STA:-$HOME/OpenSTA/build/sta}
OPENROAD=${OPENROAD:-$HOME/or/bin/openroad}
LEFD=${LEFD:-$HOME/pdk/lef}
PERIOD_NS=${PERIOD_NS:-20}
STAGES=${*:-gen cosim synth pnr stim power system}
R=rpt_i8
mkdir -p $R stim net pnr
VFLAGS="-O3 --x-assign fast --x-initial fast -Wno-fatal -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM"
has() { [[ " $STAGES " == *" $1 "* ]]; }
TOP=xrac_tile_i8

if has gen; then
  EXP=""; [ -n "${EXPECT_BPB:-}" ] && EXP="--expect-bpb $EXPECT_BPB"
  OMP_NUM_THREADS=4 TEXT8=${TEXT8:-/tmp/t8/text8} $PY gen_vectors_i8.py --tools "$TOOLS" --ckpt "$CKPT" --out vec_i8 $EXP | tee $R/gen.log
  cp vec_i8/meta.json $R/vec_meta.json
fi

if has cosim; then
  verilator --cc --exe --build -j 4 $VFLAGS --trace --top-module $TOP -I. -Igen -GL=16 \
    xrac_tile_i8.sv tern_lane_i8.sv tb_xrac_i8_cosim.cpp -CFLAGS "-O2 -DLANES=16 -I.." -o Vxrac_i8_cosim -Mdir obj_cosim_i8
  ./obj_cosim_i8/Vxrac_i8_cosim --vec vec_i8 --win-begin 0 --win-end 1 --trace-win 0 --trace-tok 100 \
    --stim-prefix stim/w0t100L0 --vcd stim/rtl_xrac_i8_real_text8.vcd --vcd-cycles 2000 > $R/cosim_trace_run.json
  pids=()
  for s in 0 1 2 3; do
    a=$((s * 49)); b=$(((s + 1) * 49)); [ $s = 3 ] && b=195
    ./obj_cosim_i8/Vxrac_i8_cosim --vec vec_i8 --win-begin $a --win-end $b > $R/cosim_shard$s.json & pids+=($!)
  done
  rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
  cat $R/cosim_shard*.json
  [ $rc = 0 ] || { echo "CO-SIM MISMATCH"; exit 1; }
fi

synth_one() {  # $1 top  $2 L  $3 rpt dir  $4 source list
  local O=$3/${1}_L$2
  sed -e "s#^read_verilog .*#read_verilog -sv -I. -Igen $4#" -e "s#@TOP@#$1#g" -e "s#@L@#$2#g" -e "s#@LIB@#$LIB#g" \
      -e "s#@OUT@#$O#g" -e "s#@DPS@#$((PERIOD_NS * 1000))#g" synth.ys > $O.ys
  yosys -q -l $O.yosys.log -s $O.ys
  mv ${O}_netlist.v net/
}

if has synth; then
  [ -f net/sky130_cells.v ] || yosys -q -p "read_liberty -ignore_miss_func -ignore_miss_dir -ignore_miss_data_latch $LIB; write_verilog -noattr net/sky130_cells.v"
  for L in 1 4 16; do synth_one $TOP $L $R "tern_lane_i8.sv xrac_tile_i8.sv"; done
  echo "--- \$mul gate (coarse RTL cells):"
  grep -H '\$mul\|\$macc' $R/*_coarse_stat.txt || true
  n=$(grep -c '\$mul\|\$macc' $R/${TOP}_L16_coarse_stat.txt || true)
  [ "$n" = 0 ] && echo "ZERO-MUL GATE PASS: $TOP has 0 \$mul/\$macc cells" || { echo "ZERO-MUL GATE FAIL"; exit 1; }
fi

pnr_one() {  # $1 top  $2 netlist  $3 log  $4 out netlist
  TLEF=$LEFD/sky130_fd_sc_hd.tlef LEF=$LEFD/sky130_fd_sc_hd_merged.lef LIB=$LIB NET=$2 TOP=$1 \
    PERIOD_NS=$PERIOD_NS SETRC=$LEFD/setRC.tcl OUTNET=$4 UTIL=35 DENS=0.5 \
    $OPENROAD -no_init -exit pnr.tcl > $3 2>&1
  grep -E "^wns|^tns|Design area" $3
}

if has pnr; then
  pnr_one $TOP net/${TOP}_L16_netlist.v $R/pnr_${TOP}_L16.log pnr/${TOP}_L16_placed.v
fi

if has calib; then   # toolchain calibration: the unchanged M2 tile through this VM's Yosys + OpenROAD
  mkdir -p $R/calib
  synth_one xrac_tile 16 $R/calib "tern_lane.sv xrac_tile.sv"
  pnr_one xrac_tile net/xrac_tile_L16_netlist.v $R/calib/pnr_xrac_tile_L16.log pnr/xrac_tile_L16_placed_calib.v
fi

if has stim; then
  S=xrac_i8
  verilator --cc --exe --build -j 4 $VFLAGS --trace --top-module $TOP -I. -Igen -GL=16 xrac_tile_i8.sv tern_lane_i8.sv tb_stim.cpp \
    -CFLAGS "-O2 -DLANES=16 -DWB=2 -DTOPC=V$TOP -I.." -o Vstim -Mdir obj_rtl_$S > /dev/null
  ./obj_rtl_$S/Vstim --stim stim/w0t100L0_$S.stim --out stim/rtl_$S.out | tee $R/stim_rtl_$S.json
  iverilog -g2005 -DTOP=$TOP -DWB=2 -DSTIM=\"stim/w0t100L0_$S.stim\" -DOUT=\"stim/gl_$S.out\" \
    -DVCD=\"stim/gl_$S.vcd\" -o obj_iv_$S.vvp tb_gl.v pnr/${TOP}_L16_placed.v net/sky130_cells.v
  vvp -n obj_iv_$S.vvp > $R/iv_${S}_run.log && rm -f obj_iv_$S.vvp
  $PY gl_compare.py stim/gl_$S.out stim/rtl_$S.out | tee $R/gl_compare_$S.json
fi

if has power; then
  S=xrac_i8
  LIB=$LIB NET=pnr/${TOP}_L16_placed.v TOP=$TOP PERIOD_NS=$PERIOD_NS VCD=stim/gl_$S.vcd SCOPE=tb/dut \
    $STA -no_init -exit sta.tcl > $R/sta_${TOP}_L16.txt 2>&1 || true
  grep -A12 "=== POWER" $R/sta_${TOP}_L16.txt | head -14
  LIB=$LIB NET=pnr/${TOP}_L16_placed.v TOP=$TOP PERIOD_NS=$PERIOD_NS VCD=stim/gl_$S.vcd SCOPE=tb/dut \
    OUT=$R/psplit_$S.cnt $STA -no_init -exit power_split.tcl > $R/psplit_$S.txt 2>&1 || true
fi

if has system; then
  PERIOD_NS=$PERIOD_NS $PY system_model_i8.py | tee $R/system_model_i8.log
fi
echo "run_i8: done ($STAGES)"
