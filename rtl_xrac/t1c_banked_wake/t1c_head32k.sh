#!/usr/bin/env bash
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# T1-C step 4: banked 32 KiB head (NH=1) and 8-head subsystem (NH=8), boat VM only.
# t1c_head32k.sh vec | rtl | synth <1|8> | route | fp8 | sta | gl | sim | power
set -euo pipefail
cd "$(dirname "$0")"
HERE=$PWD; W=${W:-$HOME/t1c/p2}; H=$W/h32; PDK=$HOME/pdk; LIB=$PDK/sky130_fd_sc_hd__tt_025C_1v80.lib; STA=$HOME/OpenSTA/build/sta
S=$HOME/sram_work/sram22/sram22_512x128m4w8/sram22_512x128m4w8
export PATH=$HOME/oss-cad-suite/bin:$PATH EXTRA_LEF=$S.lef EXTRA_LIB=${S}_tt_025C_1v80.lib; mkdir -p $H $H/sim
VF="--cc --exe -O3 --output-split 20000 --output-split-cfuncs 1000 -Wno-fatal -Wno-lint -Wno-style -Wno-UNOPTFLAT -Wno-MULTIDRIVEN --x-assign unique --x-initial unique --top-module dn_head32k -CFLAGS -O2 -CFLAGS -I$HERE -LDFLAGS -lcrypto -o Vtb"
pnr() { PDK=$PDK NET=$H/$1_netlist.v TOP=dn_head32k OUT=$H/$1 PERIOD_NS=40 UTIL=25 DENS=${DENS:-0.5} PIN_MIN_DIST=2.0 THREADS=4 FP_TCL=$HERE/fp_head32k.tcl PDN_TCL=$HERE/pdn_macro.tcl \
        ./or_docker.sh -no_init -exit route_sky130.tcl > $H/pnr_$1.log 2>&1 || true; }
case $1 in
vec) $HOME/venv/bin/python head32k_vectors.py ../.. $H ;;
rtl)
  verilator $VF -I. -Mdir $H/rtl sky130_icg_models.v $S.v dn_wake_ctrl.sv dn_head_tile_wk.sv dn_head32k.sv tb_head32k.cpp > $H/rtl.log 2>&1
  make -C $H/rtl -f Vdn_head32k.mk -j3 >> $H/rtl.log 2>&1
  for v in active wake; do for e in 1 0; do SEL=$e $H/rtl/Vtb $H/$v.bin +verilator+rand+reset+2 | tee $H/sim/rtl_${v}_sel$e.json; done; done ;;
synth)
  N=h$2
  echo 'module sram22_512x128m4w8(input clk, rstb, ce, we, input [15:0] wmask, input [8:0] addr, input [127:0] din, output [127:0] dout); endmodule' > $H/sram_stub.v
  { cat $H/sram_stub.v | sed 's/^module/(* blackbox *) module/'; } > $H/sram_bb.sv
  sed -e "s#@READ@#read_slang -DSYNTHESIS -I. $H/sram_bb.sv dn_wake_ctrl.sv dn_head_tile_wk.sv dn_head32k.sv --top dn_head32k -G NH=$2#" \
      -e "s#@TOP@#dn_head32k#g" -e "s#@NAME@#dn_head32k#" -e "s#@LIB@#$LIB#g" -e "s#@OUT@#$H/$N#g" -e "s#@DPS@#40000#" synth.ys > $H/$N.ys
  yosys -m slang -q -l $H/$N.yosys.log -s $H/$N.ys > $H/$N.yosys.out 2>&1 || { tail -5 $H/$N.yosys.out; exit 1; }
  grep -E "cells$|dlclkp|sram22|Chip area" $H/${N}_mapped_stat.txt; echo "mul/div: $(grep -cE '\$(mul|macc|div|mod)' $H/${N}_coarse_stat.txt || true)" ;;
route) pnr h1; grep -E "FLOORPLAN|GRT_REPAIR|ROUTE_DONE|ERROR|Number of viol" $H/pnr_h1.log | tail -8 ;;
fp8) STOP_BEFORE_DRT=1 pnr h8; grep -E "FLOORPLAN|GRT_REPAIR|PLACED_AND|ERROR|overflow|Total " $H/pnr_h8.log | tail -12 ;;
sta)
  LIB=$LIB NET=$H/h1.routed.v TOP=dn_head32k SPEF=$H/h1.spef MODE=timing $STA -no_init -exit sta_power.tcl > $H/timing.rpt 2>&1
  grep -E "^TIMING|^FMAX|^ICG" $H/timing.rpt
  echo "electrical violators: $(sed -n '/=== ELECTRICAL_VIOLATORS ===/,/ELECTRICAL_VIOLATORS_END/p' $H/timing.rpt | grep -c VIOLATED || true)" ;;
gl)  # routed netlist, flattened Liberty models, SRAM22 macros kept as instances
  sed -e "s#@LIB@#$LIB#" -e "s#@ICG@#$HERE/sky130_icg_models.v#" -e "s#@IN@#$H/h1.routed.v#" -e "s#@TOP@#dn_head32k#" -e "s#@OUT@#$H/h1.flat.v#" \
      -e "s#^hierarchy#read_verilog -lib $H/sram_stub.v\nhierarchy#" flatten_gl.ys > $H/flat.ys
  yosys -q -l $H/flat.log -s $H/flat.ys > /dev/null
  rm -rf $H/gl; verilator $VF --trace-saif --trace-underscore -CFLAGS -DTRACE_SAIF -Mdir $H/gl $S.v $H/h1.flat.v tb_head32k.cpp > $H/gl.log 2>&1
  make -C $H/gl -f Vdn_head32k.mk -j ${GLJ:-3} >> $H/gl.log 2>&1; [ -x $H/gl/Vtb ] && echo GL_BUILD_OK ;;
sim)
  R=+verilator+rand+reset+2; X=$H/gl/Vtb; O=$H/sim; p=()
  SEL=1 $X $H/active.bin $O/selected.saif $R > $O/selected.json & p+=($!)
  SEL=0 $X $H/active.bin $O/deselected.saif $R > $O/deselected.json & p+=($!)
  SEL=0 ISO_DIS=1 $X $H/active.bin $O/deselected_noiso.saif $R > $O/deselected_noiso.json & p+=($!)
  IDLE=10000 $X $H/active.bin $O/idle.saif $R > $O/idle.json & p+=($!)
  SEL=1 $X $H/wake.bin $O/wake.saif $R > $O/wake.json & p+=($!)
  rc=0; for q in "${p[@]}"; do wait $q || rc=1; done; tail -n 1 $O/{selected,deselected,deselected_noiso,idle,wake}.json; exit $rc ;;
power)
  for a in selected deselected deselected_noiso idle wake; do
    $HOME/venv/bin/python saif_pinscope.py $H/sim/$a.saif $H/sim/$a.p0.saif $H/h1.routed.v > /dev/null
    { grep -v '^ *(\$auto\$' $H/sim/$a.p0.saif || true; } > $H/sim/$a.pin.saif; rm $H/sim/$a.p0.saif
    LIB=$LIB NET=$H/h1.routed.v TOP=dn_head32k SPEF=$H/h1.spef MODE=power PERIOD_NS=40 ACT=$H/sim/$a.pin.saif ACTKIND=saif SCOPE=TOP/dn_head32k INST_RPT=$H/sim/$a.inst.rpt $STA -no_init -exit sta_power.tcl > $H/sim/$a.rpt 2>&1
    echo "$a $(grep -E '^Total' $H/sim/$a.rpt) $(grep -iE '^ *(annotated|unannotated)' $H/sim/$a.rpt | tr '\n' ' ')"
  done ;;
esac
