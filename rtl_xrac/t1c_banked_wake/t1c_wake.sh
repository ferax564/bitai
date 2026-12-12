#!/usr/bin/env bash
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# T1-C step 5: dn_wake_ctrl (boat VM only).  t1c_wake.sh vec | rtl | mut | synth | route | gl | power
set -euo pipefail
cd "$(dirname "$0")"
W=${W:-$HOME/t1c/p2}; V=$W/wake; PDK=$HOME/pdk; LIB=$PDK/sky130_fd_sc_hd__tt_025C_1v80.lib; D=dn_wake_ctrl
export PATH=$HOME/oss-cad-suite/bin:$PATH; mkdir -p $V
sim() { iverilog -g2012 -o $V/$1.vvp -s tb_wake tb_wake.sv sky130_icg_latch_models.v "${@:2}"; }
run() { vvp -n $V/$1.vvp "${@:2}" | grep '^{'; }
VEC="+vec=$V/wake.hex +n=126"
case $1 in
vec) $HOME/venv/bin/python wake_vectors.py ../.. $V/wake.hex $V/vectors.json ;;
rtl) sim rtl $D.sv; run rtl $VEC | tee $V/rtl.json ;;
mut)  # every mutant must be caught (the testbench can fail)
  while IFS= read -r m; do
    sed "$m" $D.sv > $V/mut.sv; ! cmp -s $V/mut.sv $D.sv || { echo "mutation did not apply: $m"; exit 1; }
    sim mut $V/mut.sv; r=$(run mut $VEC | grep -o '"\(mismatches\|gap_counter_errors\)": [0-9]*' | tr '\n' ' ')
    echo "$m -> $r"; echo "$r" | grep -q ': [1-9]' || { echo SURVIVED; exit 1; }
  done <<'M' | tee $V/mutants.txt
s/{2.b00, n, 7.d0}/{1'b0, n, 8'd0}/
s/gap\[25\] ? gap : gap/gap/
s/w_valid <= .0; end/end/
s/+ 33.(w_lam\[11\])//
s/(diff < -35.sd2147483648) ? 32.h80000000 : //
s/<= (18.d1/< (18'd1/
s/{25.d0, tick}/26'd0/
M
  ;;
synth)
  sed -e "s#@READ@#read_slang -DSYNTHESIS $D.sv --top $D#" -e "s#@TOP@#$D#g" -e "s#@NAME@#$D#" -e "s#@LIB@#$LIB#g" -e "s#@OUT@#$V/$D#g" -e "s#@DPS@#40000#" synth.ys > $V/$D.ys
  yosys -m slang -q -l $V/$D.yosys.log -s $V/$D.ys > /dev/null 2>&1
  echo "coarse mul/div cells: $(grep -cE '\$(mul|macc|div|mod|pow)' $V/${D}_coarse_stat.txt || true)"; grep -E "Chip area|cells$|dlclkp" $V/${D}_mapped_stat.txt ;;
route)
  PDK=$PDK NET=$V/${D}_netlist.v TOP=$D OUT=$V/$D PERIOD_NS=40 UTIL=${UTIL:-25} DENS=${DENS:-0.4} PIN_MIN_DIST=${PMD:-2.0} THREADS=4 ./or_docker.sh -no_init -exit route_sky130.tcl > $V/pnr.log 2>&1
  grep -E "ROUTE_DONE|GRT_REPAIR|Number of viol" $V/pnr.log | tail -4
  LIB=$LIB NET=$V/$D.routed.v TOP=$D SPEF=$V/$D.spef MODE=timing $HOME/OpenSTA/build/sta -no_init -exit sta_power.tcl > $V/timing.rpt 2>&1
  grep -E "^TIMING|^FMAX|^ICG" $V/timing.rpt
  echo "electrical violators: $(sed -n '/=== ELECTRICAL_VIOLATORS ===/,/ELECTRICAL_VIOLATORS_END/p' $V/timing.rpt | grep -c VIOLATED || true)" ;;
gl)  # 4-state gate-level replay on the routed netlist
  [ -f $W/gl/cells.v ] || { mkdir -p $W/gl; yosys -q -p "read_liberty -ignore_miss_func -ignore_miss_dir -ignore_miss_data_latch $LIB; write_verilog -noattr $W/gl/cells.v"; }
  sim gl $W/gl/cells.v $V/$D.routed.v; run gl $VEC | tee $V/gl.json ;;
power)
  for m in idle tick event; do
    run gl $VEC +mode=$m +vcd=$V/$m.vcd | tee $V/power_$m.json
    LIB=$LIB NET=$V/$D.routed.v TOP=$D SPEF=$V/$D.spef MODE=power PERIOD_NS=40 ACT=$V/$m.vcd ACTKIND=vcd SCOPE=tb_wake/dut INST_RPT= $HOME/OpenSTA/build/sta -no_init -exit sta_power.tcl > $V/power_$m.rpt 2>&1
    grep -E "^Total|^Annotated|nnotated" $V/power_$m.rpt
  done ;;
esac
