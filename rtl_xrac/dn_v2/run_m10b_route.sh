#!/usr/bin/env bash
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
# M10b-route flow driver (boat.dev VM ONLY, never the laptop). Stages (default: all, in order):
#   synth   Yosys (identical recipe) for dn / gdn40 / gdn8 / slice: coarse + generic + mapped stats, 0-mul audit
#   pnr     OpenROAD matched Sky130HD flow (CTS, global+detailed route, OpenRCX SPEF) at 25 MHz
#   sta     OpenSTA with SPEF + propagated clock: setup/hold at 10/20/25 MHz + binary-searched post-route f_max
#   gl      post-route gate-level Verilator replay of all archives (+ full-window SAIF) and slice characterization
#   power   OpenSTA report_power with SPEF + SAIF (+ VCD-vs-SAIF cross-check)
# Work dir: $W (default ~/m10b). Vectors: $W/vec, golden digests: $W/gold.
set -euo pipefail
cd "$(dirname "$0")"
HERE=$PWD
W=${W:-$HOME/m10b}
PDK=${PDK:-$HOME/pdk}
LIB=$PDK/sky130_fd_sc_hd__tt_025C_1v80.lib
OPENROAD=${OPENROAD:-$HERE/or_docker.sh}
STA=${STA:-$HOME/OpenSTA/build/sta}
export PATH=$HOME/oss-cad-suite/bin:$PATH
PERIOD_NS=${PERIOD_NS:-40}
STAGES=${*:-synth pnr sta gl power}
has() { [[ " $STAGES " == *" $1 "* ]]; }
mkdir -p $W/synth $W/pnr $W/sta $W/gl $W/power $W/logs
DESIGNS=${DESIGNS:-"dn gdn40 gdn8 slice"}
src() { case $1 in dn) echo dn_head_tile_v2.sv;; gdn*) echo gdn_head_tile_v2.sv;; slice) echo latch_bank_slice.sv;; esac; }
rtltop() { case $1 in dn) echo dn_head_tile_v2;; gdn*) echo gdn_head_tile_v2;; slice) echo latch_bank_slice;; esac; }
name() { case $1 in dn) echo dn_head_tile_v2;; gdn40) echo gdn_head_tile_v2;; gdn8) echo gdn_head_tile_v2_m8;; slice) echo latch_bank_slice;; esac; }
param() { case $1 in gdn40) echo "-G NMUL_PER_LANE=5";; gdn8) echo "-G NMUL_PER_LANE=1";; *) echo "";; esac; }
readcmd() { [ $1 = slice ] && echo "read_verilog -sv $(src $1)" || echo "read_slang -DSYNTHESIS -I. $(src $1) --top $(rtltop $1) $(param $1)"; }

if has synth; then
  for D in $DESIGNS; do
    O=$W/synth/$D
    [ -f ${O}_netlist.v ] && cp ${O}_netlist.v ${O}_netlist.prev.v
    sed -e "s#@READ@#$(readcmd $D)#" -e "s#@TOP@#$(rtltop $D)#g" -e "s#@NAME@#$(name $D)#" \
        -e "s#@LIB@#$LIB#g" -e "s#@OUT@#$O#g" -e "s#@DPS@#$((PERIOD_NS * 1000))#" synth.ys > $O.ys
    (yosys -m slang -q -l $O.yosys.log -s $O.ys > /dev/null 2>&1; echo "synth $D rc=$?") &
  done
  wait
  for D in $DESIGNS; do
    echo "== $D: coarse \$mul/\$macc/\$div/\$mod:"; grep -E '\$(mul|macc|div|mod|divfloor|modfloor|pow)\b' $W/synth/${D}_coarse_stat.txt || echo "   (none)"
    grep -E "Chip area|Number of cells" $W/synth/${D}_mapped_stat.txt | head -3
  done
  n=$(grep -cE '\$(mul|macc|div|mod|divfloor|modfloor|pow)\b' $W/synth/dn_coarse_stat.txt || true)
  [ "$n" = 0 ] && echo "ZERO-MUL GATE (coarse) PASS: dn_head_tile_v2 has 0 \$mul/\$macc/\$div/\$mod" || { echo "ZERO-MUL GATE FAIL"; exit 1; }
fi

fixup() {  # tie-cell post-pass (no-op on netlists already synthesized with the corrected synth.ys order)
  local D=$1 N=$W/synth/${1}_netlist.v
  if grep -q "1'h[01];" $N; then
    cp $N $W/synth/${D}_netlist.pre_tie.v
    sed -e "s#@IN@#$W/synth/${D}_netlist.pre_tie.v#" -e "s#@OUT@#$N#g" -e "s#@LIB@#$LIB#" -e "s#@TOP@#$(name $D)#" fixup_ties.ys > $W/synth/${D}_fixup.ys
    yosys -q -l $W/synth/${D}_fixup.log -s $W/synth/${D}_fixup.ys > /dev/null
    echo "tie fixup $D: remaining constant assigns = $(grep -c "1'h[01];" $N || true)"
  fi
}
if has pnr; then
  for D in $DESIGNS; do fixup $D; done
  pnr_pids=()
  for D in $DESIGNS; do
    U=${UTIL:-25}; DN=${DENS:-0.4}; PMD=${PIN_MIN_DIST:-4.0}
    [ "$D" = slice ] && { U=${UTIL:-40}; DN=${DENS:-0.55}; PMD=${PIN_MIN_DIST:-4.0}; }
    ( PDK=$PDK NET=$W/synth/${D}_netlist.v TOP=$(name $D) OUT=$W/pnr/$D PERIOD_NS=$PERIOD_NS UTIL=$U \
      DENS=$DN PIN_MIN_DIST=$PMD THREADS=${THREADS:-8} $OPENROAD -no_init -exit route_sky130.tcl > $W/logs/pnr_$D.log 2>&1;
      rc=$?; echo "pnr $D rc=$rc"; grep -E "^DIE_AREA|^CORE_AREA|^ROUTE_DONE|violations|^wns|^tns" $W/logs/pnr_$D.log | tail -8; exit $rc ) &
    pnr_pids+=($!)
  done
  for p in "${pnr_pids[@]}"; do wait $p; done
fi

if has sta; then
  for D in $DESIGNS; do
    LIB=$LIB NET=$W/pnr/$D.routed.v TOP=$(name $D) SPEF=$W/pnr/$D.spef MODE=timing \
      $STA -no_init -exit sta_power.tcl > $W/sta/${D}_timing.rpt 2>&1
    grep -E "^TIMING|^FMAX" $W/sta/${D}_timing.rpt
  done
fi

# ------------------------------------------------------------------ gate-level (post-route netlists)
GLF="--cc --exe --build -O3 -j ${GLJ:-2} -Wno-fatal -Wno-lint -Wno-style -Wno-UNOPTFLAT -Wno-MULTIDRIVEN --x-assign unique --x-initial unique"
GLC="-CFLAGS -O2 -CFLAGS -I$HERE -LDFLAGS -lcrypto"
cells_v() {
  [ -f $W/gl/sky130_cells.v ] || yosys -q -p "read_liberty -ignore_miss_func -ignore_miss_dir -ignore_miss_data_latch $LIB; write_verilog -noattr $W/gl/sky130_cells.v"
}
gl_build() {  # $1 design, $2 trace kind (none|saif|vcd)
  local D=$1 K=$2 TB OBJ PFX TR=""
  case $D in dn) TB=tb_dn_v2.cpp; PFX=Vdn_head_tile_v2;; slice) TB=tb_slice.cpp; PFX=Vlatch_bank_slice;; *) TB=tb_gdn_v2.cpp; PFX=Vgdn_head_tile_v2;; esac
  [ $K = saif ] && TR="--trace-saif --trace-underscore -CFLAGS -DTRACE_SAIF"
  [ $K = vcd ] && TR="--trace-vcd --trace-underscore -CFLAGS -DTRACE_VCD"
  OBJ=$W/gl/obj_${D}_$K
  if [ ! -f $W/gl/$D.flat.v ] || [ $W/pnr/$D.routed.v -nt $W/gl/$D.flat.v ]; then
    sed -e "s#@LIB@#$LIB#" -e "s#@ICG@#$HERE/sky130_icg_models.v#" -e "s#@IN@#$W/pnr/$D.routed.v#" -e "s#@TOP@#$(name $D)#" \
        -e "s#@OUT@#$W/gl/$D.flat.v#" flatten_gl.ys > $W/gl/${D}_flatten.ys
    yosys -q -l $W/logs/flatten_$D.log -s $W/gl/${D}_flatten.ys > /dev/null
  fi
  verilator $GLF $GLC $TR --top-module $(name $D) --prefix $PFX $W/gl/$D.flat.v $TB \
    -Mdir $OBJ -o Vtb > $W/logs/glbuild_${D}_$K.log 2>&1
}
if has gl; then
  cells_v
  for D in $DESIGNS; do
    gl_build $D saif; [ $D = dn ] && gl_build $D vcd
  done
  RR="+verilator+rand+reset+2"
  for D in $DESIGNS; do
    [ -x $W/gl/obj_${D}_saif/Vtb ] || { echo "gl build $D FAILED"; continue; }
    X=$W/gl/obj_${D}_saif/Vtb
    if [ $D = slice ]; then
      for S in dn gdn40; do for M in all wonly; do
        $X $W/txn/$S.bin $M 400000 $W/gl/slice_${S}_$M.saif $RR > $W/gl/slice_${S}_$M.out 2>&1 &
      done; done
      $X $W/txn/dn.bin idle 100000 $W/gl/slice_idle.saif $RR > $W/gl/slice_idle.out 2>&1 &
    else
      case $D in dn) A="C128_s0_P64 C128_s0_P128"; DIR=directed_dn_edge;; *) A="H128_s0_P64 H128_s0_P128"; DIR=directed_gdn_edge;; esac
      $X $W/vec $W/gold $DIR $W/gl/${D}_$DIR $RR > $W/gl/${D}_$DIR.out 2>&1 &
      for a in $A; do $X $W/vec $W/gold $a $W/gl/${D}_$a $W/gl/${D}_${a}.saif $RR > $W/gl/${D}_$a.out 2>&1 & done
      M10B_IDLE=20000 $X $W/vec $W/gold $DIR $W/gl/${D}_idle $W/gl/${D}_idle.saif > $W/gl/${D}_idle.out 2>&1 &
      if [ $D = dn ]; then  # VCD-vs-SAIF cross-check on the first 1000 cycles of the same window
        $X $W/vec $W/gold C128_s0_P64 $W/gl/xchk_saif $W/gl/xchk.saif 1000 $RR > $W/gl/xchk_saif.out 2>&1 &
        $W/gl/obj_dn_vcd/Vtb $W/vec $W/gold C128_s0_P64 $W/gl/xchk_vcd $W/gl/xchk.vcd 1000 $RR > $W/gl/xchk_vcd.out 2>&1 &
      fi
    fi
  done
  wait
  grep -H -o '"[a-z_]*mismatch[a-z_]*": [0-9]*\|"[a-z_]*violations": [0-9]*' $W/gl/*.out | grep -v ': 0$' || echo "GATE-LEVEL: all mismatch counters 0"
fi

# ------------------------------------------------------------------ power (OpenSTA, SPEF + SAIF/VCD, 25 MHz)
pw() {  # $1 design $2 activity file $3 kind $4 report [$5 rescoped=1|0]
  local A=$2 RESCOPE=${5:-1}
  if [ "$3" = saif ] && [ "$1" != slice ] && [ "$RESCOPE" = 1 ]; then
    python3 saif_pinscope.py "$2" "${2%.saif}.pin.saif" > /dev/null
    A="${2%.saif}.pin.saif"
  fi
  LIB=$LIB NET=$W/pnr/$1.routed.v TOP=$(name $1) SPEF=$W/pnr/$1.spef MODE=power PERIOD_NS=$PERIOD_NS ACT=$A ACTKIND=$3 \
    SCOPE=TOP/$(name $1) $STA -no_init -exit sta_power.tcl > "$4" 2>&1
}
if has power; then
  pw_pids=()
  for D in $DESIGNS; do
    if [ $D = slice ]; then
      for t in dn_all dn_wonly gdn40_all gdn40_wonly idle; do pw slice $W/gl/slice_$t.saif saif $W/power/slice_$t.rpt 0 & pw_pids+=($!); done
    else
      case $D in dn) A="C128_s0_P64:P64 C128_s0_P128:P128";; *) A="H128_s0_P64:P64 H128_s0_P128:P128";; esac
      for x in $A; do pw $D $W/gl/${D}_${x%%:*}.saif saif $W/power/${D}_${x#*:}.rpt 1 & pw_pids+=($!); done
      pw $D $W/gl/${D}_idle.saif saif $W/power/${D}_idle.rpt 1 & pw_pids+=($!)
      if [ $D = dn ]; then
        pw dn $W/gl/xchk.saif saif $W/power/xchk_saif.rpt 0 & pw_pids+=($!)
        pw dn $W/gl/xchk.saif saif $W/power/xchk_saif_pin.rpt 1 & pw_pids+=($!)
        pw dn $W/gl/xchk.vcd vcd $W/power/xchk_vcd.rpt 0 & pw_pids+=($!)
      fi
    fi
  done
  for p in "${pw_pids[@]}"; do wait $p; done
  grep -H "^Total" $W/power/*.rpt
fi
